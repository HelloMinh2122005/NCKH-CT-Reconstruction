"""Tiến trình worker: nhận run từ database, suy luận, ghi ảnh và độ đo.

Chạy: python -m worker.main  (chỉ một tiến trình; đứng ở kltn/webapp với PYTHONPATH đủ 3 gốc)
"""

import torch  # noqa: I001,F401  (phải nạp trước odl/astra)

import logging
from logging.handlers import RotatingFileHandler
import os
from pathlib import Path
import sys
import threading
import time

import psutil
from sqlalchemy import Engine as DbEngine
from sqlalchemy import delete, select
from sqlalchemy.exc import IntegrityError, OperationalError
from sqlalchemy.orm import Session

from app.config import Settings, get_settings
from app.db import make_engine, utcnow, write_tx
from app.models import Run, RunResult, WorkerState
from app.services import runs as runs_svc
from app.services import storage
from app.services.catalog import METHOD_KEY
from app.services.cleanup import cleanup
from demo.core.metrics import compute_error_maps
from worker import render
from worker.engine import Case, Engine, GpuFailure, MethodOutput

log = logging.getLogger("worker")

HEARTBEAT_S = 5
POLL_S = 0.5
CLEANUP_EVERY_S = 24 * 3600
# Quá RUN_TIMEOUT_S thêm chừng này mà một phép tính vẫn chưa trả về thì coi là treo
HANG_GRACE_S = 30
EXIT_HUNG = 3


class RunDeleted(Exception):
    """Người dùng xóa run trong lúc đang chạy."""


class Worker:
    def __init__(self, settings: Settings, db: DbEngine, engine: Engine):
        self.settings, self.db, self.engine = settings, db, engine
        self.ready = False
        self.current_run_id: str | None = None
        self.hang_at: float | None = None          # mốc time.monotonic() mà quá đó là treo
        self._last_cleanup = 0.0

    # ---------- Trạng thái ----------
    def device_name(self) -> str:
        return "CPU" if self.engine.device == "cpu" else torch.cuda.get_device_name(0)

    def write_state(self) -> None:
        values = dict(ready=self.ready, heartbeat_at=utcnow(), current_run_id=self.current_run_id,
                      pid=os.getpid(), device=self.device_name())
        with write_tx(self.db) as s:
            state = s.get(WorkerState, 1) or WorkerState(id=1)
            for key, value in values.items():
                setattr(state, key, value)
            s.add(state)

    def heartbeat_loop(self, stop: threading.Event) -> None:
        """Luồng riêng: ghi heartbeat mỗi 5 giây và canh phép tính bị treo."""
        while not stop.wait(HEARTBEAT_S):
            try:
                self.write_state()
                if self.hang_at is not None and time.monotonic() > self.hang_at and self.current_run_id:
                    # Không dừng được phép tính trong luồng chính: đánh dấu lỗi rồi thoát để được bật lại
                    log.error("Run %s bị treo, thoát worker", self.current_run_id)
                    runs_svc.finish_failed(self.db, self.current_run_id, "TIMEOUT", "Lần chạy vượt quá thời gian cho phép.")
                    storage.upload_path(self.settings, self.current_run_id).unlink(missing_ok=True)
                    os._exit(EXIT_HUNG)
            except OperationalError:
                log.warning("Database đang bận, bỏ qua một nhịp heartbeat")
            except Exception:
                log.exception("Lỗi ở luồng heartbeat")

    # ---------- Khởi động ----------
    def warm_up(self) -> None:
        """Nạp mô hình và chạy một lượt với mẫu đầu tiên. GPU lỗi thì chuyển sang CPU."""
        first = sorted((self.settings.samples_dir / "dicom").glob("*.dcm"))[:1]
        try:
            self.engine.load()
            self._dry_run(first)
        except Exception as exc:
            if self.engine.device == "cpu":
                raise
            log.error("GPU không dùng được (%s: %s), chuyển sang CPU", type(exc).__name__, exc)
            self.engine.fallback_to_cpu()
            self._dry_run(first)

    def _dry_run(self, paths: list[Path]) -> None:
        for path in paths:
            failed = [o.method for o in self.engine.run(self.engine.prepare_dicom(path)) if o.error]
            if failed:
                raise RuntimeError(f"Lượt chạy khởi động lỗi ở: {failed}")

    # ---------- Xử lý một run ----------
    def _prepare(self, run: Run) -> Case:
        if run.input_kind == "sample":
            return self.engine.prepare_dicom(self.settings.samples_dir / "dicom" / f"{run.sample_id}.dcm")
        path = storage.upload_path(self.settings, run.id)
        return self.engine.prepare_npy(path, run.npy_angle) if run.input_kind == "npy" else self.engine.prepare_dicom(path)

    def _reset_outputs(self, run_id: str) -> Path:
        """Xóa kết quả dở của lần thử trước (nếu có) và tạo thư mục ảnh trống."""
        out = storage.run_dir(self.settings, run_id)
        out.mkdir(parents=True, exist_ok=True)
        for path in out.iterdir():
            path.unlink(missing_ok=True)
        with write_tx(self.db) as s:
            s.execute(delete(RunResult).where(RunResult.run_id == run_id))
        return out

    def _save(self, run_id: str, out: Path, o: MethodOutput, sino) -> None:
        """Ghi ảnh trước rồi mới ghi dòng kết quả, để giao diện thấy dòng là có ảnh."""
        key = METHOD_KEY[o.method]
        if o.result is not None:
            render.save_gray(o.result.image[0, 0].numpy(), out / f"{o.angle}_{key}.png")
            if key == "solar" and o.result.sino_restored is not None:
                # Cùng thang xám với sinogram đầu vào để so sánh được bằng mắt
                render.save_gray(o.result.sino_restored[0, 0].numpy(), out / f"{o.angle}_sino_solar.png",
                                 float(sino.min()), float(sino.max()))
        try:
            with write_tx(self.db) as s:
                s.add(RunResult(
                    run_id=run_id, angle=o.angle, method=key, status="failed" if o.error else "done",
                    seconds=o.result.seconds if o.result else None,
                    device_name=o.result.device_name if o.result else None,
                    checkpoint_sha256=o.sha256, error_message=o.error, **o.metrics))
        except IntegrityError as exc:
            raise RunDeleted from exc

    def _execute(self, run: Run) -> str:
        """Chạy trọn một run, trả về trạng thái cuối."""
        limit = time.monotonic() + self.settings.RUN_TIMEOUT_S
        self.hang_at = limit + HANG_GRACE_S
        out = self._reset_outputs(run.id)
        case = self._prepare(run)
        if case.gt is not None:
            render.save_gray(case.gt[0, 0].numpy(), out / "gt.png")
        for angle, sino in case.sinos.items():
            render.save_gray(sino[0, 0].cpu().numpy(), out / f"{angle}_sino_in.png", float(sino.min()), float(sino.max()))

        done: dict[int, list[MethodOutput]] = {a: [] for a in case.sinos}
        for o in self.engine.run(case, deadline=limit):
            self._save(run.id, out, o, case.sinos[o.angle])
            done[o.angle].append(o)
            # Thang màu sai số chung cho một góc nên chỉ vẽ khi góc đó đã xong cả 3 phương pháp
            if case.gt is not None and len(done[o.angle]) == 3:
                preds = {METHOD_KEY[x.method]: x.result.image for x in done[o.angle] if x.result is not None}
                maps, vmax = compute_error_maps(preds, case.gt)
                for key, err in maps.items():
                    render.save_error(err, out / f"{o.angle}_{key}_err.png", vmax)
        ok = [o.error is None for group in done.values() for o in group]
        return "done" if all(ok) else "partial" if any(ok) else "failed"

    def process(self, run_id: str) -> None:
        with Session(self.db, expire_on_commit=False) as s:
            run = s.get(Run, run_id)
        if run is None:
            return
        self.current_run_id = run_id
        t0 = time.monotonic()
        try:
            try:
                status = self._execute(run)
            except GpuFailure as exc:
                log.error("GPU lỗi giữa run %s (%s), chuyển hẳn sang CPU và chạy lại", run_id, exc)
                self.hang_at = None                # nạp lại mô hình trên CPU mất khá lâu, không tính là treo
                self.engine.fallback_to_cpu()
                status = self._execute(run)
            if status == "failed":
                runs_svc.finish_failed(self.db, run_id, "ALL_FAILED", "Không tính được kết quả nào cho đầu vào này.")
            else:
                runs_svc.set_status(self.db, run_id, status, finished_at=utcnow())
            log.info("Run %s: %s sau %.1f giây trên %s", run_id, status, time.monotonic() - t0, self.device_name())
        except RunDeleted:
            log.info("Run %s đã bị xóa khi đang chạy", run_id)
        except Exception:
            log.exception("Run %s lỗi", run_id)
            runs_svc.finish_failed(self.db, run_id, "INTERNAL", "Không xử lý được đầu vào này.")
        finally:
            self.hang_at = None
            self.current_run_id = None
        # Tới đây run đã kết thúc (kể cả lỗi): xóa tệp gốc. Nếu tiến trình bị tắt giữa chừng thì tệp
        # vẫn còn để chạy lại lần hai.
        storage.upload_path(self.settings, run_id).unlink(missing_ok=True)
        with Session(self.db) as s:
            if s.get(Run, run_id) is None:
                storage.delete_run_files(self.settings, run_id)

    # ---------- Vòng lặp chính ----------
    def tick(self) -> bool:
        """Xử lý tối đa một run; trả về True nếu có việc."""
        with Session(self.db) as s:
            waiting = s.scalar(select(Run.id).where(Run.status == "queued").limit(1))
        run_id = runs_svc.claim_next(self.db) if waiting else None
        if run_id:
            self.process(run_id)
        return run_id is not None

    def loop(self, stop: threading.Event) -> None:
        while not stop.is_set():
            try:
                busy = self.tick()
                if not busy and time.monotonic() - self._last_cleanup > CLEANUP_EVERY_S:
                    self._last_cleanup = time.monotonic()
                    log.info("Dọn dẹp: xóa %d run quá hạn", cleanup(self.db, self.settings))
            except OperationalError:
                log.warning("Database đang bận, thử lại")
                busy = False
            if not busy:
                stop.wait(POLL_S)


def another_worker_running(db: DbEngine) -> bool:
    """Chỉ cho phép một worker: hai worker sẽ cùng "cứu" run của nhau."""
    with Session(db) as s:
        state = s.get(WorkerState, 1)
    if not state or not state.pid or state.pid == os.getpid() or not psutil.pid_exists(state.pid):
        return False
    try:
        return "worker.main" in " ".join(psutil.Process(state.pid).cmdline())
    except psutil.Error:
        return False


def setup_logging(settings: Settings) -> None:
    handlers = [logging.StreamHandler(),
                RotatingFileHandler(settings.logs_dir / "worker.log", maxBytes=2_000_000, backupCount=3, encoding="utf-8")]
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s", handlers=handlers)


def main() -> int:
    settings = get_settings()
    settings.ensure_dirs()
    setup_logging(settings)
    db = make_engine(settings.database_url)
    if another_worker_running(db):
        log.error("Đã có một worker khác đang chạy")
        return 2
    worker = Worker(settings, db, Engine(settings.registry_path, settings.DEVICE, settings.TORCH_THREADS))
    worker.write_state()                           # ready = False trong lúc nạp mô hình
    requeued, failed = runs_svc.recover_orphans(db)
    for run_id in failed:
        storage.upload_path(settings, run_id).unlink(missing_ok=True)
    if requeued or failed:
        log.info("Run dở dang: %d về hàng đợi, %d thành lỗi", len(requeued), len(failed))
    stop = threading.Event()
    threading.Thread(target=worker.heartbeat_loop, args=(stop,), daemon=True, name="heartbeat").start()
    t0 = time.monotonic()
    worker.warm_up()
    worker.ready = True
    worker.write_state()
    log.info("Sẵn sàng trên %s sau %.0f giây", worker.device_name(), time.monotonic() - t0)
    try:
        worker.loop(stop)
    except KeyboardInterrupt:
        pass
    stop.set()
    return 0


if __name__ == "__main__":
    sys.exit(main())
