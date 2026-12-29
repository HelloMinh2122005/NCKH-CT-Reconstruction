"""Vòng đời của run: tạo, xếp hàng, nhận việc, đổi trạng thái, đọc lại."""

from datetime import timedelta

from sqlalchemy import Engine, delete, func, or_, select, text, update
from sqlalchemy.orm import Session

from app.config import Settings
from app.db import utcnow, write_tx
from app.errors import AppError
from app.models import PostLog, Run, RunResult, WorkerState

ACTIVE = ("queued", "running")
FINAL = ("done", "partial", "failed")
# Các bước chuyển hợp lệ; trạng thái cuối không bao giờ quay lại. running → queued chỉ khi worker chết giữa chừng
TRANSITIONS: dict[str, tuple[str, ...]] = {
    "queued": ("running",),
    "running": ("done", "partial", "failed", "queued"),
    "done": (), "partial": (), "failed": (),
}
MAX_ATTEMPTS = 2
HEARTBEAT_MAX_AGE_S = 30


# ---------- Phía web ----------
def register_post(engine: Engine, settings: Settings, owner_id: str) -> None:
    """Đếm số lần POST trong một phút theo trình duyệt (không theo IP: cả phòng có thể chung một IP)."""
    with write_tx(engine) as s:
        since = utcnow() - timedelta(minutes=1)
        n = s.scalar(select(func.count()).select_from(PostLog)
                     .where(PostLog.owner_id == owner_id, PostLog.created_at > since))
        if n >= settings.MAX_POSTS_PER_MINUTE:
            raise AppError("RATE_LIMITED")
        s.add(PostLog(owner_id=owner_id))


def check_capacity(s: Session, settings: Settings, owner_id: str) -> None:
    mine = s.scalar(select(Run.id).where(Run.owner_id == owner_id, Run.status.in_(ACTIVE)).limit(1))
    if mine:
        raise AppError("BUSY", run_url=f"/runs/{mine}")
    queued = s.scalar(select(func.count()).select_from(Run).where(Run.status == "queued"))
    if queued >= settings.MAX_QUEUE:
        raise AppError("QUEUE_FULL")


def create_run(engine: Engine, settings: Settings, run: Run) -> None:
    """Kiểm tra giới hạn và ghi run trong cùng một giao dịch, để hai yêu cầu cùng lúc không lọt cả hai."""
    with write_tx(engine) as s:
        check_capacity(s, settings, run.owner_id)
        s.add(run)


def queue_position(s: Session, run: Run) -> int:
    """Vị trí trong hàng, tính cả run đang chạy; 1 nghĩa là tới lượt ngay."""
    ahead = s.scalar(
        select(func.count()).select_from(Run).where(or_(
            Run.status == "running",
            (Run.status == "queued") & or_(
                Run.created_at < run.created_at,
                (Run.created_at == run.created_at) & (Run.id < run.id)),
        )))
    return ahead + 1


def list_runs(s: Session, owner_id: str, page: int, size: int = 20) -> tuple[list[Run], int]:
    total = s.scalar(select(func.count()).select_from(Run).where(Run.owner_id == owner_id))
    rows = s.scalars(select(Run).where(Run.owner_id == owner_id)
                     .order_by(Run.created_at.desc(), Run.id.desc()).offset((page - 1) * size).limit(size))
    return list(rows), total


def delete_run(engine: Engine, run_id: str, owner_id: str) -> None:
    with write_tx(engine) as s:
        run = s.get(Run, run_id)
        if run is None:
            raise AppError("NOT_FOUND")
        if run.owner_id != owner_id:
            raise AppError("FORBIDDEN")
        s.execute(delete(Run).where(Run.id == run_id))


def worker_alive(s: Session) -> tuple[bool, WorkerState | None]:
    """Worker sẵn sàng khi đã nạp xong mô hình và heartbeat dưới 30 giây."""
    state = s.get(WorkerState, 1)
    fresh = bool(state and state.heartbeat_at
                 and utcnow() - state.heartbeat_at < timedelta(seconds=HEARTBEAT_MAX_AGE_S))
    return bool(fresh and state.ready), state


def forget_worker(engine: Engine) -> None:
    """Gọi trước khi bật worker: bỏ trạng thái sẵn sàng của lần chạy trước, vì heartbeat cũ còn hiệu lực 30 giây."""
    with write_tx(engine) as s:
        s.execute(update(WorkerState).values(ready=False))


# ---------- Phía worker ----------
def claim_next(engine: Engine) -> str | None:
    """Nhận run cũ nhất bằng MỘT câu UPDATE, nên hai kết nối không thể nhận cùng một run."""
    with write_tx(engine) as s:
        return s.execute(text(
            "UPDATE runs SET status = 'running', started_at = :now, attempts = attempts + 1 "
            "WHERE status = 'queued' AND id = (SELECT id FROM runs WHERE status = 'queued' "
            "ORDER BY created_at, id LIMIT 1) RETURNING id"), {"now": utcnow().isoformat(" ")}).scalar()


def set_status(engine: Engine, run_id: str, new: str, **fields) -> bool:
    """Đổi trạng thái nếu bước chuyển hợp lệ; trả về False khi run đã bị xóa hoặc không được phép chuyển."""
    sources = [old for old, news in TRANSITIONS.items() if new in news]
    with write_tx(engine) as s:
        res = s.execute(update(Run).where(Run.id == run_id, Run.status.in_(sources)).values(status=new, **fields))
        return res.rowcount == 1


def finish_failed(engine: Engine, run_id: str, code: str, message: str) -> bool:
    return set_status(engine, run_id, "failed", error_code=code, error_message=message, finished_at=utcnow())


def recover_orphans(engine: Engine) -> tuple[list[str], list[str]]:
    """Run đang chạy dở khi worker chết: lần đầu trả về hàng đợi, lần sau đánh dấu lỗi."""
    requeued, failed = [], []
    with write_tx(engine) as s:
        for run in s.scalars(select(Run).where(Run.status == "running")).all():
            s.execute(delete(RunResult).where(RunResult.run_id == run.id))
            if run.attempts < MAX_ATTEMPTS:
                run.status, run.started_at = "queued", None
                requeued.append(run.id)
            else:
                run.status, run.finished_at = "failed", utcnow()
                run.error_code, run.error_message = "WORKER_CRASHED", "Hệ thống gặp sự cố khi xử lý. Hãy chạy lại."
                failed.append(run.id)
    return requeued, failed
