"""INT-04, 05, 07, 08, 09, 10, 11: chạy qua đúng worker với mô hình thật, database tạm."""

import hashlib
import os
import subprocess
import sys
import time
import urllib.request

import numpy as np
from PIL import Image
import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models import Run, RunResult
from app.services import storage
from tests.conftest import KLTN, WEBAPP
from tests.integration.reference_data import LEGACY, TOL_PSNR, TOL_SSIM, sample_rows, samples_ref

pytestmark = pytest.mark.real
KEY = {"FBP": "fbp", "LEARN": "learn", "SOLAR_DualMamba": "solar"}


@pytest.fixture
def worker(settings, db, engine):
    """Worker thật, nhưng đọc 100 lát từ thư mục samples/ thật."""
    from worker.main import Worker

    settings.SAMPLES_DIR = WEBAPP / "samples"
    return Worker(settings, db, engine)


def read(db, run_id):
    with Session(db) as s:
        run = s.get(Run, run_id)
        rows = {(r.angle, r.method): r for r in s.scalars(select(RunResult).where(RunResult.run_id == run_id))}
        s.expunge_all()
    return run, rows


def assert_matches_ref(rows, name):
    for (file, angle, method), (psnr, ssim) in samples_ref().items():
        if file == name:
            r = rows[angle, KEY[method]]
            assert abs(r.psnr - psnr) <= TOL_PSNR and abs(r.ssim - ssim) <= TOL_SSIM


def test_int04_sample_through_worker(worker, db, settings, make_run):
    name = sample_rows()[0]["file"]
    rid = make_run(sample_id=name[:-4])
    assert worker.tick() and not worker.tick()
    run, rows = read(db, rid)
    assert run.status == "done" and run.finished_at and len(rows) == 6
    assert_matches_ref(rows, name)
    assert storage.existing_images(settings, rid) == storage.IMAGE_NAMES
    assert all(r.device_name and r.seconds > 0 for r in rows.values())
    assert rows[90, "learn"].checkpoint_sha256 and rows[90, "fbp"].checkpoint_sha256 is None


def test_int05_npy_through_worker(worker, db, settings, make_run):
    from worker.render import to_uint8

    data = (KLTN / "demo/samples/upload_examples/L058_00000022_120.npy").read_bytes()
    rid = make_run(input_kind="npy", npy_angle=120, split_label="unknown")
    upload = storage.upload_path(settings, rid)
    upload.write_bytes(data)
    worker.tick()
    run, rows = read(db, rid)
    assert run.status == "done" and set(rows) == {(120, "fbp"), (120, "learn"), (120, "solar")}
    assert all(r.psnr is r.ssim is r.rmse is None for r in rows.values())
    assert not upload.exists()                                   # tệp gốc phải bị xóa ngay
    # Ảnh phải là đúng lát mẫu: PSNR giữa PNG và ảnh gốc gần bằng số của khóa luận
    gt = np.load(KLTN / "demo/samples/120/gt/L058_FD_3_1.CT.00000022.npy").squeeze()
    png = np.asarray(Image.open(storage.run_dir(settings, rid) / "120_solar.png")).astype(float)
    psnr = 10 * np.log10(255 ** 2 / np.mean((png - to_uint8(gt)) ** 2))
    assert abs(psnr - LEGACY["L058_FD_3_1.CT.00000022", 120, "SOLAR_DualMamba"][0]) < 0.5


@pytest.mark.network
def test_int07_real_raw_projection(settings):
    """Tải một tệp chiếu thô thật của L058, không lưu vào repo."""
    import re

    from app.errors import AppError
    from app.services import intake
    from app.services.catalog import Catalog

    base = "https://idc-open-data.s3.amazonaws.com/"
    listing = urllib.request.urlopen(
        f"{base}?list-type=2&max-keys=1&prefix=60dca12b-175f-4ad5-92e2-90ac59e6c691/", timeout=30).read().decode()
    data = urllib.request.urlopen(base + re.search(r"<Key>([^<]+)</Key>", listing)[1], timeout=60).read()
    with pytest.raises(AppError) as exc:
        intake.inspect_upload(data, Catalog(settings))
    assert exc.value.code == "RAW_PROJECTION"


def test_bad_file_fails_cleanly(worker, db, settings, make_run):
    rid = make_run(input_kind="dicom", split_label="unknown")
    storage.upload_path(settings, rid).write_bytes(b"hong")
    worker.tick()
    run, rows = read(db, rid)
    assert run.status == "failed" and run.error_message and not rows
    assert not storage.upload_path(settings, rid).exists()


def test_one_method_error_gives_partial(worker, db, make_run, monkeypatch):
    """Một phương pháp lỗi trên CPU: run thành partial, các phương pháp khác vẫn có kết quả."""
    from worker import engine as mod

    if worker.engine.device != "cpu":
        pytest.skip("Trên GPU thì lỗi dẫn tới chuyển sang CPU, xem INT-11")
    real = mod.run_method

    def broken(method, *a, **kw):
        if method == "LEARN":
            raise RuntimeError("lỗi giả lập")
        return real(method, *a, **kw)

    monkeypatch.setattr(mod, "run_method", broken)
    rid = make_run(sample_id=sample_rows()[0]["file"][:-4])
    worker.tick()
    run, rows = read(db, rid)
    assert run.status == "partial"
    assert {k: r.status for k, r in rows.items()} == {(a, m): "failed" if m == "learn" else "done"
                                                      for a in (90, 120) for m in storage.METHOD_KEYS}


def test_deadline_marks_remaining(worker, db, settings, make_run):
    settings.RUN_TIMEOUT_S = -1
    rid = make_run(sample_id=sample_rows()[0]["file"][:-4])
    worker.tick()
    run, rows = read(db, rid)
    assert run.status == "failed" and len(rows) == 6


def test_run_deleted_while_running(worker, db, settings, make_run, monkeypatch):
    from app.db import write_tx

    rid = make_run(sample_id=sample_rows()[0]["file"][:-4])
    save = worker._save

    def delete_then_save(*a):
        with write_tx(db) as s:
            if run := s.get(Run, rid):
                s.delete(run)
        save(*a)

    monkeypatch.setattr(worker, "_save", delete_then_save)
    worker.tick()
    assert read(db, rid) == (None, {}) and not storage.run_dir(settings, rid).exists()


def test_int11_gpu_failure_falls_back(settings, db, make_run, monkeypatch):
    """GPU hỏng giữa run: chuyển hẳn sang CPU, run vẫn done và ghi đúng thiết bị."""
    import torch

    if not torch.cuda.is_available():
        pytest.skip("Máy không có GPU")
    from worker import engine as mod
    from worker.main import Worker

    settings.SAMPLES_DIR = WEBAPP / "samples"
    eng = mod.Engine(KLTN / "demo/config/models.yaml", "cuda", 4)
    eng.load()
    real = mod.run_method

    def flaky(method, *a, **kw):
        if method == "SOLAR_DualMamba" and kw["device"].startswith("cuda"):
            raise torch.cuda.OutOfMemoryError("CUDA out of memory (giả lập)")
        return real(method, *a, **kw)

    monkeypatch.setattr(mod, "run_method", flaky)
    name = sample_rows()[0]["file"]
    rid = make_run(sample_id=name[:-4])
    Worker(settings, db, eng).tick()
    run, rows = read(db, rid)
    assert run.status == "done" and len(rows) == 6 and eng.device == "cpu"
    assert {r.device_name for r in rows.values()} == {"CPU"}
    assert_matches_ref(rows, name)


def test_int10_cpu_without_astra():
    """Chặn import astra: đường CPU vẫn phải khớp số khóa luận (4 lát, mỗi bệnh nhân một lát)."""
    code = (
        "import sys; sys.modules['astra'] = None\n"
        "import pytest; sys.exit(pytest.main(['-q', 'tests/integration/test_reference.py', '-k',"
        " 'int02 and (L058_FD_3_1.CT.00000022 or L064_FD_3_1.CT.00000022 or L094_FD_3_1.CT.00000095 or L107_FD_3_1.CT.00000021)']))"
    )
    env = {**os.environ, "DEVICE": "cpu", "PYTHONUTF8": "1"}
    env.pop("PYTEST_XDIST_WORKER", None)
    out = subprocess.run([sys.executable, "-c", code], cwd=WEBAPP, env=env, capture_output=True, text=True, timeout=300)
    assert out.returncode == 0 and "4 passed" in out.stdout, out.stdout[-2000:]


@pytest.mark.perf
def test_int08_int09_time_and_memory(worker, db, make_run):
    """20 run liên tiếp: thời gian mỗi run, đỉnh RAM/VRAM và không tăng dần. Phải chạy một mình."""
    import psutil
    import torch

    proc, times, rss = psutil.Process(), [], []
    names = [r["file"][:-4] for r in sample_rows()[:20]]
    worker.engine.load() if not worker.engine.models else None
    for name in names:
        make_run(sample_id=name)
        t0 = time.perf_counter()
        assert worker.tick()
        times.append(time.perf_counter() - t0)
        rss.append(proc.memory_info().rss / 1e9)
    gpu = torch.cuda.max_memory_reserved() / 1e9 if worker.engine.device != "cpu" else 0
    print(f"\nPERF {worker.device_name()} | run đầu {times[0]:.2f}s, trung vị {sorted(times)[10]:.2f}s, chậm nhất {max(times):.2f}s"
          f" | RAM đầu {rss[0]:.2f} GB, cuối {rss[-1]:.2f} GB, đỉnh {max(rss):.2f} GB | VRAM {gpu:.2f} GB")
    assert max(times[1:]) <= 15
    assert rss[-1] - rss[4] < 0.2, rss
    if worker.engine.device == "cpu":
        assert max(rss) <= 2.5
    else:
        assert gpu < 6


def test_cuda_compat_is_the_handover_copy():
    """cuda_compat.py phải giữ nguyên bản đã kiểm chứng."""
    digest = hashlib.sha256((WEBAPP / "worker/cuda_compat.py").read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    assert digest == "b0003460f83fcf4267a60c48e4334777c3d13ca690c0d09caa9780b709618752"
