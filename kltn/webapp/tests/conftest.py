"""Fixture dùng chung. Test cần mô hình/dữ liệu thật mang nhãn `real`."""

import os
from pathlib import Path
import sys

import pytest

WEBAPP = Path(__file__).resolve().parents[1]
KLTN = WEBAPP.parent
REPO = KLTN.parent
for p in (REPO, KLTN, WEBAPP):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


FAKE_PATIENTS = {"1.2.3.58": ("L058", "test"), "1.2.3.110": ("L110", "val"), "1.2.3.143": ("L143", "train")}


@pytest.fixture
def settings(tmp_path):
    """Cấu hình trỏ vào thư mục tạm, với danh sách 100 lát giả (không cần dữ liệu thật)."""
    import json

    from PIL import Image

    from app.config import Settings

    samples = tmp_path / "samples"
    (samples / "dicom").mkdir(parents=True)
    lines = ["file,patient,split,instance_number,slices_in_series,manufacturer,series_uid,sha256,source_url"]
    lines += [f"L{200 + i // 3}_{i:04d}.dcm,L{200 + i // 3},ext40,{i},210,X,1.2.{i},{'0' * 64},http://x/{i}" for i in range(100)]
    (samples / "manifest.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (samples / "patients_split.json").write_text(json.dumps(
        {"series": {uid: {"patient": p, "split": s} for uid, (p, s) in FAKE_PATIENTS.items()}}), encoding="utf-8")
    Image.new("RGB", (1280, 1280)).save(samples / "thumbs.webp")
    s = Settings(_env_file=None, DATA_DIR=tmp_path / "var", SAMPLES_DIR=samples,
                 DATABASE_URL=f"sqlite:///{(tmp_path / 'var' / 'app.db').as_posix()}")
    s.ensure_dirs()
    return s


@pytest.fixture
def db(settings):
    from app.db import make_engine, migrate

    migrate(settings.database_url)
    engine = make_engine(settings.database_url)
    yield engine
    engine.dispose()


@pytest.fixture
def make_run(db):
    """Ghi thẳng một run vào database."""
    import uuid

    from app.db import write_tx
    from app.models import Run

    def _make(**kw) -> str:
        run = Run(**{"id": str(uuid.uuid4()), "owner_id": str(uuid.uuid4()), "status": "queued", "attempts": 0,
                     "input_kind": "sample", "input_name": "L200 · lát 1", "split_label": "ext40", **kw})
        with write_tx(db) as s:
            s.add(run)
        return run.id

    return _make


def real_data_missing() -> str | None:
    need = [KLTN / "demo/checkpoints", KLTN / "demo/samples/manifest.csv", WEBAPP / "samples/manifest.csv"]
    miss = [str(p) for p in need if not p.exists()]
    return "Thiếu dữ liệu thật: " + ", ".join(miss) if miss else None


def pytest_collection_modifyitems(config, items):
    """Thiếu dữ liệu thì bỏ qua test `real`, nhưng ở bước phát hành (REQUIRE_REAL=1) thì để test lỗi."""
    reason = real_data_missing()
    if reason and os.environ.get("REQUIRE_REAL") != "1":
        for item in items:
            if "real" in item.keywords:
                item.add_marker(pytest.mark.skip(reason=reason))
