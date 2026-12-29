"""U-10, U-11, U-12, U-14: vòng đời của run và dọn dẹp."""

from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
import os
import time

from sqlalchemy.orm import Session

from app.db import make_engine, utcnow
from app.models import Run, WorkerState
from app.services import runs as svc
from app.services import storage
from app.services.cleanup import cleanup


def status(db, run_id):
    with Session(db) as s:
        run = s.get(Run, run_id)
        return run and run.status


def test_u10_transitions(db, make_run):
    rid = make_run()
    assert not svc.set_status(db, rid, "done")            # chưa chạy thì không thể xong
    assert svc.set_status(db, rid, "running")
    assert svc.set_status(db, rid, "done")
    for new in ("running", "queued", "failed", "partial"):
        assert not svc.set_status(db, rid, new)
    assert status(db, rid) == "done"


def test_u11_each_run_claimed_once(settings, db, make_run):
    ids = [make_run(created_at=utcnow() + timedelta(milliseconds=i)) for i in range(20)]
    other = make_engine(settings.database_url)            # kết nối thứ hai, như hai tiến trình
    try:
        with ThreadPoolExecutor(8) as ex:
            got = list(ex.map(lambda i: svc.claim_next(db if i % 2 else other), range(30)))
    finally:
        other.dispose()
    claimed = [g for g in got if g]
    assert sorted(claimed) == sorted(ids) and len(set(claimed)) == 20


def test_u11_oldest_first(db, make_run):
    newer = make_run(created_at=utcnow())
    older = make_run(created_at=utcnow() - timedelta(minutes=5))
    assert [svc.claim_next(db), svc.claim_next(db), svc.claim_next(db)] == [older, newer, None]


def test_u12_worker_crash(db, make_run):
    rid = make_run()
    svc.claim_next(db)
    assert svc.recover_orphans(db) == ([rid], [])
    assert status(db, rid) == "queued"
    assert svc.claim_next(db) == rid
    assert svc.recover_orphans(db) == ([], [rid])
    with Session(db) as s:
        run = s.get(Run, rid)
        assert run.status == "failed" and run.error_message and run.finished_at


def test_restart_is_not_ready_until_model_loaded(db):
    """Tắt rồi bật lại ngay: heartbeat của worker cũ còn mới nhưng app chưa được báo sẵn sàng."""
    with Session(db) as s:
        s.merge(WorkerState(id=1, ready=True, heartbeat_at=utcnow()))
        s.commit()
        assert svc.worker_alive(s)[0]
    svc.forget_worker(db)
    with Session(db) as s:
        assert not svc.worker_alive(s)[0]


def test_u14_cleanup(settings, db, make_run):
    old, new = utcnow() - timedelta(days=31), utcnow() - timedelta(days=29)
    gone = make_run(status="done", created_at=old)
    keep = make_run(status="done", created_at=new)
    waiting = make_run(status="queued", created_at=old)
    for rid in (gone, keep, waiting):
        storage.run_dir(settings, rid).mkdir()
        (storage.run_dir(settings, rid) / "gt.png").write_bytes(b"x")
    stale = settings.uploads_dir / "bo-quen.bin"
    active = storage.upload_path(settings, waiting)
    fresh = settings.uploads_dir / "moi.bin"
    for path in (stale, active, fresh):
        path.write_bytes(b"x")
    for path in (stale, active):
        os.utime(path, (time.time() - 7200,) * 2)
    assert cleanup(db, settings) == 1
    assert status(db, gone) is None and status(db, keep) == "done" and status(db, waiting) == "queued"
    assert not storage.run_dir(settings, gone).exists() and storage.run_dir(settings, keep).exists()
    assert not stale.exists() and active.exists() and fresh.exists()
