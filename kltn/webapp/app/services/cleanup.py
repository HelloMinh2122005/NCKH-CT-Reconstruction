"""Dọn dẹp hằng ngày: run quá hạn, tệp tải lên bị bỏ lại, thư mục ảnh không còn run."""

from datetime import datetime, timedelta
import time

from sqlalchemy import Engine, delete, select

from app.config import Settings
from app.db import utcnow, write_tx
from app.models import PostLog, Run
from app.services import storage
from app.services.runs import ACTIVE

ORPHAN_AGE_S = 3600


def cleanup(engine: Engine, settings: Settings, now: datetime | None = None) -> int:
    """Trả về số run đã xóa. Run đang chờ hoặc đang chạy không bao giờ bị xóa."""
    now = now or utcnow()
    with write_tx(engine) as s:
        old = list(s.scalars(select(Run.id).where(
            Run.created_at < now - timedelta(days=settings.RETENTION_DAYS), Run.status.not_in(ACTIVE))))
        s.execute(delete(Run).where(Run.id.in_(old)))
        s.execute(delete(PostLog).where(PostLog.created_at < now - timedelta(days=1)))
        known = set(s.scalars(select(Run.id)))
        active = set(s.scalars(select(Run.id).where(Run.status.in_(ACTIVE))))
    for run_id in old:
        storage.delete_run_files(settings, run_id)

    limit = time.time() - ORPHAN_AGE_S
    for path in settings.uploads_dir.glob("*"):
        if path.stem not in active and path.stat().st_mtime < limit:
            path.unlink(missing_ok=True)
    for path in settings.runs_dir.glob("*"):
        if path.name not in known and storage.valid_run_id(path.name) and path.stat().st_mtime < limit:
            storage.delete_run_files(settings, path.name)
    return len(old)
