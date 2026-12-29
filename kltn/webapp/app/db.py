"""Kết nối database (SQLite chế độ WAL, đổi sang PostgreSQL được qua DATABASE_URL)."""

from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import Engine, create_engine, event
from sqlalchemy.orm import Session


def utcnow() -> datetime:
    """Giờ UTC không kèm múi giờ, thống nhất cho mọi cột DATETIME."""
    return datetime.now(timezone.utc).replace(tzinfo=None)


def make_engine(url: str) -> Engine:
    is_sqlite = url.startswith("sqlite")
    engine = create_engine(url, connect_args={"timeout": 5, "check_same_thread": False} if is_sqlite else {})
    if is_sqlite:
        @event.listens_for(engine, "connect")
        def _pragmas(conn, _record):
            cur = conn.cursor()
            cur.execute("PRAGMA journal_mode=WAL")    # web đọc được trong lúc worker ghi
            cur.execute("PRAGMA busy_timeout=5000")
            cur.execute("PRAGMA foreign_keys=ON")     # để xóa run kéo theo run_results
            cur.close()
    return engine


@contextmanager
def write_tx(engine: Engine) -> Iterator[Session]:
    """Giao dịch ghi. Trên SQLite lấy khóa ghi ngay từ đầu để "kiểm tra rồi ghi" không bị chen ngang."""
    with engine.connect() as conn:
        if engine.dialect.name == "sqlite":
            conn.exec_driver_sql("BEGIN IMMEDIATE")
        with Session(bind=conn, expire_on_commit=False) as session:
            try:
                yield session
                session.commit()
                conn.commit()
            except BaseException:
                session.rollback()
                conn.rollback()
                raise


def migrate(url: str) -> None:
    """Đưa database lên cấu trúc mới nhất (tương đương `alembic upgrade head`)."""
    from alembic import command
    from alembic.config import Config

    if url.startswith("sqlite:///"):
        Path(url[len("sqlite:///"):]).parent.mkdir(parents=True, exist_ok=True)
    base = Path(__file__).resolve().parents[1]
    cfg = Config()
    cfg.set_main_option("script_location", str(base / "alembic").replace("%", "%%"))
    cfg.attributes["url"] = url
    command.upgrade(cfg, "head")
