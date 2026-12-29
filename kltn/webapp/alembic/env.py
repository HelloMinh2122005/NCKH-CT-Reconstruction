"""Môi trường Alembic: chỉ chạy trực tiếp trên database (online)."""

from alembic import context

from app.config import get_settings
from app.db import make_engine
from app.models import Base

# app.db.migrate() truyền sẵn URL (dùng trong test); chạy tay thì lấy từ cấu hình
url = context.config.attributes.get("url") or get_settings().database_url
engine = make_engine(url)

with engine.connect() as connection:
    # render_as_batch: SQLite không sửa cột trực tiếp được nên Alembic phải tạo lại bảng
    context.configure(connection=connection, target_metadata=Base.metadata, render_as_batch=True)
    with context.begin_transaction():
        context.run_migrations()
engine.dispose()
