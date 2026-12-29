"""Các bảng của app. Đổi cấu trúc bảng chỉ qua Alembic."""

from datetime import datetime

from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Index, Integer, String, UniqueConstraint
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

from app.db import utcnow


class Base(DeclarativeBase):
    pass


class Run(Base):
    """Một lần chạy; bảng này cũng chính là hàng đợi của worker."""

    __tablename__ = "runs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)          # UUID4, dùng trong link
    owner_id: Mapped[str] = mapped_column(String(36), index=True)          # từ cookie ẩn danh
    status: Mapped[str] = mapped_column(String(16), index=True, default="queued")
    attempts: Mapped[int] = mapped_column(Integer, default=0)              # số lần worker đã nhận run này
    input_kind: Mapped[str] = mapped_column(String(16))                    # sample | dicom | npy
    input_name: Mapped[str] = mapped_column(String(120))
    input_sha256: Mapped[str | None] = mapped_column(String(64))
    sample_id: Mapped[str | None] = mapped_column(String(64))
    npy_angle: Mapped[int | None] = mapped_column(Integer)
    patient_code: Mapped[str | None] = mapped_column(String(16))
    split_label: Mapped[str] = mapped_column(String(16), default="unknown")
    error_code: Mapped[str | None] = mapped_column(String(32))
    error_message: Mapped[str | None] = mapped_column(String(300))
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, index=True)
    started_at: Mapped[datetime | None] = mapped_column(DateTime)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime)
    app_version: Mapped[str | None] = mapped_column(String(40))


class RunResult(Base):
    """Kết quả của một phương pháp ở một góc."""

    __tablename__ = "run_results"
    __table_args__ = (UniqueConstraint("run_id", "angle", "method"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    run_id: Mapped[str] = mapped_column(ForeignKey("runs.id", ondelete="CASCADE"), index=True)
    angle: Mapped[int] = mapped_column(Integer)
    method: Mapped[str] = mapped_column(String(32))                        # khóa ngắn: fbp | learn | solar
    status: Mapped[str] = mapped_column(String(16))                        # done | failed
    psnr: Mapped[float | None] = mapped_column(Float)                      # NULL khi không có ảnh gốc
    ssim: Mapped[float | None] = mapped_column(Float)
    rmse: Mapped[float | None] = mapped_column(Float)
    seconds: Mapped[float | None] = mapped_column(Float)
    device_name: Mapped[str | None] = mapped_column(String(100))
    checkpoint_sha256: Mapped[str | None] = mapped_column(String(64))
    error_message: Mapped[str | None] = mapped_column(String(300))


class WorkerState(Base):
    """Đúng một dòng (id = 1)."""

    __tablename__ = "worker_state"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    ready: Mapped[bool] = mapped_column(Boolean, default=False)
    heartbeat_at: Mapped[datetime | None] = mapped_column(DateTime)
    current_run_id: Mapped[str | None] = mapped_column(String(36))
    pid: Mapped[int | None] = mapped_column(Integer)
    device: Mapped[str | None] = mapped_column(String(100))


class PostLog(Base):
    """Nhật ký POST /api/runs để giới hạn số lần mỗi phút theo trình duyệt."""

    __tablename__ = "post_log"
    __table_args__ = (Index("ix_post_log_owner_time", "owner_id", "created_at"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    owner_id: Mapped[str] = mapped_column(String(36))
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)
