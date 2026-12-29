"""Đường dẫn và tệp trên đĩa. Tên ảnh theo danh sách cố định, run_id phải là UUID."""

from pathlib import Path
import shutil
import uuid

from app.config import Settings

ANGLES = (90, 120)
METHOD_KEYS = ("fbp", "learn", "solar")

IMAGE_NAMES = frozenset(
    ["gt.png"]
    + [f"{a}_sino_{s}.png" for a in ANGLES for s in ("in", "solar")]
    + [f"{a}_{m}{suffix}.png" for a in ANGLES for m in METHOD_KEYS for suffix in ("", "_err")]
)


def valid_run_id(run_id: str) -> bool:
    try:
        return str(uuid.UUID(run_id)) == run_id
    except ValueError:
        return False


def run_dir(settings: Settings, run_id: str) -> Path:
    if not valid_run_id(run_id):
        raise ValueError("run_id không hợp lệ")
    return settings.runs_dir / run_id


def upload_path(settings: Settings, run_id: str) -> Path:
    """Tệp tải lên lưu theo mã run, không dùng tên của người dùng."""
    if not valid_run_id(run_id):
        raise ValueError("run_id không hợp lệ")
    return settings.uploads_dir / f"{run_id}.bin"


def existing_images(settings: Settings, run_id: str) -> set[str]:
    path = run_dir(settings, run_id)
    return {p.name for p in path.iterdir()} & IMAGE_NAMES if path.is_dir() else set()


def delete_run_files(settings: Settings, run_id: str) -> None:
    shutil.rmtree(run_dir(settings, run_id), ignore_errors=True)
    upload_path(settings, run_id).unlink(missing_ok=True)
