"""Cấu hình của LA-CT Web, đọc từ biến môi trường và tệp .env (pydantic-settings).

Đường dẫn tương đối luôn được tính từ kltn/webapp/, không phụ thuộc thư mục đang đứng.
Module này dùng chung cho web và worker nên KHÔNG được import torch.
"""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

# kltn/webapp/
BASE_DIR = Path(__file__).resolve().parents[1]
# kltn/
KLTN_DIR = BASE_DIR.parent
# Gốc repo NCKH-CT-Reconstruction (chứa baselines/ và data/)
REPO_ROOT = KLTN_DIR.parent


class Settings(BaseSettings):
    """Mọi giá trị đều có mặc định chạy được ngay trên laptop."""

    model_config = SettingsConfigDict(env_file=BASE_DIR / ".env", env_file_encoding="utf-8", extra="ignore")

    APP_ENV: str = "local"
    DEVICE: str = "auto"  # auto | cuda | cpu
    DATABASE_URL: str = "sqlite:///./var/app.db"
    DATA_DIR: Path = Path("./var")
    SAMPLES_DIR: Path = Path("./samples")
    MODEL_REGISTRY: Path = Path("../demo/config/models.yaml")
    TORCH_THREADS: int = 4
    MAX_UPLOAD_MB: int = 5
    MAX_QUEUE: int = 20
    MAX_POSTS_PER_MINUTE: int = 10
    RUN_TIMEOUT_S: int = 120
    RETENTION_DAYS: int = 30
    PUBLIC_BASE_URL: str = ""

    @staticmethod
    def _abs(path: Path) -> Path:
        return path if path.is_absolute() else (BASE_DIR / path).resolve()

    @property
    def data_dir(self) -> Path:
        return self._abs(self.DATA_DIR)

    @property
    def runs_dir(self) -> Path:
        """Ảnh kết quả: runs_dir/<run_id>/<tên>.png"""
        return self.data_dir / "runs"

    @property
    def uploads_dir(self) -> Path:
        """Tệp người dùng tải lên, chỉ tồn tại đến khi worker xử lý xong."""
        return self.data_dir / "uploads"

    @property
    def logs_dir(self) -> Path:
        return self.data_dir / "logs"

    @property
    def samples_dir(self) -> Path:
        return self._abs(self.SAMPLES_DIR)

    @property
    def registry_path(self) -> Path:
        return self._abs(self.MODEL_REGISTRY)

    @property
    def upload_examples_dir(self) -> Path:
        """Hai tệp .npy ví dụ có sẵn của app cũ."""
        return KLTN_DIR / "demo" / "samples" / "upload_examples"

    @property
    def database_url(self) -> str:
        """Đổi đường dẫn SQLite tương đối thành tuyệt đối (tính từ kltn/webapp/)."""
        prefix = "sqlite:///"
        if self.DATABASE_URL.startswith(prefix):
            return prefix + self._abs(Path(self.DATABASE_URL[len(prefix):])).as_posix()
        return self.DATABASE_URL

    @property
    def max_upload_bytes(self) -> int:
        return self.MAX_UPLOAD_MB * 1024 * 1024

    def ensure_dirs(self) -> None:
        for path in (self.data_dir, self.runs_dir, self.uploads_dir, self.logs_dir):
            path.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    return Settings()
