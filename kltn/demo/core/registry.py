"""
Module đọc tệp cấu hình registry mô hình (config/models.yaml) và kiểm tra đường dẫn checkpoint.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import yaml

# Thư mục gốc của repository NCKH-CT-Reconstruction
REPO_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class ModelEntry:
    """
    Mô tả một mục mô hình trong registry theo từng góc quét.
    """

    cls: str | type
    ckpt: Optional[Path]
    train_job: Optional[str] = None
    test_job: Optional[str] = None
    overrides: dict[str, Any] = field(default_factory=dict)
    sha256: Optional[str] = None
    stub: bool = False
    csv_method: Optional[str] = None

    @property
    def is_available(self) -> bool:
        """
        Trả về True nếu mô hình có checkpoint hợp lệ hoặc được đánh dấu là stub không cần checkpoint.
        """
        return self.stub or (self.ckpt is not None)

    @property
    def status_text(self) -> str:
        """
        Nhãn trạng thái hiển thị trên giao diện người dùng.
        """
        if self.stub:
            return "Stub (kiểm thử)"
        return "Sẵn sàng" if self.ckpt is not None else "Chưa có checkpoint"


@dataclass(frozen=True)
class RegistryConfig:
    """
    Cấu hình tổng thể đọc từ models.yaml gồm samples_root và bảng angles.
    """

    samples_root: Path
    angles: dict[int, dict[str, ModelEntry]]


def _resolve_path(raw_path: str, yaml_dir: Path) -> Path:
    """
    Phân giải đường dẫn tương đối theo thư mục gốc repo trước, sau đó mới tới thư mục chứa file YAML.
    """
    p = Path(raw_path)
    if p.is_absolute():
        return p

    repo_candidate = (REPO_ROOT / p).resolve()
    if repo_candidate.exists():
        return repo_candidate

    yaml_candidate = (yaml_dir / p).resolve()
    if yaml_candidate.exists():
        return yaml_candidate

    return repo_candidate


def load_registry_config(path: Path | str) -> RegistryConfig:
    """
    Đọc đầy đủ cấu hình registry từ tệp YAML; kiểm tra tệp checkpoint tồn tại nếu ckpt khác null.
    """
    yaml_path = Path(path)
    if not yaml_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy tệp cấu hình registry: {yaml_path}")

    raw = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
    yaml_dir = yaml_path.resolve().parent

    samples_raw = raw.get("samples_root", "demo/samples")
    samples_root = _resolve_path(str(samples_raw), yaml_dir)

    angles_raw = raw.get("angles", {})
    angles: dict[int, dict[str, ModelEntry]] = {}

    for angle_key, methods_dict in angles_raw.items():
        angle_int = int(angle_key)
        angles[angle_int] = {}
        for method_name, item in (methods_dict or {}).items():
            ckpt_raw = item.get("ckpt")
            ckpt_path: Optional[Path] = None
            if ckpt_raw is not None:
                resolved_ckpt = _resolve_path(str(ckpt_raw), yaml_dir)
                if not resolved_ckpt.is_file():
                    raise FileNotFoundError(
                        f"Không tìm thấy tệp checkpoint '{ckpt_raw}' "
                        f"(đường dẫn kiểm tra: '{resolved_ckpt}') cho mô hình '{method_name}' góc {angle_int}°."
                    )
                ckpt_path = resolved_ckpt

            angles[angle_int][method_name] = ModelEntry(
                cls=item["class"],
                ckpt=ckpt_path,
                train_job=item.get("train_job"),
                test_job=item.get("test_job"),
                overrides=dict(item.get("overrides") or {}),
                sha256=item.get("sha256"),
                stub=bool(item.get("stub", False)),
                csv_method=item.get("csv_method"),
            )

    return RegistryConfig(samples_root=samples_root, angles=angles)


def load_registry(path: Path | str) -> dict[int, dict[str, ModelEntry]]:
    """
    Hợp đồng chuẩn: đọc tệp YAML và trả về dict[angle][method] -> ModelEntry.
    """
    return load_registry_config(path).angles
