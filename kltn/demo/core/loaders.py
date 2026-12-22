"""
Module nạp mô hình từ checkpoint PyTorch Lightning, kiểm tra SHA-256 và góc quét,
đồng thời tự động ép scan_impl='python' cho SOLAR khi máy không có mamba_ssm.
"""

from contextlib import contextmanager
import hashlib
import importlib
import inspect
import math
from pathlib import Path
import threading
from typing import Iterator

import torch
import torch.nn as nn

from demo.core.operators import angle_bounds_rad, force_astra_device, resolve_device
from demo.core.registry import ModelEntry
from demo.core.stub import StubModel

# Khóa bảo vệ khi tạm đặt weights_only=False cho torch.load trong PyTorch 2.6+
_TORCH_LOAD_LOCK = threading.Lock()


def has_mamba_ssm() -> bool:
    """
    Kiểm tra thư viện mamba_ssm.ops.selective_scan_interface.selective_scan_fn có khả dụng không.
    """
    try:
        from mamba_ssm.ops.selective_scan_interface import selective_scan_fn
        return selective_scan_fn is not None
    except ImportError:
        return False


def compute_file_sha256(file_path: Path) -> str:
    """
    Tính mã băm SHA-256 cho tệp checkpoint để xác thực nguồn gốc trước khi nạp trọng số.
    """
    hasher = hashlib.sha256()
    with file_path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def _resolve_model_class(cls_ref: str | type) -> type:
    """
    Chuyển chuỗi đường dẫn lớp (ví dụ 'baselines.LEARN.models.LEARN_LA') thành đối tượng lớp Python.
    """
    if isinstance(cls_ref, type):
        return cls_ref
    if not isinstance(cls_ref, str) or "." not in cls_ref:
        raise ValueError(f"Đường dẫn lớp mô hình không hợp lệ: {cls_ref!r}")
    module_path, class_name = cls_ref.rsplit(".", 1)
    module = importlib.import_module(module_path)
    return getattr(module, class_name)


@contextmanager
def _torch_load_compat() -> Iterator[None]:
    """
    Tương thích PyTorch 2.6+: bảo đảm lời gọi torch.load bên trong Lightning dùng weights_only=False.
    """
    with _TORCH_LOAD_LOCK:
        orig_torch_load = torch.load

        def _compat_load(*args, **kwargs):
            kwargs.setdefault("weights_only", False)
            if kwargs.get("weights_only") is not False:
                kwargs["weights_only"] = False
            return orig_torch_load(*args, **kwargs)

        torch.load = _compat_load
        try:
            yield
        finally:
            torch.load = orig_torch_load


def _verify_ckpt_angle_hparams(ckpt_path: Path, angle: int) -> tuple[float, float]:
    """
    Đọc siêu tham số góc (start_ang, end_ang) trong checkpoint trước khi khởi tạo mô hình
    nhằm phát hiện và chặn ngay trường hợp nạp nhầm checkpoint 90° cho góc 120° (và ngược lại).
    """
    exp_start, exp_end = angle_bounds_rad(angle)
    ckpt_data = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    if not isinstance(ckpt_data, dict):
        raise ValueError(f"Tệp checkpoint '{ckpt_path.name}' không đúng định dạng từ điển Lightning.")

    hparams = ckpt_data.get("hyper_parameters") or {}
    if "start_ang" not in hparams or "end_ang" not in hparams:
        raise ValueError(
            f"Checkpoint '{ckpt_path.name}' thiếu siêu tham số góc (start_ang, end_ang)."
        )

    ckpt_start = float(hparams["start_ang"])
    ckpt_end = float(hparams["end_ang"])
    if not (
        math.isclose(ckpt_start, exp_start, abs_tol=1e-4)
        and math.isclose(ckpt_end, exp_end, abs_tol=1e-4)
    ):
        ckpt_deg = math.degrees(ckpt_end - ckpt_start)
        raise ValueError(
            f"Góc quét của checkpoint '{ckpt_path.name}' là {ckpt_deg:.1f}° "
            f"(start={ckpt_start:.4f}, end={ckpt_end:.4f}), không khớp góc đã chọn {angle}°."
        )

    return exp_start, exp_end


def load_model(
    entry: ModelEntry,
    angle: int,
    device: str | torch.device = "cpu",
) -> nn.Module:
    """
    Nạp mô hình từ ModelEntry, xác thực SHA-256 và góc quét, đặt chế độ eval().

    Tham số:
        entry: Bản ghi ModelEntry từ registry.
        angle: Góc quét đang chọn (90 hoặc 120).
        device: Thiết bị đích ('cpu', 'cuda', 'auto' hoặc torch.device).

    Trả về:
        Mô hình PyTorch / LightningModule ở chế độ eval() trên thiết bị đích.
    """
    dev = resolve_device(device)

    # Nhánh stub phục vụ kiểm thử giao diện khi chưa cần trọng số thật
    if entry.stub:
        model_cls = _resolve_model_class(entry.cls) if entry.cls else StubModel
        model = model_cls(**dict(entry.overrides)) if entry.overrides else model_cls()
        model = model.to(dev)
        model.eval()
        return model

    if entry.ckpt is None:
        raise FileNotFoundError("Mô hình chưa có tệp checkpoint (ckpt=None).")

    ckpt_path = Path(entry.ckpt)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy tệp checkpoint '{ckpt_path.name}' tại '{ckpt_path}'.")

    # Kiểm tra mã băm SHA-256 nếu registry có khai báo
    if entry.sha256:
        actual_sha = compute_file_sha256(ckpt_path)
        if actual_sha.lower() != str(entry.sha256).strip().lower():
            raise ValueError(
                f"Kiểm tra SHA-256 thất bại cho '{ckpt_path.name}': "
                f"kỳ vọng {entry.sha256}, thực tế {actual_sha}."
            )

    # Kiểm tra góc quét lưu trong checkpoint khớp với góc được chọn
    exp_start, exp_end = _verify_ckpt_angle_hparams(ckpt_path, angle)

    model_cls = _resolve_model_class(entry.cls)
    load_kwargs: dict[str, object] = {
        "map_location": dev,
        "num_view": 64,
        "num_detectors": 512,
        "input_size": 256,
        "start_ang": exp_start,
        "end_ang": exp_end,
    }
    load_kwargs.update(entry.overrides or {})

    # Nếu mô hình là SOLAR và máy không cài mamba_ssm thì bắt buộc ép scan_impl='python'
    sig = inspect.signature(model_cls.__init__)
    if "scan_impl" in sig.parameters and not has_mamba_ssm():
        load_kwargs["scan_impl"] = "python"

    # Nạp checkpoint với tương thích weights_only=False và khóa thiết bị ODL/ASTRA đúng với device
    with force_astra_device(dev), _torch_load_compat():
        model = model_cls.load_from_checkpoint(str(ckpt_path), **load_kwargs)

    model = model.to(dev)
    model.eval()
    return model
