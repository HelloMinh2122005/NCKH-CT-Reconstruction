"""
Module dựng toán tử Radon xuôi và FBP ngược cho hình học Fan-Beam LA-CT (90° và 120°).
Tái sử dụng trực tiếp LEARN_LA.radon_transform (không sao chép lại hình học).
"""

from contextlib import contextmanager
import threading
from typing import Iterator

import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms as transforms

from baselines.LEARN.models import LEARN_LA

# Khóa luồng bảo vệ thao tác tạm thời chỉnh torch.cuda.is_available khi ép astra_cpu
_ASTRA_DEVICE_LOCK = threading.Lock()


def resolve_device(device: str | torch.device = "cpu") -> torch.device:
    """
    Chuẩn hóa chuỗi/đối tượng thiết bị; hỗ trợ 'auto' tự chọn GPU nếu khả dụng.
    """
    if isinstance(device, str) and device.strip().lower() == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev = torch.device(device)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Đã yêu cầu chạy trên CUDA nhưng PyTorch không phát hiện thấy GPU khả dụng.")
    return dev


def angle_bounds_rad(angle: int) -> tuple[float, float]:
    """
    Tính cặp góc (start_ang, end_ang) theo radian từ góc quét nguyên (90 hoặc 120)
    theo đúng công thức np.deg2rad(-angle / 2.0), np.deg2rad(angle / 2.0) của test_solar_dualmamba_la.py.
    """
    angle_int = int(angle)
    if angle_int not in (90, 120):
        raise ValueError(f"Chỉ hỗ trợ góc quét 90° hoặc 120°, nhận được: {angle!r}")
    start_ang = float(np.deg2rad(-angle_int / 2.0))
    end_ang = float(np.deg2rad(angle_int / 2.0))
    return start_ang, end_ang


@contextmanager
def force_astra_device(device: str | torch.device = "cpu") -> Iterator[torch.device]:
    """
    Ngữ cảnh tạm thời ép LEARN_LA.radon_transform / SOLAR_DualMamba_LA.radon_transform
    dùng 'astra_cpu' khi device là CPU (ngay cả trên máy có GPU CUDA) và 'astra_cuda' khi device là CUDA.
    """
    dev = resolve_device(device)
    with _ASTRA_DEVICE_LOCK:
        orig_is_available = torch.cuda.is_available
        if dev.type == "cpu":
            torch.cuda.is_available = lambda: False
        try:
            yield dev
        finally:
            torch.cuda.is_available = orig_is_available


def build_ops(
    angle: int,
    device: str | torch.device = "cpu",
) -> tuple[nn.Module, nn.Module]:
    """
    Dựng cặp toán tử (radon_op, fbp_op) bằng cách gọi trực tiếp LEARN_LA.radon_transform.

    Đầu vào:
        angle: 90 hoặc 120 (độ).
        device: 'cpu', 'cuda', 'auto' hoặc torch.device.

    Trả về:
        (radon_op, fbp_op):
        - radon_op: (B, 1, 256, 256) -> (B, 1, 64, 512)
        - fbp_op:   (B, 1, 64, 512)  -> (B, 1, 256, 256)
    """
    start_ang, end_ang = angle_bounds_rad(angle)
    with force_astra_device(device):
        radon_op, fbp_op = LEARN_LA.radon_transform(
            None,
            num_view=64,
            start_ang=start_ang,
            end_ang=end_ang,
            num_detectors=512,
            input_size=256,
        )
    return radon_op, fbp_op


class CacheFBPOperator(nn.Module):
    """
    Toán tử FBP tái lập chính xác pipeline sinh cache của CTSlice_Provider_LA:
    chiếu ngược trên lưới 512x512 rồi thu nhỏ về 256x256 bằng torchvision.transforms.Resize.
    """

    def __init__(self, fbp_op_512: nn.Module, impl: str, ray_operator: object, target_size: int = 256):
        super().__init__()
        self.fbp_512 = fbp_op_512
        self.impl = impl
        self.ray_operator = ray_operator
        # Tái sử dụng đúng phép Resize mặc định (song tuyến) của CTSlice_Provider_LA.py:373
        self.resizer = transforms.Resize((target_size, target_size))

    def forward(self, sino: torch.Tensor) -> torch.Tensor:
        """
        Đầu vào:
            sino: Sinogram góc giới hạn (B, 1, 64, 512).
        Trả về:
            fbp_256: Ảnh FBP đã resize khớp phân bố cache (B, 1, 256, 256).
        """
        # Chiếu ngược Fan-Beam trên lưới gốc 512x512: (B, 1, 64, 512) -> (B, 1, 512, 512)
        fbp_512 = self.fbp_512(sino)
        # Thu nhỏ về lưới mô hình 256x256: (B, 1, 512, 512) -> (B, 1, 256, 256)
        return self.resizer(fbp_512)


def build_cache_fbp_op(
    angle: int,
    device: str | torch.device = "cpu",
    target_size: int = 256,
) -> CacheFBPOperator:
    """
    Dựng toán tử FBP khớp pipeline sinh cache fbp_u (lưới 512x512 -> resize 256x256)
    cho chế độ tải lên sinogram .npy và kiểm thử tích hợp T-INT1.

    Đầu vào:
        angle: 90 hoặc 120 (độ).
        device: 'cpu', 'cuda', 'auto' hoặc torch.device.
        target_size: Độ phân giải ảnh đầu ra sau resize (mặc định 256).

    Trả về:
        CacheFBPOperator: (B, 1, 64, 512) -> (B, 1, target_size, target_size).
    """
    start_ang, end_ang = angle_bounds_rad(angle)
    with force_astra_device(device):
        radon_512, fbp_512 = LEARN_LA.radon_transform(
            None,
            num_view=64,
            start_ang=start_ang,
            end_ang=end_ang,
            num_detectors=512,
            input_size=512,
        )
    return CacheFBPOperator(
        fbp_op_512=fbp_512,
        impl=str(radon_512.operator.impl),
        ray_operator=radon_512.operator,
        target_size=target_size,
    )
