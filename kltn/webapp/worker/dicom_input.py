"""DICOM → ảnh gốc → sinogram, khớp LimitedAngleCT_Provider (data/aapm/CTSlice_Provider_LA.py).

Dùng chung cho 100 lát có sẵn và tệp người dùng tải lên.
"""

from pathlib import Path

import numpy as np
import pydicom
import torch
import torchvision.transforms as transforms

from baselines.LEARN.models import LEARN_LA
from demo.core.operators import angle_bounds_rad, force_astra_device


def normalize_slice(pixels: np.ndarray, slope: float, intercept: float) -> np.ndarray:
    """Đổi sang HU rồi chuẩn hóa min-max trên cả lát, kiểu float64. KHÔNG cắt cửa sổ HU (theo mã huấn luyện)."""
    x = (pixels * slope + intercept).astype(float)
    return (x - np.min(x)) / (np.max(x) - np.min(x) + 1e-8)


def load_phantom(path: Path | str) -> torch.Tensor:
    """Đọc một lát DICOM, trả về ảnh chuẩn hóa float32, kích thước (1, 512, 512)."""
    ds = pydicom.dcmread(path, force=True)
    x = normalize_slice(ds.pixel_array, ds.RescaleSlope, ds.RescaleIntercept)
    return torch.from_numpy(x).unsqueeze(0).float()


def ground_truth(phantom: torch.Tensor) -> torch.Tensor:
    """(1, 512, 512) -> (1, 1, 256, 256), Resize mặc định của torchvision như lúc sinh cache."""
    return transforms.Resize((256, 256))(phantom).unsqueeze(0)


def build_projector(angle: int, device: str) -> torch.nn.Module:
    """Toán tử chiếu A_512: (1, 512, 512) -> (1, 64, 512), cùng hình học với khóa luận."""
    start_ang, end_ang = angle_bounds_rad(angle)
    with force_astra_device(device):
        radon_op, _ = LEARN_LA.radon_transform(
            None, num_view=64, start_ang=start_ang, end_ang=end_ang, num_detectors=512, input_size=512
        )
    return radon_op
