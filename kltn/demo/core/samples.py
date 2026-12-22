"""
Module liệt kê và nạp các lát CT mẫu (.npy) từ thư mục demo/samples/.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from baselines.eval_utils import parse_patient_and_slice_idx

# Kích thước chuẩn của ảnh CT và sinogram trong hệ thống LA-CT
EXPECTED_IMAGE_HW: tuple[int, int] = (256, 256)
EXPECTED_SINO_HW: tuple[int, int] = (64, 512)


@dataclass(frozen=True)
class SampleRef:
    """
    Thông tin tham chiếu tới một lát cắt mẫu.
    """

    patient_id: str
    slice_idx: int
    file_stem: str


def _load_npy_as_4d_tensor(file_path: Path, expected_hw: tuple[int, int]) -> torch.Tensor:
    """
    Đọc tệp .npy và chuẩn hóa về Tensor float32 có kích thước (1, 1, H, W).
    Hỗ trợ tệp lưu dưới dạng (H, W), (1, H, W) hoặc (1, 1, H, W).
    """
    if not file_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy tệp dữ liệu mẫu: {file_path}")

    arr = np.load(file_path, allow_pickle=False)
    arr_f32 = np.asarray(arr, dtype=np.float32)

    if arr_f32.ndim == 2:
        # Chuyển mảng 2D (H, W) -> (1, 1, H, W)
        tensor = torch.from_numpy(arr_f32).unsqueeze(0).unsqueeze(0)
    elif arr_f32.ndim == 3 and arr_f32.shape[0] == 1:
        # Chuyển mảng 3D (1, H, W) -> (1, 1, H, W)
        tensor = torch.from_numpy(arr_f32).unsqueeze(0)
    elif arr_f32.ndim == 4 and arr_f32.shape[:2] == (1, 1):
        # Giữ nguyên mảng 4D (1, 1, H, W)
        tensor = torch.from_numpy(arr_f32)
    else:
        raise ValueError(
            f"Kích thước tệp '{file_path.name}' không hợp lệ: {tuple(arr_f32.shape)}, "
            f"kỳ vọng (1, 1, {expected_hw[0]}, {expected_hw[1]})."
        )

    if tuple(tensor.shape[-2:]) != expected_hw:
        raise ValueError(
            f"Độ phân giải không gian của '{file_path.name}' là {tuple(tensor.shape[-2:])}, "
            f"kỳ vọng {expected_hw}."
        )

    return tensor.float().contiguous()  # (1, 1, H, W)


def list_samples(root: Path | str, angle: int) -> list[SampleRef]:
    """
    Liệt kê danh sách các lát cắt mẫu hợp lệ theo góc quét (90 hoặc 120),
    sắp xếp ổn định theo (patient_id, slice_idx, file_stem).
    """
    angle_dir = Path(root) / str(int(angle))
    gt_dir = angle_dir / "gt"
    sino_dir = angle_dir / "sino"
    fbp_dir = angle_dir / "fbp_u"

    if not gt_dir.is_dir():
        return []

    refs: list[SampleRef] = []
    for gt_path in sorted(gt_dir.glob("*.npy")):
        sino_path = sino_dir / gt_path.name
        fbp_path = fbp_dir / gt_path.name
        if not sino_path.is_file():
            raise FileNotFoundError(f"Thiếu tệp sinogram tương ứng: {sino_path}")
        if not fbp_path.is_file():
            raise FileNotFoundError(f"Thiếu tệp FBP tương ứng: {fbp_path}")

        # Dùng hàm chuẩn của eval_utils để trích xuất mã bệnh nhân và chỉ số lát
        pid, s_idx = parse_patient_and_slice_idx(str(gt_path))
        refs.append(SampleRef(patient_id=pid, slice_idx=int(s_idx), file_stem=gt_path.stem))

    refs.sort(key=lambda r: (r.patient_id, r.slice_idx, r.file_stem))
    return refs


def load_sample(
    root: Path | str,
    angle: int,
    file_stem: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Nạp bộ ba tensor (gt, sino, fbp_u) cho một lát mẫu trên CPU dạng float32.

    Trả về:
        gt: (1, 1, 256, 256)
        sino: (1, 1, 64, 512)
        fbp_u: (1, 1, 256, 256)
    """
    angle_dir = Path(root) / str(int(angle))
    filename = f"{file_stem}.npy"

    gt = _load_npy_as_4d_tensor(angle_dir / "gt" / filename, EXPECTED_IMAGE_HW)        # (1, 1, 256, 256)
    sino = _load_npy_as_4d_tensor(angle_dir / "sino" / filename, EXPECTED_SINO_HW)    # (1, 1, 64, 512)
    fbp_u = _load_npy_as_4d_tensor(angle_dir / "fbp_u" / filename, EXPECTED_IMAGE_HW) # (1, 1, 256, 256)
    return gt, sino, fbp_u
