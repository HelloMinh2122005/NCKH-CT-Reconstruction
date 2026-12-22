"""
Module kiểm tra hợp lệ và chuẩn hóa sinogram người dùng tải lên (.npy).
"""

import io
from typing import Any

import numpy as np
import torch

# Tập các shape sinogram hợp lệ đầu vào trước khi chuẩn hóa về (1, 1, 64, 512)
VALID_SINO_SHAPES: set[tuple[int, ...]] = {
    (64, 512),
    (1, 64, 512),
    (1, 1, 64, 512),
}


def validate_sinogram(arr: np.ndarray) -> torch.Tensor:
    """
    Kiểm tra mảng sinogram đầu vào và chuyển về Tensor float32 kích thước (1, 1, 64, 512).
    Từ chối với thông báo tiếng Việt nếu sai kiểu dữ liệu, sai shape hoặc chứa NaN/Inf.
    """
    if not isinstance(arr, np.ndarray):
        raise ValueError("Dữ liệu sinogram phải là mảng NumPy hợp lệ (np.ndarray).")

    # Từ chối dtype object, bool, chuỗi hoặc số phức để tránh lỗi tính toán/bảo mật
    if (
        arr.dtype == object
        or np.issubdtype(arr.dtype, np.bool_)
        or not np.issubdtype(arr.dtype, np.number)
        or np.issubdtype(arr.dtype, np.complexfloating)
    ):
        raise ValueError(
            f"Kiểu dữ liệu sinogram không hợp lệ ({arr.dtype}); chỉ chấp nhận mảng số thực."
        )

    if tuple(arr.shape) not in VALID_SINO_SHAPES:
        raise ValueError(
            f"Kích thước sinogram không hợp lệ: {tuple(arr.shape)}. "
            "Yêu cầu kích thước (64, 512), (1, 64, 512) hoặc (1, 1, 64, 512)."
        )

    # Ép về float32 trước khi kiểm tra tính hữu hạn
    arr_f32 = np.asarray(arr, dtype=np.float32)
    if not np.all(np.isfinite(arr_f32)):
        raise ValueError("Sinogram chứa giá trị NaN hoặc Inf; không thể thực hiện tái tạo.")

    # Chuẩn hóa hình dạng tensor về (1, 1, 64, 512)
    sino_4d = arr_f32.reshape(1, 1, 64, 512)
    return torch.from_numpy(sino_4d).float().contiguous()  # (1, 1, 64, 512)


def load_uploaded_sinogram(file_obj: Any) -> torch.Tensor:
    """
    Đọc tệp .npy từ Streamlit UploadedFile hoặc stream nhị phân (không cho phép pickle)
    và trả về Tensor (1, 1, 64, 512) float32 đã kiểm tra hợp lệ.
    """
    if file_obj is None:
        raise ValueError("Chưa chọn tệp sinogram (.npy) để tải lên.")

    try:
        raw_bytes = file_obj.getvalue() if hasattr(file_obj, "getvalue") else file_obj.read()
        arr = np.load(io.BytesIO(raw_bytes), allow_pickle=False)
    except Exception as exc:
        raise ValueError(f"Không đọc được tệp .npy hợp lệ (hoặc chứa dữ liệu pickle bị cấm): {exc}") from exc

    return validate_sinogram(arr)  # (1, 1, 64, 512)
