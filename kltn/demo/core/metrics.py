"""
Module tính toán chỉ số đánh giá lát cắt (PSNR, SSIM, RMSE) và bản đồ sai số.
Gọi trực tiếp baselines.eval_utils.compute_slice_metrics để khớp tuyệt đối với luận văn.
"""

from typing import Mapping

import numpy as np
import torch

from baselines.eval_utils import compute_slice_metrics


def _to_4d_cpu_float32(tensor_or_arr: torch.Tensor | np.ndarray) -> torch.Tensor:
    """
    Chuyển đầu vào ảnh về Tensor CPU float32 có shape (1, 1, H, W) mà không cắt (clip) giá trị.
    """
    if isinstance(tensor_or_arr, np.ndarray):
        t = torch.from_numpy(np.asarray(tensor_or_arr, dtype=np.float32))
    elif isinstance(tensor_or_arr, torch.Tensor):
        t = tensor_or_arr.detach().cpu().float()
    else:
        raise TypeError(f"Kỳ vọng torch.Tensor hoặc np.ndarray, nhận được {type(tensor_or_arr)}")

    if t.ndim == 2:
        t = t.unsqueeze(0).unsqueeze(0)  # (1, 1, H, W)
    elif t.ndim == 3 and t.shape[0] == 1:
        t = t.unsqueeze(0)               # (1, 1, H, W)
    elif t.ndim != 4 or t.shape[:2] != (1, 1):
        raise ValueError(f"Kích thước ảnh không hợp lệ để tính metric: {tuple(t.shape)}")
    return t


def slice_metrics(
    pred: torch.Tensor | np.ndarray,
    gt: torch.Tensor | np.ndarray,
) -> dict[str, float]:
    """
    Tính PSNR, SSIM, RMSE trên một lát cắt dựa trên giá trị thô chưa clip của mô hình,
    gọi trực tiếp hàm eval_utils.compute_slice_metrics.
    Lưu ý [2026-12-05 SSIM-FP64-FIX]: eval_utils.compute_slice_metrics hiện tính SSIM
    trên Tensor float64 để loại bỏ sai số tích chập TF32 trên GPU Ampere/Hopper,
    trong khi vẫn giữ PSNR và RMSE trên float32 gốc và bảo toàn đối khớp abs=1e-12 ở test_unit.py.

    Đầu vào:
        pred: (1, 1, 256, 256) hoặc (256, 256) chưa clip
        gt:   (1, 1, 256, 256) hoặc (256, 256)
    Trả về:
        dict {"psnr": float, "ssim": float, "rmse": float}
    """
    pred_4d = _to_4d_cpu_float32(pred)  # (1, 1, H, W)
    gt_4d = _to_4d_cpu_float32(gt)      # (1, 1, H, W)
    # Gọi thẳng compute_slice_metrics (PSNR/RMSE giữ float32; SSIM tự động nâng lên float64 bên trong)
    psnr_val, ssim_val, rmse_val = compute_slice_metrics(pred_4d, gt_4d)
    return {
        "psnr": float(psnr_val),
        "ssim": float(ssim_val),
        "rmse": float(rmse_val),
    }


def clip_for_display(img: torch.Tensor | np.ndarray) -> torch.Tensor | np.ndarray:
    """
    Cắt giá trị ảnh về dải cửa sổ [0, 1] CHỈ phục vụ hiển thị trực quan (không dùng để tính metric).
    """
    if isinstance(img, torch.Tensor):
        return img.detach().clamp(0.0, 1.0)
    return np.clip(np.asarray(img, dtype=np.float32), 0.0, 1.0)


def compute_error_maps(
    preds: Mapping[str, torch.Tensor],
    gt: torch.Tensor,
) -> tuple[dict[str, np.ndarray], float]:
    """
    Tính bản đồ sai số tuyệt đối |pred - gt| cho mọi phương pháp trên cùng một lát,
    đồng thời xác định ngưỡng vmax chung để tô cùng thang màu (R5).

    Tham số:
        preds: Ánh xạ tên phương pháp -> Tensor (1, 1, 256, 256).
        gt: Tensor ảnh gốc (1, 1, 256, 256).

    Trả về:
        (dict[tên_phương_pháp -> mảng 2D (256, 256)], vmax chung: float)
    """
    if not preds:
        return {}, 0.0

    gt_4d = _to_4d_cpu_float32(gt)  # (1, 1, H, W)
    err_maps: dict[str, np.ndarray] = {}
    vmax = 0.0

    for method_name, pred in preds.items():
        pred_4d = _to_4d_cpu_float32(pred)                      # (1, 1, H, W)
        err_2d = torch.abs(pred_4d - gt_4d).squeeze().numpy()   # (H, W)
        err_maps[method_name] = err_2d
        method_max = float(err_2d.max()) if err_2d.size > 0 else 0.0
        if method_max > vmax:
            vmax = method_max

    return err_maps, vmax
