#!/usr/bin/env python3
"""
================================================================================
KỊCH BẢN KẾT XUẤT HÌNH ẢNH ĐỊNH TÍNH T4.5 (QUALITATIVE FIGURE RENDERER)
Phục vụ so sánh trực quan 7 cột: GT, FBP, DuDoTrans, LEARN, RegFormer, SOLAR v1, SOLAR v2-F
trên cả 2 cung góc giới hạn 90° và 120° tại 4 lát cắt đại diện (L058, L064, L094, L107).

Quy tắc khoa học:
1. Lát cắt đại diện tự động chọn từ reports/hpc-uit-55p/solar_v2_test_per_slice_results.csv:
   lát ở 90° (SOLAR_DualMamba_v2F) có |psnr - median_90| nhỏ nhất, phá vỡ đồng hạng bằng
   |psnr_120 - median_120| ở 120°, rồi đến slice_idx nhỏ nhất (số học Decimal chính xác).
2. Toàn bộ ảnh tái tạo hiển thị trong cùng một cửa sổ cường độ vmin=0.0, vmax=1.0.
3. Toàn bộ bản đồ sai số |pred - gt| tại mỗi góc dùng chung một ngưỡng vmax_err và colorbar chung.
4. Metric PSNR / SSIM / RMSE từng lát cắt tính qua eval_utils.compute_slice_metrics (metrics-decision.md).
================================================================================
"""

import argparse
import contextlib
import csv
import importlib
import json
import os
import subprocess
import sys
from decimal import Decimal
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from baselines.eval_utils import (
    compute_slice_metrics,
    find_best_val_checkpoint,
    parse_patient_and_slice_idx,
)

# Thứ tự chuẩn 7 cột hiển thị trong mọi hình định tính T4.5
METHOD_COLUMNS: List[str] = [
    "GT",
    "FBP",
    "DuDoTrans",
    "LEARN",
    "RegFormer",
    "SOLAR v1",
    "SOLAR v2-F",
]

# Danh sách 5 mô hình học sâu cần nạp checkpoint và chạy suy luận
LEARNED_METHODS: List[str] = [
    "DuDoTrans",
    "LEARN",
    "RegFormer",
    "SOLAR v1",
    "SOLAR v2-F",
]

DEFAULT_TEST_PATIENTS: List[str] = ["L058", "L064", "L094", "L107"]

# Ánh xạ tên hiển thị phương pháp -> (module Python, tên lớp LightningModule)
_MODEL_CLASS_SPECS: Dict[str, Tuple[str, str]] = {
    "DuDoTrans": ("baselines.DuDoTrans.models", "DuDoTrans_LA"),
    "LEARN": ("baselines.LEARN.models", "LEARN_LA"),
    "RegFormer": ("baselines.RegFormer.models", "RegFormer_LA"),
    "SOLAR v1": ("baselines.SOLAR_DualMamba.models", "SOLAR_DualMamba_LA"),
    "SOLAR v2-F": ("baselines.SOLAR_DualMamba.models", "SOLAR_DualMamba_LA"),
}


@contextlib.contextmanager
def _allow_unsafe_torch_load():
    """Tạm thời đặt weights_only=False cho torch.load khi nạp checkpoint Lightning trên PyTorch 2.6+."""
    orig_load = getattr(torch, "load", None)
    if orig_load is None:
        yield
        return

    def _safe_load(*args, **kwargs):
        kwargs["weights_only"] = False
        return orig_load(*args, **kwargs)

    torch.load = _safe_load
    try:
        yield
    finally:
        torch.load = orig_load


def _decimal_median(values: Sequence[Decimal]) -> Decimal:
    """Tính trung vị chính xác bằng Decimal để tránh sai số dấu phẩy động khi phá vỡ đồng hạng."""
    if not values:
        raise ValueError("Danh sách giá trị rỗng không thể tính trung vị.")
    ordered = sorted(values)
    n = len(ordered)
    mid = n // 2
    if n % 2 == 1:
        return ordered[mid]
    return (ordered[mid - 1] + ordered[mid]) / Decimal("2")


def parse_targets_arg(targets_str: str) -> Dict[str, int]:
    """
    Phân tích chuỗi --targets dạng 'L058:210,L064:31,L094:84,L107:188' thành dict {patient_id: slice_idx}.
    """
    if not targets_str or not targets_str.strip():
        raise ValueError("Chuỗi --targets không được phép rỗng.")
    parsed: Dict[str, int] = {}
    for item in targets_str.split(","):
        token = item.strip()
        if ":" not in token:
            raise ValueError(f"Mục tiêu lát cắt không đúng định dạng 'PATIENT:SLICE_IDX': {token!r}")
        pid_raw, idx_raw = token.split(":", 1)
        pid = pid_raw.strip()
        if not pid:
            raise ValueError(f"Thiếu mã bệnh nhân trong mục tiêu: {token!r}")
        try:
            s_idx = int(idx_raw.strip())
        except ValueError as exc:
            raise ValueError(f"Chỉ số lát cắt không phải số nguyên trong mục tiêu {token!r}: {exc}") from exc
        parsed[pid] = s_idx
    if not parsed:
        raise ValueError("Không phân tích được bất kỳ lát cắt mục tiêu nào từ --targets.")
    return parsed


def select_median_targets_from_csv(
    metrics_csv_path: str,
    patients: Optional[Sequence[str]] = None,
    method_name: str = "SOLAR_DualMamba_v2F",
) -> Tuple[Dict[str, int], Dict[str, Dict[str, Any]]]:
    """
    Tự động chọn mỗi bệnh nhân 1 lát cắt gần trung vị PSNR nhất ở 90° của SOLAR_DualMamba_v2F.
    Quy tắc phá vỡ đồng hạng:
      1. Nhỏ nhất theo |psnr_90 - median_90|
      2. Nhỏ nhất theo |psnr_120 - median_120|
      3. Nhỏ nhất theo slice_idx
    """
    if not os.path.isfile(metrics_csv_path):
        raise FileNotFoundError(
            f"CRITICAL ERROR: Không tìm thấy tệp CSV kết quả để chọn lát cắt median: {metrics_csv_path}"
        )

    target_patients = list(patients) if patients is not None else list(DEFAULT_TEST_PATIENTS)
    rows_90: Dict[str, List[Tuple[int, Decimal]]] = {pid: [] for pid in target_patients}
    rows_120: Dict[str, Dict[int, Decimal]] = {pid: {} for pid in target_patients}

    with open(metrics_csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            m = str(row.get("method", "")).strip()
            pid = str(row.get("patient_id", "")).strip()
            if m != method_name or pid not in rows_90:
                continue
            try:
                ang = Decimal(str(row["angle"]).strip())
                s_idx = int(str(row["slice_idx"]).strip())
                psnr_val = Decimal(str(row["psnr"]).strip())
            except Exception:
                continue

            if ang == Decimal("90.0") or ang == Decimal("90"):
                rows_90[pid].append((s_idx, psnr_val))
            elif ang == Decimal("120.0") or ang == Decimal("120"):
                rows_120[pid][s_idx] = psnr_val

    targets: Dict[str, int] = {}
    details: Dict[str, Dict[str, Any]] = {}

    for pid in target_patients:
        candidates_90 = rows_90[pid]
        if not candidates_90:
            raise ValueError(
                f"CRITICAL ERROR: Không có dữ liệu 90° cho '{method_name}' của bệnh nhân '{pid}' trong {metrics_csv_path}."
            )
        med_90 = _decimal_median([p for _, p in candidates_90])
        map_120 = rows_120[pid]
        med_120 = _decimal_median(list(map_120.values())) if map_120 else None

        def _sort_key(item: Tuple[int, Decimal]) -> Tuple[Decimal, Decimal, int]:
            s_idx, p90 = item
            diff_90 = abs(p90 - med_90)
            if med_120 is not None and s_idx in map_120:
                diff_120 = abs(map_120[s_idx] - med_120)
            else:
                diff_120 = Decimal("Infinity")
            return (diff_90, diff_120, s_idx)

        best_idx, best_p90 = min(candidates_90, key=_sort_key)
        targets[pid] = best_idx
        details[pid] = {
            "slice_idx": best_idx,
            "num_slices_90": len(candidates_90),
            "median_psnr_90": float(med_90),
            "selected_psnr_90": float(best_p90),
            "median_psnr_120": float(med_120) if med_120 is not None else None,
            "selected_psnr_120": float(map_120[best_idx]) if best_idx in map_120 else None,
        }

    return targets, details


def build_checkpoint_dirs(ckpt_root: str, angle_deg: float) -> Dict[str, str]:
    """
    Ánh xạ 5 mô hình học sâu sang đúng thư mục checkpoint 55p theo góc quét (90° dùng LEARN_90_rerun, 120° dùng LEARN_120).
    """
    angle_int = int(round(float(angle_deg)))
    learn_dir = "LEARN_90_rerun" if angle_int == 90 else f"LEARN_{angle_int}"
    return {
        "DuDoTrans": os.path.join(ckpt_root, f"DuDoTrans_{angle_int}"),
        "LEARN": os.path.join(ckpt_root, learn_dir),
        "RegFormer": os.path.join(ckpt_root, f"RegFormer_{angle_int}"),
        "SOLAR v1": os.path.join(ckpt_root, f"SOLAR_DualMamba_{angle_int}"),
        "SOLAR v2-F": os.path.join(ckpt_root, f"SOLAR_DualMamba_v2F_{angle_int}"),
    }


def _extract_hparams_summary(model: Any) -> Dict[str, Any]:
    """Trích xuất các trường hparams quan trọng để ghi vào log và metadata JSON."""
    hparams = getattr(model, "hparams", None)

    def _pick(key: str) -> Any:
        if isinstance(hparams, dict) and key in hparams:
            return hparams[key]
        if hparams is not None and hasattr(hparams, key):
            return getattr(hparams, key)
        return getattr(model, key, "N/A")

    return {
        "n_iterations": _pick("n_iterations"),
        "untie_regularizer": _pick("untie_regularizer"),
        "scan_impl": _pick("scan_impl"),
    }


def load_model_from_ckpt(
    method_label: str,
    ckpt_dir_or_file: str,
    device: Any,
) -> Tuple[Any, str, Dict[str, Any]]:
    """
    Nạp mô hình Lightning bằng <Class>.load_from_checkpoint từ best val_psnr checkpoint (loại trừ last.ckpt).
    """
    if method_label not in _MODEL_CLASS_SPECS:
        raise ValueError(f"Phương pháp không hỗ trợ nạp checkpoint: {method_label!r}")

    if os.path.isdir(ckpt_dir_or_file):
        resolved_ckpt = find_best_val_checkpoint(ckpt_dir_or_file)
    elif os.path.isfile(ckpt_dir_or_file):
        resolved_ckpt = ckpt_dir_or_file
    else:
        raise FileNotFoundError(
            f"CRITICAL ERROR: Không tìm thấy đường dẫn checkpoint cho '{method_label}': {ckpt_dir_or_file} (NO fallback)."
        )

    mod_path, cls_name = _MODEL_CLASS_SPECS[method_label]
    model_mod = importlib.import_module(mod_path)
    model_cls = getattr(model_mod, cls_name)

    with _allow_unsafe_torch_load():
        model = model_cls.load_from_checkpoint(resolved_ckpt, map_location=device)

    model.to(device)
    model.eval()
    hp = _extract_hparams_summary(model)
    print(
        f"[INFO] Loaded {method_label} ({cls_name}) | ckpt={resolved_ckpt} | "
        f"hparams: n_iterations={hp['n_iterations']}, untie_regularizer={hp['untie_regularizer']}, scan_impl={hp['scan_impl']}"
    )
    return model, resolved_ckpt, hp


def _ensure_4d_tensor(tensor: torch.Tensor) -> torch.Tensor:
    """Chuẩn hóa tensor về shape 4D (1, 1, H, W) hoặc (1, 1, V, D)."""
    if tensor.ndim == 2:
        return tensor.unsqueeze(0).unsqueeze(0)
    if tensor.ndim == 3:
        return tensor.unsqueeze(0)
    return tensor


def load_target_slices_for_angle(
    dicom_dir: str,
    cache_dir: str,
    angle_deg: float,
    targets: Dict[str, int],
    num_view: int = 64,
    num_detectors: int = 512,
    input_size: int = 256,
) -> Dict[str, Dict[str, Any]]:
    """
    Nạp đúng 4 lát cắt mục tiêu (gt, fbp_u, sino) từ datasets/aapm/limited_angle/test/ cho góc quét angle_deg.
    Trả về dict theo thứ tự bệnh nhân trong targets:
      {pid: {"slice_idx": idx, "slice_path": path, "gt": Tensor(1,1,H,W), "fbp_u": Tensor(1,1,H,W), "sino": Tensor(1,1,V,D)}}
    """
    from data.CTSlice_Provider_LA import LimitedAngleCT_Provider

    start_ang = float(np.deg2rad(-angle_deg / 2.0))
    end_ang = float(np.deg2rad(angle_deg / 2.0))
    setting_tag = f"limited_ang_{int(round(angle_deg))}deg_numview_{num_view}_size_{input_size}_noise_0"

    provider = LimitedAngleCT_Provider(
        dicom_dir=dicom_dir,
        cache_dir=cache_dir,
        start_ang=start_ang,
        end_ang=end_ang,
        num_view=num_view,
        num_detectors=num_detectors,
        input_size=input_size,
        poission_level=0.0,
        gaussian_level=0.0,
        test=True,
        use_precomputed=True,
        precomputed_setting=setting_tag,
        return_path=True,
        patient_list=list(targets.keys()),
    )

    if not getattr(provider, "cache_only", False):
        raise RuntimeError(
            f"CRITICAL ERROR: Không thể mở chế độ thuần cache tại '{cache_dir}' cho setting '{setting_tag}' (NO fallback)."
        )

    index_map: Dict[Tuple[str, int], int] = {}
    for pos, slice_path in enumerate(provider.slices_path):
        pid, s_idx = parse_patient_and_slice_idx(slice_path)
        index_map[(pid, s_idx)] = pos

    loaded: Dict[str, Dict[str, Any]] = {}
    for pid, target_idx in targets.items():
        key = (pid, int(target_idx))
        if key not in index_map:
            raise FileNotFoundError(
                f"CRITICAL ERROR: Không tìm thấy lát cắt mục tiêu {pid}:{target_idx} trong cache test ({setting_tag})."
            )
        slice_path, phantom, fbp_u, sino = provider[index_map[key]]
        loaded[pid] = {
            "slice_idx": int(target_idx),
            "slice_path": slice_path,
            "gt": _ensure_4d_tensor(phantom).float(),       # (1, 1, H=256, W=256)
            "fbp_u": _ensure_4d_tensor(fbp_u).float(),      # (1, 1, H=256, W=256)
            "sino": _ensure_4d_tensor(sino).float(),        # (1, 1, V=64, D=512)
        }
    return loaded


def compute_shared_vmax_err(
    error_arrays: Sequence[np.ndarray],
    percentile: float = 99.5,
    min_vmax: float = 0.05,
) -> float:
    """
    Tính ngưỡng vmax_err dùng chung cho mọi bản đồ sai số |pred - gt| tại một góc quét.
    Dùng phân vị 99.5% để giữ độ tương phản tốt cho các mô hình học sâu mà vẫn phản ánh vệt nêm FBP.
    """
    if not error_arrays:
        return min_vmax
    flat = np.concatenate([np.asarray(arr, dtype=np.float32).ravel() for arr in error_arrays])
    if flat.size == 0:
        return min_vmax
    pct_val = float(np.percentile(flat, percentile))
    return max(float(min_vmax), round(pct_val, 4))


def _tensor_to_2d_numpy(tensor: torch.Tensor) -> np.ndarray:
    """Chuyển tensor ảnh (1, 1, H, W) về mảng NumPy 2D (H, W) float32 trên CPU."""
    return tensor.detach().cpu().squeeze(0).squeeze(0).numpy().astype(np.float32)


def _import_matplotlib():
    """Nạp matplotlib với backend Agg (headless) khi kết xuất ảnh PNG."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec
    return plt, GridSpec


def render_slice_comparison_figure(
    patient_id: str,
    slice_idx: int,
    angle_deg: float,
    method_images: Dict[str, np.ndarray],
    method_metrics: Dict[str, Dict[str, float]],
    vmax_err: float,
    output_path: str,
    display_vmin: float = 0.0,
    display_vmax: float = 1.0,
) -> None:
    """
    Kết xuất ảnh đối sánh 7 cột cho một lát cắt tại một góc quét:
      - Hàng 1: Ảnh CT của GT và 6 phương pháp dưới cùng cửa sổ [display_vmin, display_vmax].
      - Hàng 2: Bản đồ sai số |pred - gt| dưới cùng ngưỡng [0.0, vmax_err] và colorbar chia sẻ.
    """
    plt, GridSpec = _import_matplotlib()
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

    gt_img = np.asarray(method_images["GT"], dtype=np.float32)  # (H, W)
    fig = plt.figure(figsize=(19.5, 6.2))
    gs = GridSpec(
        nrows=2,
        ncols=8,
        figure=fig,
        width_ratios=[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.10],
        wspace=0.06,
        hspace=0.18,
    )

    last_ct_im = None
    last_err_im = None

    for col_idx, method_label in enumerate(METHOD_COLUMNS):
        img = np.asarray(method_images[method_label], dtype=np.float32)  # (H, W)

        # Hàng 1: Ảnh CT trong cùng cửa sổ cường độ [display_vmin, display_vmax]
        ax_ct = fig.add_subplot(gs[0, col_idx])
        last_ct_im = ax_ct.imshow(
            img,
            cmap="gray",
            vmin=display_vmin,
            vmax=display_vmax,
            interpolation="nearest",
        )
        ax_ct.set_xticks([])
        ax_ct.set_yticks([])

        if method_label == "GT":
            ax_ct.set_title("GT\n(Reference)", fontsize=10, fontweight="bold")
            # Ô dưới GT hiển thị tóm tắt lát cắt và dải hiển thị dùng chung
            ax_info = fig.add_subplot(gs[1, col_idx])
            ax_info.axis("off")
            ax_info.text(
                0.5,
                0.5,
                (
                    f"{patient_id} | Slice {slice_idx}\n"
                    f"LA-{int(round(angle_deg))}° (64 views)\n"
                    f"Window: [{display_vmin:.1f}, {display_vmax:.1f}]\n"
                    f"Error: [0.0, {vmax_err:.3f}]"
                ),
                ha="center",
                va="center",
                fontsize=9,
                bbox=dict(boxstyle="round,pad=0.35", facecolor="#f5f5f5", edgecolor="#888888"),
            )
        else:
            m_info = method_metrics[method_label]
            ax_ct.set_title(
                f"{method_label}\n{m_info['psnr']:.2f} dB | {m_info['ssim']:.4f}",
                fontsize=9.5,
                fontweight="bold" if method_label == "SOLAR v2-F" else "normal",
            )

            # Hàng 2: Bản đồ sai số tuyệt đối |pred - gt|
            err_map = np.abs(img - gt_img)  # (H, W)
            ax_err = fig.add_subplot(gs[1, col_idx])
            last_err_im = ax_err.imshow(
                err_map,
                cmap="inferno",
                vmin=0.0,
                vmax=float(vmax_err),
                interpolation="nearest",
            )
            ax_err.set_xticks([])
            ax_err.set_yticks([])
            ax_err.set_xlabel(f"MAE: {m_info['mae']:.4f}", fontsize=8.5)

    # Colorbar dùng chung cho toàn bộ hàng CT và toàn bộ hàng bản đồ sai số
    cax_ct = fig.add_subplot(gs[0, 7])
    cbar_ct = fig.colorbar(last_ct_im, cax=cax_ct)
    cbar_ct.set_label(f"Intensity [{display_vmin:.1f}, {display_vmax:.1f}]", fontsize=9)

    cax_err = fig.add_subplot(gs[1, 7])
    cbar_err = fig.colorbar(last_err_im, cax=cax_err)
    cbar_err.set_label(f"|Pred - GT| [0.0, {vmax_err:.3f}]", fontsize=9)

    fig.suptitle(
        (
            f"Limited-Angle CT (LA-{int(round(angle_deg))}°, 64 views) — "
            f"{patient_id} Slice {slice_idx} | "
            f"Display Window: [{display_vmin:.1f}, {display_vmax:.1f}] | "
            f"Shared Error Max: {vmax_err:.3f}"
        ),
        fontsize=12,
        fontweight="bold",
        y=0.98,
    )
    fig.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def render_angle_grid_figure(
    angle_deg: float,
    slice_records: Sequence[Dict[str, Any]],
    vmax_err: float,
    output_path: str,
    display_vmin: float = 0.0,
    display_vmax: float = 1.0,
) -> None:
    """
    Kết xuất ảnh lưới tổng hợp cả 4 bệnh nhân kiểm thử (L058, L064, L094, L107) cho một góc quét.
    Mỗi bệnh nhân gồm 2 hàng (ảnh tái tạo + bản đồ sai số), toàn bộ dùng chung cửa sổ [0.0, 1.0] và vmax_err.
    """
    plt, GridSpec = _import_matplotlib()
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

    n_patients = len(slice_records)
    # Xen kẽ hàng đệm nhỏ giữa các bệnh nhân để tách khối trực quan
    height_ratios: List[float] = []
    patient_row_starts: List[int] = []
    curr_row = 0
    for idx in range(n_patients):
        patient_row_starts.append(curr_row)
        height_ratios.extend([1.0, 1.0])
        curr_row += 2
        if idx < n_patients - 1:
            height_ratios.append(0.22)
            curr_row += 1

    total_rows = len(height_ratios)
    fig = plt.figure(figsize=(19.5, 4.8 * n_patients + 0.8))
    gs = GridSpec(
        nrows=total_rows,
        ncols=8,
        figure=fig,
        width_ratios=[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.10],
        height_ratios=height_ratios,
        wspace=0.06,
        hspace=0.14,
    )

    last_ct_im = None
    last_err_im = None

    for p_idx, rec in enumerate(slice_records):
        pid = rec["patient_id"]
        s_idx = rec["slice_idx"]
        method_images = rec["method_images"]
        method_metrics = rec["method_metrics"]
        gt_img = np.asarray(method_images["GT"], dtype=np.float32)
        r_ct = patient_row_starts[p_idx]
        r_err = r_ct + 1

        for col_idx, method_label in enumerate(METHOD_COLUMNS):
            img = np.asarray(method_images[method_label], dtype=np.float32)

            ax_ct = fig.add_subplot(gs[r_ct, col_idx])
            last_ct_im = ax_ct.imshow(
                img,
                cmap="gray",
                vmin=display_vmin,
                vmax=display_vmax,
                interpolation="nearest",
            )
            ax_ct.set_xticks([])
            ax_ct.set_yticks([])

            if method_label == "GT":
                header = "GT\n(Reference)" if p_idx == 0 else "Reference"
                ax_ct.set_title(header, fontsize=9.5, fontweight="bold")
                ax_lbl = fig.add_subplot(gs[r_err, col_idx])
                ax_lbl.axis("off")
                ax_lbl.text(
                    0.5,
                    0.5,
                    f"{pid}\nSlice {s_idx}",
                    ha="center",
                    va="center",
                    fontsize=10,
                    fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.35", facecolor="#f5f5f5", edgecolor="#888888"),
                )
            else:
                m_info = method_metrics[method_label]
                title_prefix = f"{method_label}\n" if p_idx == 0 else ""
                ax_ct.set_title(
                    f"{title_prefix}{m_info['psnr']:.2f} dB | {m_info['ssim']:.4f}",
                    fontsize=9,
                    fontweight="bold" if method_label == "SOLAR v2-F" else "normal",
                )

                err_map = np.abs(img - gt_img)
                ax_err = fig.add_subplot(gs[r_err, col_idx])
                last_err_im = ax_err.imshow(
                    err_map,
                    cmap="inferno",
                    vmin=0.0,
                    vmax=float(vmax_err),
                    interpolation="nearest",
                )
                ax_err.set_xticks([])
                ax_err.set_yticks([])

    # Đặt 2 colorbar chia sẻ dọc ở cột ngoài cùng bên phải
    split_row = max(1, total_rows // 2)
    cax_ct = fig.add_subplot(gs[:split_row, 7])
    cbar_ct = fig.colorbar(last_ct_im, cax=cax_ct)
    cbar_ct.set_label(f"Intensity [{display_vmin:.1f}, {display_vmax:.1f}]", fontsize=10)

    cax_err = fig.add_subplot(gs[split_row:, 7])
    cbar_err = fig.colorbar(last_err_im, cax=cax_err)
    cbar_err.set_label(f"|Pred - GT| [0.0, {vmax_err:.3f}]", fontsize=10)

    fig.suptitle(
        (
            f"Qualitative Grid (LA-{int(round(angle_deg))}°, 64 views) — 4 Frozen Test Patients | "
            f"CT Window: [{display_vmin:.1f}, {display_vmax:.1f}] | Shared Error Max: {vmax_err:.3f}"
        ),
        fontsize=13,
        fontweight="bold",
        y=0.99,
    )
    fig.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def build_metadata_payload(
    git_commit: str,
    job_id: str,
    metrics_csv: str,
    targets: Dict[str, int],
    selection_details: Dict[str, Any],
    angles_payload: Dict[str, Any],
) -> Dict[str, Any]:
    """Đóng gói toàn bộ thông tin truy xuất nguồn gốc và chỉ số T4.5 thành JSON có thể tuần tự hóa."""
    return {
        "task": "T4.5",
        "git_commit": git_commit,
        "job_id": job_id,
        "method_columns": list(METHOD_COLUMNS),
        "selection_criterion": (
            "min |psnr - median_90| for SOLAR_DualMamba_v2F, "
            "tie-break min |psnr_120 - median_120|, then smallest slice_idx"
        ),
        "metrics_csv": metrics_csv,
        "targets": dict(targets),
        "selection_details": selection_details,
        "angles": angles_payload,
    }


def parse_args(args: Optional[Sequence[str]] = None):
    """Phân tích đối số dòng lệnh cho pipeline kết xuất hình ảnh định tính T4.5."""
    parser = argparse.ArgumentParser(
        description="Kết xuất hình ảnh định tính T4.5 (GT, FBP, DuDoTrans, LEARN, RegFormer, SOLAR v1, SOLAR v2-F)"
    )
    parser.add_argument(
        "--targets",
        type=str,
        default=None,
        help="Danh sách lát cắt mục tiêu dạng L058:<idx>,L064:<idx>,L094:<idx>,L107:<idx> (mặc định tự động chọn median từ --metrics_csv)",
    )
    parser.add_argument(
        "--metrics_csv",
        type=str,
        default=os.path.join(PROJECT_ROOT, "reports/hpc-uit-55p/solar_v2_test_per_slice_results.csv"),
        help="Đường dẫn tệp CSV kết quả test SOLAR v2 dùng để tự động chọn lát cắt median",
    )
    parser.add_argument(
        "--dicom_dir",
        type=str,
        default="/datastore/doanhbc/minhdphan/datasets/aapm/split/",
        help="Thư mục gốc dữ liệu DICOM (dự phòng cho CTSlice_Provider_LA)",
    )
    parser.add_argument(
        "--cache_dir",
        type=str,
        default="/datastore/doanhbc/minhdphan/datasets/aapm/limited_angle/",
        help="Thư mục gốc chứa cache .npy (datasets/aapm/limited_angle/)",
    )
    parser.add_argument(
        "--ckpt_root",
        type=str,
        default=os.path.join(PROJECT_ROOT, "saved_models_55p"),
        help="Thư mục gốc chứa checkpoint 55 BN (saved_models_55p/)",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=os.path.join(PROJECT_ROOT, "reports/hpc-uit-55p/figures_t4"),
        help="Thư mục lưu hình ảnh PNG và tệp metadata JSON",
    )
    parser.add_argument(
        "--angles",
        nargs="+",
        type=int,
        default=[90, 120],
        help="Danh sách góc quét cần kết xuất (mặc định: 90 120)",
    )
    parser.add_argument("--num_view", type=int, default=64, help="Số góc chiếu (mặc định 64)")
    parser.add_argument("--num_detectors", type=int, default=512, help="Số kênh detector (mặc định 512)")
    parser.add_argument("--input_size", type=int, default=256, help="Kích thước ảnh (mặc định 256)")
    parser.add_argument("--job_id", type=str, default=None, help="Slurm Job ID phục vụ truy xuất nguồn gốc")
    parser.add_argument("--device", type=str, default=None, help="Thiết bị tính toán ('cuda' hoặc 'cpu')")
    return parser.parse_args(args)


def _get_git_commit() -> str:
    try:
        res = subprocess.run(
            ["git", "-C", PROJECT_ROOT, "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
        )
        return res.stdout.strip() or "<unknown>"
    except Exception:
        return "<unknown>"


def main():
    args = parse_args()
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    job_id = args.job_id or os.environ.get("SLURM_JOB_ID", "local")
    git_commit = _get_git_commit()

    print(f"[INFO] Git rev-parse HEAD: {git_commit}")
    print(f"[INFO] Slurm Job ID: {job_id} | Device: {device}")

    if args.targets:
        targets = parse_targets_arg(args.targets)
        selection_details = {
            pid: {"slice_idx": idx, "source": "cli_override"}
            for pid, idx in targets.items()
        }
        print(f"[INFO] Dùng tập lát cắt chỉ định từ CLI: {targets}")
    else:
        targets, selection_details = select_median_targets_from_csv(args.metrics_csv)
        print(f"[INFO] Tự động chọn 4 lát cắt median từ {args.metrics_csv}: {targets}")

    os.makedirs(args.output_dir, exist_ok=True)
    angles_payload: Dict[str, Any] = {}

    for angle in args.angles:
        angle_deg = float(angle)
        angle_key = str(int(angle))
        print("=" * 80)
        print(f"[INFO] Bắt đầu kết xuất hình ảnh định tính T4.5 cho góc LA-{angle_key}°")
        print("=" * 80)

        # 1. Nạp đúng 4 lát cắt mục tiêu từ cache test
        slices_data = load_target_slices_for_angle(
            dicom_dir=args.dicom_dir,
            cache_dir=args.cache_dir,
            angle_deg=angle_deg,
            targets=targets,
            num_view=args.num_view,
            num_detectors=args.num_detectors,
            input_size=args.input_size,
        )

        # Khởi tạo bộ lưu ảnh và metric cho từng lát cắt
        per_slice_images: Dict[str, Dict[str, np.ndarray]] = {}
        per_slice_metrics: Dict[str, Dict[str, Dict[str, float]]] = {}
        for pid, item in slices_data.items():
            gt_t = item["gt"].to(device)      # (1, 1, 256, 256)
            fbp_t = item["fbp_u"].to(device)  # (1, 1, 256, 256)
            gt_np = _tensor_to_2d_numpy(gt_t)
            fbp_np = _tensor_to_2d_numpy(fbp_t)
            fbp_psnr, fbp_ssim, fbp_rmse = compute_slice_metrics(fbp_t, gt_t)
            fbp_err = np.abs(fbp_np - gt_np)
            per_slice_images[pid] = {"GT": gt_np, "FBP": fbp_np}
            per_slice_metrics[pid] = {
                "FBP": {
                    "psnr": float(fbp_psnr),
                    "ssim": float(fbp_ssim),
                    "rmse": float(fbp_rmse),
                    "mae": float(np.mean(fbp_err)),
                    "max_err": float(np.max(fbp_err)),
                }
            }

        # 2. Chạy suy luận tuần tự từng mô hình (giải phóng VRAM ngay sau mỗi mô hình để vừa MIG 1g.18gb)
        ckpt_dirs = build_checkpoint_dirs(args.ckpt_root, angle_deg)
        ckpt_records: Dict[str, Any] = {}
        for method_label in LEARNED_METHODS:
            model, resolved_ckpt, hp = load_model_from_ckpt(
                method_label=method_label,
                ckpt_dir_or_file=ckpt_dirs[method_label],
                device=device,
            )
            ckpt_records[method_label] = {"ckpt_path": resolved_ckpt, "hparams": hp}

            with torch.no_grad():
                for pid, item in slices_data.items():
                    gt_t = item["gt"].to(device)
                    fbp_t = item["fbp_u"].to(device)
                    sino_t = item["sino"].to(device)
                    out = model(fbp_t, sino_t)
                    pred_t = out[0] if isinstance(out, (tuple, list)) else out  # (1, 1, 256, 256)
                    psnr_v, ssim_v, rmse_v = compute_slice_metrics(pred_t, gt_t)
                    pred_np = _tensor_to_2d_numpy(pred_t)
                    gt_np = per_slice_images[pid]["GT"]
                    err_np = np.abs(pred_np - gt_np)

                    per_slice_images[pid][method_label] = pred_np
                    per_slice_metrics[pid][method_label] = {
                        "psnr": float(psnr_v),
                        "ssim": float(ssim_v),
                        "rmse": float(rmse_v),
                        "mae": float(np.mean(err_np)),
                        "max_err": float(np.max(err_np)),
                    }

            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        # 3. Tính ngưỡng sai số chung vmax_err trên cả 6 phương pháp và 4 lát cắt ở góc này
        all_err_arrays = []
        for pid in targets:
            gt_np = per_slice_images[pid]["GT"]
            for method_label in METHOD_COLUMNS:
                if method_label == "GT":
                    continue
                all_err_arrays.append(np.abs(per_slice_images[pid][method_label] - gt_np))
        vmax_err = compute_shared_vmax_err(all_err_arrays)
        print(f"[INFO] LA-{angle_key}° shared display=[0.0, 1.0] | shared vmax_err={vmax_err:.4f}")

        # 4. Kết xuất 4 ảnh từng lát cắt và 1 ảnh lưới tổng hợp 4 bệnh nhân
        slice_records_for_grid: List[Dict[str, Any]] = []
        slices_meta: Dict[str, Any] = {}
        for pid, s_idx in targets.items():
            out_png = os.path.join(args.output_dir, f"qualitative_{angle_key}_{pid}_slice{s_idx}.png")
            render_slice_comparison_figure(
                patient_id=pid,
                slice_idx=s_idx,
                angle_deg=angle_deg,
                method_images=per_slice_images[pid],
                method_metrics=per_slice_metrics[pid],
                vmax_err=vmax_err,
                output_path=out_png,
            )
            print(f"[INFO] Đã lưu ảnh đối sánh: {out_png}")
            slice_records_for_grid.append(
                {
                    "patient_id": pid,
                    "slice_idx": s_idx,
                    "method_images": per_slice_images[pid],
                    "method_metrics": per_slice_metrics[pid],
                }
            )
            gt_np = per_slice_images[pid]["GT"]
            slices_meta[pid] = {
                "slice_idx": s_idx,
                "slice_path": slices_data[pid]["slice_path"],
                "gt_min": float(np.min(gt_np)),
                "gt_max": float(np.max(gt_np)),
                "output_png": out_png,
                "metrics": per_slice_metrics[pid],
            }

        grid_png = os.path.join(args.output_dir, f"qualitative_{angle_key}_grid.png")
        render_angle_grid_figure(
            angle_deg=angle_deg,
            slice_records=slice_records_for_grid,
            vmax_err=vmax_err,
            output_path=grid_png,
        )
        print(f"[INFO] Đã lưu ảnh lưới 4 bệnh nhân: {grid_png}")

        angles_payload[angle_key] = {
            "display_window": [0.0, 1.0],
            "vmax_err": vmax_err,
            "grid_png": grid_png,
            "checkpoints": ckpt_records,
            "slices": slices_meta,
        }

    meta_path = os.path.join(args.output_dir, "qualitative_metadata.json")
    metadata = build_metadata_payload(
        git_commit=git_commit,
        job_id=job_id,
        metrics_csv=args.metrics_csv,
        targets=targets,
        selection_details=selection_details,
        angles_payload=angles_payload,
    )
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)
    print(f"[INFO] Đã lưu siêu dữ liệu T4.5 tại: {meta_path}")


if __name__ == "__main__":
    main()
