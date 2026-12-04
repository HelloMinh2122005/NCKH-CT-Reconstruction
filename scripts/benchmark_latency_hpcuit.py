#!/usr/bin/env python3
"""
Đo lường độ trễ suy luận (Inference Latency Benchmark) trên phần cứng HPC-UIT.
Tuân thủ nghiêm ngặt giao thức khoa học:
  1. batch_size = 1
  2. Khởi động (warm-up): 10 lần suy luận bỏ qua đo lường
  # Cập nhật 2026-11-02 (GT-03 / Wave E): Nâng mặc định lên >= 20 lần chạy warm-up
  3. Đo lường chính thức: 50 lần lặp với torch.cuda.synchronize() trước và sau mỗi forward pass
  # Cập nhật 2026-11-02 (GT-03 / Wave E): Nâng mặc định lên >= 100 lần chạy đo lường chính thức
  4. Báo cáo: Mean ± Std thời gian suy luận (ms) và FPS
  5. Tuyệt đối không nội suy hay trộn lẫn với số liệu cũ trên A100.
"""

import os
import sys
import time
import argparse
import contextlib
import importlib
from pathlib import Path
import numpy as np
import torch

PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from baselines.eval_utils import find_best_val_checkpoint

# Danh sách 9 cột chuẩn của file CSV kết quả đo latency theo GT-03 / Wave E
# [2026-11-20 T1.9] Bổ sung cột peak_vram_mb (tổng cộng 10 cột)
CSV_COLUMNS = [
    "model",
    "mean_ms",
    "std_ms",
    "fps",
    "peak_vram_mb",
    "warmup_runs",
    "test_runs",
    "input_size",
    "views",
    "hardware_profile",
]


def format_csv_row(model, mean_ms, std_ms, fps, warmup_runs, test_runs, input_size, views, hardware_profile, peak_vram_mb=0.0):
    """Định dạng một dòng kết quả đo lường độ trễ cho tệp CSV."""
    return [
        str(model),
        f"{mean_ms:.3f}",
        f"{std_ms:.3f}",
        f"{fps:.2f}",
        f"{peak_vram_mb:.2f}",
        int(warmup_runs),
        int(test_runs),
        int(input_size),
        int(views),
        str(hardware_profile),
    ]


def parse_args(args=None):
    parser = argparse.ArgumentParser(description="Đo lường Latency trên GPU MIG HPC-UIT")
    parser.add_argument("--model", type=str, required=True,
                        choices=["fbp", "learn", "regformer", "dudotrans", "longformer", "longnet", "mamba", "solar", "solar_v1", "solar_v2f"],
                        help="Tên mô hình cần đo latency")
    parser.add_argument("--input_size", type=int, default=256, help="Kích thước ảnh vuông (mặc định 256)")
    parser.add_argument("--num_view", type=int, default=64, help="Số lượng góc chiếu (mặc định 64)")
    parser.add_argument("--num_detectors", type=int, default=512, help="Số kênh detector (mặc định 512)")
    parser.add_argument("--warmup_runs", type=int, default=20, help="Số lần chạy khởi động (mặc định 20, tuân thủ >=20 warm-up iterations)")
    parser.add_argument("--test_runs", type=int, default=100, help="Số lần đo lường chính thức (mặc định 100, tuân thủ >=100 timed iterations)")
    parser.add_argument("--angle_range_deg", type=float, default=120.0, help="Dải góc quét (mặc định 120.0)")
    parser.add_argument("--hardware_profile", type=str, default="HPC-UIT MIG Slice", help="Hồ sơ phần cứng đo lường (mặc định: HPC-UIT MIG Slice)")
    parser.add_argument("--output_csv", type=str, default=None, help="Đường dẫn file CSV xuất kết quả")
    parser.add_argument("--ckpt_path", type=str, default=None, help="Đường dẫn file hoặc thư mục checkpoint để nạp trọng số (T1.9)")
    return parser.parse_args(args)


# Bảng ánh xạ thống nhất giữa khóa mô hình CLI và lớp Lightning tương ứng
_LIGHTNING_MODEL_SPECS = {
    "learn": ("baselines.LEARN.models", "LEARN_LA"),
    "regformer": ("baselines.RegFormer.models", "RegFormer_LA"),
    "dudotrans": ("baselines.DuDoTrans.models", "DuDoTrans_LA"),
    "longformer": ("baselines.LEARN_Longformer.models", "LEARN_Longformer_LA"),
    "longnet": ("baselines.LEARN_LongNet.models", "LEARN_LongNet_LA"),
    "mamba": ("baselines.LEARN_Mamba.models", "LEARN_Mamba_LA"),
    "solar": ("baselines.SOLAR_DualMamba.models", "SOLAR_DualMamba_LA"),
    "solar_v1": ("baselines.SOLAR_DualMamba.models", "SOLAR_DualMamba_LA"),
    "solar_v2f": ("baselines.SOLAR_DualMamba.models", "SOLAR_DualMamba_LA"),
}


class FBPBenchmarkWrapper:
    """
    Vỏ bọc suy luận cho thuật toán giải tích FBP dùng trực tiếp toán tử fbp_op từ LEARN_LA.radon_transform.
    Đầu vào forward: fbp_input (B, 1, H, W), sino_input (B, 1, V, D) -> Đầu ra: ảnh FBP (B, 1, H, W).
    """

    def __init__(self, fbp_op):
        self.fbp_op = fbp_op

    def to(self, device):
        # Đưa toán tử ODL/PyTorch sang thiết bị tính toán đích (CUDA hoặc CPU)
        if hasattr(self.fbp_op, "to"):
            self.fbp_op = self.fbp_op.to(device)
        return self

    def eval(self):
        if hasattr(self.fbp_op, "eval"):
            self.fbp_op.eval()
        return self

    def __call__(self, fbp_input, sino_input):
        # Tái tạo trực tiếp từ sinogram đo đạc: (B, 1, V=64, D=512) -> (B, 1, H=256, W=256)
        return self.fbp_op(sino_input)


@contextlib.contextmanager
def _allow_unsafe_torch_load():
    """
    Tạm thời ép weights_only=False cho torch.load khi nạp checkpoint PyTorch Lightning
    trên PyTorch 2.6+ (chứa numpy scalar trong hyper_parameters).
    """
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


def _resolve_checkpoint_path(ckpt_path):
    """Phân giải đường dẫn checkpoint từ tệp hoặc thư mục (dùng find_best_val_checkpoint loại trừ last.ckpt)."""
    if not ckpt_path:
        return None
    if os.path.isdir(ckpt_path):
        return find_best_val_checkpoint(ckpt_path)
    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(
            f"CRITICAL ERROR: Không tìm thấy tệp checkpoint '{ckpt_path}' (NO fallback)."
        )
    return ckpt_path


def _extract_hparams_summary(model):
    """Trích xuất các siêu tham số cốt lõi (n_iterations, untie_regularizer, scan_impl) để ghi log đối soát."""
    hparams = getattr(model, "hparams", None)

    def _pick(key):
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


def load_model(args, device):
    """Khởi tạo mô hình dựa trên tên được chọn."""
    start_ang = float(np.deg2rad(-args.angle_range_deg / 2.0))
    end_ang = float(np.deg2rad(args.angle_range_deg / 2.0))

    # Nhánh riêng cho FBP giải tích: chỉ dựng toán tử fbp_op, không khởi tạo mạng CNN của LEARN_LA
    if args.model == "fbp":
        from baselines.LEARN.models import LEARN_LA
        # Gọi hàm radon_transform không qua instance để tránh cấp phát VRAM cho 14 block CNN
        _, fbp_op = LEARN_LA.radon_transform(
            None,
            num_view=args.num_view,
            start_ang=start_ang,
            end_ang=end_ang,
            num_detectors=args.num_detectors,
            input_size=args.input_size,
        )
        model = FBPBenchmarkWrapper(fbp_op)
        model.to(device)
        model.eval()
        print(
            f"[INFO] Loaded model=fbp | ckpt_path=<none (analytical FBP)> | "
            f"hparams: n_iterations=N/A, untie_regularizer=N/A, scan_impl=N/A"
        )
        return model

    if args.model not in _LIGHTNING_MODEL_SPECS:
        raise ValueError(f"Unknown model: {args.model}")

    # [2026-11-20 T1.9] Nạp trọng số checkpoint từ file hoặc thư mục nếu được chỉ định
    # [2026-12-04 T4.4] Phân giải và kiểm tra fail-fast checkpoint trước khi nạp module nặng; nạp qua <Class>.load_from_checkpoint để giữ nguyên hyper_parameters (như v2F untie_regularizer=True, scan_impl='cuda')
    raw_ckpt_path = getattr(args, "ckpt_path", None)
    resolved_ckpt = _resolve_checkpoint_path(raw_ckpt_path)

    mod_path, cls_name = _LIGHTNING_MODEL_SPECS[args.model]
    model_mod = importlib.import_module(mod_path)
    model_cls = getattr(model_mod, cls_name)

    if resolved_ckpt is not None:
        print(f"[INFO] Nạp trọng số checkpoint bằng {cls_name}.load_from_checkpoint từ: {resolved_ckpt}")
        with _allow_unsafe_torch_load():
            model = model_cls.load_from_checkpoint(resolved_ckpt, map_location=device)
    else:
        init_kwargs = dict(
            num_view=args.num_view,
            num_detectors=args.num_detectors,
            start_ang=start_ang,
            end_ang=end_ang,
            input_size=args.input_size,
        )
        if args.model == "solar_v2f":
            # Khi benchmark kiến trúc v2-F không kèm ckpt, khởi tạo đúng cấu hình v2-F
            init_kwargs.update(
                untie_regularizer=True,
                scan_impl="cuda",
                cg_curv_guard=True,
            )
        model = model_cls(**init_kwargs)

    model.to(device)
    model.eval()

    hp = _extract_hparams_summary(model)
    print(
        f"[INFO] Loaded model={args.model} | ckpt_path={resolved_ckpt or '<uninitialized>'} | "
        f"hparams: n_iterations={hp['n_iterations']}, untie_regularizer={hp['untie_regularizer']}, scan_impl={hp['scan_impl']}"
    )
    return model


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Bắt đầu benchmark latency cho mô hình: {args.model.upper()}")
    print(f"[INFO] Thiết bị: {device}")
    if torch.cuda.is_available():
        print(f"[INFO] Tên GPU: {torch.cuda.get_device_name(0)}")

    model = load_model(args, device)

    # Dữ liệu đầu vào giả lập batch=1
    # fbp: [1, 1, H, W], sino: [1, 1, num_view, num_detectors]
    # Khởi tạo tensor giả lập chuẩn xác FP32 (float32) và batch_size=1
    fbp_input = torch.randn(1, 1, args.input_size, args.input_size, dtype=torch.float32, device=device)
    sino_input = torch.randn(1, 1, args.num_view, args.num_detectors, dtype=torch.float32, device=device)

    # Ràng buộc kiểm tra nghiêm ngặt (invariants): batch size = 1, dtype = float32
    assert fbp_input.shape[0] == 1 and sino_input.shape[0] == 1, "Batch size bắt buộc phải bằng 1"
    assert fbp_input.dtype == torch.float32 and sino_input.dtype == torch.float32, "Dữ liệu đầu vào bắt buộc là FP32"
    assert fbp_input.shape[2:] == (args.input_size, args.input_size), "Kích thước ảnh fbp_input không khớp input_size"
    assert sino_input.shape[2:] == (args.num_view, args.num_detectors), "Kích thước sinogram không khớp num_view và num_detectors"

    # [2026-11-20 T1.9] Reset thống kê bộ nhớ VRAM trước khi đo lường
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    print(f"[INFO] Thực hiện {args.warmup_runs} lượt warm-up...")
    with torch.no_grad():
        for _ in range(args.warmup_runs):
            _ = model(fbp_input, sino_input)
            if torch.cuda.is_available():
                torch.cuda.synchronize()

    print(f"[INFO] Đo lường chính thức qua {args.test_runs} lượt...")
    latencies_ms = []
    with torch.no_grad():
        for _ in range(args.test_runs):
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t0 = time.perf_counter()

            _ = model(fbp_input, sino_input)

            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t1 = time.perf_counter()
            latencies_ms.append((t1 - t0) * 1000.0)

    mean_ms = float(np.mean(latencies_ms))
    std_ms = float(np.std(latencies_ms))
    fps = 1000.0 / mean_ms
    # [2026-11-20 T1.9] Đo lường đỉnh bộ nhớ VRAM (MB)
    peak_vram_mb = float(torch.cuda.max_memory_allocated() / (1024 ** 2)) if torch.cuda.is_available() else 0.0

    print("=" * 70)
    print(f"📊 KẾT QUẢ ĐỘ TRỄ SUY LUẬN (LATENCY BENCHMARK):")
    print(f"  • Mô hình:          {args.model.upper()}")
    print(f"  • Mean Latency:     {mean_ms:.2f} ms")
    print(f"  • Std Latency:      {std_ms:.2f} ms")
    print(f"  • FPS:              {fps:.2f} frames/sec")
    print(f"  • Peak VRAM:        {peak_vram_mb:.2f} MB ({peak_vram_mb / 1024:.2f} GB)")
    print(f"  • Hardware Profile: {args.hardware_profile}")
    print("=" * 70)

    if args.output_csv:
        import csv
        file_exists = os.path.isfile(args.output_csv)
        os.makedirs(os.path.dirname(os.path.abspath(args.output_csv)), exist_ok=True)
        with open(args.output_csv, mode="a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            if not file_exists:
                writer.writerow(CSV_COLUMNS)
            row = format_csv_row(
                model=args.model,
                mean_ms=mean_ms,
                std_ms=std_ms,
                fps=fps,
                warmup_runs=args.warmup_runs,
                test_runs=args.test_runs,
                input_size=args.input_size,
                views=args.num_view,
                hardware_profile=args.hardware_profile,
                peak_vram_mb=peak_vram_mb,
            )
            writer.writerow(row)
        print(f"[INFO] Đã ghi kết quả vào CSV: {args.output_csv}")


if __name__ == "__main__":
    main()
