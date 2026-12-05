#!/usr/bin/env python3
"""
Công cụ nghiệm thu kết quả đánh giá lại SSIM float64 (SSIM-FP64-FIX).

Kiểm tra:
1. Từng cặp tệp (old_csv, new_csv):
   - Khớp tuyệt đối tập khóa (method, angle, patient_id, slice_idx), không thiếu/dư/trùng khóa.
   - Đủ đúng 757 lát cắt cho mỗi cặp (method, angle) (hoặc --expected_slices).
   - max|ΔPSNR| <= 1e-3 dB và max|ΔRMSE| <= 1e-6 (thoát mã lỗi khác 0 nếu vượt ngưỡng).
   - In bảng thống kê theo từng (method, angle): mean(ΔSSIM), min(ΔSSIM), max(ΔSSIM)
     với ΔSSIM = ssim_new - ssim_old, cùng 4-patient mean ± std (ddof=1) cho SSIM cũ và mới.
2. Hai tệp FBP mới (fbp_90_per_slice_results_ssimfp64.csv, fbp_120_per_slice_results_ssimfp64.csv):
   - Đối chiếu trung bình PSNR và RMSE trên 4 bệnh nhân với số đo log chính thức
     của job hpc-uit:10432 (90°) và hpc-uit:42456 (120°).
   - In thống kê SSIM mới 4 bệnh nhân (mean ± std, ddof=1) so với SSIM cũ đã log.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

# Tập cột chuẩn bắt buộc trong CSV per-slice theo metrics-decision.md
REQUIRED_COLUMNS = (
    "method",
    "angle",
    "patient_id",
    "slice_idx",
    "psnr",
    "ssim",
    "rmse",
    "job_id",
)

# 5 cặp tệp (cũ TF32, mới float64) chuẩn trong reports/hpc-uit-55p/
DEFAULT_PAIR_FILENAMES: Tuple[Tuple[str, str], ...] = (
    ("benchmark_per_slice_results.csv", "benchmark_per_slice_results_ssimfp64.csv"),
    ("wave_c_120_per_slice_results.csv", "wave_c_120_per_slice_results_ssimfp64.csv"),
    ("solar_v2_test_per_slice_results.csv", "solar_v2_test_per_slice_results_ssimfp64.csv"),
    ("wave_b_ablation_90_per_slice_results.csv", "wave_b_ablation_90_per_slice_results_ssimfp64.csv"),
    ("wave_b_ablation_120_per_slice_results.csv", "wave_b_ablation_120_per_slice_results_ssimfp64.csv"),
)

# Số đo tham chiếu chính thức từ log job 10432.out (90°) và 42456.out (120°)
FBP_LOG_REFERENCES: Dict[int, Dict[str, object]] = {
    90: {
        "job_id": "10432",
        "psnr_mean": 12.2725,
        "psnr_std": 0.1567,
        "ssim_mean": 0.5008,
        "ssim_std": 0.0954,
        "rmse_mean": 0.289391,
        "rmse_std": 0.010774,
        "expected_slices": 757,
        "patient_counts": {"L058": 210, "L064": 209, "L094": 136, "L107": 202},
    },
    120: {
        "job_id": "42456",
        "psnr_mean": 13.9015,
        "psnr_std": 0.6163,
        "ssim_mean": 0.5426,
        "ssim_std": 0.0844,
        "rmse_mean": 0.218877,
        "rmse_std": 0.019228,
        "expected_slices": 757,
        "patient_counts": {"L058": 210, "L064": 209, "L094": 136, "L107": 202},
    },
}

SliceKey = Tuple[str, float, str, int]


@dataclass
class SliceRecord:
    """Bản ghi số liệu một lát cắt CT từ tệp CSV per-slice."""

    method: str
    angle: float
    patient_id: str
    slice_idx: int
    psnr: float
    ssim: float
    rmse: float
    job_id: str


@dataclass
class GroupPairStats:
    """Kết quả đối chiếu theo từng nhóm (method, angle) giữa CSV cũ và CSV mới."""

    method: str
    angle: float
    slice_count: int
    patient_count: int
    max_abs_dpsnr: float
    max_abs_drmse: float
    mean_dssim: float
    min_dssim: float
    max_dssim: float
    old_ssim_mean: float
    old_ssim_std: float
    new_ssim_mean: float
    new_ssim_std: float
    passed: bool
    failures: List[str]


@dataclass
class FbpCheckStats:
    """Kết quả kiểm tra tệp FBP _ssimfp64 so với log 10432 / 42456."""

    angle: int
    ref_job_id: str
    slice_count: int
    patient_count: int
    new_psnr_mean: float
    new_psnr_std: float
    ref_psnr_mean: float
    abs_dpsnr_mean: float
    new_rmse_mean: float
    new_rmse_std: float
    ref_rmse_mean: float
    abs_drmse_mean: float
    old_ssim_mean: float
    old_ssim_std: float
    new_ssim_mean: float
    new_ssim_std: float
    passed: bool
    failures: List[str]


def _mean(values: Sequence[float]) -> float:
    """Tính trung bình cộng cho dãy số khác rỗng."""
    if not values:
        raise ValueError("Không thể tính trung bình của dãy rỗng.")
    return sum(values) / float(len(values))


def _std_ddof1(values: Sequence[float]) -> float:
    """Tính độ lệch chuẩn mẫu (ddof=1) qua các bệnh nhân."""
    n = len(values)
    if n <= 1:
        return 0.0
    m = _mean(values)
    return math.sqrt(sum((v - m) ** 2 for v in values) / float(n - 1))


def load_per_slice_csv(csv_path: Path) -> Dict[SliceKey, SliceRecord]:
    """
    Đọc tệp CSV per-slice và lập chỉ mục duy nhất theo khóa (method, angle, patient_id, slice_idx).
    Báo lỗi ngay nếu thiếu tệp, thiếu cột, giá trị NaN/Inf hoặc trùng lặp khóa.
    """
    if not csv_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy tệp CSV: {csv_path}")

    records: Dict[SliceKey, SliceRecord] = {}
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise ValueError(f"Tệp CSV rỗng hoặc thiếu header: {csv_path}")
        missing_cols = [col for col in REQUIRED_COLUMNS if col not in reader.fieldnames]
        if missing_cols:
            raise ValueError(f"Tệp {csv_path} thiếu các cột bắt buộc: {missing_cols}")

        for line_no, row in enumerate(reader, start=2):
            method = str(row["method"]).strip()
            angle = round(float(row["angle"]), 4)
            patient_id = str(row["patient_id"]).strip()
            slice_idx = int(float(row["slice_idx"]))
            psnr = float(row["psnr"])
            ssim = float(row["ssim"])
            rmse = float(row["rmse"])
            job_id = str(row["job_id"]).strip()

            for metric_name, val in (("psnr", psnr), ("ssim", ssim), ("rmse", rmse)):
                if not math.isfinite(val):
                    raise ValueError(
                        f"Giá trị không hữu hạn ({metric_name}={val}) tại {csv_path}:{line_no}"
                    )

            key: SliceKey = (method, angle, patient_id, slice_idx)
            if key in records:
                raise ValueError(f"Trùng khóa {key} trong {csv_path} tại dòng {line_no}")
            records[key] = SliceRecord(
                method=method,
                angle=angle,
                patient_id=patient_id,
                slice_idx=slice_idx,
                psnr=psnr,
                ssim=ssim,
                rmse=rmse,
                job_id=job_id,
            )

    if not records:
        raise ValueError(f"Tệp CSV không chứa dòng dữ liệu nào: {csv_path}")
    return records


def compare_csv_pair(
    old_csv: Path,
    new_csv: Path,
    expected_slices: int = 757,
    psnr_tol: float = 1e-3,
    rmse_tol: float = 1e-6,
) -> Tuple[List[GroupPairStats], List[str]]:
    """
    So sánh nghiêm ngặt một cặp (old_csv, new_csv) theo từng nhóm (method, angle).

    Trả về:
        (danh_sách_thống_kê_từng_nhóm, danh_sách_lỗi_cấp_tệp)
    """
    pair_errors: List[str] = []
    old_records = load_per_slice_csv(old_csv)
    new_records = load_per_slice_csv(new_csv)

    old_keys = set(old_records.keys())
    new_keys = set(new_records.keys())
    if old_keys != new_keys:
        missing_in_new = sorted(old_keys - new_keys)
        extra_in_new = sorted(new_keys - old_keys)
        pair_errors.append(
            f"Lệch tập khóa giữa {old_csv.name} và {new_csv.name}: "
            f"thiếu trong mới={len(missing_in_new)} (vd: {missing_in_new[:3]}), "
            f"dư trong mới={len(extra_in_new)} (vd: {extra_in_new[:3]})"
        )

    # Nhóm theo (method, angle) trên tập khóa giao nhau để vẫn in chẩn đoán đầy đủ
    grouped_keys: Dict[Tuple[str, float], List[SliceKey]] = defaultdict(list)
    for key in sorted(old_keys | new_keys):
        grouped_keys[(key[0], key[1])].append(key)

    group_stats: List[GroupPairStats] = []
    for (method, angle), keys in sorted(grouped_keys.items()):
        failures: List[str] = []
        shared_keys = [k for k in keys if k in old_records and k in new_records]
        if len(keys) != expected_slices or len(shared_keys) != expected_slices:
            failures.append(
                f"({method}, {angle:.1f}°): số lát khớp={len(shared_keys)}/{len(keys)}, kỳ vọng={expected_slices}"
            )

        if not shared_keys:
            group_stats.append(
                GroupPairStats(
                    method=method,
                    angle=angle,
                    slice_count=0,
                    patient_count=0,
                    max_abs_dpsnr=float("inf"),
                    max_abs_drmse=float("inf"),
                    mean_dssim=float("nan"),
                    min_dssim=float("nan"),
                    max_dssim=float("nan"),
                    old_ssim_mean=float("nan"),
                    old_ssim_std=float("nan"),
                    new_ssim_mean=float("nan"),
                    new_ssim_std=float("nan"),
                    passed=False,
                    failures=failures,
                )
            )
            continue

        abs_dpsnr_list: List[float] = []
        abs_drmse_list: List[float] = []
        dssim_list: List[float] = []
        patient_old_ssim: Dict[str, List[float]] = defaultdict(list)
        patient_new_ssim: Dict[str, List[float]] = defaultdict(list)

        for key in shared_keys:
            r_old = old_records[key]
            r_new = new_records[key]
            abs_dpsnr_list.append(abs(r_new.psnr - r_old.psnr))
            abs_drmse_list.append(abs(r_new.rmse - r_old.rmse))
            dssim_list.append(r_new.ssim - r_old.ssim)
            patient_old_ssim[r_old.patient_id].append(r_old.ssim)
            patient_new_ssim[r_new.patient_id].append(r_new.ssim)

        max_abs_dpsnr = max(abs_dpsnr_list)
        max_abs_drmse = max(abs_drmse_list)
        if max_abs_dpsnr > psnr_tol:
            failures.append(
                f"({method}, {angle:.1f}°): max|ΔPSNR|={max_abs_dpsnr:.6f} dB > {psnr_tol:.6f} dB"
            )
        if max_abs_drmse > rmse_tol:
            failures.append(
                f"({method}, {angle:.1f}°): max|ΔRMSE|={max_abs_drmse:.8f} > {rmse_tol:.8f}"
            )

        sorted_pids = sorted(patient_old_ssim.keys())
        old_p_means = [_mean(patient_old_ssim[pid]) for pid in sorted_pids]
        new_p_means = [_mean(patient_new_ssim[pid]) for pid in sorted_pids]

        group_stats.append(
            GroupPairStats(
                method=method,
                angle=angle,
                slice_count=len(shared_keys),
                patient_count=len(sorted_pids),
                max_abs_dpsnr=max_abs_dpsnr,
                max_abs_drmse=max_abs_drmse,
                mean_dssim=_mean(dssim_list),
                min_dssim=min(dssim_list),
                max_dssim=max(dssim_list),
                old_ssim_mean=_mean(old_p_means),
                old_ssim_std=_std_ddof1(old_p_means),
                new_ssim_mean=_mean(new_p_means),
                new_ssim_std=_std_ddof1(new_p_means),
                passed=(not failures and not pair_errors),
                failures=failures,
            )
        )

    return group_stats, pair_errors


def verify_fbp_csv(
    fbp_csv: Path,
    angle: int,
    psnr_tol: float = 1e-3,
    rmse_tol: float = 1e-6,
) -> FbpCheckStats:
    """
    Kiểm tra tệp FBP _ssimfp64.csv so với giá trị log chính thức từ job 10432 (90°) / 42456 (120°).
    """
    if angle not in FBP_LOG_REFERENCES:
        raise ValueError(f"Không có mốc tham chiếu FBP cho góc {angle}° (chỉ hỗ trợ 90 và 120).")
    ref = FBP_LOG_REFERENCES[angle]
    records = load_per_slice_csv(fbp_csv)

    failures: List[str] = []
    expected_slices = int(ref["expected_slices"])
    if len(records) != expected_slices:
        failures.append(
            f"FBP {angle}°: số dòng={len(records)}, kỳ vọng={expected_slices}"
        )

    patient_psnr: Dict[str, List[float]] = defaultdict(list)
    patient_ssim: Dict[str, List[float]] = defaultdict(list)
    patient_rmse: Dict[str, List[float]] = defaultdict(list)

    for rec in records.values():
        if rec.method != "FBP":
            failures.append(f"FBP {angle}°: gặp method={rec.method!r} != 'FBP'")
            break
        if int(round(rec.angle)) != angle:
            failures.append(f"FBP {angle}°: gặp angle={rec.angle} != {angle}")
            break
        patient_psnr[rec.patient_id].append(rec.psnr)
        patient_ssim[rec.patient_id].append(rec.ssim)
        patient_rmse[rec.patient_id].append(rec.rmse)

    actual_counts = {pid: len(vals) for pid, vals in sorted(patient_psnr.items())}
    if actual_counts != ref["patient_counts"]:
        failures.append(
            f"FBP {angle}°: phân bố lát cắt theo bệnh nhân={actual_counts}, kỳ vọng={ref['patient_counts']}"
        )

    sorted_pids = sorted(patient_psnr.keys())
    p_psnrs = [_mean(patient_psnr[pid]) for pid in sorted_pids]
    p_ssims = [_mean(patient_ssim[pid]) for pid in sorted_pids]
    p_rmses = [_mean(patient_rmse[pid]) for pid in sorted_pids]

    new_psnr_mean = _mean(p_psnrs)
    new_psnr_std = _std_ddof1(p_psnrs)
    new_rmse_mean = _mean(p_rmses)
    new_rmse_std = _std_ddof1(p_rmses)
    new_ssim_mean = _mean(p_ssims)
    new_ssim_std = _std_ddof1(p_ssims)

    ref_psnr_mean = float(ref["psnr_mean"])
    ref_rmse_mean = float(ref["rmse_mean"])
    abs_dpsnr_mean = abs(new_psnr_mean - ref_psnr_mean)
    abs_drmse_mean = abs(new_rmse_mean - ref_rmse_mean)

    if abs_dpsnr_mean > psnr_tol:
        failures.append(
            f"FBP {angle}° (vs job {ref['job_id']}): |ΔPSNR_mean|={abs_dpsnr_mean:.6f} dB > {psnr_tol:.6f} dB"
        )
    if abs_drmse_mean > rmse_tol:
        failures.append(
            f"FBP {angle}° (vs job {ref['job_id']}): |ΔRMSE_mean|={abs_drmse_mean:.8f} > {rmse_tol:.8f}"
        )

    return FbpCheckStats(
        angle=angle,
        ref_job_id=str(ref["job_id"]),
        slice_count=len(records),
        patient_count=len(sorted_pids),
        new_psnr_mean=new_psnr_mean,
        new_psnr_std=new_psnr_std,
        ref_psnr_mean=ref_psnr_mean,
        abs_dpsnr_mean=abs_dpsnr_mean,
        new_rmse_mean=new_rmse_mean,
        new_rmse_std=new_rmse_std,
        ref_rmse_mean=ref_rmse_mean,
        abs_drmse_mean=abs_drmse_mean,
        old_ssim_mean=float(ref["ssim_mean"]),
        old_ssim_std=float(ref["ssim_std"]),
        new_ssim_mean=new_ssim_mean,
        new_ssim_std=new_ssim_std,
        passed=(len(failures) == 0),
        failures=failures,
    )


def _print_pair_report(old_csv: Path, new_csv: Path, stats: Sequence[GroupPairStats], pair_errors: Sequence[str]) -> None:
    """In bảng đối chiếu (method, angle) giữa một cặp CSV cũ và mới."""
    print(f"\n=== ĐỐI CHIẾU: {old_csv.name} -> {new_csv.name} ===")
    for err in pair_errors:
        print(f"  [FAIL] {err}")
    header = (
        f"{'Method':<22} {'Angle':>6} {'N':>5} {'max|ΔPSNR|':>11} {'max|ΔRMSE|':>12} "
        f"{'mean(ΔSSIM)':>12} {'min(ΔSSIM)':>11} {'max(ΔSSIM)':>11} "
        f"{'Old SSIM (4BN ddof=1)':>23} {'New SSIM (4BN ddof=1)':>23} {'Status':>7}"
    )
    print(header)
    print("-" * len(header))
    for st in stats:
        old_str = f"{st.old_ssim_mean:.4f} ± {st.old_ssim_std:.4f}"
        new_str = f"{st.new_ssim_mean:.4f} ± {st.new_ssim_std:.4f}"
        status = "PASS" if (st.passed and not pair_errors) else "FAIL"
        print(
            f"{st.method:<22} {st.angle:>6.1f} {st.slice_count:>5d} "
            f"{st.max_abs_dpsnr:>11.6f} {st.max_abs_drmse:>12.8f} "
            f"{st.mean_dssim:>+12.6f} {st.min_dssim:>+11.6f} {st.max_dssim:>+11.6f} "
            f"{old_str:>23} {new_str:>23} {status:>7}"
        )
        for fail_msg in st.failures:
            print(f"  [FAIL] {fail_msg}")


def _print_fbp_report(fbp_stats: FbpCheckStats) -> None:
    """In bảng đối chiếu FBP so với log chính thức 10432 / 42456."""
    print(f"\n=== ĐỐI CHIẾU FBP {fbp_stats.angle}° (tham chiếu hpc-uit:{fbp_stats.ref_job_id}) ===")
    print(
        f"  Slices={fbp_stats.slice_count} (patients={fbp_stats.patient_count}) | "
        f"PSNR={fbp_stats.new_psnr_mean:.4f} ± {fbp_stats.new_psnr_std:.4f} dB "
        f"(ref={fbp_stats.ref_psnr_mean:.4f}, |Δ|={fbp_stats.abs_dpsnr_mean:.6f}) | "
        f"RMSE={fbp_stats.new_rmse_mean:.6f} ± {fbp_stats.new_rmse_std:.6f} "
        f"(ref={fbp_stats.ref_rmse_mean:.6f}, |Δ|={fbp_stats.abs_drmse_mean:.8f})"
    )
    print(
        f"  SSIM (4BN ddof=1): old={fbp_stats.old_ssim_mean:.4f} ± {fbp_stats.old_ssim_std:.4f} -> "
        f"new={fbp_stats.new_ssim_mean:.4f} ± {fbp_stats.new_ssim_std:.4f} | "
        f"Status={'PASS' if fbp_stats.passed else 'FAIL'}"
    )
    for fail_msg in fbp_stats.failures:
        print(f"  [FAIL] {fail_msg}")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """Phân tích tham số dòng lệnh cho công cụ nghiệm thu SSIM-FP64."""
    parser = argparse.ArgumentParser(
        description="Nghiệm thu kết quả rescore SSIM float64 so với các tệp CSV TF32 cũ và log FBP 10432/42456."
    )
    parser.add_argument(
        "--pair",
        action="append",
        nargs=2,
        metavar=("OLD_CSV", "NEW_CSV"),
        default=None,
        help="Cặp (CSV cũ, CSV mới) cần kiểm tra. Có thể truyền nhiều lần.",
    )
    parser.add_argument(
        "--reports_dir",
        type=Path,
        default=Path("reports/hpc-uit-55p"),
        help="Thư mục chứa các CSV mặc định khi không truyền --pair (mặc định: reports/hpc-uit-55p).",
    )
    parser.add_argument("--fbp_90", type=Path, default=None, help="Đường dẫn fbp_90_per_slice_results_ssimfp64.csv.")
    parser.add_argument("--fbp_120", type=Path, default=None, help="Đường dẫn fbp_120_per_slice_results_ssimfp64.csv.")
    parser.add_argument("--skip_fbp", action="store_true", help="Bỏ qua kiểm tra FBP ở chế độ mặc định.")
    parser.add_argument("--expected_slices", type=int, default=757, help="Số lát chuẩn mỗi (method, angle) (mặc định: 757).")
    parser.add_argument("--psnr_tol", type=float, default=1e-3, help="Ngưỡng chấp nhận max|ΔPSNR| (mặc định: 1e-3 dB).")
    parser.add_argument("--rmse_tol", type=float, default=1e-6, help="Ngưỡng chấp nhận max|ΔRMSE| (mặc định: 1e-6).")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Điểm vào chính: chạy nghiệm thu và trả mã thoát 0 (PASS) hoặc 1 (FAIL)."""
    args = parse_args(argv)
    all_passed = True

    using_default_mode = args.pair is None and args.fbp_90 is None and args.fbp_120 is None
    pairs: List[Tuple[Path, Path]] = []
    if args.pair:
        pairs = [(Path(old_p), Path(new_p)) for old_p, new_p in args.pair]
    elif using_default_mode:
        pairs = [
            (args.reports_dir / old_name, args.reports_dir / new_name)
            for old_name, new_name in DEFAULT_PAIR_FILENAMES
        ]

    for old_csv, new_csv in pairs:
        try:
            stats, pair_errors = compare_csv_pair(
                old_csv=old_csv,
                new_csv=new_csv,
                expected_slices=args.expected_slices,
                psnr_tol=args.psnr_tol,
                rmse_tol=args.rmse_tol,
            )
            _print_pair_report(old_csv, new_csv, stats, pair_errors)
            if pair_errors or any(not st.passed for st in stats):
                all_passed = False
        except Exception as exc:
            print(f"\n[FAIL] Lỗi khi kiểm tra cặp ({old_csv}, {new_csv}): {exc}", file=sys.stderr)
            all_passed = False

    fbp_targets: List[Tuple[int, Path]] = []
    if args.fbp_90 is not None:
        fbp_targets.append((90, args.fbp_90))
    if args.fbp_120 is not None:
        fbp_targets.append((120, args.fbp_120))
    if using_default_mode and not args.skip_fbp:
        fbp_targets = [
            (90, args.reports_dir / "fbp_90_per_slice_results_ssimfp64.csv"),
            (120, args.reports_dir / "fbp_120_per_slice_results_ssimfp64.csv"),
        ]

    for angle, fbp_path in fbp_targets:
        try:
            fbp_stats = verify_fbp_csv(
                fbp_csv=fbp_path,
                angle=angle,
                psnr_tol=args.psnr_tol,
                rmse_tol=args.rmse_tol,
            )
            _print_fbp_report(fbp_stats)
            if not fbp_stats.passed:
                all_passed = False
        except Exception as exc:
            print(f"\n[FAIL] Lỗi khi kiểm tra FBP {angle}° ({fbp_path}): {exc}", file=sys.stderr)
            all_passed = False

    if not pairs and not fbp_targets:
        print("[FAIL] Không có cặp CSV hoặc tệp FBP nào được chỉ định để kiểm tra.", file=sys.stderr)
        return 1

    print("\n" + ("=" * 60))
    print(f"KẾT LUẬN NGHIỆM THU SSIM-FP64: {'PASS' if all_passed else 'FAIL'}")
    print("=" * 60)
    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
