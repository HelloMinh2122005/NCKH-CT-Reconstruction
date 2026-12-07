#!/usr/bin/env python3
"""
Cổng kiểm tra tương đương A3 trên bệnh nhân L094 (chạy trước khi chấm 40 BN mở rộng).

Quy trình:
1. Đưa dữ liệu DICOM thô của L094 từ thư mục tạm (--raw_dir) qua đúng đường xử lý mới:
   - build_aapm_ext_split.py (sắp xếp theo z tăng dần, tạo symlink tương đối và bảng ánh xạ SOPInstanceUID)
   - data/aapm/prepare_data_sinogram_LA.py --splits test --test_patients L094 cho cả 90° và 120°
2. Khớp đủ 136 lát cắt giữa cache cũ (datasets/aapm/limited_angle/test/) và cache mới theo SOPInstanceUID
   (tuyệt đối KHÔNG ghép theo chỉ số file vì thứ tự z có thể khác thứ tự tên tệp cũ).
3. Kiểm tra gt, sino và fbp_u ở cả hai góc: max|new - old| <= 1e-5 * max(|old|).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import subprocess
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

try:
    import pydicom
except ImportError:
    pydicom = None

from scripts.build_aapm_ext_split import build_ext_split


def _read_sop_uid(dicom_path: Path) -> str:
    """Đọc SOPInstanceUID từ tiêu đề DICOM (không nạp pixel_array)."""
    if pydicom is None:
        raise ImportError("Thiếu thư viện 'pydicom' để đọc SOPInstanceUID từ DICOM.")
    reader = getattr(pydicom, "dcmread", None) or getattr(pydicom, "read_file")
    dcm = reader(str(dicom_path), stop_before_pixels=True)
    sop = str(getattr(dcm, "SOPInstanceUID", "") or "").strip()
    if not sop:
        raise ValueError(f"Thiếu SOPInstanceUID trong tệp DICOM: {dicom_path}")
    return sop


def _find_dicom_in_raw(raw_root: Path, patient_id: str, target_basename: str) -> Optional[Path]:
    """Tìm tệp DICOM theo basename trong raw/<PID>/full_3mm/ hoặc raw/<PID>/."""
    candidates = [
        raw_root / patient_id / "full_3mm" / target_basename,
        raw_root / patient_id / target_basename,
        raw_root / "full_3mm" / target_basename,
        raw_root / target_basename,
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def load_new_sop_to_stem(new_split_dir: Path, patient_id: str) -> Dict[str, str]:
    """Đọc ánh xạ SOPInstanceUID -> stem cache mới từ bảng slice_index_sop_map.{json,csv}."""
    json_path = new_split_dir / "slice_index_sop_map.json"
    csv_path = new_split_dir / "test" / patient_id / "slice_index_sop_map.csv"

    rows: List[Dict[str, object]] = []
    if json_path.is_file():
        payload = json.loads(json_path.read_text(encoding="utf-8"))
        rows = [r for r in payload.get("records", []) if str(r.get("patient_id", "")).strip() == patient_id]
    elif csv_path.is_file():
        with csv_path.open("r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
    else:
        raise FileNotFoundError(
            f"Không tìm thấy bảng ánh xạ mới tại '{json_path}' hoặc '{csv_path}'."
        )

    mapping: Dict[str, str] = {}
    for row in rows:
        sop = str(row["sop_instance_uid"]).strip()
        stem = os.path.splitext(str(row["symlink_name"]).strip())[0]
        if sop in mapping:
            raise ValueError(f"Trùng SOPInstanceUID '{sop}' trong bảng ánh xạ mới.")
        mapping[sop] = stem
    return mapping


def load_old_sop_to_stem(
    old_split_dir: Optional[Path],
    old_raw_dir: Optional[Path],
    old_sop_map_path: Optional[Path],
    patient_id: str,
) -> Dict[str, str]:
    """
    Xây dựng ánh xạ SOPInstanceUID -> stem cache cũ của L094:
    - Nếu có --old_sop_map: đọc trực tiếp từ JSON/CSV.
    - Nếu có old_split_dir/test/<PID>/full_3mm/: đọc os.readlink từng symlink cũ rồi tra DICOM gốc từ
      đích symlink hoặc từ old_raw_dir (hỗ trợ trường hợp raw cũ trên cụm đã xóa và chép bản L094 vào tmp raw).
    - Dự phòng cuối: quét sorted(*.dcm/*.IMA) trong old_raw_dir giống download_aapm_from_manifest.py.
    """
    if old_sop_map_path and old_sop_map_path.is_file():
        mapping: Dict[str, str] = {}
        if old_sop_map_path.suffix.lower() == ".json":
            payload = json.loads(old_sop_map_path.read_text(encoding="utf-8"))
            rows = payload.get("records", payload if isinstance(payload, list) else [])
        else:
            with old_sop_map_path.open("r", encoding="utf-8", newline="") as f:
                rows = list(csv.DictReader(f))
        for row in rows:
            if row.get("patient_id") and str(row["patient_id"]).strip() != patient_id:
                continue
            sop = str(row["sop_instance_uid"]).strip()
            if "symlink_name" in row and row["symlink_name"]:
                stem = os.path.splitext(str(row["symlink_name"]).strip())[0]
            elif "stem" in row and row["stem"]:
                stem = str(row["stem"]).strip()
            else:
                idx = int(float(row["slice_idx"]))
                stem = f"{patient_id}_FD_3_1.CT.{idx:08d}"
            mapping[sop] = stem
        return mapping

    old_link_dir = (old_split_dir / "test" / patient_id / "full_3mm") if old_split_dir else None
    if old_link_dir and old_link_dir.is_dir():
        link_names = sorted(
            name for name in os.listdir(old_link_dir)
            if name.lower().endswith((".ima", ".dcm"))
        )
        if link_names:
            mapping = {}
            for fname in link_names:
                fpath = old_link_dir / fname
                stem = os.path.splitext(fname)[0]
                dicom_src: Optional[Path] = None
                if os.path.islink(fpath):
                    raw_target = os.readlink(fpath)
                    resolved = Path(os.path.normpath(os.path.join(old_link_dir, raw_target)))
                    if resolved.is_file():
                        dicom_src = resolved
                    elif old_raw_dir is not None:
                        dicom_src = _find_dicom_in_raw(old_raw_dir, patient_id, os.path.basename(raw_target))
                elif fpath.is_file():
                    dicom_src = fpath

                if dicom_src is None or not dicom_src.is_file():
                    raise FileNotFoundError(
                        f"Không giải quyết được tệp DICOM gốc cho symlink cũ '{fpath}' (old_raw_dir='{old_raw_dir}')."
                    )
                sop = _read_sop_uid(dicom_src)
                if sop in mapping:
                    raise ValueError(f"Trùng SOPInstanceUID '{sop}' trong split cũ của {patient_id}.")
                mapping[sop] = stem
            return mapping

    if old_raw_dir and old_raw_dir.is_dir():
        nested = old_raw_dir / patient_id / "full_3mm"
        flat = old_raw_dir / patient_id
        src_dir = nested if nested.is_dir() else flat
        if src_dir.is_dir():
            dcm_files = sorted(
                p for p in src_dir.iterdir()
                if p.is_file() and p.name.lower().endswith((".dcm", ".ima"))
            )
            if dcm_files:
                mapping = {}
                for idx, dcm_p in enumerate(dcm_files, start=1):
                    sop = _read_sop_uid(dcm_p)
                    mapping[sop] = f"{patient_id}_FD_3_1.CT.{idx:08d}"
                return mapping

    raise FileNotFoundError(
        f"Không thể dựng bảng SOPInstanceUID cũ cho {patient_id} từ old_split_dir='{old_split_dir}' "
        f"hay old_raw_dir='{old_raw_dir}'."
    )


def verify_cache_equivalence(
    old_cache_dir: Path,
    new_cache_dir: Path,
    old_sop_to_stem: Dict[str, str],
    new_sop_to_stem: Dict[str, str],
    angles: Sequence[float],
    expected_slices: int = 136,
    num_view: int = 64,
    input_size: int = 256,
    rel_tol: float = 1e-5,
) -> Tuple[bool, List[str]]:
    """
    Đối chiếu từng lát cắt theo SOPInstanceUID cho gt, sino và fbp_u ở các góc quét.
    Trả về (passed, failures).
    """
    failures: List[str] = []

    if len(old_sop_to_stem) != expected_slices:
        failures.append(f"Số lát cũ={len(old_sop_to_stem)} != kỳ vọng {expected_slices}")
    if len(new_sop_to_stem) != expected_slices:
        failures.append(f"Số lát mới={len(new_sop_to_stem)} != kỳ vọng {expected_slices}")

    old_sops = set(old_sop_to_stem.keys())
    new_sops = set(new_sop_to_stem.keys())
    if old_sops != new_sops:
        failures.append(
            f"Tập SOPInstanceUID lệch: thiếu ở mới={len(old_sops - new_sops)}, "
            f"dư ở mới={len(new_sops - old_sops)}"
        )
        return False, failures

    matched_sops = sorted(old_sops)
    reordered_count = sum(1 for sop in matched_sops if old_sop_to_stem[sop] != new_sop_to_stem[sop])
    print(
        f"[A3] Đã khớp {len(matched_sops)}/{expected_slices} lát theo SOPInstanceUID "
        f"(số lát đổi chỉ số thứ tự do sắp theo z: {reordered_count})."
    )

    for angle in angles:
        tag = f"limited_ang_{int(angle)}deg_numview_{num_view}_size_{input_size}_noise_0"
        kinds = [
            ("gt", old_cache_dir / "test" / f"gt_size_{input_size}", new_cache_dir / "test" / f"gt_size_{input_size}"),
            ("sino", old_cache_dir / "test" / tag / "sino", new_cache_dir / "test" / tag / "sino"),
            ("fbp_u", old_cache_dir / "test" / tag / "fbp_u", new_cache_dir / "test" / tag / "fbp_u"),
        ]
        for kind_name, old_dir, new_dir in kinds:
            worst_abs = 0.0
            worst_rel = 0.0
            worst_sop = ""
            kind_failures = 0

            for sop in matched_sops:
                old_file = old_dir / f"{old_sop_to_stem[sop]}.npy"
                new_file = new_dir / f"{new_sop_to_stem[sop]}.npy"
                if not old_file.is_file() or os.path.getsize(old_file) == 0:
                    failures.append(f"[{angle:.0f}° {kind_name}] Thiếu/rỗng tệp cũ: {old_file}")
                    kind_failures += 1
                    continue
                if not new_file.is_file() or os.path.getsize(new_file) == 0:
                    failures.append(f"[{angle:.0f}° {kind_name}] Thiếu/rỗng tệp mới: {new_file}")
                    kind_failures += 1
                    continue

                old_arr = np.load(old_file).astype(np.float64)
                new_arr = np.load(new_file).astype(np.float64)
                if old_arr.shape != new_arr.shape:
                    failures.append(
                        f"[{angle:.0f}° {kind_name} SOP={sop}] Lệch shape: old={old_arr.shape} vs new={new_arr.shape}"
                    )
                    kind_failures += 1
                    continue
                if not (np.isfinite(old_arr).all() and np.isfinite(new_arr).all()):
                    failures.append(f"[{angle:.0f}° {kind_name} SOP={sop}] Phát hiện giá trị NaN/Inf.")
                    kind_failures += 1
                    continue

                max_abs = float(np.max(np.abs(new_arr - old_arr)))
                scale = float(np.max(np.abs(old_arr)))
                rel = (max_abs / scale) if scale > 0.0 else max_abs
                tol = rel_tol * scale if scale > 0.0 else rel_tol

                if rel >= worst_rel:
                    worst_rel = rel
                    worst_abs = max_abs
                    worst_sop = sop

                if max_abs > tol:
                    failures.append(
                        f"[{angle:.0f}° {kind_name} SOP={sop}] max|diff|={max_abs:.6e} > tol={tol:.6e} "
                        f"(rel={rel:.6e}, scale={scale:.6e})"
                    )
                    kind_failures += 1

            status = "PASS" if kind_failures == 0 else f"FAIL({kind_failures})"
            print(
                f"  [A3 {int(angle):>3d}° {kind_name:<5}] slices={len(matched_sops)} | "
                f"max_rel={worst_rel:.3e} (max_abs={worst_abs:.3e}, sop={worst_sop}) | {status}"
            )

    return len(failures) == 0, failures


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Cổng kiểm tra tương đương A3 trên L094 (so khớp theo SOPInstanceUID)."
    )
    parser.add_argument(
        "--raw_dir",
        type=Path,
        default=Path("/datastore/doanhbc/minhdphan/datasets/aapm_ext_a3_tmp/raw"),
        help="Thư mục chứa ảnh DICOM L094 thô (<raw_dir>/L094/...).",
    )
    parser.add_argument(
        "--tmp_work_dir",
        type=Path,
        default=Path("/datastore/doanhbc/minhdphan/datasets/aapm_ext_a3_tmp"),
        help="Thư mục tạm tách biệt để dựng split/ và limited_angle/ cho A3.",
    )
    parser.add_argument(
        "--old_cache_dir",
        type=Path,
        default=Path("/datastore/doanhbc/minhdphan/datasets/aapm/limited_angle"),
        help="Thư mục cache cũ của tập AAPM 55/1/4.",
    )
    parser.add_argument(
        "--old_split_dir",
        type=Path,
        default=Path("/datastore/doanhbc/minhdphan/datasets/aapm/split"),
        help="Thư mục split cũ chứa symlink test/L094/full_3mm/.",
    )
    parser.add_argument(
        "--old_raw_dir",
        type=Path,
        default=None,
        help="Thư mục chứa DICOM L094 gốc để đọc SOP UID cho symlink cũ (mặc định dùng --raw_dir).",
    )
    parser.add_argument(
        "--old_sop_map",
        type=Path,
        default=None,
        help="Tệp JSON/CSV ánh xạ SOPInstanceUID cũ (tùy chọn).",
    )
    parser.add_argument("--patient_id", type=str, default="L094")
    parser.add_argument("--expected_slices", type=int, default=136)
    parser.add_argument("--angles", nargs="+", type=float, default=[90.0, 120.0])
    parser.add_argument("--num_view", type=int, default=64)
    parser.add_argument("--num_detectors", type=int, default=512)
    parser.add_argument("--input_size", type=int, default=256)
    parser.add_argument("--rel_tol", type=float, default=1e-5)
    parser.add_argument(
        "--skip_generate",
        action="store_true",
        default=False,
        help="Bỏ qua bước sinh split/cache mới (chỉ so sánh hai thư mục cache đã có).",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    new_split_dir = args.tmp_work_dir / "split"
    new_cache_dir = args.tmp_work_dir / "limited_angle"
    old_raw_dir = args.old_raw_dir if args.old_raw_dir is not None else args.raw_dir

    if not args.skip_generate:
        print(f"[A3] Dựng split tạm cho {args.patient_id} từ '{args.raw_dir}' -> '{new_split_dir}'...")
        build_ext_split(
            raw_dir=str(args.raw_dir),
            split_dir=str(new_split_dir),
            patients=[args.patient_id],
        )
        prep_script = Path(PROJECT_ROOT) / "data" / "aapm" / "prepare_data_sinogram_LA.py"
        for angle in args.angles:
            print(f"[A3] Sinh cache test tạm cho {args.patient_id} ở góc {angle}°...")
            subprocess.run(
                [
                    sys.executable,
                    str(prep_script),
                    "--data_dir", str(new_split_dir),
                    "--output_dir", str(new_cache_dir),
                    "--splits", "test",
                    "--test_patients", args.patient_id,
                    "--angle_range_deg", str(angle),
                    "--num_view", str(args.num_view),
                    "--num_detectors", str(args.num_detectors),
                    "--input_size", str(args.input_size),
                    "--poisson_level", "0",
                    "--gaussian_level", "0",
                ],
                check=True,
            )

    new_sop_to_stem = load_new_sop_to_stem(new_split_dir, args.patient_id)
    old_sop_to_stem = load_old_sop_to_stem(
        old_split_dir=args.old_split_dir,
        old_raw_dir=old_raw_dir,
        old_sop_map_path=args.old_sop_map,
        patient_id=args.patient_id,
    )

    passed, failures = verify_cache_equivalence(
        old_cache_dir=args.old_cache_dir,
        new_cache_dir=new_cache_dir,
        old_sop_to_stem=old_sop_to_stem,
        new_sop_to_stem=new_sop_to_stem,
        angles=args.angles,
        expected_slices=args.expected_slices,
        num_view=args.num_view,
        input_size=args.input_size,
        rel_tol=args.rel_tol,
    )
    if not passed:
        print(f"[FAIL] Cổng tương đương A3 thất bại ({len(failures)} lỗi):", file=sys.stderr)
        for msg in failures[:20]:
            print(f"  - {msg}", file=sys.stderr)
        return 1

    print("[PASS] Cổng tương đương A3 L094 ĐẠT tuyệt đối ở cả hai góc!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
