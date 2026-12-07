#!/usr/bin/env python3
"""
Công cụ tạo thư mục split/test/<PID>/full_3mm/ bằng symlink tương đối cho tập AAPM mở rộng (40 BN)
hoặc bệnh nhân kiểm tra tương đương (L094).

Đặc tả (A2.1):
- Đọc tiêu đề DICOM (stop_before_pixels=True) và sắp xếp lát cắt theo vị trí z tăng dần
  (ImagePositionPatient[2]).
- Kiểm tra nghiêm ngặt: bắt buộc có ImagePositionPatient[2], giá trị z duy nhất trên mỗi bệnh nhân,
  có SOPInstanceUID và không có tệp DICOM 0 byte.
- Tạo symlink tương đối dạng <PID>_FD_3_1.CT.<index 8 chữ số 1-based>.IMA trong <split_dir>/test/<PID>/full_3mm/.
- Xuất bảng ánh xạ index -> SOPInstanceUID ra CSV từng bệnh nhân và CSV/JSON tổng hợp.
- Hỗ trợ kiểm tra số lát cắt từng bệnh nhân qua --patients_csv và/hoặc --cohort aapm_ext.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

try:
    import pydicom
except ImportError:
    pydicom = None

from data.split_guards import EXPECTED_AAPM_EXT_PATIENT_SLICES

MAP_COLUMNS = [
    "patient_id",
    "slice_idx",
    "symlink_name",
    "raw_relpath",
    "sop_instance_uid",
    "z_pos",
    "instance_number",
]


def _read_dicom_header(dicom_path: str):
    """Đọc header DICOM không tải pixel_array để tiết kiệm RAM và thời gian I/O."""
    if pydicom is None:
        raise ImportError(
            "Thiếu thư viện 'pydicom'. Hãy kích hoạt môi trường Python trên cụm (/datastore/doanhbc/minhdphan/envs/longnet)."
        )
    reader = getattr(pydicom, "dcmread", None) or getattr(pydicom, "read_file")
    return reader(dicom_path, stop_before_pixels=True)


def _discover_patient_dicom_files(raw_root: str, patient_id: str) -> List[str]:
    """
    Tìm danh sách tệp DICOM (.dcm / .IMA) của một bệnh nhân:
    - Ưu tiên <raw_dir>/<PID>/full_3mm/ nếu tồn tại (bố cục TCIA / L094 cục bộ).
    - Nếu không, quét trực tiếp <raw_dir>/<PID>/ (bố cục phẳng IDC <uuid>.dcm).
    """
    patient_dir = os.path.join(raw_root, patient_id)
    if not os.path.isdir(patient_dir):
        raise FileNotFoundError(
            f"Không tìm thấy thư mục bệnh nhân '{patient_id}' trong raw_dir='{raw_root}'."
        )

    nested_dir = os.path.join(patient_dir, "full_3mm")
    search_dirs = [nested_dir, patient_dir] if os.path.isdir(nested_dir) else [patient_dir]

    found: List[str] = []
    for cand_dir in search_dirs:
        files = sorted(
            os.path.join(cand_dir, name)
            for name in os.listdir(cand_dir)
            if name.lower().endswith((".dcm", ".ima"))
            and os.path.isfile(os.path.join(cand_dir, name))
        )
        if files:
            found = files
            break

    if not found:
        raise FileNotFoundError(
            f"Không tìm thấy tệp DICOM (.dcm/.IMA) nào cho bệnh nhân '{patient_id}' tại '{patient_dir}'."
        )
    return found


def _load_patients_csv(csv_path: str) -> Tuple[List[str], Dict[str, int]]:
    """Đọc danh sách bệnh nhân và số lát cắt kỳ vọng từ tệp CSV (vd: patients-new-40.csv)."""
    if not os.path.isfile(csv_path):
        raise FileNotFoundError(f"Không tìm thấy tệp --patients_csv: {csv_path}")

    patient_order: List[str] = []
    expected_counts: Dict[str, int] = {}
    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or "patient_id" not in reader.fieldnames:
            raise ValueError(f"Tệp CSV thiếu cột 'patient_id': {csv_path}")
        has_n_slices = "n_slices" in reader.fieldnames
        for row in reader:
            pid = str(row["patient_id"]).strip()
            if not pid:
                continue
            patient_order.append(pid)
            if has_n_slices and str(row["n_slices"]).strip():
                expected_counts[pid] = int(float(row["n_slices"]))

    if not patient_order:
        raise ValueError(f"Tệp --patients_csv không chứa bệnh nhân nào: {csv_path}")
    return patient_order, expected_counts


def _write_map_csv(csv_path: str, rows: Sequence[Dict[str, object]]) -> None:
    """Ghi bảng ánh xạ index -> SOPInstanceUID ra tệp CSV chuẩn."""
    os.makedirs(os.path.dirname(os.path.abspath(csv_path)), exist_ok=True)
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=MAP_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def build_ext_split(
    raw_dir: str,
    split_dir: str,
    patients: Optional[Sequence[str]] = None,
    patients_csv: Optional[str] = None,
    cohort: str = "none",
) -> Dict[str, object]:
    """
    Xây dựng cấu trúc <split_dir>/test/<PID>/full_3mm/ bằng symlink tương đối sắp xếp theo z tăng dần.

    Trả về từ điển thống kê: total_patients, total_slices, per_patient_counts, map_csv, map_json.
    """
    raw_root = os.path.abspath(raw_dir)
    split_root = os.path.abspath(split_dir)
    if not os.path.isdir(raw_root):
        raise FileNotFoundError(f"Không tìm thấy thư mục raw_dir: {raw_root}")

    csv_order: List[str] = []
    expected_counts: Dict[str, int] = {}
    if patients_csv:
        csv_order, csv_counts = _load_patients_csv(patients_csv)
        expected_counts.update(csv_counts)

    cohort_key = (cohort or "none").strip().lower()
    if cohort_key == "aapm_ext":
        # Kiểm tra chéo với bản đồ 40 BN đóng băng trong split_guards.py
        for pid, n in EXPECTED_AAPM_EXT_PATIENT_SLICES.items():
            if pid in expected_counts and expected_counts[pid] != n:
                raise ValueError(
                    f"Xung đột số lát cắt giữa --patients_csv ({expected_counts[pid]}) "
                    f"và cohort aapm_ext ({n}) cho bệnh nhân {pid}."
                )
            expected_counts[pid] = n
    elif cohort_key != "none":
        raise ValueError(f"Tham số --cohort='{cohort}' không hợp lệ (chỉ chấp nhận 'none' hoặc 'aapm_ext').")

    if patients:
        target_patients = list(dict.fromkeys(str(p).strip() for p in patients if str(p).strip()))
    elif csv_order:
        target_patients = csv_order
    elif cohort_key == "aapm_ext":
        target_patients = sorted(EXPECTED_AAPM_EXT_PATIENT_SLICES.keys())
    else:
        target_patients = sorted(
            name for name in os.listdir(raw_root)
            if not name.startswith(".") and os.path.isdir(os.path.join(raw_root, name))
        )

    if not target_patients:
        raise ValueError(f"Không xác định được danh sách bệnh nhân nào từ raw_dir='{raw_root}'.")

    if cohort_key == "aapm_ext" and sorted(target_patients) != sorted(EXPECTED_AAPM_EXT_PATIENT_SLICES.keys()):
        raise ValueError(
            f"Cohort 'aapm_ext' yêu cầu đúng 40 bệnh nhân đóng băng, nhưng nhận được {len(target_patients)} bệnh nhân."
        )

    all_map_rows: List[Dict[str, object]] = []
    per_patient_counts: Dict[str, int] = {}

    for pid in target_patients:
        dicom_files = _discover_patient_dicom_files(raw_root, pid)
        slice_entries = []
        seen_z = set()
        seen_sop = set()

        for fpath in dicom_files:
            if os.path.getsize(fpath) == 0:
                raise ValueError(f"Phát hiện tệp DICOM rỗng 0 byte: {fpath}")

            dcm = _read_dicom_header(fpath)
            ipp = getattr(dcm, "ImagePositionPatient", None)
            if ipp is None or len(ipp) < 3:
                raise ValueError(
                    f"Thiếu thẻ DICOM ImagePositionPatient[2] để sắp xếp z tại '{fpath}' (bệnh nhân {pid})."
                )
            try:
                z_pos = float(ipp[2])
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Giá trị ImagePositionPatient[2]={ipp[2]!r} không hợp lệ tại '{fpath}'."
                ) from exc
            if not math.isfinite(z_pos):
                raise ValueError(f"Giá trị z_pos={z_pos!r} không hữu hạn tại '{fpath}'.")
            if z_pos in seen_z:
                raise ValueError(
                    f"Phát hiện giá trị z_pos trùng lặp ({z_pos}) ở bệnh nhân {pid} (tệp: '{fpath}')."
                )
            seen_z.add(z_pos)

            sop_uid = str(getattr(dcm, "SOPInstanceUID", "") or "").strip()
            if not sop_uid:
                raise ValueError(f"Thiếu thẻ SOPInstanceUID tại '{fpath}' (bệnh nhân {pid}).")
            if sop_uid in seen_sop:
                raise ValueError(f"Trùng SOPInstanceUID '{sop_uid}' ở bệnh nhân {pid} (tệp: '{fpath}').")
            seen_sop.add(sop_uid)

            inst_raw = getattr(dcm, "InstanceNumber", None)
            inst_num = int(inst_raw) if inst_raw is not None and str(inst_raw).strip() != "" else ""

            slice_entries.append({
                "raw_path": os.path.abspath(fpath),
                "raw_relpath": os.path.relpath(os.path.abspath(fpath), raw_root),
                "sop_instance_uid": sop_uid,
                "z_pos": z_pos,
                "instance_number": inst_num,
            })

        # Sắp xếp lát cắt theo tọa độ z tăng dần (khắc phục tên tệp UUID ngẫu nhiên của IDC)
        slice_entries.sort(key=lambda item: item["z_pos"])

        if pid in expected_counts and len(slice_entries) != expected_counts[pid]:
            raise ValueError(
                f"Sai số lát cắt cho bệnh nhân {pid}: thực tế={len(slice_entries)}, "
                f"kỳ vọng={expected_counts[pid]}."
            )

        link_dir = os.path.join(split_root, "test", pid, "full_3mm")
        os.makedirs(link_dir, exist_ok=True)
        # Xóa symlink .IMA cũ nếu dựng lại để không sót lát thừa
        for old_name in os.listdir(link_dir):
            if old_name.endswith(".IMA"):
                old_p = os.path.join(link_dir, old_name)
                if os.path.islink(old_p) or os.path.isfile(old_p):
                    os.remove(old_p)

        patient_rows: List[Dict[str, object]] = []
        for idx, entry in enumerate(slice_entries, start=1):
            symlink_name = f"{pid}_FD_3_1.CT.{idx:08d}.IMA"
            link_path = os.path.join(link_dir, symlink_name)
            rel_target = os.path.relpath(entry["raw_path"], os.path.abspath(link_dir))
            if os.path.lexists(link_path):
                os.remove(link_path)
            os.symlink(rel_target, link_path)

            row = {
                "patient_id": pid,
                "slice_idx": idx,
                "symlink_name": symlink_name,
                "raw_relpath": entry["raw_relpath"],
                "sop_instance_uid": entry["sop_instance_uid"],
                "z_pos": entry["z_pos"],
                "instance_number": entry["instance_number"],
            }
            patient_rows.append(row)
            all_map_rows.append(row)

        patient_csv = os.path.join(split_root, "test", pid, "slice_index_sop_map.csv")
        _write_map_csv(patient_csv, patient_rows)
        per_patient_counts[pid] = len(patient_rows)

    combined_csv = os.path.join(split_root, "slice_index_sop_map.csv")
    _write_map_csv(combined_csv, all_map_rows)

    combined_json = os.path.join(split_root, "slice_index_sop_map.json")
    with open(combined_json, "w", encoding="utf-8") as f:
        json.dump(
            {
                "raw_dir": raw_root,
                "split_dir": split_root,
                "total_patients": len(per_patient_counts),
                "total_slices": len(all_map_rows),
                "per_patient_counts": per_patient_counts,
                "records": all_map_rows,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    print(
        f"[OK] Đã tạo {len(all_map_rows)} symlink tương đối cho {len(per_patient_counts)} bệnh nhân "
        f"tại '{split_root}/test/'."
    )
    return {
        "total_patients": len(per_patient_counts),
        "total_slices": len(all_map_rows),
        "per_patient_counts": per_patient_counts,
        "map_csv": combined_csv,
        "map_json": combined_json,
    }


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Tạo symlink tương đối split/test/<PID>/full_3mm/ sắp xếp theo DICOM ImagePositionPatient[2]."
    )
    parser.add_argument(
        "--raw_dir",
        type=str,
        default="/datastore/doanhbc/minhdphan/datasets/aapm_ext/raw",
        help="Thư mục chứa ảnh DICOM gốc theo từng bệnh nhân (<raw_dir>/<PID>/).",
    )
    parser.add_argument(
        "--split_dir",
        type=str,
        default="/datastore/doanhbc/minhdphan/datasets/aapm_ext/split",
        help="Thư mục đích chứa cây symlink test/<PID>/full_3mm/ và bảng ánh xạ SOP UID.",
    )
    parser.add_argument(
        "--patients_csv",
        type=str,
        default=None,
        help="Đường dẫn tệp CSV chứa patient_id và n_slices (vd: patients-new-40.csv) để kiểm tra số lát.",
    )
    parser.add_argument(
        "--patients",
        nargs="+",
        default=None,
        help="Danh sách mã bệnh nhân chỉ định (vd: L094 cho kiểm tra A3, hoặc 40 BN mới).",
    )
    parser.add_argument(
        "--cohort",
        type=str,
        choices=["none", "aapm_ext"],
        default="none",
        help="Kiểm tra đối chiếu với danh sách đóng băng ('aapm_ext' = 40 BN / 5935 lát).",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    build_ext_split(
        raw_dir=args.raw_dir,
        split_dir=args.split_dir,
        patients=args.patients,
        patients_csv=args.patients_csv,
        cohort=args.cohort,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
