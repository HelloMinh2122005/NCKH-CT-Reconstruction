"""
Các hàm kiểm tra bảo vệ tính toàn vẹn phân chia tập dữ liệu AAPM (T0.6).

Số lượng lát cắt chuẩn đóng băng theo `.lab/20261026-restart-intake/experiments/split.md`:
- Tập huấn luyện (train, 55 bệnh nhân): 8,218 lát cắt
- Tập kiểm định (val, bệnh nhân L110): 133 lát cắt
- Tập kiểm thử (test, 4 bệnh nhân L058/L064/L094/L107): 757 lát cắt
"""

import os
import re
from collections import Counter
from types import SimpleNamespace
from typing import Dict, Optional, Tuple


# Số lượng lát cắt chuẩn bắt buộc cho bộ dữ liệu AAPM Mayo Clinic LDCT
EXPECTED_AAPM_SPLIT_COUNTS: Dict[str, int] = {
    "train": 8218,
    "val": 133,
    "test": 757,
}

# [2026-12-07 A2.3] Bản đồ số lát cắt đóng băng cho tập kiểm thử mở rộng 40 bệnh nhân (aapm_ext)
# Khớp tuyệt đối .lab/20261207-extended-test/patients-new-40.csv (tổng 5,935 lát cắt, không trùng 60 BN cũ)
EXPECTED_AAPM_EXT_PATIENT_SLICES: Dict[str, int] = {
    "L181": 164,
    "L183": 144,
    "L185": 144,
    "L186": 167,
    "L187": 131,
    "L188": 157,
    "L193": 169,
    "L196": 84,
    "L203": 223,
    "L209": 98,
    "L210": 149,
    "L212": 204,
    "L213": 81,
    "L216": 181,
    "L218": 174,
    "L219": 154,
    "L220": 156,
    "L221": 99,
    "L228": 156,
    "L229": 136,
    "L231": 154,
    "L232": 169,
    "L234": 127,
    "L235": 142,
    "L237": 140,
    "L238": 149,
    "L241": 155,
    "L244": 139,
    "L248": 167,
    "L250": 154,
    "L251": 147,
    "L257": 137,
    "L260": 82,
    "L266": 175,
    "L267": 137,
    "L269": 152,
    "L273": 165,
    "L277": 214,
    "L288": 104,
    "L299": 155,
}
EXPECTED_AAPM_EXT_TEST_COUNT: int = sum(EXPECTED_AAPM_EXT_PATIENT_SLICES.values())
SUPPORTED_AAPM_COHORTS: Tuple[str, ...] = ("aapm", "aapm_ext")

_STAGE_SPLITS: Dict[Optional[str], Tuple[str, ...]] = {
    "fit": ("train", "val"),
    "test": ("test",),
    None: ("train", "val", "test"),
    "all": ("train", "val", "test"),
}


def _extract_aapm_patient_id(slice_path: str) -> str:
    """Trích xuất mã bệnh nhân dạng L<số> từ đường dẫn lát cắt .npy hoặc .IMA/.dcm."""
    norm_path = str(slice_path).replace("\\", "/")
    basename = os.path.basename(norm_path)
    # Ưu tiên tiền tố tên tệp (ví dụ: L181_FD_3_1.CT.00000001.npy)
    m_base = re.match(r"^(L\d+)(?:_|\.|$)", basename)
    if m_base:
        return m_base.group(1)

    parts = norm_path.split("/")
    for idx, part in enumerate(parts):
        if part in ("test", "train", "val") and idx + 1 < len(parts):
            nxt = parts[idx + 1]
            if re.match(r"^L\d+$", nxt):
                return nxt

    for part in parts:
        if re.match(r"^L\d+$", part):
            return part
    return "UNKNOWN"


def _verify_aapm_ext_per_patient_counts(test_dataset) -> Optional[Dict[str, int]]:
    """
    Kiểm tra số lát cắt chính xác của từng bệnh nhân trong 40 BN aapm_ext khi test_dataset có slices_path.
    """
    slices_path = getattr(test_dataset, "slices_path", None)
    if not isinstance(slices_path, (list, tuple)):
        return None

    if len(slices_path) != len(test_dataset):
        raise AssertionError(
            f"CRITICAL SPLIT GUARD ERROR (cohort='aapm_ext'): len(slices_path)={len(slices_path)} "
            f"!= len(test_dataset)={len(test_dataset)}."
        )

    counts = dict(sorted(Counter(_extract_aapm_patient_id(p) for p in slices_path).items()))
    if counts != EXPECTED_AAPM_EXT_PATIENT_SLICES:
        missing = sorted(set(EXPECTED_AAPM_EXT_PATIENT_SLICES) - set(counts))
        unexpected = sorted(set(counts) - set(EXPECTED_AAPM_EXT_PATIENT_SLICES))
        diff_patients = [
            f"{pid}:{counts.get(pid)}!={exp}"
            for pid, exp in EXPECTED_AAPM_EXT_PATIENT_SLICES.items()
            if pid in counts and counts[pid] != exp
        ]
        raise AssertionError(
            f"CRITICAL SPLIT GUARD ERROR (cohort='aapm_ext'): Phân bố lát cắt theo 40 bệnh nhân không khớp "
            f"patients-new-40.csv! thiếu={missing[:5]}, thừa/lạ={unexpected[:5]}, "
            f"sai_số_lát={diff_patients[:5]}."
        )
    return counts


def assert_aapm_split_counts(
    datamodule,
    stage: Optional[str],
    allow_custom_split: bool = False,
    dataset_type: str = "aapm",
    cohort: str = "aapm",
) -> Dict[str, Optional[int]]:
    """
    Khẳng định số lượng lát cắt trên DataModule khớp chính xác chuẩn AAPM 8218 / 133 / 757.
    Hỗ trợ mở rộng cohort='aapm_ext' (40 bệnh nhân / 5,935 lát test).

    Tham số:
        datamodule: Đối tượng DataModule đã gọi setup(stage) có các thuộc tính *_dataset.
        stage: Giai đoạn thực thi ('fit', 'test', None hoặc 'all').
        allow_custom_split: Cho phép bỏ qua kiểm tra nghiêm ngặt khi chạy smoke test nhỏ có chủ đích.
        dataset_type: Loại tập dữ liệu (chỉ áp dụng kiểm tra cho 'aapm').
        cohort: Tên cohort AAPM ('aapm' mặc định 8218/133/757, hoặc 'aapm_ext' 40 BN / 5935 lát test).

    Trả về:
        Từ điển ánh xạ tên phân chia -> số lượng lát cắt thực tế (hoặc {} nếu không phải 'aapm').

    Ném ngoại lệ:
        ValueError: Nếu stage không hợp lệ.
        ValueError: Nếu cohort không hợp lệ hoặc stage không tương thích với aapm_ext.
        AssertionError: Nếu bất kỳ phân chia nào lệch khỏi 8218 / 133 / 757 khi allow_custom_split=False.
        AssertionError: Nếu cohort='aapm_ext' lệch khỏi 5935 lát hoặc phân bố 40 bệnh nhân khi allow_custom_split=False.
    """
    cohort_key = (cohort or "aapm").strip().lower()
    if cohort_key not in SUPPORTED_AAPM_COHORTS:
        raise ValueError(
            f"Tham số cohort='{cohort}' không hợp lệ (chỉ chấp nhận {SUPPORTED_AAPM_COHORTS})."
        )

    # Bỏ qua kiểm tra AAPM nếu đang chạy bộ dữ liệu khác (LIDC-IDRI hoặc DeepLesion)
    ds_type = (dataset_type or "aapm").strip().lower()
    if ds_type != "aapm":
        if cohort_key != "aapm":
            raise ValueError(
                f"Cohort '{cohort}' chỉ áp dụng cho dataset_type='aapm', nhận được '{dataset_type}'."
            )
        return {}

    stage_key = stage.lower() if isinstance(stage, str) else stage
    if stage_key not in _STAGE_SPLITS:
        raise ValueError(
            f"Tham số stage='{stage}' không hợp lệ cho assert_aapm_split_counts "
            f"(chỉ chấp nhận 'fit', 'test', 'all' hoặc None)."
        )

    if cohort_key == "aapm_ext":
        if stage_key != "test":
            raise ValueError(
                f"Cohort 'aapm_ext' chỉ hợp lệ cho stage='test' (không dùng cho stage='{stage}')."
            )
        dataset = getattr(datamodule, "test_dataset", None)
        actual = len(dataset) if dataset is not None else None
        actual_counts: Dict[str, Optional[int]] = {"test": actual}

        if allow_custom_split:
            print(
                f"[WARN] --allow_custom_split được bật: bỏ qua kiểm tra nghiêm ngặt cohort='aapm_ext' "
                f"(5935 lát / 40 BN) ở stage='{stage}' (thực tế: {actual_counts})."
            )
            return actual_counts

        if actual != EXPECTED_AAPM_EXT_TEST_COUNT:
            raise AssertionError(
                f"CRITICAL SPLIT GUARD ERROR (cohort='aapm_ext', stage='test'): "
                f"test_dataset={actual} (kỳ vọng {EXPECTED_AAPM_EXT_TEST_COUNT} lát cho 40 BN đóng băng). "
                f"Kiểm tra lại --test_patients / --dicom_dir / --cache_dir."
            )
        _verify_aapm_ext_per_patient_counts(dataset)
        print(f"[SPLIT GUARD OK] AAPM_EXT stage='{stage}': {actual_counts} (40 BN)")
        return actual_counts

    target_splits = _STAGE_SPLITS[stage_key]
    actual_counts = {}
    mismatches = []

    for split_name in target_splits:
        dataset = getattr(datamodule, f"{split_name}_dataset", None)
        actual = len(dataset) if dataset is not None else None
        actual_counts[split_name] = actual
        expected = EXPECTED_AAPM_SPLIT_COUNTS[split_name]
        if actual != expected:
            mismatches.append(f"{split_name}_dataset={actual} (kỳ vọng {expected})")

    if allow_custom_split:
        print(
            f"[WARN] --allow_custom_split được bật: bỏ qua kiểm tra nghiêm ngặt split AAPM "
            f"8218/133/757 ở stage='{stage}' (thực tế: {actual_counts})."
        )
        return actual_counts

    if mismatches:
        raise AssertionError(
            f"CRITICAL SPLIT GUARD ERROR (stage='{stage}'): Số lượng lát cắt AAPM không khớp "
            f"chuẩn đóng băng trong experiments/split.md (8218/133/757)! Sai lệch: {', '.join(mismatches)}. "
            f"Thực tế: {actual_counts}. Kiểm tra lại --train_patients / --val_patients / --test_patients "
            f"(hoặc truyền --allow_custom_split nếu đang chạy smoke test nhỏ có chủ đích)."
        )

    print(f"[SPLIT GUARD OK] AAPM stage='{stage}': {actual_counts}")
    return actual_counts


def assert_aapm_test_dataset_count(
    test_dataset,
    allow_custom_split: bool = False,
    dataset_type: str = "aapm",
    cohort: str = "aapm",
) -> Optional[int]:
    """
    Kiểm tra trực tiếp số lượng lát cắt tập kiểm thử AAPM (kỳ vọng 757) cho các script không dùng DataModule.
    Hỗ trợ cohort='aapm_ext' (kỳ vọng 5935 lát trên 40 bệnh nhân).

    Tham số:
        test_dataset: Đối tượng Dataset kiểm thử (ví dụ LimitedAngleCT_Provider trong evaluate_fbp.py).
        allow_custom_split: Cho phép bỏ qua khi chạy thử nghiệm tập nhỏ có chủ đích.
        dataset_type: Tên tập dữ liệu (mặc định 'aapm').
        cohort: Tên cohort AAPM ('aapm' hoặc 'aapm_ext').

    Trả về:
        Số lát cắt kiểm thử thực tế (hoặc None nếu không phải 'aapm').
    """
    counts = assert_aapm_split_counts(
        SimpleNamespace(test_dataset=test_dataset),
        stage="test",
        allow_custom_split=allow_custom_split,
        dataset_type=dataset_type,
        cohort=cohort,
    )
    return counts.get("test")
