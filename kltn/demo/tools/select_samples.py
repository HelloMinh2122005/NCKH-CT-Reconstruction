"""
Công cụ chọn lọc danh sách lát cắt đại diện theo quy tắc cố định 10%, 30%, 50%, 70%, 90%
trên danh sách tên tệp đã sắp xếp của từng bệnh nhân (PLAN §5).
"""

import argparse
from pathlib import Path
import re
import sys
from typing import Iterable, Sequence

# Các mốc phân vị cố định dùng cho mọi góc quét và mọi bệnh nhân kiểm thử
DEFAULT_PERCENTILES: tuple[float, ...] = (0.1, 0.3, 0.5, 0.7, 0.9)
# Tập 4 bệnh nhân kiểm thử độc lập chuẩn AAPM theo split.md
DEFAULT_TEST_PATIENTS: tuple[str, ...] = ("L058", "L064", "L094", "L107")


def select_indices(n: int, percentiles: Sequence[float] = DEFAULT_PERCENTILES) -> list[int]:
    """
    Tính chỉ số lát cắt cần chọn theo công thức round(p * (n - 1)).

    Tham số:
        n: Tổng số lát cắt của một bệnh nhân (n >= 1).
        percentiles: Bộ phân vị trong [0, 1], mặc định (0.1, 0.3, 0.5, 0.7, 0.9).

    Trả về:
        Danh sách chỉ số nguyên tương ứng với từng phân vị.
    """
    if n <= 0:
        raise ValueError(f"Số lượng lát cắt n phải lớn hơn 0, nhận được: {n}")

    # Áp dụng chính xác công thức round(p * (n - 1)) trên từng phân vị p
    return [int(round(float(p) * (n - 1))) for p in percentiles]


def select_patient_files(
    filenames: Sequence[str],
    patient_id: str | None = None,
    percentiles: Sequence[float] = DEFAULT_PERCENTILES,
) -> list[str]:
    """
    Lọc (nếu có mã bệnh nhân), sắp xếp tên tệp và chọn các lát theo phân vị cố định.
    Tự động loại bỏ trùng lặp theo đúng thứ tự khi n < số phân vị.
    """
    # Loại bỏ khoảng trắng và dòng rỗng từ đầu vào danh sách tệp
    cleaned = [str(name).strip() for name in filenames if str(name).strip()]

    if patient_id is not None:
        # Khớp tiền tố chặt chẽ để L1 không khớp nhầm L10 (giống CTSlice_Provider_LA)
        pid_pattern = re.compile(rf"^{re.escape(patient_id)}(?:_|\.|$)")
        cleaned = [name for name in cleaned if pid_pattern.match(Path(name).stem)]

    if not cleaned:
        target = patient_id if patient_id is not None else "<tất cả>"
        raise ValueError(f"Không tìm thấy lát cắt nào cho bệnh nhân '{target}'.")

    # Sắp xếp ổn định theo tên tệp cơ sở trước khi trích xuất theo chỉ số phân vị
    sorted_files = sorted(cleaned, key=lambda item: Path(item).name)
    indices = select_indices(len(sorted_files), percentiles=percentiles)

    # Bảo toàn thứ tự phân vị và khử trùng lặp nếu số lát thực tế ít hơn 5
    return list(dict.fromkeys(sorted_files[idx] for idx in indices))


def select_samples(
    filenames: Iterable[str],
    patients: Sequence[str] = DEFAULT_TEST_PATIENTS,
    percentiles: Sequence[float] = DEFAULT_PERCENTILES,
) -> dict[str, list[str]]:
    """
    Áp dụng quy tắc chọn lát cho toàn bộ danh sách bệnh nhân kiểm thử.

    Trả về:
        Từ điển ánh xạ patient_id -> danh sách tên tệp được chọn.
    """
    file_list = list(filenames)
    selected: dict[str, list[str]] = {}
    for pid in patients:
        selected[pid] = select_patient_files(
            file_list,
            patient_id=pid,
            percentiles=percentiles,
        )
    return selected


def _read_filenames_from_args(args: argparse.Namespace) -> list[str]:
    """
    Đọc danh sách tên tệp từ --files-list (hoặc stdin) hay quét từ --input-dir.
    """
    if args.files_list is not None:
        if args.files_list == "-":
            return [line.strip() for line in sys.stdin if line.strip()]
        text = Path(args.files_list).read_text(encoding="utf-8")
        return [line.strip() for line in text.splitlines() if line.strip()]

    if args.input_dir is not None:
        root = Path(args.input_dir)
        if not root.is_dir():
            raise FileNotFoundError(f"Không tìm thấy thư mục nguồn: {root}")
        return sorted(p.name for p in root.iterdir() if p.is_file() and p.name.endswith(".npy"))

    raise ValueError("Phải truyền --files-list hoặc --input-dir.")


def main() -> None:
    """
    Điểm chạy CLI xuất danh sách tên tệp cần rsync cho từng bệnh nhân kiểm thử.
    """
    parser = argparse.ArgumentParser(
        description="Chọn 5 lát mẫu/bệnh nhân theo quy tắc 10/30/50/70/90%."
    )
    parser.add_argument(
        "--files-list",
        type=str,
        default=None,
        help="Đường dẫn tệp văn bản chứa danh sách tên tệp (dùng '-' để đọc từ stdin).",
    )
    parser.add_argument(
        "--input-dir",
        type=str,
        default=None,
        help="Thư mục cục bộ chứa các tệp .npy để quét trực tiếp.",
    )
    parser.add_argument(
        "--patients",
        nargs="+",
        default=list(DEFAULT_TEST_PATIENTS),
        help="Danh sách mã bệnh nhân cần chọn mẫu.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Đường dẫn tệp xuất danh sách kết quả (mỗi dòng một tên tệp).",
    )
    args = parser.parse_args()

    all_files = _read_filenames_from_args(args)
    grouped = select_samples(all_files, patients=args.patients)

    # Gom danh sách kết quả theo đúng thứ tự bệnh nhân
    lines = [fname for pid in args.patients for fname in grouped[pid]]
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    else:
        for line in lines:
            print(line)


if __name__ == "__main__":
    main()
