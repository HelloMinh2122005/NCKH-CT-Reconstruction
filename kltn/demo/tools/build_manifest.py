"""
Công cụ tạo tệp demo/samples/manifest.csv kèm mã kiểm tra SHA-256 cho toàn bộ lát mẫu.
Tái sử dụng eval_utils.parse_patient_and_slice_idx để trích xuất patient_id và slice_idx.
"""

import argparse
import csv
import hashlib
from pathlib import Path
import sys

# Bảo đảm thư mục gốc repo có mặt trong sys.path khi chạy script độc lập
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from baselines.eval_utils import parse_patient_and_slice_idx  # noqa: E402

# Các cột chuẩn của manifest.csv theo IMPLEMENTATION_PLAN §2
MANIFEST_COLUMNS: list[str] = [
    "angle",
    "patient_id",
    "slice_idx",
    "file_stem",
    "source_path",
    "sha256",
]
# Ba loại tệp bắt buộc cho mỗi lát mẫu
REQUIRED_KINDS: tuple[str, str, str] = ("gt", "sino", "fbp_u")


def compute_sha256(file_path: Path) -> str:
    """
    Tính hàm băm SHA-256 của một tệp nhị phân theo từng khối 1 MB.
    """
    hasher = hashlib.sha256()
    with file_path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def build_manifest(
    samples_root: Path | str,
    output_csv: Path | str | None = None,
    source_prefix: str | None = None,
) -> Path:
    """
    Quét toàn bộ tệp (gt, sino, fbp_u) trong thư mục mẫu và ghi tệp manifest.csv.

    Tham số:
        samples_root: Thư mục chứa các thư mục góc (90/, 120/).
        output_csv: Đường dẫn CSV đầu ra (mặc định: <samples_root>/manifest.csv).
        source_prefix: Tiền tố đường dẫn nguồn gốc trên cụm (nếu muốn ghi đường dẫn đầy đủ).

    Trả về:
        Đường dẫn tới tệp manifest.csv vừa ghi.
    """
    root = Path(samples_root)
    if not root.is_dir():
        raise FileNotFoundError(f"Thư mục mẫu không tồn tại: {root}")

    angle_dirs = sorted(
        (d for d in root.iterdir() if d.is_dir() and d.name.isdigit()),
        key=lambda d: int(d.name),
    )
    if not angle_dirs:
        raise FileNotFoundError(f"Không tìm thấy thư mục góc (90/120) trong {root}")

    rows: list[dict[str, object]] = []
    for angle_dir in angle_dirs:
        angle = int(angle_dir.name)
        kind_files: dict[str, dict[str, Path]] = {}
        for kind in REQUIRED_KINDS:
            kdir = angle_dir / kind
            if not kdir.is_dir():
                raise FileNotFoundError(f"Thiếu thư mục con bắt buộc: {kdir}")
            kind_files[kind] = {p.stem: p for p in sorted(kdir.glob("*.npy"))}

        # Kiểm tra bộ ba tệp (gt, sino, fbp_u) phải khớp nhau hoàn toàn theo file_stem
        gt_stems = set(kind_files["gt"].keys())
        for kind in ("sino", "fbp_u"):
            other_stems = set(kind_files[kind].keys())
            if gt_stems != other_stems:
                missing_in_other = sorted(gt_stems - other_stems)
                extra_in_other = sorted(other_stems - gt_stems)
                raise FileNotFoundError(
                    f"Bộ tệp góc {angle}° không khớp giữa 'gt' và '{kind}': "
                    f"thiếu={missing_in_other[:5]}, dư={extra_in_other[:5]}"
                )

        for stem in sorted(gt_stems):
            # Phân tích patient_id và slice_idx bằng hàm chuẩn duy nhất của eval_utils
            pid, s_idx = parse_patient_and_slice_idx(str(kind_files["gt"][stem]))
            for kind in REQUIRED_KINDS:
                fpath = kind_files[kind][stem]
                rel_posix = f"{angle}/{kind}/{fpath.name}"
                src_path = (
                    f"{source_prefix.rstrip('/')}/{rel_posix}"
                    if source_prefix
                    else rel_posix
                )
                rows.append(
                    {
                        "angle": angle,
                        "patient_id": pid,
                        "slice_idx": int(s_idx),
                        "file_stem": stem,
                        "source_path": src_path,
                        "sha256": compute_sha256(fpath),
                    }
                )

    # Sắp xếp dòng manifest ổn định để dễ kiểm tra và tái lập
    rows.sort(key=lambda r: (int(r["angle"]), str(r["patient_id"]), int(r["slice_idx"]), str(r["file_stem"]), str(r["source_path"])))

    out_path = Path(output_csv) if output_csv is not None else (root / "manifest.csv")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    return out_path


def main() -> None:
    """
    Điểm chạy CLI ghi tệp manifest.csv cho thư mục demo/samples/.
    """
    parser = argparse.ArgumentParser(description="Ghi manifest.csv kèm sha256 cho demo/samples/.")
    parser.add_argument("--samples-root", type=str, default="demo/samples")
    parser.add_argument("--output-csv", type=str, default=None)
    parser.add_argument("--source-prefix", type=str, default=None)
    args = parser.parse_args()

    out = build_manifest(
        samples_root=args.samples_root,
        output_csv=args.output_csv,
        source_prefix=args.source_prefix,
    )
    print(f"[INFO] Đã ghi manifest thành công: {out}")


if __name__ == "__main__":
    main()
