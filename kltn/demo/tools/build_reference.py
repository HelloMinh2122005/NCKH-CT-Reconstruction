#!/usr/bin/env python3
"""
Công cụ sinh tệp tham chiếu demo/config/reference_metrics.csv hoàn toàn xác định
từ các tệp CSV kết quả đánh giá từng lát chuẩn (_ssimfp64, job hpc-uit:276245).
"""

# Nhập thư viện chuẩn để xử lý dòng lệnh, CSV, băm MD5 và đường dẫn
import argparse
# Nhập module csv để đọc và ghi bảng dữ liệu định dạng CSV chuẩn
import csv
# Nhập module hashlib để tính mã băm MD5 của từng tệp CSV nguồn
import hashlib
# Nhập Path để thao tác đường dẫn đa nền tảng một cách an toàn
from pathlib import Path
# Nhập thư viện yaml để đọc cấu hình models.yaml lấy tên csv_method chính thức
import yaml

# Mã job đánh giá chính thức trên cụm HPC-UIT dùng làm nguồn số liệu khóa luận
OFFICIAL_JOB_ID = "276245"
# Chuỗi định danh đầy đủ của job đánh giá chính thức để ghi vào đầu tệp tham chiếu
OFFICIAL_JOB_LABEL = f"hpc-uit:{OFFICIAL_JOB_ID}"
# Đường dẫn thư mục gốc repo cha tính tương đối từ tệp script này
DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[2]
# Ánh xạ cố định (góc, phương pháp demo) -> tên tệp CSV chuẩn _ssimfp64 trong reports/hpc-uit-55p/
SOURCE_CSV_BY_KEY: dict[tuple[int, str], tuple[str, str]] = {
    # Dữ liệu FBP góc 90° chỉ nằm trong tệp fbp_90_per_slice_results_ssimfp64.csv
    (90, "FBP"): ("fbp_90_per_slice_results_ssimfp64.csv", "FBP"),
    # Dữ liệu LEARN góc 90° bản chạy lại chuẩn nằm trong solar_v2_test_per_slice_results_ssimfp64.csv
    (90, "LEARN"): ("solar_v2_test_per_slice_results_ssimfp64.csv", "LEARN_90_rerun"),
    # Dữ liệu SOLAR v2-F góc 90° nằm trong solar_v2_test_per_slice_results_ssimfp64.csv
    (90, "SOLAR_DualMamba"): ("solar_v2_test_per_slice_results_ssimfp64.csv", "SOLAR_DualMamba_v2F"),
    # Dữ liệu FBP góc 120° chỉ nằm trong tệp fbp_120_per_slice_results_ssimfp64.csv
    (120, "FBP"): ("fbp_120_per_slice_results_ssimfp64.csv", "FBP"),
    # Dữ liệu LEARN góc 120° nằm trong benchmark_per_slice_results_ssimfp64.csv
    (120, "LEARN"): ("benchmark_per_slice_results_ssimfp64.csv", "LEARN"),
    # Dữ liệu SOLAR v2-F góc 120° nằm trong solar_v2_test_per_slice_results_ssimfp64.csv
    (120, "SOLAR_DualMamba"): ("solar_v2_test_per_slice_results_ssimfp64.csv", "SOLAR_DualMamba_v2F"),
}
# Thứ tự cột cố định trong tệp đầu ra reference_metrics.csv (tương thích ngược test_integration.py)
OUTPUT_COLUMNS: list[str] = [
    # Tên phương pháp theo đúng cột 'method' của CSV gốc trên hpc-uit (vd: SOLAR_DualMamba_v2F)
    "method",
    # Tên khóa phương pháp nội bộ trong demo/config/models.yaml (FBP, LEARN, SOLAR_DualMamba)
    "demo_method",
    # Góc quét giới hạn (90 hoặc 120)
    "angle",
    # Mã bệnh nhân kiểm thử (L058, L064, L094, L107)
    "patient_id",
    # Chỉ số lát cắt nguyên của bệnh nhân theo manifest.csv (1-indexed, vd: 00000022 -> 22)
    "slice_idx",
    # Chỉ số lát cắt gốc trong tệp CSV nguồn (fbp_90/120 dùng 0-indexed: slice_idx - 1)
    "source_slice_idx",
    # Tiền tố tên tệp mẫu không có phần mở rộng .npy
    "file_stem",
    # Giá trị PSNR gốc giữ nguyên chuỗi từ CSV _ssimfp64
    "psnr",
    # Giá trị SSIM float64 gốc giữ nguyên chuỗi từ CSV _ssimfp64
    "ssim",
    # Giá trị RMSE gốc giữ nguyên chuỗi từ CSV _ssimfp64
    "rmse",
    # Mã job đánh giá HPC-UIT (276245)
    "job_id",
    # Tên tệp CSV nguồn trực tiếp cung cấp dòng dữ liệu này
    "source_csv",
]
# Tệp đối chiếu chéo cho LEARN 120° nhằm bảo đảm không có xung đột giữa benchmark và wave_c
CROSSCHECK_LEARN_120_CSV = "wave_c_120_per_slice_results_ssimfp64.csv"


def compute_md5(file_path: Path) -> str:
    """
    Tính mã băm MD5 của tệp nguồn theo từng khối 1 MB để ghi vào phần chú thích đầu tệp.
    """
    # Khởi tạo bộ băm MD5 mới
    hasher = hashlib.md5()
    # Mở tệp ở chế độ nhị phân để tính băm chính xác theo từng byte
    with file_path.open("rb") as f:
        # Đọc lặp theo khối 1 MB để tiết kiệm bộ nhớ với tệp lớn
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            # Cập nhật khối byte vừa đọc vào bộ băm
            hasher.update(chunk)
    # Trả về chuỗi thập lục phân viết thường của mã MD5
    return hasher.hexdigest()


def load_sample_keys(manifest_path: Path) -> dict[int, list[tuple[str, int, str]]]:
    """
    Đọc demo/samples/manifest.csv và trả về danh sách lát mẫu duy nhất cho mỗi góc quét.
    """
    # Kiểm tra sự tồn tại của tệp manifest.csv trước khi đọc
    if not manifest_path.is_file():
        # Báo lỗi rõ ràng nếu thiếu tệp manifest
        raise FileNotFoundError(f"Không tìm thấy tệp manifest mẫu: {manifest_path}")
    # Từ điển gom tập lát cắt duy nhất theo từng góc quét (90 hoặc 120)
    per_angle: dict[int, set[tuple[str, int, str]]] = {}
    # Mở tệp manifest.csv bằng mã hóa UTF-8
    with manifest_path.open("r", encoding="utf-8") as f:
        # Đọc từng dòng manifest dưới dạng từ điển cột
        for row in csv.DictReader(f):
            # Chuyển góc quét sang số nguyên
            angle = int(row["angle"])
            # Lấy mã bệnh nhân chuẩn hóa khoảng trắng
            patient_id = row["patient_id"].strip()
            # Lấy chỉ số lát cắt dạng số nguyên
            slice_idx = int(row["slice_idx"])
            # Lấy tên gốc tệp lát mẫu
            file_stem = row["file_stem"].strip()
            # Đưa bộ ba định danh lát vào tập hợp của góc tương ứng
            per_angle.setdefault(angle, set()).add((patient_id, slice_idx, file_stem))
    # Sắp xếp xác định theo (patient_id, slice_idx, file_stem) cho từng góc
    return {angle: sorted(items) for angle, items in sorted(per_angle.items())}


def load_models_csv_methods(models_yaml_path: Path) -> dict[tuple[int, str], str]:
    """
    Đọc cấu hình models.yaml để đối chiếu tên csv_method khai báo trong registry với ánh xạ cố định.
    """
    # Nếu không tìm thấy models.yaml thì trả về từ điển rỗng để không chặn chạy độc lập
    if not models_yaml_path.is_file():
        # Trả về từ điển rỗng
        return {}
    # Nạp nội dung YAML an toàn
    raw_cfg = yaml.safe_load(models_yaml_path.read_text(encoding="utf-8")) or {}
    # Từ điển kết quả ánh xạ (angle, demo_method) -> csv_method
    mapping: dict[tuple[int, str], str] = {}
    # Duyệt từng góc quét khai báo trong YAML
    for angle_key, entries in (raw_cfg.get("angles") or {}).items():
        # Chuyển khóa góc sang số nguyên
        angle_int = int(angle_key)
        # Duyệt từng mô hình học sâu trong góc đó
        for method_key, entry_cfg in (entries or {}).items():
            # Trích xuất trường csv_method nếu được cấu hình
            csv_method = (entry_cfg or {}).get("csv_method")
            # Lưu vào ánh xạ nếu có giá trị chuỗi hợp lệ
            if csv_method:
                # Ghi nhận tên cột method chính thức trong CSV
                mapping[(angle_int, str(method_key))] = str(csv_method).strip()
    # Trả về từ điển ánh xạ hoàn chỉnh
    return mapping


def load_csv_lookup(csv_path: Path) -> dict[tuple[int, str, str, int], dict[str, str]]:
    """
    Nạp một tệp CSV kết quả từng lát thành bảng tra cứu theo khóa (angle, method, patient_id, slice_idx).
    """
    # Kiểm tra tệp CSV nguồn có tồn tại trên đĩa
    if not csv_path.is_file():
        # Báo lỗi rõ ràng nếu thiếu CSV nguồn
        raise FileNotFoundError(f"Không tìm thấy tệp CSV nguồn: {csv_path}")
    # Bảng tra cứu dòng dữ liệu chính thức theo khóa bốn thành phần
    lookup: dict[tuple[int, str, str, int], dict[str, str]] = {}
    # Mở tệp CSV nguồn bằng mã hóa UTF-8
    with csv_path.open("r", encoding="utf-8") as f:
        # Duyệt từng dòng trong tệp CSV nguồn
        for row in csv.DictReader(f):
            # Bỏ qua các dòng thử nghiệm bị cách ly nếu có cột status
            if str(row.get("status", "")).strip() == "quarantined_pilot":
                # Chuyển sang dòng tiếp theo
                continue
            # Chỉ lấy đúng các dòng thuộc job chính thức 276245
            if str(row.get("job_id", "")).strip() != OFFICIAL_JOB_ID:
                # Bỏ qua dòng không thuộc job chuẩn
                continue
            # Chuẩn hóa góc quét từ chuỗi (ví dụ '90.0' hoặc '90') về số nguyên
            angle = int(float(row["angle"]))
            # Lấy tên phương pháp gốc trong CSV
            method = str(row["method"]).strip()
            # Lấy mã bệnh nhân chuẩn hóa
            patient_id = str(row["patient_id"]).strip()
            # Chuẩn hóa chỉ số lát cắt về số nguyên
            slice_idx = int(float(row["slice_idx"]))
            # Dựng khóa duy nhất của dòng đo
            key = (angle, method, patient_id, slice_idx)
            # Báo lỗi nếu xuất hiện trùng lặp xung đột ngay trong cùng một tệp nguồn
            if key in lookup:
                # Dừng ngay để tránh ghi nhận số liệu mơ hồ
                raise ValueError(f"Trùng khóa {key} trong tệp nguồn {csv_path.name}.")
            # Lưu nguyên vẹn từ điển dòng gốc
            lookup[key] = row
    # Trả về bảng tra cứu đã kiểm tra
    return lookup


def build_reference_csv(repo_root: Path, manifest_path: Path, output_path: Path) -> tuple[int, dict[str, str]]:
    """
    Xây dựng tệp reference_metrics.csv hoàn toàn xác định từ các tệp CSV nguồn _ssimfp64.
    Trả về cặp (số_dòng_dữ_liệu, ánh_xạ_tên_tệp_nguồn_sang_MD5).
    """
    # Thư mục chứa các tệp CSV kết quả chuẩn hpc-uit:276245
    reports_dir = repo_root / "reports" / "hpc-uit-55p"
    # Đường dẫn tệp cấu hình models.yaml để kiểm tra chéo csv_method
    models_yaml_path = repo_root / "demo" / "config" / "models.yaml"
    # Tải danh sách 20 lát mẫu cho mỗi góc từ manifest.csv
    sample_keys_by_angle = load_sample_keys(manifest_path)
    # Tải ánh xạ csv_method từ models.yaml để đối chiếu tính nhất quán
    yaml_csv_methods = load_models_csv_methods(models_yaml_path)
    # Kiểm tra các ánh xạ csv_method trong models.yaml khớp với SOURCE_CSV_BY_KEY
    for (angle, demo_method), yaml_method in yaml_csv_methods.items():
        # Lấy cặp (tên_tệp, csv_method) đã cấu hình cho script
        configured = SOURCE_CSV_BY_KEY.get((angle, demo_method))
        # Báo lỗi nếu có lệch giữa models.yaml và build_reference.py
        if configured is None or configured[1] != yaml_method:
            # Dừng để bảo đảm một nguồn sự thật duy nhất
            raise ValueError(
                f"Không khớp csv_method cho ({angle}, {demo_method}): "
                f"models.yaml={yaml_method}, build_reference={configured}"
            )

    # Bộ nhớ đệm lưu bảng tra cứu của từng tệp CSV nguồn để chỉ đọc một lần
    csv_cache: dict[str, dict[tuple[int, str, str, int], dict[str, str]]] = {}
    # Bộ nhớ lưu mã băm MD5 của mọi tệp nguồn đã sử dụng
    source_md5s: dict[str, str] = {}
    # Duyệt danh sách các tệp CSV nguồn cần thiết theo thứ tự chữ cái xác định
    unique_source_files = sorted({pair[0] for pair in SOURCE_CSV_BY_KEY.values()})
    # Nạp từng tệp CSV nguồn và tính mã băm MD5 tương ứng
    for csv_name in unique_source_files:
        # Dựng đường dẫn đầy đủ tới tệp CSV trong reports/hpc-uit-55p/
        csv_path = reports_dir / csv_name
        # Nạp bảng tra cứu đã kiểm tra job_id
        csv_cache[csv_name] = load_csv_lookup(csv_path)
        # Tính và lưu mã băm MD5 của tệp CSV nguồn
        source_md5s[csv_name] = compute_md5(csv_path)

    # Đối chiếu chéo LEARN 120° với wave_c_120_per_slice_results_ssimfp64.csv nếu tồn tại
    crosscheck_path = reports_dir / CROSSCHECK_LEARN_120_CSV
    # Biến lưu MD5 tệp đối chiếu chéo để ghi minh bạch vào phần header
    crosscheck_md5 = ""
    # Nếu có tệp wave_c_120 thì xác minh mọi dòng LEARN 120° trùng tuyệt đối
    if crosscheck_path.is_file():
        # Nạp bảng tra cứu từ wave_c_120_per_slice_results_ssimfp64.csv
        crosscheck_lookup = load_csv_lookup(crosscheck_path)
        # Lưu MD5 tệp đối chiếu chéo
        crosscheck_md5 = compute_md5(crosscheck_path)
        # Lấy bảng tra cứu LEARN 120° chính từ benchmark_per_slice_results_ssimfp64.csv
        bench_lookup = csv_cache["benchmark_per_slice_results_ssimfp64.csv"]
        # Kiểm tra từng lát mẫu ở góc 120° không có sai khác số học
        for patient_id, slice_idx, _ in sample_keys_by_angle.get(120, []):
            # Tạo khóa tra cứu cho LEARN 120°
            key = (120, "LEARN", patient_id, slice_idx)
            # So khớp từng cột chỉ số chính giữa hai tệp CSV
            for col in ("psnr", "ssim", "rmse"):
                # So sánh theo chuỗi float chênh lệch tuyệt đối
                if abs(float(bench_lookup[key][col]) - float(crosscheck_lookup[key][col])) > 1e-12:
                    # Dừng nếu phát hiện bất kỳ xung đột số liệu nào
                    raise AssertionError(
                        f"Xung đột đối chiếu chéo {col} tại {key} giữa benchmark và {CROSSCHECK_LEARN_120_CSV}"
                    )

    # Danh sách các dòng dữ liệu đầu ra đã sắp xếp xác định
    output_rows: list[dict[str, str]] = []
    # Thứ tự phương pháp cố định trong tệp đầu ra
    method_order = ("FBP", "LEARN", "SOLAR_DualMamba")
    # Duyệt từng góc quét theo thứ tự tăng dần (90 rồi 120)
    for angle in sorted(sample_keys_by_angle.keys()):
        # Duyệt từng phương pháp theo đúng thứ tự FBP, LEARN, SOLAR_DualMamba
        for demo_method in method_order:
            # Xác định tên tệp CSV nguồn và tên method gốc trong CSV
            csv_name, csv_method = SOURCE_CSV_BY_KEY[(angle, demo_method)]
            # Lấy bảng tra cứu tương ứng từ bộ nhớ đệm
            lookup = csv_cache[csv_name]
            # Duyệt qua đủ 20 lát mẫu đã sắp xếp của góc hiện tại
            for patient_id, slice_idx, file_stem in sample_keys_by_angle[angle]:
                # Hai tệp fbp_90/fbp_120 lưu slice_idx kiểu 0-indexed (lệch -1 so với tên tệp 1-indexed trong manifest.csv)
                source_slice_idx = (slice_idx - 1) if demo_method == "FBP" else slice_idx
                # Tạo khóa tra cứu bốn thành phần khớp đúng chỉ số trong tệp CSV nguồn
                key = (angle, csv_method, patient_id, source_slice_idx)
                # Báo lỗi ngay nếu thiếu bất kỳ lát mẫu nào trong CSV chuẩn
                if key not in lookup:
                    # Dừng để bảo đảm tệp tham chiếu luôn đủ 120 dòng
                    raise KeyError(
                        f"Thiếu dòng tham chiếu {key} trong tệp nguồn {csv_name}."
                    )
                # Lấy dòng gốc từ CSV nguồn
                src_row = lookup[key]
                # Tạo dòng đầu ra giữ nguyên chuỗi PSNR/SSIM/RMSE từ CSV nguồn
                output_rows.append(
                    {
                        # Cột method khớp đúng tên gốc trong CSV trên HPC-UIT
                        "method": csv_method,
                        # Cột demo_method khớp đúng khóa nội bộ của ứng dụng demo
                        "demo_method": demo_method,
                        # Cột góc quét nguyên
                        "angle": str(angle),
                        # Cột mã bệnh nhân
                        "patient_id": patient_id,
                        # Cột chỉ số lát cắt chuẩn theo manifest.csv (1-indexed)
                        "slice_idx": str(slice_idx),
                        # Cột chỉ số lát cắt gốc trong tệp CSV nguồn để truy vết 1-1
                        "source_slice_idx": str(source_slice_idx),
                        # Cột tên tệp mẫu không có đuôi .npy
                        "file_stem": file_stem,
                        # Giữ nguyên chuỗi PSNR gốc từ CSV _ssimfp64
                        "psnr": str(src_row["psnr"]).strip(),
                        # Giữ nguyên chuỗi SSIM float64 gốc từ CSV _ssimfp64
                        "ssim": str(src_row["ssim"]).strip(),
                        # Giữ nguyên chuỗi RMSE gốc từ CSV _ssimfp64
                        "rmse": str(src_row["rmse"]).strip(),
                        # Giữ nguyên mã job HPC-UIT chuẩn
                        "job_id": OFFICIAL_JOB_ID,
                        # Ghi rõ tên tệp CSV nguồn trực tiếp cho từng dòng
                        "source_csv": csv_name,
                    }
                )

    # Bảo đảm thư mục cha của tệp đầu ra tồn tại trước khi ghi
    output_path.parent.mkdir(parents=True, exist_ok=True)
    # Mở tệp đầu ra với LF (\n) cố định để chạy lại luôn cho tệp giống hệt từng byte
    with output_path.open("w", encoding="utf-8", newline="") as f:
        # Ghi dòng chú thích mã job nguồn chính thức trên cụm HPC-UIT
        f.write(f"# source_job: {OFFICIAL_JOB_LABEL}\n")
        # Ghi dòng chú thích quy ước sinh tự động bằng script (không chép tay)
        f.write("# generated_by: demo/tools/build_reference.py (sinh tự động, không chỉnh sửa tay)\n")
        # Ghi dòng chú thích phạm vi dữ liệu trong tệp tham chiếu
        f.write("# scope: 20 lát mẫu x 2 góc (90, 120) x 3 phương pháp (FBP, LEARN, SOLAR_DualMamba) = 120 dòng\n")
        # Ghi rõ quy ước lệch chỉ số 0-indexed của fbp_90/fbp_120 CSV so với manifest.csv
        f.write("# fbp_index_note: fbp_90/fbp_120 CSVs dùng slice_idx 0-indexed (source_slice_idx = slice_idx - 1)\n")
        # Ghi tên và mã MD5 của từng tệp CSV nguồn đã dùng theo thứ tự xác định
        for csv_name in sorted(source_md5s.keys()):
            # Ghi dòng chú thích nguồn CSV kèm MD5 chuẩn
            f.write(f"# source_csv: {csv_name} | md5={source_md5s[csv_name]}\n")
        # Ghi thông tin tệp đối chiếu chéo cho LEARN 120° nếu có
        if crosscheck_md5:
            # Ghi rõ tệp wave_c_120 đã được xác nhận khớp tuyệt đối
            f.write(
                f"# crosscheck_csv: {CROSSCHECK_LEARN_120_CSV} | md5={crosscheck_md5} "
                "| status=matched_exact_LEARN_120\n"
            )
        # Khởi tạo trình ghi CSV dùng xuống dòng LF chuẩn
        writer = csv.DictWriter(f, fieldnames=OUTPUT_COLUMNS, lineterminator="\n")
        # Ghi dòng tiêu đề cột
        writer.writeheader()
        # Ghi toàn bộ 120 dòng dữ liệu đã sắp xếp xác định
        writer.writerows(output_rows)

    # Trả về số dòng đã ghi cùng bảng mã MD5 nguồn
    return len(output_rows), source_md5s


def parse_args() -> argparse.Namespace:
    """
    Phân tích các tham số dòng lệnh cho build_reference.py.
    """
    # Khởi tạo bộ phân tích tham số dòng lệnh
    parser = argparse.ArgumentParser(
        description="Sinh demo/config/reference_metrics.csv từ các CSV chuẩn _ssimfp64."
    )
    # Đường dẫn thư mục gốc repo cha chứa reports/hpc-uit-55p/ và demo/
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=DEFAULT_REPO_ROOT,
        help="Đường dẫn tới thư mục gốc NCKH-CT-Reconstruction.",
    )
    # Đường dẫn tệp manifest.csv của 20 lát mẫu
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Đường dẫn tới demo/samples/manifest.csv.",
    )
    # Đường dẫn tệp reference_metrics.csv đầu ra
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Đường dẫn tệp CSV tham chiếu đầu ra.",
    )
    # Trả về đối tượng tham số đã phân tích
    return parser.parse_args()


def main() -> None:
    """
    Điểm vào chính khi chạy script trực tiếp từ dòng lệnh.
    """
    # Đọc các tham số dòng lệnh từ người dùng
    args = parse_args()
    # Chuẩn hóa đường dẫn gốc repo cha
    repo_root = args.repo_root.resolve()
    # Dùng đường dẫn manifest mặc định nếu người dùng không truyền cờ
    manifest_path = (args.manifest or (repo_root / "demo" / "samples" / "manifest.csv")).resolve()
    # Dùng đường dẫn đầu ra mặc định trong demo/config/ nếu không truyền cờ
    output_path = (
        args.output or (repo_root / "demo" / "config" / "reference_metrics.csv")
    ).resolve()
    # Thực thi sinh tệp tham chiếu và nhận số dòng cùng MD5 nguồn
    row_count, source_md5s = build_reference_csv(repo_root, manifest_path, output_path)
    # In thông báo tóm tắt kết quả cho người vận hành
    print(f"[INFO] Đã sinh {output_path} với {row_count} dòng dữ liệu từ {OFFICIAL_JOB_LABEL}.")
    # In từng tệp nguồn kèm mã MD5 để đối chiếu nhanh trên terminal
    for csv_name in sorted(source_md5s.keys()):
        # In dòng thông tin nguồn CSV
        print(f"  - {csv_name}: md5={source_md5s[csv_name]}")


# Chỉ chạy hàm main khi script được thực thi trực tiếp
if __name__ == "__main__":
    # Gọi điểm vào chính
    main()
