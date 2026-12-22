#!/usr/bin/env python3
"""
Công cụ tự kiểm tra trước khi trình diễn bảo vệ KLTN (demo/tools/preflight.py).
In bảng PASS/WARN/FAIL bằng tiếng Việt và trả mã thoát != 0 nếu có bất kỳ mục FAIL nào.
Lưu ý thứ tự nạp: luôn import torch trước odl/astra để dùng libcudart từ demo/.venv.
"""

# Nhập argparse để hỗ trợ các cờ --defense, --port và --repo-root
import argparse
# Nhập csv để đọc manifest.csv và reference_metrics.csv
import csv
# Nhập importlib.metadata để đọc chính xác phiên bản gói đã cài trong venv
from importlib.metadata import PackageNotFoundError, version as pkg_version
# Nhập Path để thao tác đường dẫn tệp an toàn
from pathlib import Path
# Nhập re để phân tích yêu cầu phiên bản từ requirements-demo.txt
import re
# Nhập socket để kiểm tra cổng 8501 còn trống hay đang bị chiếm
import socket
# Nhập sys để chỉnh sys.path và trả mã thoát chuẩn
import sys
# Nhập dataclass để lưu kết quả từng mục kiểm tra rõ ràng
from dataclasses import dataclass

# Phải nạp PyTorch trước khi nạp odl hoặc astra để ưu tiên libcudart trong venv
import torch

# Đường dẫn thư mục gốc repo cha tính từ vị trí script demo/tools/preflight.py
DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[2]
# Đưa thư mục gốc repo cha vào sys.path nếu chưa có để import demo.* và baselines.*
if str(DEFAULT_REPO_ROOT) not in sys.path:
    # Chèn vào đầu sys.path để ưu tiên mã nguồn cục bộ
    sys.path.insert(0, str(DEFAULT_REPO_ROOT))

# Nhập numpy sau torch để đọc và kiểm tra mảng mẫu .npy
import numpy as np
# Nhập yaml để đọc cấu hình models.yaml
import yaml

# Các gói bắt buộc kiểm tra phiên bản khớp demo/requirements-demo.txt
REQUIRED_PACKAGES: tuple[str, ...] = ("torch", "streamlit", "astra-toolbox", "odl")
# Kích thước không gian chuẩn của các tệp mẫu theo từng loại
EXPECTED_HW_BY_KIND: dict[str, tuple[int, int]] = {
    # Ảnh gốc Ground Truth có kích thước 256x256
    "gt": (256, 256),
    # Sinogram góc giới hạn có kích thước 64x512
    "sino": (64, 512),
    # Ảnh FBP trong bộ đệm có kích thước 256x256
    "fbp_u": (256, 256),
}
# Lát cắt chuẩn dùng để chạy suy luận kiểm tra nhanh ở mục 6
QUICK_CHECK_STEM = "L058_FD_3_1.CT.00000022"
# Ngưỡng sai lệch PSNR theo đúng T-INT2 (đơn vị dB)
PSNR_TOL_DB = 0.05
# Ngưỡng sai lệch SSIM theo đúng T-INT2
SSIM_TOL = 1e-3


@dataclass
class CheckResult:
    """
    Cấu trúc lưu kết quả của một hạng mục kiểm tra trong bảng preflight.
    """

    # Tên hạng mục kiểm tra bằng tiếng Việt
    name: str
    # Trạng thái chỉ nhận một trong ba giá trị: PASS, WARN, FAIL
    status: str
    # Thông điệp giải thích chi tiết bằng tiếng Việt
    detail: str


def _base_version(ver: str) -> str:
    """
    Tách phần phiên bản cơ sở trước hậu tố local (ví dụ '2.8.0+cu128' -> '2.8.0').
    """
    # Loại bỏ phần +cu128 hoặc hậu tố build cục bộ nếu có
    return ver.strip().split("+", 1)[0]


def _parse_requirements_pins(req_path: Path) -> dict[str, str]:
    """
    Đọc các gói ghim phiên bản dạng pkg==ver từ demo/requirements-demo.txt.
    """
    # Từ điển ánh xạ tên gói (chữ thường) -> phiên bản ghim
    pins: dict[str, str] = {}
    # Kiểm tra tệp requirements có tồn tại
    if not req_path.is_file():
        # Trả về rỗng để hàm gọi báo FAIL rõ ràng
        return pins
    # Duyệt từng dòng trong requirements-demo.txt
    for raw_line in req_path.read_text(encoding="utf-8").splitlines():
        # Bỏ khoảng trắng hai đầu dòng
        line = raw_line.strip()
        # Bỏ qua dòng trống, chú thích hoặc tùy chọn pip (bắt đầu bằng '-')
        if not line or line.startswith("#") or line.startswith("-"):
            # Tiếp tục sang dòng kế tiếp
            continue
        # Bắt cặp tên gói và phiên bản ghim sau dấu '=='
        match = re.match(r"^([A-Za-z0-9_.\-]+)\s*==\s*([^\s;#]+)", line)
        # Nếu khớp mẫu ghim phiên bản thì lưu vào từ điển
        if match:
            # Chuẩn hóa tên gói về chữ thường để tra cứu ổn định
            pins[match.group(1).lower()] = match.group(2).strip()
    # Trả về từ điển phiên bản ghim
    return pins


def check_versions(repo_root: Path) -> CheckResult:
    """
    Mục 1: Kiểm tra phiên bản Python, torch, streamlit, astra-toolbox và odl
    khớp với demo/requirements-demo.txt (chấp nhận 2.8.0+cu128 khớp 2.8.0).
    """
    # Đường dẫn tệp requirements-demo.txt trong demo/
    req_path = repo_root / "demo" / "requirements-demo.txt"
    # Đọc các phiên bản ghim chuẩn
    pins = _parse_requirements_pins(req_path)
    # Kiểm tra thiếu tệp requirements-demo.txt
    if not pins:
        # Báo FAIL nếu không đọc được tệp ghim phiên bản
        return CheckResult("Phiên bản môi trường", "FAIL", f"Không đọc được {req_path}.")

    # Danh sách các lỗi lệch hoặc thiếu gói
    issues: list[str] = []
    # Danh sách phiên bản tóm tắt hợp lệ để in ra bảng
    summary_parts: list[str] = []

    # Kiểm tra phiên bản Python là 3.12
    py_ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    # Lưu thông tin phiên bản Python hiện hành
    summary_parts.append(f"python={py_ver}")
    # Chỉ hỗ trợ Python 3.12 theo cấu hình demo/.venv
    if (sys.version_info.major, sys.version_info.minor) != (3, 12):
        # Ghi nhận lỗi nếu chạy sai phiên bản Python
        issues.append(f"Python hiện tại {py_ver} (yêu cầu 3.12.x)")

    # Kiểm tra từng gói cốt lõi trong REQUIRED_PACKAGES
    for pkg in REQUIRED_PACKAGES:
        # Lấy phiên bản kỳ vọng từ requirements-demo.txt
        expected = pins.get(pkg.lower())
        # Nếu tệp requirements không khai báo gói này thì báo lỗi
        if expected is None:
            # Ghi nhận thiếu khai báo ghim
            issues.append(f"Thiếu khai báo ghim cho '{pkg}' trong requirements-demo.txt")
            # Chuyển sang gói tiếp theo
            continue
        try:
            # Đọc phiên bản đang cài thực tế trong môi trường hiện tại
            installed = pkg_version(pkg)
        except PackageNotFoundError:
            # Ghi nhận thiếu gói trong venv
            issues.append(f"Chưa cài gói '{pkg}' (yêu cầu {expected})")
            # Chuyển sang gói tiếp theo
            continue
        # So khớp tuyệt đối hoặc so khớp phần cơ sở (vd: 2.8.0+cu128 với 2.8.0)
        if installed != expected and _base_version(installed) != _base_version(expected):
            # Ghi nhận lệch phiên bản
            issues.append(f"{pkg}={installed} (yêu cầu {expected})")
        else:
            # Ghi nhận gói đạt phiên bản chuẩn
            summary_parts.append(f"{pkg}={installed}")

    # Trả FAIL nếu phát hiện bất kỳ lệch/thiếu nào
    if issues:
        # Gom chi tiết lỗi rõ ràng bằng tiếng Việt
        return CheckResult("Phiên bản môi trường", "FAIL", "; ".join(issues))
    # Trả PASS kèm danh sách phiên bản thực tế
    return CheckResult("Phiên bản môi trường", "PASS", ", ".join(summary_parts))


def check_cuda_and_astra(defense_mode: bool) -> tuple[CheckResult, bool]:
    """
    Mục 2: Kiểm tra CUDA khả dụng và ASTRA hỗ trợ astra_cuda; in tên GPU.
    Trả về (CheckResult, gpu_san_sang). Không có GPU: FAIL khi --defense, WARN khi chạy thường.
    """
    # Kiểm tra trạng thái CUDA từ PyTorch
    cuda_ok = bool(torch.cuda.is_available())
    # Nếu không phát hiện GPU CUDA khả dụng
    if not cuda_ok:
        # Xác định mức nghiêm trọng phụ thuộc vào cờ --defense
        level = "FAIL" if defense_mode else "WARN"
        # Thông điệp tiếng Việt giải thích rõ nguyên nhân và tác động
        msg = (
            "Không phát hiện GPU CUDA (chế độ bảo vệ yêu cầu GPU để khớp số khóa luận)."
            if defense_mode
            else "Không phát hiện GPU CUDA; ứng dụng sẽ chạy trên CPU (số đo có thể lệch khóa luận)."
        )
        # Trả về kết quả kiểm tra và cờ gpu_ready=False
        return CheckResult("CUDA và ASTRA GPU", level, msg), False

    # Lấy tên GPU CUDA hiện tại (thiết bị 0)
    gpu_name = str(torch.cuda.get_device_name(0))
    try:
        # Nhập astra và odl sau khi torch đã sẵn sàng
        import astra
        import odl
        # Kiểm tra astra có hỗ trợ backend CUDA hay không
        astra_cuda_ok = bool(getattr(astra, "use_cuda", lambda: False)())
        # Kiểm tra ODL nhận diện được ASTRA
        odl_astra_ok = bool(getattr(odl.tomo.backends.astra_setup, "ASTRA_AVAILABLE", False))
    except Exception as exc:
        # Báo lỗi nhập thư viện ASTRA/ODL
        return CheckResult("CUDA và ASTRA GPU", "FAIL", f"Lỗi nạp astra/odl: {exc}"), False

    # Nếu ODL không thấy ASTRA hoặc ASTRA không bật CUDA
    if not (astra_cuda_ok and odl_astra_ok):
        # Xác định mức nghiêm trọng tùy chế độ
        level = "FAIL" if defense_mode else "WARN"
        # Trả thông báo lỗi cụ thể
        return (
            CheckResult(
                "CUDA và ASTRA GPU",
                level,
                f"GPU={gpu_name} nhưng backend astra_cuda chưa sẵn sàng "
                f"(astra.use_cuda={astra_cuda_ok}, ODL_ASTRA={odl_astra_ok}).",
            ),
            False,
        )

    # Trả PASS kèm tên GPU và xác nhận astra_cuda sẵn sàng
    return (
        CheckResult("CUDA và ASTRA GPU", "PASS", f"GPU={gpu_name}; backend astra_cuda sẵn sàng."),
        True,
    )


def _compute_sha256(file_path: Path) -> str:
    """
    Tính mã băm SHA-256 cho tệp checkpoint theo từng khối 1 MB.
    """
    # Nhập hashlib cục bộ cho hàm tiện ích băm tệp
    import hashlib
    # Khởi tạo bộ băm SHA-256
    hasher = hashlib.sha256()
    # Mở tệp theo chế độ nhị phân
    with file_path.open("rb") as f:
        # Đọc lặp từng khối 1 MB để tránh tốn RAM với tệp trọng số lớn
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            # Cập nhật khối byte vào bộ băm
            hasher.update(chunk)
    # Trả về chuỗi mã băm viết thường
    return hasher.hexdigest()


def check_checkpoints(repo_root: Path) -> CheckResult:
    """
    Mục 3: Kiểm tra đủ 4 checkpoint khai báo trong demo/config/models.yaml
    có tồn tại và khớp mã băm SHA-256.
    """
    # Đường dẫn tệp models.yaml cần kiểm tra
    models_yaml = repo_root / "demo" / "config" / "models.yaml"
    # Báo FAIL nếu thiếu tệp cấu hình registry
    if not models_yaml.is_file():
        # Trả về kết quả lỗi rõ ràng
        return CheckResult("Checkpoint (SHA-256)", "FAIL", f"Thiếu tệp cấu hình {models_yaml}.")

    # Đọc nội dung YAML của registry
    raw_cfg = yaml.safe_load(models_yaml.read_text(encoding="utf-8")) or {}
    # Danh sách các lỗi phát hiện khi duyệt checkpoint
    issues: list[str] = []
    # Bộ đếm số checkpoint đã kiểm tra thành công
    ok_count = 0

    # Duyệt từng góc quét (90, 120) trong models.yaml
    for angle_key, entries in sorted((raw_cfg.get("angles") or {}).items()):
        # Duyệt từng mô hình trong góc đó
        for method_name, entry_cfg in sorted((entries or {}).items()):
            # Lấy đường dẫn checkpoint khai báo
            ckpt_rel = (entry_cfg or {}).get("ckpt")
            # Lấy mã SHA-256 kỳ vọng khai báo trong YAML
            expected_sha = (entry_cfg or {}).get("sha256")
            # Báo lỗi nếu cấu hình để trống checkpoint
            if not ckpt_rel:
                # Ghi nhận thiếu khai báo đường dẫn
                issues.append(f"{method_name} {angle_key}°: chưa khai báo ckpt")
                # Chuyển sang mục tiếp theo
                continue
            # Ghép đường dẫn tuyệt đối tính từ repo_root nếu là đường dẫn tương đối
            ckpt_path = Path(ckpt_rel) if Path(ckpt_rel).is_absolute() else (repo_root / str(ckpt_rel))
            # Kiểm tra tệp checkpoint có tồn tại trên đĩa
            if not ckpt_path.is_file():
                # Ghi nhận lỗi thiếu tệp checkpoint kèm tên rõ ràng
                issues.append(f"Thiếu checkpoint {method_name} {angle_key}°: {ckpt_rel}")
                # Chuyển sang mục tiếp theo
                continue
            # Kiểm tra mã băm SHA-256 nếu có khai báo trong YAML
            if expected_sha:
                # Tính SHA-256 thực tế của tệp trên đĩa
                actual_sha = _compute_sha256(ckpt_path)
                # So sánh không phân biệt hoa thường
                if actual_sha.lower() != str(expected_sha).strip().lower():
                    # Ghi nhận lỗi sai mã băm SHA-256
                    issues.append(
                        f"Sai SHA-256 {method_name} {angle_key}° ({ckpt_path.name}): "
                        f"thực tế {actual_sha[:12]}... != kỳ vọng {str(expected_sha)[:12]}..."
                    )
                    # Chuyển sang mục tiếp theo
                    continue
            # Tăng bộ đếm checkpoint hợp lệ
            ok_count += 1

    # Báo FAIL nếu có bất kỳ checkpoint nào thiếu hoặc sai SHA-256
    if issues:
        # Trả về danh sách lỗi tiếng Việt chi tiết
        return CheckResult("Checkpoint (SHA-256)", "FAIL", "; ".join(issues))
    # Xác nhận phải kiểm tra đúng đủ 4 checkpoint chính thức
    if ok_count != 4:
        # Báo FAIL nếu số lượng checkpoint khác 4
        return CheckResult("Checkpoint (SHA-256)", "FAIL", f"Kỳ vọng 4 checkpoint, tìm thấy {ok_count}.")
    # Trả PASS khi cả 4 checkpoint đều tồn tại và khớp SHA-256
    return CheckResult("Checkpoint (SHA-256)", "PASS", f"Đủ {ok_count}/4 checkpoint tồn tại và khớp SHA-256.")


def check_samples(repo_root: Path) -> CheckResult:
    """
    Mục 4: Kiểm tra demo/samples/manifest.csv có đúng 120 dòng; mọi tệp tồn tại,
    đọc được (allow_pickle=False) và đúng kích thước (gt 256x256, sino 64x512, fbp_u 256x256).
    """
    # Đường dẫn thư mục dữ liệu mẫu
    samples_root = repo_root / "demo" / "samples"
    # Đường dẫn tệp manifest.csv chính thức
    manifest_path = samples_root / "manifest.csv"
    # Báo FAIL nếu thiếu tệp manifest.csv
    if not manifest_path.is_file():
        # Trả về kết quả lỗi rõ ràng
        return CheckResult("Dữ liệu mẫu (120 tệp)", "FAIL", f"Thiếu {manifest_path}.")

    # Đọc toàn bộ các dòng từ manifest.csv
    with manifest_path.open("r", encoding="utf-8") as f:
        # Chuyển thành danh sách từ điển để đếm và duyệt
        rows = list(csv.DictReader(f))

    # Kiểm tra manifest phải có đúng 120 dòng (40 bộ lát x 3 loại tệp)
    if len(rows) != 120:
        # Trả về lỗi số dòng không đúng
        return CheckResult(
            "Dữ liệu mẫu (120 tệp)",
            "FAIL",
            f"manifest.csv có {len(rows)} dòng (kỳ vọng 120 dòng).",
        )

    # Danh sách lưu các lỗi tệp thiếu, lỗi đọc hoặc sai kích thước
    issues: list[str] = []
    # Duyệt từng dòng trong manifest.csv
    for row in rows:
        # Lấy góc quét và đường dẫn tương đối của tệp mẫu
        angle = str(row["angle"]).strip()
        # Lấy mã tên gốc tệp mẫu
        stem = str(row["file_stem"]).strip()
        # Suy ra loại tệp (gt, sino hoặc fbp_u) từ source_path
        kind = Path(str(row["source_path"]).strip()).parent.name
        # Dựng đường dẫn tệp mẫu cục bộ trong demo/samples/
        local_file = samples_root / angle / kind / f"{stem}.npy"
        # Báo lỗi nếu tệp mẫu bị xóa hoặc thiếu
        if not local_file.is_file():
            # Ghi nhận tên tệp bị thiếu
            issues.append(f"Thiếu tệp mẫu {angle}/{kind}/{stem}.npy")
            # Chuyển sang tệp tiếp theo
            continue
        # Kiểm tra loại tệp có thuộc ba loại chuẩn hay không
        expected_hw = EXPECTED_HW_BY_KIND.get(kind)
        if expected_hw is None:
            # Ghi nhận loại tệp không hợp lệ
            issues.append(f"Loại tệp mẫu lạ '{kind}' cho {local_file.name}")
            # Chuyển sang tệp tiếp theo
            continue
        try:
            # Đọc tệp .npy không cho phép pickle
            arr = np.load(local_file, allow_pickle=False)
        except Exception as exc:
            # Ghi nhận lỗi đọc tệp .npy
            issues.append(f"Không đọc được {angle}/{kind}/{stem}.npy: {exc}")
            # Chuyển sang tệp tiếp theo
            continue
        # Kiểm tra số chiều (2D/3D/4D) và kích thước không gian cuối khớp chuẩn
        shape = tuple(arr.shape)
        valid_ndim = (
            len(shape) == 2
            or (len(shape) == 3 and shape[0] == 1)
            or (len(shape) == 4 and shape[:2] == (1, 1))
        )
        # Báo lỗi nếu sai shape kỳ vọng
        if not valid_ndim or shape[-2:] != expected_hw:
            # Ghi nhận chi tiết shape sai
            issues.append(
                f"Sai kích thước {angle}/{kind}/{stem}.npy: {shape} (kỳ vọng cuối {expected_hw})"
            )

    # Nếu phát hiện bất kỳ lỗi nào thì trả FAIL kèm các lỗi đầu tiên
    if issues:
        # Giới hạn 5 lỗi đầu để bảng không quá dài nhưng vẫn rõ nguyên nhân
        preview = "; ".join(issues[:5])
        # Thêm thông tin tổng số lỗi nếu lớn hơn 5
        extra = f" (và {len(issues) - 5} lỗi khác)" if len(issues) > 5 else ""
        # Trả về kết quả FAIL
        return CheckResult("Dữ liệu mẫu (120 tệp)", "FAIL", f"{preview}{extra}")
    # Trả PASS khi cả 120 tệp đều hợp lệ
    return CheckResult("Dữ liệu mẫu (120 tệp)", "PASS", "Đủ 120/120 tệp mẫu hợp lệ và đúng kích thước.")


def check_port_free(port: int) -> CheckResult:
    """
    Mục 5: Kiểm tra cổng lắng nghe cục bộ (mặc định 8501) trên 127.0.0.1 còn trống.
    """
    # Mở socket TCP IPv4 để thử liên kết trực tiếp tới cổng
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        # Bật SO_REUSEADDR để tránh báo lỗi giả khi cổng còn ở trạng thái TIME_WAIT sau Ctrl+C khởi động lại nhanh (khớp hành vi Tornado/Streamlit)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        # Thử bind trực tiếp tới cổng để phát hiện tiến trình đang lắng nghe thật trên 127.0.0.1
        sock.bind(("127.0.0.1", int(port)))
        # Đóng socket ngay sau khi kiểm tra xong
        return CheckResult(f"Cổng {port}", "PASS", f"Cổng 127.0.0.1:{port} còn trống.")
    except OSError as exc:
        # Báo FAIL rõ ràng khi cổng đã bị tiến trình khác chiếm giữ
        return CheckResult(
            f"Cổng {port}",
            "FAIL",
            f"Cổng 127.0.0.1:{port} đang bị chiếm ({exc}). Hãy dừng tiến trình cũ trước khi chạy.",
        )
    finally:
        # Đóng socket an toàn trong mọi trường hợp
        sock.close()


def _load_reference_lookup(ref_csv_path: Path) -> dict[tuple[int, str, str], dict[str, str]]:
    """
    Đọc demo/config/reference_metrics.csv (bỏ dòng chú thích '#') thành bảng tra cứu
    theo khóa (angle, demo_method, file_stem).
    """
    # Kiểm tra tệp tham chiếu có tồn tại
    if not ref_csv_path.is_file():
        # Báo lỗi rõ ràng nếu thiếu tệp tham chiếu
        raise FileNotFoundError(f"Thiếu tệp số liệu tham chiếu: {ref_csv_path}")
    # Lọc bỏ các dòng chú thích đầu tệp và dòng trắng
    with ref_csv_path.open("r", encoding="utf-8") as f:
        # Giữ lại dòng header và các dòng dữ liệu CSV
        data_lines = [line for line in f if line.strip() and not line.lstrip().startswith("#")]
    # Bảng tra cứu dòng số liệu theo khóa ba thành phần
    lookup: dict[tuple[int, str, str], dict[str, str]] = {}
    # Duyệt từng dòng trong reference_metrics.csv
    for row in csv.DictReader(data_lines):
        # Đưa dòng dữ liệu vào bảng tra cứu theo khóa (angle, demo_method, file_stem)
        key = (int(row["angle"]), str(row["demo_method"]).strip(), str(row["file_stem"]).strip())
        # Lưu bản ghi tham chiếu
        lookup[key] = row
    # Trả về bảng tra cứu hoàn chỉnh
    return lookup


def check_quick_inference(repo_root: Path, gpu_ready: bool, defense_mode: bool) -> CheckResult:
    """
    Mục 6: Chạy nhanh lát L058...00000022 x 2 góc x 3 phương pháp (FBP, LEARN, SOLAR_DualMamba)
    trên GPU và so với demo/config/reference_metrics.csv theo ngưỡng T-INT2.
    """
    # Nếu chưa có GPU CUDA thì xử lý theo chế độ chạy
    if not gpu_ready:
        # Nếu đang ở chế độ bảo vệ thì đã FAIL ở mục CUDA, ghi chú bỏ qua bước chạy nhanh
        if defense_mode:
            # Trả WARN/SKIP để tránh nhân đôi lỗi không rõ nguyên nhân
            return CheckResult("Suy luận nhanh (GPU)", "WARN", "Bỏ qua do GPU CUDA/astra_cuda không sẵn sàng.")
        # Chế độ thường không GPU chỉ cảnh báo nhẹ
        return CheckResult("Suy luận nhanh (GPU)", "WARN", "Bỏ qua đối chiếu GPU (không có CUDA).")

    # Đường dẫn tệp cấu hình registry, thư mục mẫu và tệp tham chiếu
    models_yaml = repo_root / "demo" / "config" / "models.yaml"
    # Đường dẫn thư mục mẫu
    samples_root = repo_root / "demo" / "samples"
    # Đường dẫn tệp số liệu tham chiếu chuẩn
    ref_csv_path = repo_root / "demo" / "config" / "reference_metrics.csv"

    try:
        # Nhập các module lõi của demo sau khi xác nhận repo_root có mặt trong sys.path
        from demo.core.inference import run_method
        from demo.core.loaders import load_model
        from demo.core.metrics import slice_metrics
        from demo.core.operators import build_cache_fbp_op
        from demo.core.registry import load_registry
        from demo.core.samples import load_sample
        # Đọc bảng số liệu tham chiếu từ reference_metrics.csv
        ref_lookup = _load_reference_lookup(ref_csv_path)
        # Đọc cấu hình registry chứa đường dẫn checkpoint (tương đối theo repo_root)
        raw_cfg = yaml.safe_load(models_yaml.read_text(encoding="utf-8")) or {}
        # Tạm dùng hàm hỗ trợ cục bộ để phân giải đường dẫn checkpoint theo đúng repo_root
        from demo.core.registry import ModelEntry
        # Bảng registry được chuẩn hóa theo repo_root truyền vào (hỗ trợ cả bản sao tạm T-PRE2)
        registry: dict[int, dict[str, ModelEntry]] = {}
        for angle_key, entries in (raw_cfg.get("angles") or {}).items():
            # Chuyển khóa góc sang số nguyên
            ang_int = int(angle_key)
            # Tạo bảng phương pháp cho góc này
            registry[ang_int] = {}
            for m_name, e_cfg in (entries or {}).items():
                # Chuẩn hóa đường dẫn checkpoint theo repo_root
                ckpt_raw = (e_cfg or {}).get("ckpt")
                ckpt_path = (
                    (Path(ckpt_raw) if Path(ckpt_raw).is_absolute() else repo_root / str(ckpt_raw))
                    if ckpt_raw
                    else None
                )
                # Khởi tạo bản ghi ModelEntry tương ứng
                registry[ang_int][str(m_name)] = ModelEntry(
                    cls=(e_cfg or {}).get("class"),
                    ckpt=ckpt_path,
                    train_job=(e_cfg or {}).get("train_job"),
                    test_job=(e_cfg or {}).get("test_job"),
                    overrides=dict((e_cfg or {}).get("overrides") or {}),
                    sha256=(e_cfg or {}).get("sha256"),
                    stub=bool((e_cfg or {}).get("stub", False)),
                    csv_method=(e_cfg or {}).get("csv_method"),
                )
    except Exception as exc:
        # Báo FAIL nếu không nạp được cấu hình hoặc module lõi
        return CheckResult("Suy luận nhanh (GPU)", "FAIL", f"Không thể khởi tạo kiểm tra suy luận: {exc}")

    # Danh sách vi phạm ngưỡng sai số hoặc lỗi thực thi
    violations: list[str] = []
    # Biến ghi nhận sai lệch PSNR và SSIM lớn nhất qua cả 6 ca kiểm tra
    max_d_psnr = 0.0
    # Biến ghi nhận sai lệch SSIM lớn nhất qua cả 6 ca kiểm tra
    max_d_ssim = 0.0

    # Duyệt lần lượt cả 2 góc quét chuẩn (90° và 120°)
    for angle in (90, 120):
        try:
            # Nạp bộ ba mẫu chuẩn của lát L058...00000022
            gt, sino, fbp_u = load_sample(samples_root, angle=angle, file_stem=QUICK_CHECK_STEM)
            # Dựng toán tử FBP 512->256 trên CUDA để kiểm tra cả FBP thật lẫn astra_cuda
            fbp_op = build_cache_fbp_op(angle=angle, device="cuda")
        except Exception as exc:
            # Ghi nhận lỗi nạp lát mẫu hoặc dựng toán tử FBP
            violations.append(f"Góc {angle}°: lỗi nạp mẫu/toán tử ({exc})")
            # Tiếp tục sang góc tiếp theo
            continue

        # Duyệt đủ 3 phương pháp FBP, LEARN và SOLAR_DualMamba
        for method_name in ("FBP", "LEARN", "SOLAR_DualMamba"):
            # Lấy dòng số liệu tham chiếu tương ứng từ reference_metrics.csv
            ref_row = ref_lookup.get((angle, method_name, QUICK_CHECK_STEM))
            if ref_row is None:
                # Ghi nhận thiếu dòng tham chiếu
                violations.append(f"{method_name} {angle}°: thiếu dòng tham chiếu cho {QUICK_CHECK_STEM}")
                # Chuyển sang phương pháp tiếp theo
                continue
            try:
                # Chạy suy luận thật trên GPU theo đúng đường đi của ứng dụng demo
                if method_name == "FBP":
                    # Chạy toán tử FBP thật trên sinogram
                    res = run_method("FBP", None, sino, fbp_u, device="cuda", angle=angle, fbp_op=fbp_op)
                else:
                    # Nạp mô hình thật từ checkpoint đã xác thực SHA-256
                    entry = registry[angle][method_name]
                    model = load_model(entry, angle=angle, device="cuda")
                    # LEARN và SOLAR vẫn nhận fbp_u từ bộ đệm (không đổi đường mô hình)
                    res = run_method(method_name, model, sino, fbp_u, device="cuda", angle=angle)
                # Tính chỉ số định lượng trên ảnh thô chưa clip
                metrics = slice_metrics(res.image, gt)
                # Tính độ lệch tuyệt đối so với số liệu tham chiếu chuẩn hpc-uit:276245
                d_psnr = abs(metrics["psnr"] - float(ref_row["psnr"]))
                d_ssim = abs(metrics["ssim"] - float(ref_row["ssim"]))
                # Cập nhật độ lệch lớn nhất để báo cáo minh bạch
                max_d_psnr = max(max_d_psnr, d_psnr)
                max_d_ssim = max(max_d_ssim, d_ssim)
                # Kiểm tra ngưỡng T-INT2 cho PSNR và SSIM
                if d_psnr > PSNR_TOL_DB or d_ssim > SSIM_TOL:
                    # Ghi nhận vi phạm vượt ngưỡng
                    violations.append(
                        f"{method_name} {angle}°: |ΔPSNR|={d_psnr:.4f} dB, |ΔSSIM|={d_ssim:.6f} vượt ngưỡng"
                    )
            except Exception as exc:
                # Ghi nhận lỗi trong lúc nạp mô hình hoặc chạy suy luận
                violations.append(f"{method_name} {angle}°: lỗi suy luận ({exc})")

    # Báo FAIL nếu có bất kỳ ca nào lỗi hoặc vượt ngưỡng
    if violations:
        # Trả về danh sách lỗi tiếng Việt cụ thể
        return CheckResult("Suy luận nhanh (GPU)", "FAIL", "; ".join(violations))
    # Trả PASS kèm sai lệch tối đa thực đo trên 6 ca
    return CheckResult(
        "Suy luận nhanh (GPU)",
        "PASS",
        f"6/6 ca khớp reference_metrics.csv (max|ΔPSNR|={max_d_psnr:.6f} dB, max|ΔSSIM|={max_d_ssim:.6f}).",
    )


def print_results_table(results: list[CheckResult]) -> None:
    """
    In bảng kết quả kiểm tra preflight dạng cột rõ ràng bằng tiếng Việt.
    """
    # Tính độ rộng cột trạng thái và cột tên hạng mục để căn lề đẹp
    name_w = max(24, max(len(r.name) for r in results) + 2)
    # In dòng tiêu đề đầu bảng
    print("=" * 100)
    # In nhãn bảng preflight LA-CT Viewer
    print("BẢNG TỰ KIỂM TRA TRƯỚC KHI CHẠY (PREFLIGHT) — LA-CT VIEWER")
    # In đường kẻ phân cách tiêu đề
    print("-" * 100)
    # In tên các cột chính
    print(f"{'Trạng thái':<10} | {'Hạng mục':<{name_w}} | Chi tiết")
    # In đường kẻ dưới tiêu đề cột
    print("-" * 100)
    # In từng dòng kết quả kiểm tra
    for res in results:
        # Căn lề cột trạng thái, tên hạng mục và nội dung chi tiết
        print(f"{res.status:<10} | {res.name:<{name_w}} | {res.detail}")
    # In đường kẻ kết thúc bảng
    print("=" * 100)


def parse_args() -> argparse.Namespace:
    """
    Phân tích tham số dòng lệnh cho preflight.py.
    """
    # Khởi tạo bộ phân tích tham số dòng lệnh
    parser = argparse.ArgumentParser(description="Kiểm tra môi trường trước khi chạy LA-CT Viewer.")
    # Cờ --defense biến lỗi không có GPU thành FAIL bắt buộc
    parser.add_argument(
        "--defense",
        action="store_true",
        help="Chế độ buổi bảo vệ: không có GPU/astra_cuda sẽ báo FAIL.",
    )
    # Cổng cần kiểm tra còn trống (mặc định 8501)
    parser.add_argument(
        "--port",
        type=int,
        default=8501,
        help="Cổng cục bộ cần kiểm tra còn trống (mặc định: 8501).",
    )
    # Tham số tùy chọn chỉ định gốc repo (phục vụ kiểm thử tiêm lỗi trên bản sao tạm T-PRE2)
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=DEFAULT_REPO_ROOT,
        help="Đường dẫn thư mục gốc NCKH-CT-Reconstruction.",
    )
    # Tham số bỏ qua bước suy luận nhanh (chỉ dùng nội bộ khi kiểm thử nhanh các mục khác)
    parser.add_argument(
        "--skip-inference",
        action="store_true",
        help="Bỏ qua mục 6 (chạy suy luận nhanh trên GPU).",
    )
    # Trả về đối tượng tham số đã phân tích
    return parser.parse_args()


def main() -> int:
    """
    Điểm chạy chính: thực thi đầy đủ 6 hạng mục kiểm tra, in bảng và trả mã thoát chuẩn.
    """
    # Đọc tham số dòng lệnh
    args = parse_args()
    # Chuẩn hóa đường dẫn gốc repo cần kiểm tra
    repo_root = args.repo_root.resolve()
    # Danh sách gom kết quả toàn bộ các hạng mục kiểm tra
    results: list[CheckResult] = []

    # 1. Kiểm tra phiên bản Python và các gói ghim trong requirements-demo.txt
    results.append(check_versions(repo_root))
    # 2. Kiểm tra GPU CUDA và backend astra_cuda
    cuda_res, gpu_ready = check_cuda_and_astra(defense_mode=bool(args.defense))
    # Thêm kết quả kiểm tra CUDA/ASTRA vào bảng
    results.append(cuda_res)
    # 3. Kiểm tra 4 checkpoint tồn tại và khớp mã băm SHA-256
    ckpt_res = check_checkpoints(repo_root)
    # Thêm kết quả kiểm tra checkpoint vào bảng
    results.append(ckpt_res)
    # 4. Kiểm tra đủ 120 tệp mẫu và đúng shape
    sample_res = check_samples(repo_root)
    # Thêm kết quả kiểm tra dữ liệu mẫu vào bảng
    results.append(sample_res)
    # 5. Kiểm tra cổng 8501 (hoặc --port) còn trống
    results.append(check_port_free(int(args.port)))
    # 6. Chạy nhanh suy luận GPU trên lát L058...00000022 nếu không truyền --skip-inference
    if args.skip_inference:
        # Ghi chú bỏ qua khi người dùng chủ động yêu cầu cờ --skip-inference
        results.append(CheckResult("Suy luận nhanh (GPU)", "WARN", "Đã bỏ qua theo cờ --skip-inference."))
    elif ckpt_res.status == "FAIL" or sample_res.status == "FAIL":
        # Bỏ qua suy luận nếu checkpoint hoặc dữ liệu mẫu đã lỗi để giữ thông báo nguyên nhân sắc gọn
        results.append(
            CheckResult(
                "Suy luận nhanh (GPU)",
                "WARN",
                "Bỏ qua do mục checkpoint hoặc dữ liệu mẫu đã báo FAIL.",
            )
        )
    else:
        # Chạy đầy đủ 6 ca kiểm tra nhanh trên GPU đối chiếu reference_metrics.csv
        results.append(check_quick_inference(repo_root, gpu_ready=gpu_ready, defense_mode=bool(args.defense)))

    # In bảng kết quả tổng hợp bằng tiếng Việt
    print_results_table(results)
    # Kiểm tra có bất kỳ mục FAIL nào hay không
    fail_count = sum(1 for r in results if r.status == "FAIL")
    # Đếm số mục WARN để in tóm tắt dễ đọc
    warn_count = sum(1 for r in results if r.status == "WARN")
    # Nếu có lỗi FAIL thì trả mã thoát 1 để run_demo.sh dừng ngay
    if fail_count > 0:
        # In kết luận tổng thể thất bại
        print(f"[KẾT LUẬN] THẤT BẠI ({fail_count} FAIL, {warn_count} WARN). Vui lòng khắc phục trước khi chạy demo.")
        # Trả mã thoát khác 0
        return 1
    # In kết luận tổng thể đạt yêu cầu
    print(f"[KẾT LUẬN] ĐẠT ({warn_count} WARN). Sẵn sàng khởi chạy LA-CT Viewer.")
    # Trả mã thoát 0
    return 0


# Chỉ thực thi hàm main khi chạy script trực tiếp
if __name__ == "__main__":
    # Thoát tiến trình với mã trả về của hàm main
    sys.exit(main())
