#!/usr/bin/env python3
"""
Công cụ đóng gói tự đủ LA-CT_Viewer/{SOURCE,SETUP} dựa trên demo/PACKAGE_MANIFEST.txt.
Bảo đảm bản đóng gói trên đĩa CD trùng 100% với bản đã kiểm thử (T-PKG1).
"""

# Nhập argparse để nhận tham số --out từ dòng lệnh
import argparse
# Nhập fnmatch để lọc các tệp bộ nhớ đệm không đưa vào gói
import fnmatch
# Nhập os để tạo liên kết tượng trưng tương đối an toàn trên Linux
import os
# Nhập Path để xử lý đường dẫn nhất quán
from pathlib import Path
# Nhập shutil để sao chép tệp giữ nguyên siêu dữ liệu và quyền thực thi
import shutil

# Thư mục gốc repo cha tính từ vị trí script demo/tools/make_package.py
DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[2]
# Đường dẫn mặc định tới tệp manifest đóng gói
DEFAULT_MANIFEST = DEFAULT_REPO_ROOT / "demo" / "PACKAGE_MANIFEST.txt"
# Các tên thư mục bị loại bỏ tuyệt đối khi duyệt đệ quy
EXCLUDED_DIR_NAMES: set[str] = {".venv", ".git", "__pycache__", ".pytest_cache"}
# Các mẫu tệp bị loại bỏ khi sao chép vào gói đóng gói
EXCLUDED_FILE_PATTERNS: tuple[str, ...] = ("*.pyc", "*.pyo", ".DS_Store", "*.swp", "*.swo")


def should_exclude_file(file_path: Path) -> bool:
    """
    Kiểm tra xem một tệp có thuộc nhóm rác/bộ nhớ đệm cần bỏ qua hay không.
    """
    # Kiểm tra từng thành phần thư mục cha trong đường dẫn
    if any(part in EXCLUDED_DIR_NAMES for part in file_path.parts):
        # Bỏ qua mọi tệp nằm trong .venv, .git, __pycache__ hoặc .pytest_cache
        return True
    # Lấy tên tệp cơ sở để so mẫu đuôi tệp
    name = file_path.name
    # Trả về True nếu tên tệp khớp bất kỳ mẫu loại trừ nào
    return any(fnmatch.fnmatch(name, pattern) for pattern in EXCLUDED_FILE_PATTERNS)


def read_manifest_entries(manifest_path: Path) -> list[str]:
    """
    Đọc danh sách đường dẫn tương đối từ demo/PACKAGE_MANIFEST.txt (bỏ dòng trống và dòng chú thích).
    """
    # Kiểm tra tệp manifest đóng gói có tồn tại
    if not manifest_path.is_file():
        # Báo lỗi rõ ràng nếu thiếu manifest
        raise FileNotFoundError(f"Không tìm thấy tệp manifest đóng gói: {manifest_path}")
    # Danh sách các mục đường dẫn đã làm sạch
    entries: list[str] = []
    # Đọc từng dòng của tệp manifest bằng mã hóa UTF-8
    for raw_line in manifest_path.read_text(encoding="utf-8").splitlines():
        # Xóa khoảng trắng thừa hai đầu dòng
        line = raw_line.strip()
        # Bỏ qua dòng trống hoặc dòng chú thích bắt đầu bằng '#'
        if not line or line.startswith("#"):
            # Tiếp tục sang dòng tiếp theo
            continue
        # Loại bỏ dấu gạch chéo dư ở cuối đường dẫn thư mục
        clean = line.rstrip("/")
        # Thêm đường dẫn hợp lệ vào danh sách
        entries.append(clean)
    # Trả về danh sách đường dẫn theo đúng thứ tự khai báo
    return entries


def map_destination(rel_path: str, app_root: Path) -> Path:
    """
    Ánh xạ đường dẫn tương đối trong repo cha sang cấu trúc chuẩn LA-CT_Viewer/{SOURCE,SETUP}
    khớp với quy ước của make_cd.py.
    """
    # Dữ liệu mẫu demo/samples/** được đặt trong LA-CT_Viewer/SETUP/data/**
    if rel_path == "demo/samples":
        # Trả về thư mục đích SETUP/data
        return app_root / "SETUP" / "data"
    # Trường hợp một tệp hoặc thư mục con nằm dưới demo/samples/
    if rel_path.startswith("demo/samples/"):
        # Tách phần đường dẫn tương đối sau tiền tố demo/samples/
        sub_rel = rel_path[len("demo/samples/"):]
        # Ghép vào bên dưới LA-CT_Viewer/SETUP/data/
        return app_root / "SETUP" / "data" / sub_rel
    # Checkpoint demo/checkpoints/** được đặt trong LA-CT_Viewer/SETUP/checkpoints/**
    if rel_path == "demo/checkpoints":
        # Trả về thư mục đích SETUP/checkpoints
        return app_root / "SETUP" / "checkpoints"
    # Trường hợp một tệp checkpoint nằm dưới demo/checkpoints/
    if rel_path.startswith("demo/checkpoints/"):
        # Tách phần đường dẫn tương đối sau tiền tố demo/checkpoints/
        sub_rel = rel_path[len("demo/checkpoints/"):]
        # Ghép vào bên dưới LA-CT_Viewer/SETUP/checkpoints/
        return app_root / "SETUP" / "checkpoints" / sub_rel
    # Toàn bộ mã nguồn, cấu hình, kiểm thử, baselines/ và data/split_guards.py đặt trong SOURCE/
    return app_root / "SOURCE" / rel_path


def copy_entry(src: Path, dst: Path) -> int:
    """
    Sao chép một tệp hoặc toàn bộ cây thư mục hợp lệ (đã lọc rác), trả về số tệp đã chép.
    """
    # Kiểm tra nguồn có tồn tại trên đĩa
    if not src.exists():
        # Báo lỗi rõ ràng để không tạo gói thiếu thành phần
        raise FileNotFoundError(f"Mục trong PACKAGE_MANIFEST.txt không tồn tại: {src}")
    # Trường hợp mục là một tệp đơn lẻ
    if src.is_file():
        # Bỏ qua nếu tệp thuộc danh sách loại trừ
        if should_exclude_file(src):
            # Không sao chép tệp rác
            return 0
        # Tạo thư mục cha ở đích nếu chưa có
        dst.parent.mkdir(parents=True, exist_ok=True)
        # Sao chép tệp kèm quyền thực thi (vd: run_demo.sh) và timestamp
        shutil.copy2(src, dst)
        # Đếm 1 tệp đã sao chép
        return 1
    # Trường hợp mục là một thư mục cần duyệt đệ quy
    copied = 0
    # Duyệt cây thư mục theo thứ tự tên xác định
    for root, dirnames, filenames in os.walk(src):
        # Loại bỏ các thư mục rác ngay tại chỗ để os.walk không đi vào trong
        dirnames[:] = sorted(d for d in dirnames if d not in EXCLUDED_DIR_NAMES)
        # Chuyển đường dẫn thư mục hiện tại sang Path
        root_path = Path(root)
        # Tính đường dẫn tương đối so với gốc src
        rel_dir = root_path.relative_to(src)
        # Duyệt từng tệp theo thứ tự tên xác định
        for filename in sorted(filenames):
            # Đường dẫn đầy đủ của tệp nguồn
            src_file = root_path / filename
            # Bỏ qua nếu tệp khớp mẫu rác
            if should_exclude_file(src_file):
                # Chuyển sang tệp tiếp theo
                continue
            # Đường dẫn đầy đủ của tệp đích giữ nguyên cấu trúc thư mục con
            dst_file = dst / rel_dir / filename
            # Tạo thư mục cha tại đích
            dst_file.parent.mkdir(parents=True, exist_ok=True)
            # Sao chép tệp kèm siêu dữ liệu và quyền thực thi
            shutil.copy2(src_file, dst_file)
            # Tăng bộ đếm số tệp đã sao chép
            copied += 1
    # Trả về tổng số tệp đã chép trong thư mục này
    return copied


def create_relative_link_or_copy(target: Path, link_path: Path, copy_instead: bool) -> None:
    """
    Gắn kết SOURCE/demo/{samples,checkpoints} tới SETUP/{data,checkpoints} bằng liên kết
    tượng trưng tương đối (hoặc sao chép trực tiếp nếu truyền --copy-links cho hệ tệp không hỗ trợ symlink).
    """
    # Xóa đích cũ nếu tồn tại để tránh lỗi ghi đè
    if link_path.is_symlink() or link_path.is_file():
        # Xóa liên kết hoặc tệp cũ
        link_path.unlink()
    elif link_path.is_dir():
        # Xóa thư mục cũ nếu có
        shutil.rmtree(link_path)
    # Bảo đảm thư mục cha SOURCE/demo tồn tại
    link_path.parent.mkdir(parents=True, exist_ok=True)
    # Nếu người dùng yêu cầu sao chép thay vì symlink (vd: FAT32 / Windows)
    if copy_instead:
        # Sao chép toàn bộ thư mục dữ liệu/checkpoint vào SOURCE/demo/
        shutil.copytree(target, link_path)
        # Kết thúc hàm
        return
    # Tính đường dẫn tương đối từ thư mục cha của symlink tới thư mục đích
    rel_target = os.path.relpath(target, start=link_path.parent)
    # Tạo liên kết tượng trưng tương đối để gói di chuyển đi đâu vẫn chạy được
    os.symlink(rel_target, link_path)


def build_package(
    out_dir: Path,
    repo_root: Path = DEFAULT_REPO_ROOT,
    manifest_path: Path = DEFAULT_MANIFEST,
    copy_links: bool = False,
) -> dict[str, int]:
    """
    Dựng toàn bộ thư mục <out_dir>/LA-CT_Viewer/{SOURCE,SETUP} strictly theo PACKAGE_MANIFEST.txt.
    """
    # Đọc toàn bộ đường dẫn từ tệp manifest đóng gói
    entries = read_manifest_entries(manifest_path)
    # Thư mục gốc của gói LA-CT_Viewer bên trong out_dir
    app_root = out_dir / "LA-CT_Viewer"
    # Dọn sạch bản dựng cũ trong <out_dir>/LA-CT_Viewer nếu tồn tại
    if app_root.exists():
        # Xóa toàn bộ thư mục LA-CT_Viewer cũ để bảo đảm không sót tệp thừa
        shutil.rmtree(app_root)
    # Tạo hai nhánh thư mục chuẩn khớp với make_cd.py
    (app_root / "SOURCE").mkdir(parents=True, exist_ok=True)
    # Tạo thư mục SETUP chứa môi trường, checkpoint và dữ liệu mẫu
    (app_root / "SETUP").mkdir(parents=True, exist_ok=True)

    # Bộ đếm thống kê số tệp đã sao chép vào SOURCE và SETUP
    stats = {"source_files": 0, "setup_files": 0}
    # Duyệt từng mục khai báo trong PACKAGE_MANIFEST.txt
    for rel_path in entries:
        # Đường dẫn nguồn đầy đủ tính từ repo cha
        src = repo_root / rel_path
        # Đường dẫn đích đã ánh xạ sang SOURCE/ hoặc SETUP/
        dst = map_destination(rel_path, app_root)
        # Thực thi sao chép tệp hoặc cây thư mục
        count = copy_entry(src, dst)
        # Phân loại thống kê theo đích là SETUP hay SOURCE
        if rel_path == "demo/samples" or rel_path.startswith("demo/samples/") or (
            rel_path == "demo/checkpoints" or rel_path.startswith("demo/checkpoints/")
        ):
            # Cộng vào bộ đếm tệp thuộc SETUP/
            stats["setup_files"] += count
        else:
            # Cộng vào bộ đếm tệp thuộc SOURCE/
            stats["source_files"] += count

    # Sao chép hai tệp hướng dẫn và danh sách gói ghim vào SETUP/ khớp quy ước make_cd.py
    for setup_doc in ("requirements-demo.txt", "HUONG_DAN_CHAY.md"):
        # Đường dẫn tệp nguồn trong SOURCE/demo/
        src_doc = app_root / "SOURCE" / "demo" / setup_doc
        # Nếu tệp tồn tại thì chép bản sao sang SETUP/
        if src_doc.is_file():
            # Sao chép giữ nguyên siêu dữ liệu
            shutil.copy2(src_doc, app_root / "SETUP" / setup_doc)
            # Tăng bộ đếm tệp SETUP
            stats["setup_files"] += 1

    # Nối SOURCE/demo/samples -> ../../SETUP/data nếu SETUP/data đã được chép
    setup_data = app_root / "SETUP" / "data"
    # Kiểm tra thư mục dữ liệu mẫu có tồn tại trong SETUP
    if setup_data.is_dir():
        # Tạo liên kết tương đối (hoặc sao chép nếu bật --copy-links)
        create_relative_link_or_copy(
            setup_data,
            app_root / "SOURCE" / "demo" / "samples",
            copy_instead=copy_links,
        )

    # Nối SOURCE/demo/checkpoints -> ../../SETUP/checkpoints nếu SETUP/checkpoints đã được chép
    setup_ckpts = app_root / "SETUP" / "checkpoints"
    # Kiểm tra thư mục checkpoint có tồn tại trong SETUP
    if setup_ckpts.is_dir():
        # Tạo liên kết tương đối (hoặc sao chép nếu bật --copy-links)
        create_relative_link_or_copy(
            setup_ckpts,
            app_root / "SOURCE" / "demo" / "checkpoints",
            copy_instead=copy_links,
        )

    # Trả về thống kê tệp đã đóng gói
    return stats


def parse_args() -> argparse.Namespace:
    """
    Phân tích tham số dòng lệnh cho công cụ make_package.py.
    """
    # Khởi tạo trình phân tích tham số dòng lệnh
    parser = argparse.ArgumentParser(
        description="Dựng gói đĩa CD LA-CT_Viewer/{SOURCE,SETUP} từ demo/PACKAGE_MANIFEST.txt."
    )
    # Thư mục đích bắt buộc chứa đầu ra LA-CT_Viewer/
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Thư mục đầu ra sẽ chứa LA-CT_Viewer/{SOURCE,SETUP}.",
    )
    # Đường dẫn thư mục gốc repo cha (tùy chọn)
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=DEFAULT_REPO_ROOT,
        help="Đường dẫn tới thư mục gốc NCKH-CT-Reconstruction.",
    )
    # Đường dẫn tệp manifest đóng gói (tùy chọn)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_MANIFEST,
        help="Đường dẫn tới tệp PACKAGE_MANIFEST.txt.",
    )
    # Cờ sao chép trực tiếp thay vì symlink cho hệ tệp không hỗ trợ liên kết tượng trưng
    parser.add_argument(
        "--copy-links",
        action="store_true",
        help="Sao chép trực tiếp SETUP/{data,checkpoints} vào SOURCE/demo/ thay vì tạo symlink tương đối.",
    )
    # Trả về đối tượng tham số đã phân tích
    return parser.parse_args()


def main() -> None:
    """
    Điểm chạy chính của công cụ đóng gói make_package.py.
    """
    # Đọc tham số dòng lệnh
    args = parse_args()
    # Thực thi đóng gói dựa trên manifest
    stats = build_package(
        out_dir=args.out.resolve(),
        repo_root=args.repo_root.resolve(),
        manifest_path=args.manifest.resolve(),
        copy_links=bool(args.copy_links),
    )
    # In thông báo tóm tắt số tệp đã đóng gói thành công
    print(
        f"[INFO] Đã dựng gói tại {args.out.resolve() / 'LA-CT_Viewer'} "
        f"(SOURCE: {stats['source_files']} tệp, SETUP: {stats['setup_files']} tệp)."
    )


# Chỉ thực thi khi chạy trực tiếp dưới dạng script CLI
if __name__ == "__main__":
    # Gọi điểm vào chính
    main()
