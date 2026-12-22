#!/usr/bin/env python3
"""
Công cụ quay video dự phòng và chụp 6 ảnh PNG minh họa buổi bảo vệ KLTN (P0-7).
Thực thi mượt kịch bản T-E2E1 trên trình duyệt Chromium headless (Playwright),
kiểm tra không xuất hiện chuỗi lỗi "Traceback", "Error", "Exception" ở mọi bước,
sau đó chuyển tệp video .webm sang .mp4 (H.264, yuv420p, +faststart) bằng ffmpeg.

Cách chạy (không cài Playwright vào demo/.venv):
    uv run --no-project --with playwright python demo/tools/record_demo.py
"""

# Nhập argparse để nhận các tham số dòng lệnh như --out-dir, --url, --no-start-server
import argparse
# Nhập csv để đọc reference_metrics.csv và bảng metric từ Streamlit
import csv
# Nhập datetime để ghi dấu thời gian chuẩn xác vào log
from datetime import datetime
# Nhập io để phân tích dữ liệu CSV trong bộ nhớ
import io
# Nhập os để quản lý biến môi trường và dừng nhóm tiến trình sạch
import os
# Nhập Path để thao tác đường dẫn tệp nhất quán
from pathlib import Path
# Nhập platform để ghi thông tin tên máy vào log
import platform
# Nhập shutil để di chuyển tệp video .webm do Playwright tạo ra
import shutil
# Nhập signal để gửi SIGTERM/SIGKILL khi đóng máy chủ Streamlit
import signal
# Nhập socket để kiểm tra trạng thái trống của cổng TCP cục bộ
import socket
# Nhập subprocess để chạy run_demo.sh, git, ffmpeg và ffprobe
import subprocess
# Nhập sys để trả mã thoát chuẩn
import sys
# Nhập time để đo thời gian phản hồi và tạo nhịp nghỉ mượt cho video
import time
# Nhập urllib.request để thăm dò endpoint sức khỏe /_stcore/health
import urllib.request

# Nhập sync_playwright từ gói Playwright (chạy qua uv run --with playwright)
from playwright.sync_api import sync_playwright

# Thư mục gốc repo cha NCKH-CT-Reconstruction tính từ vị trí demo/tools/record_demo.py
DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[2]
# Đường dẫn mặc định tới script khởi chạy demo/run_demo.sh
DEFAULT_RUN_DEMO_SH = DEFAULT_REPO_ROOT / "demo" / "run_demo.sh"
# Đường dẫn mặc định tới tệp số liệu tham chiếu hpc-uit:276245
DEFAULT_REF_CSV = DEFAULT_REPO_ROOT / "demo" / "config" / "reference_metrics.csv"
# Đường dẫn mặc định tới tệp sinogram mẫu 120° phục vụ chế độ Tải .npy
DEFAULT_UPLOAD_120 = DEFAULT_REPO_ROOT / "demo" / "samples" / "upload_examples" / "L058_00000022_120.npy"
# Đường dẫn mặc định tới thư mục lưu artifacts đầu ra
DEFAULT_OUT_DIR = DEFAULT_REPO_ROOT.parents[1] / ".lab" / "20261222-demo-defense-hardening" / "eng" / "artifacts"
# Đường dẫn nhị phân ffmpeg mặc định trên máy Linux
DEFAULT_FFMPEG = "/usr/bin/ffmpeg"
# Đường dẫn nhị phân ffprobe mặc định đi kèm ffmpeg
DEFAULT_FFPROBE = "/usr/bin/ffprobe"
# Đường dẫn dự phòng tới binary chrome-headless-shell đã lưu đệm
DEFAULT_CACHED_CHROMIUM = (
    Path.home()
    / ".cache"
    / "ms-playwright"
    / "chromium_headless_shell-1259"
    / "chrome-headless-shell-linux64"
    / "chrome-headless-shell"
)
# Kích thước khung hình chuẩn 1440x900 cho video và ảnh chụp khóa luận sắc nét
VIEWPORT_WIDTH = 1440
VIEWPORT_HEIGHT = 900
# Ngưỡng sai lệch PSNR tối đa theo tiêu chí T-INT2 (đơn vị dB)
PSNR_TOL = 0.05
# Ngưỡng sai lệch SSIM tối đa theo tiêu chí T-INT2
SSIM_TOL = 1e-3
# Ngưỡng thời lượng tối đa của video dự phòng (giây, tương đương 3 phút)
MAX_VIDEO_DURATION_SEC = 180.0
# Ba chuỗi báo lỗi tuyệt đối không được xuất hiện trong DOM
FORBIDDEN_DOM_STRINGS: tuple[str, ...] = ("Traceback", "Error", "Exception")
# Cụm cảnh báo bắt buộc ở chế độ Tải .npy
UPLOAD_ANGLE_WARNING = "Sinogram không ghi góc quét"
# Tên các tệp đầu ra cố định cho hạng mục P0-7
VIDEO_WEBM_NAME = "p0-7-demo-defense.webm"
VIDEO_MP4_NAME = "p0-7-demo-defense.mp4"
RECORD_LOG_NAME = "p0-7-record.log"


class _RecorderLogger:
    """
    Bộ ghi log đồng thời ra stdout và bộ nhớ để lưu tệp p0-7-record.log.
    """

    def __init__(self, log_path: Path) -> None:
        # Lưu đường dẫn tệp log đầu ra
        self.log_path = log_path
        # Danh sách các dòng log đã ghi trong phiên
        self.lines: list[str] = []

    def log(self, message: str) -> None:
        # Tạo chuỗi dòng có dấu thời gian ISO cục bộ gọn gàng
        stamp = datetime.now().strftime("%H:%M:%S")
        # Ghép tiền tố giờ vào thông điệp
        line = f"[{stamp}] {message}"
        # Lưu dòng vào bộ đệm
        self.lines.append(line)
        # In ngay ra terminal để dễ theo dõi tiến độ
        print(line, flush=True)

    def save(self) -> None:
        # Đảm bảo thư mục cha tồn tại trước khi ghi tệp
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        # Ghi toàn bộ log bằng UTF-8
        self.log_path.write_text("\n".join(self.lines) + "\n", encoding="utf-8")


def _git_head_short(repo_root: Path) -> str:
    """
    Lấy mã băm commit ngắn hiện tại của kho demo/.
    """
    # Gọi git rev-parse trên kho con demo/
    return subprocess.check_output(
        ["git", "-C", str(repo_root / "demo"), "rev-parse", "--short", "HEAD"],
        # Giải mã stdout thành chuỗi UTF-8
        text=True,
    ).strip()


def _find_chromium_executable() -> str | None:
    """
    Tìm binary chrome-headless-shell đã lưu đệm (ưu tiên bản -1259 rồi mới glob).
    """
    # Kiểm tra đường dẫn cache cố định được chỉ định trước
    if DEFAULT_CACHED_CHROMIUM.is_file():
        # Trả về đường dẫn chuỗi tới binary sẵn có
        return str(DEFAULT_CACHED_CHROMIUM)
    # Đường dẫn thư mục gốc cache của Playwright
    cache_root = Path.home() / ".cache" / "ms-playwright"
    # Nếu thư mục cache không tồn tại thì trả None
    if not cache_root.is_dir():
        # Không tìm thấy binary dự phòng
        return None
    # Tìm các bản chromium_headless_shell khác theo thứ tự mới nhất trước
    candidates = sorted(
        cache_root.glob("chromium_headless_shell-*/chrome-headless-shell-linux64/chrome-headless-shell"),
        # Sắp xếp giảm dần để ưu tiên phiên bản mới hơn
        reverse=True,
    )
    # Duyệt từng ứng viên hợp lệ
    for cand in candidates:
        # Chỉ chọn khi thực sự là tệp tin
        if cand.is_file():
            # Trả về đường dẫn tìm được
            return str(cand)
    # Không tìm thấy bất kỳ binary Chromium dự phòng nào
    return None


def _is_port_free(port: int) -> bool:
    """
    Kiểm tra cổng TCP cục bộ 127.0.0.1:<port> đã trống hay chưa.
    """
    # Mở socket TCP tạm để thử kết nối tới cổng mục tiêu
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        # Đặt timeout ngắn tránh chờ lâu
        sock.settimeout(0.5)
        # connect_ex khác 0 nghĩa là không có dịch vụ đang lắng nghe trên cổng đó
        return sock.connect_ex(("127.0.0.1", port)) != 0


def _wait_health(health_url: str, proc: subprocess.Popen | None, timeout_s: float = 90.0) -> tuple[bool, float]:
    """
    Chờ endpoint /_stcore/health trả về HTTP 200; thoát sớm nếu tiến trình máy chủ chết.
    """
    # Ghi nhận mốc thời gian bắt đầu chờ bằng đồng hồ đơn điệu
    t0 = time.monotonic()
    # Tính thời hạn tối đa
    deadline = t0 + timeout_s
    # Lặp tới khi hết hạn
    while time.monotonic() < deadline:
        # Nếu tự quản lý tiến trình mà tiến trình đã thoát thì báo lỗi ngay
        if proc is not None and proc.poll() is not None:
            # Trả False kèm thời gian đã chờ
            return False, time.monotonic() - t0
        # Thử gửi HTTP GET tới endpoint sức khỏe của Streamlit
        try:
            # Mở kết nối với timeout ngắn
            with urllib.request.urlopen(health_url, timeout=1.5) as resp:
                # Kiểm tra mã phản hồi HTTP 200
                if resp.status == 200:
                    # Máy chủ đã sẵn sàng nhận kết nối
                    return True, time.monotonic() - t0
        except Exception:
            # Bỏ qua lỗi kết nối tạm thời khi máy chủ còn đang khởi động
            pass
        # Nghỉ ngắn trước khi thăm dò lại
        time.sleep(0.25)
    # Hết thời gian chờ mà máy chủ chưa phản hồi HTTP 200
    return False, time.monotonic() - t0


def _stop_process_group(proc: subprocess.Popen) -> None:
    """
    Dừng sạch toàn bộ nhóm tiến trình Streamlit (kể cả tiến trình con).
    """
    # Nếu tiến trình đã tự thoát thì không cần làm gì thêm
    if proc.poll() is not None:
        # Trả về ngay
        return
    # Gửi tín hiệu SIGTERM tới cả nhóm tiến trình
    try:
        # Lấy process group ID từ PID cha và gửi SIGTERM
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
    except ProcessLookupError:
        # Tiến trình đã biến mất trong lúc kiểm tra
        return
    # Chờ tiến trình tắt êm trong tối đa 10 giây
    try:
        # Chờ thoát
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        # Ép dừng bằng SIGKILL nếu vẫn treo
        try:
            # Gửi SIGKILL tới cả nhóm tiến trình
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except ProcessLookupError:
            # Bỏ qua nếu đã thoát
            pass
        # Thu hồi tiến trình con để tránh zombie
        proc.wait(timeout=5)


def _load_ref_metrics(ref_csv_path: Path, angle: int, file_stem: str) -> dict[str, tuple[float, float]]:
    """
    Đọc (PSNR, SSIM) tham chiếu từ demo/config/reference_metrics.csv cho một lát và góc cụ thể.
    """
    # Từ điển ánh xạ tên phương pháp hiển thị UI sang cặp (psnr, ssim)
    out: dict[str, tuple[float, float]] = {}
    # Bảng chuyển khóa nội bộ CSV sang nhãn hiển thị giao diện
    name_map = {
        # Khóa FBP giữ nguyên
        "FBP": "FBP",
        # Khóa LEARN giữ nguyên
        "LEARN": "LEARN",
        # Khóa SOLAR_DualMamba đổi sang nhãn chuẩn SOLAR v2-F
        "SOLAR_DualMamba": "SOLAR v2-F",
    }
    # Mở tệp CSV tham chiếu bằng UTF-8
    with ref_csv_path.open("r", encoding="utf-8") as fh:
        # Lọc bỏ các dòng chú thích đầu tệp bắt đầu bằng '#'
        lines = [ln for ln in fh if not ln.startswith("#")]
    # Duyệt từng dòng theo DictReader
    for row in csv.DictReader(lines):
        # So khớp đúng góc quét và tên lát file_stem
        if int(row["angle"]) == int(angle) and row["file_stem"] == file_stem:
            # Lấy tên phương pháp hiển thị trên giao diện
            disp = name_map.get(row["demo_method"], row["demo_method"])
            # Lưu cặp số thực (PSNR, SSIM)
            out[disp] = (float(row["psnr"]), float(row["ssim"]))
    # Trả về bảng đối chiếu
    return out


def _wait_streamlit_idle(page, timeout_s: float = 90.0) -> None:
    """
    Chờ Streamlit hoàn tất mọi chu kỳ rerun và thanh tiến độ.
    """
    # Nghỉ nhẹ để trạng thái running kịp xuất hiện sau thao tác bấm
    time.sleep(0.3)
    # Đặt mốc thời hạn chờ
    deadline = time.time() + timeout_s
    # Lặp kiểm tra widget trạng thái chạy
    while time.time() < deadline:
        # Đếm số widget running, progress bar và phần tử còn đang mờ do rerun (data-stale)
        running = page.locator('[data-testid="stStatusWidget"]').count()
        progress = page.locator('[data-testid="stProgress"]').count()
        stale = page.locator('[data-stale="true"]').count()
        # Nếu cả ba đều đã hết
        if running == 0 and progress == 0 and stale == 0:
            # Chờ thêm nhịp ngắn đề phòng rerun nối tiếp ngay sau đó
            time.sleep(0.35)
            # Xác nhận vẫn không còn trạng thái chạy hoặc mờ
            if (
                page.locator('[data-testid="stStatusWidget"]').count() == 0
                and page.locator('[data-stale="true"]').count() == 0
            ):
                # Ứng dụng đã ổn định
                return
        # Nghỉ ngắn giữa các lần thăm dò
        time.sleep(0.2)
    # Báo lỗi quá thời gian chờ nếu ứng dụng bị kẹt
    raise TimeoutError(f"Quá thời gian chờ Streamlit ổn định ({timeout_s}s).")


def _assert_no_dom_error(page, step_name: str, logger: _RecorderLogger) -> None:
    """
    Khẳng định toàn bộ văn bản DOM không chứa "Traceback", "Error", hoặc "Exception".
    """
    # Đọc toàn bộ chữ đang hiển thị trong thẻ body
    body_text = page.locator("body").inner_text()
    # Kiểm tra từng chuỗi lỗi bị cấm
    for needle in FORBIDDEN_DOM_STRINGS:
        # Nếu xuất hiện chuỗi lỗi trong giao diện
        if needle in body_text:
            # Ghi log lỗi rõ ràng và ném AssertionError để dừng kịch bản
            logger.log(f"[FAIL] Bước '{step_name}': phát hiện '{needle}' trong nội dung DOM!")
            # Dừng ngay để không quay tiếp bản video lỗi
            raise AssertionError(f"Bước '{step_name}' chứa chuỗi lỗi '{needle}' trong DOM.")
    # Ghi nhận bước kiểm tra sạch lỗi
    logger.log(f"[DOM-OK] {step_name}: 0 Traceback/Error/Exception")


def _capture_full_main_png(page, out_path: Path, logger: _RecorderLogger) -> None:
    """
    Chụp PNG toàn trang rõ nét bao gồm cả sidebar và phần nội dung chính đầy đủ (không bị cắt bởi scroll).
    Lưu ý: thực hiện nhanh việc mở rộng vùng cuộn bằng JS khi chụp rồi khôi phục tức thì.
    """
    # Lưu trạng thái style nội tuyến gốc của các container cuộn Streamlit để khôi phục chính xác
    saved_styles = page.evaluate(
        """() => {
            const selectors = [
                'html',
                'body',
                '[data-testid="stApp"]',
                '[data-testid="stAppViewContainer"]',
                '[data-testid="stMain"]',
                '[data-testid="stMainBlockContainer"]',
                'section.main',
            ];
            const snapshots = [];
            for (const sel of selectors) {
                for (const el of document.querySelectorAll(sel)) {
                    snapshots.push({
                        sel,
                        style: el.getAttribute('style'),
                        scrollTop: el.scrollTop,
                    });
                }
            }
            const main = document.querySelector('[data-testid="stMain"]') || document.querySelector('section.main');
            const targetH = main ? Math.max(main.scrollHeight + 80, document.documentElement.scrollHeight) : document.documentElement.scrollHeight;
            return { snapshots, targetH };
        }"""
    )
    # Tạm thời chuyển vùng cuộn sang overflow visible để full_page=True chụp đủ toàn bộ ảnh và bảng metric
    try:
        # Áp dụng kiểu tạm thời chỉ trong khoảnh khắc chụp ảnh
        page.evaluate(
            """(targetH) => {
                for (const sel of ['[data-testid="stApp"]', '[data-testid="stAppViewContainer"]', '[data-testid="stMain"]', 'section.main']) {
                    const el = document.querySelector(sel);
                    if (el) {
                        el.style.overflow = 'visible';
                        el.style.height = 'auto';
                        el.style.maxHeight = 'none';
                    }
                }
                document.documentElement.style.overflow = 'visible';
                document.body.style.overflow = 'visible';
                const app = document.querySelector('[data-testid="stApp"]');
                if (app) {
                    app.style.minHeight = targetH + 'px';
                }
            }""",
            # Truyền chiều cao tối thiểu cần chụp
            saved_styles["targetH"],
        )
        # Nghỉ cực ngắn để trình duyệt cập nhật layout trước khi chụp
        time.sleep(0.15)
        # Đảm bảo thư mục lưu ảnh tồn tại
        out_path.parent.mkdir(parents=True, exist_ok=True)
        # Chụp ảnh PNG toàn bộ nội dung trang
        page.screenshot(path=str(out_path), full_page=True)
    finally:
        # Khôi phục nguyên vẹn style và vị trí cuộn ban đầu để không ảnh hưởng luồng quay video
        page.evaluate(
            """(snapshots) => {
                const seen = new Map();
                for (const item of snapshots) {
                    const idx = seen.get(item.sel) || 0;
                    seen.set(item.sel, idx + 1);
                    const el = document.querySelectorAll(item.sel)[idx];
                    if (!el) continue;
                    if (item.style === null) {
                        el.removeAttribute('style');
                    } else {
                        el.setAttribute('style', item.style);
                    }
                    el.scrollTop = item.scrollTop;
                }
            }""",
            # Truyền lại bản chụp style ban đầu
            saved_styles["snapshots"],
        )
    # Lấy dung lượng tệp PNG vừa lưu để ghi log xác thực
    size_kb = out_path.stat().st_size / 1024.0
    # Ghi nhận đường dẫn và kích thước ảnh PNG đã chụp
    logger.log(f"[PNG] Saved {out_path.name} ({size_kb:.1f} KiB)")


def _smooth_scroll_main(page, pause_s: float = 0.8) -> None:
    """
    Cuộn mượt vùng nội dung chính xuống dưới rồi quay lại đầu trang để video hiển thị đầy đủ bảng số liệu.
    """
    # Cuộn xuống vị trí giữa/cuối vùng stMain để người xem thấy rõ bản đồ sai số và bảng độ đo
    page.evaluate(
        """() => {
            const main = document.querySelector('[data-testid="stMain"]') || document.querySelector('section.main');
            if (main) {
                main.scrollTo({ top: main.scrollHeight, behavior: 'instant' });
            }
        }"""
    )
    # Dừng nhẹ cho người xem kịp đọc bảng chỉ số
    time.sleep(pause_s)
    # Cuộn trở lại đầu vùng stMain để bước tiếp theo gọn gàng
    page.evaluate(
        """() => {
            const main = document.querySelector('[data-testid="stMain"]') || document.querySelector('section.main');
            if (main) {
                main.scrollTo({ top: 0, behavior: 'instant' });
            }
        }"""
    )
    # Nhịp nghỉ ngắn sau khi cuộn lên
    time.sleep(0.35)


def _select_radio(page, label_text: str) -> None:
    """
    Chọn nút radio trong sidebar theo nhãn hiển thị và chờ ứng dụng ổn định.
    """
    # Lấy vùng sidebar
    sidebar = page.locator('[data-testid="stSidebar"]')
    # Tìm nhãn radio khớp chuỗi và nhấn
    sidebar.locator('[data-testid="stRadio"] label').filter(has_text=label_text).first.click()
    # Chờ Streamlit rerun xong
    _wait_streamlit_idle(page)


def _select_selectbox_by_text(page, label_text: str, option_text: str, last: bool = False) -> str:
    """
    Mở selectbox trong sidebar theo nhãn và chọn mục chứa option_text (hoặc mục cuối nếu last=True).
    """
    # Lấy vùng sidebar
    sidebar = page.locator('[data-testid="stSidebar"]')
    # Định vị selectbox theo văn bản nhãn
    sb = sidebar.locator('[data-testid="stSelectbox"]').filter(has_text=label_text).first
    # Cuộn selectbox vào vùng nhìn để tránh bị che
    sb.scroll_into_view_if_needed()
    # Tìm phần tử nhấn mở danh sách tùy chọn
    trigger = sb.locator('div[data-baseweb="select"], input, [role="combobox"]').first
    # Locator cho các tùy chọn đang mở trên DOM
    opts = page.locator('[role="option"]')
    # Đóng dropdown cũ nếu còn đang mở
    if opts.count() > 0:
        # Nhấn Escape để đóng menu cũ
        page.keyboard.press("Escape")
        # Chờ hiệu ứng đóng
        time.sleep(0.15)
    # Thử nhấn mở tối đa 2 lần phòng trường hợp lag khung hình
    for attempt in range(2):
        # Lần 2 dùng force=True nếu cần
        trigger.click(force=(attempt == 1))
        try:
            # Chờ tùy chọn đầu tiên hiển thị
            opts.first.wait_for(state="visible", timeout=5000)
            # Thoát vòng thử khi mở thành công
            break
        except Exception:
            # Nếu thử đủ 2 lần vẫn lỗi thì ném ngoại lệ
            if attempt == 1:
                raise
            # Nghỉ ngắn rồi thử lại
            time.sleep(0.25)
    # Chọn phần tử cuối cùng nếu yêu cầu last=True, ngược lại lọc theo chữ
    target = opts.last if last else opts.filter(has_text=option_text).first
    # Đọc nhãn chính xác của tùy chọn sẽ chọn
    chosen = target.inner_text().strip()
    # Nhấn chọn tùy chọn
    target.click()
    # Chờ Streamlit cập nhật state
    _wait_streamlit_idle(page)
    # Trả về chuỗi tùy chọn đã chọn
    return chosen


def _ensure_checkbox(page, label_text: str, checked: bool) -> None:
    """
    Bảo đảm checkbox trong sidebar đạt đúng trạng thái checked mong muốn.
    """
    # Lấy vùng sidebar
    sidebar = page.locator('[data-testid="stSidebar"]')
    # Định vị khối checkbox chứa nhãn tương ứng
    cb_wrap = sidebar.locator('[data-testid="stCheckbox"]').filter(has_text=label_text).first
    # Cuộn vào vùng nhìn của sidebar
    cb_wrap.scroll_into_view_if_needed()
    # Lấy phần tử input thực tế để đọc trạng thái
    inp = cb_wrap.locator('input[type="checkbox"]').first
    # Chỉ nhấn khi trạng thái hiện tại khác trạng thái mong muốn
    if inp.is_checked() != checked:
        # Nhấn vào label để đổi trạng thái mượt
        cb_wrap.locator("label").first.click()
        # Chờ Streamlit rerun xong
        _wait_streamlit_idle(page)


def _click_reconstruct(page, step_name: str, logger: _RecorderLogger) -> float:
    """
    Nhấn nút 'Tái tạo', chờ bảng kết quả hiển thị và trả về thời gian thực thi (giây).
    """
    # Lấy vùng sidebar
    sidebar = page.locator('[data-testid="stSidebar"]')
    # Tìm nút bấm 'Tái tạo'
    btn = sidebar.get_by_role("button", name="Tái tạo")
    # Cuộn nút vào vùng nhìn
    btn.scroll_into_view_if_needed()
    # Bắt đầu đo thời gian phản hồi thực
    t0 = time.monotonic()
    # Nhấn nút 'Tái tạo'
    btn.click()
    # Chờ bảng định lượng stDataFrame xuất hiện
    page.locator('[data-testid="stDataFrame"]').first.wait_for(state="visible", timeout=60000)
    # Chờ mọi rerun hoàn tất
    _wait_streamlit_idle(page, timeout_s=60.0)
    # Tính tổng thời gian phản hồi
    elapsed = time.monotonic() - t0
    # Xác nhận không xuất hiện thông báo lỗi nào trong DOM
    _assert_no_dom_error(page, step_name, logger)
    # Trả về thời gian chạy (giây)
    return elapsed


def _read_metrics_dataframe(page) -> list[dict[str, str]]:
    """
    Trích xuất các dòng của bảng định lượng từ [data-testid='stDataFrame'].
    """
    # Lấy khối bảng định lượng đầu tiên
    df_loc = page.locator('[data-testid="stDataFrame"]').first
    # Cuộn bảng vào vùng nhìn
    df_loc.scroll_into_view_if_needed()
    # Nghỉ nhẹ cho canvas bảng vẽ xong
    time.sleep(0.25)

    # Cách 1: Thử tải CSV từ nút hover của thanh công cụ Streamlit DataFrame
    try:
        # Lấy tọa độ khung bảng
        box = df_loc.bounding_box()
        # Di chuột lên góc trên bên phải để hiện thanh công cụ
        if box:
            # Di chuyển chuột vào vùng kích hoạt toolbar
            page.mouse.move(box["x"] + box["width"] - 30, box["y"] + 20)
            # Chờ toolbar hiện ra
            time.sleep(0.35)
        # Tìm nút tải xuống CSV
        dl_btn = df_loc.locator(
            'button[aria-label*="CSV"], button[title*="CSV"], button[data-testid*="download"]'
        ).first
        # Nếu thấy nút thì nhấn và đọc CSV
        if dl_btn.count() > 0 and dl_btn.is_visible():
            # Chờ sự kiện download trong tối đa 5 giây
            with page.expect_download(timeout=5000) as dl_info:
                # Nhấn nút tải CSV
                dl_btn.click()
            # Đọc tệp tạm đã tải
            raw_csv = Path(dl_info.value.path()).read_text(encoding="utf-8-sig")
            # Phân tích thành danh sách từ điển
            rows = list(csv.DictReader(io.StringIO(raw_csv)))
            # Trả về nếu đọc được dữ liệu
            if rows:
                # Trả danh sách dòng metric
                return rows
    except Exception:
        # Chuyển sang cách dự phòng tiếp theo nếu nút tải không khả dụng
        pass

    # Cách 2: Sao chép bảng qua Ctrl+A / Ctrl+C trên Glide Data Grid và đọc clipboard
    try:
        # Lấy tọa độ giữa bảng
        box = df_loc.bounding_box()
        # Nếu lấy được khung
        if box:
            # Nhấn chọn ô giữa bảng để focus
            page.mouse.click(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
            # Chờ focus ổn định
            time.sleep(0.2)
            # Chọn toàn bộ ô
            page.keyboard.press("Control+a")
            # Nghỉ ngắn
            time.sleep(0.15)
            # Sao chép nội dung vào clipboard
            page.keyboard.press("Control+c")
            # Nghỉ ngắn
            time.sleep(0.2)
            # Đọc văn bản tab-separated từ clipboard trình duyệt
            clip = page.evaluate("() => navigator.clipboard.readText()")
            # Thoát vùng chọn để giao diện gọn đẹp
            page.keyboard.press("Escape")
            # Tách dòng nếu có ký tự tab
            if clip and "\t" in clip:
                # Lọc bỏ dòng trống
                lines = [ln for ln in clip.splitlines() if ln.strip()]
                # Kiểm tra có tối thiểu 2 dòng
                if len(lines) >= 2:
                    # Danh sách tên cột chuẩn của LA-CT Viewer
                    headers = ["Phương pháp", "PSNR (dB)", "SSIM", "RMSE", "Thời gian (s)", "Thiết bị"]
                    # Nếu dòng đầu đã chứa tiêu đề
                    if "Phương pháp" in lines[0]:
                        # Phân tích bằng DictReader phân tách bởi tab
                        return list(csv.DictReader(lines, delimiter="\t"))
                    # Nếu dòng đầu là dữ liệu thuần đủ 6 cột
                    if len(lines[0].split("\t")) == len(headers):
                        # Ghép thủ công header chuẩn với từng dòng
                        return [dict(zip(headers, ln.split("\t"))) for ln in lines]
    except Exception:
        # Nếu thất bại sẽ báo lỗi bên dưới
        pass

    # Ném ngoại lệ nếu cả hai cách trích xuất đều thất bại
    raise RuntimeError("Không thể trích xuất dữ liệu bảng metric từ [data-testid='stDataFrame'].")


def _select_h264_encoder(ffmpeg_bin: str, logger: _RecorderLogger) -> str:
    """
    Chọn bộ mã hóa H.264 khả dụng trên máy (ưu tiên libx264, dự phòng libopenh264 cho Fedora ffmpeg-free).
    """
    # Truy vấn danh sách encoder mà ffmpeg hỗ trợ
    proc = subprocess.run([ffmpeg_bin, "-encoders"], capture_output=True, text=True)
    # Gộp stdout và stderr để dò tên encoder an toàn
    listing = (proc.stdout or "") + "\n" + (proc.stderr or "")
    # Duyệt theo thứ tự ưu tiên chuẩn H.264
    for enc in ("libx264", "libopenh264"):
        # Kiểm tra encoder có mặt trong danh sách hỗ trợ
        if enc in listing:
            # Ghi log encoder đã chọn
            logger.log(f"[FFMPEG] Chọn bộ mã hóa H.264: {enc}")
            # Trả về tên encoder
            return enc
    # Báo lỗi rõ ràng nếu ffmpeg không có cả hai encoder H.264
    raise RuntimeError(f"Không tìm thấy bộ mã hóa H.264 (libx264/libopenh264) trong {ffmpeg_bin}.")


def _convert_webm_to_mp4(webm_path: Path, mp4_path: Path, ffmpeg_bin: str, logger: _RecorderLogger) -> None:
    """
    Chuyển đổi tệp video .webm sang .mp4 tương thích rộng rãi (H.264, yuv420p, +faststart).
    """
    # Tự chọn bộ mã hóa H.264 khả dụng (libx264 hoặc libopenh264)
    encoder = _select_h264_encoder(ffmpeg_bin, logger)
    # Lệnh ffmpeg chuẩn theo yêu cầu P0-7
    cmd = [
        # Nhị phân ffmpeg
        ffmpeg_bin,
        # Tự ghi đè nếu tệp mp4 cũ tồn tại
        "-y",
        # Tệp video nguồn webm
        "-i",
        str(webm_path),
        # Codec video H.264 phổ biến trên máy chiếu và trình phát offline
        "-c:v",
        encoder,
        # Định dạng điểm ảnh yuv420p để tương thích VLC/Windows/macOS
        "-pix_fmt",
        "yuv420p",
    ]
    # Với libopenh264 đặt bitrate ổn định để chữ số giao diện sắc nét
    if encoder == "libopenh264":
        # Đặt bitrate 2.5 Mbps giúp hình ảnh CT và bảng số liệu rõ nét
        cmd.extend(["-b:v", "2500k"])
    # Hoàn thiện các cờ MP4 và đường dẫn tệp đầu ra
    cmd.extend([
        # Đưa moov atom lên đầu tệp để phát nhanh
        "-movflags",
        "+faststart",
        # Đường dẫn tệp mp4 đầu ra
        str(mp4_path),
    ])
    # Ghi log lệnh chuyển đổi
    logger.log(f"[FFMPEG] Chạy: {' '.join(cmd)}")
    # Thực thi ffmpeg và bắt output
    proc = subprocess.run(cmd, capture_output=True, text=True)
    # Kiểm tra mã thoát ffmpeg
    if proc.returncode != 0:
        # Ghi log lỗi stderr nếu chuyển đổi thất bại
        logger.log(f"[FAIL] ffmpeg thất bại (rc={proc.returncode}):\n{proc.stderr}")
        # Ném ngoại lệ để báo dừng rõ ràng
        raise RuntimeError(f"Chuyển đổi ffmpeg thất bại với mã {proc.returncode}")
    # Ghi nhận dung lượng tệp MP4 mới tạo
    size_mb = mp4_path.stat().st_size / (1024.0 * 1024.0)
    # In thông báo hoàn tất chuyển đổi
    logger.log(f"[FFMPEG] Đã tạo {mp4_path.name} ({size_mb:.2f} MiB)")


def _probe_video(video_path: Path, ffprobe_bin: str, logger: _RecorderLogger) -> float:
    """
    Kiểm tra thông số thời lượng, độ phân giải, codec và dung lượng tệp video bằng ffprobe.
    """
    # Dựng lệnh ffprobe xuất JSON súc tích của định dạng và luồng video
    cmd = [
        # Nhị phân ffprobe
        ffprobe_bin,
        # Ẩn banner bản quyền dài dòng
        "-v",
        "error",
        # Chỉ lấy luồng video đầu tiên
        "-select_streams",
        "v:0",
        # Các trường thông tin cần in ra
        "-show_entries",
        "stream=codec_name,pix_fmt,width,height:format=duration,size",
        # Định dạng key=value dễ đọc trong log
        "-of",
        "default=noprint_wrappers=1",
        # Đường dẫn tệp video cần kiểm tra
        str(video_path),
    ]
    # Chạy lệnh ffprobe
    proc = subprocess.run(cmd, capture_output=True, text=True)
    # Nếu ffprobe lỗi thì báo ngay
    if proc.returncode != 0:
        # Ghi nhận lỗi stderr
        logger.log(f"[FAIL] ffprobe lỗi trên {video_path.name}: {proc.stderr.strip()}")
        # Ném ngoại lệ
        raise RuntimeError(f"ffprobe thất bại cho {video_path}")
    # Ghi toàn bộ thông số gốc vào log
    logger.log(f"[FFPROBE] {video_path.name}:\n{proc.stdout.strip()}")
    # Tách giá trị duration để kiểm tra ngưỡng <= 180s
    duration_s = 0.0
    # Duyệt từng dòng key=value
    for line in proc.stdout.splitlines():
        # Chỉ phân tích dòng duration
        if line.startswith("duration="):
            # Chuyển sang số thực (trường hợp WebM thiếu header sẽ rơi về 0.0)
            raw_val = line.split("=", 1)[1].strip()
            # Kiểm tra tránh chuỗi "N/A"
            if raw_val and raw_val != "N/A":
                # Lưu thời lượng (giây)
                duration_s = float(raw_val)
    # Trả về thời lượng đo được
    return duration_s


def parse_args() -> argparse.Namespace:
    """
    Phân tích các tham số dòng lệnh cho script record_demo.py.
    """
    # Tạo trình phân tích tham số dòng lệnh
    parser = argparse.ArgumentParser(
        description="Quay video dự phòng và chụp 6 PNG kịch bản T-E2E1 cho LA-CT Viewer (P0-7)."
    )
    # Thư mục lưu video, ảnh PNG và log
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Thư mục lưu p0-7-*.png, p0-7-demo-defense.{webm,mp4} và p0-7-record.log.",
    )
    # Địa chỉ URL của ứng dụng Streamlit
    parser.add_argument(
        "--url",
        type=str,
        default="http://127.0.0.1:8501",
        help="Địa chỉ URL cục bộ của ứng dụng LA-CT Viewer.",
    )
    # Cổng TCP dùng khi script tự khởi chạy run_demo.sh
    parser.add_argument(
        "--port",
        type=int,
        default=8501,
        help="Cổng TCP cục bộ của ứng dụng (mặc định 8501).",
    )
    # Tùy chọn kết nối tới máy chủ đang chạy sẵn thay vì tự bật/tắt run_demo.sh
    parser.add_argument(
        "--no-start-server",
        action="store_true",
        help="Không tự khởi chạy/dừng demo/run_demo.sh; kết nối tới --url có sẵn.",
    )
    # Đường dẫn ffmpeg tùy biến nếu cần
    parser.add_argument(
        "--ffmpeg",
        type=str,
        default=DEFAULT_FFMPEG,
        help="Đường dẫn tới nhị phân ffmpeg (mặc định /usr/bin/ffmpeg).",
    )
    # Đường dẫn ffprobe tùy biến nếu cần
    parser.add_argument(
        "--ffprobe",
        type=str,
        default=DEFAULT_FFPROBE,
        help="Đường dẫn tới nhị phân ffprobe (mặc định /usr/bin/ffprobe).",
    )
    # Trả về đối tượng tham số đã phân tích
    return parser.parse_args()


def main() -> int:
    """
    Hàm điều phối chính thực hiện khởi chạy, quay video, chụp 6 PNG, chuyển đổi MP4 và dọn dẹp.
    """
    # Đọc tham số dòng lệnh
    args = parse_args()
    # Chuẩn hóa đường dẫn thư mục lưu kết quả
    out_dir = args.out_dir.resolve()
    # Tạo thư mục đầu ra nếu chưa tồn tại
    out_dir.mkdir(parents=True, exist_ok=True)
    # Tạo thư mục tạm chứa tệp video thô của Playwright
    raw_video_dir = out_dir / "_tmp_record_video"
    # Dọn thư mục tạm cũ nếu còn sót lại từ lần chạy trước
    if raw_video_dir.exists():
        # Xóa sạch thư mục tạm cũ
        shutil.rmtree(raw_video_dir)
    # Tạo mới thư mục tạm trống
    raw_video_dir.mkdir(parents=True, exist_ok=True)

    # Khởi tạo bộ ghi log tại eng/artifacts/p0-7-record.log
    logger = _RecorderLogger(out_dir / RECORD_LOG_NAME)
    # Lấy commit hiện tại của kho demo/
    commit = _git_head_short(DEFAULT_REPO_ROOT)
    # Ghi dòng tiêu đề phiên quay video
    logger.log(
        f"=== P0-7 RECORD DEMO | DATE={datetime.now().astimezone().isoformat()} | "
        f"HOST={platform.node()} | DEMO_COMMIT={commit} | VIEWPORT={VIEWPORT_WIDTH}x{VIEWPORT_HEIGHT} ==="
    )

    # Biến giữ tiến trình máy chủ nếu script tự khởi chạy
    proc: subprocess.Popen | None = None
    # Biến giữ tệp log máy chủ Streamlit tạm
    server_log_fh = None
    # Đường dẫn tệp video tạm do Playwright trả về
    recorded_tmp_path: Path | None = None
    # Cờ đánh dấu tổng thể thành công
    overall_ok = False
    # Đường dẫn URL kiểm tra sức khỏe ứng dụng
    health_url = f"{args.url.rstrip('/')}/_stcore/health"

    # Khối try/finally bảo đảm luôn dừng máy chủ và dọn thư mục tạm sạch sẽ
    try:
        # Nếu script chịu trách nhiệm tự khởi chạy và dừng demo/run_demo.sh
        if not args.no_start_server:
            # Kiểm tra cổng đích phải đang trống trước khi khởi chạy
            if not _is_port_free(args.port):
                # Báo lỗi rõ ràng nếu cổng đang bị tiến trình khác chiếm
                raise RuntimeError(f"Cổng {args.port} đang bị chiếm trước khi bắt đầu quay P0-7.")
            # Chuẩn bị biến môi trường chạy headless không tự mở trình duyệt người dùng
            env = os.environ.copy()
            # Ép chế độ headless cho Streamlit
            env["STREAMLIT_SERVER_HEADLESS"] = "true"
            # Truyền đúng cổng cần lắng nghe
            env["DEMO_PORT"] = str(args.port)
            # Mở tệp log riêng cho tiến trình máy chủ run_demo.sh
            server_log_path = out_dir / "p0-7-server.log"
            # Ghi log máy chủ theo UTF-8
            server_log_fh = server_log_path.open("w", encoding="utf-8")
            # Ghi nhận lệnh khởi chạy
            logger.log(f"[SERVER] Khởi chạy: STREAMLIT_SERVER_HEADLESS=true DEMO_PORT={args.port} bash demo/run_demo.sh")
            # Bật tiến trình run_demo.sh trong phiên riêng để có thể tắt gọn cả cây tiến trình
            proc = subprocess.Popen(
                # Gọi qua bash để không phụ thuộc bit thực thi filemode
                ["bash", str(DEFAULT_RUN_DEMO_SH)],
                # Thư mục làm việc là gốc repo cha
                cwd=str(DEFAULT_REPO_ROOT),
                # Truyền biến môi trường đã cập nhật
                env=env,
                # Chuyển stdout và stderr vào tệp log máy chủ
                stdout=server_log_fh,
                stderr=subprocess.STDOUT,
                # Tạo nhóm tiến trình mới
                start_new_session=True,
            )
            # Chờ /_stcore/health trả về HTTP 200
            healthy, health_s = _wait_health(health_url, proc, timeout_s=90.0)
            # Ghi kết quả thăm dò sức khỏe
            logger.log(f"[HEALTH] ok={healthy} | elapsed={health_s:.2f}s")
            # Dừng nếu máy chủ không lên kịp
            if not healthy:
                # Ném lỗi rõ ràng kèm đường dẫn log máy chủ
                raise RuntimeError(f"Máy chủ không đạt HTTP 200 sau {health_s:.2f}s (xem {server_log_path}).")
        else:
            # Chế độ kết nối vào máy chủ đã bật sẵn
            healthy, health_s = _wait_health(health_url, None, timeout_s=30.0)
            # Ghi nhận kết quả thăm dò
            logger.log(f"[HEALTH-EXISTING] ok={healthy} | elapsed={health_s:.2f}s")
            # Báo lỗi nếu không truy cập được máy chủ có sẵn
            if not healthy:
                # Ném ngoại lệ
                raise RuntimeError(f"Không kết nối được tới máy chủ tại {args.url}.")

        # Đọc bảng chỉ số chuẩn cho góc 90°, lát L058 00000022
        ref_90_l058_22 = _load_ref_metrics(DEFAULT_REF_CSV, 90, "L058_FD_3_1.CT.00000022")
        # Ghi log số tham chiếu dùng để đối chiếu
        logger.log(f"[REF] 90° L058_00000022 = {ref_90_l058_22}")
        # Tìm binary Chromium cache dự phòng
        fallback_exe = _find_chromium_executable()

        # Bắt đầu phiên Playwright Chromium có quay video
        with sync_playwright() as p:
            # Thử khởi chạy Chromium mặc định trước, rơi về binary cache nếu thiếu
            try:
                # Mở Chromium headless
                browser = p.chromium.launch(headless=True)
            except Exception as launch_err:
                # Nếu không có bản cache dự phòng thì báo lỗi gốc
                if not fallback_exe:
                    # Ném lại lỗi ban đầu
                    raise
                # Ghi nhận việc dùng binary cache sẵn có
                logger.log(f"[BROWSER] Dùng binary Chromium cache: {fallback_exe} ({str(launch_err).splitlines()[0]})")
                # Mở Chromium bằng đường dẫn dự phòng
                browser = p.chromium.launch(headless=True, executable_path=fallback_exe)

            # Tạo ngữ cảnh trình duyệt có quay video và độ phân giải 1440x900
            ctx = browser.new_context(
                # Viewport cố định sắc nét cho khóa luận
                viewport={"width": VIEWPORT_WIDTH, "height": VIEWPORT_HEIGHT},
                # Ghi video trực tiếp vào thư mục tạm
                record_video_dir=str(raw_video_dir),
                # Khớp đúng kích thước video 1440x900
                record_video_size={"width": VIEWPORT_WIDTH, "height": VIEWPORT_HEIGHT},
                # Cho phép đọc clipboard để trích bảng stDataFrame
                permissions=["clipboard-read", "clipboard-write"],
                # Cho phép tải CSV từ thanh công cụ DataFrame
                accept_downloads=True,
            )
            # Đánh dấu mốc thời gian bắt đầu quay video
            t_video_start = time.monotonic()
            # Mở trang mới bắt đầu ghi hình
            page = ctx.new_page()

            try:
                # --- Bước 1: Mở trang, chờ nạp trước 4 mô hình, chụp ảnh (a) ---
                page.goto(args.url, wait_until="domcontentloaded", timeout=30000)
                # Lấy vùng sidebar để chờ thông báo preload
                sidebar = page.locator('[data-testid="stSidebar"]')
                # Chờ sidebar xuất hiện
                sidebar.wait_for(state="visible", timeout=30000)
                # Chờ tự động nạp trước 4 mô hình trên GPU hoàn tất
                sidebar.get_by_text("Đã nạp trước 4 mô hình").wait_for(state="visible", timeout=90000)
                # Chờ mọi thao tác giao diện ổn định
                _wait_streamlit_idle(page, timeout_s=30.0)
                # Dừng nhẹ để người xem quan sát trạng thái sẵn sàng
                time.sleep(1.5)
                # Kiểm tra DOM không chứa lỗi
                _assert_no_dom_error(page, "step1_initial_ready", logger)
                # Chụp ảnh (a): màn hình ban đầu sau khi đã nạp trước 4 mô hình
                _capture_full_main_png(page, out_dir / "p0-7-a-initial.png", logger)

                # --- Bước 2: 90°, L058, lát 00000022, GPU, đủ 3 phương pháp, chụp ảnh (b) ---
                _select_radio(page, "90°")
                # Đảm bảo nguồn dữ liệu là Lát mẫu
                _select_radio(page, "Lát mẫu")
                # Chọn bệnh nhân L058
                _select_selectbox_by_text(page, "Bệnh nhân", "L058")
                # Chọn lát đầu chỉ số 22 (L058_FD_3_1.CT.00000022)
                chosen_b = _select_selectbox_by_text(page, "Lát cắt", "chỉ số 22")
                # Bật đủ 3 phương pháp FBP, LEARN, SOLAR v2-F
                _ensure_checkbox(page, "FBP", True)
                _ensure_checkbox(page, "LEARN", True)
                _ensure_checkbox(page, "SOLAR v2-F", True)
                # Đảm bảo thiết bị là auto (GPU)
                _select_radio(page, "auto")
                # Chờ nhẹ trước khi nhấn tái tạo để thao tác rõ trên video
                time.sleep(0.5)
                # Nhấn Tái tạo và đo thời gian
                dt_b = _click_reconstruct(page, "step2_90_L058_00000022", logger)
                # Đọc toàn bộ dòng bảng chỉ số
                rows_b = _read_metrics_dataframe(page)
                # Ghi nhận số liệu đo được ở bước 2
                logger.log(f"[STEP2] slice='{chosen_b}' elapsed={dt_b:.2f}s rows={rows_b}")
                # Kiểm tra đủ 3 phương pháp
                assert len(rows_b) == 3, f"Bước 2: kỳ vọng 3 dòng, nhận {len(rows_b)}"
                # Đối chiếu ngưỡng T-INT2 cho LEARN và SOLAR v2-F
                by_method_b = {r["Phương pháp"].strip(): r for r in rows_b}
                # Duyệt hai phương pháp học sâu
                for m_disp in ("LEARN", "SOLAR v2-F"):
                    # Đọc PSNR và SSIM trên UI
                    ui_psnr = float(by_method_b[m_disp]["PSNR (dB)"])
                    ui_ssim = float(by_method_b[m_disp]["SSIM"])
                    # Lấy số chuẩn đối chiếu
                    ref_psnr, ref_ssim = ref_90_l058_22[m_disp]
                    # Tính sai lệch tuyệt đối
                    d_psnr = abs(ui_psnr - ref_psnr)
                    d_ssim = abs(ui_ssim - ref_ssim)
                    # Ghi log kết quả so khớp
                    logger.log(
                        f"  [CHECK {m_disp}] UI=({ui_psnr:.2f}, {ui_ssim:.4f}) vs REF=({ref_psnr:.4f}, {ref_ssim:.4f}) "
                        f"| |dPSNR|={d_psnr:.4f} | |dSSIM|={d_ssim:.4f}"
                    )
                    # Kiểm tra không vượt ngưỡng T-INT2
                    assert d_psnr <= PSNR_TOL and d_ssim <= SSIM_TOL, f"{m_disp} lệch ngưỡng T-INT2!"
                # Chụp ảnh (b): toàn bộ kết quả 90° L058 00000022 kèm bảng độ đo
                _capture_full_main_png(page, out_dir / "p0-7-b-90-l058-00000022.png", logger)
                # Cuộn mượt xuống để người xem video thấy đủ ảnh, sai số và bảng độ đo
                _smooth_scroll_main(page, pause_s=1.4)

                # --- Bước 3: 120°, cùng lát L058 00000022, GPU, đủ 3 phương pháp, chụp ảnh (c) ---
                _select_radio(page, "120°")
                # Đảm bảo vẫn chọn đúng L058 và lát chỉ số 22 sau khi đổi góc
                _select_selectbox_by_text(page, "Bệnh nhân", "L058")
                # Chọn lát 00000022
                chosen_c = _select_selectbox_by_text(page, "Lát cắt", "chỉ số 22")
                # Nhấn Tái tạo ở góc 120°
                dt_c = _click_reconstruct(page, "step3_120_L058_00000022", logger)
                # Đọc bảng độ đo
                rows_c = _read_metrics_dataframe(page)
                # Ghi log bước 3
                logger.log(f"[STEP3] slice='{chosen_c}' elapsed={dt_c:.2f}s rows={rows_c}")
                # Xác nhận đủ 3 dòng phương pháp
                assert len(rows_c) == 3, f"Bước 3: kỳ vọng 3 dòng, nhận {len(rows_c)}"
                # Chụp ảnh (c): 120° cùng lát L058 00000022 kèm bảng độ đo
                _capture_full_main_png(page, out_dir / "p0-7-c-120-l058-00000022.png", logger)
                # Cuộn mượt để video hiển thị đầy đủ
                _smooth_scroll_main(page, pause_s=1.4)

                # --- Bước 4: Đổi bệnh nhân L094, lát cuối, 120°, chụp ảnh (d) ---
                _select_selectbox_by_text(page, "Bệnh nhân", "L094")
                # Chọn lát cuối cùng của bệnh nhân L094
                chosen_d = _select_selectbox_by_text(page, "Lát cắt", "", last=True)
                # Nhấn Tái tạo cho bệnh nhân mới
                dt_d = _click_reconstruct(page, "step4_L094_last_120", logger)
                # Đọc bảng độ đo
                rows_d = _read_metrics_dataframe(page)
                # Ghi log bước 4
                logger.log(f"[STEP4] patient=L094 slice='{chosen_d}' elapsed={dt_d:.2f}s rows={rows_d}")
                # Xác nhận đủ 3 dòng phương pháp
                assert len(rows_d) == 3, f"Bước 4: kỳ vọng 3 dòng, nhận {len(rows_d)}"
                # Chụp ảnh (d): sau khi đổi sang bệnh nhân L094 lát cuối
                _capture_full_main_png(page, out_dir / "p0-7-d-patient-switch.png", logger)
                # Dừng nhẹ trên video
                _smooth_scroll_main(page, pause_s=1.0)

                # --- Bước 5: Bật ROI và đổi tọa độ (96, 128), chụp ảnh (e) ---
                _ensure_checkbox(page, "Phóng to ROI", True)
                # Lấy ô nhập Tọa độ x của ROI
                roi_x_inp = sidebar.locator('[data-testid="stNumberInput"]').filter(has_text="Tọa độ x").locator("input").first
                # Lấy ô nhập Tọa độ y của ROI
                roi_y_inp = sidebar.locator('[data-testid="stNumberInput"]').filter(has_text="Tọa độ y").locator("input").first
                # Cập nhật tọa độ x = 96
                roi_x_inp.fill("96")
                roi_x_inp.press("Enter")
                # Chờ giao diện cập nhật ảnh ROI
                _wait_streamlit_idle(page)
                # Cập nhật tọa độ y = 128 (vùng có chi tiết giải phẫu sắc nét trên lát L094)
                roi_y_inp.fill("128")
                roi_y_inp.press("Enter")
                # Chờ giao diện cập nhật ảnh ROI hoàn tất và hết mờ rerun
                _wait_streamlit_idle(page)
                time.sleep(0.6)
                # Kiểm tra DOM không lỗi
                _assert_no_dom_error(page, "step5_roi_zoom", logger)
                # Xác nhận tiêu đề vùng ROI đã cập nhật tọa độ mới
                assert "Phóng to ROI (x=96:" in page.locator("body").inner_text(), "Chưa thấy tiêu đề ROI x=96!"
                # Ghi log bước 5
                logger.log("[STEP5] Đã bật ROI và cập nhật tọa độ (x=96, y=128)")
                # Chụp ảnh (e): phóng to ROI với tọa độ mới
                _capture_full_main_png(page, out_dir / "p0-7-e-roi.png", logger)
                # Cuộn mượt để video hiện rõ dãy ảnh ROI
                _smooth_scroll_main(page, pause_s=1.2)

                # --- Bước 6 (đủ kịch bản T-E2E1): Đổi L107, bấm ▶ hai lần, Tái tạo ---
                _select_selectbox_by_text(page, "Bệnh nhân", "L107")
                # Bấm nút 'Sau ▶' hai lần liên tiếp
                for idx in range(2):
                    # Nhấn nút tiến lát
                    sidebar.get_by_role("button", name="Sau ▶").click()
                    # Chờ cập nhật state
                    _wait_streamlit_idle(page)
                    # Kiểm tra không phát sinh lỗi sau mỗi lần bấm
                    _assert_no_dom_error(page, f"step6_L107_next_{idx + 1}", logger)
                # Nhấn Tái tạo trên bệnh nhân L107
                dt_f6 = _click_reconstruct(page, "step6_L107_recon", logger)
                # Đọc bảng kiểm chứng
                rows_f6 = _read_metrics_dataframe(page)
                # Ghi log bước 6
                logger.log(f"[STEP6] patient=L107 + ▶x2 elapsed={dt_f6:.2f}s rows={len(rows_f6)}")
                # Xác nhận đủ 3 dòng phương pháp
                assert len(rows_f6) == 3, f"Bước 6: kỳ vọng 3 dòng, nhận {len(rows_f6)}"
                # Nhịp dừng ngắn trên video
                time.sleep(0.8)

                # --- Bước 7: Chế độ Tải .npy với L058_00000022_120.npy, chụp ảnh (f) ---
                _select_radio(page, "Tải .npy")
                # Tải tệp sinogram mẫu 120° vào input file của Streamlit
                sidebar.locator('input[type="file"]').first.set_input_files(str(DEFAULT_UPLOAD_120))
                # Chờ Streamlit xác thực tệp vừa tải
                _wait_streamlit_idle(page)
                # Nhấn Tái tạo trong chế độ Tải .npy
                dt_f = _click_reconstruct(page, "step7_upload_npy_120", logger)
                # Đọc bảng độ đo
                rows_f = _read_metrics_dataframe(page)
                # Đọc nội dung hiển thị để xác minh cảnh báo góc và không có cột "Gốc"
                main_text = page.locator('[data-testid="stMain"]').inner_text()
                # Kiểm tra bắt buộc có cảnh báo góc quét
                assert UPLOAD_ANGLE_WARNING in main_text, "Thiếu cảnh báo góc quét ở chế độ Tải .npy!"
                # Kiểm tra không có ảnh Ground Truth "Gốc" trong vùng kết quả tải lên
                assert "\nGốc\n" not in f"\n{main_text}\n", "Chế độ Tải .npy không được hiển thị cột 'Gốc'!"
                # Kiểm tra 3 dòng phương pháp và PSNR đều là dấu '—'
                assert len(rows_f) == 3, f"Bước 7: kỳ vọng 3 dòng, nhận {len(rows_f)}"
                assert all(r["PSNR (dB)"].strip() == "—" for r in rows_f), f"PSNR tải lên phải là '—': {rows_f}"
                # Ghi log bước 7
                logger.log(f"[STEP7] Upload .npy OK elapsed={dt_f:.2f}s warning=OK no_gt=OK rows={rows_f}")
                # Chụp ảnh (f): chế độ Tải .npy sau khi tái tạo
                _capture_full_main_png(page, out_dir / "p0-7-f-upload-npy.png", logger)
                # Cuộn mượt để video hiển thị đầy đủ bảng kết quả tải lên
                _smooth_scroll_main(page, pause_s=1.4)

                # --- Bước 8 (kết thúc T-E2E1): Quay về Lát mẫu và Tái tạo ---
                _select_radio(page, "Lát mẫu")
                # Nhấn Tái tạo để khép lại kịch bản T-E2E1 trọn vẹn
                dt_s8 = _click_reconstruct(page, "step8_back_to_sample", logger)
                # Đọc bảng độ đo kiểm chứng
                rows_s8 = _read_metrics_dataframe(page)
                # Xác nhận 3 dòng và PSNR là số thực
                assert len(rows_s8) == 3, f"Bước 8: kỳ vọng 3 dòng, nhận {len(rows_s8)}"
                for row in rows_s8:
                    # Ép kiểu float xác nhận không phải '—'
                    _ = float(row["PSNR (dB)"])
                # Ghi log bước 8
                logger.log(f"[STEP8] Back to Lát mẫu OK elapsed={dt_s8:.2f}s rows={len(rows_s8)}")
                # Nghỉ kết thúc video êm đẹp
                time.sleep(1.0)

                # Lấy đối tượng video trước khi đóng context
                video_obj = page.video
                # Ghi nhận thời lượng tường thực tế của phiên quay
                wall_video_s = time.monotonic() - t_video_start
                # Ghi log thời lượng quay ước lượng
                logger.log(f"[VIDEO] Wall recording time={wall_video_s:.2f}s")
            finally:
                # Đóng context để Playwright xả toàn bộ khung hình xuống đĩa
                ctx.close()
                # Lấy đường dẫn tệp video tạm sau khi context đã đóng
                if "video_obj" in locals() and video_obj is not None:
                    # Lưu đường dẫn tệp .webm thô
                    recorded_tmp_path = Path(video_obj.path())
                # Đóng trình duyệt Chromium
                browser.close()

        # Kiểm tra tệp video .webm thô đã được sinh thành công
        if recorded_tmp_path is None or not recorded_tmp_path.is_file():
            # Ném lỗi nếu không có tệp video nào được ghi
            raise RuntimeError("Playwright không tạo ra tệp video .webm.")

        # Di chuyển tệp .webm sang tên đích chuẩn p0-7-demo-defense.webm
        webm_dest = out_dir / VIDEO_WEBM_NAME
        # Xóa tệp cũ nếu tồn tại
        if webm_dest.exists():
            # Gỡ bỏ tệp cũ
            webm_dest.unlink()
        # Chuyển tệp video sang vị trí đầu ra cuối cùng
        shutil.move(str(recorded_tmp_path), str(webm_dest))
        # Ghi log thông tin tệp WebM
        logger.log(f"[WEBM] Saved {webm_dest} ({webm_dest.stat().st_size / (1024.0 * 1024.0):.2f} MiB)")

        # Chuyển đổi WebM sang MP4 chuẩn phát offline trên máy chiếu hội đồng
        mp4_dest = out_dir / VIDEO_MP4_NAME
        # Gọi ffmpeg chuyển mã
        _convert_webm_to_mp4(webm_dest, mp4_dest, args.ffmpeg, logger)

        # Kiểm định cả hai tệp video bằng ffprobe
        _probe_video(webm_dest, args.ffprobe, logger)
        # Lấy thời lượng chuẩn từ tệp MP4
        mp4_duration = _probe_video(mp4_dest, args.ffprobe, logger)
        # Xác nhận thời lượng không vượt quá 3 phút (180s)
        assert 0.0 < mp4_duration <= MAX_VIDEO_DURATION_SEC, (
            f"Thời lượng video MP4 không hợp lệ: {mp4_duration:.2f}s (yêu cầu <= {MAX_VIDEO_DURATION_SEC:.0f}s)."
        )
        # Ghi nhận đạt tiêu chí thời lượng
        logger.log(f"[CHECK-VIDEO] MP4 duration={mp4_duration:.2f}s <= {MAX_VIDEO_DURATION_SEC:.0f}s -> PASS")

        # Xác minh đủ 6 tệp PNG không rỗng
        expected_pngs = (
            "p0-7-a-initial.png",
            "p0-7-b-90-l058-00000022.png",
            "p0-7-c-120-l058-00000022.png",
            "p0-7-d-patient-switch.png",
            "p0-7-e-roi.png",
            "p0-7-f-upload-npy.png",
        )
        # Duyệt kiểm từng tệp PNG bắt buộc
        for png_name in expected_pngs:
            # Đường dẫn đầy đủ của ảnh
            png_path = out_dir / png_name
            # Xác nhận ảnh tồn tại và dung lượng > 0
            assert png_path.is_file() and png_path.stat().st_size > 0, f"Thiếu hoặc rỗng ảnh {png_path}"
        # Ghi log xác nhận đủ 6 ảnh
        logger.log("[CHECK-PNG] 6/6 PNG files exist and non-empty -> PASS")
        # Đánh dấu hoàn tất thành công
        overall_ok = True
        # Trả về mã thoát thành công 0
        return 0
    finally:
        # Dừng sạch máy chủ Streamlit nếu script đã tự khởi chạy
        if proc is not None:
            # Ghi log dừng máy chủ
            logger.log("[SERVER] Đang dừng sạch máy chủ run_demo.sh...")
            # Gửi tín hiệu tắt toàn nhóm tiến trình
            _stop_process_group(proc)
            # Chờ cực ngắn cho kernel thu hồi cổng
            time.sleep(0.5)
            # Kiểm tra lại cổng đã thực sự được giải phóng
            port_free = _is_port_free(args.port)
            # Ghi log trạng thái cổng sau khi dừng
            logger.log(f"[SERVER] Cổng {args.port} trống sau khi dừng: {port_free}")
        # Đóng tệp log máy chủ nếu đang mở
        if server_log_fh is not None:
            # Đóng file descriptor sạch sẽ
            server_log_fh.close()
        # Dọn thư mục tạm chứa video thô
        if raw_video_dir.exists():
            # Xóa thư mục tạm
            shutil.rmtree(raw_video_dir, ignore_errors=True)
        # Ghi kết luận tổng thể
        logger.log(f"P0-7_STATUS={'PASS' if overall_ok else 'FAIL'}")
        # Lưu toàn bộ log ra tệp p0-7-record.log
        logger.save()


# Chỉ chạy main() khi gọi trực tiếp bằng Python CLI
if __name__ == "__main__":
    # Trả mã thoát từ hàm main()
    sys.exit(main())
