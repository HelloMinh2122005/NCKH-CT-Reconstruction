#!/usr/bin/env bash
# Script khởi chạy LA-CT Viewer bằng một lệnh duy nhất cho buổi bảo vệ KLTN.
# Tự động chuyển về thư mục repo cha, kích hoạt demo/.venv, chạy preflight --defense,
# và mở Streamlit chỉ lắng nghe trên 127.0.0.1 với cờ cấu hình dòng lệnh (không dùng .streamlit/config.toml).

# Dừng ngay nếu bất kỳ lệnh nào lỗi hoặc dùng biến chưa khai báo
set -euo pipefail

# Xác định đường dẫn thư mục chứa script này (tuyệt đối, không phụ thuộc thư mục đang đứng)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# Thư mục gốc của repo cha chứa cả baselines/, data/ và demo/
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

# Chuyển về thư mục gốc repo cha để PYTHONPATH=. hoạt động đúng từ mọi vị trí gọi
cd "${REPO_ROOT}"

# Đường dẫn tệp kích hoạt môi trường ảo demo/.venv
VENV_ACTIVATE="${REPO_ROOT}/demo/.venv/bin/activate"
# Kiểm tra môi trường ảo demo/.venv có tồn tại trước khi kích hoạt
if [[ ! -f "${VENV_ACTIVATE}" ]]; then
    # Thông báo lỗi tiếng Việt rõ ràng hướng dẫn cách khắc phục
    echo "[LỖI] Không tìm thấy môi trường ảo tại ${VENV_ACTIVATE}." >&2
    echo "       Vui lòng xem hướng dẫn tạo demo/.venv trong demo/HUONG_DAN_CHAY.md." >&2
    # Trả mã thoát lỗi 1
    exit 1
fi

# Kích hoạt môi trường ảo Python 3.12 riêng của ứng dụng demo
# shellcheck disable=SC1090
source "${VENV_ACTIVATE}"

# Xuất PYTHONPATH=. để nhập trực tiếp baselines.*, data.split_guards và demo.*
export PYTHONPATH="."

# Cổng lắng nghe mặc định là 8501 (có thể ghi đè qua biến môi trường PORT nếu cần kiểm thử)
DEMO_PORT="${DEMO_PORT:-8501}"
# Mặc định mở giao diện thường (--server.headless false); cho phép kiểm thử tự động đặt true qua env
HEADLESS_FLAG="${STREAMLIT_SERVER_HEADLESS:-false}"

# Chạy bước tự kiểm tra bắt buộc ở chế độ bảo vệ; nếu FAIL thì dừng ngay không mở ứng dụng
echo "[INFO] Đang chạy tự kiểm tra preflight ở chế độ --defense (cổng ${DEMO_PORT})..."
python demo/tools/preflight.py --defense --port "${DEMO_PORT}"

# Khởi chạy Streamlit chỉ nghe cục bộ 127.0.0.1 với các cờ cấu hình tường minh
echo "[INFO] Đang khởi chạy LA-CT Viewer tại http://127.0.0.1:${DEMO_PORT} ..."
exec streamlit run demo/app.py \
    --server.address 127.0.0.1 \
    --server.port "${DEMO_PORT}" \
    --server.headless "${HEADLESS_FLAG}" \
    --browser.gatherUsageStats false \
    --server.fileWatcherType none
