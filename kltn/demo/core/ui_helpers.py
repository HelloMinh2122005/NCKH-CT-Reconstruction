"""
Các hàm thuần (không phụ thuộc Streamlit) hỗ trợ kiểm tra hợp lệ giá trị widget,
chuyển lát cắt an toàn trong biên và quản lý khóa ngữ cảnh cho giao diện LA-CT Viewer.
"""

from typing import Any, Sequence, TypeVar

# Kiểu phần tử tổng quát cho danh sách lựa chọn (str, int, ...)
T = TypeVar("T")

# Ánh xạ khóa phương pháp nội bộ (giữ nguyên trong registry/mã nguồn) sang tên hiển thị thống nhất với khóa luận (P1-1)
DISPLAY_NAMES: dict[str, str] = {
    "FBP": "FBP",
    "LEARN": "LEARN",
    "SOLAR_DualMamba": "SOLAR v2-F",
}


def method_display_name(method_key: str) -> str:
    """
    Chuyển khóa nội bộ của phương pháp (ví dụ 'SOLAR_DualMamba') sang tên hiển thị
    thống nhất với khóa luận ('SOLAR v2-F').
    """
    # Trả về nguyên khóa nếu chưa có trong bảng ánh xạ để tránh làm mất thông tin
    return DISPLAY_NAMES.get(method_key, method_key)


def format_slice_label(pos_idx: int, slice_idx: int) -> str:
    """
    Định dạng nhãn lát cắt tiếng Việt chuẩn cho hộp chọn: 'Lát k (chỉ số n)'.
    """
    return f"Lát {int(pos_idx)} (chỉ số {int(slice_idx)})"


def resolve_valid_option(current_value: Any, options: Sequence[T]) -> T:
    """
    Trả về current_value nếu khớp đúng giá trị VÀ đúng kiểu với một phần tử trong options;
    ngược lại trả về phần tử đầu tiên options[0].

    Mục đích: tránh lỗi khi session_state giữ giá trị cũ sau khi đổi góc/bệnh nhân,
    giữ nhãn đã định dạng (str) thay vì mã định danh, hoặc chứa giá trị None/ngoài biên.
    """
    # Bảo đảm danh sách lựa chọn không rỗng trước khi truy cập options[0]
    if not options:
        raise ValueError("Danh sách lựa chọn (options) không được rỗng.")
    # Duyệt từng phần tử hợp lệ và kiểm tra đồng thời kiểu + giá trị (tránh bool khớp int)
    for opt in options:
        if type(current_value) is type(opt) and current_value == opt:
            return opt
    # Giá trị không hợp lệ hoặc không thuộc ngữ cảnh hiện tại: đặt lại về phần tử đầu
    return options[0]


def step_option(current_value: Any, options: Sequence[T], delta: int) -> T:
    """
    Dịch lựa chọn hiện tại theo bước delta trong danh sách options và kẹp chặt trong [0, len(options) - 1].

    Đầu vào:
        current_value: Giá trị đang lưu trong session_state (có thể lỗi thời hoặc sai kiểu).
        options: Danh sách giá trị hợp lệ của ngữ cảnh hiện tại (ví dụ danh sách file_stem).
        delta: Bước dịch (-1 để lùi, +1 để tiến).
    Trả về:
        Phần tử hợp lệ sau khi dịch và kẹp biên.
    """
    # Chuẩn hóa giá trị hiện tại về một phần tử chắc chắn nằm trong options
    valid_current = resolve_valid_option(current_value, options)
    # Tìm chỉ số chính xác (cả kiểu và giá trị) của phần tử hiện tại
    curr_idx = 0
    for idx, opt in enumerate(options):
        if type(valid_current) is type(opt) and valid_current == opt:
            curr_idx = idx
            break
    # Tính chỉ số mới và kẹp chặt trong phạm vi hợp lệ [0, len(options) - 1]
    max_idx = len(options) - 1
    next_idx = max(0, min(max_idx, curr_idx + int(delta)))
    # Trả về phần tử tương ứng trong options
    return options[next_idx]


def patient_widget_key(angle: int) -> str:
    """
    Tạo khóa widget chọn bệnh nhân gắn theo góc quét hiện tại.
    """
    return f"patient_{int(angle)}"


def slice_widget_key(angle: int, patient_id: str) -> str:
    """
    Tạo khóa widget chọn lát cắt gắn theo đúng cặp ngữ cảnh (góc quét, bệnh nhân).
    """
    return f"slice_{int(angle)}_{patient_id}"
