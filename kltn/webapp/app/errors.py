"""Lỗi có mã, trả về dạng {"error": {"code", "message"}} với thông báo tiếng Việt cho người dùng."""

ERRORS: dict[str, tuple[int, str]] = {
    "RAW_PROJECTION": (422, 'Đây là dữ liệu chiếu thô (DICOM-CT-PD). Hãy dùng một tệp trong chuỗi "Full Dose Images".'),
    "NOT_CT_IMAGE": (422, "Tệp DICOM này không phải một lát ảnh CT 512×512."),
    "UNSUPPORTED_FILE": (415, "Chỉ nhận một tệp .dcm, .IMA hoặc .npy."),
    "BAD_SINOGRAM": (422, "Sinogram không hợp lệ."),
    "ANGLE_REQUIRED": (422, "Hãy chọn góc quét của sinogram."),
    "FILE_TOO_LARGE": (413, "Tệp vượt quá 5 MB."),
    "BUSY": (429, "Bạn đang có một lần chạy chưa xong."),
    "RATE_LIMITED": (429, "Bạn thao tác hơi nhanh. Hãy thử lại sau một phút."),
    "QUEUE_FULL": (503, "Hệ thống đang bận, hãy thử lại sau ít phút."),
    "INVALID_INPUT": (422, "Hãy chọn một lát có sẵn hoặc một tệp (không chọn cả hai)."),
    "NOT_FOUND": (404, "Không tìm thấy nội dung này. Có thể nó đã bị xóa."),
    "FORBIDDEN": (403, "Chỉ trình duyệt đã tạo lần chạy này mới xóa được."),
}


class AppError(Exception):
    def __init__(self, code: str, message: str | None = None, **extra: str):
        self.code = code
        self.status, default = ERRORS[code]
        self.message = message or default
        self.extra = extra                 # ví dụ link /guide hoặc link tới run đang chạy
        super().__init__(f"{code}: {self.message}")

    def body(self) -> dict:
        return {"error": {"code": self.code, "message": self.message, **self.extra}}
