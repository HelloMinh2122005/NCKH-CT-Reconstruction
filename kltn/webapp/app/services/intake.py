"""Kiểm tra tệp tải lên trước khi tạo run. Nhận loại tệp bằng nội dung, không tin đuôi tệp.

Không lưu và không ghi log tên bệnh nhân, ngày sinh hay thẻ nhận dạng nào.
"""

from dataclasses import dataclass
import hashlib
import io
import re
import unicodedata

import numpy as np
import pydicom
from pydicom.filereader import _read_file_meta_info, read_preamble

from app.errors import AppError
from app.services.catalog import Catalog

RAW_DATA_STORAGE = "1.2.840.10008.5.1.4.1.1.66"        # đúng với tệp chiếu thô thật của L058
DEFLATED_EXPLICIT_VR = "1.2.840.10008.1.2.1.99"
PROJECTION_TAG = (0x7031, 0x1001)                      # thẻ riêng của DICOM-CT-PD
SINO_SHAPES = {(64, 512), (1, 64, 512), (1, 1, 64, 512)}
MAX_NAME = 120


@dataclass(frozen=True)
class Intake:
    """Tệp đã qua kiểm tra."""

    kind: str                       # dicom | npy
    sha256: str
    patient_code: str | None = None
    split_label: str = "unknown"


def clean_name(raw: str | None) -> str:
    """Tên hiển thị: bỏ thư mục, ký tự điều khiển, tối đa 120 ký tự, giữ đuôi tệp.

    Thẻ HTML giữ nguyên dạng chữ; nơi hiển thị chịu trách nhiệm escape. Tên này không bao giờ thành đường dẫn.
    """
    name = unicodedata.normalize("NFC", raw or "")
    name = re.split(r"[\\/]", name)[-1]
    # Bỏ cả ký tự định dạng ẩn (Cf) như dấu đảo chiều chữ, thường dùng để giả đuôi tệp
    name = "".join(c for c in name if unicodedata.category(c)[0] != "C").strip().lstrip(".")
    if len(name) > MAX_NAME:
        stem, dot, ext = name.rpartition(".")
        name = stem[: MAX_NAME - len(ext) - 2] + "…" + dot + ext if dot and len(ext) <= 8 else name[:MAX_NAME]
    return name or "tep-tai-len"


def suggest_angle(name: str) -> int | None:
    """Góc gợi ý từ tên tệp kết thúc bằng _90 hoặc _120 (app chỉ điền sẵn, không tự đoán từ dữ liệu)."""
    m = re.search(r"_(90|120)\.npy$", name, re.IGNORECASE)
    return int(m[1]) if m else None


def inspect_upload(data: bytes, catalog: Catalog) -> Intake:
    digest = hashlib.sha256(data).hexdigest()
    if data.startswith(b"\x93NUMPY"):
        check_npy(data)
        return Intake("npy", digest)
    ds = _read_dicom_header(data)
    check_dicom(ds, data)
    patient, split = catalog.label_for_series(str(ds.get("SeriesInstanceUID", "")))
    return Intake("dicom", digest, patient, split)


# ---------- Sinogram .npy ----------
def check_npy(data: bytes) -> None:
    """Đọc phần đầu tệp trước, để shape khai báo rất lớn hay pickle bị chặn trước khi cấp phát bộ nhớ."""
    buf = io.BytesIO(data)
    try:
        version = np.lib.format.read_magic(buf)
        read = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
        shape, _, dtype = read(buf)
    except Exception as exc:
        raise AppError("BAD_SINOGRAM", "Không đọc được tệp .npy này.") from exc
    if dtype.hasobject or not (np.issubdtype(dtype, np.floating) or np.issubdtype(dtype, np.integer)):
        raise AppError("BAD_SINOGRAM", f"Kiểu dữ liệu sinogram không hợp lệ ({dtype}); chỉ chấp nhận mảng số thực.")
    if tuple(shape) not in SINO_SHAPES:
        raise AppError("BAD_SINOGRAM", f"Kích thước sinogram là {tuple(shape)}; cần (64, 512), (1, 64, 512) "
                                       "hoặc (1, 1, 64, 512).")
    try:
        arr = np.load(io.BytesIO(data), allow_pickle=False)
    except Exception as exc:
        raise AppError("BAD_SINOGRAM", "Tệp .npy bị thiếu dữ liệu.") from exc
    with np.errstate(over="ignore"):
        finite = np.isfinite(arr.astype(np.float32)).all()
    if not finite:
        raise AppError("BAD_SINOGRAM", "Sinogram chứa giá trị NaN hoặc Inf; không thể tái tạo.")


# ---------- DICOM ----------
def _read_dicom_header(data: bytes) -> pydicom.Dataset:
    """Đọc các thẻ, chưa giải mã điểm ảnh. Không phải DICOM thì báo UNSUPPORTED_FILE."""
    try:
        buf = io.BytesIO(data)
        read_preamble(buf, force=True)
        meta = _read_file_meta_info(buf)
        # Dữ liệu nén deflate có thể phình ra hàng GB khi đọc, ảnh CT thật không dùng kiểu này
        if str(meta.get("TransferSyntaxUID", "")) == DEFLATED_EXPLICIT_VR:
            raise AppError("NOT_CT_IMAGE")
        ds = pydicom.dcmread(io.BytesIO(data), force=True, stop_before_pixels=True)
        ok = bool(ds.get("SOPClassUID"))
    except AppError:
        raise
    except Exception as exc:
        raise AppError("UNSUPPORTED_FILE") from exc
    if not ok:
        raise AppError("UNSUPPORTED_FILE")
    return ds


def is_raw_projection(ds: pydicom.Dataset) -> bool:
    return (
        str(ds.get("SOPClassUID", "")) == RAW_DATA_STORAGE
        or PROJECTION_TAG in ds
        or "projection" in str(ds.get("SeriesDescription", "")).lower()
    )


def check_dicom(ds: pydicom.Dataset, data: bytes) -> None:
    if is_raw_projection(ds):
        raise AppError("RAW_PROJECTION", guide_url="/guide")
    try:
        # Kiểm tra kích thước khai báo TRƯỚC khi giải mã điểm ảnh
        ok = (
            str(ds.get("Modality", "")) == "CT"
            and (int(ds.get("Rows", 0)), int(ds.get("Columns", 0))) == (512, 512)
            and int(ds.get("SamplesPerPixel", 1)) == 1
            and int(ds.get("NumberOfFrames", 1) or 1) == 1
            and np.isfinite(float(ds.RescaleSlope)) and float(ds.RescaleSlope) != 0
            and np.isfinite(float(ds.RescaleIntercept))
        )
        if ok:
            pixels = pydicom.dcmread(io.BytesIO(data), force=True).pixel_array
            ok = pixels.shape == (512, 512) and pixels.min() != pixels.max()
    except Exception as exc:       # thiếu thẻ, giá trị hỏng, kiểu nén không đọc được
        raise AppError("NOT_CT_IMAGE") from exc
    if not ok:
        raise AppError("NOT_CT_IMAGE")
