"""U-01 đến U-06, U-08, U-09, U-13: kiểm tra tệp tải lên."""

import io
import struct

import numpy as np
from PIL import Image
import pytest

from app.errors import AppError
from app.services import intake
from app.services.catalog import Catalog
from tests.helpers import fake_dicom, good_sino, npy_bytes


@pytest.fixture
def catalog(settings):
    return Catalog(settings)


def code_of(data: bytes, catalog) -> str:
    with pytest.raises(AppError) as exc:
        intake.inspect_upload(data, catalog)
    return exc.value.code


@pytest.mark.parametrize("shape", [(64, 512), (1, 64, 512), (1, 1, 64, 512)])
def test_u01_valid_npy(catalog, shape):
    assert intake.inspect_upload(npy_bytes(good_sino(shape)), catalog).kind == "npy"


class Boom:
    """Pickle độc hại: nếu bị nạp thì test phát hiện được."""

    fired = False

    def __reduce__(self):
        return (setattr, (Boom, "fired", True))


@pytest.mark.parametrize("arr", [
    np.zeros((512, 64), np.float32), np.zeros((2, 64, 512), np.float32), np.zeros((0,), np.float32),
    np.full((64, 512), np.nan, np.float32), np.full((64, 512), np.inf, np.float32),
    np.full((64, 512), 1e300, np.float64), np.zeros((64, 512), np.complex64), np.zeros((64, 512), bool),
    np.full((64, 512), "a"),
])
def test_u02_bad_npy(catalog, arr):
    assert code_of(npy_bytes(arr), catalog) == "BAD_SINOGRAM"


def test_u02_pickle_never_runs(catalog):
    arr = np.empty((64, 512), object)
    arr[:] = Boom()
    assert code_of(npy_bytes(arr, allow_pickle=True), catalog) == "BAD_SINOGRAM"
    assert not Boom.fired


def test_u02_truncated_and_huge_header(catalog):
    assert code_of(npy_bytes(good_sino())[:5000], catalog) == "BAD_SINOGRAM"
    head = b"{'descr': '<f4', 'fortran_order': False, 'shape': (999999, 999999, 99), }\n"
    huge = b"\x93NUMPY\x01\x00" + struct.pack("<H", len(head)) + head
    assert code_of(huge, catalog) == "BAD_SINOGRAM"


def test_u03_wrong_content(catalog):
    buf = io.BytesIO()
    Image.new("RGB", (600, 600)).save(buf, "JPEG")
    for data in (buf.getvalue(), "xin chào".encode(), b"", b"PK\x03\x04" + b"\0" * 500, b"\0" * 5000):
        assert code_of(data, catalog) == "UNSUPPORTED_FILE"


def test_valid_dicom_with_and_without_preamble(catalog):
    assert intake.inspect_upload(fake_dicom(), catalog).kind == "dicom"
    assert intake.inspect_upload(fake_dicom(preamble=False), catalog).kind == "dicom"


def test_u04_raw_projection(catalog):
    from pydicom import dcmread

    assert code_of(fake_dicom(SOPClassUID="1.2.840.10008.5.1.4.1.1.66"), catalog) == "RAW_PROJECTION"
    assert code_of(fake_dicom(SeriesDescription="Full dose Projections"), catalog) == "RAW_PROJECTION"
    ds = dcmread(io.BytesIO(fake_dicom()))
    ds.add_new((0x7031, 0x1001), "FL", 1.0)
    buf = io.BytesIO()
    ds.save_as(buf)
    assert code_of(buf.getvalue(), catalog) == "RAW_PROJECTION"


@pytest.mark.parametrize("kw", [
    {"Modality": "MR"}, {"pixels": np.arange(256 * 256, dtype=np.uint16).reshape(256, 256)},
    {"NumberOfFrames": 2}, {"pixels": np.full((512, 512), 7, np.uint16)},
    {"drop": ("RescaleSlope",)}, {"drop": ("RescaleIntercept",)}, {"drop": ("PixelData",)},
    {"SamplesPerPixel": 3}, {"RescaleSlope": 0},
])
def test_u05_not_ct(catalog, kw):
    assert code_of(fake_dicom(**kw), catalog) == "NOT_CT_IMAGE"


def test_u06_huge_dimensions_rejected_before_decoding(catalog, monkeypatch):
    """Bị từ chối mà không hề đụng tới điểm ảnh."""
    import pydicom

    def no_pixels(self):
        raise AssertionError("đã giải mã điểm ảnh")

    monkeypatch.setattr(pydicom.Dataset, "pixel_array", property(no_pixels))
    assert code_of(fake_dicom(Rows=65535, Columns=65535), catalog) == "NOT_CT_IMAGE"


@pytest.mark.parametrize("name,angle", [("x_90.npy", 90), ("x_120.npy", 120), ("x.npy", None), ("x_90_a.npy", None),
                                        ("X_120.NPY", 120), ("x190.npy", None)])
def test_u08_angle_hint(name, angle):
    assert intake.suggest_angle(name) == angle


def test_u09_clean_name():
    assert intake.clean_name("../../etc/passwd") == "passwd"
    assert intake.clean_name("C:\\Users\\a\\lát cắt số 1.dcm") == "lát cắt số 1.dcm"
    assert intake.clean_name("a\x00b\n\u202ecmd.dcm") == "abcmd.dcm"
    assert intake.clean_name("<b>x</b>.dcm") == "b>.dcm"      # phần trước dấu / bị coi là thư mục
    assert intake.clean_name("<img src=x>.dcm") == "<img src=x>.dcm"
    long = intake.clean_name("a" * 300 + ".dcm")
    assert len(long) <= 120 and long.endswith(".dcm")
    for empty in (None, "", "...", "/", "\u200b"):
        assert intake.clean_name(empty) == "tep-tai-len"


@pytest.mark.parametrize("uid,expected", [
    ("1.2.3.58", ("L058", "test")), ("1.2.3.110", ("L110", "val")), ("1.2.3.143", ("L143", "train")),
    ("9.9.9", (None, "unknown")),      # tệp giả luôn có PatientID = L143: không được tra theo mã này
])
def test_u13_split_by_series_uid(catalog, uid, expected):
    info = intake.inspect_upload(fake_dicom(SeriesInstanceUID=uid), catalog)
    assert (info.patient_code, info.split_label) == expected
