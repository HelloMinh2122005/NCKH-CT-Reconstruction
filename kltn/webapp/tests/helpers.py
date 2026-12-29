"""Tạo dữ liệu giả cho test: DICOM bằng pydicom, .npy trong bộ nhớ. Không dùng tệp bệnh nhân thật."""

import io

import numpy as np
from pydicom.dataset import Dataset, FileDataset, FileMetaDataset
from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian, generate_uid


def fake_dicom(pixels: np.ndarray | None = None, drop: tuple[str, ...] = (), preamble: bool = True, **tags) -> bytes:
    """Một lát CT 512×512 hợp lệ; `tags` ghi đè thẻ, `drop` bỏ thẻ."""
    if pixels is None:
        yy, xx = np.mgrid[0:512, 0:512]
        pixels = (np.hypot(yy - 256, xx - 256) < 180).astype(np.uint16) * 1000 + (xx // 8).astype(np.uint16)
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = tags.get("SOPClassUID", CTImageStorage)
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = FileDataset(None, Dataset(), file_meta=meta, preamble=b"\0" * 128 if preamble else None)
    ds.is_little_endian, ds.is_implicit_VR = True, False
    ds.SOPClassUID, ds.SOPInstanceUID = CTImageStorage, meta.MediaStorageSOPInstanceUID
    ds.Modality, ds.SeriesInstanceUID, ds.SeriesDescription = "CT", generate_uid(), "Full Dose Images"
    ds.PatientID, ds.PatientName = "L143", "Nguyen^Bi^Mat"
    ds.Rows, ds.Columns = pixels.shape[-2:]
    ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, "MONOCHROME2"
    ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, 16, 15, 0
    ds.RescaleSlope, ds.RescaleIntercept = 1, -1024
    ds.PixelData = pixels.astype(np.uint16).tobytes()
    for key, value in tags.items():
        setattr(ds, key, value)
    for key in drop:
        delattr(ds, key)
    buf = io.BytesIO()
    ds.save_as(buf, write_like_original=not preamble)
    return buf.getvalue()


def npy_bytes(arr: np.ndarray, allow_pickle: bool = False) -> bytes:
    buf = io.BytesIO()
    np.save(buf, arr, allow_pickle=allow_pickle)
    return buf.getvalue()


def good_sino(shape=(64, 512)) -> np.ndarray:
    return np.random.default_rng(0).random(shape, dtype=np.float32)
