"""U-07, U-15, U-16: chuẩn hóa DICOM, vẽ PNG, bộ chiếu cuda_compat."""

import numpy as np
from PIL import Image
import pytest
import torch


def test_u07_normalize_no_hu_clipping():
    from worker.dicom_input import normalize_slice

    px = np.array([[0, 1000], [3000, 4095]], np.uint16)
    hu = px.astype(float) * 2 - 1024                       # có giá trị ngoài [-1000, 1000]
    got = normalize_slice(px, 2, -1024)
    np.testing.assert_allclose(got, (hu - hu.min()) / (hu.max() - hu.min() + 1e-8), rtol=0, atol=1e-15)
    assert got.dtype == np.float64 and got[0, 0] == 0 and got[1, 1] == pytest.approx(1)


def test_u15_png(tmp_path):
    from worker import render

    arr = np.zeros((64, 512), np.float32)
    arr[0, :4] = [0, 1, -5, 7]
    render.save_gray(arr, tmp_path / "a.png")
    img = Image.open(tmp_path / "a.png")
    assert img.size == (512, 64) and img.mode == "L"
    assert np.asarray(img)[0, :4].tolist() == [0, 255, 0, 255]
    render.save_error(arr, tmp_path / "e.png", vmax=1.0)
    rgb = np.asarray(Image.open(tmp_path / "e.png").convert("RGB"))
    assert rgb.shape == (64, 512, 3)
    assert rgb[0, 0].tolist() == [11, 0, 0] and rgb[0, 1].tolist() == [255, 255, 255]
    assert not list(tmp_path.glob("*.tmp"))


@pytest.fixture(scope="module")
def projector():
    from worker import cuda_compat

    cuda_compat.install()
    from worker.dicom_input import build_projector

    return build_projector(90, "cpu")


def test_u16_cuda_compat_projector(projector):
    rng = torch.Generator().manual_seed(0)
    a, b = (torch.rand((1, 512, 512), generator=rng) for _ in range(2))
    pa, pb = projector(a), projector(b)
    assert pa.shape == (1, 64, 512)
    assert projector(torch.zeros(1, 512, 512)).abs().max() == 0
    torch.testing.assert_close(projector(2 * a + 3 * b), 2 * pa + 3 * pb, rtol=1e-4, atol=1e-2)
    # Detector rộng ±480 mm ở khoảng cách 890 mm, ảnh chỉ ±200 mm: tia ở hai mép không đi qua ảnh
    assert pa[..., 0].abs().max() == 0 and pa[..., -1].abs().max() == 0
    assert (pa[..., 256] > 0).all()
