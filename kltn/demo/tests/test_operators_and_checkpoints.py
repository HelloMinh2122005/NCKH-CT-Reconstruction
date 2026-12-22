"""
Kiểm thử Mức B (T-OP1, T-OP2, T-CK1..T-CK5): toán tử Radon/FBP ODL+ASTRA trên CPU
và nạp checkpoint nhỏ cho LEARN_LA và SOLAR_DualMamba_LA.
"""

import hashlib
from pathlib import Path

import numpy as np
import pytest
import torch

from demo.core.inference import run_method
from demo.core.loaders import load_model
from demo.core.operators import build_cache_fbp_op, build_ops
from demo.core.registry import ModelEntry


@pytest.mark.parametrize("angle", [90, 120])
def test_t_op1_build_ops_cpu(angle: int):
    """
    T-OP1: build_ops(90) và build_ops(120) trên CPU (astra_cpu) phải biến đổi đúng kích thước
    (1,1,256,256) <-> (1,1,64,512) với giá trị hữu hạn.
    """
    radon_op, fbp_op = build_ops(angle, device="cpu")
    assert radon_op.operator.impl == "astra_cpu"

    # Ảnh tổng hợp có một hình vuông sáng ở giữa: (1, 1, 256, 256)
    img = torch.zeros(1, 1, 256, 256, dtype=torch.float32)
    img[:, :, 96:160, 96:160] = 1.0

    with torch.inference_mode():
        sino = radon_op(img)      # (1, 1, 64, 512)
        recon = fbp_op(sino)      # (1, 1, 256, 256)

    assert tuple(sino.shape) == (1, 1, 64, 512)
    assert tuple(recon.shape) == (1, 1, 256, 256)
    assert torch.isfinite(sino).all() and float(sino.abs().sum()) > 0.0
    assert torch.isfinite(recon).all() and float(recon.abs().sum()) > 0.0


@pytest.mark.parametrize(
    "angle,expected_start,expected_end",
    [
        (90, -np.pi / 4.0, np.pi / 4.0),
        (120, -np.pi / 3.0, np.pi / 3.0),
    ],
)
def test_t_op2_operator_angle_bounds(angle: int, expected_start: float, expected_end: float):
    """
    T-OP2: Khoảng góc của toán tử khớp chính xác công thức np.deg2rad(-angle/2)..np.deg2rad(angle/2)
    trong test_solar_dualmamba_la.py (90° -> [-pi/4, pi/4], 120° -> [-pi/3, pi/3]).
    """
    radon_op, _ = build_ops(angle, device="cpu")
    part = radon_op.operator.geometry.partition

    assert float(part.min_pt[0]) == pytest.approx(expected_start, abs=1e-6)
    assert float(part.max_pt[0]) == pytest.approx(expected_end, abs=1e-6)
    assert int(part.shape[0]) == 64


@pytest.mark.parametrize("angle", [90, 120])
def test_t_op3_build_cache_fbp_op_cpu(angle: int):
    """
    Kiểm tra build_cache_fbp_op trên CPU (astra_cpu): tái tạo ở lưới 512x512 rồi resize về (1,1,256,256).
    """
    cache_fbp_op = build_cache_fbp_op(angle, device="cpu")
    assert cache_fbp_op.impl == "astra_cpu"
    assert tuple(cache_fbp_op.ray_operator.domain.shape) == (512, 512)

    # Sinogram tổng hợp kích thước (1, 1, 64, 512)
    radon_256, _ = build_ops(angle, device="cpu")
    img = torch.zeros(1, 1, 256, 256, dtype=torch.float32)  # (1, 1, 256, 256)
    img[:, :, 96:160, 96:160] = 1.0

    with torch.inference_mode():
        sino = radon_256(img)            # (1, 1, 64, 512)
        recon = cache_fbp_op(sino)       # (1, 1, 256, 256)

    assert tuple(recon.shape) == (1, 1, 256, 256)
    assert torch.isfinite(recon).all() and float(recon.abs().sum()) > 0.0


def test_t_ck1_load_and_run_tiny_learn_cpu(make_tiny_learn_ckpt):
    """
    T-CK1: Nạp checkpoint LEARN nhỏ (n_iterations=2) bằng load_model trên CPU và chạy forward ra (1,1,256,256).
    """
    ckpt_path = make_tiny_learn_ckpt(angle=90)
    entry = ModelEntry(
        cls="baselines.LEARN.models.LEARN_LA",
        ckpt=ckpt_path,
        train_job="hpc-uit:test",
        test_job=None,
        overrides={},
    )
    model = load_model(entry, angle=90, device="cpu")
    assert model.forward_module.operator.impl == "astra_cpu"

    torch.manual_seed(0)
    sino = torch.rand(1, 1, 64, 512, dtype=torch.float32)    # (1, 1, 64, 512)
    fbp_u = torch.rand(1, 1, 256, 256, dtype=torch.float32)  # (1, 1, 256, 256)

    res = run_method("LEARN", model, sino, fbp_u, device="cpu", angle=90)
    assert tuple(res.image.shape) == (1, 1, 256, 256)
    assert torch.isfinite(res.image).all()
    assert res.sino_restored is None


def test_t_ck2_load_and_run_tiny_solar_python_cpu(make_tiny_solar_ckpt):
    """
    T-CK2: Nạp checkpoint SOLAR nhỏ (n_iterations=1, cg_iters=1, untie) với scan_impl='python' trên CPU,
    trả về (ảnh, sinogram phục hồi) đúng shape và hữu hạn.
    """
    ckpt_path = make_tiny_solar_ckpt(angle=90)
    entry = ModelEntry(
        cls="baselines.SOLAR_DualMamba.models.SOLAR_DualMamba_LA",
        ckpt=ckpt_path,
        train_job="hpc-uit:test",
        test_job=None,
        overrides={},
    )
    model = load_model(entry, angle=90, device="cpu")
    assert model.scan_impl == "python"
    assert model.forward_module.operator.impl == "astra_cpu"

    torch.manual_seed(0)
    sino = torch.rand(1, 1, 64, 512, dtype=torch.float32)    # (1, 1, 64, 512)
    fbp_u = torch.rand(1, 1, 256, 256, dtype=torch.float32)  # (1, 1, 256, 256)

    res = run_method("SOLAR_DualMamba", model, sino, fbp_u, device="cpu", angle=90)
    assert tuple(res.image.shape) == (1, 1, 256, 256)
    assert torch.isfinite(res.image).all()
    assert res.sino_restored is not None
    assert tuple(res.sino_restored.shape) == (1, 1, 64, 512)
    assert torch.isfinite(res.sino_restored).all()


def test_t_ck3_angle_mismatch_raises(make_tiny_learn_ckpt):
    """
    T-CK3: Nạp checkpoint lưu cho góc 90° khi người dùng đang chọn 120° phải raise lỗi rõ ràng.
    """
    ckpt_90 = make_tiny_learn_ckpt(angle=90)
    entry = ModelEntry(
        cls="baselines.LEARN.models.LEARN_LA",
        ckpt=ckpt_90,
        train_job="hpc-uit:test",
        test_job=None,
        overrides={},
    )
    with pytest.raises(ValueError) as exc_info:
        load_model(entry, angle=120, device="cpu")

    msg = str(exc_info.value)
    assert "90" in msg and "120" in msg


def test_t_ck4_deterministic_inference_tiny_checkpoints(make_tiny_learn_ckpt, make_tiny_solar_ckpt):
    """
    T-CK4: Chạy 2 lần cùng đầu vào trên mô hình đã nạp (eval + inference_mode) phải cho kết quả giống hệt.
    """
    torch.manual_seed(5)
    sino = torch.rand(1, 1, 64, 512, dtype=torch.float32)    # (1, 1, 64, 512)
    fbp_u = torch.rand(1, 1, 256, 256, dtype=torch.float32)  # (1, 1, 256, 256)

    learn_entry = ModelEntry(
        cls="baselines.LEARN.models.LEARN_LA",
        ckpt=make_tiny_learn_ckpt(angle=90),
        train_job="hpc-uit:test",
        test_job=None,
        overrides={},
    )
    learn_model = load_model(learn_entry, angle=90, device="cpu")
    r1 = run_method("LEARN", learn_model, sino, fbp_u, device="cpu", angle=90)
    r2 = run_method("LEARN", learn_model, sino, fbp_u, device="cpu", angle=90)
    assert torch.equal(r1.image, r2.image)

    solar_entry = ModelEntry(
        cls="baselines.SOLAR_DualMamba.models.SOLAR_DualMamba_LA",
        ckpt=make_tiny_solar_ckpt(angle=90),
        train_job="hpc-uit:test",
        test_job=None,
        overrides={"scan_impl": "python"},
    )
    solar_model = load_model(solar_entry, angle=90, device="cpu")
    s1 = run_method("SOLAR_DualMamba", solar_model, sino, fbp_u, device="cpu", angle=90)
    s2 = run_method("SOLAR_DualMamba", solar_model, sino, fbp_u, device="cpu", angle=90)
    assert torch.equal(s1.image, s2.image)
    assert s1.sino_restored is not None and s2.sino_restored is not None
    assert torch.equal(s1.sino_restored, s2.sino_restored)


def test_t_ck5_wrong_sha256_rejected(make_tiny_learn_ckpt):
    """
    T-CK5: Nếu sha256 trong registry không khớp với tệp checkpoint thực tế thì từ chối nạp.
    """
    ckpt_path = make_tiny_learn_ckpt(angle=90)
    real_sha = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()
    bad_sha = ("0" if real_sha[0] != "0" else "1") + real_sha[1:]

    entry = ModelEntry(
        cls="baselines.LEARN.models.LEARN_LA",
        ckpt=ckpt_path,
        train_job="hpc-uit:test",
        test_job=None,
        overrides={},
        sha256=bad_sha,
    )
    with pytest.raises(ValueError) as exc_info:
        load_model(entry, angle=90, device="cpu")

    assert "sha" in str(exc_info.value).lower()
