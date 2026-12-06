#!/usr/bin/env python3
# ==============================================================================
# KIỂM THỬ ĐƠN VỊ CHO CÁC CÔNG TẮC CẤU HÌNH SOLAR_DualMamba v2
# (run 20261130-solar-rootcause; spec-v2-untie / fastscan / sinotarget / hygiene)
# Nguyên tắc: MỌI mặc định phải tái lập v1 (so với tệp golden sinh từ mã v1).
# Chạy với PyTorch CPU: python3 -m unittest tests/test_solar_v2_switches.py -v
# Test cần GPU + mamba_ssm tự skip khi không có; khi thiếu torch, các test CLI
# thuần Python vẫn chạy với mock module cụm.
# ==============================================================================

import inspect
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

TESTS_DIR = str(Path(__file__).resolve().parent)
REPO_ROOT = str(Path(__file__).resolve().parent.parent)
for _p in (TESTS_DIR, REPO_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    # Tránh nhầm lẫn MagicMock/stub do test khác đưa vào sys.modules với PyTorch thật
    HAS_TORCH = (
        isinstance(getattr(torch, "__version__", None), str)
        and isinstance(getattr(torch, "Tensor", None), type)
    )
except ImportError:
    torch = None
    nn = None
    F = None
    HAS_TORCH = False

if HAS_TORCH:
    from solar_v2_test_utils import (
        build_solar,
        capture_logs,
        tiny_inputs,
        j2t,
        load_golden,
        stub_radon_transform,
    )
    import baselines.SOLAR_DualMamba.models as solar_models
    from baselines.SOLAR_DualMamba.models import (
        SOLAR_DualMamba_LA,
        SafeCGSolver,
        AngularSinogramMambaBlock,
    )
    try:
        from mamba_ssm.ops.selective_scan_interface import selective_scan_fn as _REAL_SCAN
    except Exception:  # noqa: BLE001 - mamba_ssm chỉ có trên cụm GPU
        _REAL_SCAN = None
    HAS_CUDA_SCAN = torch.cuda.is_available() and _REAL_SCAN is not None
else:
    _REAL_SCAN = None
    HAS_CUDA_SCAN = False


def _cluster_mock_modules():
    """Tạo mock tạm thời cho các thư viện cụm khi chạy kiểm thử CLI trong môi trường không có torch."""
    mocks = {
        mod: MagicMock()
        for mod in [
            "torch",
            "torch.nn",
            "torch.nn.functional",
            "torchvision",
            "pytorch_lightning",
            "pytorch_lightning.callbacks",
            "pytorch_lightning.loggers",
            "torchmetrics",
            "torchmetrics.functional",
            "torchmetrics.functional.image",
            "odl",
            "odl.contrib",
            "odl.contrib.torch",
            "data",
            "data.datamodule_factory",
        ]
        if mod not in sys.modules
    }
    if "data.split_guards" not in sys.modules:
        mocks["data.split_guards"] = MagicMock(unsafe=True)
    return mocks


def count_params(m):
    """Đếm tổng số tham số của mô-đun PyTorch."""
    return sum(p.numel() for p in m.parameters())


# ------------------------------------------------------------------------------
# U-T*: untie_regularizer (spec-v2-untie §6)
# ------------------------------------------------------------------------------
@unittest.skipUnless(HAS_TORCH, "PyTorch không có trong môi trường hiện tại; bỏ qua test mô hình CPU")
class TestUntie(unittest.TestCase):
    """Kiểm thử tách trọng số khối điều hòa ảnh theo từng stage (spec-v2-untie)."""

    def test_ut1_default_is_v1_state_dict_and_init(self):
        """U-T1: mặc định (tied) có đúng khóa state_dict và trọng số khởi tạo của v1 (golden)."""
        # [2026-11-30 V2-01b] Kiểm tra tập khóa, tham số xác định (<=1e-6/1e-7), nạp strict trên mọi bản PyTorch; bitwise khi trùng torch.__version__
        gold = load_golden()
        g = gold["none"]["state_dict"]
        model = build_solar(seed=42)
        sd = model.state_dict()
        self.assertEqual(set(sd.keys()), set(g.keys()))
        self.assertFalse(any(k.startswith("image_regularizers") for k in sd))

        # Các tham số khởi tạo xác định (A_log_*, D_*, raw_*) phải khớp tới 1e-6/1e-7 trên mọi phiên bản PyTorch
        det_keys = [
            k for k in sd
            if k.endswith((".A_log_fwd", ".A_log_bwd", ".D_fwd", ".D_bwd")) or k.startswith("raw_")
        ]
        self.assertGreaterEqual(len(det_keys), 12)
        for k in det_keys:
            torch.testing.assert_close(sd[k], j2t(g[k]), rtol=1e-6, atol=1e-7, msg=lambda m, k=k: f"{k}: {m}")

        # Nạp strict=True state_dict golden vào mô hình mặc định v2 phải thành công không thiếu/thừa khóa
        res = model.load_state_dict({k: j2t(v) for k, v in g.items()}, strict=True)
        self.assertEqual(res.missing_keys, [])
        self.assertEqual(res.unexpected_keys, [])

        # Trên cùng phiên bản PyTorch tạo golden, toàn bộ trọng số (kể cả RNG seed 42) khớp từng bit
        if torch.__version__ == gold.get("torch"):
            for k in sd:
                self.assertTrue(torch.equal(sd[k], j2t(g[k])), f"Lệch trọng số khởi tạo v1 tại {k}")

    def test_ut2_untied_structure_and_param_count(self):
        """U-T2: untied K=2: có 2 khối, không còn khóa 'image_regularizer.', số tham số = tied + (K-1)*khối."""
        tied = build_solar(seed=42)
        untied = build_solar(seed=42, untie_regularizer=True)
        self.assertEqual(len(untied.image_regularizers), 2)
        self.assertFalse(any(k.startswith("image_regularizer.") for k in untied.state_dict()))
        block = count_params(tied.image_regularizer)
        self.assertEqual(count_params(untied), count_params(tied) + (2 - 1) * block)

    def test_ut3_full_size_param_counts(self):
        """U-T3: tham số kích thước thật (C=48): 225,414 / 839,881 / 1,366,579."""
        self.assertEqual(count_params(build_solar(tiny=False)), 225_414)
        self.assertEqual(count_params(build_solar(tiny=False, untie_regularizer=True)), 839_881)
        self.assertEqual(
            count_params(build_solar(tiny=False, untie_regularizer=True, n_iterations=14)),
            1_366_579,
        )

    def test_ut4_untied_forward_backward_finite_and_all_blocks_get_grad(self):
        """U-T4: forward + backward không NaN/Inf; mỗi image_regularizers[t] nhận grad khác 0."""
        model = build_solar(seed=42, untie_regularizer=True)
        model.train()
        capture_logs(model)
        loss = model.training_step(tiny_inputs(), 0)
        self.assertTrue(torch.isfinite(loss).item())
        loss.backward()
        for t, blk in enumerate(model.image_regularizers):
            gsum = sum(float(p.grad.abs().sum()) for p in blk.parameters() if p.grad is not None)
            self.assertGreater(gsum, 0.0, f"Khối điều hòa của stage {t} không nhận gradient")
            for p in blk.parameters():
                if p.grad is not None:
                    self.assertTrue(torch.isfinite(p.grad).all().item())

    def test_regularizer_dispatch(self):
        """_regularizer(t) trả đúng khối của stage t (untied) hoặc khối dùng chung (tied)."""
        tied = build_solar(untie_regularizer=False)
        self.assertIs(tied._regularizer(0), tied.image_regularizer)
        self.assertIs(tied._regularizer(1), tied.image_regularizer)
        untied = build_solar(untie_regularizer=True)
        self.assertIs(untied._regularizer(0), untied.image_regularizers[0])
        self.assertIs(untied._regularizer(1), untied.image_regularizers[1])
        self.assertIsNot(untied.image_regularizers[0], untied.image_regularizers[1])

    def test_untied_ablate_b_also_uses_per_stage_block(self):
        """Nhánh ablate b (GD DC) cũng phải gọi khối theo stage khi untied (spec: cả hai vòng lặp)."""
        model = build_solar(ablate="b", untie_regularizer=True)
        calls = []
        for t, blk in enumerate(model.image_regularizers):
            blk.register_forward_hook(lambda m, i, o, t=t: calls.append(t))
        model.eval()
        with torch.no_grad():
            _, f, s = tiny_inputs()
            model(f, s)
        self.assertEqual(calls, [0, 1])

    def _save_ckpt(self, model, path):
        import pytorch_lightning as pl

        trainer = pl.Trainer(
            accelerator="cpu",
            logger=False,
            enable_checkpointing=False,
            enable_progress_bar=False,
            enable_model_summary=False,
        )
        trainer.strategy.connect(model)
        trainer.save_checkpoint(path)

    def _load_ckpt(self, path, **kw):
        orig = SOLAR_DualMamba_LA.radon_transform
        SOLAR_DualMamba_LA.radon_transform = stub_radon_transform
        try:
            return SOLAR_DualMamba_LA.load_from_checkpoint(path, **kw)
        finally:
            SOLAR_DualMamba_LA.radon_transform = orig

    def test_ut5_untied_checkpoint_roundtrip(self):
        """U-T5: checkpoint untied nạp lại bằng hparams, đầu ra giống hệt (torch.equal)."""
        model = build_solar(seed=7, untie_regularizer=True)
        model.eval()
        _, f, s = tiny_inputs()
        with torch.no_grad():
            ref_x, ref_y = model(f, s)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "u.ckpt")
            self._save_ckpt(model, path)
            re = self._load_ckpt(path)
        re.eval()
        self.assertTrue(re.untie_regularizer)
        with torch.no_grad():
            x2, y2 = re(f, s)
        self.assertTrue(torch.equal(ref_x, x2))
        self.assertTrue(torch.equal(ref_y, y2))

    def test_v1_checkpoint_loads_without_new_hparams_and_fails_loudly_if_untied(self):
        """Checkpoint kiểu v1 (thiếu khóa v2) nạp được và hỗ trợ ghi đè scan_impl; ép untie=True phải báo lỗi."""
        model = build_solar(seed=7)
        model.eval()
        _, f, s = tiny_inputs()
        with torch.no_grad():
            ref_x, _ = model(f, s)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "v1.ckpt")
            self._save_ckpt(model, path)
            # Mô phỏng checkpoint v1 cũ: xóa toàn bộ khóa hparams của v2
            ck = torch.load(path, weights_only=False)
            for key in [
                "untie_regularizer",
                "scan_impl",
                "sino_target",
                "sino_loss_norm",
                "val_metric_range",
                "cg_curv_guard",
                "cg_guard_eta",
                "no_wd_on_scalars",
            ]:
                ck["hyper_parameters"].pop(key, None)
            torch.save(ck, path)

            re = self._load_ckpt(path)
            re.eval()
            with torch.no_grad():
                x2, _ = re(f, s)
            self.assertTrue(torch.equal(ref_x, x2))
            self.assertFalse(re.untie_regularizer)

            # Cho phép ghi đè scan_impl khi nạp checkpoint v1 vì trọng số không đổi (spec-v2-fastscan §5)
            re_cuda = self._load_ckpt(path, scan_impl="cuda")
            self.assertEqual(re_cuda.scan_impl, "cuda")
            for blk in re_cuda.sino_restoration.mamba_blocks:
                self.assertEqual(blk.scan_impl, "cuda")

            with self.assertRaises(RuntimeError):
                self._load_ckpt(path, untie_regularizer=True)


# ------------------------------------------------------------------------------
# Mặc định == v1 (golden)
# ------------------------------------------------------------------------------
@unittest.skipUnless(HAS_TORCH, "PyTorch không có trong môi trường hiện tại; bỏ qua test mô hình CPU")
class TestV1DefaultEquivalence(unittest.TestCase):
    """Kiểm tra mọi mặc định v2 cho kết quả khớp tệp golden v1 trên toàn bộ biến thể ablation."""

    def test_constructor_defaults_equal_v1(self):
        """Mặc định của hàm khởi tạo: toàn bộ cờ v2 bằng giá trị v1; n_iterations=8, cg_iters=4."""
        sig = inspect.signature(SOLAR_DualMamba_LA.__init__).parameters
        expect = dict(
            n_iterations=8,
            cg_iters=4,
            untie_regularizer=False,
            scan_impl="python",
            sino_target="measured",
            sino_loss_norm="abs",
            val_metric_range="unit",
            cg_curv_guard=False,
            cg_guard_eta=0.5,
            no_wd_on_scalars=False,
            sino_loss_weight=0.1,
            ablate="none",
        )
        for k, v in expect.items():
            self.assertIn(k, sig, f"thiếu tham số {k}")
            self.assertEqual(sig[k].default, v, f"mặc định {k} lệch v1")

    def test_default_outputs_equal_v1_golden_all_ablations(self):
        """Cùng seed 42 + cùng trọng số: forward / loss huấn luyện / số val+test giống golden v1 (mọi ablate)."""
        # [2026-11-30 V2-01b] Nạp state_dict và inputs từ golden để so sánh toán học độc lập RNG chéo phiên bản PyTorch
        gold = load_golden()
        inp = gold["inputs"]
        phantom, fbp_u, sino = j2t(inp["phantom"]), j2t(inp["fbp_u"]), j2t(inp["sino"])
        for ab in ["none", "a", "b", "c", "d"]:
            g = gold[ab]
            model = build_solar(seed=42, ablate=ab)
            model.load_state_dict({k: j2t(v) for k, v in g["state_dict"].items()}, strict=True)
            model.eval()
            with torch.no_grad():
                x, y = model(fbp_u, sino)
            torch.testing.assert_close(x, j2t(g["x_recon"]), rtol=1e-6, atol=1e-7, msg=lambda m, ab=ab: f"{ab}: {m}")
            torch.testing.assert_close(y, j2t(g["y_hat"]), rtol=1e-6, atol=1e-7)

            model.train()
            logs = capture_logs(model)
            loss = model.training_step((phantom, fbp_u, sino), 0)
            torch.testing.assert_close(loss, j2t(g["train_loss"]), rtol=1e-6, atol=1e-9)
            for k, v in g["train_logs"].items():
                torch.testing.assert_close(logs[k], j2t(v), rtol=1e-6, atol=1e-9)

            model.eval()
            logs = capture_logs(model)
            with torch.no_grad():
                model.validation_step((phantom, fbp_u, sino), 0)
            for k, v in g["val_logs"].items():
                torch.testing.assert_close(logs[k], j2t(v), rtol=1e-6, atol=1e-7, msg=lambda m, ab=ab, k=k: f"{ab} {k}: {m}")

            logs = capture_logs(model)
            with torch.no_grad():
                model.test_step((phantom, fbp_u, sino), 0)
            for k, v in g["test_logs"].items():
                torch.testing.assert_close(logs[k], j2t(v), rtol=1e-6, atol=1e-7, msg=lambda m, ab=ab, k=k: f"{ab} {k}: {m}")

    def test_v2_hparams_saved(self):
        """save_hyperparameters lưu các cờ v2 để load_from_checkpoint dựng đúng cấu trúc."""
        cfg = dict(
            untie_regularizer=True,
            scan_impl="python",
            sino_target="consistent",
            sino_loss_norm="rel",
            val_metric_range="gt_minmax",
            cg_curv_guard=True,
            cg_guard_eta=0.25,
            no_wd_on_scalars=True,
        )
        m = build_solar(**cfg)
        for k, v in cfg.items():
            self.assertEqual(m.hparams[k], v)


# ------------------------------------------------------------------------------
# scan_impl (spec-v2-fastscan)
# ------------------------------------------------------------------------------
def kernel_reference_scan(
    u,
    delta,
    A,
    B,
    C,
    D=None,
    z=None,
    delta_bias=None,
    delta_softplus=False,
    return_last_state=False,
):
    """
    Bản tham chiếu thuần PyTorch của selective_scan_fn theo ĐÚNG bố cục nhân CUDA:
    u, delta: (b, d, l); A: (d, n); B, C: (b, n, l); D: (d,) -> y: (b, d, l).
    Dùng để kiểm tra phần hoán vị/contiguous của nhánh 'cuda' khi không có GPU.
    """
    assert z is None and delta_bias is None and not delta_softplus, "spec: z=None, delta_bias=None, delta_softplus=False"
    for name, t in dict(u=u, delta=delta, B=B, C=C, A=A).items():
        assert t.is_contiguous(), f"{name} phải contiguous"
    assert D is not None and D.dtype == torch.float32
    b, d, l = u.shape
    n = A.shape[1]
    h = torch.zeros(b, d, n, dtype=u.dtype)
    ys = []
    for t in range(l):
        dA = torch.exp(delta[:, :, t].unsqueeze(-1) * A.unsqueeze(0))
        dBu = delta[:, :, t].unsqueeze(-1) * B[:, :, t].unsqueeze(1) * u[:, :, t].unsqueeze(-1)
        h = dA * h + dBu
        ys.append(torch.einsum("bdn,bn->bd", h, C[:, :, t]) + D * u[:, :, t])
    return torch.stack(ys, dim=-1)


@unittest.skipUnless(HAS_TORCH, "PyTorch không có trong môi trường hiện tại; bỏ qua test mô hình CPU")
class TestScanImpl(unittest.TestCase):
    """Kiểm thử công tắc scan_impl ('python' vs 'cuda') theo spec-v2-fastscan."""

    def _blocks(self, seed=0):
        torch.manual_seed(seed)
        py = AngularSinogramMambaBlock(in_channels=8)
        cu = AngularSinogramMambaBlock(in_channels=8, scan_impl="cuda")
        cu.load_state_dict(py.state_dict())  # Không có tham số mới: nạp được trực tiếp
        return py.eval(), cu.eval()

    def test_default_scan_impl_python_and_no_new_params(self):
        torch.manual_seed(0)
        py = AngularSinogramMambaBlock(in_channels=8)
        self.assertEqual(py.scan_impl, "python")
        cu = AngularSinogramMambaBlock(in_channels=8, scan_impl="cuda")
        self.assertEqual(set(py.state_dict().keys()), set(cu.state_dict().keys()))

    def test_invalid_scan_impl_rejected(self):
        with self.assertRaises(ValueError):
            AngularSinogramMambaBlock(in_channels=8, scan_impl="triton")

    def test_cuda_without_kernel_raises_no_silent_fallback(self):
        """scan_impl='cuda' mà không có selective_scan_fn: phải ném RuntimeError, không rơi về vòng lặp Python."""
        _, cu = self._blocks()
        x = torch.randn(1, 8, 8, 16)
        with patch.object(solar_models, "selective_scan_fn", None):
            with self.assertRaises(RuntimeError):
                with torch.no_grad():
                    cu(x)

    def test_cuda_branch_layout_matches_python_loop_with_reference_kernel(self):
        """Nhánh 'cuda' (hoán vị, contiguous, D float32) khớp vòng lặp Python khi thay nhân bằng bản tham chiếu."""
        py, cu = self._blocks()
        x = torch.randn(2, 8, 8, 16)
        with torch.no_grad():
            y_py = py(x)
        with patch.object(solar_models, "selective_scan_fn", kernel_reference_scan):
            with torch.no_grad():
                y_cu = cu(x)
        self.assertEqual(y_py.shape, y_cu.shape)
        torch.testing.assert_close(y_cu, y_py, rtol=1e-5, atol=1e-6)

    def test_cuda_branch_gradients_match_with_reference_kernel(self):
        py, cu = self._blocks()
        x1 = torch.randn(1, 8, 8, 16, requires_grad=True)
        x2 = x1.detach().clone().requires_grad_(True)
        py(x1).square().sum().backward()
        with patch.object(solar_models, "selective_scan_fn", kernel_reference_scan):
            cu(x2).square().sum().backward()
        torch.testing.assert_close(x2.grad, x1.grad, rtol=1e-4, atol=1e-6)
        for (n1, p1), (_, p2) in zip(py.named_parameters(), cu.named_parameters()):
            torch.testing.assert_close(p2.grad, p1.grad, rtol=1e-3, atol=1e-5, msg=lambda m: f"{n1}: {m}")

    def test_model_plumbing_scan_impl_reaches_blocks(self):
        m = build_solar(scan_impl="cuda")
        self.assertEqual(m.hparams.scan_impl, "cuda")
        for blk in m.sino_restoration.mamba_blocks:
            self.assertEqual(blk.scan_impl, "cuda")
        m0 = build_solar()
        for blk in m0.sino_restoration.mamba_blocks:
            self.assertEqual(blk.scan_impl, "python")

    @unittest.skipUnless(HAS_CUDA_SCAN, "cần GPU + mamba_ssm (T1 của spec-v2-fastscan chạy trong job GPU)")
    def test_t1_real_kernel_matches_python_loop_forward_and_grads(self):
        """T1 (GPU): B_eff=64, V=64, d_inner=96, d_state=16: y sai lệch <= 1e-4*max|y|, grad allclose(1e-3, 1e-5)."""
        dev = "cuda"
        torch.manual_seed(0)
        py = AngularSinogramMambaBlock(in_channels=48).to(dev)
        cu = AngularSinogramMambaBlock(in_channels=48, scan_impl="cuda").to(dev)
        cu.load_state_dict(py.state_dict())
        x_seq = torch.randn(64, 64, 96, device=dev)
        args = lambda blk: (blk.conv1d_fwd, blk.x_proj_fwd, blk.dt_proj_fwd, blk.A_log_fwd, blk.D_fwd)
        xa = x_seq.clone().requires_grad_(True)
        xb = x_seq.clone().requires_grad_(True)
        ya = py._ssm_scan(xa, *args(py))
        yb = cu._ssm_scan(xb, *args(cu))
        self.assertLessEqual(float((ya - yb).abs().max()), 1e-4 * float(ya.abs().max()))
        ya.square().sum().backward()
        yb.square().sum().backward()
        torch.testing.assert_close(xb.grad, xa.grad, rtol=1e-3, atol=1e-5)
        for (n1, p1), (_, p2) in zip(py.named_parameters(), cu.named_parameters()):
            if p1.grad is not None:
                torch.testing.assert_close(p2.grad, p1.grad, rtol=1e-3, atol=1e-5, msg=lambda m: f"{n1}: {m}")


# ------------------------------------------------------------------------------
# S*: sino_target / sino_loss_norm (spec-v2-sinotarget §6)
# ------------------------------------------------------------------------------
class CountingOperator(nn.Module if HAS_TORCH else object):
    """Bọc toán tử để đếm chính xác số lần gọi forward_module."""

    def __init__(self, inner):
        if HAS_TORCH:
            super().__init__()
            self.inner = inner
            self.calls = 0

    def forward(self, x):
        self.calls += 1
        return self.inner(x)


@unittest.skipUnless(HAS_TORCH, "PyTorch không có trong môi trường hiện tại; bỏ qua test mô hình CPU")
class TestSinoTarget(unittest.TestCase):
    """Kiểm thử mục tiêu và chuẩn hóa loss sinogram theo spec-v2-sinotarget."""

    def test_s1_defaults_equal_v1_loss(self):
        """S1: mặc định cho loss training_step trùng golden v1; loss_sino = MSE(ŷ, y)."""
        # [2026-11-30 V2-01b] Nạp trọng số và đầu vào golden để không phụ thuộc RNG giữa các bản PyTorch
        gold = load_golden()
        g = gold["none"]
        inp = gold["inputs"]
        phantom, fbp_u, sino = j2t(inp["phantom"]), j2t(inp["fbp_u"]), j2t(inp["sino"])
        model = build_solar(seed=42)
        model.load_state_dict({k: j2t(v) for k, v in g["state_dict"].items()}, strict=True)
        model.train()
        logs = capture_logs(model)
        model.training_step((phantom, fbp_u, sino), 0)
        torch.testing.assert_close(logs["loss_sino"], j2t(g["train_logs"]["loss_sino"]), rtol=1e-6, atol=1e-10)

    def _calls(self, mode, **kw):
        model = build_solar(seed=42, **kw)
        counter = CountingOperator(model.forward_module)
        model.forward_module = counter
        phantom, fbp_u, sino = tiny_inputs()
        if mode == "train":
            model.train()
            capture_logs(model)
            model.training_step((phantom, fbp_u, sino), 0)
        elif mode == "val":
            model.eval()
            capture_logs(model)
            with torch.no_grad():
                model.validation_step((phantom, fbp_u, sino), 0)
        else:
            model.eval()
            capture_logs(model)
            with torch.no_grad():
                model.test_step((phantom, fbp_u, sino), 0)
        return counter.calls

    def test_s2_consistent_adds_exactly_one_operator_call_in_training_only(self):
        base = self._calls("train")
        self.assertEqual(self._calls("train", sino_target="consistent"), base + 1)
        self.assertEqual(self._calls("val", sino_target="consistent"), self._calls("val"))
        self.assertEqual(self._calls("test", sino_target="consistent"), self._calls("test"))

    def test_consistent_target_is_operator_applied_to_phantom_without_grad(self):
        model = build_solar(seed=42, sino_target="consistent", sino_loss_norm="abs")
        phantom, fbp_u, sino = tiny_inputs()
        model.train()
        logs = capture_logs(model)
        model.training_step((phantom, fbp_u, sino), 0)
        with torch.no_grad():
            tgt = model.forward_module(phantom)
            _, y_hat = model(fbp_u, sino)
        torch.testing.assert_close(logs["loss_sino"], F.mse_loss(y_hat, tgt), rtol=1e-5, atol=1e-9)

    def test_s3_rel_is_scale_invariant(self):
        model = build_solar(sino_loss_norm="rel")
        torch.manual_seed(1)
        a, b = torch.rand(2, 1, 8, 64), torch.rand(2, 1, 8, 64)
        l1 = model._sino_loss(a, b)
        l2 = model._sino_loss(100.0 * a, 100.0 * b)
        torch.testing.assert_close(l1, l2, rtol=1e-6, atol=0)

    def test_rel_is_per_sample_then_batch_mean(self):
        model = build_solar(sino_loss_norm="rel")
        a, b = torch.rand(3, 1, 8, 64), torch.rand(3, 1, 8, 64) + 0.5
        manual = torch.stack([((a[i] - b[i]) ** 2).sum() / ((b[i] ** 2).sum() + 1e-8) for i in range(3)]).mean()
        torch.testing.assert_close(model._sino_loss(a, b), manual, rtol=1e-6, atol=0)

    def test_s4_zero_phantom_finite(self):
        """S4: phantom = 0 (mẫu số = ε): loss và gradient hữu hạn."""
        model = build_solar(seed=42, sino_target="consistent", sino_loss_norm="rel")
        _, fbp_u, sino = tiny_inputs()
        model.train()
        capture_logs(model)
        loss = model.training_step((torch.zeros(1, 1, 32, 32), fbp_u, sino), 0)
        self.assertTrue(torch.isfinite(loss).item())
        loss.backward()
        for n, p in model.named_parameters():
            if p.grad is not None:
                self.assertTrue(torch.isfinite(p.grad).all().item(), n)

    def test_ablate_a_consistent_still_runs_without_grad_to_branch(self):
        model = build_solar(ablate="a", sino_target="consistent", sino_loss_norm="rel")
        model.train()
        capture_logs(model)
        loss = model.training_step(tiny_inputs(), 0)
        loss.backward()
        self.assertTrue(torch.isfinite(loss).item())

    def test_invalid_choices_rejected(self):
        with self.assertRaises(ValueError):
            build_solar(sino_target="foo")
        with self.assertRaises(ValueError):
            build_solar(sino_loss_norm="foo")
        with self.assertRaises(ValueError):
            build_solar(val_metric_range="foo")
        with self.assertRaises(ValueError):
            build_solar(scan_impl="foo")

    def test_last_loss_sino_exposed_for_timing_smoke(self):
        """Mô hình lưu loss_sino gần nhất (detach) để job smoke in S5: loss_sino ở step 0."""
        model = build_solar(sino_target="consistent", sino_loss_norm="rel")
        model.train()
        capture_logs(model)
        model.training_step(tiny_inputs(), 0)
        self.assertFalse(model.last_loss_sino.requires_grad)
        self.assertTrue(torch.isfinite(model.last_loss_sino).item())


# ------------------------------------------------------------------------------
# Hg*: val metric / CG guard / no-wd (spec-v2-hygiene §6)
# ------------------------------------------------------------------------------
class ScaleOp(nn.Module if HAS_TORCH else object):
    """Toán tử nhân vô hướng dùng cho kiểm thử CG curvature guard."""

    def __init__(self, s):
        if HAS_TORCH:
            super().__init__()
            self.s = s

    def forward(self, x):
        return self.s * x


@unittest.skipUnless(HAS_TORCH, "PyTorch không có trong môi trường hiện tại; bỏ qua test mô hình CPU")
class TestHygiene(unittest.TestCase):
    """Kiểm thử căn chỉnh metric validation, bộ chặn độ cong CG và tắt weight decay cho vô hướng."""

    def test_hg1_unit_reproduces_v1_validation_numbers(self):
        gold = load_golden()
        g = gold["none"]
        inp = gold["inputs"]
        phantom, fbp_u, sino = j2t(inp["phantom"]), j2t(inp["fbp_u"]), j2t(inp["sino"])
        model = build_solar(seed=42, val_metric_range="unit")
        model.load_state_dict({k: j2t(v) for k, v in g["state_dict"].items()}, strict=True)
        model.eval()
        logs = capture_logs(model)
        with torch.no_grad():
            model.validation_step((phantom, fbp_u, sino), 0)
        for k, v in g["val_logs"].items():
            torch.testing.assert_close(logs[k], j2t(v), rtol=1e-6, atol=1e-7)

    def test_hg2_gt_minmax_slice_metrics_equal_eval_utils(self):
        """Hg2: PSNR/SSIM của val (gt_minmax) = eval_utils.compute_slice_metrics (metric của test) tới 1e-6."""
        from baselines.eval_utils import compute_slice_metrics

        model = build_solar(val_metric_range="gt_minmax")
        g = torch.Generator().manual_seed(5)
        for scale, off in [(1.0, 0.0), (0.3, 0.2), (0.05, 0.7)]:
            gt = torch.rand(1, 1, 32, 32, generator=g) * scale + off
            pred = gt + 0.2 * torch.randn(1, 1, 32, 32, generator=g)
            psnr_t, ssim_t = model._slice_metrics(pred, gt)
            psnr_e, ssim_e, _ = compute_slice_metrics(pred, gt)
            self.assertAlmostEqual(float(psnr_t), psnr_e, places=5)
            self.assertAlmostEqual(float(ssim_t), ssim_e, places=6)

    def test_validation_metric_equals_test_metric(self):
        """Metric ở validation_step (gt_minmax) = metric ở test_step = compute_slice_metrics trên cùng ảnh."""
        from baselines.eval_utils import compute_slice_metrics

        model = build_solar(seed=42, val_metric_range="gt_minmax")
        model.eval()
        batch = tiny_inputs()
        vlogs = capture_logs(model)
        with torch.no_grad():
            model.validation_step(batch, 0)
        tlogs = capture_logs(model)
        with torch.no_grad():
            model.test_step(batch, 0)
            x, _ = model(batch[1], batch[2])
        psnr_e, ssim_e, _ = compute_slice_metrics(x, batch[0])
        self.assertAlmostEqual(float(vlogs["val_psnr"]), float(tlogs["test_psnr"]), places=6)
        self.assertAlmostEqual(float(vlogs["val_ssim"]), float(tlogs["test_ssim"]), places=6)
        self.assertAlmostEqual(float(vlogs["val_psnr"]), psnr_e, places=5)
        self.assertAlmostEqual(float(vlogs["val_ssim"]), ssim_e, places=6)

    def test_unit_and_gt_minmax_differ(self):
        """Hai quy tắc cho số khác nhau (nếu bằng nhau thì cờ không có tác dụng)."""
        batch = tiny_inputs()
        out = {}
        for rng in ("unit", "gt_minmax"):
            m = build_solar(seed=42, val_metric_range=rng)
            m.eval()
            logs = capture_logs(m)
            with torch.no_grad():
                m.validation_step(batch, 0)
            out[rng] = float(logs["val_psnr"])
        self.assertNotAlmostEqual(out["unit"], out["gt_minmax"], places=3)

    def test_gt_minmax_constant_gt_slice_matches_eval_utils_edge_case(self):
        """GT hằng số: không chia 0 và cho đúng kết quả của eval_utils."""
        from baselines.eval_utils import compute_slice_metrics

        model = build_solar(val_metric_range="gt_minmax")
        gt = torch.full((1, 1, 32, 32), 0.5)
        psnr, _ = model._slice_metrics(gt + 0.01, gt)
        psnr_e, _, _ = compute_slice_metrics(gt + 0.01, gt)
        a, b = float(psnr), psnr_e
        self.assertTrue((a != a and b != b) or a == b, f"val={a} khác test={b}")

    def test_gt_minmax_requires_batch_size_one(self):
        model = build_solar(val_metric_range="gt_minmax")
        with self.assertRaises(AssertionError):
            model._slice_metrics(torch.rand(2, 1, 32, 32), torch.rand(2, 1, 32, 32))

    # ---- CG curvature guard ----
    def _solve(self, forward_op, lam, mu, guard):
        torch.manual_seed(0)
        x0 = torch.randn(1, 1, 8, 8)
        b = torch.randn(1, 1, 8, 8)
        solver = SafeCGSolver(cg_iters=4, curv_guard=guard) if guard is not None else SafeCGSolver(cg_iters=4)
        out = solver(
            x_init=x0,
            b_t=b,
            lambda_t=torch.tensor(lam),
            mu_t=torch.tensor(mu),
            forward_op=forward_op,
            backward_op=nn.Identity(),
        )
        return solver, out

    def test_hg3_guard_inactive_on_psd_operator_and_output_identical(self):
        d = ScaleOp(0.7)  # M = 0.7 I (đối xứng nửa xác định dương)
        _, off = self._solve(d, 1.0, 0.1, False)
        s_on, on = self._solve(d, 1.0, 0.1, True)
        self.assertTrue(torch.equal(off, on))
        self.assertEqual(s_on.guard_hits, 0)
        self.assertGreater(s_on.guard_checks, 0)
        _, none_flag = self._solve(d, 1.0, 0.1, None)
        self.assertTrue(torch.equal(off, none_flag))

    def test_hg3b_guard_inactive_with_zero_curvature_operator(self):
        """M = 0 (d>=0, kể cả 0): pAp = mu*||p||^2 > eta*mu*||p||^2 nên vẫn không kích hoạt."""
        s_on, on = self._solve(ScaleOp(0.0), 1.0, 0.1, True)
        _, off = self._solve(ScaleOp(0.0), 1.0, 0.1, False)
        self.assertTrue(torch.equal(off, on))
        self.assertEqual(s_on.guard_hits, 0)

    def test_hg4_guard_finite_on_negative_eigenvalue_and_counts_hits(self):
        s_on, on = self._solve(ScaleOp(-2.0), 1.0, 0.1, True)  # H = -1.9 I
        self.assertTrue(torch.isfinite(on).all().item())
        self.assertGreater(s_on.guard_hits, 0)

    def test_guard_counters_split_train_and_eval(self):
        solver = SafeCGSolver(cg_iters=2, curv_guard=True)
        x = torch.randn(1, 1, 8, 8)
        args = dict(
            x_init=x,
            b_t=x,
            lambda_t=torch.tensor(1.0),
            mu_t=torch.tensor(0.1),
            forward_op=ScaleOp(-2.0),
            backward_op=nn.Identity(),
        )
        solver.train()
        solver(**args)
        self.assertGreater(solver.guard_hits, 0)
        self.assertEqual(solver.guard_hits_eval, 0)
        solver.eval()
        solver(**args)
        self.assertGreater(solver.guard_hits_eval, 0)

    def test_solver_default_has_no_guard(self):
        s = SafeCGSolver()
        self.assertFalse(s.curv_guard)
        self.assertEqual(s.guard_eta, 0.5)

    def test_model_passes_guard_flags_to_solver_and_logs_hits(self):
        m = build_solar(cg_curv_guard=True, cg_guard_eta=0.25)
        self.assertTrue(m.cg_solver.curv_guard)
        self.assertEqual(m.cg_solver.guard_eta, 0.25)
        m.cg_solver.guard_hits, m.cg_solver.guard_checks = 5, 10
        m.on_train_epoch_start()
        self.assertEqual((m.cg_solver.guard_hits, m.cg_solver.guard_checks), (0, 0))
        m.cg_solver.guard_hits, m.cg_solver.guard_checks = 3, 12
        logs = capture_logs(m)
        m.on_train_epoch_end()
        self.assertEqual(float(logs["cg_guard_hits"]), 3.0)

    def test_hooks_are_noops_for_v1_default_and_ablate_b(self):
        for kw in ({}, {"ablate": "b"}):
            m = build_solar(**kw)
            logs = capture_logs(m)
            m.on_train_epoch_start()
            m.on_train_epoch_end()
            m.on_validation_epoch_start()
            m.on_validation_epoch_end()
            self.assertEqual(logs, {})

    # ---- no weight decay on scalars ----
    def _optim(self, model):
        model._trainer = SimpleNamespace(max_epochs=30)
        return model.configure_optimizers()["optimizer"]

    def test_default_optimizer_is_v1(self):
        m = build_solar()
        opt = self._optim(m)
        self.assertEqual(len(opt.param_groups), 1)
        self.assertEqual(opt.param_groups[0]["weight_decay"], 1e-4)
        self.assertEqual(len(opt.param_groups[0]["params"]), len(list(m.parameters())))

    def test_hg5_no_wd_on_scalars_group_counts(self):
        m = build_solar(no_wd_on_scalars=True, untie_regularizer=True)
        opt = self._optim(m)
        self.assertEqual(len(opt.param_groups), 2)
        decay, nodecay = opt.param_groups
        self.assertEqual(decay["weight_decay"], 1e-4)
        self.assertEqual(nodecay["weight_decay"], 0.0)
        ids_nd = {id(p) for p in nodecay["params"]}
        for name, p in m.named_parameters():
            if name.startswith(("raw_lambda", "raw_mu")):
                self.assertIn(id(p), ids_nd, name)
        self.assertEqual(len(decay["params"]) + len(nodecay["params"]), len(list(m.parameters())))
        self.assertTrue({id(p) for p in decay["params"]}.isdisjoint(ids_nd))
        for name, p in m.named_parameters():
            if "relative_position_bias_table" in name or p.ndim <= 1:
                self.assertIn(id(p), ids_nd, name)


# ------------------------------------------------------------------------------
# CLI (train/test), eval_utils val split, và StepTimingCallback
# ------------------------------------------------------------------------------
class TestCLIAndEvalSplit(unittest.TestCase):
    """Kiểm thử cờ dòng lệnh train/test, đánh giá val L110 trong eval_utils và StepTimingCallback."""

    def _ctx(self):
        if HAS_TORCH:
            return patch.dict(sys.modules, {})
        return patch.dict(sys.modules, _cluster_mock_modules())

    def _train_args(self, *extra):
        with self._ctx():
            from baselines.SOLAR_DualMamba.train_solar_dualmamba_la import parse_args

            with patch.object(sys, "argv", ["train_solar_dualmamba_la.py", *extra]):
                return parse_args()

    def _test_args(self, *extra):
        with self._ctx():
            from baselines.SOLAR_DualMamba.test_solar_dualmamba_la import parse_args

            with patch.object(sys, "argv", ["test_solar_dualmamba_la.py", *extra]):
                return parse_args()

    def test_train_defaults_equal_v1(self):
        a = self._train_args()
        self.assertEqual((a.n_iterations, a.cg_iters), (8, 4))
        self.assertIs(a.untie_regularizer, False)
        self.assertEqual(a.scan_impl, "python")
        self.assertEqual(a.sino_target, "measured")
        self.assertEqual(a.sino_loss_norm, "abs")
        self.assertEqual(a.val_metric_range, "unit")
        self.assertIs(a.cg_curv_guard, False)
        self.assertEqual(a.cg_guard_eta, 0.5)
        self.assertIs(a.no_wd_on_scalars, False)
        self.assertIs(a.timing_report, False)

    def test_train_v2p_flags(self):
        a = self._train_args(
            "--n_iterations",
            "14",
            "--cg_iters",
            "4",
            "--untie_regularizer",
            "true",
            "--scan_impl",
            "cuda",
            "--sino_target",
            "consistent",
            "--sino_loss_norm",
            "rel",
            "--sino_loss_weight",
            "0.1",
            "--val_metric_range",
            "gt_minmax",
            "--cg_curv_guard",
            "true",
            "--no_wd_on_scalars",
            "false",
        )
        self.assertEqual(a.n_iterations, 14)
        self.assertIs(a.untie_regularizer, True)
        self.assertEqual(a.scan_impl, "cuda")
        self.assertEqual(a.sino_target, "consistent")
        self.assertEqual(a.sino_loss_norm, "rel")
        self.assertEqual(a.val_metric_range, "gt_minmax")
        self.assertIs(a.cg_curv_guard, True)
        self.assertIs(a.no_wd_on_scalars, False)

    def test_train_invalid_choices_rejected(self):
        for bad in (
            ["--scan_impl", "triton"],
            ["--sino_target", "x"],
            ["--sino_loss_norm", "x"],
            ["--val_metric_range", "x"],
            ["--untie_regularizer", "maybe"],
        ):
            with self.assertRaises(SystemExit):
                self._train_args(*bad)

    def test_test_cli_scan_impl_and_val_split_flags(self):
        a0 = self._test_args()
        self.assertIsNone(a0.scan_impl)
        self.assertEqual(a0.split, "test")
        self.assertEqual(a0.val_patients, ["L110"])
        self.assertIsNone(a0.train_patients)

        a1 = self._test_args("--scan_impl", "cuda", "--split", "val", "--val_patients", "L110")
        self.assertEqual(a1.scan_impl, "cuda")
        self.assertEqual(a1.split, "val")
        self.assertEqual(a1.val_patients, ["L110"])

        for bad in (["--scan_impl", "x"], ["--split", "train"]):
            with self.assertRaises(SystemExit):
                self._test_args(*bad)

    @unittest.skipUnless(HAS_TORCH, "PyTorch không có trong môi trường hiện tại; bỏ qua test eval_utils")
    def test_eval_utils_supports_val_split_with_l110_guard(self):
        """eval_utils.run_slice_by_slice_evaluation(..., split='val') gọi setup('fit'), val_dataloader và đo L110."""
        from baselines import eval_utils

        class _SizedList(list):
            pass

        class _FakeValDataset:
            def __init__(self, n):
                self.n = n
                self.return_path = False

            def __len__(self):
                return self.n

        g = torch.Generator().manual_seed(0)
        gt = torch.rand(1, 1, 32, 32, generator=g) + 0.1
        fbp = gt.clone()
        sino = torch.rand(1, 1, 8, 64, generator=g)
        paths = [f"/tmp/L110_FD_3_1.CT.{i + 1:08d}.npy" for i in range(133)]

        class _FakeModel(nn.Module):
            def forward(self, x, s):
                return x * 0.9 + 0.05, s

        def _make_dm(val_n):
            dm = MagicMock()
            dm.train_dataset = _SizedList(range(8218))
            dm.val_dataset = _FakeValDataset(val_n)
            dm.val_dataloader.return_value = [
                ([paths[i % len(paths)]], gt, fbp, sino) for i in range(val_n)
            ]
            return dm

        # Sai số lát val (!= 133) phải bị chặn nếu allow_custom_split=False
        bad_dm = _make_dm(10)
        with self.assertRaises(AssertionError):
            eval_utils.run_slice_by_slice_evaluation(
                model=_FakeModel(),
                datamodule=bad_dm,
                method_name="SOLAR_v2P",
                angle_deg=90.0,
                device="cpu",
                split="val",
            )

        # Đúng 8218 train / 133 val -> thành công và ghi đủ 133 dòng CSV cho L110
        ok_dm = _make_dm(133)
        with tempfile.TemporaryDirectory() as d:
            csv_path = os.path.join(d, "val_l110.csv")
            res = eval_utils.run_slice_by_slice_evaluation(
                model=_FakeModel(),
                datamodule=ok_dm,
                method_name="SOLAR_v2P",
                angle_deg=90.0,
                output_csv=csv_path,
                job_id="test123",
                device="cpu",
                split="val",
            )
            ok_dm.setup.assert_called_with("fit")
            ok_dm.val_dataloader.assert_called_once()
            self.assertTrue(ok_dm.val_dataset.return_path)
            self.assertIn("L110", res["patients"])
            self.assertEqual(len(res["patients"]["L110"]["psnr"]), 133)
            with open(csv_path, "r", encoding="utf-8") as f:
                lines = f.read().splitlines()
            self.assertEqual(len(lines), 134)  # 1 header + 133 L110 slices

    @unittest.skipUnless(HAS_TORCH, "PyTorch không có trong môi trường hiện tại; bỏ qua test main() --split val")
    def test_solar_test_script_main_val_split_dispatches_to_fit_and_eval_utils(self):
        """test_solar_dualmamba_la.main() với --split val gọi dm.setup('fit') và run_slice_by_slice_evaluation(..., split='val')."""
        import baselines.SOLAR_DualMamba.test_solar_dualmamba_la as test_mod

        fake_dm = MagicMock()
        fake_dm.train_dataset = list(range(8218))
        fake_dm.val_dataset = list(range(133))
        fake_model = MagicMock()

        with patch.object(test_mod, "get_datamodule", return_value=fake_dm) as m_dm, \
             patch.object(test_mod.SOLAR_DualMamba_LA, "load_from_checkpoint", return_value=fake_model) as m_load, \
             patch.object(test_mod, "run_slice_by_slice_evaluation") as m_eval:
            with patch.object(
                sys,
                "argv",
                [
                    "test_solar_dualmamba_la.py",
                    "--ckpt_path",
                    "/tmp/dummy.ckpt",
                    "--split",
                    "val",
                    "--val_patients",
                    "L110",
                    "--scan_impl",
                    "cuda",
                    "--output_csv",
                    "/tmp/val_out.csv",
                    "--method",
                    "SOLAR_DualMamba_v2P",
                ],
            ):
                test_mod.main()

        m_dm.assert_called_once()
        self.assertEqual(m_dm.call_args.kwargs["val_patients"], ["L110"])
        self.assertEqual(len(m_dm.call_args.kwargs["train_patients"]), 55)
        fake_dm.setup.assert_called_once_with("fit")
        self.assertEqual(m_load.call_args.kwargs["scan_impl"], "cuda")
        m_eval.assert_called_once()
        self.assertEqual(m_eval.call_args.kwargs["split"], "val")

    @unittest.skipUnless(HAS_TORCH, "PyTorch không có trong môi trường hiện tại; bỏ qua test StepTimingCallback")
    def test_timing_callback_summary(self):
        from baselines.SOLAR_DualMamba.train_solar_dualmamba_la import StepTimingCallback

        cb = StepTimingCallback(warmup=2, steps_per_epoch=8218)
        for i, dt in enumerate([5.0, 5.0, 0.5, 0.5, 0.5]):
            cb.record_step(i, dt, loss=0.1, loss_sino=0.02 if i == 0 else 0.01)
        s = cb.summary()
        self.assertAlmostEqual(s["s_per_it"], 0.5)
        self.assertAlmostEqual(s["proj_min_per_epoch"], 0.5 * 8218 / 60.0)
        self.assertEqual(s["nonfinite_steps"], 0)
        self.assertAlmostEqual(s["loss_sino_step0"], 0.02)
        cb.record_step(5, 0.5, loss=float("nan"), loss_sino=0.01)
        self.assertEqual(cb.summary()["nonfinite_steps"], 1)

    @unittest.skipUnless(HAS_TORCH, "PyTorch không có trong môi trường hiện tại; bỏ qua test StepTimingCallback guard")
    def test_timing_callback_includes_cg_guard_stats_on_train_end(self):
        """StepTimingCallback.summary(pl_module) và on_train_end báo cáo bộ đếm/tỉ lệ cg_guard (train & val) nếu có cg_solver."""
        import io
        from contextlib import redirect_stdout
        from baselines.SOLAR_DualMamba.train_solar_dualmamba_la import StepTimingCallback

        cb = StepTimingCallback(warmup=1, steps_per_epoch=8218)
        cb.record_step(0, 1.0, loss=0.2, loss_sino=0.03)
        cb.record_step(1, 0.25, loss=0.1, loss_sino=0.01)

        fake_mod = SimpleNamespace(
            cg_solver=SimpleNamespace(
                guard_hits=3,
                guard_checks=12,
                guard_hits_eval=1,
                guard_checks_eval=8,
            )
        )
        s = cb.summary(fake_mod)
        self.assertEqual(s["cg_guard_hits"], 3)
        self.assertEqual(s["cg_guard_checks"], 12)
        self.assertAlmostEqual(s["cg_guard_rate"], 0.25)
        self.assertEqual(s["val_cg_guard_hits"], 1)
        self.assertEqual(s["val_cg_guard_checks"], 8)
        self.assertAlmostEqual(s["val_cg_guard_rate"], 0.125)

        buf = io.StringIO()
        with redirect_stdout(buf):
            cb.on_train_end(None, fake_mod)
        out = buf.getvalue()
        for tok in (
            "[TIMING]",
            "cg_guard_hits=3",
            "cg_guard_checks=12",
            "cg_guard_rate=0.25",
            "val_cg_guard_hits=1",
            "val_cg_guard_checks=8",
            "val_cg_guard_rate=0.125",
        ):
            self.assertIn(tok, out)

        # Trường hợp ablate='b' (cg_solver=None): không lỗi và không thêm khóa giả
        no_cg_mod = SimpleNamespace(cg_solver=None)
        s_none = cb.summary(no_cg_mod)
        self.assertNotIn("cg_guard_hits", s_none)
        self.assertNotIn("val_cg_guard_hits", s_none)

    def test_learn_cli_log_lr_per_epoch_default_false(self):
        """train_learn_la.parse_args(): --log_lr_per_epoch mặc định là False và bật được khi truyền cờ."""
        mocks = _cluster_mock_modules()
        with patch.dict(sys.modules, mocks):
            from baselines.LEARN.train_learn_la import parse_args

            with patch.object(sys, "argv", ["train_learn_la.py"]):
                a_def = parse_args()
            self.assertFalse(a_def.log_lr_per_epoch)

            with patch.object(sys, "argv", ["train_learn_la.py", "--log_lr_per_epoch"]):
                a_flag = parse_args()
            self.assertTrue(a_flag.log_lr_per_epoch)

            with patch.object(sys, "argv", ["train_learn_la.py", "--log_lr_per_epoch", "false"]):
                a_false = parse_args()
            self.assertFalse(a_false.log_lr_per_epoch)

    @unittest.skipUnless(HAS_TORCH, "PyTorch không có trong môi trường hiện tại; bỏ qua test EpochLRPrinterCallback")
    def test_learn_epoch_lr_printer_callback_logs_without_mutating_lr_or_rng(self):
        """EpochLRPrinterCallback in '[LR] epoch=<e> lr=<val>' đúng LR theo CosineAnnealingLR T_max=5 và không đổi LR hay RNG."""
        import io
        from contextlib import redirect_stdout
        from baselines.LEARN.train_learn_la import EpochLRPrinterCallback

        p = nn.Parameter(torch.ones(2, 2))
        opt = torch.optim.Adam([p], lr=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=5, eta_min=1e-5)
        trainer = SimpleNamespace(current_epoch=0, optimizers=[opt])
        cb = EpochLRPrinterCallback()

        torch.manual_seed(42)
        rng_before = torch.get_rng_state().clone()
        buf = io.StringIO()
        with redirect_stdout(buf):
            for ep in range(10):
                trainer.current_epoch = ep
                lr_before = opt.param_groups[0]["lr"]
                cb.on_train_epoch_start(trainer, None)
                self.assertEqual(opt.param_groups[0]["lr"], lr_before)
                sched.step()
        rng_after = torch.get_rng_state()

        self.assertTrue(torch.equal(rng_before, rng_after))
        lines = [ln for ln in buf.getvalue().splitlines() if ln.startswith("[LR]")]
        self.assertEqual(len(lines), 10)
        self.assertIn("epoch=0", lines[0])
        self.assertIn("epoch=9", lines[9])
        # Epoch 9 (sau bước 9 của CosineAnnealingLR T_max=5) LR tăng trở lại ~9.14e-5
        lr_ep9 = float(lines[9].split("lr=")[1].split()[0])
        self.assertGreater(lr_ep9, 8.5e-5)
        self.assertLess(lr_ep9, 9.5e-5)


if __name__ == "__main__":
    unittest.main()
