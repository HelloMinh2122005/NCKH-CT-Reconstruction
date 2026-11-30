#!/usr/bin/env python3
# ==============================================================================
# KIỂM THỬ cho tests/diag_fbp_normal_operator.py (spec-v2-diag §6: d1, d2, d3 + các thành phần)
# Chạy với PyTorch CPU: python3 -m unittest tests/test_diag_fbp_normal_operator.py -v
# Test dùng toán tử thật (ODL + astra_cpu) tự skip khi không có.
# ==============================================================================

import json
import math
import os
import sys
import tempfile
import unittest
from pathlib import Path

TESTS_DIR = str(Path(__file__).resolve().parent)
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)

import numpy as np

try:
    import torch
    # Tránh nhầm lẫn MagicMock/stub do test khác đưa vào sys.modules với PyTorch thật
    HAS_TORCH = (
        isinstance(getattr(torch, "__version__", None), str)
        and isinstance(getattr(torch, "Tensor", None), type)
    )
except ImportError:
    torch = None
    HAS_TORCH = False

if HAS_TORCH:
    import diag_fbp_normal_operator as D
else:
    D = None

try:
    import odl  # noqa: F401
    import astra  # noqa: F401
    import odl.tomo  # noqa: F401
    HAS_ASTRA = HAS_TORCH and True
except Exception:  # noqa: BLE001
    HAS_ASTRA = False


@unittest.skipUnless(HAS_TORCH, "PyTorch không có trong môi trường hiện tại; bỏ qua test chẩn đoán")
class TestEstimators(unittest.TestCase):
    """Kiểm thử các bộ ước lượng bất đối xứng, thương Rayleigh, lặp lũy thừa, CG trace và kiểm tra tự thân."""

    def test_d1_d2_selfchecks_pass(self):
        r = D.run_selfchecks()
        self.assertLess(r["d1_rho_max"], 1e-12)
        self.assertAlmostEqual(r["d1_lambda_min"], r["d1_expected_min_d"], delta=1e-3 * r["d1_expected_min_d"])
        self.assertAlmostEqual(r["d2_ratio"], 2.0, delta=0.05)

    def test_asymmetry_detects_skew_part(self):
        n = 4
        K = torch.tensor([[0.0, 1.0], [-1.0, 0.0]], dtype=torch.float64)
        M = lambda x: (x.reshape(-1, 2) @ K.T).reshape(x.shape)  # M = K phản đối xứng thuần
        x = torch.randn(1, 1, n, n, dtype=torch.float64)
        y = torch.randn(1, 1, n, n, dtype=torch.float64)
        self.assertGreater(D.asymmetry(M, x, y), 1e-3)

    def test_rayleigh_and_power_iteration_on_diag(self):
        d = torch.tensor([1.0, 2.0, 4.0, 8.0] * 4, dtype=torch.float64)
        M = lambda x: (d * x.reshape(-1)).reshape(x.shape)
        v0 = torch.randn(1, 1, 4, 4, dtype=torch.float64)
        smax, _ = D.power_iteration(M, v0, 200)
        self.assertAlmostEqual(smax[-1], 8.0, places=6)
        smin, _ = D.power_iteration(M, v0, 2000, shift_c=1.1 * 8.0)
        self.assertAlmostEqual(smin[-1], 1.0, places=3)

    def test_cg_trace_two_clusters_converge_in_two_steps(self):
        """CG hội tụ đúng sau 2 bước khi toán tử chỉ có 2 giá trị riêng phân biệt (cơ sở dự đoán RC §3.4)."""
        d = torch.tensor([1.0, 3.0] * 32, dtype=torch.float64)
        H = lambda p: (d * p.reshape(-1)).reshape(p.shape)
        b = torch.randn(1, 1, 8, 8, dtype=torch.float64)
        tr = D.cg_residual_trace(H, b, torch.zeros_like(b), k_max=4)["trace"]
        self.assertAlmostEqual(tr[0]["rel_res"], 1.0, places=6)
        self.assertLess(tr[2]["rel_res"], 1e-5)
        self.assertEqual(tr[1]["pAp_sign"], 1)

    def test_cg_trace_records_first_break_step(self):
        d = torch.tensor([1.0, 3.0] * 32, dtype=torch.float64)
        H = lambda p: (d * p.reshape(-1)).reshape(p.shape)
        b = torch.randn(1, 1, 8, 8, dtype=torch.float64) * 1e-2
        out = D.cg_residual_trace(H, b, torch.zeros_like(b), k_max=4)
        self.assertIsNotNone(out["first_break_step"])
        self.assertLessEqual(out["first_break_step"], 2)

    def test_cg_trace_zero_rhs_is_finite(self):
        H = lambda p: p
        z = torch.zeros(1, 1, 4, 4, dtype=torch.float64)
        out = D.cg_residual_trace(H, z, z, k_max=2)
        self.assertEqual(D.check_finite(out), [])

    def test_dense_matrix_report_symmetric_psd(self):
        B = np.random.default_rng(0).standard_normal((20, 20))
        S = B @ B.T
        r = D.dense_matrix_report(S)
        self.assertLess(r["fro_asym_rel"], 1e-12)
        self.assertGreaterEqual(r["sym_eig_min"], -1e-9)
        r2 = D.dense_matrix_report(S + 0.5 * (B - B.T))
        self.assertGreater(r2["fro_asym_rel"], 1e-2)

    def test_d3_check_finite(self):
        self.assertEqual(D.check_finite({"a": 1.0, "b": [2.0, {"c": 3.0}]}), [])
        self.assertEqual(D.check_finite({"a": 1.0, "b": [float("nan")]}), ["/b[0]"])
        self.assertEqual(D.check_finite({"x": float("inf")}), ["/x"])

    def test_operator_diagnostics_on_stub_matches_known_spectrum(self):
        n = 16
        d = torch.linspace(0.5, 4.0, n * n, dtype=torch.float64)
        M = lambda x: (d * x.reshape(-1)).reshape(x.shape)
        out = D.operator_diagnostics(
            M,
            n,
            "cpu",
            -math.pi / 4,
            math.pi / 4,
            A=None,
            n_pairs=4,
            power_iters=300,
            gt_slices=None,
            dtype=torch.float64,
        )
        self.assertLess(out["T-F3a"]["rho_max"], 1e-12)
        self.assertAlmostEqual(out["T-F3c"]["lambda_max"], 4.0, delta=1e-2)
        self.assertEqual(D.check_finite(out), [])

    def test_band_vectors_are_complementary_in_fourier_domain(self):
        n = 64
        rng = np.random.default_rng(0)
        s, e = -math.pi / 4, math.pi / 4
        m = D.band_vector(n, rng, s, e, measured=True)
        v = D.band_vector(n, rng, s, e, measured=False)
        _, _, phi, rad = D._freq_angle_grid(n)
        rel = np.mod(phi - np.mod(s, np.pi), np.pi)
        wedge = (rel <= (e - s)) & (rad > 0)
        Fm, Fv = np.abs(np.fft.fft2(m)), np.abs(np.fft.fft2(v))
        self.assertLess(Fm[~wedge].max(), 1e-8)   # dải đo: không có năng lượng ngoài nêm
        self.assertLess(Fv[wedge].max(), 1e-8)    # dải khuyết: không có năng lượng trong nêm
        self.assertGreater(Fm[wedge].max(), 1e-3)
        self.assertGreater(Fv[(~wedge) & (rad > 0)].max(), 1e-3)

    def test_cli_requires_out_json(self):
        with self.assertRaises(SystemExit):
            D.parse_args(["--angle_range_deg", "90"])
        a = D.parse_args(["--out_json", "x.json"])
        self.assertEqual((a.angle_range_deg, a.device, a.n_pairs, a.power_iters), (90.0, "cpu", 16, 100))
        self.assertIsNone(a.ckpt_dir)

    def test_cpu_fanflat_guard_skips_capability_error_only(self):
        """Hàm kiểm tra astra_cpu chỉ skip khi lỗi khả năng fan-flat/projector, vẫn ném lỗi toán học khác."""
        from unittest import mock

        with mock.patch.object(D, "build_operators", side_effect=ValueError("astra_cpu: fanflat unsupported")):
            with self.assertRaises(unittest.SkipTest):
                TestRealOperatorCPU.build_cpu_ops_or_skip()

        with mock.patch.object(D, "build_operators", side_effect=KeyError("unexpected_bug")):
            with self.assertRaises(KeyError):
                TestRealOperatorCPU.build_cpu_ops_or_skip()


@unittest.skipUnless(HAS_ASTRA, "cần ODL + ASTRA (astra_cpu)")
class TestRealOperatorCPU(unittest.TestCase):
    """Kiểm thử trên toán tử ODL + astra_cpu thật (bỏ qua nếu thiếu ASTRA hoặc fan-flat CPU)."""

    @staticmethod
    def build_cpu_ops_or_skip():
        """Dựng toán tử astra_cpu và kiểm thử 1 lần chiếu; chỉ skip nếu bản ASTRA thiếu fan-flat CPU."""
        try:
            A, Fb, s, e = D.build_operators(90.0, "cpu")
            probe = torch.zeros((1, 1, 256, 256), dtype=torch.float32)
            with torch.no_grad():
                _ = Fb(A(probe))
            return A, Fb, s, e
        except Exception as exc:  # noqa: BLE001 - bản ASTRA cụm GPU thường không biên dịch projector fan-flat CPU
            msg = str(exc).lower()
            if any(tok in msg for tok in ("fan", "astra", "projector", "cpu", "impl", "unsupported", "not implemented")):
                raise unittest.SkipTest(
                    f"astra_cpu không hỗ trợ fan-flat trên node này (đã tách khỏi lỗi GPU Step 2): {exc}"
                ) from exc
            raise

    def test_measured_band_has_larger_forward_gain_than_void_band(self):
        """Kiểm chứng quy ước hướng: ||A x|| của vector dải đo lớn hơn nhiều so với dải khuyết (cung 90°)."""
        A, _, s, e = self.build_cpu_ops_or_skip()
        rng = np.random.default_rng(0)
        xm = D.band_vector(256, rng, s, e, True)
        xv = D.band_vector(256, rng, s, e, False)
        with torch.no_grad():
            g_meas = D.norm(A(D.to_t(xm, "cpu")))
            g_void = D.norm(A(D.to_t(xv, "cpu")))
        gm = g_meas / np.linalg.norm(xm)
        gv = g_void / np.linalg.norm(xv)
        self.assertGreater(gm, 1.5 * gv, f"độ lợi dải đo {gm:.3g} không lớn hơn rõ rệt dải khuyết {gv:.3g}")

    def test_end_to_end_cpu_run_writes_finite_json(self):
        self.build_cpu_ops_or_skip()
        with tempfile.TemporaryDirectory() as d:
            out = os.path.join(d, "o.json")
            D.main([
                "--angle_range_deg", "90",
                "--device", "cpu",
                "--n_pairs", "2",
                "--power_iters", "10",
                "--small_grid", "false",
                "--out_json", out,
            ])
            with open(out, "r", encoding="utf-8") as f:
                r = json.load(f)
        self.assertTrue(r["d3_all_finite"])
        for key in ("selfchecks", "env", "operator"):
            self.assertIn(key, r)
        for key in ("odl", "astra", "git_commit"):
            self.assertIn(key, r["env"])
        self.assertEqual(r["env"]["device"], "cpu")
        self.assertIn("T-F3a", r["operator"])
        self.assertIn("T-F3c", r["operator"])


if __name__ == "__main__":
    unittest.main()
