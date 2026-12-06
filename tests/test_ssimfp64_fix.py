#!/usr/bin/env python3
"""
Kiểm thử tự động cho SSIM-FP64-FIX:
1. Kiểm tra compute_slice_metrics trong baselines/eval_utils.py và scripts/evaluate_fbp.py:
   - SSIM tính bằng float64 trên GPU (khi có CUDA, kể cả với cudnn.allow_tf32=True) và CPU
     khớp với chuẩn float64 CPU trong sai số < 1e-6 trên lát mẫu thật (demo/samples/) và lát phẳng tổng hợp.
   - PSNR và RMSE giữ nguyên khớp chuẩn float32 trước đây trong sai số < 1e-6.
   - scripts/evaluate_fbp.py --angles 90.0 --output_csv ... không tạo/ghi đè đường dẫn legacy saved_models/.
2. Kiểm tra demo/core/metrics.py slice_metrics khớp tuyệt đối eval_utils.compute_slice_metrics (abs=1e-12).
3. Kiểm tra scripts/verify_ssimfp64_rescore.py: PASS khi đúng ngưỡng, FAIL rõ ràng khi vượt ΔPSNR/ΔRMSE/lệch khóa.
4. Kiểm tra hợp đồng script gộp scripts/rescore_test_ssimfp64_hpcuit.sh và cơ chế CSV_SUFFIX ở 4 script test.
"""

from __future__ import annotations

import csv
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
WORKSPACE_ROOT = REPO_ROOT.parent.parent
LINTER_PATH = WORKSPACE_ROOT / ".claude" / "tools" / "slurm_lint.py"
SAMPLES_DIR = REPO_ROOT / "demo" / "samples"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

try:
    import torch
    from torchmetrics.functional.image import (
        peak_signal_noise_ratio,
        structural_similarity_index_measure,
    )

    HAS_TORCH = True
except ImportError:
    torch = None
    HAS_TORCH = False

from baselines.eval_utils import compute_slice_metrics as eval_compute_slice_metrics
from scripts import evaluate_fbp
from scripts import verify_ssimfp64_rescore as verifier


def _tf32_round_tensor(x: "torch.Tensor") -> "torch.Tensor":
    """Mô phỏng cắt cụt mantissa 10-bit của TF32 trên số thực IEEE-754 float32."""
    arr = x.detach().cpu().numpy().astype(np.float32).view(np.uint32)
    # Làm tròn về 10 bit mantissa gần nhất (bỏ 13 bit thấp của float32)
    rounded = ((arr + np.uint32(0x1000)) & np.uint32(0xFFFFE000)).view(np.float32)
    return torch.from_numpy(rounded.copy())


def _reference_fp32_psnr_rmse_and_fp64_ssim(
    pred_cpu_f32: "torch.Tensor", gt_cpu_f32: "torch.Tensor"
) -> tuple[float, float, float]:
    """Tính tham chiếu CPU: PSNR & RMSE ở float32 gốc, SSIM ở float64."""
    gt_min32 = gt_cpu_f32.amin()
    gt_max32 = gt_cpu_f32.amax()
    dr32 = (
        (gt_min32, gt_min32 + torch.tensor(1e-8, dtype=torch.float32))
        if torch.isclose(gt_max32, gt_min32)
        else (gt_min32, gt_max32)
    )
    ref_psnr = peak_signal_noise_ratio(pred_cpu_f32, gt_cpu_f32, data_range=dr32).item()
    ref_rmse = torch.sqrt(torch.mean((pred_cpu_f32 - gt_cpu_f32) ** 2)).item()

    pred64 = pred_cpu_f32.double()
    gt64 = gt_cpu_f32.double()
    gt_min64 = gt64.amin()
    gt_max64 = gt64.amax()
    dr64 = (
        (gt_min64, gt_min64 + torch.tensor(1e-8, dtype=torch.float64))
        if torch.isclose(gt_max64, gt_min64)
        else (gt_min64, gt_max64)
    )
    ref_ssim = structural_similarity_index_measure(pred64, gt64, data_range=dr64).item()
    return ref_psnr, ref_ssim, ref_rmse


def _write_synthetic_per_slice_csv(
    csv_path: Path,
    entries: list[tuple[str, float, float, float, float]],
    job_id: str = "test_job",
) -> None:
    """
    Ghi tệp CSV per-slice 757 lát cho mỗi cấu hình (L058=210, L064=209, L094=136, L107=202).
    Mỗi phần tử trong entries: (method, angle, base_psnr, base_ssim, base_rmse).
    """
    patient_counts = [("L058", 210), ("L064", 209), ("L094", 136), ("L107", 202)]
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["method", "angle", "patient_id", "slice_idx", "psnr", "ssim", "rmse", "job_id"])
        for method, angle, base_psnr, base_ssim, base_rmse in entries:
            for p_idx, (pid, count) in enumerate(patient_counts):
                for s_idx in range(count):
                    # Tạo biến thiên nhẹ theo bệnh nhân/lát để kiểm tra std ddof=1
                    psnr = base_psnr + 0.3 * p_idx + 0.001 * s_idx
                    ssim = base_ssim + 0.005 * p_idx - 0.00002 * s_idx
                    rmse = base_rmse + 0.001 * p_idx + 0.000001 * s_idx
                    writer.writerow([method, f"{angle:.1f}", pid, s_idx + 1, f"{psnr:.6f}", f"{ssim:.6f}", f"{rmse:.8f}", job_id])


@unittest.skipUnless(HAS_TORCH, "Bỏ qua kiểm thử tensor vì môi trường hiện tại chưa cài torch/torchmetrics")
class TestSsimFp64Metrics(unittest.TestCase):
    """Kiểm thử chính xác số học float64 cho SSIM và giữ nguyên PSNR/RMSE."""

    def test_synthetic_flat_region_and_constant_gt_cpu_and_cuda(self):
        """
        Trên lát có vùng đồng nhất phẳng (dễ bị sai số E[x^2]-E[x]^2 do TF32),
        cả eval_utils và evaluate_fbp đều trả SSIM khớp float64 CPU < 1e-6 ngay cả khi cudnn.allow_tf32=True.
        """
        g = torch.Generator().manual_seed(2026)
        gt = torch.full((1, 1, 256, 256), 0.50, dtype=torch.float32)  # (1, 1, 256, 256)
        gt[:, :, 48:208, 48:208] = 0.54
        gt[:, :, 96:160, 96:160] = 0.92
        pred = gt + 0.0015 * torch.randn(1, 1, 256, 256, generator=g, dtype=torch.float32)

        ref_psnr, ref_ssim, ref_rmse = _reference_fp32_psnr_rmse_and_fp64_ssim(pred, gt)

        # Kiểm chứng mô phỏng cắt cụt TF32 thực sự làm sai lệch SSIM ở float32
        pred_tf32 = _tf32_round_tensor(pred)
        gt_tf32 = _tf32_round_tensor(gt)
        ssim_tf32_sim = structural_similarity_index_measure(
            pred_tf32, gt_tf32, data_range=(gt_tf32.amin(), gt_tf32.amax())
        ).item()
        self.assertGreater(abs(ssim_tf32_sim - ref_ssim), 1e-5)

        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev in devices:
            prev_tf32 = torch.backends.cudnn.allow_tf32
            try:
                if dev == "cuda":
                    # Bật rõ allow_tf32=True để chắc chắn float64 vượt qua TF32 trên Ampere/Hopper
                    torch.backends.cudnn.allow_tf32 = True
                pred_d = pred.to(dev)
                gt_d = gt.to(dev)

                p_eu, s_eu, r_eu = eval_compute_slice_metrics(pred_d, gt_d)
                p_fbp, s_fbp, r_fbp = evaluate_fbp.compute_slice_metrics(pred_d, gt_d)

                self.assertLess(abs(s_eu - ref_ssim), 1e-6)
                self.assertLess(abs(s_fbp - ref_ssim), 1e-6)
                self.assertLess(abs(p_eu - ref_psnr), 1e-6)
                self.assertLess(abs(p_fbp - ref_psnr), 1e-6)
                self.assertLess(abs(r_eu - ref_rmse), 1e-6)
                self.assertLess(abs(r_fbp - ref_rmse), 1e-6)
            finally:
                torch.backends.cudnn.allow_tf32 = prev_tf32

        # Kiểm tra trường hợp biên GT hằng số (gt_max == gt_min) không sinh NaN/Inf ở SSIM
        const_gt = torch.full((1, 1, 64, 64), 0.35, dtype=torch.float32)
        const_pred = const_gt + 0.01
        _, s_const_eu, r_const_eu = eval_compute_slice_metrics(const_pred, const_gt)
        _, s_const_fbp, r_const_fbp = evaluate_fbp.compute_slice_metrics(const_pred, const_gt)
        self.assertTrue(np.isfinite(s_const_eu) and np.isfinite(s_const_fbp))
        self.assertAlmostEqual(s_const_eu, s_const_fbp, places=12)
        self.assertAlmostEqual(r_const_eu, 0.01, places=6)
        self.assertAlmostEqual(r_const_fbp, 0.01, places=6)

    def test_real_demo_samples_match_fp64_ssim_and_fp32_psnr_rmse(self):
        """
        Nếu có demo/samples/*.npy trên đĩa, kiểm tra cặp lát thật qua cả CPU và CUDA (nếu có).
        """
        gt_dir = SAMPLES_DIR / "90" / "gt"
        fbp_dir = SAMPLES_DIR / "90" / "fbp_u"
        if not gt_dir.is_dir() or not fbp_dir.is_dir():
            self.skipTest("Không có demo/samples/90/{gt,fbp_u} trên môi trường hiện tại.")

        gt_files = sorted(gt_dir.glob("*.npy"))[:4]
        self.assertGreater(len(gt_files), 0)

        from demo.core.metrics import slice_metrics as demo_slice_metrics

        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for gt_path in gt_files:
            fbp_path = fbp_dir / gt_path.name
            self.assertTrue(fbp_path.is_file(), f"Thiếu file fbp_u tương ứng: {fbp_path}")

            gt_np = np.load(gt_path).astype(np.float32).reshape(1, 1, 256, 256)
            fbp_np = np.load(fbp_path).astype(np.float32).reshape(1, 1, 256, 256)
            gt_cpu = torch.from_numpy(gt_np)
            pred_cpu = torch.from_numpy(fbp_np)
            ref_psnr, ref_ssim, ref_rmse = _reference_fp32_psnr_rmse_and_fp64_ssim(pred_cpu, gt_cpu)

            # Kiểm tra demo/core/metrics.py khớp abs=1e-12 với eval_utils
            eu_cpu = eval_compute_slice_metrics(pred_cpu, gt_cpu)
            demo_m = demo_slice_metrics(pred_cpu, gt_cpu)
            self.assertLessEqual(abs(demo_m["psnr"] - eu_cpu[0]), 1e-12)
            self.assertLessEqual(abs(demo_m["ssim"] - eu_cpu[1]), 1e-12)
            self.assertLessEqual(abs(demo_m["rmse"] - eu_cpu[2]), 1e-12)

            for dev in devices:
                prev_tf32 = torch.backends.cudnn.allow_tf32
                try:
                    if dev == "cuda":
                        torch.backends.cudnn.allow_tf32 = True
                    p_eu, s_eu, r_eu = eval_compute_slice_metrics(pred_cpu.to(dev), gt_cpu.to(dev))
                    p_fbp, s_fbp, r_fbp = evaluate_fbp.compute_slice_metrics(pred_cpu.to(dev), gt_cpu.to(dev))

                    self.assertLess(abs(s_eu - ref_ssim), 1e-6)
                    self.assertLess(abs(s_fbp - ref_ssim), 1e-6)
                    self.assertLess(abs(p_eu - ref_psnr), 1e-6)
                    self.assertLess(abs(p_fbp - ref_psnr), 1e-6)
                    self.assertLess(abs(r_eu - ref_rmse), 1e-6)
                    self.assertLess(abs(r_fbp - ref_rmse), 1e-6)
                finally:
                    torch.backends.cudnn.allow_tf32 = prev_tf32

    def test_evaluate_fbp_output_csv_isolated_from_legacy_saved_models(self):
        """
        Xác minh evaluate_fbp.py --angles 90.0 --output_csv <path> ghi sạch vào --output_csv
        và không tạo hay chạm vào đường dẫn legacy saved_models/.
        """
        class _FakeProvider:
            def __init__(self, *args, **kwargs):
                self._items = [
                    ("/tmp/split/test/L058/full_3mm/0001.dcm", torch.rand(1, 256, 256), torch.rand(1, 256, 256), torch.rand(1, 64, 512)),
                    ("/tmp/split/test/L064/full_3mm/0001.dcm", torch.rand(1, 256, 256), torch.rand(1, 256, 256), torch.rand(1, 64, 512)),
                ]

            def __len__(self):
                return len(self._items)

            def __getitem__(self, idx):
                return self._items[idx]

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            out_csv = tmp_path / "custom_out" / "fbp_90_ssimfp64.csv"
            legacy_base = tmp_path / "legacy_saved_models"
            args = evaluate_fbp.parse_args(
                [
                    "--angles",
                    "90.0",
                    "--output_csv",
                    str(out_csv),
                    "--output_base_dir",
                    str(legacy_base),
                    "--device",
                    "cpu",
                    "--allow_custom_split",
                    "--job_id",
                    "unit999",
                ]
            )
            with patch.object(evaluate_fbp, "LimitedAngleCT_Provider", return_value=_FakeProvider()):
                evaluate_fbp.evaluate_fbp_for_angle(90.0, args)

            self.assertTrue(out_csv.is_file())
            self.assertFalse(legacy_base.exists(), "Không được tạo thư mục dưới output_base_dir khi đã truyền --output_csv")
            with out_csv.open("r", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["method"], "FBP")
            self.assertEqual(rows[0]["job_id"], "unit999")


class TestVerifySsimFp64Rescore(unittest.TestCase):
    """Kiểm thử công cụ nghiệm thu scripts/verify_ssimfp64_rescore.py."""

    def test_verifier_passes_when_psnr_rmse_match_and_fails_on_drift(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            old_csv = tmp_path / "old.csv"
            new_csv = tmp_path / "new.csv"
            bad_psnr_csv = tmp_path / "bad_psnr.csv"
            bad_rmse_csv = tmp_path / "bad_rmse.csv"
            fbp90_csv = tmp_path / "fbp_90.csv"
            fbp120_csv = tmp_path / "fbp_120.csv"

            # Cặp hợp lệ: PSNR & RMSE khớp, SSIM tăng nhẹ (~+0.01)
            _write_synthetic_per_slice_csv(old_csv, [("SOLAR_DualMamba_v2F", 90.0, 31.0, 0.895, 0.027)], job_id="262088")
            _write_synthetic_per_slice_csv(new_csv, [("SOLAR_DualMamba_v2F", 90.0, 31.0, 0.905, 0.027)], job_id="999001")

            # Cặp lỗi PSNR (> 1e-3 dB) và lỗi RMSE (> 1e-6)
            _write_synthetic_per_slice_csv(bad_psnr_csv, [("SOLAR_DualMamba_v2F", 90.0, 31.005, 0.905, 0.027)], job_id="999002")
            _write_synthetic_per_slice_csv(bad_rmse_csv, [("SOLAR_DualMamba_v2F", 90.0, 31.0, 0.905, 0.027005)], job_id="999003")

            # Hai CSV FBP khớp trung bình 4 BN của log 10432 và 42456
            def _write_exact_fbp(path: Path, angle: int, psnr_means: dict[str, float], rmse_means: dict[str, float]):
                counts = [("L058", 210), ("L064", 209), ("L094", 136), ("L107", 202)]
                with path.open("w", encoding="utf-8", newline="") as f:
                    w = csv.writer(f)
                    w.writerow(["method", "angle", "patient_id", "slice_idx", "psnr", "ssim", "rmse", "job_id"])
                    for pid, n in counts:
                        for idx in range(n):
                            w.writerow(["FBP", angle, pid, idx, f"{psnr_means[pid]:.6f}", f"{0.51:.6f}", f"{rmse_means[pid]:.8f}", "999001"])

            _write_exact_fbp(
                fbp90_csv,
                90,
                {"L058": 12.3746, "L064": 12.4345, "L094": 12.1082, "L107": 12.1725},
                {"L058": 0.293221, "L064": 0.276271, "L094": 0.301726, "L107": 0.286345},
            )
            _write_exact_fbp(
                fbp120_csv,
                120,
                {"L058": 14.2943, "L064": 14.3433, "L094": 13.0143, "L107": 13.9541},
                {"L058": 0.214748, "L064": 0.203095, "L094": 0.246787, "L107": 0.210876},
            )

            rc_ok = verifier.main(
                ["--pair", str(old_csv), str(new_csv), "--fbp_90", str(fbp90_csv), "--fbp_120", str(fbp120_csv)]
            )
            self.assertEqual(rc_ok, 0)

            rc_bad_psnr = verifier.main(["--pair", str(old_csv), str(bad_psnr_csv)])
            self.assertNotEqual(rc_bad_psnr, 0)

            rc_bad_rmse = verifier.main(["--pair", str(old_csv), str(bad_rmse_csv)])
            self.assertNotEqual(rc_bad_rmse, 0)

            # Kiểm tra FBP fail nếu PSNR lệch
            _write_exact_fbp(
                fbp90_csv,
                90,
                {"L058": 12.5000, "L064": 12.4345, "L094": 12.1082, "L107": 12.1725},
                {"L058": 0.293221, "L064": 0.276271, "L094": 0.301726, "L107": 0.286345},
            )
            rc_bad_fbp = verifier.main(["--fbp_90", str(fbp90_csv)])
            self.assertNotEqual(rc_bad_fbp, 0)


class TestRescoreScriptAndCsvProtection(unittest.TestCase):
    """Kiểm thử hợp đồng script rescore gộp và cơ chế bảo vệ CSV cũ ở 4 script test."""

    def test_merged_rescore_script_contract_and_lint(self):
        script = REPO_ROOT / "scripts" / "rescore_test_ssimfp64_hpcuit.sh"
        self.assertTrue(script.is_file(), f"Thiếu script: {script}")
        content = script.read_text(encoding="utf-8")

        # Kiểm tra header Slurm đúng chuẩn
        for directive in [
            "#SBATCH --job-name=rescore_test_ssimfp64_hpcuit",
            "#SBATCH --output=/datastore/doanhbc/minhdphan/NCKH-CT-Reconstruction/scripts/output-hpc-uit/rescore_test_ssimfp64_hpcuit/log/%j.out",
            "#SBATCH --error=/datastore/doanhbc/minhdphan/NCKH-CT-Reconstruction/scripts/output-hpc-uit/rescore_test_ssimfp64_hpcuit/log/%j.err",
            "#SBATCH --account=uit",
            "#SBATCH --partition=normal",
            "#SBATCH --gres=gpu:2g.35gb:1",
            "#SBATCH --cpus-per-task=8",
            "#SBATCH --mem=16G",
            "#SBATCH --time=03:00:00",
        ]:
            self.assertIn(directive, content)

        self.assertIn("set -euo pipefail", content)
        self.assertLess(content.find("trap cleanup EXIT"), content.find("mkdir -p"))
        self.assertIn('git -C "$REPO" rev-parse HEAD', content)
        self.assertIn("nvidia-smi", content)

        # Kiểm tra đủ 16 tệp checkpoint đóng băng tường minh (không chọn lại từ thư mục)
        expected_ckpts = [
            "saved_models_55p/LEARN_90/LEARN_AAPM_LA_90deg_view64/epoch=08-val_psnr=30.8147.ckpt",
            "saved_models_55p/LEARN_120/LEARN_AAPM_LA_120deg_view64/epoch=27-val_psnr=35.9203.ckpt",
            "saved_models_55p/RegFormer_90/RegFormer_AAPM_LA_90deg_view64/epoch=25-val_psnr=32.0065.ckpt",
            "saved_models_55p/RegFormer_120/RegFormer_AAPM_LA_120deg_view64/epoch=25-val_psnr=35.6023.ckpt",
            "saved_models_55p/DuDoTrans_90/DuDoTrans_AAPM_LA_90deg_view64/epoch=28-val_psnr=24.2597.ckpt",
            "saved_models_55p/DuDoTrans_120/DuDoTrans_AAPM_LA_120deg_view64/epoch=18-val_psnr=26.6571.ckpt",
            "saved_models_55p/SOLAR_DualMamba_90/solar_dualmamba_la-epoch=28-val_psnr=32.0122-val_ssim=0.9004.ckpt",
            "saved_models_55p/SOLAR_DualMamba_120/solar_dualmamba_la-epoch=17-val_psnr=34.5662-val_ssim=0.9299.ckpt",
            "saved_models_55p/SOLAR_DualMamba_v2F_90/solar_dualmamba_la-epoch=29-val_psnr=32.6964-val_ssim=0.9181.ckpt",
            "saved_models_55p/SOLAR_DualMamba_v2F_120/solar_dualmamba_la-epoch=28-val_psnr=36.2798-val_ssim=0.9517.ckpt",
            "saved_models_55p/LEARN_90_rerun/LEARN_AAPM_LA_90deg_view64/epoch=28-val_psnr=32.5138.ckpt",
            "saved_models_55p/SOLAR_DualMamba_90_abl-a/solar_dualmamba_la-epoch=28-val_psnr=31.7462-val_ssim=0.8965.ckpt",
            "saved_models_55p/SOLAR_DualMamba_90_abl-b/solar_dualmamba_la-epoch=25-val_psnr=30.2868-val_ssim=0.8775.ckpt",
            "saved_models_55p/SOLAR_DualMamba_90_abl-c/solar_dualmamba_la-epoch=25-val_psnr=31.5671-val_ssim=0.8900.ckpt",
            "saved_models_55p/SOLAR_DualMamba_90_abl-d/solar_dualmamba_la-epoch=28-val_psnr=31.7615-val_ssim=0.8971.ckpt",
            "saved_models_55p/SOLAR_DualMamba_120_abl-b/solar_dualmamba_la-epoch=25-val_psnr=33.3483-val_ssim=0.9149.ckpt",
        ]
        for ckpt in expected_ckpts:
            self.assertIn(ckpt, content, f"Thiếu checkpoint đóng băng: {ckpt}")

        # Kiểm tra đủ 7 CSV đích _ssimfp64 và kiểm tra số dòng kỳ vọng
        for csv_name in [
            "benchmark_per_slice_results_ssimfp64.csv",
            "wave_c_120_per_slice_results_ssimfp64.csv",
            "solar_v2_test_per_slice_results_ssimfp64.csv",
            "wave_b_ablation_90_per_slice_results_ssimfp64.csv",
            "wave_b_ablation_120_per_slice_results_ssimfp64.csv",
            "fbp_90_per_slice_results_ssimfp64.csv",
            "fbp_120_per_slice_results_ssimfp64.csv",
        ]:
            self.assertIn(csv_name, content)
        for expected_count in ["6057", "3029", "2272", "758"]:
            self.assertIn(expected_count, content)

        # Kiểm tra bash -n và slurm_lint
        res_bash = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True)
        self.assertEqual(res_bash.returncode, 0, res_bash.stderr)
        if LINTER_PATH.is_file():
            res_lint = subprocess.run(
                [sys.executable, str(LINTER_PATH), "--profile", "hpc-uit", "--json", str(script)],
                capture_output=True,
                text=True,
            )
            self.assertEqual(res_lint.returncode, 0, res_lint.stdout + res_lint.stderr)
            payload = json.loads(res_lint.stdout)
            self.assertEqual(payload["results"][0]["errors"], [])
            self.assertEqual(payload["results"][0]["warnings"], [])

    def test_four_test_scripts_csv_suffix_protection(self):
        """Kiểm tra thực thi bash rằng 4 script test mặc định dùng _ssimfp64 và không bao giờ xóa CSV cũ."""
        scripts_cfg = [
            ("test_benchmark_hpcuit.sh", "benchmark_per_slice_results"),
            ("test_wave_c_120_hpcuit.sh", "wave_c_120_per_slice_results"),
            ("test_solar_v2_hpcuit.sh", "solar_v2_test_per_slice_results"),
            ("test_wave_b_ablation_hpcuit.sh", "wave_b_ablation_90_per_slice_results"),
        ]
        for fname, stem in scripts_cfg:
            content = (REPO_ROOT / "scripts" / fname).read_text(encoding="utf-8")
            m = re.search(
                r'(CSV_SUFFIX="\$\{CSV_SUFFIX:-_ssimfp64\}".*?^fi)',
                content,
                re.DOTALL | re.MULTILINE,
            )
            self.assertIsNotNone(m, f"Không tìm thấy khối bảo vệ CSV_SUFFIX/rm -f trong {fname}")
            block = m.group(1)

            with tempfile.TemporaryDirectory() as tmp:
                tmp_path = Path(tmp)
                rep_dir = tmp_path / "reports" / "hpc-uit-55p"
                rep_dir.mkdir(parents=True, exist_ok=True)
                legacy_csv = rep_dir / f"{stem}.csv"
                new_csv = rep_dir / f"{stem}_ssimfp64.csv"
                legacy_csv.write_text("legacy", encoding="utf-8")
                new_csv.write_text("old_new", encoding="utf-8")

                cmd = f'set -euo pipefail; REPO="{tmp_path}"; ANGLE="90"; ' + block + '; echo "OUT=$CSV_OUTPUT"'
                # 1) Mặc định -> CSV_OUTPUT mang _ssimfp64.csv, xóa new_csv nhưng giữ nguyên legacy_csv
                r_def = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True)
                self.assertEqual(r_def.returncode, 0, r_def.stderr)
                self.assertIn(f"{stem}_ssimfp64.csv", r_def.stdout)
                self.assertTrue(legacy_csv.is_file(), f"{fname} đã xóa nhầm CSV legacy!")
                self.assertFalse(new_csv.exists(), f"{fname} không xóa sạch _ssimfp64.csv cũ trước khi chạy")

                # 2) Khi CSV_SUFFIX="" -> tuyệt đối không xóa legacy_csv
                env_empty = dict(os.environ, CSV_SUFFIX="")
                r_empty = subprocess.run(["bash", "-c", cmd], env=env_empty, capture_output=True, text=True)
                self.assertEqual(r_empty.returncode, 0, r_empty.stderr)
                self.assertTrue(legacy_csv.is_file(), f"{fname} xóa CSV legacy khi CSV_SUFFIX rỗng!")


if __name__ == "__main__":
    unittest.main()
