#!/usr/bin/env python3
# ==============================================================================
# KIỂM THỬ ĐƠN VỊ TDD CHO T4.5 (QUALITATIVE FIGURE RENDERER TRÊN HPC-UIT)
# Kiểm thử:
#   1. Kịch bản scripts/render_t4_qualitative_hpcuit.sh (small partition, slurm_lint, bash -n)
#   2. Phân tích CLI và tham số --targets
#   3. Tự động chọn 4 lát cắt median từ reports/hpc-uit-55p/solar_v2_test_per_slice_results.csv
#      và kiểm tra logic phá vỡ đồng hạng (tie-break 120°, rồi smallest slice_idx)
#   4. Ánh xạ thư mục checkpoint 90° / 120° (LEARN_90_rerun cho 90°, LEARN_120 cho 120°)
#   5. Nạp mô hình qua load_from_checkpoint, tính compute_shared_vmax_err, metadata JSON,
#      và kết xuất hình ảnh qua matplotlib (mocked trong môi trường CPU không có matplotlib)
# ==============================================================================

import csv
import json
import os
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np

# Giả lập import torch nếu môi trường cục bộ chưa cài đặt (cluster-only dependency)
if "torch" not in sys.modules:
    torch_mock = types.ModuleType("torch")
    torch_utils = types.ModuleType("torch.utils")
    torch_utils_data = types.ModuleType("torch.utils.data")
    torch_utils_data.Dataset = object
    torch_mock.utils = torch_utils
    torch_utils.data = torch_utils_data
    torch_mock.Tensor = MagicMock
    torch_mock.cuda = MagicMock()
    torch_mock.float32 = "float32"
    sys.modules["torch"] = torch_mock
    sys.modules["torch.utils"] = torch_utils
    sys.modules["torch.utils.data"] = torch_utils_data
else:
    torch_mock = sys.modules["torch"]

if not isinstance(getattr(torch_mock, "__version__", None), str):
    if not hasattr(torch_mock, "cuda"):
        torch_mock.cuda = MagicMock()
    if not hasattr(torch_mock.cuda, "is_available") or isinstance(torch_mock.cuda.is_available, MagicMock):
        torch_mock.cuda.is_available = MagicMock(return_value=False)
    if not hasattr(torch_mock, "device"):
        torch_mock.device = MagicMock(side_effect=lambda x: x)
    if not hasattr(torch_mock, "no_grad"):
        torch_mock.no_grad = MagicMock(return_value=MagicMock(__enter__=MagicMock(), __exit__=MagicMock()))
    if not hasattr(torch_mock, "load"):
        torch_mock.load = MagicMock()
    if not hasattr(torch_mock, "from_numpy"):
        torch_mock.from_numpy = MagicMock(return_value=MagicMock())

REPO_ROOT = Path(__file__).resolve().parent.parent
WORKSPACE_ROOT = REPO_ROOT.parent.parent
SLURM_LINT_PATH = WORKSPACE_ROOT / ".claude" / "tools" / "slurm_lint.py"
SCRIPT_SH_PATH = REPO_ROOT / "scripts" / "render_t4_qualitative_hpcuit.sh"
REAL_V2_CSV = REPO_ROOT / "reports" / "hpc-uit-55p" / "solar_v2_test_per_slice_results.csv"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.render_t4_qualitative_hpcuit import (
    METHOD_COLUMNS,
    build_checkpoint_dirs,
    build_metadata_payload,
    compute_shared_vmax_err,
    load_model_from_ckpt,
    load_target_slices_for_angle,
    main as render_main,
    parse_args,
    parse_targets_arg,
    render_angle_grid_figure,
    render_slice_comparison_figure,
    select_median_targets_from_csv,
)


class TestRenderT4QualitativeScript(unittest.TestCase):
    """Kiểm tra kịch bản sbatch render_t4_qualitative_hpcuit.sh."""

    def test_script_exists_and_bash_valid(self):
        self.assertTrue(SCRIPT_SH_PATH.is_file(), f"Thiếu script: {SCRIPT_SH_PATH}")
        res = subprocess.run(["bash", "-n", str(SCRIPT_SH_PATH)], capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, f"bash -n thất bại: {res.stderr}")

    @unittest.skipUnless(SLURM_LINT_PATH.is_file(), "Không tìm thấy slurm_lint.py")
    def test_slurm_lint_zero_errors_zero_warnings(self):
        res = subprocess.run(
            [sys.executable, str(SLURM_LINT_PATH), "--profile", "hpc-uit", "--json", str(SCRIPT_SH_PATH)],
            capture_output=True,
            text=True,
        )
        self.assertEqual(res.returncode, 0, f"slurm_lint thất bại:\n{res.stdout}\n{res.stderr}")
        payload = json.loads(res.stdout)
        self.assertEqual(payload["passed"], 1)
        self.assertEqual(payload["failed"], 0)
        self.assertEqual(payload["results"][0]["errors"], [])
        self.assertEqual(payload["results"][0]["warnings"], [])

    def test_sbatch_directives_and_hygiene(self):
        content = SCRIPT_SH_PATH.read_text(encoding="utf-8")
        self.assertIn("#SBATCH --job-name=render_t4_qualitative_hpcuit", content)
        self.assertIn("#SBATCH --partition=small", content)
        self.assertIn("#SBATCH --gres=gpu:1g.18gb:1", content)
        self.assertIn("#SBATCH --cpus-per-task=4", content)
        self.assertIn("#SBATCH --mem=16G", content)
        self.assertIn("#SBATCH --time=00:20:00", content)
        self.assertIn("scripts/output-hpc-uit/render_t4_qualitative_hpcuit/log/%j.out", content)
        self.assertIn("scripts/output-hpc-uit/render_t4_qualitative_hpcuit/log/%j.err", content)
        self.assertNotIn("scripts/output/", content)
        self.assertIn("set -euo pipefail", content)
        self.assertIn("nvidia-smi", content)
        self.assertIn("rev-parse HEAD", content)
        self.assertIn("scripts/render_t4_qualitative_hpcuit.py", content)
        self.assertLess(content.find("trap cleanup EXIT"), content.find("mkdir -p"))


class TestRenderT4QualitativeLogic(unittest.TestCase):
    """Kiểm tra logic chọn lát median, checkpoint, metric và render T4.5."""

    def test_cli_defaults_and_targets_parsing(self):
        args = parse_args([])
        self.assertIsNone(args.targets)
        self.assertTrue(args.metrics_csv.endswith("reports/hpc-uit-55p/solar_v2_test_per_slice_results.csv"))
        self.assertTrue(args.output_dir.endswith("reports/hpc-uit-55p/figures_t4"))
        self.assertEqual(args.angles, [90, 120])

        parsed = parse_targets_arg("L058:210,L064:31,L094:84,L107:188")
        self.assertEqual(parsed, {"L058": 210, "L064": 31, "L094": 84, "L107": 188})

        with self.assertRaises(ValueError):
            parse_targets_arg("L058_invalid")

    def test_auto_median_selection_from_real_v2_csv(self):
        self.assertTrue(REAL_V2_CSV.is_file(), f"Thiếu tệp CSV thật: {REAL_V2_CSV}")
        targets, details = select_median_targets_from_csv(str(REAL_V2_CSV))
        # Giá trị giải tích chính xác theo Decimal:
        # L058 (210 lát): med90=29.72455 -> đồng hạng 210 & 107 -> 120° med120=33.3142 -> 210 gần hơn (32.3693 vs 35.1532)
        # L064 (209 lát): med90=31.1810 -> khớp chính xác lát 31
        # L094 (136 lát): med90=34.6740 -> đồng hạng 84 & 25 -> 120° med120=39.6040 -> 84 gần hơn (38.9227 vs 38.7594)
        # L107 (202 lát): med90=31.95015 -> đồng hạng 188 & 200 -> 120° med120=35.8089 -> 188 gần hơn (35.5021 vs 36.6888)
        self.assertEqual(targets, {"L058": 210, "L064": 31, "L094": 84, "L107": 188})
        self.assertEqual(set(details.keys()), {"L058", "L064", "L094", "L107"})

    def test_auto_median_tie_break_120_then_smallest_slice_idx(self):
        with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False, encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["method", "angle", "patient_id", "slice_idx", "psnr", "ssim", "rmse", "job_id"])
            # L058: số lát chẵn -> lát 50 (29.0) và lát 10 (31.0) có |psnr - 30.0| = 1.0 bằng nhau.
            # Ở 120°, lát 50 (35.0) gần median 120° (35.0) hơn lát 10 (37.0) -> phải chọn 50.
            for s, p90, p120 in [(10, "31.0000", "37.0000"), (50, "29.0000", "35.0000"), (90, "25.0000", "30.0000"), (99, "40.0000", "35.0000")]:
                writer.writerow(["SOLAR_DualMamba_v2F", "90.0", "L058", s, p90, "0.9000", "0.0300", "1"])
                writer.writerow(["SOLAR_DualMamba_v2F", "120.0", "L058", s, p120, "0.9300", "0.0200", "1"])
            # L064: đồng hạng cả ở 90° VÀ 120° -> chọn slice_idx nhỏ nhất (12 < 45)
            for s, p90, p120 in [(45, "29.0000", "34.0000"), (12, "31.0000", "36.0000")]:
                writer.writerow(["SOLAR_DualMamba_v2F", "90.0", "L064", s, p90, "0.9000", "0.0300", "1"])
                writer.writerow(["SOLAR_DualMamba_v2F", "120.0", "L064", s, p120, "0.9300", "0.0200", "1"])
            # L094 & L107: 1 lát đơn
            for pid in ["L094", "L107"]:
                writer.writerow(["SOLAR_DualMamba_v2F", "90.0", pid, 7, "32.0000", "0.9100", "0.0250", "1"])
                writer.writerow(["SOLAR_DualMamba_v2F", "120.0", pid, 7, "36.0000", "0.9400", "0.0150", "1"])
            tmp_csv = f.name

        try:
            targets, _ = select_median_targets_from_csv(tmp_csv, patients=["L058", "L064", "L094", "L107"])
            self.assertEqual(targets["L058"], 50)
            self.assertEqual(targets["L064"], 12)
            self.assertEqual(targets["L094"], 7)
            self.assertEqual(targets["L107"], 7)
        finally:
            if os.path.exists(tmp_csv):
                os.remove(tmp_csv)

    def test_checkpoint_mapping_for_90_and_120(self):
        dirs_90 = build_checkpoint_dirs("/ckpts", 90)
        self.assertEqual(dirs_90["LEARN"], os.path.join("/ckpts", "LEARN_90_rerun"))
        self.assertEqual(dirs_90["DuDoTrans"], os.path.join("/ckpts", "DuDoTrans_90"))
        self.assertEqual(dirs_90["RegFormer"], os.path.join("/ckpts", "RegFormer_90"))
        self.assertEqual(dirs_90["SOLAR v1"], os.path.join("/ckpts", "SOLAR_DualMamba_90"))
        self.assertEqual(dirs_90["SOLAR v2-F"], os.path.join("/ckpts", "SOLAR_DualMamba_v2F_90"))

        dirs_120 = build_checkpoint_dirs("/ckpts", 120)
        self.assertEqual(dirs_120["LEARN"], os.path.join("/ckpts", "LEARN_120"))
        self.assertEqual(dirs_120["DuDoTrans"], os.path.join("/ckpts", "DuDoTrans_120"))
        self.assertEqual(dirs_120["RegFormer"], os.path.join("/ckpts", "RegFormer_120"))
        self.assertEqual(dirs_120["SOLAR v1"], os.path.join("/ckpts", "SOLAR_DualMamba_120"))
        self.assertEqual(dirs_120["SOLAR v2-F"], os.path.join("/ckpts", "SOLAR_DualMamba_v2F_120"))

    def test_load_model_from_ckpt_uses_load_from_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            open(os.path.join(tmpdir, "last.ckpt"), "w").close()
            best = os.path.join(tmpdir, "v2f-epoch=15-val_psnr=35.1200.ckpt")
            open(best, "w").close()

            mock_model = MagicMock()
            mock_model.to.return_value = mock_model
            mock_model.eval.return_value = mock_model
            mock_model.hparams = {"n_iterations": 8, "untie_regularizer": True, "scan_impl": "cuda"}

            mock_mod = types.ModuleType("baselines.SOLAR_DualMamba.models")
            mock_cls = MagicMock()
            mock_cls.load_from_checkpoint.return_value = mock_model
            mock_mod.SOLAR_DualMamba_LA = mock_cls

            with patch.dict(sys.modules, {"baselines.SOLAR_DualMamba.models": mock_mod}):
                model, resolved, hparams = load_model_from_ckpt("SOLAR v2-F", tmpdir, device="cpu")

            self.assertIs(model, mock_model)
            self.assertEqual(resolved, best)
            self.assertTrue(hparams["untie_regularizer"])
            self.assertEqual(hparams["scan_impl"], "cuda")
            mock_cls.load_from_checkpoint.assert_called_once_with(best, map_location="cpu")

    def test_shared_vmax_err_and_metadata_and_mock_matplotlib_rendering(self):
        self.assertEqual(
            METHOD_COLUMNS,
            ["GT", "FBP", "DuDoTrans", "LEARN", "RegFormer", "SOLAR v1", "SOLAR v2-F"],
        )
        err1 = np.full((16, 16), 0.1, dtype=np.float32)
        err2 = np.full((16, 16), 0.3, dtype=np.float32)
        vmax_err = compute_shared_vmax_err([err1, err2])
        self.assertGreaterEqual(vmax_err, 0.3)

        # Kiểm thử hàm render với matplotlib được mock trên CPU local
        fake_plt = MagicMock()
        fake_fig = MagicMock()
        fake_ax = MagicMock()
        fake_plt.figure.return_value = fake_fig
        fake_fig.add_subplot.return_value = fake_ax
        fake_gs = MagicMock()
        fake_gs.__getitem__ = MagicMock(return_value="slot")

        fake_mpl = types.ModuleType("matplotlib")
        fake_mpl.use = MagicMock()
        fake_mpl.pyplot = fake_plt
        fake_gridspec_mod = types.ModuleType("matplotlib.gridspec")
        fake_gridspec_mod.GridSpec = MagicMock(return_value=fake_gs)

        gt_img = np.linspace(0.0, 1.0, 64, dtype=np.float32).reshape(8, 8)
        method_images = {m: gt_img.copy() for m in METHOD_COLUMNS}
        method_metrics = {
            m: {"psnr": 30.0, "ssim": 0.9, "rmse": 0.03, "mae": 0.02, "max_err": 0.1}
            for m in METHOD_COLUMNS
            if m != "GT"
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            out_png = os.path.join(tmpdir, "qualitative_90_L058_slice210.png")
            grid_png = os.path.join(tmpdir, "qualitative_90_grid.png")
            with patch.dict(
                sys.modules,
                {
                    "matplotlib": fake_mpl,
                    "matplotlib.pyplot": fake_plt,
                    "matplotlib.gridspec": fake_gridspec_mod,
                },
            ):
                render_slice_comparison_figure(
                    patient_id="L058",
                    slice_idx=210,
                    angle_deg=90.0,
                    method_images=method_images,
                    method_metrics=method_metrics,
                    vmax_err=0.25,
                    output_path=out_png,
                )
                slice_records = [
                    {
                        "patient_id": pid,
                        "slice_idx": idx,
                        "method_images": method_images,
                        "method_metrics": method_metrics,
                    }
                    for pid, idx in [("L058", 210), ("L064", 31), ("L094", 84), ("L107", 188)]
                ]
                render_angle_grid_figure(
                    angle_deg=90.0,
                    slice_records=slice_records,
                    vmax_err=0.25,
                    output_path=grid_png,
                )

            # Kiểm tra toàn bộ lệnh imshow ảnh CT dùng vmin=0.0, vmax=1.0 và ảnh lỗi dùng vmax=0.25
            imshow_calls = fake_ax.imshow.call_args_list
            ct_calls = [c for c in imshow_calls if c.kwargs.get("cmap") == "gray"]
            err_calls = [c for c in imshow_calls if c.kwargs.get("cmap") == "inferno"]
            self.assertEqual(len(ct_calls), 7 + 4 * 7)
            self.assertEqual(len(err_calls), 6 + 4 * 6)
            for c in ct_calls:
                self.assertEqual(c.kwargs["vmin"], 0.0)
                self.assertEqual(c.kwargs["vmax"], 1.0)
            for c in err_calls:
                self.assertEqual(c.kwargs["vmin"], 0.0)
                self.assertEqual(c.kwargs["vmax"], 0.25)

            self.assertEqual(fake_fig.savefig.call_count, 2)
            self.assertEqual(fake_plt.close.call_count, 2)

            meta = build_metadata_payload(
                git_commit="abc123",
                job_id="999",
                metrics_csv=str(REAL_V2_CSV),
                targets={"L058": 210, "L064": 31, "L094": 84, "L107": 188},
                selection_details={},
                angles_payload={"90": {"vmax_err": 0.25, "display_window": [0.0, 1.0]}},
            )
            encoded = json.dumps(meta)
            self.assertIn("abc123", encoded)
            self.assertIn("210", encoded)

    def test_load_model_from_ckpt_fails_fast_when_missing_or_last_only(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            open(os.path.join(tmpdir, "last.ckpt"), "w").close()
            with self.assertRaises(FileNotFoundError):
                load_model_from_ckpt("SOLAR v2-F", tmpdir, device="cpu")
        with self.assertRaises(FileNotFoundError):
            load_model_from_ckpt("LEARN", "/tmp/nonexistent_t45_dir_xyz", device="cpu")

    def test_load_target_slices_for_angle_matches_patient_and_slice_idx(self):
        class FakeTensor:
            def __init__(self, arr):
                self._arr = np.asarray(arr, dtype=np.float32)
                self.ndim = self._arr.ndim
            def unsqueeze(self, dim):
                return FakeTensor(np.expand_dims(self._arr, axis=dim))
            def float(self):
                return self

        class FakeProvider:
            def __init__(self, **kwargs):
                self.cache_only = True
                self.slices_path = [
                    "/cache/test/gt_size_256/L058_FD_3_1.CT.00000001.npy",
                    "/cache/test/gt_size_256/L058_FD_3_1.CT.00000210.npy",
                    "/cache/test/gt_size_256/L064_FD_3_1.CT.00000031.npy",
                ]
            def __getitem__(self, idx):
                p = self.slices_path[idx]
                gt = FakeTensor(np.ones((1, 8, 8), dtype=np.float32))
                fbp = FakeTensor(np.zeros((1, 8, 8), dtype=np.float32))
                sino = FakeTensor(np.zeros((1, 64, 512), dtype=np.float32))
                return p, gt, fbp, sino

        fake_provider_mod = types.ModuleType("data.CTSlice_Provider_LA")
        fake_provider_mod.LimitedAngleCT_Provider = FakeProvider

        with patch.dict(sys.modules, {"data.CTSlice_Provider_LA": fake_provider_mod}):
            loaded = load_target_slices_for_angle(
                dicom_dir="/dicom",
                cache_dir="/cache",
                angle_deg=90.0,
                targets={"L058": 210, "L064": 31},
            )
            self.assertEqual(loaded["L058"]["slice_idx"], 210)
            self.assertTrue(loaded["L058"]["slice_path"].endswith("00000210.npy"))
            self.assertEqual(loaded["L064"]["slice_idx"], 31)

            with self.assertRaises(FileNotFoundError):
                load_target_slices_for_angle(
                    dicom_dir="/dicom",
                    cache_dir="/cache",
                    angle_deg=90.0,
                    targets={"L058": 999},
                )

    def test_end_to_end_main_with_mocks(self):
        class FakeTensor:
            def __init__(self, arr):
                self._arr = np.asarray(arr, dtype=np.float32)
            def to(self, device):
                return self
            def detach(self):
                return self
            def cpu(self):
                return self
            def squeeze(self, dim=None):
                return FakeTensor(np.squeeze(self._arr, axis=dim) if dim is not None else np.squeeze(self._arr))
            def numpy(self):
                return self._arr

        fake_slices = {
            pid: {
                "slice_idx": idx,
                "slice_path": f"/cache/test/gt_size_256/{pid}_FD_3_1.CT.{idx:08d}.npy",
                "gt": FakeTensor(np.linspace(0.0, 1.0, 64, dtype=np.float32).reshape(1, 1, 8, 8)),
                "fbp_u": FakeTensor(np.full((1, 1, 8, 8), 0.2, dtype=np.float32)),
                "sino": FakeTensor(np.zeros((1, 1, 64, 512), dtype=np.float32)),
            }
            for pid, idx in [("L058", 210), ("L064", 31), ("L094", 84), ("L107", 188)]
        }

        fake_plt = MagicMock()
        fake_fig = MagicMock()
        fake_ax = MagicMock()
        fake_plt.figure.return_value = fake_fig
        fake_fig.add_subplot.return_value = fake_ax
        fake_gs = MagicMock()
        fake_gs.__getitem__ = MagicMock(return_value="slot")
        fake_mpl = types.ModuleType("matplotlib")
        fake_mpl.use = MagicMock()
        fake_mpl.pyplot = fake_plt
        fake_gs_mod = types.ModuleType("matplotlib.gridspec")
        fake_gs_mod.GridSpec = MagicMock(return_value=fake_gs)

        def fake_load_model(method_label, ckpt_dir_or_file, device):
            m = MagicMock()
            m.side_effect = lambda fbp, sino: FakeTensor(np.full((1, 1, 8, 8), 0.5, dtype=np.float32))
            return m, os.path.join(ckpt_dir_or_file, "best-val_psnr=32.0.ckpt"), {"n_iterations": 8, "untie_regularizer": True, "scan_impl": "cuda"}

        with tempfile.TemporaryDirectory() as tmpdir, \
             patch("scripts.render_t4_qualitative_hpcuit.load_target_slices_for_angle", return_value=fake_slices), \
             patch("scripts.render_t4_qualitative_hpcuit.load_model_from_ckpt", side_effect=fake_load_model), \
             patch("scripts.render_t4_qualitative_hpcuit.compute_slice_metrics", return_value=(31.5, 0.91, 0.028)), \
             patch.dict(sys.modules, {"matplotlib": fake_mpl, "matplotlib.pyplot": fake_plt, "matplotlib.gridspec": fake_gs_mod}), \
             patch.object(sys, "argv", [
                 "render_t4_qualitative_hpcuit.py",
                 "--metrics_csv", str(REAL_V2_CSV),
                 "--ckpt_root", tmpdir,
                 "--output_dir", tmpdir,
                 "--angles", "90", "120",
                 "--job_id", "777",
                 "--device", "cpu",
             ]):
            render_main()
            meta_file = os.path.join(tmpdir, "qualitative_metadata.json")
            self.assertTrue(os.path.isfile(meta_file))
            with open(meta_file, "r", encoding="utf-8") as f:
                meta = json.load(f)
            self.assertEqual(meta["targets"], {"L058": 210, "L064": 31, "L094": 84, "L107": 188})
            self.assertEqual(meta["job_id"], "777")
            self.assertIn("90", meta["angles"])
            self.assertIn("120", meta["angles"])
            self.assertEqual(meta["angles"]["90"]["slices"]["L058"]["metrics"]["SOLAR v2-F"]["psnr"], 31.5)
            # 2 góc * (4 ảnh từng bệnh nhân + 1 ảnh lưới) = 10 lần gọi savefig
            self.assertEqual(fake_fig.savefig.call_count, 10)


if __name__ == "__main__":
    unittest.main()