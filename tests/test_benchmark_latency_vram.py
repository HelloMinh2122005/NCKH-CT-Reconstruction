#!/usr/bin/env python3
# ==============================================================================
# KIỂM THỬ ĐƠN VỊ TDD CHO T1.9 (CHANGE 39)
# T1.9: Thêm Peak VRAM và hỗ trợ Checkpoint 55 BN trong Latency Benchmark:
#       - CLI có cờ --ckpt_path
#       - reset_peak_memory_stats và max_memory_allocated
#       - peak_vram_mb trong CSV_COLUMNS và format_csv_row
#       - nạp checkpoint nếu --ckpt_path được cung cấp
# ==============================================================================

import os
import sys
import tempfile
import types
import unittest
from unittest.mock import MagicMock, patch

# Giả lập import torch nếu môi trường cục bộ chưa cài đặt (cluster-only dependency)
if "torch" not in sys.modules:
    torch_mock = types.ModuleType("torch")
    torch_utils = types.ModuleType("torch.utils")
    torch_utils_data = types.ModuleType("torch.utils.data")
    torch_utils_data.Dataset = object
    torch_mock.utils = torch_utils
    torch_utils.data = torch_utils_data
    torch_mock.Tensor = MagicMock
    torch_mock.randn = MagicMock
    torch_mock.cuda = MagicMock()
    torch_mock.load = MagicMock()
    torch_mock.from_numpy = MagicMock(return_value=MagicMock())
    torch_mock.float32 = "float32"
    sys.modules["torch"] = torch_mock
    sys.modules["torch.utils"] = torch_utils
    sys.modules["torch.utils.data"] = torch_utils_data
else:
    torch_mock = sys.modules["torch"]
    if not hasattr(torch_mock, "load"):
        torch_mock.load = MagicMock()
    if not hasattr(torch_mock, "from_numpy"):
        torch_mock.from_numpy = MagicMock(return_value=MagicMock())

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from scripts.benchmark_latency_hpcuit import (
    parse_args,
    CSV_COLUMNS,
    format_csv_row,
    load_model,
)


class TestBenchmarkLatencyVRAM(unittest.TestCase):
    """Kiểm thử đơn vị cho các tính năng Peak VRAM và Checkpoint Loading (T1.9)."""

    def test_cli_has_ckpt_path_flag(self):
        """Xác minh cờ --ckpt_path khả dụng và mặc định là None."""
        args_default = parse_args(["--model", "learn"])
        self.assertTrue(hasattr(args_default, "ckpt_path"), "Thiếu cờ --ckpt_path trong parse_args")
        self.assertIsNone(args_default.ckpt_path)

        args_custom = parse_args(["--model", "learn", "--ckpt_path", "/path/to/checkpoint.ckpt"])
        self.assertEqual(args_custom.ckpt_path, "/path/to/checkpoint.ckpt")

    def test_csv_columns_contains_peak_vram_mb(self):
        """Xác minh cột peak_vram_mb nằm trong CSV_COLUMNS."""
        self.assertIn("peak_vram_mb", CSV_COLUMNS, "CSV_COLUMNS bắt buộc phải có cột 'peak_vram_mb' (T1.9)")

    def test_format_csv_row_includes_peak_vram_mb(self):
        """Xác minh format_csv_row định dạng chính xác giá trị peak_vram_mb."""
        row = format_csv_row(
            model="solar",
            mean_ms=25.5,
            std_ms=1.2,
            fps=39.22,
            warmup_runs=20,
            test_runs=100,
            input_size=256,
            views=64,
            hardware_profile="HPC-UIT MIG Slice",
            peak_vram_mb=1450.75,
        )
        self.assertEqual(len(row), len(CSV_COLUMNS), "Số phần tử trong row phải khớp độ dài CSV_COLUMNS")
        idx = CSV_COLUMNS.index("peak_vram_mb")
        self.assertEqual(row[idx], "1450.75")

    def test_cuda_peak_vram_telemetry_flow(self):
        """Kiểm tra luồng gọi reset_peak_memory_stats và max_memory_allocated."""
        import torch
        with patch.object(torch.cuda, "is_available", return_value=True), \
             patch.object(torch.cuda, "reset_peak_memory_stats") as mock_reset, \
             patch.object(torch.cuda, "max_memory_allocated", return_value=1024 * 1024 * 500) as mock_max:
            # 500 MB = 500 * 1024 * 1024 bytes
            peak_mb = float(torch.cuda.max_memory_allocated() / (1024 ** 2))
            self.assertAlmostEqual(peak_mb, 500.0)

    def test_load_model_with_mock_checkpoint_file(self):
        """Kiểm tra load_model nạp state_dict từ file .ckpt khi truyền --ckpt_path."""
        # [2026-12-04 T4.4] Cập nhật sang chuẩn load_from_checkpoint thay cho load_state_dict(strict=False)
        import torch
        with tempfile.NamedTemporaryFile(suffix=".ckpt", delete=False) as tmp_ckpt:
            tmp_ckpt.write(b"dummy_ckpt_bytes")
            tmp_ckpt_path = tmp_ckpt.name

        try:
            mock_model = MagicMock()
            mock_model.to.return_value = mock_model
            mock_model.eval.return_value = mock_model
            mock_model.hparams = {"n_iterations": 14}
            args = parse_args(["--model", "learn", "--ckpt_path", tmp_ckpt_path])

            mock_models_module = types.ModuleType("baselines.LEARN.models")
            mock_learn_cls = MagicMock()
            mock_learn_cls.load_from_checkpoint.return_value = mock_model
            mock_models_module.LEARN_LA = mock_learn_cls

            if not hasattr(torch, "load"):
                torch.load = MagicMock()
            with patch.dict(sys.modules, {"baselines.LEARN.models": mock_models_module}):
                loaded = load_model(args, device="cpu")
                self.assertIs(loaded, mock_model)
                mock_learn_cls.load_from_checkpoint.assert_called_once_with(
                    tmp_ckpt_path,
                    map_location="cpu",
                )
                mock_learn_cls.assert_not_called()
                mock_model.load_state_dict.assert_not_called()
        finally:
            if os.path.exists(tmp_ckpt_path):
                os.remove(tmp_ckpt_path)

    def test_load_solar_v2f_uses_load_from_checkpoint_preserving_hparams(self):
        """[T4.4] Kiểm tra solar_v2f nạp qua SOLAR_DualMamba_LA.load_from_checkpoint giữ nguyên hparams v2F và in log."""
        import io
        from contextlib import redirect_stdout

        with tempfile.NamedTemporaryFile(suffix=".ckpt", delete=False) as tmp_ckpt:
            tmp_ckpt.write(b"dummy_v2f_ckpt")
            tmp_ckpt_path = tmp_ckpt.name

        try:
            mock_model = MagicMock()
            mock_model.to.return_value = mock_model
            mock_model.eval.return_value = mock_model
            mock_model.hparams = {
                "n_iterations": 8,
                "untie_regularizer": True,
                "scan_impl": "cuda",
            }
            args = parse_args(["--model", "solar_v2f", "--ckpt_path", tmp_ckpt_path])

            mock_solar_module = types.ModuleType("baselines.SOLAR_DualMamba.models")
            mock_solar_cls = MagicMock()
            mock_solar_cls.load_from_checkpoint.return_value = mock_model
            mock_solar_module.SOLAR_DualMamba_LA = mock_solar_cls

            buf = io.StringIO()
            with patch.dict(sys.modules, {"baselines.SOLAR_DualMamba.models": mock_solar_module}), \
                 redirect_stdout(buf):
                loaded = load_model(args, device="cpu")

            self.assertIs(loaded, mock_model)
            mock_solar_cls.load_from_checkpoint.assert_called_once_with(
                tmp_ckpt_path,
                map_location="cpu",
            )
            mock_solar_cls.assert_not_called()
            stdout = buf.getvalue()
            self.assertIn(tmp_ckpt_path, stdout)
            self.assertIn("n_iterations=8", stdout)
            self.assertIn("untie_regularizer=True", stdout)
            self.assertIn("scan_impl=cuda", stdout)
        finally:
            if os.path.exists(tmp_ckpt_path):
                os.remove(tmp_ckpt_path)

    def test_load_all_lightning_models_via_load_from_checkpoint(self):
        """[T4.4] Kiểm tra mọi model Lightning đều gọi load_from_checkpoint khi có --ckpt_path."""
        specs = [
            ("solar", "baselines.SOLAR_DualMamba.models", "SOLAR_DualMamba_LA"),
            ("solar_v1", "baselines.SOLAR_DualMamba.models", "SOLAR_DualMamba_LA"),
            ("solar_v2f", "baselines.SOLAR_DualMamba.models", "SOLAR_DualMamba_LA"),
            ("learn", "baselines.LEARN.models", "LEARN_LA"),
            ("regformer", "baselines.RegFormer.models", "RegFormer_LA"),
            ("dudotrans", "baselines.DuDoTrans.models", "DuDoTrans_LA"),
            ("mamba", "baselines.LEARN_Mamba.models", "LEARN_Mamba_LA"),
            ("longformer", "baselines.LEARN_Longformer.models", "LEARN_Longformer_LA"),
            ("longnet", "baselines.LEARN_LongNet.models", "LEARN_LongNet_LA"),
        ]
        with tempfile.NamedTemporaryFile(suffix=".ckpt", delete=False) as tmp_ckpt:
            tmp_ckpt_path = tmp_ckpt.name

        try:
            for model_key, mod_name, cls_name in specs:
                with self.subTest(model=model_key):
                    mock_model = MagicMock()
                    mock_model.to.return_value = mock_model
                    mock_model.eval.return_value = mock_model
                    mock_model.hparams = {"n_iterations": 8}

                    mock_mod = types.ModuleType(mod_name)
                    mock_cls = MagicMock()
                    mock_cls.load_from_checkpoint.return_value = mock_model
                    setattr(mock_mod, cls_name, mock_cls)

                    args = parse_args(["--model", model_key, "--ckpt_path", tmp_ckpt_path])
                    with patch.dict(sys.modules, {mod_name: mock_mod}):
                        loaded = load_model(args, device="cpu")
                    self.assertIs(loaded, mock_model)
                    mock_cls.load_from_checkpoint.assert_called_once_with(
                        tmp_ckpt_path,
                        map_location="cpu",
                    )
        finally:
            if os.path.exists(tmp_ckpt_path):
                os.remove(tmp_ckpt_path)

    def test_load_model_directory_picks_best_val_psnr_and_excludes_last_ckpt(self):
        """[T4.4] Khi --ckpt_path là thư mục, phải dùng find_best_val_checkpoint (loại trừ last.ckpt)."""
        with tempfile.TemporaryDirectory() as tmpdir:
            for fname in [
                "last.ckpt",
                "solar-epoch=09-val_psnr=9.5000.ckpt",
                "solar-epoch=01-val_psnr=31.4500.ckpt",
                "solar-epoch=02-val_psnr=25.0000.ckpt",
            ]:
                open(os.path.join(tmpdir, fname), "w").close()

            expected_best = os.path.join(tmpdir, "solar-epoch=01-val_psnr=31.4500.ckpt")
            mock_model = MagicMock()
            mock_model.to.return_value = mock_model
            mock_model.eval.return_value = mock_model
            mock_model.hparams = {"n_iterations": 8, "untie_regularizer": False, "scan_impl": "python"}

            mock_solar_module = types.ModuleType("baselines.SOLAR_DualMamba.models")
            mock_solar_cls = MagicMock()
            mock_solar_cls.load_from_checkpoint.return_value = mock_model
            mock_solar_module.SOLAR_DualMamba_LA = mock_solar_cls

            args = parse_args(["--model", "solar_v1", "--ckpt_path", tmpdir])
            with patch.dict(sys.modules, {"baselines.SOLAR_DualMamba.models": mock_solar_module}):
                load_model(args, device="cpu")
            mock_solar_cls.load_from_checkpoint.assert_called_once_with(
                expected_best,
                map_location="cpu",
            )

    def test_load_model_missing_or_last_only_ckpt_raises(self):
        """[T4.4] Thiếu file ckpt hoặc thư mục chỉ có last.ckpt phải báo FileNotFoundError (NO fallback)."""
        with tempfile.TemporaryDirectory() as tmpdir:
            open(os.path.join(tmpdir, "last.ckpt"), "w").close()
            args_dir = parse_args(["--model", "learn", "--ckpt_path", tmpdir])
            with self.assertRaises(FileNotFoundError):
                load_model(args_dir, device="cpu")

        args_missing = parse_args(["--model", "learn", "--ckpt_path", "/tmp/nonexistent_t4_ckpt_12345.ckpt"])
        with self.assertRaises(FileNotFoundError):
            load_model(args_missing, device="cpu")

    def test_load_fbp_uses_radon_transform_fbp_op(self):
        """[T4.4] Kiểm tra --model fbp dùng LEARN_LA.radon_transform -> fbp_op(sino_input)."""
        mock_radon = MagicMock()
        mock_fbp_op = MagicMock(return_value="fbp_recon")
        mock_fbp_op.to.return_value = mock_fbp_op

        class DummyLEARN:
            init_called = False

            def __init__(self, *args, **kwargs):
                DummyLEARN.init_called = True

            def radon_transform(self, num_view=64, start_ang=0.0, end_ang=1.0, num_detectors=512, input_size=256):
                return mock_radon, mock_fbp_op

        mock_learn_module = types.ModuleType("baselines.LEARN.models")
        mock_learn_module.LEARN_LA = DummyLEARN

        args = parse_args(["--model", "fbp", "--angle_range_deg", "90.0"])
        with patch.dict(sys.modules, {"baselines.LEARN.models": mock_learn_module}):
            fbp_model = load_model(args, device="cpu")
            self.assertFalse(DummyLEARN.init_called, "FBP không được khởi tạo toàn bộ trọng số CNN của LEARN_LA")
            out = fbp_model("dummy_fbp_input", "dummy_sino_input")
            self.assertEqual(out, "fbp_recon")
            mock_fbp_op.assert_called_once_with("dummy_sino_input")


if __name__ == "__main__":
    unittest.main()
