#!/usr/bin/env python3
"""
Unit tests cho kịch bản Slurm scripts/benchmark_latency_hpcuit.sh (TDD Red-Green).
Kiểm thử tính hợp lệ cú pháp bash, các chỉ thị SBATCH theo chuẩn HPC-UIT,
và các tham số gọi kịch bản benchmark độ trễ suy luận Wave E.
"""

import os
import subprocess
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT_PATH = REPO_ROOT / "scripts" / "benchmark_latency_hpcuit.sh"
SLURM_LINT_PATH = REPO_ROOT.parent.parent / ".claude" / "tools" / "slurm_lint.py"


class TestBenchmarkLatencyScript(unittest.TestCase):
    """Kiểm tra kịch bản sbatch benchmark_latency_hpcuit.sh."""

    def test_script_exists(self):
        """Kịch bản scripts/benchmark_latency_hpcuit.sh bắt buộc phải tồn tại."""
        self.assertTrue(SCRIPT_PATH.is_file(), f"Tệp không tồn tại: {SCRIPT_PATH}")

    def test_bash_syntax_validity(self):
        """Cú pháp bash phải hoàn toàn hợp lệ (kiểm tra bằng bash -n)."""
        result = subprocess.run(["bash", "-n", str(SCRIPT_PATH)], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, f"Lỗi cú pháp bash: {result.stderr}")

    def test_slurm_lint_pass(self):
        """Kịch bản phải vượt qua kiểm tra của slurm_lint.py trên profile hpc-uit."""
        self.assertTrue(SLURM_LINT_PATH.is_file(), f"Không tìm thấy slurm_lint.py tại: {SLURM_LINT_PATH}")
        result = subprocess.run(
            ["python3", str(SLURM_LINT_PATH), "--profile", "hpc-uit", str(SCRIPT_PATH)],
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, f"slurm_lint thất bại: {result.stdout}\n{result.stderr}")
        self.assertIn("PASS", result.stdout, "Kết quả slurm_lint phải chứa PASS")

    def test_required_sbatch_directives(self):
        """Kiểm tra các chỉ thị SBATCH cấu hình phân vùng normal MIG gpu:2g.35gb:1."""
        content = SCRIPT_PATH.read_text(encoding="utf-8")
        self.assertIn("#SBATCH --job-name=benchmark_latency_hpcuit", content)
        self.assertIn("#SBATCH --partition=normal", content)
        self.assertIn("#SBATCH --gres=gpu:2g.35gb:1", content)
        self.assertIn("#SBATCH --mem=16G", content)
        self.assertIn("#SBATCH --time=00:30:00", content)
        self.assertIn("#SBATCH --cpus-per-task=8", content)
        self.assertIn("scripts/output-hpc-uit/benchmark_latency_hpcuit/log/%j.out", content)
        self.assertIn("scripts/output-hpc-uit/benchmark_latency_hpcuit/log/%j.err", content)

    def test_git_commit_logged(self):
        """Kịch bản phải ghi lại thông tin commit git (git rev-parse HEAD)."""
        content = SCRIPT_PATH.read_text(encoding="utf-8")
        self.assertIn("rev-parse HEAD", content, "Kịch bản phải chứa lệnh truy vấn git rev-parse HEAD")

    def test_no_forbidden_home_paths(self):
        """Kịch bản không được chứa đường dẫn /home/ cho dữ liệu, checkpoint hoặc log."""
        content = SCRIPT_PATH.read_text(encoding="utf-8")
        for line in content.splitlines():
            line_clean = line.strip()
            if line_clean.startswith("#") or not line_clean:
                continue
            self.assertNotIn("/home/doanhbc", line_clean, "Không dùng /home/doanhbc trong kịch bản")
            self.assertNotIn("/home/phandinhminh", line_clean, "Không dùng /home/phandinhminh trong kịch bản")

    def test_invokes_python_benchmark_with_wave_e_protocol(self):
        """Kịch bản phải gọi scripts/benchmark_latency_hpcuit.py với đầy đủ tham số Wave E."""
        content = SCRIPT_PATH.read_text(encoding="utf-8")
        self.assertIn("scripts/benchmark_latency_hpcuit.py", content)
        self.assertIn("--warmup_runs 20", content)
        self.assertIn("--test_runs 100", content)
        self.assertIn("--angle_range_deg 90.0", content)
        self.assertIn("--hardware_profile", content)
        self.assertIn("--output_csv", content)

    def test_t4_fresh_csv_and_unified_models_and_checkpoint_mapping(self):
        """[T4.4] Kiểm tra CSV mới tách biệt 42423, danh sách 6 mô hình thống nhất và ánh xạ checkpoint 55p."""
        import re
        import tempfile

        content = SCRIPT_PATH.read_text(encoding="utf-8")
        self.assertIn('CSV_OUTPUT="$REPO/reports/hpc-uit-55p/benchmark_latency_t4_results.csv"', content)
        self.assertIn('rm -f "$CSV_OUTPUT"', content)

        active_code = "\n".join(
            line for line in content.splitlines() if line.strip() and not line.strip().startswith("#")
        )
        self.assertNotIn("reports/benchmark_latency_results.csv", active_code)
        self.assertNotIn("reports/hpc-uit-55p/benchmark_latency_results.csv", active_code)
        self.assertIn('TARGET_MODELS=("fbp" "dudotrans" "learn" "regformer" "solar_v1" "solar_v2f")', content)

        for expected_dir in [
            "saved_models_55p/LEARN_90_rerun",
            "saved_models_55p/SOLAR_DualMamba_90",
            "saved_models_55p/SOLAR_DualMamba_v2F_90",
            "saved_models_55p/RegFormer_90",
            "saved_models_55p/DuDoTrans_90",
        ]:
            self.assertIn(expected_dir, content, f"Thiếu ánh xạ checkpoint {expected_dir}")

        # Kiểm thử thực thi bash hàm check_wave_a_checkpoint
        m = re.search(r"(check_wave_a_checkpoint\(\)\s*\{.*?\n\})", content, re.DOTALL)
        self.assertIsNotNone(m, "Không tìm thấy hàm check_wave_a_checkpoint")
        fn_def = m.group(1)

        with tempfile.TemporaryDirectory() as tmp:
            # 1) fbp không cần checkpoint
            r_fbp = subprocess.run(
                ["bash", "-c", f'set -euo pipefail; REPO="{tmp}"; {fn_def}; check_wave_a_checkpoint fbp; echo "CKPT=$FOUND_CKPT"'],
                capture_output=True,
                text=True,
            )
            self.assertEqual(r_fbp.returncode, 0, r_fbp.stderr)
            self.assertIn("CKPT=\n", r_fbp.stdout)

            # 2) Thiếu thư mục checkpoint của solar_v2f -> phải fail-fast (exit 1)
            r_missing = subprocess.run(
                ["bash", "-c", f'set -euo pipefail; REPO="{tmp}"; {fn_def}; check_wave_a_checkpoint solar_v2f'],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(r_missing.returncode, 0)

            # 3) Thư mục chỉ có last.ckpt -> phải fail-fast (exit 1)
            v2f_dir = os.path.join(tmp, "saved_models_55p", "SOLAR_DualMamba_v2F_90")
            os.makedirs(v2f_dir, exist_ok=True)
            open(os.path.join(v2f_dir, "last.ckpt"), "w").close()
            r_last_only = subprocess.run(
                ["bash", "-c", f'set -euo pipefail; REPO="{tmp}"; {fn_def}; check_wave_a_checkpoint solar_v2f'],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(r_last_only.returncode, 0)

            # 4) Chọn checkpoint val_psnr cao nhất theo giá trị số (loại trừ last.ckpt)
            open(os.path.join(v2f_dir, "solar-epoch=05-val_psnr=9.9000.ckpt"), "w").close()
            best_ckpt = os.path.join(v2f_dir, "solar-epoch=03-val_psnr=31.2500.ckpt")
            open(best_ckpt, "w").close()
            open(os.path.join(v2f_dir, "solar-epoch=08-val_psnr=29.1000.ckpt"), "w").close()
            r_best = subprocess.run(
                ["bash", "-c", f'set -euo pipefail; REPO="{tmp}"; {fn_def}; check_wave_a_checkpoint solar_v2f; echo "CKPT=$FOUND_CKPT"'],
                capture_output=True,
                text=True,
            )
            self.assertEqual(r_best.returncode, 0, r_best.stderr)
            self.assertIn(f"CKPT={best_ckpt}", r_best.stdout)


if __name__ == "__main__":
    unittest.main()
