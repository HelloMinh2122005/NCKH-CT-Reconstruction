#!/usr/bin/env python3
# ==============================================================================
# KIỂM THỬ HỢP ĐỒNG CHO 9 KỊCH BẢN SBATCH SOLAR v2 & LEARN-90 RERUN (HPC-UIT)
# Chạy thuần Python (không cần PyTorch/GPU):
#   python3 -m unittest tests/test_solar_v2_scripts.py -v
# Kiểm tra:
#   1. Tồn tại, cú pháp bash -n, và slurm_lint --profile hpc-uit (0 lỗi, 0 cảnh báo)
#   2. Phân vùng / GRES / walltime đúng cấu hình từng script (diag, smoke, v2-P, v2-F, LEARN_90_rerun, rescore, test)
#   3. Cờ v2-P / v2-F đầy đủ, E=30, seed 42, 55 BN train, cô lập saved_models_55p/
#   4. Hàng rào fail-fast T1.6 trong cả 4 script train v2 (trừ khi ALLOW_RESUME=1) và LEARN_90_rerun
#   5. rescore_val_l110_hpcuit.sh và test_solar_v2_hpcuit.sh dùng CSV mới, không ghi đè CSV v1
# ==============================================================================

import json
import os
import re
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
WORKSPACE_ROOT = os.path.abspath(os.path.join(REPO_ROOT, "..", ".."))
LINTER_PATH = os.path.join(WORKSPACE_ROOT, ".claude", "tools", "slurm_lint.py")

FROZEN_TRAIN_PATIENTS = [
    "L004", "L006", "L012", "L014", "L019", "L024", "L027", "L030", "L033", "L035",
    "L036", "L043", "L044", "L045", "L048", "L049", "L056", "L057", "L071", "L072",
    "L075", "L077", "L079", "L081", "L082", "L111", "L113", "L114", "L116", "L121",
    "L123", "L125", "L127", "L129", "L131", "L133", "L134", "L136", "L138", "L143",
    "L144", "L145", "L147", "L148", "L150", "L154", "L160", "L163", "L166", "L170",
    "L171", "L172", "L175", "L178", "L179",
]

ALL_V2_SCRIPTS = [
    "diag_solar_v2_gpu_hpcuit.sh",
    "smoke_solar_v2_timing_hpcuit.sh",
    "train_solar_v2p_90.sh",
    "train_solar_v2p_120.sh",
    "train_solar_v2f_90.sh",
    "train_solar_v2f_120.sh",
    "train_learn_la_90_rerun.sh",
    "rescore_val_l110_hpcuit.sh",
    "test_solar_v2_hpcuit.sh",
]

V2_TRAIN_SCRIPTS = [
    ("train_solar_v2p_90.sh", "90", "14", "SOLAR_DualMamba_v2P_90", "60:00:00"),
    ("train_solar_v2p_120.sh", "120", "14", "SOLAR_DualMamba_v2P_120", "60:00:00"),
    ("train_solar_v2f_90.sh", "90", "8", "SOLAR_DualMamba_v2F_90", "40:00:00"),
    ("train_solar_v2f_120.sh", "120", "8", "SOLAR_DualMamba_v2F_120", "40:00:00"),
]


def _script_path(name: str) -> str:
    return os.path.join(REPO_ROOT, "scripts", name)


def _read_script(name: str) -> str:
    with open(_script_path(name), "r", encoding="utf-8") as f:
        return f.read()


def _extract_bash_array(content: str, var_name: str) -> list:
    match = re.search(rf"{var_name}=\(([^)]+)\)", content)
    if not match:
        return []
    return re.findall(r'"([^"]+)"', match.group(1))


class TestSolarV2Scripts(unittest.TestCase):
    """Kiểm thử hợp đồng đầy đủ cho 9 kịch bản Slurm mới của SOLAR v2 và LEARN-90 rerun."""

    def test_all_9_scripts_exist_and_valid_bash(self):
        for name in ALL_V2_SCRIPTS:
            p = _script_path(name)
            self.assertTrue(os.path.isfile(p), f"Thiếu script {name}")
            res = subprocess.run(["bash", "-n", p], capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, f"bash -n lỗi trên {name}: {res.stderr}")

    @unittest.skipUnless(
        os.path.isfile(LINTER_PATH),
        f"Không tìm thấy slurm_lint.py ngoài repo tại {LINTER_PATH} (bỏ qua trên node tính toán)",
    )
    def test_all_9_scripts_pass_slurm_lint_zero_errors_zero_warnings(self):
        paths = [_script_path(n) for n in ALL_V2_SCRIPTS]
        res = subprocess.run(
            [sys.executable, LINTER_PATH, "--profile", "hpc-uit", "--json", *paths],
            capture_output=True,
            text=True,
        )
        self.assertEqual(res.returncode, 0, f"slurm_lint thất bại:\n{res.stdout}\n{res.stderr}")
        payload = json.loads(res.stdout)
        self.assertEqual(payload["passed"], len(ALL_V2_SCRIPTS))
        self.assertEqual(payload["failed"], 0)
        for item in payload["results"]:
            self.assertEqual(item["errors"], [], f"Lỗi lint trên {item['script']}: {item['errors']}")
            self.assertEqual(item["warnings"], [], f"Cảnh báo lint trên {item['script']}: {item['warnings']}")

    def test_common_hpcuit_hygiene_all_9_scripts(self):
        for name in ALL_V2_SCRIPTS:
            stem = os.path.splitext(name)[0]
            content = _read_script(name)
            self.assertIn("set -euo pipefail", content, f"{name} thiếu set -euo pipefail")
            trap_pos = content.find("trap cleanup EXIT")
            mkdir_pos = content.find("mkdir -p")
            self.assertNotEqual(trap_pos, -1, f"{name} thiếu trap cleanup EXIT")
            self.assertNotEqual(mkdir_pos, -1, f"{name} thiếu mkdir -p")
            self.assertLess(trap_pos, mkdir_pos, f"{name}: trap cleanup EXIT phải trước mkdir -p")

            self.assertIn(
                f"#SBATCH --output=/datastore/doanhbc/minhdphan/NCKH-CT-Reconstruction/scripts/output-hpc-uit/{stem}/log/%j.out",
                content,
            )
            self.assertIn(
                f"#SBATCH --error=/datastore/doanhbc/minhdphan/NCKH-CT-Reconstruction/scripts/output-hpc-uit/{stem}/log/%j.err",
                content,
            )
            self.assertNotIn("scripts/output/", content, f"{name} không được tham chiếu scripts/output/")
            self.assertIn('git -C "$REPO" rev-parse HEAD', content)
            self.assertIn("nvidia-smi", content)
            self.assertIn("export XDG_CACHE_HOME=/datastore/doanhbc/minhdphan/cache", content)

            active_code = "\n".join(
                ln for ln in content.splitlines() if ln.strip() and not ln.strip().startswith("#")
            )
            self.assertNotIn("/datastore/uittogether3/", active_code)

    def test_diag_script_contract(self):
        c = _read_script("diag_solar_v2_gpu_hpcuit.sh")
        self.assertIn("#SBATCH --partition=small", c)
        self.assertIn("#SBATCH --gres=gpu:1g.18gb:1", c)
        self.assertIn("#SBATCH --time=00:30:00", c)
        self.assertIn("test_solar_v2_switches.py", c)
        self.assertIn("test_diag_fbp_normal_operator.py", c)
        self.assertIn("test_solar_v2_scripts.py", c)
        self.assertIn("-m pytest", c)
        self.assertIn("-m unittest", c)
        self.assertIn("tests/diag_fbp_normal_operator.py", c)
        self.assertIn("--device cuda", c)
        self.assertIn("saved_models_55p/SOLAR_DualMamba_${ANGLE}", c)
        self.assertIn("--fastscan_check", c)

    def test_smoke_timing_script_contract(self):
        c = _read_script("smoke_solar_v2_timing_hpcuit.sh")
        self.assertIn("#SBATCH --partition=normal", c)
        self.assertIn("#SBATCH --gres=gpu:2g.35gb:1", c)
        self.assertIn("#SBATCH --time=01:00:00", c)
        self.assertIn("--limit_train_batches 200", c)
        self.assertIn("--limit_val_batches 8", c)
        self.assertIn("--timing_report true", c)
        self.assertIn("run_variant P", c)
        self.assertIn("run_variant F", c)
        self.assertIn("run_variant V1_PY", c)
        self.assertIn("run_variant V1_CUDA", c)
        self.assertIn("saved_models_55p/_smoke_v2_timing_${JOB_TAG}", c)

    def test_v2_train_scripts_flags_isolation_and_t16_allow_resume_guard(self):
        for fname, angle, k_iters, model_dir, walltime in V2_TRAIN_SCRIPTS:
            c = _read_script(fname)
            self.assertIn("#SBATCH --partition=normal", c)
            self.assertIn("#SBATCH --gres=gpu:2g.35gb:1", c)
            self.assertIn(f"#SBATCH --time={walltime}", c)
            self.assertIn(f'ANGLE="{angle}"', c)
            self.assertIn(f"N_ITER={k_iters}", c)
            self.assertIn('MAX_EPOCHS="${MAX_EPOCHS:-30}"', c)
            # [2026-12-07 B1] v2-F hỗ trợ SEED=42/43/44; v2-P vẫn giữ cứng --seed 42
            if "v2f_" in fname:
                self.assertIn('SEED="${SEED:-42}"', c)
                self.assertIn('--seed "$SEED"', c)
            else:
                self.assertIn("--seed 42", c)
            self.assertIn('OUTPUT_DIR="$REPO/saved_models_55p/' + model_dir.replace(f"_{angle}", "_${ANGLE}") + '"', c)
            self.assertEqual(_extract_bash_array(c, "TRAIN_PATIENTS"), FROZEN_TRAIN_PATIENTS)
            self.assertEqual(_extract_bash_array(c, "VAL_PATIENTS"), ["L110"])

            # Toàn bộ công tắc v2 được truyền tường minh
            for flag in [
                "--untie_regularizer true",
                '--scan_impl "$SCAN_IMPL"',
                "--sino_target consistent",
                "--sino_loss_norm rel",
                "--sino_loss_weight 0.1",
                "--val_metric_range gt_minmax",
                "--cg_curv_guard true",
                "--cg_guard_eta 0.5",
                "--no_wd_on_scalars false",
                "--timing_report true",
                '--cg_iters "$CG_ITERS"',
                '--n_iterations "$N_ITER"',
                '--max_epochs "$MAX_EPOCHS"',
            ]:
                self.assertIn(flag, c, f"{fname} thiếu cờ {flag}")

            # Kiểm tra T1.6 fail-fast guard + opt-in ALLOW_RESUME=1
            self.assertIn('ALLOW_RESUME="${ALLOW_RESUME:-0}"', c)
            self.assertIn('find "$OUTPUT_DIR" -name "*.ckpt" 2>/dev/null | grep -q .', c)
            self.assertIn('if [ "$ALLOW_RESUME" = "1" ]; then', c)
            self.assertIn("exit 1", c)

    def test_runtime_t16_guard_blocks_by_default_and_allows_explicit_resume(self):
        """Kiểm thử thực thi bash hàng rào T1.6 + ALLOW_RESUME=1 trích từ train_solar_v2p_90.sh."""
        content = _read_script("train_solar_v2p_90.sh")
        m = re.search(
            r'(ALLOW_RESUME="\$\{ALLOW_RESUME:-0\}".*?^fi)\n',
            content,
            re.DOTALL | re.MULTILINE,
        )
        self.assertIsNotNone(m, "Không tìm thấy khối bảo vệ ALLOW_RESUME/T1.6 trong train_solar_v2p_90.sh")
        guard_block = m.group(1)

        with tempfile.TemporaryDirectory() as tmp:
            cmd_prefix = f'set -euo pipefail; OUTPUT_DIR="{tmp}"; ' + guard_block + '; echo "EXTRA=${EXTRA_ARGS[*]:-}"'

            # 1) Thư mục trống -> cho phép chạy mới
            r_empty = subprocess.run(["bash", "-c", cmd_prefix], capture_output=True, text=True)
            self.assertEqual(r_empty.returncode, 0, r_empty.stderr)
            self.assertIn("EXTRA=", r_empty.stdout)

            # 2) Có bất kỳ .ckpt nào và ALLOW_RESUME=0 -> dừng lỗi ngay (T1.6)
            best_ckpt = os.path.join(tmp, "solar_dualmamba_la-epoch=01-val_psnr=30.0000-val_ssim=0.8000.ckpt")
            open(best_ckpt, "w").close()
            r_block = subprocess.run(["bash", "-c", cmd_prefix], capture_output=True, text=True)
            self.assertNotEqual(r_block.returncode, 0)
            self.assertIn("T1.6", r_block.stderr)

            # 3) ALLOW_RESUME=1 nhưng không có last.ckpt -> phải báo lỗi (NO fallback)
            env_res = os.environ.copy()
            env_res["ALLOW_RESUME"] = "1"
            r_no_last = subprocess.run(["bash", "-c", cmd_prefix], env=env_res, capture_output=True, text=True)
            self.assertNotEqual(r_no_last.returncode, 0)
            self.assertIn("last.ckpt", r_no_last.stderr)

            # 4) ALLOW_RESUME=1 và có last.ckpt -> cho phép resume
            last_ckpt = os.path.join(tmp, "last.ckpt")
            open(last_ckpt, "w").close()
            r_ok = subprocess.run(["bash", "-c", cmd_prefix], env=env_res, capture_output=True, text=True)
            self.assertEqual(r_ok.returncode, 0, r_ok.stderr)
            self.assertIn(f"--resume_ckpt {last_ckpt}", r_ok.stdout)

    def test_learn_90_rerun_script_matches_learn_90_config(self):
        c = _read_script("train_learn_la_90_rerun.sh")
        self.assertIn("#SBATCH --partition=normal", c)
        self.assertIn("#SBATCH --gres=gpu:2g.35gb:1", c)
        self.assertIn("#SBATCH --time=24:00:00", c)
        self.assertIn('ANGLE="90"', c)
        self.assertIn('MAX_EPOCHS="${MAX_EPOCHS:-30}"', c)
        self.assertIn('OUTPUT_DIR="$REPO/saved_models_55p/LEARN_90_rerun"', c)
        self.assertIn('LOG_DIR="$REPO/lightning_logs/LEARN_90_rerun"', c)
        self.assertIn("baselines/LEARN/train_learn_la.py", c)
        self.assertIn("--n_iterations 14", c)
        self.assertIn("--lr 1e-4", c)
        self.assertIn("--batch_size 1", c)
        # [2026-12-07 B1] train_learn_la_90_rerun.sh tham số hóa SEED="${SEED:-42}" -> --seed "$SEED"
        self.assertIn('SEED="${SEED:-42}"', c)
        self.assertIn('--seed "$SEED"', c)
        self.assertIn("--log_lr_per_epoch", c)
        self.assertIn('find "$OUTPUT_DIR" -name "*.ckpt" 2>/dev/null | grep -q .', c)
        self.assertEqual(_extract_bash_array(c, "TRAIN_PATIENTS"), FROZEN_TRAIN_PATIENTS)
        self.assertEqual(_extract_bash_array(c, "VAL_PATIENTS"), ["L110"])

    def test_rescore_val_l110_script_contract(self):
        c = _read_script("rescore_val_l110_hpcuit.sh")
        self.assertIn("#SBATCH --partition=small", c)
        self.assertIn("#SBATCH --gres=gpu:1g.18gb:1", c)
        self.assertIn("#SBATCH --time=01:00:00", c)
        self.assertIn("reports/hpc-uit-55p/solar_v2_val_l110_per_slice_results.csv", c)
        self.assertIn("--split val", c)
        self.assertIn('--val_patients "${VAL_PATIENTS[@]}"', c)
        self.assertIn('--train_patients "${TRAIN_PATIENTS[@]}"', c)
        self.assertIn("SOLAR_DualMamba_v1", c)
        self.assertIn("SOLAR_DualMamba_v2P", c)
        self.assertIn("SOLAR_DualMamba_v2F", c)
        self.assertIn('"SOLAR_DualMamba"', c)
        self.assertIn("${CKPT_SUBDIR}_${ANGLE}", c)
        self.assertEqual(_extract_bash_array(c, "TRAIN_PATIENTS"), FROZEN_TRAIN_PATIENTS)
        self.assertEqual(_extract_bash_array(c, "VAL_PATIENTS"), ["L110"])
        self.assertNotIn("benchmark_per_slice_results.csv", c)

    def test_test_solar_v2_script_contract(self):
        c = _read_script("test_solar_v2_hpcuit.sh")
        self.assertIn("#SBATCH --partition=normal", c)
        self.assertIn("#SBATCH --gres=gpu:2g.35gb:1", c)
        self.assertIn("#SBATCH --time=02:00:00", c)
        # Sau V2.9 (gate-selection.md), mặc định chạy v2F khi nộp sbatch trần không tham số
        self.assertIn('SOLAR_VARIANT="${SOLAR_VARIANT:-${1:-v2F}}"', c)
        self.assertIn('INCLUDE_LEARN_RERUN="${INCLUDE_LEARN_RERUN:-1}"', c)
        # [2026-12-05 SSIM-FP64-FIX] Kiểm tra hậu tố mặc định _ssimfp64 để bảo toàn CSV cũ (TF32)
        self.assertIn('CSV_SUFFIX="${CSV_SUFFIX:-_ssimfp64}"', c)
        self.assertIn("reports/hpc-uit-55p/solar_v2_test_per_slice_results${CSV_SUFFIX}.csv", c)
        self.assertEqual(_extract_bash_array(c, "TEST_PATIENTS"), ["L058", "L064", "L094", "L107"])
        self.assertIn("saved_models_55p/SOLAR_DualMamba_${SOLAR_VARIANT}_${ANGLE}", c)
        self.assertIn("saved_models_55p/LEARN_90_rerun", c)
        self.assertIn("baselines/LEARN/test_learn_la.py", c)
        self.assertIn("baselines/SOLAR_DualMamba/test_solar_dualmamba_la.py", c)

        # Kiểm thử thực thi bash khối chọn mặc định SOLAR_VARIANT và INCLUDE_LEARN_RERUN
        m = re.search(
            r'(SOLAR_VARIANT="\$\{SOLAR_VARIANT:-\$\{1:-[^}]+\}\}".*?INCLUDE_LEARN_RERUN="\$\{INCLUDE_LEARN_RERUN:-1\}")',
            c,
            re.DOTALL,
        )
        self.assertIsNotNone(m, "Không tìm thấy khối cấu hình SOLAR_VARIANT/INCLUDE_LEARN_RERUN trong test_solar_v2_hpcuit.sh")
        variant_block = m.group(1)
        clean_env = {k: v for k, v in os.environ.items() if k not in ("SOLAR_VARIANT", "INCLUDE_LEARN_RERUN")}

        # 1) Chạy trần (không --export, không đối số $1) -> phải ra v2F|1
        r_default = subprocess.run(
            ["bash", "-c", 'set -euo pipefail\n' + variant_block + '\necho "${SOLAR_VARIANT}|${INCLUDE_LEARN_RERUN}"'],
            env=clean_env,
            capture_output=True,
            text=True,
        )
        self.assertEqual(r_default.returncode, 0, r_default.stderr)
        self.assertEqual(r_default.stdout.strip(), "v2F|1")

        # 2) Truyền đối số tường minh v2P -> phải giữ khả năng ghi đè v2P|1
        r_override = subprocess.run(
            ["bash", "-c", 'set -euo pipefail\n' + variant_block + '\necho "${SOLAR_VARIANT}|${INCLUDE_LEARN_RERUN}"', "_", "v2P"],
            env=clean_env,
            capture_output=True,
            text=True,
        )
        self.assertEqual(r_override.returncode, 0, r_override.stderr)
        self.assertEqual(r_override.stdout.strip(), "v2P|1")

        # 3) Giá trị không hợp lệ -> phải thoát lỗi
        bad_env = dict(clean_env, SOLAR_VARIANT="v2X")
        r_bad = subprocess.run(
            ["bash", "-c", 'set -euo pipefail\n' + variant_block],
            env=bad_env,
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(r_bad.returncode, 0)
        # Tuyệt đối không ghi đè các tệp CSV v1
        for legacy_csv in [
            "benchmark_per_slice_results.csv",
            "wave_b_ablation_90_per_slice_results.csv",
            "wave_b_ablation_120_per_slice_results.csv",
            "wave_c_120_per_slice_results.csv",
            "solar_last_ckpt_per_slice_results.csv",
        ]:
            self.assertNotIn(legacy_csv, c)


if __name__ == "__main__":
    unittest.main()
