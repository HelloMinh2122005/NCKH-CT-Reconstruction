#!/usr/bin/env python3
# ==============================================================================
# KIỂM THỬ ĐƠN VỊ TDD CHO PART B3 (ĐÁNH GIÁ ĐA SEED 43 & 44 TRÊN AAPM & AAPM_EXT)
# Mục tiêu: scripts/test_b3_multiseed_hpcuit.sh
# Tuân thủ: .lab/20261207-extended-test/theory/spec-b3.md và handoff-antigravity.md (§B3)
# ==============================================================================

from __future__ import annotations

import csv
import importlib
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

REPO_ROOT = Path(__file__).resolve().parent.parent
WORKSPACE_ROOT = REPO_ROOT.parent.parent
LINTER_PATH = WORKSPACE_ROOT / ".claude" / "tools" / "slurm_lint.py"
SCRIPT_PATH = REPO_ROOT / "scripts" / "test_b3_multiseed_hpcuit.sh"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Danh sách 8 cấu hình B3 chuẩn theo spec-b3.md (2 mô hình x 2 góc x 2 seed 43/44)
EXPECTED_B3_TARGETS = [
    ("v2f_90_s43", "baselines/SOLAR_DualMamba/test_solar_dualmamba_la.py", "90", "SOLAR_DualMamba_v2F_seed43", "saved_models_55p/SOLAR_DualMamba_v2F_90_seed43"),
    ("learn_90_s43", "baselines/LEARN/test_learn_la.py", "90", "LEARN_90_rerun_seed43", "saved_models_55p/LEARN_90_rerun_seed43/LEARN_AAPM_LA_90deg_view64"),
    ("v2f_90_s44", "baselines/SOLAR_DualMamba/test_solar_dualmamba_la.py", "90", "SOLAR_DualMamba_v2F_seed44", "saved_models_55p/SOLAR_DualMamba_v2F_90_seed44"),
    ("learn_90_s44", "baselines/LEARN/test_learn_la.py", "90", "LEARN_90_rerun_seed44", "saved_models_55p/LEARN_90_rerun_seed44/LEARN_AAPM_LA_90deg_view64"),
    ("v2f_120_s43", "baselines/SOLAR_DualMamba/test_solar_dualmamba_la.py", "120", "SOLAR_DualMamba_v2F_seed43", "saved_models_55p/SOLAR_DualMamba_v2F_120_seed43"),
    ("learn_120_s43", "baselines/LEARN/test_learn_la.py", "120", "LEARN_seed43", "saved_models_55p/LEARN_120_seed43/LEARN_AAPM_LA_120deg_view64"),
    ("v2f_120_s44", "baselines/SOLAR_DualMamba/test_solar_dualmamba_la.py", "120", "SOLAR_DualMamba_v2F_seed44", "saved_models_55p/SOLAR_DualMamba_v2F_120_seed44"),
    ("learn_120_s44", "baselines/LEARN/test_learn_la.py", "120", "LEARN_seed44", "saved_models_55p/LEARN_120_seed44/LEARN_AAPM_LA_120deg_view64"),
]

# Số lượng lát cắt chuẩn trên tập test 4 BN cũ (tổng 757 lát)
OLD_PATIENT_SLICES = {
    "L058": 210,
    "L064": 209,
    "L094": 136,
    "L107": 202,
}


def _extract_bash_array(content: str, var_name: str) -> list[str]:
    """Trích xuất mảng chuỗi bash có dạng VAR=(...) phục vụ kiểm tra hợp đồng danh sách bệnh nhân."""
    m = re.search(rf"{var_name}=\(([^)]+)\)", content)
    if not m:
        return []
    return re.findall(r'"([^"]+)"', m.group(1))


def _build_mock_eval_script_source() -> str:
    """
    Tạo mã nguồn Python giả lập test_solar_dualmamba_la.py / test_learn_la.py cho kiểm thử tích hợp cục bộ.
    Script giả lập ghi nhận toàn bộ tham số dòng lệnh được gọi và sinh đúng số lát cắt mỗi bệnh nhân.
    """
    return '''import argparse
import csv
import json
import os
import sys
from pathlib import Path

from data.split_guards import EXPECTED_AAPM_EXT_PATIENT_SLICES

OLD_PATIENT_SLICES = {"L058": 210, "L064": 209, "L094": 136, "L107": 202}
CSV_COLUMNS = ["method", "angle", "patient_id", "slice_idx", "psnr", "ssim", "rmse", "job_id"]

parser = argparse.ArgumentParser()
parser.add_argument("--ckpt_path", required=True)
parser.add_argument("--dataset_type", required=True)
parser.add_argument("--cohort", required=True)
parser.add_argument("--dicom_dir", required=True)
parser.add_argument("--cache_dir", required=True)
parser.add_argument("--angle_range_deg", required=True)
parser.add_argument("--num_view", required=True)
parser.add_argument("--num_detectors", required=True)
parser.add_argument("--input_size", required=True)
parser.add_argument("--poisson_level", required=True)
parser.add_argument("--gaussian_level", required=True)
parser.add_argument("--batch_size", required=True)
parser.add_argument("--num_workers", required=True)
parser.add_argument("--test_patients", nargs="+", required=True)
parser.add_argument("--output_csv", required=True)
parser.add_argument("--job_id", required=True)
parser.add_argument("--method", required=True)
args, unknown = parser.parse_known_args()

log_file = os.environ.get("MOCK_INVOCATION_LOG")
if log_file:
    with open(log_file, "a", encoding="utf-8") as fh:
        fh.write(json.dumps({
            "script": sys.argv[0],
            "argv": sys.argv[1:],
            "unknown": unknown,
            "cohort": args.cohort,
            "method": args.method,
            "angle_range_deg": args.angle_range_deg,
            "ckpt_path": args.ckpt_path,
            "output_csv": args.output_csv,
            "test_patients": args.test_patients,
        }) + "\\n")

patient_map = OLD_PATIENT_SLICES if args.cohort == "aapm" else EXPECTED_AAPM_EXT_PATIENT_SLICES
out_path = Path(args.output_csv)
out_path.parent.mkdir(parents=True, exist_ok=True)
write_header = not out_path.exists()
inject_bug = os.environ.get("MOCK_INJECT_BUG", "")

with out_path.open("a", encoding="utf-8", newline="") as fh:
    writer = csv.writer(fh)
    if write_header:
        writer.writerow(CSV_COLUMNS)
    rows_written = 0
    for pid in args.test_patients:
        n_slices = patient_map[pid]
        for s_idx in range(1, n_slices + 1):
            if inject_bug == "wrong_count" and rows_written == 0:
                rows_written += 1
                continue
            psnr_val = "nan" if (inject_bug == "nan" and rows_written == 0) else "32.5000"
            writer.writerow([
                args.method,
                f"{float(args.angle_range_deg):.1f}",
                pid,
                s_idx,
                psnr_val,
                "0.9100",
                "0.025000",
                args.job_id,
            ])
            if inject_bug == "duplicate" and rows_written == 0:
                writer.writerow([
                    args.method,
                    f"{float(args.angle_range_deg):.1f}",
                    pid,
                    s_idx,
                    "32.5000",
                    "0.9100",
                    "0.025000",
                    args.job_id,
                ])
            rows_written += 1
'''


def _create_sandbox(tmp_dir: Path) -> dict[str, Path]:
    """
    Khởi tạo hộp cát tạm chứa repo giả lập, môi trường venv giả lập, thư mục dữ liệu và cache
    để chạy kiểm thử thực tế script bash scripts/test_b3_multiseed_hpcuit.sh.
    """
    repo = tmp_dir / "repo"
    env_dir = tmp_dir / "env"
    datasets = tmp_dir / "datasets"
    cache_root = tmp_dir / "cache"
    mock_bin = tmp_dir / "bin"
    inv_log = tmp_dir / "invocations.jsonl"

    (repo / "scripts").mkdir(parents=True)
    (repo / "baselines" / "SOLAR_DualMamba").mkdir(parents=True)
    (repo / "baselines" / "LEARN").mkdir(parents=True)
    (repo / "data").mkdir(parents=True)
    (env_dir / "bin").mkdir(parents=True)
    mock_bin.mkdir(parents=True)

    # Sao chép module thật eval_utils.py và split_guards.py để kiểm thử logic thực tế
    (repo / "baselines" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "data" / "__init__.py").write_text("", encoding="utf-8")
    shutil.copy2(REPO_ROOT / "baselines" / "eval_utils.py", repo / "baselines" / "eval_utils.py")
    shutil.copy2(REPO_ROOT / "data" / "split_guards.py", repo / "data" / "split_guards.py")

    # Cài đặt script đánh giá giả lập nhẹ (không cần torch/GPU thật)
    mock_eval_src = _build_mock_eval_script_source()
    (repo / "baselines" / "SOLAR_DualMamba" / "test_solar_dualmamba_la.py").write_text(mock_eval_src, encoding="utf-8")
    (repo / "baselines" / "LEARN" / "test_learn_la.py").write_text(mock_eval_src, encoding="utf-8")

    # Tạo giả lập nvidia-smi và python trỏ tới sys.executable hiện tại
    nvidia_smi = mock_bin / "nvidia-smi"
    nvidia_smi.write_text("#!/bin/bash\necho 'Mock MIG GPU 2g.35gb'\n", encoding="utf-8")
    nvidia_smi.chmod(0o755)

    py_wrap = mock_bin / "python"
    py_wrap.write_text(f"#!/bin/bash\nexec \"{sys.executable}\" \"$@\"\n", encoding="utf-8")
    py_wrap.chmod(0o755)

    activate = env_dir / "bin" / "activate"
    activate.write_text(f'export PATH="{mock_bin}:$PATH"\n', encoding="utf-8")

    # Tạo thư mục dữ liệu chuẩn cho cả 2 cohort
    for cohort_dir in ("aapm", "aapm_ext"):
        (datasets / cohort_dir / "split").mkdir(parents=True)
        (datasets / cohort_dir / "limited_angle").mkdir(parents=True)

    return {
        "repo": repo,
        "env_dir": env_dir,
        "datasets": datasets,
        "cache_root": cache_root,
        "mock_bin": mock_bin,
        "inv_log": inv_log,
    }


def _populate_checkpoints(repo: Path, keys: list[str] | None = None, include_last: bool = True, only_last: bool = False) -> dict[str, str]:
    """
    Tạo tệp checkpoint giả lập trong saved_models_55p/ cho các mục tiêu B3 được chọn.
    Trả về ánh xạ target_key -> đường dẫn checkpoint có val_psnr cao nhất kỳ vọng.
    """
    selected = set(keys) if keys is not None else {item[0] for item in EXPECTED_B3_TARGETS}
    expected_best: dict[str, str] = {}
    for idx, (key, _script, _angle, _method, rel_ckpt_dir) in enumerate(EXPECTED_B3_TARGETS, start=1):
        if key not in selected:
            continue
        ckpt_dir = repo / rel_ckpt_dir
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        if include_last or only_last:
            (ckpt_dir / "last.ckpt").write_text("last", encoding="utf-8")
        if not only_last:
            low_score = 20.0 + idx * 0.1
            high_score = 32.0 + idx * 0.15
            (ckpt_dir / f"epoch=05-val_psnr={low_score:.4f}.ckpt").write_text("low", encoding="utf-8")
            best_file = ckpt_dir / f"epoch=28-val_psnr={high_score:.4f}.ckpt"
            best_file.write_text("best", encoding="utf-8")
            expected_best[key] = str(best_file)
    return expected_best


def _run_b3_script(sandbox: dict[str, Path], extra_env: dict[str, str] | None = None) -> subprocess.CompletedProcess:
    """Thực thi trực tiếp scripts/test_b3_multiseed_hpcuit.sh trong môi trường hộp cát."""
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("B3_TARGETS", "B3_COHORTS", "B3_OUT_TAG", "MOCK_INJECT_BUG", "SLURM_JOB_ID")
    }
    env.update({
        "REPO": str(sandbox["repo"]),
        "ENV_DIR": str(sandbox["env_dir"]),
        "DATASETS": str(sandbox["datasets"]),
        "CACHE_ROOT": str(sandbox["cache_root"]),
        "MOCK_INVOCATION_LOG": str(sandbox["inv_log"]),
        "PATH": f"{sandbox['mock_bin']}:{env.get('PATH', '')}",
    })
    if extra_env:
        env.update(extra_env)
    return subprocess.run(
        ["bash", str(SCRIPT_PATH)],
        env=env,
        capture_output=True,
        text=True,
    )


class TestB3MultiSeedScriptContract(unittest.TestCase):
    """Kiểm thử hợp đồng tĩnh, cú pháp bash, slurm_lint và CLI flags cho test_b3_multiseed_hpcuit.sh."""

    def test_script_exists_and_clean_permissions(self):
        """Xác minh script tồn tại, có shebang #!/bin/bash và quyền tệp sạch (0644 hoặc 0755)."""
        self.assertTrue(SCRIPT_PATH.is_file(), f"Thiếu script: {SCRIPT_PATH}")
        mode = stat.S_IMODE(SCRIPT_PATH.stat().st_mode)
        self.assertTrue(bool(mode & stat.S_IRUSR), f"Script {SCRIPT_PATH} không có quyền đọc cho chủ sở hữu")
        self.assertFalse(bool(mode & stat.S_IWOTH), f"Script {SCRIPT_PATH} không được cấp quyền ghi công khai (world-writable)")
        self.assertTrue(SCRIPT_PATH.read_text(encoding="utf-8").startswith("#!/bin/bash\n"))

    def test_slurm_headers_and_environment_contract(self):
        """Xác minh đầy đủ directive #SBATCH chuẩn hpc-uit và cấu hình môi trường /datastore."""
        c = SCRIPT_PATH.read_text(encoding="utf-8")
        expected_lines = [
            "#SBATCH --job-name=test_b3_multiseed_hpcuit",
            "#SBATCH --output=/datastore/doanhbc/minhdphan/NCKH-CT-Reconstruction/scripts/output-hpc-uit/test_b3_multiseed_hpcuit/log/%j.out",
            "#SBATCH --error=/datastore/doanhbc/minhdphan/NCKH-CT-Reconstruction/scripts/output-hpc-uit/test_b3_multiseed_hpcuit/log/%j.err",
            "#SBATCH --account=uit",
            "#SBATCH --partition=normal",
            "#SBATCH --nodes=1",
            "#SBATCH --ntasks=1",
            "#SBATCH --cpus-per-task=8",
            "#SBATCH --mem=16G",
            "#SBATCH --time=08:00:00",
            "#SBATCH --gres=gpu:2g.35gb:1",
        ]
        for line in expected_lines:
            self.assertIn(line, c, f"Thiếu header bắt buộc: {line}")

        self.assertIn("set -euo pipefail", c)
        trap_pos = c.find("trap cleanup EXIT")
        mkdir_pos = c.find("mkdir -p")
        self.assertNotEqual(trap_pos, -1)
        self.assertNotEqual(mkdir_pos, -1)
        self.assertLess(trap_pos, mkdir_pos, "trap cleanup EXIT phải đặt trước mkdir -p")

        self.assertIn("nvidia-smi", c)
        self.assertIn('git -C "$REPO" rev-parse HEAD', c)
        self.assertIn("/datastore/doanhbc/minhdphan/envs/longnet", c)
        self.assertIn("/datastore/doanhbc/minhdphan/cache", c)
        for cache_var in ("XDG_CACHE_HOME", "PIP_CACHE_DIR", "TORCH_HOME", "HF_HOME", "TRITON_CACHE_DIR"):
            self.assertIn(cache_var, c)

    def test_bash_syntax_and_slurm_lint_profile_hpcuit(self):
        """Xác minh cú pháp bash -n và slurm_lint.py --profile hpc-uit đạt 0 errors, 0 warnings."""
        res_bash = subprocess.run(["bash", "-n", str(SCRIPT_PATH)], capture_output=True, text=True)
        self.assertEqual(res_bash.returncode, 0, f"Lỗi bash -n:\n{res_bash.stderr}")

        self.assertTrue(LINTER_PATH.is_file(), f"Thiếu slurm_lint.py tại {LINTER_PATH}")
        res_lint = subprocess.run(
            [sys.executable, str(LINTER_PATH), "--profile", "hpc-uit", "--json", str(SCRIPT_PATH)],
            capture_output=True,
            text=True,
        )
        self.assertEqual(res_lint.returncode, 0, f"slurm_lint thất bại:\n{res_lint.stdout}\n{res_lint.stderr}")
        payload = json.loads(res_lint.stdout)
        self.assertEqual(payload["failed"], 0)
        self.assertEqual(payload["results"][0]["errors"], [])
        self.assertEqual(payload["results"][0]["warnings"], [])

    def test_target_matrix_cohorts_csv_isolation_and_cli_flags(self):
        """Xác minh đủ 8 mục tiêu seed 43/44, 2 cohort, không dùng cờ cấm và mọi cờ CLI tồn tại."""
        from data.split_guards import EXPECTED_AAPM_EXT_PATIENT_SLICES

        c = SCRIPT_PATH.read_text(encoding="utf-8")
        active_code = "\n".join(ln for ln in c.splitlines() if ln.strip() and not ln.strip().startswith("#"))

        # Kiểm tra 8 khóa mục tiêu, phương pháp và thư mục checkpoint tương ứng
        for key, script_rel, _angle, method_label, ckpt_rel in EXPECTED_B3_TARGETS:
            self.assertIn(key, active_code)
            self.assertIn(script_rel, active_code)
            self.assertIn(method_label, active_code)
            self.assertIn(ckpt_rel, active_code)

        # Kiểm tra dùng find_best_val_checkpoint, không ghi vào thư mục báo cáo cũ và không dùng --allow_custom_split
        self.assertIn("find_best_val_checkpoint", active_code)
        self.assertIn("--cohort", active_code)
        self.assertIn("aapm_ext", active_code)
        self.assertIn("reports/hpc-uit-b3-multiseed", active_code)
        self.assertNotIn("--allow_custom_split", active_code)
        self.assertNotIn("reports/hpc-uit-55p", active_code)
        self.assertNotIn("reports/hpc-uit-ext40", active_code)

        # Kiểm tra danh sách bệnh nhân cố định trong script
        self.assertEqual(_extract_bash_array(c, "OLD_TEST_PATIENTS"), ["L058", "L064", "L094", "L107"])
        self.assertEqual(sorted(_extract_bash_array(c, "EXT_TEST_PATIENTS")), sorted(EXPECTED_AAPM_EXT_PATIENT_SLICES.keys()))

        # Kiểm tra các cờ dòng lệnh đều tồn tại trong parse_args() của test_solar_dualmamba_la.py và test_learn_la.py
        saved_modules = sys.modules.copy()
        try:
            mock_mods = {}
            for name in (
                "torch", "torch.nn", "torch.nn.functional", "torchvision",
                "pytorch_lightning", "odl", "odl.contrib", "odl.contrib.torch",
                "data.datamodule_factory",
            ):
                if name not in sys.modules:
                    mock_mods[name] = MagicMock()
            for pkg, mdl, cls in (
                ("baselines.SOLAR_DualMamba", "baselines.SOLAR_DualMamba.models", "SOLAR_DualMamba_LA"),
                ("baselines.LEARN", "baselines.LEARN.models", "LEARN_LA"),
            ):
                if pkg not in sys.modules:
                    p_mod = types.ModuleType(pkg)
                    p_mod.__path__ = [str(REPO_ROOT / pkg.replace(".", os.sep))]
                    mock_mods[pkg] = p_mod
                if mdl not in sys.modules:
                    m_mod = types.ModuleType(mdl)
                    setattr(m_mod, cls, MagicMock())
                    mock_mods[mdl] = m_mod

            with patch.dict(sys.modules, mock_mods):
                solar_mod = importlib.import_module("baselines.SOLAR_DualMamba.test_solar_dualmamba_la")
                learn_mod = importlib.import_module("baselines.LEARN.test_learn_la")
                expected_flags = [
                    "ckpt_path", "dataset_type", "cohort", "dicom_dir", "cache_dir",
                    "angle_range_deg", "num_view", "num_detectors", "input_size",
                    "poisson_level", "gaussian_level", "batch_size", "num_workers",
                    "test_patients", "output_csv", "job_id", "method",
                ]
                for mod_name, mod in (("SOLAR_DualMamba", solar_mod), ("LEARN", learn_mod)):
                    with patch.object(sys, "argv", ["test.py"]):
                        parsed = mod.parse_args()
                    for flag in expected_flags:
                        self.assertTrue(hasattr(parsed, flag), f"{mod_name} thiếu cờ --{flag}")
        finally:
            for name in list(sys.modules.keys()):
                if name not in saved_modules:
                    del sys.modules[name]
            sys.modules.update(saved_modules)


class TestB3MultiSeedScriptRuntime(unittest.TestCase):
    """Kiểm thử thực thi end-to-end bằng bash trên hộp cát cho pre-flight, chọn checkpoint, subset và post-check."""

    def test_preflight_fail_fast_on_invalid_targets_cohorts_and_tag(self):
        """Xác minh script fail-fast ngay khi B3_TARGETS, B3_COHORTS hoặc B3_OUT_TAG không hợp lệ."""
        with tempfile.TemporaryDirectory() as tmp:
            sandbox = _create_sandbox(Path(tmp))
            _populate_checkpoints(sandbox["repo"])

            bad_cases = [
                {"B3_TARGETS": ""},
                {"B3_TARGETS": "   "},
                {"B3_TARGETS": "unknown_target"},
                {"B3_TARGETS": "v2f_90_s43,"},
                {"B3_TARGETS": ",v2f_90_s43"},
                {"B3_TARGETS": "v2f_90_s43,,learn_90_s43"},
                {"B3_TARGETS": "v2f_90_s43,v2f_90_s43"},
                {"B3_TARGETS": "ALL,v2f_90_s43"},
                {"B3_COHORTS": "invalid_cohort"},
                {"B3_COHORTS": ""},
                {"B3_OUT_TAG": "../escape"},
                {"B3_OUT_TAG": "bad/tag"},
            ]
            for env_override in bad_cases:
                res = _run_b3_script(sandbox, env_override)
                self.assertEqual(res.returncode, 1, f"Kỳ vọng exit 1 fail-fast với {env_override}, rc={res.returncode}, stderr={res.stderr}")
                self.assertIn("[ERROR]", res.stderr + res.stdout)
                self.assertFalse(sandbox["inv_log"].exists(), f"Không được chạy eval khi pre-flight fail ({env_override})")

    def test_preflight_fail_fast_on_missing_data_dir_or_only_last_ckpt(self):
        """Xác minh fail-fast khi thiếu thư mục dữ liệu cohort hoặc chỉ có last.ckpt (NO fallback)."""
        with tempfile.TemporaryDirectory() as tmp:
            sandbox = _create_sandbox(Path(tmp))
            _populate_checkpoints(sandbox["repo"], keys=["v2f_90_s43"], only_last=True)

            # 1) Thư mục chỉ có last.ckpt (không có val_psnr=) -> phải fail trước khi eval
            res_only_last = _run_b3_script(sandbox, {"B3_TARGETS": "v2f_90_s43", "B3_COHORTS": "aapm"})
            self.assertEqual(res_only_last.returncode, 1, res_only_last.stderr)
            self.assertIn("last.ckpt", res_only_last.stderr + res_only_last.stdout)
            self.assertFalse(sandbox["inv_log"].exists())

            # 2) Thiếu hoàn toàn thư mục checkpoint của một mục tiêu trong ALL -> fail ngay cả khi các mục tiêu khác đủ
            _populate_checkpoints(sandbox["repo"], keys=[t[0] for t in EXPECTED_B3_TARGETS[:-1]])
            res_missing_ckpt = _run_b3_script(sandbox, {"B3_TARGETS": "ALL", "B3_COHORTS": "aapm"})
            self.assertEqual(res_missing_ckpt.returncode, 1, res_missing_ckpt.stderr)
            self.assertIn("CRITICAL ERROR", res_missing_ckpt.stderr + res_missing_ckpt.stdout)
            self.assertFalse(sandbox["inv_log"].exists())

            # 3) Thiếu thư mục dữ liệu aapm_ext khi chạy aapm_ext -> fail-fast
            _populate_checkpoints(sandbox["repo"], keys=["v2f_90_s43"])
            shutil.rmtree(sandbox["datasets"] / "aapm_ext" / "limited_angle")
            res_missing_ext = _run_b3_script(sandbox, {"B3_TARGETS": "v2f_90_s43", "B3_COHORTS": "aapm_ext"})
            self.assertEqual(res_missing_ext.returncode, 1, res_missing_ext.stderr)
            self.assertIn("[ERROR]", res_missing_ext.stderr + res_missing_ext.stdout)
            self.assertFalse(sandbox["inv_log"].exists())

            # Nhưng nếu chỉ chọn B3_COHORTS=aapm thì không fail vì thiếu aapm_ext
            res_only_old = _run_b3_script(sandbox, {"B3_TARGETS": "v2f_90_s43", "B3_COHORTS": "aapm"})
            self.assertEqual(res_only_old.returncode, 0, res_only_old.stderr + res_only_old.stdout)

    def test_all_targets_both_cohorts_selects_best_val_psnr_and_verifies_csvs(self):
        """Xác minh chạy ALL trên cả 2 cohort chọn đúng best val_psnr, đủ 6,056 + 47,480 dòng và đúng mọi cờ."""
        with tempfile.TemporaryDirectory() as tmp:
            sandbox = _create_sandbox(Path(tmp))
            expected_best = _populate_checkpoints(sandbox["repo"], include_last=True, only_last=False)

            res = _run_b3_script(sandbox, {"B3_TARGETS": "ALL", "B3_COHORTS": "both", "SLURM_JOB_ID": "998877"})
            self.assertEqual(res.returncode, 0, f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}")

            # Kiểm tra log preflight có đủ 8 val_psnr và checkpoint
            for key, best_ckpt in expected_best.items():
                self.assertIn(key, res.stdout)
                self.assertIn(best_ckpt, res.stdout)

            # Kiểm tra đúng 16 lần gọi eval (8 aapm + 8 aapm_ext), không có --allow_custom_split, không dùng last.ckpt
            invocations = [json.loads(ln) for ln in sandbox["inv_log"].read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(invocations), 16)
            for inv in invocations:
                self.assertNotIn("--allow_custom_split", inv["argv"])
                self.assertNotEqual(os.path.basename(inv["ckpt_path"]), "last.ckpt")
                self.assertIn("val_psnr=", os.path.basename(inv["ckpt_path"]))

            # Kiểm tra ánh xạ từng (method, angle) dùng đúng best checkpoint của chính seed đó
            by_key = {(t[3], t[2]): expected_best[t[0]] for t in EXPECTED_B3_TARGETS}
            for inv in invocations:
                ang = str(int(float(inv["angle_range_deg"])))
                self.assertEqual(inv["ckpt_path"], by_key[(inv["method"], ang)])

            out_dir = sandbox["repo"] / "reports" / "hpc-uit-b3-multiseed"
            csv_aapm = out_dir / "b3_aapm_per_slice_results.csv"
            csv_ext = out_dir / "b3_ext40_per_slice_results.csv"
            self.assertTrue(csv_aapm.is_file())
            self.assertTrue(csv_ext.is_file())

            with csv_aapm.open("r", encoding="utf-8") as fh:
                aapm_rows = list(csv.DictReader(fh))
            with csv_ext.open("r", encoding="utf-8") as fh:
                ext_rows = list(csv.DictReader(fh))
            self.assertEqual(len(aapm_rows), 8 * 757)
            self.assertEqual(len(ext_rows), 8 * 5935)

    def test_subset_and_out_tag_never_overwrite_full_all_reports(self):
        """Xác minh chạy subset hoặc B3_OUT_TAG xuất sang tệp riêng và bảo toàn nguyên vẹn CSV ALL hiện có."""
        with tempfile.TemporaryDirectory() as tmp:
            sandbox = _create_sandbox(Path(tmp))
            _populate_checkpoints(sandbox["repo"])

            out_dir = sandbox["repo"] / "reports" / "hpc-uit-b3-multiseed"
            out_dir.mkdir(parents=True, exist_ok=True)
            sentinel_aapm = out_dir / "b3_aapm_per_slice_results.csv"
            sentinel_ext = out_dir / "b3_ext40_per_slice_results.csv"
            sentinel_aapm.write_text("KEEP_AAPM_ALL\n", encoding="utf-8")
            sentinel_ext.write_text("KEEP_EXT40_ALL\n", encoding="utf-8")

            # 1) Subset không đặt B3_OUT_TAG trên cohort aapm -> b3_subset_aapm_per_slice_results.csv
            r1 = _run_b3_script(sandbox, {"B3_TARGETS": "learn_90_s43,learn_90_s44", "B3_COHORTS": "aapm"})
            self.assertEqual(r1.returncode, 0, r1.stderr + r1.stdout)
            subset_aapm = out_dir / "b3_subset_aapm_per_slice_results.csv"
            self.assertTrue(subset_aapm.is_file())
            self.assertFalse((out_dir / "b3_subset_ext40_per_slice_results.csv").exists())
            with subset_aapm.open("r", encoding="utf-8") as fh:
                self.assertEqual(len(list(csv.DictReader(fh))), 2 * 757)

            # Bảo toàn file ALL
            self.assertEqual(sentinel_aapm.read_text(encoding="utf-8"), "KEEP_AAPM_ALL\n")
            self.assertEqual(sentinel_ext.read_text(encoding="utf-8"), "KEEP_EXT40_ALL\n")

            # 2) Subset có B3_OUT_TAG trên cohort aapm_ext -> b3_subset_wave2_ext40_per_slice_results.csv
            r2 = _run_b3_script(
                sandbox,
                {"B3_TARGETS": "v2f_120_s43", "B3_COHORTS": "aapm_ext", "B3_OUT_TAG": "wave2"},
            )
            self.assertEqual(r2.returncode, 0, r2.stderr + r2.stdout)
            tagged_ext = out_dir / "b3_subset_wave2_ext40_per_slice_results.csv"
            self.assertTrue(tagged_ext.is_file())
            with tagged_ext.open("r", encoding="utf-8") as fh:
                self.assertEqual(len(list(csv.DictReader(fh))), 5935)
            self.assertEqual(sentinel_aapm.read_text(encoding="utf-8"), "KEEP_AAPM_ALL\n")
            self.assertEqual(sentinel_ext.read_text(encoding="utf-8"), "KEEP_EXT40_ALL\n")

    def test_postcheck_rejects_nan_duplicate_and_wrong_row_count(self):
        """Xác minh khối hậu kiểm Python chặn ngay nếu CSV có NaN, trùng khóa hoặc thiếu lát cắt."""
        expected_err_fragments = {
            "nan": "không hữu hạn",
            "duplicate": "Trùng khóa",
            "wrong_count": "Tổng số dòng",
        }
        for bug_kind, err_frag in expected_err_fragments.items():
            with tempfile.TemporaryDirectory() as tmp:
                sandbox = _create_sandbox(Path(tmp))
                _populate_checkpoints(sandbox["repo"], keys=["v2f_90_s43"])
                res = _run_b3_script(
                    sandbox,
                    {
                        "B3_TARGETS": "v2f_90_s43",
                        "B3_COHORTS": "aapm",
                        "MOCK_INJECT_BUG": bug_kind,
                    },
                )
                self.assertEqual(
                    res.returncode,
                    1,
                    f"Hậu kiểm phải thoát với mã 1 khi gặp '{bug_kind}', rc={res.returncode}, stderr={res.stderr}",
                )
                self.assertTrue(sandbox["inv_log"].is_file(), f"Eval phải chạy trước khi hậu kiểm bắt lỗi '{bug_kind}'")
                self.assertIn(err_frag, res.stderr + res.stdout)


if __name__ == "__main__":
    unittest.main()
