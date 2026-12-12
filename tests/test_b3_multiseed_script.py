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

# [2026-12-12 B4] Danh sách 6 cấu hình B4 bổ sung (LEARN 120° e30 + RegFormer 90°/120° seed 43/44)
EXPECTED_B4_TARGETS = [
    ("learn_120_s43_e30", "baselines/LEARN/test_learn_la.py", "120", "LEARN_seed43_e30", "saved_models_55p/LEARN_120_seed43_e30/LEARN_AAPM_LA_120deg_view64"),
    ("learn_120_s44_e30", "baselines/LEARN/test_learn_la.py", "120", "LEARN_seed44_e30", "saved_models_55p/LEARN_120_seed44_e30/LEARN_AAPM_LA_120deg_view64"),
    ("regformer_90_s43", "baselines/RegFormer/test_regformer_la.py", "90", "RegFormer_seed43", "saved_models_55p/RegFormer_90_seed43/RegFormer_AAPM_LA_90deg_view64"),
    ("regformer_90_s44", "baselines/RegFormer/test_regformer_la.py", "90", "RegFormer_seed44", "saved_models_55p/RegFormer_90_seed44/RegFormer_AAPM_LA_90deg_view64"),
    ("regformer_120_s43", "baselines/RegFormer/test_regformer_la.py", "120", "RegFormer_seed43", "saved_models_55p/RegFormer_120_seed43/RegFormer_AAPM_LA_120deg_view64"),
    ("regformer_120_s44", "baselines/RegFormer/test_regformer_la.py", "120", "RegFormer_seed44", "saved_models_55p/RegFormer_120_seed44/RegFormer_AAPM_LA_120deg_view64"),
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
    (repo / "baselines" / "RegFormer").mkdir(parents=True)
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
    (repo / "baselines" / "RegFormer" / "test_regformer_la.py").write_text(mock_eval_src, encoding="utf-8")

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
    target_pool = EXPECTED_B3_TARGETS + EXPECTED_B4_TARGETS
    for idx, (key, _script, _angle, _method, rel_ckpt_dir) in enumerate(target_pool, start=1):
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
        import numpy  # noqa: F401  # Nạp trước extension C một lần duy nhất trong tiến trình
        saved_modules = sys.modules.copy()
        mock_mods = {}
        try:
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
                if name not in saved_modules and (name in mock_mods or name.startswith(("baselines.", "data."))):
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

    def test_b4_targets_contract_regformer_cli_and_all_stays_8_targets(self):
        """[2026-12-12 B4] Xác minh 6 mục tiêu B4, cờ CLI của RegFormer và ALL_B3_TARGETS giữ nguyên 8 mục tiêu."""
        c = SCRIPT_PATH.read_text(encoding="utf-8")
        active_code = "\n".join(ln for ln in c.splitlines() if ln.strip() and not ln.strip().startswith("#"))

        # ALL_B3_TARGETS phải giữ nguyên đúng 8 khóa B3 ban đầu
        self.assertEqual(_extract_bash_array(c, "ALL_B3_TARGETS"), [item[0] for item in EXPECTED_B3_TARGETS])

        # Đủ 6 khóa mục tiêu B4, script, nhãn method và đường dẫn checkpoint
        for key, script_rel, _angle, method_label, ckpt_rel in EXPECTED_B4_TARGETS:
            self.assertIn(key, active_code)
            self.assertIn(script_rel, active_code)
            self.assertIn(method_label, active_code)
            self.assertIn(ckpt_rel, active_code)

        # Kiểm tra parse_args() của baselines/RegFormer/test_regformer_la.py nhận đủ 17 cờ của run_b3_eval()
        import numpy  # noqa: F401  # Nạp trước extension C một lần duy nhất trong tiến trình
        saved_modules = sys.modules.copy()
        mock_mods = {}
        try:
            for name in (
                "torch", "torch.nn", "torch.nn.functional", "torchvision",
                "pytorch_lightning", "odl", "odl.contrib", "odl.contrib.torch",
                "data.datamodule_factory",
            ):
                if name not in sys.modules:
                    mock_mods[name] = MagicMock()
            for pkg, mdl, cls in (
                ("baselines.RegFormer", "baselines.RegFormer.models", "RegFormer_LA"),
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
                reg_mod = importlib.import_module("baselines.RegFormer.test_regformer_la")
                expected_flags = [
                    "ckpt_path", "dataset_type", "cohort", "dicom_dir", "cache_dir",
                    "angle_range_deg", "num_view", "num_detectors", "input_size",
                    "poisson_level", "gaussian_level", "batch_size", "num_workers",
                    "test_patients", "output_csv", "job_id", "method",
                ]
                with patch.object(sys, "argv", ["test_regformer_la.py"]):
                    parsed = reg_mod.parse_args()
                for flag in expected_flags:
                    self.assertTrue(hasattr(parsed, flag), f"RegFormer thiếu cờ --{flag}")
        finally:
            for name in list(sys.modules.keys()):
                if name not in saved_modules and (name in mock_mods or name.startswith(("baselines.", "data."))):
                    del sys.modules[name]
            sys.modules.update(saved_modules)

    def test_b4_targets_sandbox_execution_with_out_tag_b4_preserves_b3_csvs(self):
        """[2026-12-12 B4] Chạy 6 mục tiêu B4 với B3_OUT_TAG=b4 chọn đúng best checkpoint và không ghi đè CSV B3."""
        all_14_keys = [t[0] for t in EXPECTED_B3_TARGETS + EXPECTED_B4_TARGETS]
        b4_keys = [t[0] for t in EXPECTED_B4_TARGETS]
        with tempfile.TemporaryDirectory() as tmp:
            sandbox = _create_sandbox(Path(tmp))
            expected_best = _populate_checkpoints(sandbox["repo"], keys=all_14_keys, include_last=True, only_last=False)

            out_dir = sandbox["repo"] / "reports" / "hpc-uit-b3-multiseed"
            out_dir.mkdir(parents=True, exist_ok=True)
            sentinel_aapm = out_dir / "b3_aapm_per_slice_results.csv"
            sentinel_ext = out_dir / "b3_ext40_per_slice_results.csv"
            sentinel_aapm.write_text("KEEP_B3_AAPM\n", encoding="utf-8")
            sentinel_ext.write_text("KEEP_B3_EXT40\n", encoding="utf-8")

            res = _run_b3_script(
                sandbox,
                {
                    "B3_TARGETS": ",".join(b4_keys),
                    "B3_COHORTS": "both",
                    "B3_OUT_TAG": "b4",
                    "SLURM_JOB_ID": "445566",
                },
            )
            self.assertEqual(res.returncode, 0, f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}")

            invocations = [json.loads(ln) for ln in sandbox["inv_log"].read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(invocations), 12)
            by_key = {(t[3], t[2]): (t[1], expected_best[t[0]]) for t in EXPECTED_B4_TARGETS}
            for inv in invocations:
                ang = str(int(float(inv["angle_range_deg"])))
                exp_script, exp_ckpt = by_key[(inv["method"], ang)]
                self.assertEqual(inv["script"], exp_script)
                self.assertEqual(inv["ckpt_path"], exp_ckpt)
                self.assertNotIn("--allow_custom_split", inv["argv"])
                self.assertNotEqual(os.path.basename(inv["ckpt_path"]), "last.ckpt")

            csv_b4_aapm = out_dir / "b3_subset_b4_aapm_per_slice_results.csv"
            csv_b4_ext = out_dir / "b3_subset_b4_ext40_per_slice_results.csv"
            self.assertTrue(csv_b4_aapm.is_file())
            self.assertTrue(csv_b4_ext.is_file())
            with csv_b4_aapm.open("r", encoding="utf-8") as fh:
                self.assertEqual(len(list(csv.DictReader(fh))), 6 * 757)
            with csv_b4_ext.open("r", encoding="utf-8") as fh:
                self.assertEqual(len(list(csv.DictReader(fh))), 6 * 5935)

            # Bảo toàn tuyệt đối 2 tệp B3 ALL hiện có
            self.assertEqual(sentinel_aapm.read_text(encoding="utf-8"), "KEEP_B3_AAPM\n")
            self.assertEqual(sentinel_ext.read_text(encoding="utf-8"), "KEEP_B3_EXT40\n")

            # Kiểm tra chạy B3_TARGETS=ALL chỉ đánh giá 8 mục tiêu B3 cũ (không tự động kéo 6 mục tiêu B4)
            sandbox["inv_log"].unlink()
            res_all = _run_b3_script(sandbox, {"B3_TARGETS": "ALL", "B3_COHORTS": "aapm"})
            self.assertEqual(res_all.returncode, 0, res_all.stderr + res_all.stdout)
            all_inv = [json.loads(ln) for ln in sandbox["inv_log"].read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(all_inv), 8)

    def test_plus_delimiter_and_invalid_plus_edges(self):
        """[2026-12-12 GT-16] Kiểm thử dấu phân tách '+' an toàn với sbatch --export và fail-fast khi '+' sai cú pháp."""
        all_14_keys = [t[0] for t in EXPECTED_B3_TARGETS + EXPECTED_B4_TARGETS]
        with tempfile.TemporaryDirectory() as tmp:
            sandbox = _create_sandbox(Path(tmp))
            expected_best = _populate_checkpoints(sandbox["repo"], keys=all_14_keys, include_last=True, only_last=False)

            bad_plus_cases = [
                "+learn_120_s43_e30",
                "learn_120_s43_e30+",
                "learn_120_s43_e30++learn_120_s44_e30",
                "learn_120_s43_e30+ +learn_120_s44_e30",
                "learn_120_s43_e30,+learn_120_s44_e30",
                "learn_120_s43_e30+,learn_120_s44_e30",
                "learn_120_s43_e30+learn_120_s43_e30",
                "ALL+v2f_90_s43",
            ]
            for bad_val in bad_plus_cases:
                res_bad = _run_b3_script(sandbox, {"B3_TARGETS": bad_val, "B3_COHORTS": "aapm"})
                self.assertEqual(res_bad.returncode, 1, f"Phải từ chối B3_TARGETS={bad_val!r}, rc={res_bad.returncode}")
                self.assertIn("[ERROR]", res_bad.stderr + res_bad.stdout)
                self.assertFalse(sandbox["inv_log"].exists(), f"Không được chạy eval khi B3_TARGETS={bad_val!r} lỗi")

            out_dir = sandbox["repo"] / "reports" / "hpc-uit-b3-multiseed"
            out_dir.mkdir(parents=True, exist_ok=True)
            sentinel_aapm = out_dir / "b3_aapm_per_slice_results.csv"
            sentinel_aapm.write_text("KEEP_B3_AAPM\n", encoding="utf-8")

            res_ok = _run_b3_script(
                sandbox,
                {
                    "B3_TARGETS": "learn_120_s43_e30+learn_120_s44_e30",
                    "B3_COHORTS": "aapm",
                    "B3_OUT_TAG": "b4_plus",
                },
            )
            self.assertEqual(res_ok.returncode, 0, res_ok.stderr + res_ok.stdout)
            inv = [json.loads(ln) for ln in sandbox["inv_log"].read_text(encoding="utf-8").splitlines()]
            self.assertEqual([i["method"] for i in inv], ["LEARN_seed43_e30", "LEARN_seed44_e30"])
            self.assertEqual(
                [i["ckpt_path"] for i in inv],
                [expected_best["learn_120_s43_e30"], expected_best["learn_120_s44_e30"]],
            )
            csv_plus = out_dir / "b3_subset_b4_plus_aapm_per_slice_results.csv"
            self.assertTrue(csv_plus.is_file())
            with csv_plus.open("r", encoding="utf-8") as fh:
                self.assertEqual(len(list(csv.DictReader(fh))), 2 * 757)
            self.assertEqual(sentinel_aapm.read_text(encoding="utf-8"), "KEEP_B3_AAPM\n")

    def test_group_aliases_b4_and_b4_learn_sandbox_execution(self):
        """[2026-12-12 GT-16] Kiểm thử bí danh nhóm B3_TARGETS=B4 (6 lượt) và B4_LEARN (2 lượt) với IS_FULL_ALL=0."""
        all_14_keys = [t[0] for t in EXPECTED_B3_TARGETS + EXPECTED_B4_TARGETS]
        with tempfile.TemporaryDirectory() as tmp:
            sandbox = _create_sandbox(Path(tmp))
            expected_best = _populate_checkpoints(sandbox["repo"], keys=all_14_keys, include_last=True, only_last=False)

            out_dir = sandbox["repo"] / "reports" / "hpc-uit-b3-multiseed"
            out_dir.mkdir(parents=True, exist_ok=True)
            sentinel_aapm = out_dir / "b3_aapm_per_slice_results.csv"
            sentinel_ext = out_dir / "b3_ext40_per_slice_results.csv"
            sentinel_aapm.write_text("KEEP_B3_AAPM\n", encoding="utf-8")
            sentinel_ext.write_text("KEEP_B3_EXT40\n", encoding="utf-8")

            # 1) B3_TARGETS=B4 + B3_OUT_TAG=b4 -> 6 mục tiêu B4, ghi vào b3_subset_b4_*
            r_b4 = _run_b3_script(sandbox, {"B3_TARGETS": "B4", "B3_COHORTS": "aapm", "B3_OUT_TAG": "b4"})
            self.assertEqual(r_b4.returncode, 0, r_b4.stderr + r_b4.stdout)
            inv_b4 = [json.loads(ln) for ln in sandbox["inv_log"].read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(inv_b4), 6)
            self.assertEqual([i["ckpt_path"] for i in inv_b4], [expected_best[t[0]] for t in EXPECTED_B4_TARGETS])
            csv_b4 = out_dir / "b3_subset_b4_aapm_per_slice_results.csv"
            self.assertTrue(csv_b4.is_file())
            with csv_b4.open("r", encoding="utf-8") as fh:
                self.assertEqual(len(list(csv.DictReader(fh))), 6 * 757)

            # 2) B3_TARGETS=B4 không đặt B3_OUT_TAG -> vẫn dùng tiền tố b3_subset_ (IS_FULL_ALL=0), không ghi đè B3
            sandbox["inv_log"].unlink()
            r_b4_notag = _run_b3_script(sandbox, {"B3_TARGETS": "B4", "B3_COHORTS": "aapm"})
            self.assertEqual(r_b4_notag.returncode, 0, r_b4_notag.stderr + r_b4_notag.stdout)
            self.assertTrue((out_dir / "b3_subset_aapm_per_slice_results.csv").is_file())
            self.assertEqual(sentinel_aapm.read_text(encoding="utf-8"), "KEEP_B3_AAPM\n")
            self.assertEqual(sentinel_ext.read_text(encoding="utf-8"), "KEEP_B3_EXT40\n")

            # 3) B3_TARGETS=B4_LEARN + B3_OUT_TAG=b4_learn -> 2 lượt LEARN 120° e30
            sandbox["inv_log"].unlink()
            r_learn = _run_b3_script(sandbox, {"B3_TARGETS": "B4_LEARN", "B3_COHORTS": "aapm", "B3_OUT_TAG": "b4_learn"})
            self.assertEqual(r_learn.returncode, 0, r_learn.stderr + r_learn.stdout)
            inv_learn = [json.loads(ln) for ln in sandbox["inv_log"].read_text(encoding="utf-8").splitlines()]
            self.assertEqual([i["method"] for i in inv_learn], ["LEARN_seed43_e30", "LEARN_seed44_e30"])
            self.assertEqual(
                [i["ckpt_path"] for i in inv_learn],
                [expected_best["learn_120_s43_e30"], expected_best["learn_120_s44_e30"]],
            )
            csv_learn = out_dir / "b3_subset_b4_learn_aapm_per_slice_results.csv"
            self.assertTrue(csv_learn.is_file())
            with csv_learn.open("r", encoding="utf-8") as fh:
                self.assertEqual(len(list(csv.DictReader(fh))), 2 * 757)
            self.assertEqual(sentinel_aapm.read_text(encoding="utf-8"), "KEEP_B3_AAPM\n")
            self.assertEqual(sentinel_ext.read_text(encoding="utf-8"), "KEEP_B3_EXT40\n")


class TestTrainLearn120RunTag(unittest.TestCase):
    """[2026-12-12 B4] Kiểm thử TDD biến RUN_TAG trên scripts/train_learn_la_120.sh."""

    LEARN_120_SCRIPT = REPO_ROOT / "scripts" / "train_learn_la_120.sh"

    def test_contract_run_tag_and_lint(self):
        """Xác minh khai báo RUN_TAG, giữ nguyên MAX_EPOCHS=50, bash -n và slurm_lint."""
        c = self.LEARN_120_SCRIPT.read_text(encoding="utf-8")
        self.assertIn('MAX_EPOCHS="${MAX_EPOCHS:-50}"', c)
        self.assertIn('RUN_TAG="${RUN_TAG:-}"', c)
        self.assertIn('CLEAN_RUN_TAG="${RUN_TAG#_}"', c)
        self.assertIn("RUN_TAG:", c)

        res_bash = subprocess.run(["bash", "-n", str(self.LEARN_120_SCRIPT)], capture_output=True, text=True)
        self.assertEqual(res_bash.returncode, 0, res_bash.stderr)
        if LINTER_PATH.is_file():
            res_lint = subprocess.run(
                [sys.executable, str(LINTER_PATH), "--profile", "hpc-uit", "--json", str(self.LEARN_120_SCRIPT)],
                capture_output=True,
                text=True,
            )
            self.assertEqual(res_lint.returncode, 0, res_lint.stdout + res_lint.stderr)
            payload = json.loads(res_lint.stdout)
            self.assertEqual(payload["results"][0]["errors"], [])
            self.assertEqual(payload["results"][0]["warnings"], [])

    def test_runtime_run_tag_validation_and_directory_suffix(self):
        """Xác minh thực thi bash cho RUN_TAG rỗng, e30, _e30, và từ chối giá trị không hợp lệ."""
        c = self.LEARN_120_SCRIPT.read_text(encoding="utf-8")
        cfg_block = re.search(
            r'(ANGLE="120".*?mkdir -p "\$OUTPUT_DIR" "\$LOG_DIR")',
            c,
            re.DOTALL,
        )
        self.assertIsNotNone(cfg_block, "Không tìm thấy khối cấu hình ANGLE..mkdir trong train_learn_la_120.sh")
        guard_block = re.search(
            r'(ALLOW_RESUME="\$\{ALLOW_RESUME:-0\}".*?^fi)\n',
            c,
            re.DOTALL | re.MULTILINE,
        )
        self.assertIsNotNone(guard_block, "Không tìm thấy khối guard ALLOW_RESUME trong train_learn_la_120.sh")

        with tempfile.TemporaryDirectory() as tmp:
            clean_env = {k: v for k, v in os.environ.items() if k not in ("SEED", "RUN_TAG", "ALLOW_RESUME", "MAX_EPOCHS")}
            script_body = "\n".join([
                "set -euo pipefail",
                f'REPO="{tmp}"',
                cfg_block.group(1),
                guard_block.group(1),
                'echo "OUT=$OUTPUT_DIR|LOG=$LOG_DIR|SEED=$SEED|CLEAN_TAG=${CLEAN_RUN_TAG:-}|EPOCHS=$MAX_EPOCHS"',
            ])

            # 1) Mặc định (SEED=42, RUN_TAG rỗng) -> giữ nguyên LEARN_120
            r_def = subprocess.run(["bash", "-c", script_body], env=clean_env, capture_output=True, text=True)
            self.assertEqual(r_def.returncode, 0, r_def.stderr)
            self.assertIn(f"OUT={tmp}/saved_models_55p/LEARN_120|LOG={tmp}/lightning_logs/LEARN_120|", r_def.stdout)
            self.assertIn("EPOCHS=50", r_def.stdout)
            self.assertIn("RUN_TAG:", r_def.stdout)

            # 2) SEED=43, RUN_TAG rỗng -> giữ nguyên B3 (LEARN_120_seed43)
            r_s43 = subprocess.run(["bash", "-c", script_body], env=dict(clean_env, SEED="43"), capture_output=True, text=True)
            self.assertEqual(r_s43.returncode, 0, r_s43.stderr)
            self.assertIn(f"OUT={tmp}/saved_models_55p/LEARN_120_seed43|LOG={tmp}/lightning_logs/LEARN_120_seed43|", r_s43.stdout)

            # 3) SEED=43, RUN_TAG=e30 -> LEARN_120_seed43_e30 + in RUN_TAG
            r_e30 = subprocess.run(
                ["bash", "-c", script_body],
                env=dict(clean_env, SEED="43", RUN_TAG="e30", MAX_EPOCHS="30"),
                capture_output=True,
                text=True,
            )
            self.assertEqual(r_e30.returncode, 0, r_e30.stderr)
            self.assertIn(f"OUT={tmp}/saved_models_55p/LEARN_120_seed43_e30|LOG={tmp}/lightning_logs/LEARN_120_seed43_e30|", r_e30.stdout)
            self.assertIn("EPOCHS=30", r_e30.stdout)
            self.assertIn("e30", r_e30.stdout)

            # 4) SEED=44, RUN_TAG=_e30 (có '_' đầu) -> chuẩn hóa thành LEARN_120_seed44_e30
            r_lead = subprocess.run(
                ["bash", "-c", script_body],
                env=dict(clean_env, SEED="44", RUN_TAG="_e30"),
                capture_output=True,
                text=True,
            )
            self.assertEqual(r_lead.returncode, 0, r_lead.stderr)
            self.assertIn(f"OUT={tmp}/saved_models_55p/LEARN_120_seed44_e30|LOG={tmp}/lightning_logs/LEARN_120_seed44_e30|", r_lead.stdout)

            # 5) SEED=42, RUN_TAG=e30 -> LEARN_120_e30
            r_42_tag = subprocess.run(
                ["bash", "-c", script_body],
                env=dict(clean_env, SEED="42", RUN_TAG="e30"),
                capture_output=True,
                text=True,
            )
            self.assertEqual(r_42_tag.returncode, 0, r_42_tag.stderr)
            self.assertIn(f"OUT={tmp}/saved_models_55p/LEARN_120_e30|LOG={tmp}/lightning_logs/LEARN_120_e30|", r_42_tag.stdout)

            # 6) Từ chối các giá trị RUN_TAG không hợp lệ
            for bad_tag in (".", "..", "_", "_.", "_..", "../escape", "a/b", "bad tag", "e30$x"):
                r_bad = subprocess.run(
                    ["bash", "-c", script_body],
                    env=dict(clean_env, SEED="43", RUN_TAG=bad_tag),
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(r_bad.returncode, 1, f"Phải từ chối RUN_TAG={bad_tag!r}, rc={r_bad.returncode}")
                self.assertIn("[ERROR]", r_bad.stderr)

            # 7) Cơ chế chặn ghi đè .ckpt & ALLOW_RESUME=1 hoạt động trong LEARN_120_seed43_e30
            out_e30 = Path(tmp) / "saved_models_55p" / "LEARN_120_seed43_e30"
            (out_e30 / "epoch=10.ckpt").write_text("x", encoding="utf-8")
            r_blk = subprocess.run(
                ["bash", "-c", script_body],
                env=dict(clean_env, SEED="43", RUN_TAG="e30"),
                capture_output=True,
                text=True,
            )
            self.assertEqual(r_blk.returncode, 1)
            (out_e30 / "last.ckpt").write_text("x", encoding="utf-8")
            r_res = subprocess.run(
                ["bash", "-c", script_body],
                env=dict(clean_env, SEED="43", RUN_TAG="e30", ALLOW_RESUME="1"),
                capture_output=True,
                text=True,
            )
            self.assertEqual(r_res.returncode, 0, r_res.stderr)


class TestTrainRegFormerMultiseedScripts(unittest.TestCase):
    """[2026-12-12 B4] Kiểm thử TDD mẫu B1 (SEED + ALLOW_RESUME) trên train_regformer_la*.sh."""

    REGFORMER_SCRIPTS = [
        ("train_regformer_la.sh", "RegFormer_90"),
        ("train_regformer_la_120.sh", "RegFormer_120"),
    ]

    def test_contract_seed_allow_resume_hyperparams_and_lint(self):
        """Xác minh hợp đồng B1, giữ nguyên siêu tham số và bash -n / slurm_lint cho train_regformer_la*.sh."""
        paths = []
        for fname, _ in self.REGFORMER_SCRIPTS:
            p = REPO_ROOT / "scripts" / fname
            self.assertTrue(p.is_file(), f"Thiếu {p}")
            c = p.read_text(encoding="utf-8")

            self.assertIn('MAX_EPOCHS="${MAX_EPOCHS:-50}"', c)
            self.assertIn('SEED="${SEED:-42}"', c)
            self.assertRegex(c, r'case "\$SEED" in\s*\n?\s*42\|43\|44\)')
            self.assertIn("_seed${SEED}", c)
            self.assertIn('--seed "$SEED"', c)
            self.assertIn("--seed ${SEED}", c)
            self.assertNotIn("--seed 42", c, f"{fname} không được giữ cứng --seed 42")
            self.assertIn('ALLOW_RESUME="${ALLOW_RESUME:-0}"', c)
            self.assertIn('if [ "$ALLOW_RESUME" = "1" ]; then', c)
            self.assertIn('--resume_ckpt "$RESUME_CKPT"', c)
            self.assertEqual(c.count('RESUME_CKPT=$(find "$OUTPUT_DIR" -name "last.ckpt"'), 1)

            # Bảo toàn toàn bộ siêu tham số RegFormer gốc
            for flag in ("--n_iterations 14", "--feature_dim 48", "--window_size 8", "--lr 1e-4", "--batch_size 1"):
                self.assertIn(flag, c, f"{fname} thiếu siêu tham số {flag}")

            res_bash = subprocess.run(["bash", "-n", str(p)], capture_output=True, text=True)
            self.assertEqual(res_bash.returncode, 0, res_bash.stderr)
            paths.append(str(p))

        if LINTER_PATH.is_file():
            res_lint = subprocess.run(
                [sys.executable, str(LINTER_PATH), "--profile", "hpc-uit", "--json", *paths],
                capture_output=True,
                text=True,
            )
            self.assertEqual(res_lint.returncode, 0, res_lint.stdout + res_lint.stderr)
            payload = json.loads(res_lint.stdout)
            self.assertEqual(payload["failed"], 0)
            for item in payload["results"]:
                self.assertEqual(item["errors"], [])
                self.assertEqual(item["warnings"], [])

    def test_runtime_seed_isolation_and_allow_resume(self):
        """Xác minh thực thi bash cho SEED=42/43/44, từ chối SEED=45 và ALLOW_RESUME=0/1."""
        for fname, base_dir in self.REGFORMER_SCRIPTS:
            c = (REPO_ROOT / "scripts" / fname).read_text(encoding="utf-8")
            seed_block = re.search(r'(SEED="\$\{SEED:-42\}".*?esac)', c, re.DOTALL)
            self.assertIsNotNone(seed_block, f"{fname} thiếu khối kiểm tra SEED")
            dir_block = re.search(r'(OUTPUT_DIR=.*?mkdir -p "\$OUTPUT_DIR" "\$LOG_DIR")', c, re.DOTALL)
            self.assertIsNotNone(dir_block, f"{fname} thiếu khối OUTPUT_DIR/LOG_DIR")
            guard_block = re.search(r'(ALLOW_RESUME="\$\{ALLOW_RESUME:-0\}".*?^fi)\n', c, re.DOTALL | re.MULTILINE)
            self.assertIsNotNone(guard_block, f"{fname} thiếu khối guard ALLOW_RESUME")

            with tempfile.TemporaryDirectory() as tmp:
                clean_env = {k: v for k, v in os.environ.items() if k not in ("SEED", "ALLOW_RESUME")}
                script_body = "\n".join([
                    "set -euo pipefail",
                    f'REPO="{tmp}"',
                    'ANGLE="90"' if fname == "train_regformer_la.sh" else 'ANGLE="120"',
                    seed_block.group(1),
                    dir_block.group(1),
                    guard_block.group(1),
                    'echo "OUT=$OUTPUT_DIR|LOG=$LOG_DIR|SEED=$SEED|EXTRA=${EXTRA_ARGS[*]:-}"',
                ])

                r42 = subprocess.run(["bash", "-c", script_body], env=clean_env, capture_output=True, text=True)
                self.assertEqual(r42.returncode, 0, r42.stderr)
                self.assertIn(f"OUT={tmp}/saved_models_55p/{base_dir}|LOG={tmp}/lightning_logs/{base_dir}|", r42.stdout)
                self.assertNotIn("_seed42", r42.stdout)

                for seed in ("43", "44"):
                    rs = subprocess.run(["bash", "-c", script_body], env=dict(clean_env, SEED=seed), capture_output=True, text=True)
                    self.assertEqual(rs.returncode, 0, rs.stderr)
                    self.assertIn(f"OUT={tmp}/saved_models_55p/{base_dir}_seed{seed}|", rs.stdout)
                    self.assertIn(f"LOG={tmp}/lightning_logs/{base_dir}_seed{seed}|", rs.stdout)

                r_bad = subprocess.run(["bash", "-c", script_body], env=dict(clean_env, SEED="45"), capture_output=True, text=True)
                self.assertEqual(r_bad.returncode, 1)

                out_s43 = Path(tmp) / "saved_models_55p" / f"{base_dir}_seed43"
                (out_s43 / "epoch=05.ckpt").write_text("x", encoding="utf-8")
                r_blk = subprocess.run(["bash", "-c", script_body], env=dict(clean_env, SEED="43"), capture_output=True, text=True)
                self.assertEqual(r_blk.returncode, 1)

                r_nolast = subprocess.run(
                    ["bash", "-c", script_body],
                    env=dict(clean_env, SEED="43", ALLOW_RESUME="1"),
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(r_nolast.returncode, 1)

                last_ckpt = out_s43 / "last.ckpt"
                last_ckpt.write_text("x", encoding="utf-8")
                r_res = subprocess.run(
                    ["bash", "-c", script_body],
                    env=dict(clean_env, SEED="43", ALLOW_RESUME="1"),
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(r_res.returncode, 0, r_res.stderr)
                self.assertIn(f"--resume_ckpt {last_ckpt}", r_res.stdout)


class TestStatsExt40MultiseedMigration(unittest.TestCase):
    """[2026-12-12 B4 §5] Kiểm thử script thống kê scripts/analysis/stats_ext40_multiseed.py."""

    STATS_SCRIPT = REPO_ROOT / "scripts" / "analysis" / "stats_ext40_multiseed.py"
    LAB_EXP_DIR = WORKSPACE_ROOT / ".lab" / "20261207-extended-test" / "experiments"
    LAB_RUN_DIR = WORKSPACE_ROOT / ".lab" / "20261207-extended-test"

    def test_script_exists_compiles_and_no_hardcoded_lab_or_home_paths(self):
        """Xác minh script tồn tại, biên dịch hợp lệ, có cờ --repo-root/--out và không hardcode /home/ hay .lab/."""
        self.assertTrue(self.STATS_SCRIPT.is_file(), f"Thiếu {self.STATS_SCRIPT}")
        res = subprocess.run([sys.executable, "-m", "py_compile", str(self.STATS_SCRIPT)], capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, res.stderr)

        src = self.STATS_SCRIPT.read_text(encoding="utf-8")
        active_code = "\n".join(ln for ln in src.splitlines() if ln.strip() and not ln.strip().startswith("#"))
        self.assertNotIn("/home/", active_code)
        self.assertIn("--repo-root", src)
        self.assertIn("--out", src)
        self.assertIn("patients-new-40.csv", src)
        self.assertIn("patients-used-60.csv", src)

    def test_standalone_execution_graceful_missing_logs_and_exact_csv_match(self):
        """Chạy độc lập với bản sao repo tạm (thiếu log 262088/276245), xác minh exit 0 và khớp từng byte với .lab/stats-*.csv."""
        self.assertTrue(self.STATS_SCRIPT.is_file(), f"Thiếu {self.STATS_SCRIPT}")
        p40_lab = self.LAB_RUN_DIR / "patients-new-40.csv"
        p60_lab = self.LAB_RUN_DIR / "patients-used-60.csv"
        p40_repo = REPO_ROOT / "reports" / "hpc-uit-ext40" / "patients-new-40.csv"
        p60_repo = REPO_ROOT / "reports" / "hpc-uit-ext40" / "patients-used-60.csv"

        src_p40 = p40_repo if p40_repo.is_file() else p40_lab
        src_p60 = p60_repo if p60_repo.is_file() else p60_lab
        if not (src_p40.is_file() and src_p60.is_file()):
            self.skipTest("Thiếu patients-new-40.csv / patients-used-60.csv để kiểm thử tích hợp")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            fake_repo = tmp_path / "repo"
            out_dir = tmp_path / "out_stats"

            # Tạo cây reports/ trong repo tạm (không ghi vào reports/ của repo thật)
            (fake_repo / "reports" / "hpc-uit-ext40").mkdir(parents=True)
            for fname in ("ext40_all12_per_slice_results.csv",):
                os.symlink(REPO_ROOT / "reports" / "hpc-uit-ext40" / fname, fake_repo / "reports" / "hpc-uit-ext40" / fname)
            shutil.copy2(src_p40, fake_repo / "reports" / "hpc-uit-ext40" / "patients-new-40.csv")
            shutil.copy2(src_p60, fake_repo / "reports" / "hpc-uit-ext40" / "patients-used-60.csv")

            os.symlink(REPO_ROOT / "reports" / "hpc-uit-b3-multiseed", fake_repo / "reports" / "hpc-uit-b3-multiseed")
            os.symlink(REPO_ROOT / "reports" / "hpc-uit-55p", fake_repo / "reports" / "hpc-uit-55p")

            # Chỉ gắn 4 log có trong repo; cố ý bỏ thiếu 262088 và 276245 để kiểm tra xử lý mượt
            (fake_repo / "scripts" / "output-hpc-uit").mkdir(parents=True)
            for sub in ("test_ext40_hpcuit", "test_b3_multiseed_hpcuit", "test_wave_c_120_hpcuit", "test_benchmark_hpcuit"):
                os.symlink(REPO_ROOT / "scripts" / "output-hpc-uit" / sub, fake_repo / "scripts" / "output-hpc-uit" / sub)

            res = subprocess.run(
                [sys.executable, str(self.STATS_SCRIPT), "--repo-root", str(fake_repo), "--out", str(out_dir)],
                capture_output=True,
                text=True,
            )
            self.assertEqual(res.returncode, 0, f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}")

            expected_stat_csvs = [
                "stats-ext40-12groups.csv",
                "stats-ext40-patient-means.csv",
                "stats-partA-tests.csv",
                "stats-partA-vendor.csv",
                "stats-partB-exploratory-seedavg-wilcoxon.csv",
                "stats-partB-patient-means.csv",
                "stats-partB-per-seed.csv",
                "stats-partB-seed-deltas.csv",
                "stats-partB-seed-summary.csv",
                "stats-sanity-groups.csv",
            ]
            for csv_name in expected_stat_csvs:
                gen_p = out_dir / csv_name
                self.assertTrue(gen_p.is_file(), f"Thiếu tệp đầu ra {csv_name}")
                if self.LAB_EXP_DIR.is_dir():
                    ref_p = self.LAB_EXP_DIR / csv_name
                    self.assertTrue(ref_p.is_file(), f"Thiếu tệp đối chiếu {ref_p}")
                    import pandas as pd  # noqa: WPS433

                    try:
                        import scipy  # type: ignore # noqa: F401
                        has_scipy = True
                    except Exception:
                        has_scipy = False

                    if pd.__version__ == "3.1.2" and has_scipy:
                        self.assertEqual(
                            gen_p.read_bytes(),
                            ref_p.read_bytes(),
                            f"Nội dung {csv_name} không khớp từng byte với {ref_p}",
                        )
                    else:
                        # Khi chạy trên phiên bản pandas khác (vd 3.0.6 trên Python 3.14) hoặc thiếu scipy,
                        # đối chiếu toàn bộ cấu trúc, cột phi-số và sai số dấu phẩy động <= 1e-12
                        df_gen = pd.read_csv(gen_p)
                        df_ref = pd.read_csv(ref_p)
                        self.assertEqual(list(df_gen.columns), list(df_ref.columns), csv_name)
                        self.assertEqual(len(df_gen), len(df_ref), csv_name)
                        for col in df_gen.columns:
                            if col == "scipy_check" and not has_scipy:
                                self.assertTrue((df_gen[col] == "scipy not available").all())
                            elif pd.api.types.is_numeric_dtype(df_ref[col]):
                                import numpy as np
                                np.testing.assert_allclose(
                                    df_gen[col].to_numpy(dtype=float),
                                    df_ref[col].to_numpy(dtype=float),
                                    rtol=1e-12,
                                    atol=1e-12,
                                    err_msg=f"Sai lệch số học ở {csv_name}:{col}",
                                )
                            else:
                                self.assertEqual(
                                    df_gen[col].fillna("").astype(str).tolist(),
                                    df_ref[col].fillna("").astype(str).tolist(),
                                    f"Sai lệch cột chuỗi ở {csv_name}:{col}",
                                )

            # Kiểm tra mọi kiểm tra hợp lệ đều PASS ngay cả khi thiếu 262088/276245
            import pandas as pd
            checks_df = pd.read_csv(out_dir / "stats-sanity-checks.csv")
            self.assertTrue((checks_df["result"] == "PASS").all(), checks_df.to_string())
            logcheck_df = pd.read_csv(out_dir / "stats-sanity-logcheck.csv")
            self.assertEqual(len(logcheck_df), 31)

            # Nếu có sẵn 262088.out và 276245.out trong .lab, kiểm tra kịch bản đặt chúng vào scripts/output-hpc-uit/
            log_262 = WORKSPACE_ROOT / ".lab" / "20261130-solar-rootcause" / "metrics" / "262088.out"
            log_276 = WORKSPACE_ROOT / ".lab" / "20261026-restart-intake" / "metrics" / "276245.out"
            if log_262.is_file() and log_276.is_file():
                out_dir_full = tmp_path / "out_stats_full"
                (fake_repo / "scripts" / "output-hpc-uit" / "test_solar_v2_hpcuit" / "log").mkdir(parents=True)
                (fake_repo / "scripts" / "output-hpc-uit" / "rescore_test_ssimfp64_hpcuit" / "log").mkdir(parents=True)
                os.symlink(log_262, fake_repo / "scripts" / "output-hpc-uit" / "test_solar_v2_hpcuit" / "log" / "262088.out")
                os.symlink(log_276, fake_repo / "scripts" / "output-hpc-uit" / "rescore_test_ssimfp64_hpcuit" / "log" / "276245.out")
                res_full = subprocess.run(
                    [sys.executable, str(self.STATS_SCRIPT), "--repo-root", str(fake_repo), "--out", str(out_dir_full)],
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(res_full.returncode, 0, res_full.stderr)
                self.assertEqual(len(pd.read_csv(out_dir_full / "stats-sanity-logcheck.csv")), 40)


if __name__ == "__main__":
    unittest.main()
