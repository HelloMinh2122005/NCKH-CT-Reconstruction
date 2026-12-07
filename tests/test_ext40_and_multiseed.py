#!/usr/bin/env python3
# ==============================================================================
# KIỂM THỬ ĐƠN VỊ TDD CHO PART B1 (SEED 42/43/44 + ALLOW_RESUME)
# VÀ PART A2 (TẬP TEST MỞ RỘNG 40 BỆNH NHÂN + CỔNG TƯƠNG ĐƯƠNG A3 L094)
# ==============================================================================

from __future__ import annotations

import csv
import importlib
import json
import os
import re
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
WORKSPACE_ROOT = REPO_ROOT.parent.parent
LINTER_PATH = WORKSPACE_ROOT / ".claude" / "tools" / "slurm_lint.py"
FROZEN_40_CSV = WORKSPACE_ROOT / ".lab" / "20261207-extended-test" / "patients-new-40.csv"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

B1_SCRIPTS = [
    ("train_solar_v2f_90.sh", "SOLAR_DualMamba_v2F_90", "30"),
    ("train_solar_v2f_120.sh", "SOLAR_DualMamba_v2F_120", "30"),
    ("train_learn_la_90_rerun.sh", "LEARN_90_rerun", "30"),
    ("train_learn_la_120.sh", "LEARN_120", "50"),
]

EXT40_PATIENTS_EXPECTED = {
    "L181": 164, "L183": 144, "L185": 144, "L186": 167, "L187": 131,
    "L188": 157, "L193": 169, "L196": 84,  "L203": 223, "L209": 98,
    "L210": 149, "L212": 204, "L213": 81,  "L216": 181, "L218": 174,
    "L219": 154, "L220": 156, "L221": 99,  "L228": 156, "L229": 136,
    "L231": 154, "L232": 169, "L234": 127, "L235": 142, "L237": 140,
    "L238": 149, "L241": 155, "L244": 139, "L248": 167, "L250": 154,
    "L251": 147, "L257": 137, "L260": 82,  "L266": 175, "L267": 137,
    "L269": 152, "L273": 165, "L277": 214, "L288": 104, "L299": 155,
}

_SAVED_MODULES = None


def _is_real_module(mod) -> bool:
    return mod is not None and hasattr(mod, "__file__") and mod.__file__ is not None


def _build_local_stubs():
    """Tạo stub tối giản cho thư viện cluster-only khi chạy cục bộ, tự khôi phục trong tearDownModule."""
    torch_mod = types.ModuleType("torch")
    torch_utils = types.ModuleType("torch.utils")
    torch_utils_data = types.ModuleType("torch.utils.data")
    torch_utils_data.Dataset = object
    torch_utils_data.DataLoader = MagicMock
    torch_mock_cuda = types.SimpleNamespace(
        is_available=lambda: False,
        max_memory_allocated=lambda: 0,
        empty_cache=lambda: None,
    )
    torch_mod.utils = torch_utils
    torch_utils.data = torch_utils_data
    torch_mod.cuda = torch_mock_cuda
    torch_mod.Tensor = MagicMock
    torch_mod.load = lambda *a, **kw: {}
    torch_mod.no_grad = MagicMock
    torch_mod.from_numpy = lambda arr: arr

    tv_mod = types.ModuleType("torchvision")
    tv_tr = types.ModuleType("torchvision.transforms")
    tv_tr.Compose = lambda xs: xs
    tv_tr.Resize = lambda sz: (lambda x: x)
    tv_mod.transforms = tv_tr

    pl_mod = types.ModuleType("pytorch_lightning")
    pl_mod.seed_everything = lambda *a, **kw: None
    pl_mod.Trainer = MagicMock()
    pl_mod.LightningDataModule = object

    tqdm_mod = types.ModuleType("tqdm")
    tqdm_mod.tqdm = lambda it, **kw: it

    stubs = {
        "torch": torch_mod,
        "torch.utils": torch_utils,
        "torch.utils.data": torch_utils_data,
        "torchvision": tv_mod,
        "torchvision.transforms": tv_tr,
        "pytorch_lightning": pl_mod,
        "tqdm": tqdm_mod,
        "odl": types.ModuleType("odl"),
        "odl.contrib": types.ModuleType("odl.contrib"),
        "odl.contrib.torch": types.ModuleType("odl.contrib.torch"),
        "PIL": types.ModuleType("PIL"),
        "PIL.Image": types.ModuleType("PIL.Image"),
    }
    stubs["odl.contrib"].torch = stubs["odl.contrib.torch"]
    stubs["PIL"].Image = stubs["PIL.Image"]

    model_specs = {
        "baselines.SOLAR_DualMamba": ("baselines.SOLAR_DualMamba.models", "SOLAR_DualMamba_LA"),
        "baselines.LEARN": ("baselines.LEARN.models", "LEARN_LA"),
        "baselines.RegFormer": ("baselines.RegFormer.models", "RegFormer_LA"),
        "baselines.DuDoTrans": ("baselines.DuDoTrans.models", "DuDoTrans_LA"),
    }
    for pkg_name, (mod_name, cls_name) in model_specs.items():
        pkg_mod = types.ModuleType(pkg_name)
        pkg_mod.__path__ = [str(REPO_ROOT / pkg_name.replace(".", os.sep))]
        mdl_mod = types.ModuleType(mod_name)
        cls_mock = MagicMock()
        cls_mock.load_from_checkpoint = MagicMock(return_value=MagicMock())
        setattr(mdl_mod, cls_name, cls_mock)
        stubs[pkg_name] = pkg_mod
        stubs[mod_name] = mdl_mod

    return stubs


def setUpModule():
    global _SAVED_MODULES
    _SAVED_MODULES = sys.modules.copy()
    if not _is_real_module(sys.modules.get("torch")):
        try:
            import torch  # noqa: F401
        except ImportError:
            pass
    if not _is_real_module(sys.modules.get("torch")):
        for mod_name in list(sys.modules.keys()):
            if any(
                mod_name.startswith(prefix)
                for prefix in (
                    "baselines.",
                    "data.",
                    "scripts.evaluate_fbp",
                )
            ):
                del sys.modules[mod_name]
        for name, mod in _build_local_stubs().items():
            sys.modules[name] = mod


def tearDownModule():
    global _SAVED_MODULES
    if _SAVED_MODULES is not None:
        for name in list(sys.modules.keys()):
            if name not in _SAVED_MODULES:
                del sys.modules[name]
        for name, mod in _SAVED_MODULES.items():
            sys.modules[name] = mod
        _SAVED_MODULES = None


def _write_fake_dicom(path: Path, meta: dict) -> None:
    """Ghi tệp DICOM giả lập chứa metadata JSON để kiểm thử không cần binary DICOM thật."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(meta), encoding="utf-8")


def _fake_pydicom_module():
    """Tạo đối tượng giả lập pydicom.dcmread đọc tệp JSON từ _write_fake_dicom."""
    def _dcmread(path, stop_before_pixels=False):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return SimpleNamespace(**data)

    return SimpleNamespace(dcmread=_dcmread, read_file=_dcmread)


def _extract_bash_array(content: str, var_name: str) -> list[str]:
    m = re.search(rf"{var_name}=\(([^)]+)\)", content)
    if not m:
        return []
    return re.findall(r'"([^"]+)"', m.group(1))


class TestPartB1MultiSeedAndAllowResume(unittest.TestCase):
    """Kiểm thử hợp đồng & thực thi bash cho Part B1 (SEED=42/43/44 + ALLOW_RESUME)."""

    def test_b1_scripts_seed_parameterization_and_allow_resume_contract(self):
        for fname, base_dir, default_epochs in B1_SCRIPTS:
            path = REPO_ROOT / "scripts" / fname
            self.assertTrue(path.is_file(), f"Thiếu script {fname}")
            c = path.read_text(encoding="utf-8")

            self.assertIn("#SBATCH --partition=normal", c)
            self.assertIn("#SBATCH --gres=gpu:2g.35gb:1", c)
            self.assertIn(f'MAX_EPOCHS="${{MAX_EPOCHS:-{default_epochs}}}"', c)
            self.assertIn('SEED="${SEED:-42}"', c)
            self.assertRegex(c, r'case "\$SEED" in\s*\n?\s*42\|43\|44\)')
            self.assertIn('_seed${SEED}', c)
            self.assertIn('--seed "$SEED"', c)
            self.assertNotIn("--seed 42", c, f"{fname} không được giữ cứng --seed 42")
            self.assertIn("--seed ${SEED}", c, f"{fname} phải in seed thực tế ra stdout")
            self.assertIn('ALLOW_RESUME="${ALLOW_RESUME:-0}"', c)
            self.assertIn('if [ "$ALLOW_RESUME" = "1" ]; then', c)
            self.assertIn('last.ckpt', c)
            self.assertIn('--resume_ckpt "$RESUME_CKPT"', c)
            self.assertIn('find "$OUTPUT_DIR" -name "*.ckpt" 2>/dev/null | grep -q .', c)

        # Kiểm tra riêng train_learn_la_120.sh: đã xóa khối RESUME_CKPT dead-code sau exit 1
        learn120 = (REPO_ROOT / "scripts" / "train_learn_la_120.sh").read_text(encoding="utf-8")
        self.assertEqual(learn120.count('RESUME_CKPT=$(find "$OUTPUT_DIR" -name "last.ckpt"'), 1)

    def test_b1_scripts_runtime_seed_and_resume_behavior(self):
        for fname, base_dir, _ in B1_SCRIPTS:
            c = (REPO_ROOT / "scripts" / fname).read_text(encoding="utf-8")
            seed_block = re.search(
                r'(SEED="\$\{SEED:-42\}".*?esac)',
                c,
                re.DOTALL,
            )
            self.assertIsNotNone(seed_block, f"{fname} thiếu khối kiểm tra SEED")
            dir_block = re.search(
                r'(OUTPUT_DIR=.*?mkdir -p "\$OUTPUT_DIR" "\$LOG_DIR")',
                c,
                re.DOTALL,
            )
            self.assertIsNotNone(dir_block, f"{fname} thiếu khối OUTPUT_DIR/LOG_DIR")
            guard_block = re.search(
                r'(ALLOW_RESUME="\$\{ALLOW_RESUME:-0\}".*?^fi)\n',
                c,
                re.DOTALL | re.MULTILINE,
            )
            self.assertIsNotNone(guard_block, f"{fname} thiếu khối guard ALLOW_RESUME")

            with tempfile.TemporaryDirectory() as tmp:
                clean_env = {k: v for k, v in os.environ.items() if k not in ("SEED", "ALLOW_RESUME")}
                script_body = "\n".join([
                    "set -euo pipefail",
                    f'REPO="{tmp}"',
                    'ANGLE="90"' if "_90" in fname else 'ANGLE="120"',
                    seed_block.group(1),
                    dir_block.group(1),
                    guard_block.group(1),
                    'echo "OUT=$OUTPUT_DIR|LOG=$LOG_DIR|SEED=$SEED|EXTRA=${EXTRA_ARGS[*]:-}"',
                ])

                # 1) SEED mặc định = 42 -> không thêm hậu tố _seed42
                r42 = subprocess.run(["bash", "-c", script_body], env=clean_env, capture_output=True, text=True)
                self.assertEqual(r42.returncode, 0, r42.stderr)
                self.assertIn(f"OUT={tmp}/saved_models_55p/{base_dir.replace('_90', '_90').replace('_120', '_120')}|", r42.stdout)
                self.assertNotIn("_seed42", r42.stdout)

                # 2) SEED=43 -> hậu tố _seed43 ở cả OUTPUT_DIR và LOG_DIR
                r43 = subprocess.run(["bash", "-c", script_body], env=dict(clean_env, SEED="43"), capture_output=True, text=True)
                self.assertEqual(r43.returncode, 0, r43.stderr)
                self.assertIn(f"saved_models_55p/{base_dir}_seed43", r43.stdout)
                self.assertIn(f"lightning_logs/{base_dir}_seed43", r43.stdout)

                # 3) SEED=44 -> hậu tố _seed44
                r44 = subprocess.run(["bash", "-c", script_body], env=dict(clean_env, SEED="44"), capture_output=True, text=True)
                self.assertEqual(r44.returncode, 0, r44.stderr)
                self.assertIn(f"saved_models_55p/{base_dir}_seed44", r44.stdout)
                self.assertIn(f"lightning_logs/{base_dir}_seed44", r44.stdout)

                # 4) SEED=45 không hợp lệ -> fail-fast exit 1
                r_bad = subprocess.run(["bash", "-c", script_body], env=dict(clean_env, SEED="45"), capture_output=True, text=True)
                self.assertNotEqual(r_bad.returncode, 0)

                # 5) Có .ckpt với ALLOW_RESUME=0 -> chặn ngay; ALLOW_RESUME=1 nhưng thiếu last.ckpt -> lỗi; có last.ckpt -> resume
                out_seed43 = Path(tmp) / "saved_models_55p" / f"{base_dir}_seed43"
                (out_seed43 / "epoch=05.ckpt").write_text("x", encoding="utf-8")
                r_block = subprocess.run(["bash", "-c", script_body], env=dict(clean_env, SEED="43"), capture_output=True, text=True)
                self.assertNotEqual(r_block.returncode, 0)

                r_nolast = subprocess.run(
                    ["bash", "-c", script_body],
                    env=dict(clean_env, SEED="43", ALLOW_RESUME="1"),
                    capture_output=True,
                    text=True,
                )
                self.assertNotEqual(r_nolast.returncode, 0)

                last_ckpt = out_seed43 / "last.ckpt"
                last_ckpt.write_text("x", encoding="utf-8")
                r_resume = subprocess.run(
                    ["bash", "-c", script_body],
                    env=dict(clean_env, SEED="43", ALLOW_RESUME="1"),
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(r_resume.returncode, 0, r_resume.stderr)
                self.assertIn(f"--resume_ckpt {last_ckpt}", r_resume.stdout)

    def test_b1_scripts_bash_syntax_and_slurm_lint(self):
        paths = [str(REPO_ROOT / "scripts" / fname) for fname, _, _ in B1_SCRIPTS]
        for p in paths:
            r = subprocess.run(["bash", "-n", p], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
        if LINTER_PATH.is_file():
            res = subprocess.run(
                [sys.executable, str(LINTER_PATH), "--profile", "hpc-uit", "--json", *paths],
                capture_output=True,
                text=True,
            )
            self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
            payload = json.loads(res.stdout)
            for item in payload["results"]:
                self.assertEqual(item["errors"], [])
                self.assertEqual(item["warnings"], [])


class TestPartA21BuildAapmExtSplit(unittest.TestCase):
    """Kiểm thử scripts/build_aapm_ext_split.py (sắp xếp theo z, symlink tương đối, ánh xạ SOP UID)."""

    def test_build_aapm_ext_split_sorts_by_ascending_z_and_creates_relative_symlinks(self):
        from scripts import build_aapm_ext_split

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            raw_dir = tmp_path / "raw"
            split_dir = tmp_path / "split"
            csv_path = tmp_path / "patients.csv"

            # L181 bố cục phẳng IDC (<PID>/<uuid>.dcm) với tên tệp đảo ngược thứ tự z
            _write_fake_dicom(
                raw_dir / "L181" / "aaa.dcm",
                {"ImagePositionPatient": [0.0, 0.0, 30.0], "SOPInstanceUID": "1.2.3.30", "InstanceNumber": 3},
            )
            _write_fake_dicom(
                raw_dir / "L181" / "bbb.dcm",
                {"ImagePositionPatient": [0.0, 0.0, 10.0], "SOPInstanceUID": "1.2.3.10", "InstanceNumber": 1},
            )
            _write_fake_dicom(
                raw_dir / "L181" / "ccc.dcm",
                {"ImagePositionPatient": [0.0, 0.0, 20.0], "SOPInstanceUID": "1.2.3.20", "InstanceNumber": 2},
            )

            # L094 bố cục lồng full_3mm (<PID>/full_3mm/*.dcm)
            _write_fake_dicom(
                raw_dir / "L094" / "full_3mm" / "00000001.dcm",
                {"ImagePositionPatient": [0.0, 0.0, -5.0], "SOPInstanceUID": "1.2.94.2", "InstanceNumber": 2},
            )
            _write_fake_dicom(
                raw_dir / "L094" / "full_3mm" / "00000002.dcm",
                {"ImagePositionPatient": [0.0, 0.0, -10.0], "SOPInstanceUID": "1.2.94.1", "InstanceNumber": 1},
            )

            csv_path.write_text("patient_id,n_slices\nL181,3\nL094,2\n", encoding="utf-8")

            with patch.object(build_aapm_ext_split, "pydicom", _fake_pydicom_module()):
                summary = build_aapm_ext_split.build_ext_split(
                    raw_dir=str(raw_dir),
                    split_dir=str(split_dir),
                    patients_csv=str(csv_path),
                )

            self.assertEqual(summary["total_slices"], 5)

            # Kiểm tra thứ tự symlink L181 phải tăng dần theo z (10 -> bbb, 20 -> ccc, 30 -> aaa)
            l181_dir = split_dir / "test" / "L181" / "full_3mm"
            expected_targets = ["bbb.dcm", "ccc.dcm", "aaa.dcm"]
            for idx, exp_name in enumerate(expected_targets, start=1):
                link_p = l181_dir / f"L181_FD_3_1.CT.{idx:08d}.IMA"
                self.assertTrue(link_p.is_symlink(), f"Thiếu symlink {link_p}")
                raw_target = os.readlink(link_p)
                self.assertFalse(os.path.isabs(raw_target), f"Symlink phải là tương đối: {raw_target}")
                self.assertTrue(link_p.exists(), f"Symlink gãy: {link_p}")
                self.assertEqual(os.path.basename(raw_target), exp_name)

            # Kiểm tra tệp ánh xạ CSV từng bệnh nhân và JSON tổng hợp
            p_map_csv = split_dir / "test" / "L181" / "slice_index_sop_map.csv"
            self.assertTrue(p_map_csv.is_file())
            with p_map_csv.open("r", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual([r["sop_instance_uid"] for r in rows], ["1.2.3.10", "1.2.3.20", "1.2.3.30"])
            self.assertEqual([r["slice_idx"] for r in rows], ["1", "2", "3"])
            self.assertEqual(
                set(rows[0].keys()),
                {"patient_id", "slice_idx", "symlink_name", "raw_relpath", "sop_instance_uid", "z_pos", "instance_number"},
            )

            combined_json = split_dir / "slice_index_sop_map.json"
            self.assertTrue(combined_json.is_file())
            payload = json.loads(combined_json.read_text(encoding="utf-8"))
            self.assertEqual(len(payload["records"]), 5)

    def test_build_aapm_ext_split_fails_fast_on_missing_or_duplicate_z_and_csv_mismatch(self):
        from scripts import build_aapm_ext_split

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            # 1) Thiếu ImagePositionPatient
            raw_missing = tmp_path / "raw_missing"
            _write_fake_dicom(raw_missing / "L181" / "a.dcm", {"SOPInstanceUID": "1.1", "InstanceNumber": 1})
            with patch.object(build_aapm_ext_split, "pydicom", _fake_pydicom_module()):
                with self.assertRaises(ValueError):
                    build_aapm_ext_split.build_ext_split(str(raw_missing), str(tmp_path / "s1"), patients=["L181"])

            # 2) Trùng giá trị z
            raw_dup = tmp_path / "raw_dup"
            _write_fake_dicom(
                raw_dup / "L181" / "a.dcm",
                {"ImagePositionPatient": [0.0, 0.0, 12.5], "SOPInstanceUID": "1.1", "InstanceNumber": 1},
            )
            _write_fake_dicom(
                raw_dup / "L181" / "b.dcm",
                {"ImagePositionPatient": [0.0, 0.0, 12.5], "SOPInstanceUID": "1.2", "InstanceNumber": 2},
            )
            with patch.object(build_aapm_ext_split, "pydicom", _fake_pydicom_module()):
                with self.assertRaises(ValueError):
                    build_aapm_ext_split.build_ext_split(str(raw_dup), str(tmp_path / "s2"), patients=["L181"])

            # 3) Sai số lát so với --patients_csv
            raw_ok = tmp_path / "raw_ok"
            _write_fake_dicom(
                raw_ok / "L181" / "a.dcm",
                {"ImagePositionPatient": [0.0, 0.0, 1.0], "SOPInstanceUID": "1.1", "InstanceNumber": 1},
            )
            bad_csv = tmp_path / "bad.csv"
            bad_csv.write_text("patient_id,n_slices\nL181,2\n", encoding="utf-8")
            with patch.object(build_aapm_ext_split, "pydicom", _fake_pydicom_module()):
                with self.assertRaises(ValueError):
                    build_aapm_ext_split.build_ext_split(str(raw_ok), str(tmp_path / "s3"), patients_csv=str(bad_csv))


class TestPartA22PrepareDataSplitsFlag(unittest.TestCase):
    """Kiểm thử cờ --splits trong cả data/aapm/prepare_data_sinogram_LA.py và data/prepare_data_sinogram_LA.py."""

    def test_splits_default_and_test_only_both_prepare_modules(self):
        for mod_name in ("data.aapm.prepare_data_sinogram_LA", "data.prepare_data_sinogram_LA"):
            mod = importlib.import_module(mod_name)
            with patch.object(sys, "argv", ["prepare_data_sinogram_LA.py"]):
                a_def = mod.parse_args()
                self.assertEqual(a_def.splits, ["train", "val", "test"])

            with patch.object(sys, "argv", ["prepare_data_sinogram_LA.py", "--splits", "test", "--test_patients", "L181", "L183"]):
                a_test = mod.parse_args()
                self.assertEqual(a_test.splits, ["test"])

            # --splits test với --test_patients chỉ khởi tạo đúng 1 provider (test)
            fake_prov = MagicMock()
            fake_prov.__len__.return_value = 0
            with patch.object(mod, "LimitedAngleCT_Provider", return_value=fake_prov) as m_prov, \
                 patch.object(mod, "generate_split") as m_gen:
                with patch.object(
                    sys,
                    "argv",
                    [
                        "prepare_data_sinogram_LA.py",
                        "--data_dir", "/tmp/ext_split",
                        "--output_dir", "/tmp/ext_cache",
                        "--splits", "test",
                        "--test_patients", "L181", "L183",
                    ],
                ):
                    mod.main()
            self.assertEqual(m_prov.call_count, 1, f"{mod_name}: --splits test chỉ được gọi 1 provider")
            self.assertEqual(m_prov.call_args.kwargs.get("patient_list"), ["L181", "L183"])
            self.assertTrue(m_prov.call_args.kwargs.get("test"))
            self.assertEqual(m_gen.call_count, 1)

            # --splits test mà quên --test_patients phải fail-fast (không rơi về L310)
            with patch.object(mod, "LimitedAngleCT_Provider") as m_prov_fail, \
                 patch.object(mod, "generate_split"):
                with patch.object(
                    sys,
                    "argv",
                    [
                        "prepare_data_sinogram_LA.py",
                        "--data_dir", "/tmp/ext_split",
                        "--output_dir", "/tmp/ext_cache",
                        "--splits", "test",
                    ],
                ):
                    with self.assertRaises(ValueError):
                        mod.main()
            self.assertEqual(m_prov_fail.call_count, 0)


class TestPartA23SplitGuardsAndCohortWiring(unittest.TestCase):
    """Kiểm thử named cohort 'aapm_ext' (40 BN / 5,935 lát) và cờ --cohort tại các entry point."""

    def test_expected_40_patients_matches_frozen_csv(self):
        from data.split_guards import EXPECTED_AAPM_EXT_PATIENT_SLICES, EXPECTED_AAPM_EXT_TEST_COUNT

        self.assertEqual(EXPECTED_AAPM_EXT_TEST_COUNT, 5935)
        self.assertEqual(EXPECTED_AAPM_EXT_PATIENT_SLICES, EXT40_PATIENTS_EXPECTED)
        self.assertEqual(sum(EXPECTED_AAPM_EXT_PATIENT_SLICES.values()), 5935)
        if FROZEN_40_CSV.is_file():
            with FROZEN_40_CSV.open("r", encoding="utf-8") as f:
                csv_map = {r["patient_id"]: int(r["n_slices"]) for r in csv.DictReader(f)}
            self.assertEqual(EXPECTED_AAPM_EXT_PATIENT_SLICES, csv_map)

    def test_split_guards_aapm_ext_validation(self):
        from data.split_guards import assert_aapm_split_counts, assert_aapm_test_dataset_count

        valid_paths = []
        for pid, n in EXT40_PATIENTS_EXPECTED.items():
            for idx in range(1, n + 1):
                valid_paths.append(f"/datastore/doanhbc/minhdphan/datasets/aapm_ext/limited_angle/test/gt_size_256/{pid}_FD_3_1.CT.{idx:08d}.npy")

        ds_ok = SimpleNamespace(slices_path=valid_paths, __len__=lambda self=None: len(valid_paths))
        # Dùng wrapper có __len__ chuẩn
        class _FakeDS:
            def __init__(self, paths):
                self.slices_path = paths
            def __len__(self):
                return len(self.slices_path)

        res = assert_aapm_split_counts(SimpleNamespace(test_dataset=_FakeDS(valid_paths)), "test", cohort="aapm_ext")
        self.assertEqual(res, {"test": 5935})
        self.assertEqual(assert_aapm_test_dataset_count(_FakeDS(valid_paths), cohort="aapm_ext"), 5935)

        # Sai tổng số lát (757 thay vì 5935) -> AssertionError
        with self.assertRaises(AssertionError):
            assert_aapm_split_counts(SimpleNamespace(test_dataset=_FakeDS(valid_paths[:757])), "test", cohort="aapm_ext")

        # Tổng đúng 5935 nhưng sai phân bố từng bệnh nhân (chuyển 1 lát từ L181 sang L183) -> AssertionError
        skewed_paths = list(valid_paths)
        skewed_paths[0] = skewed_paths[0].replace("L181", "L183")
        with self.assertRaises(AssertionError):
            assert_aapm_split_counts(SimpleNamespace(test_dataset=_FakeDS(skewed_paths)), "test", cohort="aapm_ext")

        # Chứa L094 -> AssertionError
        with_l094 = valid_paths[:-1] + ["/tmp/L094_FD_3_1.CT.00000001.npy"]
        with self.assertRaises(AssertionError):
            assert_aapm_split_counts(SimpleNamespace(test_dataset=_FakeDS(with_l094)), "test", cohort="aapm_ext")

        # Dùng cohort='aapm_ext' cho stage='fit' phải ném ValueError
        with self.assertRaises(ValueError):
            assert_aapm_split_counts(SimpleNamespace(train_dataset=_FakeDS(valid_paths), val_dataset=_FakeDS(valid_paths[:1])), "fit", cohort="aapm_ext")

    def test_all_eval_entrypoints_expose_and_wire_cohort_flag(self):
        from scripts import evaluate_fbp
        from baselines import eval_utils

        # 1) evaluate_fbp.py
        self.assertEqual(evaluate_fbp.parse_args([]).cohort, "aapm")
        self.assertEqual(evaluate_fbp.parse_args(["--cohort", "aapm_ext"]).cohort, "aapm_ext")
        with self.assertRaises(SystemExit):
            evaluate_fbp.parse_args(["--cohort", "bad_cohort"])

        # 2) eval_utils.run_slice_by_slice_evaluation nhận cohort='aapm_ext'
        fake_dm = MagicMock()
        fake_dm.test_dataset = [f"/tmp/L094_FD_3_1.CT.{i:08d}.npy" for i in range(1, 11)]
        fake_model = MagicMock()
        fake_model.to.return_value = fake_model
        with self.assertRaises(AssertionError):
            eval_utils.run_slice_by_slice_evaluation(
                model=fake_model,
                datamodule=fake_dm,
                method_name="TEST",
                angle_deg=90.0,
                device="cpu",
                cohort="aapm_ext",
            )

        # 3) Tất cả 4 test_*_la.py
        test_modules = [
            "baselines.LEARN.test_learn_la",
            "baselines.RegFormer.test_regformer_la",
            "baselines.DuDoTrans.test_dudotrans_la",
            "baselines.SOLAR_DualMamba.test_solar_dualmamba_la",
        ]
        for mod_name in test_modules:
            mod = importlib.import_module(mod_name)
            with patch.object(sys, "argv", [mod_name]):
                self.assertEqual(mod.parse_args().cohort, "aapm")
            with patch.object(sys, "argv", [mod_name, "--cohort", "aapm_ext"]):
                self.assertEqual(mod.parse_args().cohort, "aapm_ext")

            fake_dm = MagicMock()
            fake_dm.test_dataset = [f"/tmp/L094_FD_3_1.CT.{i:08d}.npy" for i in range(1, 758)]  # 757 != 5935
            fake_trainer = MagicMock()
            with patch.object(mod, "get_datamodule", return_value=fake_dm), \
                 patch.object(mod.pl, "Trainer", return_value=fake_trainer):
                with patch.object(sys, "argv", [mod_name, "--cohort", "aapm_ext", "--ckpt_path", "/tmp/dummy.ckpt"]):
                    with self.assertRaises(AssertionError):
                        mod.main()
                    self.assertEqual(fake_trainer.test.call_count, 0)


class TestPartA24A3EquivAndExt40Scripts(unittest.TestCase):
    """Kiểm thử cổng tương đương A3 L094 và các script slurm mới."""

    def test_a3_l094_equiv_matches_by_sop_uid_even_when_index_order_differs(self):
        from scripts import verify_a3_l094_equiv

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            old_raw = tmp_path / "old_raw"
            old_split = tmp_path / "old_split"
            old_cache = tmp_path / "old_cache"
            new_work = tmp_path / "new_work"

            # Tạo 3 lát L094 hoán vị thứ tự giữa cache cũ (00000001..3) và cache mới (00000001..3 đảo ngược)
            sops = ["1.2.94.101", "1.2.94.102", "1.2.94.103"]
            arrays_gt = [np.full((1, 8, 8), v, dtype=np.float32) for v in (0.2, 0.5, 0.8)]
            arrays_sino = [np.full((1, 4, 8), v * 10.0, dtype=np.float32) for v in (0.2, 0.5, 0.8)]
            arrays_fbp = [np.full((1, 8, 8), v * 0.9, dtype=np.float32) for v in (0.2, 0.5, 0.8)]

            # Raw + old split (1->sop0, 2->sop1, 3->sop2)
            old_link_dir = old_split / "test" / "L094" / "full_3mm"
            old_link_dir.mkdir(parents=True, exist_ok=True)
            for idx, sop in enumerate(sops, start=1):
                dcm_p = old_raw / "L094" / "full_3mm" / f"{idx:08d}.dcm"
                _write_fake_dicom(dcm_p, {"SOPInstanceUID": sop, "ImagePositionPatient": [0.0, 0.0, float(100 - idx)]})
                os.symlink(os.path.relpath(dcm_p, old_link_dir), old_link_dir / f"L094_FD_3_1.CT.{idx:08d}.IMA")

            # Cache cũ theo chỉ số 1, 2, 3
            for angle in (90, 120):
                tag = f"limited_ang_{angle}deg_numview_64_size_256_noise_0"
                (old_cache / "test" / "gt_size_256").mkdir(parents=True, exist_ok=True)
                (old_cache / "test" / tag / "sino").mkdir(parents=True, exist_ok=True)
                (old_cache / "test" / tag / "fbp_u").mkdir(parents=True, exist_ok=True)
                for idx in range(1, 4):
                    stem = f"L094_FD_3_1.CT.{idx:08d}"
                    np.save(old_cache / "test" / "gt_size_256" / f"{stem}.npy", arrays_gt[idx - 1])
                    np.save(old_cache / "test" / tag / "sino" / f"{stem}.npy", arrays_sino[idx - 1])
                    np.save(old_cache / "test" / tag / "fbp_u" / f"{stem}.npy", arrays_fbp[idx - 1])

            # Cache mới có thứ tự đảo ngược (1->sop2, 2->sop1, 3->sop0) + bảng ánh xạ mới
            new_map_rows = []
            for new_idx, old_idx in enumerate([3, 2, 1], start=1):
                stem = f"L094_FD_3_1.CT.{new_idx:08d}"
                new_map_rows.append({
                    "patient_id": "L094",
                    "slice_idx": new_idx,
                    "symlink_name": f"{stem}.IMA",
                    "raw_relpath": f"L094/full_3mm/{old_idx:08d}.dcm",
                    "sop_instance_uid": sops[old_idx - 1],
                    "z_pos": float(100 - old_idx),
                    "instance_number": old_idx,
                })
                for angle in (90, 120):
                    tag = f"limited_ang_{angle}deg_numview_64_size_256_noise_0"
                    (new_work / "limited_angle" / "test" / "gt_size_256").mkdir(parents=True, exist_ok=True)
                    (new_work / "limited_angle" / "test" / tag / "sino").mkdir(parents=True, exist_ok=True)
                    (new_work / "limited_angle" / "test" / tag / "fbp_u").mkdir(parents=True, exist_ok=True)
                    np.save(new_work / "limited_angle" / "test" / "gt_size_256" / f"{stem}.npy", arrays_gt[old_idx - 1])
                    np.save(new_work / "limited_angle" / "test" / tag / "sino" / f"{stem}.npy", arrays_sino[old_idx - 1])
                    np.save(new_work / "limited_angle" / "test" / tag / "fbp_u" / f"{stem}.npy", arrays_fbp[old_idx - 1])

            (new_work / "split").mkdir(parents=True, exist_ok=True)
            (new_work / "split" / "slice_index_sop_map.json").write_text(
                json.dumps({"records": new_map_rows}), encoding="utf-8"
            )

            with patch.object(verify_a3_l094_equiv, "pydicom", _fake_pydicom_module()):
                rc_ok = verify_a3_l094_equiv.main([
                    "--raw_dir", str(old_raw),
                    "--tmp_work_dir", str(new_work),
                    "--old_cache_dir", str(old_cache),
                    "--old_split_dir", str(old_split),
                    "--expected_slices", "3",
                    "--skip_generate",
                ])
                self.assertEqual(rc_ok, 0)

                # Tạo sai lệch > 1e-5 * max(abs(old_arr)) -> phải FAIL (!= 0)
                bad_gt = arrays_gt[2] + 1e-3
                np.save(new_work / "limited_angle" / "test" / "gt_size_256" / "L094_FD_3_1.CT.00000001.npy", bad_gt)
                rc_fail = verify_a3_l094_equiv.main([
                    "--raw_dir", str(old_raw),
                    "--tmp_work_dir", str(new_work),
                    "--old_cache_dir", str(old_cache),
                    "--old_split_dir", str(old_split),
                    "--expected_slices", "3",
                    "--skip_generate",
                ])
                self.assertNotEqual(rc_fail, 0)

    def test_a2_hpcuit_scripts_exist_valid_bash_and_slurm_lint(self):
        scripts_cfg = [
            ("prepare_ext40_cache_hpcuit.sh", "small", "gpu:1g.18gb:1", "04:00:00"),
            ("verify_a3_l094_equiv_hpcuit.sh", "small", "gpu:1g.18gb:1", "00:30:00"),
            ("test_ext40_hpcuit.sh", "normal", "gpu:2g.35gb:1", "08:00:00"),
        ]
        paths = []
        for fname, part, gres, walltime in scripts_cfg:
            p = REPO_ROOT / "scripts" / fname
            self.assertTrue(p.is_file(), f"Thiếu script {fname}")
            c = p.read_text(encoding="utf-8")
            self.assertIn(f"#SBATCH --partition={part}", c)
            self.assertIn(f"#SBATCH --gres={gres}", c)
            self.assertIn(f"#SBATCH --time={walltime}", c)
            self.assertIn("set -euo pipefail", c)
            self.assertLess(c.find("trap cleanup EXIT"), c.find("mkdir -p"))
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
            for item in payload["results"]:
                self.assertEqual(item["errors"], [])
                self.assertEqual(item["warnings"], [])

    def test_test_ext40_hpcuit_contract_10_ckpts_12_groups_cohort_no_allow_custom_split(self):
        c = (REPO_ROOT / "scripts" / "test_ext40_hpcuit.sh").read_text(encoding="utf-8")
        self.assertEqual(sorted(_extract_bash_array(c, "TEST_PATIENTS")), sorted(EXT40_PATIENTS_EXPECTED.keys()))
        self.assertIn("--cohort aapm_ext", c)
        self.assertIn("reports/hpc-uit-ext40", c)
        self.assertIn("71220", c)

        active_code = "\n".join(ln for ln in c.splitlines() if ln.strip() and not ln.strip().startswith("#"))
        self.assertNotIn("reports/hpc-uit-55p", active_code)
        self.assertNotIn("--allow_custom_split", active_code)
        self.assertNotIn("CKPT_LEARN_90=", active_code)
        self.assertNotIn("LEARN_90/LEARN_AAPM_LA_90deg_view64", active_code)

        required_ckpts = [
            "saved_models_55p/DuDoTrans_90/DuDoTrans_AAPM_LA_90deg_view64/epoch=28-val_psnr=24.2597.ckpt",
            "saved_models_55p/DuDoTrans_120/DuDoTrans_AAPM_LA_120deg_view64/epoch=18-val_psnr=26.6571.ckpt",
            "saved_models_55p/LEARN_90_rerun/LEARN_AAPM_LA_90deg_view64/epoch=28-val_psnr=32.5138.ckpt",
            "saved_models_55p/LEARN_120/LEARN_AAPM_LA_120deg_view64/epoch=27-val_psnr=35.9203.ckpt",
            "saved_models_55p/RegFormer_90/RegFormer_AAPM_LA_90deg_view64/epoch=25-val_psnr=32.0065.ckpt",
            "saved_models_55p/RegFormer_120/RegFormer_AAPM_LA_120deg_view64/epoch=25-val_psnr=35.6023.ckpt",
            "saved_models_55p/SOLAR_DualMamba_90/solar_dualmamba_la-epoch=28-val_psnr=32.0122-val_ssim=0.9004.ckpt",
            "saved_models_55p/SOLAR_DualMamba_120/solar_dualmamba_la-epoch=17-val_psnr=34.5662-val_ssim=0.9299.ckpt",
            "saved_models_55p/SOLAR_DualMamba_v2F_90/solar_dualmamba_la-epoch=29-val_psnr=32.6964-val_ssim=0.9181.ckpt",
            "saved_models_55p/SOLAR_DualMamba_v2F_120/solar_dualmamba_la-epoch=28-val_psnr=36.2798-val_ssim=0.9517.ckpt",
        ]
        for ckpt in required_ckpts:
            self.assertIn(ckpt, c)


if __name__ == "__main__":
    unittest.main()
