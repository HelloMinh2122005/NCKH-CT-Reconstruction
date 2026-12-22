"""
Các fixture dùng chung cho bộ kiểm thử TDD của ứng dụng demo LA-CT Viewer.
"""

from contextlib import contextmanager
from pathlib import Path
import sys

import numpy as np
import pytest
import pytorch_lightning as pl
import torch
import yaml

# Bảo đảm thư mục gốc của repo luôn nằm trong sys.path khi chạy pytest trực tiếp
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


@contextmanager
def _force_cpu_for_test_fixtures():
    """
    Tạm thời ép torch.cuda.is_available() trả về False khi tạo checkpoint thử nghiệm
    nhằm bảo đảm toán tử ODL/ASTRA trong fixture luôn khởi tạo trên CPU (astra_cpu).
    """
    orig_is_available = torch.cuda.is_available
    torch.cuda.is_available = lambda: False
    try:
        yield
    finally:
        torch.cuda.is_available = orig_is_available


@pytest.fixture()
def sample_root(tmp_path: Path) -> Path:
    """
    Tạo thư mục dữ liệu mẫu giả lập cho cả hai góc 90° và 120° trong tmp_path.
    Mỗi góc gồm 2 bệnh nhân (L058 có 5 lát, L064 có 3 lát):
    - gt: (1, 256, 256) float32
    - sino: (1, 64, 512) float32
    - fbp_u: (1, 256, 256) float32
    """
    rng = np.random.default_rng(2026)
    root = tmp_path / "samples"
    patient_slices = {
        "L058": [1, 10, 25, 42, 88],
        "L064": [3, 15, 30],
    }

    for angle in (90, 120):
        for kind in ("gt", "sino", "fbp_u"):
            (root / str(angle) / kind).mkdir(parents=True, exist_ok=True)

        for pid, slice_ids in patient_slices.items():
            for s_idx in slice_ids:
                # Tên file theo quy ước DICOM/cache chuẩn AAPM để kiểm tra parse_patient_and_slice_idx
                stem = f"{pid}_FD_3_1.CT.{s_idx:08d}"
                # Tạo ảnh gốc GT trong dải [0, 1], shape (1, 256, 256)
                gt_arr = rng.uniform(0.0, 1.0, size=(1, 256, 256)).astype(np.float32)
                # Tạo sinogram góc giới hạn, shape (1, 64, 512)
                sino_arr = rng.uniform(0.0, 10.0, size=(1, 64, 512)).astype(np.float32)
                # Tạo ảnh FBP ban đầu có giá trị hơi vượt ngoài [0, 1], shape (1, 256, 256)
                fbp_arr = (gt_arr + rng.normal(0.0, 0.08, size=(1, 256, 256))).astype(np.float32)

                np.save(root / str(angle) / "gt" / f"{stem}.npy", gt_arr)
                np.save(root / str(angle) / "sino" / f"{stem}.npy", sino_arr)
                np.save(root / str(angle) / "fbp_u" / f"{stem}.npy", fbp_arr)

    return root


@pytest.fixture()
def make_tiny_learn_ckpt(tmp_path: Path):
    """
    Factory tạo checkpoint LEARN_LA nhỏ (n_iterations=2) đúng chuẩn PyTorch Lightning
    với seed cố định vào tmp_path để kiểm thử nạp mô hình ở Mức B.
    """
    from baselines.LEARN.models import LEARN_LA

    def _factory(angle: int = 90, filename: str | None = None) -> Path:
        torch.manual_seed(42)
        start_ang = float(np.deg2rad(-angle / 2.0))
        end_ang = float(np.deg2rad(angle / 2.0))
        with _force_cpu_for_test_fixtures():
            model = LEARN_LA(
                n_iterations=2,
                num_view=64,
                num_detectors=512,
                start_ang=start_ang,
                end_ang=end_ang,
                input_size=256,
            )
        ckpt_name = filename or f"tiny_learn_{angle}deg.ckpt"
        ckpt_path = tmp_path / ckpt_name
        # Lưu đúng cấu trúc checkpoint của PyTorch Lightning (state_dict, hyper_parameters, version)
        payload = {
            "state_dict": model.state_dict(),
            "hyper_parameters": dict(model.hparams),
            "pytorch-lightning_version": pl.__version__,
        }
        torch.save(payload, ckpt_path)
        return ckpt_path

    return _factory


@pytest.fixture()
def make_tiny_solar_ckpt(tmp_path: Path):
    """
    Factory tạo checkpoint SOLAR_DualMamba_LA nhỏ (n_iterations=1, cg_iters=1, untie_regularizer=True)
    đúng chuẩn PyTorch Lightning với seed cố định vào tmp_path để kiểm thử Mức B.
    """
    from baselines.SOLAR_DualMamba.models import SOLAR_DualMamba_LA

    def _factory(angle: int = 90, filename: str | None = None) -> Path:
        torch.manual_seed(42)
        start_ang = float(np.deg2rad(-angle / 2.0))
        end_ang = float(np.deg2rad(angle / 2.0))
        with _force_cpu_for_test_fixtures():
            model = SOLAR_DualMamba_LA(
                n_iterations=1,
                cg_iters=1,
                num_view=64,
                num_detectors=512,
                start_ang=start_ang,
                end_ang=end_ang,
                input_size=256,
                untie_regularizer=True,
                scan_impl="python",
            )
        ckpt_name = filename or f"tiny_solar_{angle}deg.ckpt"
        ckpt_path = tmp_path / ckpt_name
        # Lưu đúng cấu trúc checkpoint của PyTorch Lightning
        payload = {
            "state_dict": model.state_dict(),
            "hyper_parameters": dict(model.hparams),
            "pytorch-lightning_version": pl.__version__,
        }
        torch.save(payload, ckpt_path)
        return ckpt_path

    return _factory


@pytest.fixture()
def stub_registry_yaml(tmp_path: Path, sample_root: Path) -> Path:
    """
    Tạo tệp YAML registry stub (dùng StubModel cho cả LEARN và SOLAR_DualMamba)
    trỏ tới sample_root giả lập để kiểm thử giao diện Streamlit qua DEMO_REGISTRY.
    """
    cfg = {
        "samples_root": str(sample_root),
        "angles": {
            90: {
                "LEARN": {
                    "class": "demo.core.stub.StubModel",
                    "ckpt": None,
                    "stub": True,
                    "train_job": "hpc-uit:225093",
                    "test_job": None,
                    "overrides": {},
                },
                "SOLAR_DualMamba": {
                    "class": "demo.core.stub.StubModel",
                    "ckpt": None,
                    "stub": True,
                    "train_job": "hpc-uit:242359",
                    "test_job": None,
                    "overrides": {"scan_impl": "python"},
                },
            },
            120: {
                "LEARN": {
                    "class": "demo.core.stub.StubModel",
                    "ckpt": None,
                    "stub": True,
                    "train_job": "hpc-uit:126792",
                    "test_job": None,
                    "overrides": {},
                },
                "SOLAR_DualMamba": {
                    "class": "demo.core.stub.StubModel",
                    "ckpt": None,
                    "stub": True,
                    "train_job": "hpc-uit:stub120",
                    "test_job": None,
                    "overrides": {"scan_impl": "python"},
                },
            },
        },
    }
    yaml_path = tmp_path / "models_stub_test.yaml"
    yaml_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return yaml_path


@pytest.fixture()
def missing_solar_registry_yaml(tmp_path: Path, sample_root: Path) -> Path:
    """
    Tạo tệp YAML registry trong đó LEARN dùng stub còn SOLAR_DualMamba có ckpt: null
    (chưa có checkpoint) để kiểm thử T-UI3 (khóa checkbox SOLAR, hiện thông báo).
    """
    cfg = {
        "samples_root": str(sample_root),
        "angles": {
            90: {
                "LEARN": {
                    "class": "demo.core.stub.StubModel",
                    "ckpt": None,
                    "stub": True,
                    "train_job": "hpc-uit:225093",
                    "test_job": None,
                    "overrides": {},
                },
                "SOLAR_DualMamba": {
                    "class": "baselines.SOLAR_DualMamba.models.SOLAR_DualMamba_LA",
                    "ckpt": None,
                    "stub": False,
                    "train_job": None,
                    "test_job": None,
                    "overrides": {"scan_impl": "python"},
                },
            },
            120: {
                "LEARN": {
                    "class": "demo.core.stub.StubModel",
                    "ckpt": None,
                    "stub": True,
                    "train_job": "hpc-uit:126792",
                    "test_job": None,
                    "overrides": {},
                },
                "SOLAR_DualMamba": {
                    "class": "baselines.SOLAR_DualMamba.models.SOLAR_DualMamba_LA",
                    "ckpt": None,
                    "stub": False,
                    "train_job": None,
                    "test_job": None,
                    "overrides": {"scan_impl": "python"},
                },
            },
        },
    }
    yaml_path = tmp_path / "models_missing_solar.yaml"
    yaml_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return yaml_path
