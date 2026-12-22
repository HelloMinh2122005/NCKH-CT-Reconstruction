"""
Kiểm thử môi trường S0 (T-ENV0, T-ENV1, T-ENV2) cho ứng dụng demo LA-CT Viewer.
"""

import importlib
import importlib.metadata
import importlib.util
from pathlib import Path
import sys


REPO_ROOT = Path(__file__).resolve().parents[2]
DEMO_DIR = REPO_ROOT / "demo"
REQUIREMENTS_PATH = DEMO_DIR / "requirements-demo.txt"


def _parse_pinned_requirements(req_path: Path) -> dict[str, str]:
    """
    Đọc các dòng dạng 'package==version' từ requirements-demo.txt,
    bỏ qua dòng trống, chú thích (#) và tùy chọn pip (--...).
    """
    pinned: dict[str, str] = {}
    for raw_line in req_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or line.startswith("--"):
            continue
        if "==" not in line:
            continue
        pkg, ver = line.split("==", 1)
        pinned[pkg.strip()] = ver.strip()
    return pinned


def test_t_env0_running_inside_demo_venv():
    """
    T-ENV0: Khẳng định Python đang chạy thuộc về demo/.venv (không dùng conda hay Python hệ thống).
    """
    expected_prefix = (DEMO_DIR / ".venv").resolve()
    actual_prefix = Path(sys.prefix).resolve()
    assert actual_prefix == expected_prefix, (
        f"Pytest phải chạy trong '{expected_prefix}', nhưng sys.prefix thực tế là '{actual_prefix}'."
    )


def test_t_env1_required_imports_and_pinned_versions():
    """
    T-ENV1: Kiểm tra import các thư viện cốt lõi và đối chiếu phiên bản khớp với requirements-demo.txt.
    """
    assert REQUIREMENTS_PATH.is_file(), f"Thiếu tệp {REQUIREMENTS_PATH}"
    pinned = _parse_pinned_requirements(REQUIREMENTS_PATH)
    assert len(pinned) > 0, "requirements-demo.txt không chứa gói nào được ghim bằng '=='"

    # Kiểm tra import các module bắt buộc theo TEST_PLAN.md
    for mod_name in ("torch", "pytorch_lightning", "torchmetrics", "odl", "astra", "streamlit"):
        importlib.import_module(mod_name)

    # Đối chiếu phiên bản thực tế của mọi gói đã ghim trong requirements-demo.txt
    mismatches = []
    for pkg_name, expected_ver in pinned.items():
        actual_ver = importlib.metadata.version(pkg_name)
        if actual_ver != expected_ver:
            mismatches.append(f"{pkg_name}: thực tế={actual_ver}, yêu cầu={expected_ver}")

    assert not mismatches, "Phiên bản gói không khớp requirements-demo.txt:\n" + "\n".join(mismatches)


def test_t_env2_import_baseline_models_without_mamba_ssm():
    """
    T-ENV2: Bảo đảm import được LEARN_LA và SOLAR_DualMamba_LA trên laptop khi KHÔNG cài mamba_ssm.
    """
    assert importlib.util.find_spec("mamba_ssm") is None, (
        "Môi trường demo không được cài mamba-ssm theo thiết kế S0"
    )

    learn_mod = importlib.import_module("baselines.LEARN.models")
    solar_mod = importlib.import_module("baselines.SOLAR_DualMamba.models")

    assert hasattr(learn_mod, "LEARN_LA")
    assert hasattr(solar_mod, "SOLAR_DualMamba_LA")
    # Khi không có mamba_ssm, selective_scan_fn phải là None để SOLAR dùng scan_impl='python'
    assert getattr(solar_mod, "selective_scan_fn", "MISSING") is None
