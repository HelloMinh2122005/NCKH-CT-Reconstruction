#!/usr/bin/env python3
# ==============================================================================
# SINH TỆP GOLDEN CỦA SOLAR_DualMamba v1 (cấu hình tiny, seed 42)
# CHỈ chạy trên mã v1 (trước khi thêm các cờ v2). Tệp kết quả được commit để
# test_solar_v2_switches.py kiểm tra "mặc định v2 == v1" mà không cần giữ bản mã cũ.
#   python3 tests/golden/make_solar_v1_golden.py
# Gồm: state_dict khởi tạo (ablate none), đầu ra forward, loss training_step,
# và các số val_* / test_* mà validation_step / test_step ghi log, cho mọi ablate in {none,a,b,c,d}.
# [2026-11-30 V2-01b] Mặc định --from-git-ref 4817122 nạp baselines/SOLAR_DualMamba/models.py
# từ git ref trong bộ nhớ (không chạm cây làm việc), và lưu thêm inputs + state_dict cho MỌI
# ablate in {none,a,b,c,d} để kiểm thử chéo phiên bản PyTorch:
#   python3 tests/golden/make_solar_v1_golden.py --from-git-ref 4817122
# ==============================================================================

import argparse
import json
import subprocess
import sys
import types
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(TESTS_DIR))

import torch
from solar_v2_test_utils import (
    build_solar,
    capture_logs,
    stub_radon_transform,
    tiny_inputs,
    t2j,
    GOLDEN_PATH,
)


def _load_models_from_git_ref(git_ref: str):
    """Nạp baselines/SOLAR_DualMamba/models.py từ một git ref trong bộ nhớ (không chạm cây làm việc)."""
    repo_root = TESTS_DIR.parent
    src = subprocess.check_output(
        ["git", "-C", str(repo_root), "show", f"{git_ref}:baselines/SOLAR_DualMamba/models.py"],
        text=True,
        encoding="utf-8",
    )
    mod = types.ModuleType(f"_solar_models_{git_ref}")
    mod.__file__ = f"<git:{git_ref}:baselines/SOLAR_DualMamba/models.py>"
    mod.__package__ = "baselines.SOLAR_DualMamba"
    exec(compile(src, mod.__file__, "exec"), mod.__dict__)
    return mod


def _build_tiny_from_cls(model_cls, seed: int, ablate: str):
    """Dựng SOLAR_DualMamba_LA tiny từ lớp model_cls với toán tử stub."""
    torch.manual_seed(seed)
    cfg = dict(
        n_iterations=2,
        cg_iters=2,
        num_view=8,
        num_detectors=64,
        input_size=32,
        feature_dim=8,
        window_size=8,
        sino_loss_weight=0.1,
        initial_lr=1e-4,
        final_lr=1e-5,
        ablate=ablate,
    )
    orig = model_cls.radon_transform
    model_cls.radon_transform = stub_radon_transform
    try:
        return model_cls(**cfg)
    finally:
        model_cls.radon_transform = orig


def parse_args():
    p = argparse.ArgumentParser(description="Sinh tệp golden SOLAR_DualMamba v1")
    p.add_argument(
        "--from-git-ref",
        default="4817122",
        help="Git commit/ref chứa mã v1 trước khi thêm cờ v2 (mặc định: 4817122; truyền '' để dùng cây làm việc)",
    )
    return p.parse_args()


def main():
    args = parse_args()
    v1_cls = None
    if args.from_git_ref:
        v1_cls = _load_models_from_git_ref(args.from_git_ref).SOLAR_DualMamba_LA

    phantom, fbp_u, sino = tiny_inputs()  # (1,1,32,32), (1,1,32,32), (1,1,8,64)
    golden = {
        "note": "Sinh từ mã SOLAR_DualMamba v1 (trước các cờ v2), seed 42, cấu hình tiny",
        "source_git_ref": args.from_git_ref or "working_tree",
        "torch": torch.__version__,
        "inputs": {
            "phantom": t2j(phantom),
            "fbp_u": t2j(fbp_u),
            "sino": t2j(sino),
        },
    }
    for ab in ["none", "a", "b", "c", "d"]:
        model = (
            _build_tiny_from_cls(v1_cls, seed=42, ablate=ab)
            if v1_cls is not None
            else build_solar(seed=42, ablate=ab)
        )
        entry = {
            # Lưu state_dict cho mọi biến thể ablation để kiểm thử nạp trọng số độc lập RNG giữa các bản PyTorch
            "state_dict": {k: t2j(v) for k, v in model.state_dict().items()},
        }
        model.eval()
        with torch.no_grad():
            x_recon, y_hat = model(fbp_u, sino)  # (1,1,32,32), (1,1,8,64)
        entry["x_recon"] = t2j(x_recon)
        entry["y_hat"] = t2j(y_hat)

        # Loss huấn luyện (train mode) trên cùng đầu vào
        model.train()
        store = capture_logs(model)
        loss = model.training_step((phantom, fbp_u, sino), 0)
        entry["train_loss"] = t2j(loss)
        entry["train_logs"] = {k: t2j(v) for k, v in store.items()}

        # Số liệu validation (data_range = 1.0 của v1)
        model.eval()
        store = capture_logs(model)
        with torch.no_grad():
            model.validation_step((phantom, fbp_u, sino), 0)
        entry["val_logs"] = {k: t2j(v) for k, v in store.items()}

        # Số liệu test (data_range = 1.0 của v1)
        store = capture_logs(model)
        with torch.no_grad():
            model.test_step((phantom, fbp_u, sino), 0)
        entry["test_logs"] = {k: t2j(v) for k, v in store.items()}
        golden[ab] = entry

    GOLDEN_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(GOLDEN_PATH, "w", encoding="utf-8") as f:
        json.dump(golden, f)
    print("ghi golden:", GOLDEN_PATH, GOLDEN_PATH.stat().st_size, "bytes", "source:", golden["source_git_ref"])


if __name__ == "__main__":
    main()
