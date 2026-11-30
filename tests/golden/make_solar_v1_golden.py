#!/usr/bin/env python3
# ==============================================================================
# SINH TỆP GOLDEN CỦA SOLAR_DualMamba v1 (cấu hình tiny, seed 42)
# CHỈ chạy trên mã v1 (trước khi thêm các cờ v2). Tệp kết quả được commit để
# test_solar_v2_switches.py kiểm tra "mặc định v2 == v1" mà không cần giữ bản mã cũ.
#   python3 tests/golden/make_solar_v1_golden.py
# Gồm: state_dict khởi tạo (ablate none), đầu ra forward, loss training_step,
# và các số val_* / test_* mà validation_step / test_step ghi log, cho mọi ablate in {none,a,b,c,d}.
# ==============================================================================

import json
import sys
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(TESTS_DIR))

import torch
from solar_v2_test_utils import build_solar, capture_logs, tiny_inputs, t2j, GOLDEN_PATH


def main():
    golden = {
        "note": "Sinh từ mã SOLAR_DualMamba v1 (trước các cờ v2), seed 42, cấu hình tiny",
        "torch": torch.__version__,
    }
    phantom, fbp_u, sino = tiny_inputs()  # (1,1,32,32), (1,1,32,32), (1,1,8,64)
    for ab in ["none", "a", "b", "c", "d"]:
        model = build_solar(seed=42, ablate=ab)
        entry = {}
        if ab == "none":
            entry["state_dict"] = {k: t2j(v) for k, v in model.state_dict().items()}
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
    print("ghi golden:", GOLDEN_PATH, GOLDEN_PATH.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
