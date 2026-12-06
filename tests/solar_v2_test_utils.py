#!/usr/bin/env python3
# ==============================================================================
# TIỆN ÍCH DÙNG CHUNG CHO BỘ KIỂM THỬ SOLAR_DualMamba v2
# (run 20261130-solar-rootcause; spec-v2-{untie,fastscan,sinotarget,hygiene,diag}.md)
# - Toán tử thay thế (stub) để chạy thuần CPU khi không có ODL/ASTRA
# - Hàm dựng mô hình tiny (B=1, 32x32, 8 view x 64 detector, feature_dim=8, K=2)
# - Tuần tự hóa tensor sang JSON (base64) cho tệp golden của v1
# ==============================================================================

import base64
import json
import sys
from pathlib import Path

REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import numpy as np

try:
    import torch
    import torch.nn as nn
    HAS_TORCH = True
except ImportError:
    torch = None
    nn = None
    HAS_TORCH = False

GOLDEN_PATH = Path(__file__).resolve().parent / "golden" / "solar_v1_tiny_golden.json"


class LinearStubOperator(nn.Module if HAS_TORCH else object):
    """Toán tử tuyến tính thay thế Radon A và FBP F khi không có thư viện ODL / ASTRA."""

    def __init__(self, out_shape):
        if HAS_TORCH:
            super().__init__()
            # Gộp trung bình thích nghi: (B, 1, H_in, W_in) -> (B, 1, H_out, W_out)
            self.pool = nn.AdaptiveAvgPool2d(out_shape)

    def forward(self, x):
        # Ánh xạ tensor (B, 1, H_in, W_in) -> (B, 1, H_out, W_out)
        return self.pool(x)


def stub_radon_transform(self_model, num_view=8, start_ang=0, end_ang=0, num_detectors=64, input_size=32):
    """Thay thế SOLAR_DualMamba_LA.radon_transform: A: (B,1,N,N) -> (B,1,V,D); F: (B,1,V,D) -> (B,1,N,N)."""
    stub_a = LinearStubOperator((num_view, num_detectors))  # (B, 1, N, N) -> (B, 1, V, D)
    stub_f = LinearStubOperator((input_size, input_size))  # (B, 1, V, D) -> (B, 1, N, N)
    return stub_a, stub_f


def build_solar(seed=42, tiny=True, **kwargs):
    """
    Dựng SOLAR_DualMamba_LA với toán tử stub.
    tiny=True: n_iterations=2, cg_iters=2, 8 view, 64 detector, 32x32, feature_dim=8 (spec-1 §6).
    tiny=False: kích thước thật (feature_dim=48, 64 view, 512 detector, 256x256) nhưng vẫn dùng toán tử stub.
    Mọi kwargs ghi đè lên cấu hình mặc định (dùng để bật các cờ v2).
    """
    from baselines.SOLAR_DualMamba.models import SOLAR_DualMamba_LA

    torch.manual_seed(seed)
    if tiny:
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
        )
    else:
        cfg = dict(
            n_iterations=8,
            cg_iters=4,
            num_view=64,
            num_detectors=512,
            input_size=256,
            feature_dim=48,
            window_size=8,
            sino_loss_weight=0.1,
            initial_lr=1e-4,
            final_lr=1e-5,
        )
    cfg.update(kwargs)

    orig = SOLAR_DualMamba_LA.radon_transform
    SOLAR_DualMamba_LA.radon_transform = stub_radon_transform
    try:
        model = SOLAR_DualMamba_LA(**cfg)
    finally:
        SOLAR_DualMamba_LA.radon_transform = orig
    return model


def tiny_inputs(seed=123):
    """Đầu vào cố định (phantom, fbp_u, sino) cho cấu hình tiny: (1,1,32,32), (1,1,32,32), (1,1,8,64)."""
    g = torch.Generator().manual_seed(seed)
    phantom = torch.rand(1, 1, 32, 32, generator=g)  # Ảnh gốc tham chiếu: (1, 1, 32, 32)
    fbp_u = torch.rand(1, 1, 32, 32, generator=g)    # Ảnh FBP khởi tạo: (1, 1, 32, 32)
    sino = torch.rand(1, 1, 8, 64, generator=g)      # Sinogram đo đạc: (1, 1, 8, 64)
    return phantom, fbp_u, sino


def capture_logs(model):
    """Thay model.log bằng bộ ghi để thu các giá trị self.log(...) khi chưa gắn Trainer."""
    store = {}

    def _log(name, value, *args, **kwargs):
        store[name] = value.detach().clone() if torch.is_tensor(value) else value

    model.log = _log
    return store


def t2j(t):
    """Tensor -> dict JSON (float32 little-endian, base64)."""
    a = t.detach().cpu().contiguous().numpy().astype("<f4")
    return {"shape": list(a.shape), "b64": base64.b64encode(a.tobytes()).decode("ascii")}


def j2t(d):
    """dict JSON -> tensor float32."""
    a = np.frombuffer(base64.b64decode(d["b64"]), dtype="<f4").reshape(d["shape"]).copy()
    return torch.from_numpy(a)


def load_golden():
    """Nạp tệp golden của v1 để đối chiếu tính tương đương mặc định."""
    with open(GOLDEN_PATH, "r", encoding="utf-8") as f:
        return json.load(f)
