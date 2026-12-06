#!/usr/bin/env python3
# ==============================================================================
# CHẨN ĐOÁN TOÁN TỬ M = F∘A (FBP∘Radon) CỦA SOLAR_DualMamba: T-F3a..e, T-F2b, T-D1
# (+ kiểm tra tương đương bộ quét nhanh T-FS1/T-FS2 trên GPU)
# Spec: .lab/20261130-solar-rootcause/theory/spec-v2-diag.md (và spec-v2-fastscan.md §6)
#
# Đây KHÔNG phải thay đổi mô hình. Kết quả chốt các quyết định đã đăng ký trước:
#   --cg_iters (3 hay 4), bộ chặn độ cong, cách mô tả "đối xứng xác định dương" trong luận văn.
#
# Chạy CPU (máy trạm, KHÔNG phải login node; astra_cpu):
#   python3 tests/diag_fbp_normal_operator.py --angle_range_deg 90 --device cpu --out_json out90.json
# Chạy GPU (sbatch, astra_cuda), thêm checkpoint v1 + dữ liệu cho T-F3e / T-F2b / T-D1:
#   python3 tests/diag_fbp_normal_operator.py --angle_range_deg 90 --device cuda --ckpt_dir <saved_models_55p/SOLAR_DualMamba_90> \
#       --dicom_dir <...> --cache_dir <...> --out_json out90.json
#
# KHÔNG BAO GIỜ lấy M^T bằng autograd: chuỗi liên hợp của ODL trả về M theo cấu tạo (RC §3.3).
# Mọi tích vô hướng tính bằng float64.
# ==============================================================================

import argparse
import contextlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from unittest import mock

REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import numpy as np
import torch

# Tương thích PyTorch 2.6+ khi nạp checkpoint Lightning có tham số NumPy/Namespace
if hasattr(torch, "load"):
    _orig_torch_load = torch.load

    def _safe_torch_load(*args, **kwargs):
        kwargs["weights_only"] = False
        return _orig_torch_load(*args, **kwargs)

    torch.load = _safe_torch_load


# ------------------------------------------------------------------------------
# 1. Các phép đo cơ bản (độc lập toán tử, dùng được với toán tử stub)
# ------------------------------------------------------------------------------
def dot(a: torch.Tensor, b: torch.Tensor) -> float:
    """Tích vô hướng float64 của hai tensor cùng shape."""
    return float((a.double() * b.double()).sum())


def norm(a: torch.Tensor) -> float:
    """Chuẩn L2 (float64)."""
    return math.sqrt(dot(a, a))


def asymmetry(M, x: torch.Tensor, y: torch.Tensor) -> float:
    """
    rho(x,y) = |<Mx,y> - <x,My>| / (0.5(||Mx|| ||y|| + ||x|| ||My||)).
    rho = 0 với M đối xứng; chỉ phụ thuộc phần phản đối xứng của M.
    """
    Mx, My = M(x), M(y)  # (1, 1, H, W), (1, 1, H, W)
    num = abs(dot(Mx, y) - dot(x, My))
    den = 0.5 * (norm(Mx) * norm(y) + norm(x) * norm(My))
    return num / den if den > 0 else 0.0


def rayleigh(M, x: torch.Tensor) -> float:
    """Thương Rayleigh q(x) = <x, Mx> / <x, x>."""
    den = dot(x, x)
    return dot(x, M(x)) / den if den > 0 else 0.0


def power_iteration(M, v0: torch.Tensor, iters: int, shift_c=None):
    """
    Lặp lũy thừa: v <- Mv/||Mv|| (shift_c=None) cho lambda_max,
    hoặc v <- (c I - M) v/||.|| với c = shift_c cho lambda_min.
    Trả về (chuỗi q(v) theo từng bước, vector cuối). Chuỗi dao động là dấu hiệu M không đối xứng
    (cặp trị riêng phức).
    """
    v = v0 / norm(v0)  # (1, 1, H, W)
    series = []
    for _ in range(iters):
        Mv = M(v)
        w = Mv if shift_c is None else (shift_c * v - Mv)
        nw = norm(w)
        if nw == 0:
            break
        v = (w / nw).to(v.dtype)
        series.append(rayleigh(M, v))
    return series, v


def cg_residual_trace(H, b: torch.Tensor, x0: torch.Tensor, k_max: int = 8, break_thresh: float = 1e-6):
    """
    Chạy CG đúng như SafeCGSolver (alpha = rs/(pAp+1e-7)) nhưng KHÔNG dừng sớm, ghi lại cho k = 0..k_max:
    ||r_k||/||b||, dấu của pAp, và bước đầu tiên mà điều kiện phá vòng của mô hình (rs_new < 1e-6) sẽ kích hoạt.
    """
    x = x0.clone()  # (1, 1, H, W)
    r = b - H(x)    # (1, 1, H, W)
    p = r.clone()
    rs_old = dot(r, r)
    nb = norm(b)
    nb_safe = nb if nb > 0 else 1.0
    trace = [{"k": 0, "rel_res": math.sqrt(rs_old) / nb_safe, "pAp_sign": None}]
    first_break = None
    for k in range(1, k_max + 1):
        Ap = H(p)
        pAp = dot(p, Ap)
        alpha = rs_old / (pAp + 1e-7)
        x = x + alpha * p
        r = r - alpha * Ap
        rs_new = dot(r, r)
        if first_break is None and rs_new < break_thresh:
            first_break = k
        trace.append({
            "k": k,
            "rel_res": math.sqrt(rs_new) / nb_safe,
            "pAp_sign": 1 if pAp > 0 else (-1 if pAp < 0 else 0),
        })
        beta = rs_new / (rs_old + 1e-7)
        p = r + beta * p
        rs_old = rs_new
    return {"trace": trace, "first_break_step": first_break}


# ------------------------------------------------------------------------------
# 2. Sinh vector kiểm tra: trường trơn, dải đo (measured-band), dải khuyết (void-band)
# ------------------------------------------------------------------------------
def _freq_angle_grid(n: int):
    """Lưới tần số (kx, ky) và góc hướng phi in [0, pi) của mỗi tần số, shape (n, n)."""
    k = np.fft.fftfreq(n)
    # ODL: trục 0 của mảng ảnh là x, trục 1 là y (mảng[i, j] <-> (x_i, y_j)), nên kx biến thiên dọc trục 0
    kx, ky = np.meshgrid(k, k, indexing="ij")
    phi = np.mod(np.arctan2(ky, kx), np.pi)
    rad = np.hypot(kx, ky)
    return kx, ky, phi, rad


def smooth_field(n: int, rng: np.random.Generator, k0: float = 0.05) -> np.ndarray:
    """Trường ngẫu nhiên trơn: nhiễu trắng qua bộ lọc thông thấp Gauss trong miền tần số, (n, n) float64."""
    _, _, _, rad = _freq_angle_grid(n)
    f = np.fft.fft2(rng.standard_normal((n, n))) * np.exp(-(rad / k0) ** 2)
    return np.real(np.fft.ifft2(f))


def band_vector(n: int, rng: np.random.Generator, start_ang: float, end_ang: float, measured: bool) -> np.ndarray:
    """
    Vector chỉ chứa các tần số có hướng trong (measured=True) hoặc ngoài (measured=False) nêm đo.
    Định lý lát cắt Fourier: hình chiếu với trục detector n = (cos th, sin th) đo các tần số dọc hướng n,
    nên hướng tần số đo được là phi = th (mod pi), th in [start, end]; nêm đối xứng Hermite đối diện được gộp bởi mod pi.
    Quy ước hướng ODL: trục detector ban đầu (1, 0) quay ngược chiều kim đồng hồ góc th (kiểm chứng bằng tỉ số độ lợi A).
    """
    _, _, phi, rad = _freq_angle_grid(n)
    width = end_ang - start_ang
    rel = np.mod(phi - np.mod(start_ang, np.pi), np.pi)
    in_wedge = rel <= width if width < np.pi else np.ones_like(rel, dtype=bool)
    mask = in_wedge if measured else ~in_wedge
    mask = mask & (rad > 0)  # Loại thành phần DC
    f = np.fft.fft2(rng.standard_normal((n, n))) * mask
    return np.real(np.fft.ifft2(f))


def to_t(a: np.ndarray, device, dtype=torch.float32) -> torch.Tensor:
    """numpy (n, n) -> tensor (1, 1, n, n) trên thiết bị."""
    return torch.from_numpy(np.ascontiguousarray(a)).to(dtype=dtype).reshape(1, 1, *a.shape).to(device)


# ------------------------------------------------------------------------------
# 3. Dựng toán tử đúng như mô hình
# ------------------------------------------------------------------------------
def build_operators(angle_deg: float, device: str, num_view=64, num_detectors=512, input_size=256):
    """
    Dựng (A, F) bằng SOLAR_DualMamba_LA.radon_transform (self không được dùng), đúng cấu hình của mô hình.
    device='cpu' ép dùng astra_cpu (kể cả trên máy có GPU); device='cuda' dùng astra_cuda.
    """
    from baselines.SOLAR_DualMamba.models import SOLAR_DualMamba_LA

    s, e = -math.radians(angle_deg) / 2.0, math.radians(angle_deg) / 2.0
    ctx = mock.patch("torch.cuda.is_available", return_value=False) if device == "cpu" else contextlib.nullcontext()
    with ctx:
        A, Fb = SOLAR_DualMamba_LA.radon_transform(
            None,
            num_view=num_view,
            start_ang=s,
            end_ang=e,
            num_detectors=num_detectors,
            input_size=input_size,
        )
    return A, Fb, s, e


# ------------------------------------------------------------------------------
# 4. Bộ chẩn đoán T-F3a/b/c trên một toán tử M bất kỳ
# ------------------------------------------------------------------------------
def operator_diagnostics(
    M,
    n: int,
    device,
    s: float,
    e: float,
    A=None,
    n_pairs: int = 16,
    power_iters: int = 100,
    gt_slices=None,
    seed: int = 0,
    dtype=torch.float32,
) -> dict:
    """
    T-F3a: bất đối xứng rho trên n_pairs cặp ngẫu nhiên + cặp có cấu trúc (GT hoặc trường trơn).
    T-F3b: thương Rayleigh trên vector ngẫu nhiên, GT, dải đo, dải khuyết (kèm độ lợi ||Ax||/||x|| nếu có A).
    T-F3c: lặp lũy thừa -> lambda_max; lặp lũy thừa dịch -> lambda_min; ghi chuỗi q(v).
    """
    rng = np.random.default_rng(seed)
    out = {}

    # --- T-F3a ---
    rho_rand = []
    for _ in range(n_pairs):
        x, y = (to_t(rng.standard_normal((n, n)), device, dtype) for _ in range(2))
        rho_rand.append(asymmetry(M, x, y))
    struct_pairs = []
    smooth = [smooth_field(n, rng) for _ in range(4)]
    if gt_slices:
        struct_pairs += [(g, smooth[i % 4]) for i, g in enumerate(gt_slices[:4])]
    else:
        try:
            import odl

            space = odl.uniform_discr([-200, -200], [200, 200], [n, n], dtype="float32")
            sl = odl.phantom.shepp_logan(space, modified=True).asarray()
            struct_pairs += [(sl, smooth[i]) for i in range(4)]
        except Exception:  # noqa: BLE001 - ODL không có: dùng đĩa tròn làm cấu trúc
            yy, xx = np.mgrid[:n, :n]
            disk = (((yy - n / 2) ** 2 + (xx - n / 2) ** 2) < (n / 3) ** 2).astype(np.float64)
            struct_pairs += [(disk, smooth[i]) for i in range(4)]
    struct_pairs += [(smooth[i], smooth[(i + 1) % 4]) for i in range(4)]
    rho_struct = [asymmetry(M, to_t(a, device, dtype), to_t(b, device, dtype)) for a, b in struct_pairs]
    out["T-F3a"] = {
        "rho_random": {"n": len(rho_rand), "max": max(rho_rand), "mean": float(np.mean(rho_rand))},
        "rho_structured": {"n": len(rho_struct), "max": max(rho_struct), "mean": float(np.mean(rho_struct))},
        "rho_max": max(rho_rand + rho_struct),
    }

    # --- T-F3b ---
    vecs = {
        "random": rng.standard_normal((n, n)),
        "smooth": smooth_field(n, rng),
        "measured_band": band_vector(n, rng, s, e, measured=True),
        "void_band": band_vector(n, rng, s, e, measured=False),
    }
    if gt_slices:
        for i, g in enumerate(gt_slices[:4]):
            vecs[f"gt_{i}"] = g
    q = {}
    for name, v in vecs.items():
        xt = to_t(v, device, dtype)  # (1, 1, n, n)
        entry = {"q": rayleigh(M, xt)}
        if A is not None:
            nx = norm(xt)
            entry["forward_gain"] = norm(A(xt)) / (nx if nx > 0 else 1.0)
        q[name] = entry
    out["T-F3b"] = q

    # --- T-F3c ---
    v0 = to_t(rng.standard_normal((n, n)), device, dtype)
    s_max, _ = power_iteration(M, v0, power_iters)
    lam_max = s_max[-1]
    c = 1.1 * lam_max
    s_min, _ = power_iteration(M, v0, power_iters, shift_c=c)
    lam_min = s_min[-1]
    tail = s_max[-10:]
    out["T-F3c"] = {
        "lambda_max": lam_max,
        "lambda_min": lam_min,
        "shift_c": c,
        "lambda_min_over_lambda_max": lam_min / lam_max if lam_max != 0 else float("nan"),
        # Dao động của 10 giá trị cuối: lớn nghĩa là cặp trị riêng phức (M không đối xứng) hoặc chưa hội tụ
        "q_max_series_last10_relspread": (max(tail) - min(tail)) / abs(lam_max) if lam_max != 0 else float("nan"),
        "q_max_series": s_max[::10] + [s_max[-1]],
        "q_min_series": s_min[::10] + [s_min[-1]],
    }
    return out


def dense_small_grid(angle_deg: float, device: str, n_small: int = 64, num_view: int = 32, num_det: int = 128) -> dict:
    """
    T-F3d: dựng ma trận đặc M_s (n^2 x n^2, float64) trên lưới nhỏ 64x64, 32 view cùng cung, 128 detector, cùng hình học;
    báo ||M_s - M_s^T||_F/||M_s||_F và eigvalsh((M_s + M_s^T)/2) nhỏ nhất/lớn nhất.
    """
    A, Fb, _, _ = build_operators(angle_deg, device, num_view=num_view, num_detectors=num_det, input_size=n_small)
    N = n_small * n_small
    Ms = np.zeros((N, N), dtype=np.float64)
    dev = "cuda" if device == "cuda" else "cpu"
    with torch.no_grad():
        eye_vec = torch.zeros(1, 1, n_small, n_small, device=dev)  # (1, 1, 64, 64)
        for i in range(N):
            eye_vec.view(-1)[i] = 1.0
            Ms[:, i] = Fb(A(eye_vec)).double().cpu().numpy().reshape(-1)
            eye_vec.view(-1)[i] = 0.0
    return dense_matrix_report(Ms)


def dense_matrix_report(Ms: np.ndarray) -> dict:
    """Báo cáo bất đối xứng Frobenius tương đối và phổ phần đối xứng của một ma trận đặc."""
    fro = np.linalg.norm(Ms)
    asym = np.linalg.norm(Ms - Ms.T) / fro
    ev = np.linalg.eigvalsh(0.5 * (Ms + Ms.T))
    return {
        "n": int(Ms.shape[0]),
        "fro_asym_rel": float(asym),
        "sym_eig_min": float(ev[0]),
        "sym_eig_max": float(ev[-1]),
        "sym_eig_min_over_max": float(ev[0] / ev[-1]) if ev[-1] != 0 else float("nan"),
    }


# ------------------------------------------------------------------------------
# 5. Kiểm tra tự thân (d1, d2): bộ ước lượng phải đo đúng trên toán tử có đáp án đã biết
# ------------------------------------------------------------------------------
def run_selfchecks() -> dict:
    """
    d1: M = diag(d) (float64) -> rho < 1e-12 và lambda_min = min d (sai số tương đối 1e-3).
    d2: M = S + eps*K (K phản đối xứng) -> rho tuyến tính theo eps và khác 0 (bộ ước lượng thấy được bất đối xứng).
    """
    g = torch.Generator().manual_seed(0)
    n = 8
    N = n * n
    d = torch.rand(N, generator=g, dtype=torch.float64) + 0.5
    M1 = lambda x: (d * x.reshape(-1)).reshape(x.shape)
    rng = np.random.default_rng(0)
    rhos = [
        asymmetry(
            M1,
            to_t(rng.standard_normal((n, n)), "cpu", torch.float64),
            to_t(rng.standard_normal((n, n)), "cpu", torch.float64),
        )
        for _ in range(16)
    ]
    d1_rho = max(rhos)
    v0 = to_t(rng.standard_normal((n, n)), "cpu", torch.float64)
    smax, _ = power_iteration(M1, v0, 3000)
    smin, _ = power_iteration(M1, v0, 3000, shift_c=1.1 * smax[-1])
    d1_lmin = smin[-1]
    assert d1_rho < 1e-12, f"d1: rho={d1_rho}"
    assert abs(d1_lmin - float(d.min())) <= 1e-3 * float(d.min()), f"d1: lambda_min={d1_lmin} vs {float(d.min())}"

    B = torch.randn(N, N, generator=g, dtype=torch.float64)
    S = B @ B.T / N
    Kmat = torch.randn(N, N, generator=g, dtype=torch.float64)
    Kmat = Kmat - Kmat.T

    def make(eps):
        Mm = S + eps * Kmat
        return lambda x: (Mm @ x.reshape(-1)).reshape(x.shape)

    xs = [to_t(rng.standard_normal((n, n)), "cpu", torch.float64) for _ in range(8)]
    ys = [to_t(rng.standard_normal((n, n)), "cpu", torch.float64) for _ in range(8)]
    r0 = max(asymmetry(make(0.0), x, y) for x, y in zip(xs, ys))
    r1 = np.mean([asymmetry(make(1e-3), x, y) for x, y in zip(xs, ys)])
    r2 = np.mean([asymmetry(make(2e-3), x, y) for x, y in zip(xs, ys)])
    assert r0 < 1e-12, f"d2: eps=0 phải đối xứng, rho={r0}"
    assert r1 > 1e-8, f"d2: không phát hiện được phần phản đối xứng, rho={r1}"
    assert abs(r2 / r1 - 2.0) < 0.05, f"d2: rho phải tuyến tính theo eps, tỉ số={r2 / r1}"
    return {
        "d1_rho_max": d1_rho,
        "d1_lambda_min": d1_lmin,
        "d1_expected_min_d": float(d.min()),
        "d2_rho_eps1e-3": float(r1),
        "d2_rho_eps2e-3": float(r2),
        "d2_ratio": float(r2 / r1),
    }


# ------------------------------------------------------------------------------
# 6. Phần cần dữ liệu và checkpoint: T-F3e, T-F2b, T-D1, T-FS1, T-FS2
# ------------------------------------------------------------------------------
def _item(ds, i, device):
    """Lấy một mẫu (phantom, fbp_u, sino) từ dataset và thêm chiều batch: (1,1,H,W), (1,1,H,W), (1,1,V,D)."""
    item = ds[i]  # (phantom, fbp_u, sino) khi return_path=False; (path, phantom, fbp_u, sino) khi return_path=True
    ph, fb, sn = item[-3:]
    f = lambda t: (t.unsqueeze(0) if t.ndim == 3 else t).float().to(device)
    return f(ph), f(fb), f(sn)


def evenly_spaced(n_total: int, k: int):
    """k chỉ số cách đều trong [0, n_total)."""
    return sorted(set(int(round(x)) for x in np.linspace(0, n_total - 1, k)))


def make_datamodule(args, angle_deg, s, e):
    """Khởi tạo AAPM DataModule ở giai đoạn fit (L110 val + tập con train cho T-F2b)."""
    from data.datamodule_factory import get_datamodule

    tag = f"limited_ang_{int(angle_deg)}deg_numview_64_size_256_noise_0"
    dm = get_datamodule(
        dataset_type="aapm",
        dicom_dir=args.dicom_dir,
        cache_dir=args.cache_dir,
        setting_tag=tag,
        start_ang=s,
        end_ang=e,
        num_view=64,
        num_detectors=512,
        input_size=256,
        poisson_level=0.0,
        gaussian_level=0.0,
        use_precomputed=True,
        batch_size=1,
        num_workers=0,
        train_patients=args.train_patients,
        val_patients=["L110"],
    )
    dm.setup("fit")
    return dm


def td1_report(model) -> dict:
    """T-D1: lambda_t = softplus(raw_lambda[t]) + 1e-4, mu_t = softplus(raw_mu[t]) + 1e-4, 1/mu_t cho từng stage."""
    rows = []
    for t in range(model.n_iterations):
        lam = (torch.nn.functional.softplus(model.raw_lambda[t]) + 1e-4).detach().item()
        mu = (torch.nn.functional.softplus(model.raw_mu[t]) + 1e-4).detach().item()
        rows.append({"stage": t, "lambda": lam, "mu": mu, "inv_mu": 1.0 / mu})
    return {"stages": rows}


@torch.no_grad()
def tf3e_report(model, dm, lam_max: float, device, n_slices: int = 8, k_max: int = 8) -> dict:
    """
    T-F3e: trên n_slices lát val L110, tại stage t = 0 và t = K-1: dựng b_t đúng như models.py (ŷ từ nhánh sinogram,
    x_t từ lượt forward), chạy CG k = 1..k_max từ x_init = x_t, ghi ||r_k||/||b||, dấu pAp, bước phá vòng.
    Kèm s_hat = q(x_gt)/lambda_max trên các lát GT.
    """
    model.eval()
    ds = dm.val_dataset
    idxs = evenly_spaced(len(ds), n_slices)
    K = model.n_iterations
    res = {"stages": {}, "slice_indices": idxs}
    M = lambda x: model.backward_module(model.forward_module(x))
    s_hats = []
    per_stage = {0: [], K - 1: []}
    for i in idxs:
        ph, fb, sn = _item(ds, i, device)  # (1,1,256,256), (1,1,256,256), (1,1,64,512)
        s_hats.append(rayleigh(M, ph) / lam_max)
        sino_restored = model.sino_restoration(sn) if model.ablate != "a" else sn
        bp = model.backward_module(sino_restored)
        x_t = fb.clone()
        for t in range(K):
            lam = torch.nn.functional.softplus(model.raw_lambda[t]) + 1e-4
            mu = torch.nn.functional.softplus(model.raw_mu[t]) + 1e-4
            grad_r = model._regularizer(t)(x_t)
            b_t = lam * bp + mu * x_t - grad_r
            if t in per_stage:
                H = lambda p, lam=lam, mu=mu: lam * M(p) + mu * p
                tr = cg_residual_trace(H, b_t, x_t, k_max=k_max)
                tr["lambda_t"], tr["mu_t"] = float(lam), float(mu)
                per_stage[t].append(tr)
            x_t = model.cg_solver(
                x_init=x_t,
                b_t=b_t,
                lambda_t=lam,
                mu_t=mu,
                forward_op=model.forward_module,
                backward_op=model.backward_module,
            )
    for t, trs in per_stage.items():
        rel = np.array([[r["rel_res"] for r in tr["trace"]] for tr in trs])  # (slices, k_max+1)
        res["stages"][str(t)] = {
            "rel_res_mean_by_k": rel.mean(0).tolist(),
            "rel_res_max_by_k": rel.max(0).tolist(),
            "rel_res_k3_max": float(rel[:, 3].max()),
            "pAp_negative_events": int(sum(1 for tr in trs for r in tr["trace"] if r["pAp_sign"] == -1)),
            "first_break_step_per_slice": [tr["first_break_step"] for tr in trs],
            "mu_t": trs[0]["mu_t"],
            "lambda_t": trs[0]["lambda_t"],
        }
    res["s_hat_q_gt_over_lambda_max"] = {
        "mean": float(np.mean(s_hats)),
        "min": float(np.min(s_hats)),
        "max": float(np.max(s_hats)),
    }
    res["gate_cg3_ok"] = bool(all(v["rel_res_k3_max"] <= 1e-2 for v in res["stages"].values()))
    return res


@torch.no_grad()
def tf2b_report(A, dm, device, n_train: int = 32, n_val: int = 8) -> dict:
    """
    T-F2b: eps = ||y - A(x_gt)|| / ||A(x_gt)|| trên n_train lát train và n_val lát val;
    kèm max|y| và mean|y| (thang đo sinogram, D4).
    """
    out = {}
    for name, ds, k in (("train", dm.train_dataset, n_train), ("val", dm.val_dataset, n_val)):
        eps, ymax, ymean = [], [], []
        for i in evenly_spaced(len(ds), k):
            ph, _, sn = _item(ds, i, device)  # (1,1,256,256), (1,1,64,512)
            ys = A(ph)                        # (1,1,64,512)
            den_ys = norm(ys)
            eps.append(norm(sn - ys) / (den_ys if den_ys > 0 else 1.0))
            ymax.append(float(sn.abs().max()))
            ymean.append(float(sn.abs().mean()))
        out[name] = {
            "n": len(eps),
            "eps_mean": float(np.mean(eps)),
            "eps_max": float(np.max(eps)),
            "eps_min": float(np.min(eps)),
            "eps_squared_mean": float(np.mean(np.square(eps))),
            "max_abs_y": float(np.max(ymax)),
            "mean_abs_y": float(np.mean(ymean)),
        }
    return out


@torch.no_grad()
def tfs1_report(device) -> dict:
    """T-FS1 (GPU): so nhân CUDA selective_scan với vòng lặp Python ở mức khối: B_eff=64, V=64, d_inner=96, d_state=16."""
    from baselines.SOLAR_DualMamba.models import AngularSinogramMambaBlock

    torch.manual_seed(0)
    py = AngularSinogramMambaBlock(in_channels=48).to(device)
    cu = AngularSinogramMambaBlock(in_channels=48, scan_impl="cuda").to(device)
    cu.load_state_dict(py.state_dict())
    x_seq = torch.randn(64, 64, 96, device=device)  # (B_eff=64, V=64, d_inner=96)
    a = lambda b: (b.conv1d_fwd, b.x_proj_fwd, b.dt_proj_fwd, b.A_log_fwd, b.D_fwd)
    with torch.enable_grad():
        xa = x_seq.clone().requires_grad_(True)
        xb = x_seq.clone().requires_grad_(True)
        ya, yb = py._ssm_scan(xa, *a(py)), cu._ssm_scan(xb, *a(cu))
        ya.square().sum().backward()
        yb.square().sum().backward()
    rel_fwd = float((ya - yb).abs().max() / ya.abs().max())
    grad_err = {"x": float((xa.grad - xb.grad).abs().max() / xa.grad.abs().max())}
    grad_allclose = bool(torch.allclose(xb.grad, xa.grad, rtol=1e-3, atol=1e-5))
    for (n1, p1), (_, p2) in zip(py.named_parameters(), cu.named_parameters()):
        if p1.grad is not None and p1.grad.abs().max() > 0:
            grad_err[n1] = float((p1.grad - p2.grad).abs().max() / p1.grad.abs().max())
            if not torch.allclose(p2.grad, p1.grad, rtol=1e-3, atol=1e-5):
                grad_allclose = False
    return {
        "fwd_max_rel": rel_fwd,
        "grad_max_rel": max(grad_err.values()),
        "grad_rel_by_param": grad_err,
        "pass_fwd_1e-4": rel_fwd <= 1e-4,
        "pass_grad_allclose": grad_allclose,
    }


@torch.no_grad()
def tfs2_report(ckpt_path: str, dm, args, s, e, device, n_slices: int = 4) -> dict:
    """T-FS2 (GPU): nạp cùng checkpoint v1 hai lần (python, cuda), chạy n_slices lát val: sai số tương đối và chênh PSNR."""
    from baselines.SOLAR_DualMamba.models import SOLAR_DualMamba_LA
    from baselines.eval_utils import compute_slice_metrics

    kw = dict(num_view=64, num_detectors=512, start_ang=s, end_ang=e, input_size=256)
    m_py = SOLAR_DualMamba_LA.load_from_checkpoint(ckpt_path, scan_impl="python", **kw).to(device).eval()
    m_cu = SOLAR_DualMamba_LA.load_from_checkpoint(ckpt_path, scan_impl="cuda", **kw).to(device).eval()
    rows = []
    for i in evenly_spaced(len(dm.val_dataset), n_slices):
        ph, fb, sn = _item(dm.val_dataset, i, device)
        xp, _ = m_py(fb, sn)
        xc, _ = m_cu(fb, sn)
        rel = norm(xc - xp) / norm(xp)
        dpsnr = abs(compute_slice_metrics(xc, ph)[0] - compute_slice_metrics(xp, ph)[0])
        rows.append({"slice": i, "rel_l2": rel, "abs_dpsnr_db": dpsnr})
    return {
        "rows": rows,
        "rel_l2_max": max(r["rel_l2"] for r in rows),
        "dpsnr_max": max(r["abs_dpsnr_db"] for r in rows),
        "pass": bool(max(r["rel_l2"] for r in rows) <= 1e-4 and max(r["abs_dpsnr_db"] for r in rows) <= 1e-3),
    }


# ------------------------------------------------------------------------------
# 7. Chương trình chính
# ------------------------------------------------------------------------------
def check_finite(obj, path="") -> list:
    """d3: trả về danh sách đường dẫn tới mọi số không hữu hạn trong cấu trúc kết quả (None được bỏ qua)."""
    bad = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            bad += check_finite(v, f"{path}/{k}")
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            bad += check_finite(v, f"{path}[{i}]")
    elif isinstance(obj, (float, np.floating)):
        if not math.isfinite(float(obj)):
            bad.append(path)
    return bad


def env_info(device: str) -> dict:
    """d3: phiên bản ODL/ASTRA/torch, thiết bị và git commit để truy vết."""
    info = {"device": device, "torch": torch.__version__, "python": sys.version.split()[0]}
    try:
        import odl

        info["odl"] = odl.__version__
    except Exception as ex:  # noqa: BLE001
        info["odl"] = f"unavailable: {ex}"
    try:
        import astra

        info["astra"] = astra.__version__
    except Exception as ex:  # noqa: BLE001
        info["astra"] = f"unavailable: {ex}"
    try:
        info["git_commit"] = (
            subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=REPO_ROOT)
            .stdout.strip()
            or "<unknown>"
        )
    except Exception:  # noqa: BLE001
        info["git_commit"] = "<unknown>"
    info["slurm_job_id"] = os.environ.get("SLURM_JOB_ID", "local")
    if torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name(0)
    return info


def parse_args(argv=None):
    """Phân tích tham số dòng lệnh cho chẩn đoán toán tử M = F∘A."""
    p = argparse.ArgumentParser(description="Chẩn đoán toán tử M = F∘A của SOLAR_DualMamba (T-F3, T-F2b, T-D1)")
    p.add_argument("--angle_range_deg", type=float, default=90.0, help="Cung quét (chạy 90 và 120)")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu", help="cpu = astra_cpu, cuda = astra_cuda")
    p.add_argument("--ckpt_dir", type=str, default=None, help="Thư mục checkpoint v1 (T-F3e, T-D1, T-FS2; cần dữ liệu)")
    p.add_argument("--n_pairs", type=int, default=16, help="Số cặp ngẫu nhiên cho T-F3a")
    p.add_argument("--power_iters", type=int, default=100, help="Số bước lặp lũy thừa cho T-F3c")
    p.add_argument(
        "--small_grid",
        type=lambda x: str(x).lower() in ("true", "1", "yes"),
        nargs="?",
        const=True,
        default=None,
        help="Chạy T-F3d (lưới nhỏ 64x64); mặc định: bật trên CPU, tắt trên GPU",
    )
    p.add_argument("--out_json", type=str, required=True, help="Tệp JSON kết quả")
    p.add_argument("--dicom_dir", type=str, default=None, help="Thư mục DICOM AAPM (cho T-F3e/T-F2b)")
    p.add_argument("--cache_dir", type=str, default=None, help="Thư mục cache .npy (cho T-F3e/T-F2b)")
    p.add_argument(
        "--train_patients",
        nargs="+",
        default=["L004", "L006", "L012", "L014"],
        help="Bệnh nhân train lấy 32 lát cho T-F2b (tập con của 55 BN train)",
    )
    p.add_argument("--n_val_slices", type=int, default=8, help="Số lát val cho T-F3e/T-F2b")
    p.add_argument(
        "--fastscan_check",
        type=lambda x: str(x).lower() in ("true", "1", "yes"),
        nargs="?",
        const=True,
        default=False,
        help="Chạy T-FS1/T-FS2 (cần GPU + mamba_ssm)",
    )
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    t_start = time.time()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda nhưng CUDA không khả dụng (NO fallback)")
    do_small = args.small_grid if args.small_grid is not None else (args.device == "cpu")
    result = {"args": vars(args), "env": env_info(args.device)}
    dev = "cuda" if args.device == "cuda" else "cpu"

    print("[DIAG] self-checks d1/d2 ...")
    result["selfchecks"] = run_selfchecks()

    print(f"[DIAG] dựng toán tử, cung {args.angle_range_deg}° ({args.device}) ...")
    A, Fb, s, e = build_operators(args.angle_range_deg, args.device)
    M = lambda x: Fb(A(x))

    have_data = args.cache_dir is not None and args.dicom_dir is not None
    dm = make_datamodule(args, args.angle_range_deg, s, e) if have_data else None
    gt = None
    if dm is not None:
        gt = [
            dm.val_dataset[i][-3].squeeze().numpy().astype(np.float64)
            for i in evenly_spaced(len(dm.val_dataset), 4)
        ]

    with torch.no_grad():
        print("[DIAG] T-F3a/b/c ...")
        result["operator"] = operator_diagnostics(
            M,
            256,
            dev,
            s,
            e,
            A=A,
            n_pairs=args.n_pairs,
            power_iters=args.power_iters,
            gt_slices=gt,
            seed=args.seed,
        )
    lam_max = result["operator"]["T-F3c"]["lambda_max"]

    if do_small:
        print("[DIAG] T-F3d (lưới 64x64 đặc) ...")
        result["T-F3d"] = dense_small_grid(args.angle_range_deg, args.device)

    if have_data:
        print("[DIAG] T-F2b ...")
        result["T-F2b"] = tf2b_report(A, dm, dev, n_val=args.n_val_slices)

    if args.ckpt_dir:
        from baselines.SOLAR_DualMamba.models import SOLAR_DualMamba_LA
        from baselines.eval_utils import find_best_val_checkpoint

        ckpt = find_best_val_checkpoint(args.ckpt_dir)
        result["ckpt"] = ckpt
        model = (
            SOLAR_DualMamba_LA.load_from_checkpoint(
                ckpt,
                num_view=64,
                num_detectors=512,
                start_ang=s,
                end_ang=e,
                input_size=256,
            )
            .to(dev)
            .eval()
        )
        print("[DIAG] T-D1 ...")
        result["T-D1"] = td1_report(model)
        if have_data:
            print("[DIAG] T-F3e ...")
            result["T-F3e"] = tf3e_report(model, dm, lam_max, dev, n_slices=args.n_val_slices)
        if args.fastscan_check and have_data:
            print("[DIAG] T-FS2 ...")
            result["T-FS2"] = tfs2_report(ckpt, dm, args, s, e, dev)

    if args.fastscan_check:
        print("[DIAG] T-FS1 ...")
        result["T-FS1"] = tfs1_report(dev)

    bad = check_finite(result)
    result["d3_all_finite"] = not bad
    result["d3_nonfinite_paths"] = bad
    result["elapsed_s"] = time.time() - t_start
    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, default=float)
    print(f"[DIAG] đã ghi {args.out_json} ({result['elapsed_s']:.1f}s)")
    print(json.dumps({k: result[k] for k in ("operator",) if k in result}, indent=1, default=float)[:6000])
    if bad:
        raise RuntimeError(f"d3: có số không hữu hạn trong kết quả: {bad}")


if __name__ == "__main__":
    main()
