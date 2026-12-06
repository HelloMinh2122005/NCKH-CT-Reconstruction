"""
================================================================================
KIẾN TRÚC MÔ HÌNH: SOLAR_DualMamba (LIMITED-ANGLE CT RECONSTRUCTION)
Second-Order Dual-Domain Newton-CG Unrolling with Angular Sinogram Bi-Mamba
and Image-Domain Swin-Window Regularizer.

Dự án: Nghiên cứu Tái tạo Ảnh Cắt lớp CT Góc Giới hạn (Limited-Angle CT Reconstruction)
Tác giả: MinhPD — Nhóm Nghiên cứu Tái tạo Ảnh Y tế (VNU-HCM UIT)
================================================================================
"""

from typing import Optional, Tuple
import os
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import pytorch_lightning as pl
import odl
from odl.contrib import torch as odl_torch
from torchmetrics.functional.image import (
    peak_signal_noise_ratio,
    structural_similarity_index_measure,
)

# Nhập selective scan từ mamba_ssm nếu có
try:
    from mamba_ssm.ops.selective_scan_interface import selective_scan_fn
except ImportError:
    selective_scan_fn = None


# =============================================================================
# 1. KHỐI ANGULAR SINOGRAM BI-MAMBA (MIỀN CHIẾU SINOGRAM DOMAIN)
# =============================================================================
class AngularSinogramMambaBlock(nn.Module):
    """
    Khối Mô Hình Không Gian Trạng Thái Hai Chiều Dọc Theo Trục Góc Chiếu (Angular Bi-Mamba).
    
    Nguyên lý Vật lý & Toán học:
    Trong bài toán Limited-Angle CT, khi chùm tia X quay quanh cơ thể, mỗi điểm giải phẫu
    tạo ra một đường cong hình sin (sinusoidal trajectory) mượt mà liên tục dọc theo trục góc theta.
    Góc quét bị giới hạn tạo ra một dải trống khuyết (Missing Stripe) trên sinogram.
    
    Khối Angular Bi-Mamba quét hai chiều (Forward: -60° -> +60°, Backward: +60° -> -60°)
    dọc theo trục góc chiếu V = 64 để nắm bắt quy luật biến thiên liên tục của các đường sin,
    ngoại suy và chữa lành các góc chiếu bị khuyết với độ phức tạp tuyến tính O(V).
    """
    def __init__(
        self,
        in_channels: int = 48,
        num_detectors: int = 512,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        scan_impl: str = "python",
    ):
        super().__init__()
        # [v2 fastscan] Cờ chọn bộ quét: 'python' (vòng lặp v1, mặc định) hoặc 'cuda' (nhân selective_scan_fn)
        if scan_impl not in ("python", "cuda"):
            raise ValueError(f"scan_impl phải là 'python' hoặc 'cuda', nhận được: {scan_impl!r}")
        self.scan_impl = scan_impl  # Chuỗi cờ; không thêm tham số học nên checkpoint v1 nạp được với cả hai giá trị
        self.in_channels = in_channels
        self.num_detectors = num_detectors
        self.d_state = d_state
        self.d_inner = in_channels * expand  # Kênh mở rộng nội bộ

        # Tầng tích chập 1D theo chiều detector để tổng hợp tương quan giữa các kênh cảm biến lân cận
        self.detector_conv = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=(1, 3), padding=(0, 1), bias=False),
            nn.GroupNorm(num_groups=4, num_channels=in_channels),
            nn.SiLU(),
        )

        # Chiếu vào không gian trạng thái (State Space Projections)
        self.in_proj = nn.Linear(in_channels, self.d_inner * 2, bias=False)

        # Tích chập 1D cục bộ theo chiều góc chiếu (Angular 1D Conv)
        self.conv1d_fwd = nn.Conv1d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            kernel_size=d_conv,
            bias=True,
            padding=d_conv - 1,
            groups=self.d_inner,
        )
        self.conv1d_bwd = nn.Conv1d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            kernel_size=d_conv,
            bias=True,
            padding=d_conv - 1,
            groups=self.d_inner,
        )

        # Tham số hóa thời gian delta, ma trận B và C cho chiều quét xuôi (Forward)
        self.x_proj_fwd = nn.Linear(self.d_inner, self.d_inner + d_state * 2, bias=False)
        self.dt_proj_fwd = nn.Linear(self.d_inner, self.d_inner, bias=True)

        # Tham số hóa thời gian delta, ma trận B và C cho chiều quét ngược (Backward)
        self.x_proj_bwd = nn.Linear(self.d_inner, self.d_inner + d_state * 2, bias=False)
        self.dt_proj_bwd = nn.Linear(self.d_inner, self.d_inner, bias=True)

        # Ma trận chuyển trạng thái liên tục A (Log Parameterization)
        A_fwd = torch.arange(1, d_state + 1, dtype=torch.float32).repeat(self.d_inner, 1)
        self.A_log_fwd = nn.Parameter(torch.log(A_fwd))
        A_bwd = torch.arange(1, d_state + 1, dtype=torch.float32).repeat(self.d_inner, 1)
        self.A_log_bwd = nn.Parameter(torch.log(A_bwd))

        # Tham số đường truyền tắt D (Skip Connection parameter)
        self.D_fwd = nn.Parameter(torch.ones(self.d_inner))
        self.D_bwd = nn.Parameter(torch.ones(self.d_inner))

        # Tầng chiếu đầu ra kết hợp hai chiều
        self.out_proj = nn.Linear(self.d_inner, in_channels, bias=False)
        self.norm = nn.LayerNorm(in_channels)

    def _ssm_scan(
        self,
        x_seq: torch.Tensor,
        conv1d_layer: nn.Conv1d,
        x_proj_layer: nn.Linear,
        dt_proj_layer: nn.Linear,
        A_log: torch.Tensor,
        D_param: torch.Tensor,
    ) -> torch.Tensor:
        """
        Thực thi thuật toán quét chọn lọc (Selective Scan) dọc theo trục góc chiếu V.
        x_seq: (B_eff, V, d_inner)
        """
        B_eff, V, D_in = x_seq.shape
        # Tích chập 1D dọc trục góc chiếu: (B_eff, d_inner, V)
        x_conv = conv1d_layer(x_seq.transpose(1, 2))[:, :, :V]
        x_act = F.silu(x_conv).transpose(1, 2)  # (B_eff, V, d_inner)

        # Chiếu ra tham số delta, B, C
        ssm_params = x_proj_layer(x_act)  # (B_eff, V, d_inner + 2*d_state)
        delta_raw, B_mat, C_mat = torch.split(
            ssm_params, [self.d_inner, self.d_state, self.d_state], dim=-1
        )
        delta = F.softplus(dt_proj_layer(delta_raw))  # (B_eff, V, d_inner)

        A = -torch.exp(A_log)  # (d_inner, d_state)

        if self.scan_impl == "cuda":
            # [v2 fastscan] Nhánh nhân CUDA selective scan (mamba_ssm): cùng công thức truy hồi với vòng lặp Python
            if selective_scan_fn is None:
                # Dừng ngay, tuyệt đối không fallback âm thầm về vòng lặp Python (NO fallback)
                raise RuntimeError("scan_impl='cuda' nhưng mamba_ssm.selective_scan_fn không khả dụng")
            # Nhân CUDA yêu cầu bố cục (batch, kênh, độ dài chuỗi) và bộ nhớ liên tục (contiguous)
            u_k = x_act.transpose(1, 2).contiguous()        # (B_eff, d_inner, V)
            dt_k = delta.transpose(1, 2).contiguous()       # (B_eff, d_inner, V)
            B_k = B_mat.transpose(1, 2).contiguous()        # (B_eff, d_state, V)
            C_k = C_mat.transpose(1, 2).contiguous()        # (B_eff, d_state, V)
            # delta đã qua softplus và cổng SiLU áp dụng bên ngoài => delta_softplus=False, z=None, delta_bias=None
            y_k = selective_scan_fn(
                u_k, dt_k, A.contiguous(), B_k, C_k,
                D=D_param.float(), z=None, delta_bias=None, delta_softplus=False,
            )                                               # (B_eff, d_inner, V)
            return y_k.transpose(1, 2)                      # (B_eff, V, d_inner)

        # Quét trạng thái tuần tự dọc theo V (Vectorized Scan)
        # Khởi tạo trạng thái ẩn h: (B_eff, d_inner, d_state)
        h = torch.zeros(B_eff, self.d_inner, self.d_state, device=x_seq.device, dtype=x_seq.dtype)
        y_list = []

        for t in range(V):
            u_t = x_act[:, t, :].unsqueeze(-1)  # (B_eff, d_inner, 1)
            delta_t = delta[:, t, :].unsqueeze(-1)  # (B_eff, d_inner, 1)
            B_t = B_mat[:, t, :].unsqueeze(1)  # (B_eff, 1, d_state)
            C_t = C_mat[:, t, :].unsqueeze(-1)  # (B_eff, d_state, 1)

            # Rời rạc hóa hệ phương trình trạng thái qua xấp xỉ Euler/ZOH:
            # A_bar = exp(delta_t * A)
            A_bar = torch.exp(delta_t * A.unsqueeze(0))  # (B_eff, d_inner, d_state)
            B_bar = delta_t * B_t  # (B_eff, d_inner, d_state)

            # Cập nhật trạng thái ẩn: h_t = A_bar * h_{t-1} + B_bar * u_t
            h = A_bar * h + B_bar * u_t
            # Đầu ra quan sát: y_t = h_t @ C_t + D * u_t
            y_t = torch.matmul(h, C_t).squeeze(-1) + D_param * x_act[:, t, :]
            y_list.append(y_t)

        y_out = torch.stack(y_list, dim=1)  # (B_eff, V, d_inner)
        return y_out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Đầu vào: x có shape (B, C=48, V=64, D=512)
        Đầu ra: Tensor có shape (B, C=48, V=64, D=512)
        """
        B, C, V, D = x.shape
        shortcut = x

        # Bước 1: Trích xuất đặc trưng cục bộ trên các kênh cảm biến detector
        feat = self.detector_conv(x)  # (B, C, V, D)

        # Bước 2: Chuẩn bị chuỗi cho Angular Mamba dọc theo trục góc chiếu V=64
        # Gộp chiều Batch và Detector để quét song song toàn bộ các detector:
        # permute sang (B, D, V, C) -> reshape thành (B*D, V, C)
        feat_seq = feat.permute(0, 3, 2, 1).contiguous().view(B * D, V, C)
        feat_seq = self.norm(feat_seq)

        # Chiếu lên kênh d_inner
        x_and_res = self.in_proj(feat_seq)
        x_proj, res = torch.chunk(x_and_res, 2, dim=-1)

        # Bước 3: Quét xuôi (Forward: -60° -> +60°)
        y_fwd = self._ssm_scan(
            x_proj,
            self.conv1d_fwd,
            self.x_proj_fwd,
            self.dt_proj_fwd,
            self.A_log_fwd,
            self.D_fwd,
        )

        # Bước 4: Quét ngược (Backward: +60° -> -60°)
        x_proj_rev = torch.flip(x_proj, dims=[1])
        y_bwd_rev = self._ssm_scan(
            x_proj_rev,
            self.conv1d_bwd,
            self.x_proj_bwd,
            self.dt_proj_bwd,
            self.A_log_bwd,
            self.D_bwd,
        )
        y_bwd = torch.flip(y_bwd_rev, dims=[1])

        # Hợp nhất hai chiều quét qua cổng điều chế Gated Silu
        y_bi = (y_fwd + y_bwd) * F.silu(res)
        out_seq = self.out_proj(y_bi)  # (B*D, V, C)

        # Chuyển đổi trở lại shape sinogram ban đầu: (B, C, V, D)
        out = out_seq.view(B, D, V, C).permute(0, 3, 2, 1).contiguous()
        return shortcut + out


class SinoConvBlock(nn.Module):
    """
    Khối Tích Chập Sinogram Cục Bộ (SinoConvBlock) thay thế cho Angular Bi-Mamba (Ablation c).
    
    Nguyên lý Kiến trúc & Toán học:
    Thay thế cơ chế quét toàn cục hai chiều Bi-Mamba trên trục góc V bằng mạng tích chập cục bộ
    residual 3x3 với chuẩn hóa nhóm GroupNorm (4 nhóm) và phi tuyến SiLU:
        f_{out} = f + Conv3x3_{C->C}(SiLU(GN_4(Conv3x3_{C->C}(f))))
    Đầu vào: Đặc trưng sinogram f có kích thước (B, C, V, D).
    Đầu ra: Đặc trưng sinogram f_{out} cùng kích thước (B, C, V, D).
    """
    def __init__(self, channels: int = 48, num_groups: int = 4):
        super().__init__()
        # Lớp tích chập 3x3 thứ nhất bảo toàn số kênh: (B, C, V, D) -> (B, C, V, D)
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        # Chuẩn hóa nhóm GroupNorm với 4 nhóm trên C kênh: (B, C, V, D)
        self.gn = nn.GroupNorm(num_groups=num_groups, num_channels=channels)
        # Hàm kích hoạt SiLU
        self.act = nn.SiLU()
        # Lớp tích chập 3x3 thứ hai bảo toàn số kênh: (B, C, V, D) -> (B, C, V, D)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)

    def forward(self, f: torch.Tensor) -> torch.Tensor:
        # Đường tắt phần dư shortcut: (B, C, V, D)
        residual = f
        # Tích chập qua lớp 1: (B, C, V, D)
        out = self.conv1(f)
        # Chuẩn hóa nhóm: (B, C, V, D)
        out = self.gn(out)
        # Kích hoạt phi tuyến: (B, C, V, D)
        out = self.act(out)
        # Tích chập qua lớp 2: (B, C, V, D)
        out = self.conv2(out)
        # Kết nối phần dư: (B, C, V, D)
        return residual + out


class SinogramMambaRestorationNet(nn.Module):
    """
    Mạng Khôi Phục & Ngoại Suy Sinogram (Sinogram Inpainting & Extrapolation Network).
    
    Đầu vào: Sinogram góc giới hạn thô y (B, 1, 64, 512).
    Đầu ra: Sinogram đã được chữa lành và bù đắp dải góc (B, 1, 64, 512).
    """
    def __init__(self, in_channels: int = 1, feature_dim: int = 48, num_blocks: int = 2, ablate: str = "none", scan_impl: str = "python"):
        super().__init__()
        self.shallow_conv = nn.Sequential(
            nn.Conv2d(in_channels, feature_dim, kernel_size=3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
        )
        # Nếu cấu hình ablate == 'c', thay thế Bi-Mamba bằng SinoConvBlock
        if ablate == "c":
            self.mamba_blocks = nn.ModuleList([
                SinoConvBlock(channels=feature_dim, num_groups=4)
                for _ in range(num_blocks)
            ])
        else:
            self.mamba_blocks = nn.ModuleList([
                AngularSinogramMambaBlock(in_channels=feature_dim, scan_impl=scan_impl)  # [v2] truyền cờ bộ quét
                for _ in range(num_blocks)
            ])
        self.out_conv = nn.Conv2d(feature_dim, in_channels, kernel_size=3, padding=1)

    def forward(self, sino: torch.Tensor) -> torch.Tensor:
        feat = self.shallow_conv(sino)
        for blk in self.mamba_blocks:
            feat = blk(feat)
        delta_sino = self.out_conv(feat)
        # Khôi phục phần dư: y_hat = y + delta_y
        restored_sino = sino + delta_sino
        return restored_sino


# =============================================================================
# 2. BỘ GIẢI MATRIX-FREE CONJUGATE GRADIENT TỐI ƯU HÓA BẬC 2 (SAFE CG SOLVER)
# =============================================================================
class SafeCGSolver(nn.Module):
    """
    Bộ giải Conjugate Gradient (CG) tối ưu hóa bậc 2 Matrix-Free giải hệ phương trình:
        (λ_t * A^T A + μ_t * I) x_{t+1} = b_t
    trong đó:
        b_t = λ_t * A^T(y_restored) + μ_t * x_t - ∇R_t

    Bảo đảm tính đối xứng xác định dương nghiêm ngặt (Strictly SPD) qua Softplus μ_t > 0,
    triệt tiêu hoàn toàn hiện tượng dao động Zigzag và loại bỏ 100% lỗi số học NaN.
    """
    # [2026-11-30] Ghi chú bổ sung (không thay docstring trên): toán tử Hessian thực dùng ở đây là
    # lambda*FBP(A(.)) + mu*I với FBP = Ram-Lak*sqrt(2), KHÔNG phải A^T A; tính đối xứng xác định dương chỉ đúng
    # khi cặp chiếu/ngược khớp nhau (astra_cuda không đảm bảo). "Không NaN" là quan sát thực nghiệm, không phải bảo đảm.
    # Bộ chặn độ cong (curv_guard) là biện pháp an toàn; kết quả đo T-F3 quyết định cách mô tả trong luận văn.
    def __init__(self, cg_iters: int = 4, curv_guard: bool = False, guard_eta: float = 0.5):
        super().__init__()
        self.cg_iters = cg_iters
        # [v2 hygiene] Bộ chặn độ cong: kappa = max(p^T H p, eta*mu*||p||^2) (mặc định tắt = v1)
        self.curv_guard = curv_guard
        self.guard_eta = guard_eta
        # Bộ đếm số lần bộ chặn kích hoạt / số phép kiểm tra (theo mẫu x vòng CG), tách chế độ train và eval
        self.guard_hits = 0
        self.guard_checks = 0
        self.guard_hits_eval = 0
        self.guard_checks_eval = 0

    def forward(
        self,
        x_init: torch.Tensor,
        b_t: torch.Tensor,
        lambda_t: torch.Tensor,
        mu_t: torch.Tensor,
        forward_op: nn.Module,
        backward_op: nn.Module,
    ) -> torch.Tensor:
        x = x_init.clone()

        def hessian_matvec(p_vec: torch.Tensor) -> torch.Tensor:
            return lambda_t * backward_op(forward_op(p_vec)) + mu_t * p_vec

        r = b_t - hessian_matvec(x)
        p = r.clone()
        rs_old = torch.sum(r * r, dim=(1, 2, 3), keepdim=True)

        for _ in range(self.cg_iters):
            Ap = hessian_matvec(p)
            pAp = torch.sum(p * Ap, dim=(1, 2, 3), keepdim=True)
            if self.curv_guard:
                # [v2 hygiene] Chặn dưới độ cong để alpha luôn dương và hữu hạn: kappa = max(pAp, eta*mu*||p||^2)
                pp = torch.sum(p * p, dim=(1, 2, 3), keepdim=True)   # ||p||^2: (B, 1, 1, 1)
                floor = self.guard_eta * mu_t * pp                   # sàn độ cong: (B, 1, 1, 1)
                # Với H đối xứng xác định dương, pAp >= mu*||p||^2 > eta*mu*||p||^2 nên bộ chặn không bao giờ kích hoạt
                hits = int((pAp < floor).sum().item())               # Số mẫu bị chặn ở vòng CG này
                if self.training:
                    self.guard_hits += hits
                    self.guard_checks += int(pAp.numel())
                else:
                    self.guard_hits_eval += hits
                    self.guard_checks_eval += int(pAp.numel())
                pAp = torch.maximum(pAp, floor)
            alpha = rs_old / (pAp + 1e-7)

            x = x + alpha * p
            r = r - alpha * Ap
            rs_new = torch.sum(r * r, dim=(1, 2, 3), keepdim=True)

            if torch.max(rs_new) < 1e-6:
                break

            beta = rs_new / (rs_old + 1e-7)
            p = r + beta * p
            rs_old = rs_new

        return x


# =============================================================================
# 3. KHỐI TỰ CHÚ Ý CỬA SỔ CỤC BỘ SWIN (WINDOW-BASED ATTENTION - W-MSA)
# =============================================================================
class WindowAttention(nn.Module):
    """
    Tự Chú Ý Dựa Trên Cửa Sổ (Window Attention) kết hợp 2D Relative Position Bias B_rel.
    Khóa chặt nhiễu vệt nêm khuyết bên trong từng cửa sổ 8x8, chống rò rỉ artifact ra toàn ảnh.
    """
    def __init__(self, dim: int, window_size: int = 8, num_heads: int = 4):
        super().__init__()
        self.dim = dim
        self.window_size = window_size
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5

        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * window_size - 1) * (2 * window_size - 1), num_heads)
        )
        nn.init.trunc_normal_(self.relative_position_bias_table, std=0.02)

        coords_h = torch.arange(window_size)
        coords_w = torch.arange(window_size)
        coords = torch.stack(torch.meshgrid([coords_h, coords_w], indexing="ij"))
        coords_flatten = torch.flatten(coords, 1)
        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()
        relative_coords[:, :, 0] += window_size - 1
        relative_coords[:, :, 1] += window_size - 1
        relative_coords[:, :, 0] *= 2 * window_size - 1
        relative_position_index = relative_coords.sum(-1)
        self.register_buffer("relative_position_index", relative_position_index)

        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B_, N, C = x.shape
        qkv = self.qkv(x).reshape(B_, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        q = q * self.scale
        attn = q @ k.transpose(-2, -1)

        relative_position_bias = self.relative_position_bias_table[
            self.relative_position_index.view(-1)
        ].view(self.window_size * self.window_size, self.window_size * self.window_size, -1)
        relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous()
        attn = attn + relative_position_bias.unsqueeze(0)

        attn = F.softmax(attn, dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(B_, N, C)
        out = self.proj(out)
        return out


class SwinTransformerBlock(nn.Module):
    """Khối Swin Transformer trích xuất đặc trưng phi cục bộ bên trong từng cửa sổ không gian."""
    def __init__(self, dim: int = 48, window_size: int = 8, num_heads: int = 4, mlp_ratio: float = 2.0):
        super().__init__()
        self.dim = dim
        self.window_size = window_size
        self.norm1 = nn.LayerNorm(dim)
        self.attn = WindowAttention(dim=dim, window_size=window_size, num_heads=num_heads)
        self.norm2 = nn.LayerNorm(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_hidden_dim),
            nn.GELU(),
            nn.Linear(mlp_hidden_dim, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        shortcut = x
        x_perm = x.permute(0, 2, 3, 1).contiguous()
        x_norm = self.norm1(x_perm)

        ws = self.window_size
        x_windows = x_norm.view(B, H // ws, ws, W // ws, ws, C)
        x_windows = x_windows.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, ws * ws, C)

        attn_windows = self.attn(x_windows)

        attn_windows = attn_windows.view(B, H // ws, W // ws, ws, ws, C)
        x_merge = attn_windows.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, C)

        x_perm = x_perm + x_merge
        x_mlp = self.mlp(self.norm2(x_perm))
        x_perm = x_perm + x_mlp

        out = x_perm.permute(0, 3, 1, 2).contiguous()
        return out


class LocalCNNBranch(nn.Module):
    """Nhánh Trích xuất Đặc trưng Cục bộ (Local Res-CNN 3x3) bảo tồn độ sắc nét viền mô xương."""
    def __init__(self, in_channels: int = 48, out_channels: int = 48):
        super().__init__()
        self.conv_block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.LeakyReLU(negative_slope=0.2, inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.LeakyReLU(negative_slope=0.2, inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.conv_block(x)


class RegFormerDualBranchRegularizer(nn.Module):
    """Khối Điều hòa Tiên nghiệm Miền Ảnh Kết hợp Cục bộ và Swin Window Attention."""
    def __init__(self, in_channels: int = 1, out_channels: int = 1, feature_dim: int = 48, window_size: int = 8, ablate: str = "none"):
        super().__init__()
        self.shallow_conv = nn.Conv2d(in_channels, feature_dim, kernel_size=3, padding=1)
        nn.init.normal_(self.shallow_conv.weight, mean=0.0, std=0.01)

        self.local_branch = LocalCNNBranch(in_channels=feature_dim, out_channels=feature_dim)
        # Nếu cấu hình ablate == 'd', thay thế nhánh phi cục bộ Swin bằng LocalCNNBranch độc lập
        if ablate == "d":
            self.nonlocal_branch = LocalCNNBranch(in_channels=feature_dim, out_channels=feature_dim)
        else:
            self.nonlocal_branch = SwinTransformerBlock(dim=feature_dim, window_size=window_size, num_heads=4)

        self.fusion = nn.Sequential(
            nn.Conv2d(feature_dim * 2, feature_dim, kernel_size=1),
            nn.LeakyReLU(negative_slope=0.2, inplace=True),
            nn.Conv2d(feature_dim, out_channels, kernel_size=3, padding=1),
        )
        nn.init.normal_(self.fusion[0].weight, mean=0.0, std=0.01)
        nn.init.normal_(self.fusion[2].weight, mean=0.0, std=0.01)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f_shallow = F.leaky_relu(self.shallow_conv(x), negative_slope=0.2)
        f_local = self.local_branch(f_shallow)
        f_nonlocal = self.nonlocal_branch(f_shallow)

        f_cat = torch.cat([f_local, f_nonlocal], dim=1)
        out = self.fusion(f_cat)
        return out


# =============================================================================
# 4. MÔ HÌNH TOÀN CỤC SOLAR_DualMamba_LA (PYTORCH LIGHTNING MODULE)
# =============================================================================
class SOLAR_DualMamba_LA(pl.LightningModule):
    """
    Mô hình Đột Phá Miền Kép SOLAR_DualMamba hoàn chỉnh cho Limited-Angle CT.
    
    Cơ chế phối hợp:
    1. Sinogram Domain: Angular Bi-Mamba (khôi phục tính liên tục của các đường sin chùm tia dọc trục theta).
    2. Physics Bridge: Toán tử Adjoint A^T(.) kết nối dữ liệu chiếu đã vá sang miền ảnh.
    3. Image Domain: Động cơ tối ưu hóa bậc 2 Newton-CG (SafeCGSolver) + Điều hòa Swin 8x8.
    4. Chia sẻ trọng số tuần hoàn (Recurrent Weight Sharing) đưa tổng tham số về mức siêu nhẹ ~150K params.
    """
    def __init__(
        self,
        n_iterations: int = 8,
        cg_iters: int = 4,
        num_view: int = 64,
        num_detectors: int = 512,
        start_ang: float = -np.pi / 3,
        end_ang: float = np.pi / 3,
        input_size: int = 256,
        feature_dim: int = 48,
        window_size: int = 8,
        sino_loss_weight: float = 0.1,
        initial_lr: float = 1e-4,
        final_lr: float = 1e-5,
        ablate: str = "none",
        untie_regularizer: bool = False,
        scan_impl: str = "python",
        sino_target: str = "measured",
        sino_loss_norm: str = "abs",
        val_metric_range: str = "unit",
        cg_curv_guard: bool = False,
        cg_guard_eta: float = 0.5,
        no_wd_on_scalars: bool = False,
    ):
        super().__init__()
        self.save_hyperparameters()

        # [v2] Kiểm tra giá trị cờ ngay khi khởi tạo (không chấp nhận giá trị lạ, không fallback âm thầm)
        if scan_impl not in ("python", "cuda"):
            raise ValueError(f"scan_impl phải là 'python' hoặc 'cuda', nhận được: {scan_impl!r}")
        if sino_target not in ("measured", "consistent"):
            raise ValueError(f"sino_target phải là 'measured' hoặc 'consistent', nhận được: {sino_target!r}")
        if sino_loss_norm not in ("abs", "rel"):
            raise ValueError(f"sino_loss_norm phải là 'abs' hoặc 'rel', nhận được: {sino_loss_norm!r}")
        if val_metric_range not in ("unit", "gt_minmax"):
            raise ValueError(f"val_metric_range phải là 'unit' hoặc 'gt_minmax', nhận được: {val_metric_range!r}")

        self.ablate = ablate
        # [v2] Các cờ cấu hình mới; mặc định của từng cờ tái lập đúng v1
        self.untie_regularizer = untie_regularizer      # Tách trọng số khối điều hòa theo từng stage (False = dùng chung như v1)
        self.scan_impl = scan_impl                      # Bộ quét Bi-Mamba: 'python' (v1) hoặc 'cuda'
        self.sino_target = sino_target                  # Mục tiêu loss sinogram: 'measured' (v1) hoặc 'consistent' (A_256 x_gt)
        self.sino_loss_norm = sino_loss_norm            # Chuẩn hóa loss sinogram: 'abs' (MSE, v1) hoặc 'rel' (sai số tương đối)
        self.val_metric_range = val_metric_range        # Dải động metric val: 'unit' (data_range=1, v1) hoặc 'gt_minmax' (như test)
        self.cg_curv_guard = cg_curv_guard              # Bộ chặn độ cong trong CG (False = v1)
        self.cg_guard_eta = cg_guard_eta                # Hệ số eta của bộ chặn: sàn = eta*mu*||p||^2
        self.no_wd_on_scalars = no_wd_on_scalars        # Không weight decay cho tham số vô hướng/bias/norm (False = v1)
        # Loss sinogram gần nhất (đã detach) để job smoke in giá trị ở step 0 (kiểm tra S5)
        self.last_loss_sino = None
        self.n_iterations = n_iterations
        self.cg_iters = cg_iters
        self.num_view = num_view
        self.num_detectors = num_detectors
        self.start_ang = start_ang
        self.end_ang = end_ang
        self.input_size = input_size
        self.sino_loss_weight = sino_loss_weight
        self.initial_lr = initial_lr
        self.final_lr = final_lr

        # Khởi tạo toán tử hình học Fan-Beam ODL/ASTRA chuẩn
        radon_curr, fbp_curr = self.radon_transform(
            num_view=num_view,
            start_ang=start_ang,
            end_ang=end_ang,
            num_detectors=num_detectors,
            input_size=input_size,
        )
        self.forward_module = radon_curr
        self.backward_module = fbp_curr

        # 1. Module Miền Chiếu: Mạng Khôi Phục Sinogram bằng Angular Bi-Mamba
        # [spec-1] Biến thể c thay thế bằng SinoConvBlock; biến thể a loại bỏ hoàn toàn
        if self.ablate == "a":
            # Biến thể a: Bỏ nhánh sinogram (ŷ = y), không khởi tạo mạng khôi phục sinogram
            self.sino_restoration = None
        else:
            self.sino_restoration = SinogramMambaRestorationNet(
                in_channels=1,
                feature_dim=feature_dim,
                num_blocks=2,
                ablate=self.ablate,
                scan_impl=self.scan_impl,  # [v2] Bộ quét Bi-Mamba python/cuda
            )

        # 2. Module Miền Ảnh: Bộ giải Newton-CG và Khối điều hòa kép Swin
        if self.ablate == "b":
            # Biến thể b: Dùng bước lặp gradient tường minh kiểu LEARN, không tạo bộ giải SafeCGSolver
            self.cg_solver = None
        else:
            # [v2 hygiene] Truyền cờ chặn độ cong (mặc định False = v1)
            self.cg_solver = SafeCGSolver(cg_iters=cg_iters, curv_guard=cg_curv_guard, guard_eta=cg_guard_eta)

        if self.untie_regularizer:
            # [v2 untie] Mỗi stage t sở hữu một khối điều hòa kép độc lập: K bản sao, khởi tạo độc lập
            self.image_regularizers = nn.ModuleList([
                RegFormerDualBranchRegularizer(
                    in_channels=1,
                    out_channels=1,
                    feature_dim=feature_dim,
                    window_size=window_size,
                    ablate=self.ablate,
                )
                for _ in range(n_iterations)
            ])
            # Không tạo khối dùng chung khi tách trọng số (tránh khóa 'image_regularizer.*' thừa trong state_dict)
            self.image_regularizer = None
        else:
            # Giữ nguyên tên thuộc tính v1 để checkpoint cũ nạp được (state_dict key 'image_regularizer.*')
            self.image_regularizer = RegFormerDualBranchRegularizer(
                in_channels=1,
                out_channels=1,
                feature_dim=feature_dim,
                window_size=window_size,
                ablate=self.ablate,
            )

        # Tham số bước nhảy khả học cho từng stage unrolling
        if self.ablate == "b":
            # Biến thể b: Bước nhảy tường minh alpha_t khả học (init -2.25 ứng với softplus(-2.25)+1e-4 ~ 0.1003)
            self.raw_alpha = nn.ParameterList([
                nn.Parameter(torch.tensor(-2.25, dtype=torch.float32)) for _ in range(n_iterations)
            ])
        else:
            self.raw_lambda = nn.ParameterList([
                nn.Parameter(torch.tensor(0.54, dtype=torch.float32)) for _ in range(n_iterations)
            ])
            self.raw_mu = nn.ParameterList([
                nn.Parameter(torch.tensor(-2.25, dtype=torch.float32)) for _ in range(n_iterations)
            ])

    def radon_transform(
        self,
        num_view: int = 64,
        start_ang: float = -np.pi / 3,
        end_ang: float = np.pi / 3,
        num_detectors: int = 512,
        input_size: int = 256,
    ):
        """Cấu hình toán tử hình học Fan-Beam ODL/ASTRA chuẩn xác định trên toàn bộ hệ thống."""
        xx = 200
        space = odl.uniform_discr(
            [-xx, -xx],
            [xx, xx],
            [input_size, input_size],
            dtype="float32",
        )

        angles = int(num_view)
        angle_partition = odl.uniform_partition(start_ang, end_ang, angles)
        detector_partition = odl.uniform_partition(-480, 480, num_detectors)

        geometry = odl.tomo.FanBeamGeometry(
            angle_partition,
            detector_partition,
            src_radius=600,
            det_radius=290,
        )

        impl = "astra_cuda" if torch.cuda.is_available() else "astra_cpu"
        operator = odl.tomo.RayTransform(space, geometry, impl=impl)
        op_layer = odl_torch.operator.OperatorModule(operator)

        fbp = odl.tomo.fbp_op(
            operator,
            filter_type="Ram-Lak",
            frequency_scaling=0.9,
        ) * np.sqrt(2)
        op_layer_fbp = odl_torch.operator.OperatorModule(fbp)

        return op_layer, op_layer_fbp

    def _regularizer(self, t: int) -> nn.Module:
        """[v2 untie] Trả về khối điều hòa của stage t: (B, 1, H, W) -> (B, 1, H, W)."""
        # Untied: khối riêng của stage t; tied (v1): một khối dùng chung cho mọi stage
        return self.image_regularizers[t] if self.untie_regularizer else self.image_regularizer

    def forward(self, x_fbp: torch.Tensor, sino_measured: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Luồng tính toán Forward của SOLAR_DualMamba:
        1. Sinogram Domain: Ngoại suy và khử nhiễu dải góc khuyết trên Sinogram qua Angular Bi-Mamba.
        2. Bridge: Chiếu thông tin đã hoàn thiện sang miền ảnh qua toán tử Adjoint.
        3. Image Domain: 8 stages tối ưu hóa bậc 2 Newton-CG + Swin Attention.
        """
        # Bước 1: Khôi phục Sinogram qua Angular Bi-Mamba
        if self.ablate == "a":
            # Biến thể a: Bỏ nhánh sinogram, trả về trực tiếp sinogram thô ŷ = y: (B, 1, V, D)
            sino_restored = sino_measured
        else:
            sino_restored = self.sino_restoration(sino_measured)  # (B, 1, 64, 512)

        # Khởi tạo ảnh: sử dụng FBP ban đầu
        x_t = x_fbp.clone()
        bp_restored = self.backward_module(sino_restored)

        # Bước 2: 8 stages Unrolling Bậc 2
        if self.ablate == "b":
            # Biến thể b: Bước lặp gradient tường minh kiểu LEARN tại K=8 stages (spec-1 §2 row b)
            for t in range(self.n_iterations):
                # Bước nhảy alpha_t đảm bảo dương qua hàm Softplus: alpha_t = softplus(raw_alpha[t]) + 1e-4
                alpha_t = F.softplus(self.raw_alpha[t]) + 1e-4
                # Gradient điều hòa tiên nghiệm miền ảnh: (B, 1, H, W)
                grad_r = self._regularizer(t)(x_t)  # [v2] Khối điều hòa của stage t (dùng chung nếu tied)
                # Gradient thành phần Data Consistency: F(A(x_t) - ŷ): (B, 1, H, W)
                dc_grad = self.backward_module(self.forward_module(x_t) - sino_restored)
                # Cập nhật trạng thái ảnh: x_{t+1} = x_t - alpha_t * F(A(x_t) - ŷ) - grad_r
                x_t = x_t - alpha_t * dc_grad - grad_r             # (B, 1, H, W)
        else:
            for t in range(self.n_iterations):
                lambda_t = F.softplus(self.raw_lambda[t]) + 1e-4
                mu_t = F.softplus(self.raw_mu[t]) + 1e-4

                # Tính gradient điều hòa từ khối RegFormer kép
                grad_r = self._regularizer(t)(x_t)  # [v2] Khối điều hòa của stage t: (B, 1, H, W)

                # Vế phải b_t: sử dụng Sinogram đã được phục hồi làm mục tiêu dữ liệu
                b_t = lambda_t * bp_restored + mu_t * x_t - grad_r

                # Bộ giải bậc 2 Newton-CG Matrix-Free
                x_t = self.cg_solver(
                    x_init=x_t,
                    b_t=b_t,
                    lambda_t=lambda_t,
                    mu_t=mu_t,
                    forward_op=self.forward_module,
                    backward_op=self.backward_module,
                )

        return x_t, sino_restored

    def _sino_loss(self, sino_restored: torch.Tensor, sino_tgt: torch.Tensor) -> torch.Tensor:
        """
        [v2 sino-t] Loss sinogram giữa ŷ và mục tiêu, cả hai (B, 1, V, D); trả về scalar.
            abs: (1/(V*D)) ||ŷ - y*||^2 (MSE như v1)
            rel: ||ŷ - y*||^2 / (||y*||^2 + 1e-8) theo từng mẫu, rồi lấy trung bình batch (bất biến theo thang đo)
        """
        if self.sino_loss_norm == "rel":
            # Sai số tương đối theo từng mẫu: tử số và mẫu số gộp mọi chiều trừ batch: (B,)
            num = ((sino_restored - sino_tgt) ** 2).flatten(1).sum(1)
            den = (sino_tgt ** 2).flatten(1).sum(1) + 1e-8
            return (num / den).mean()
        # Chuẩn hóa tuyệt đối v1
        return F.mse_loss(sino_restored, sino_tgt)

    def _slice_metrics(self, pred: torch.Tensor, gt: torch.Tensor):
        """
        [v2 hygiene] PSNR và SSIM của một lát cắt: pred, gt (1, 1, H, W) -> (psnr, ssim) scalar.
            unit: data_range = 1.0 (v1)
            gt_minmax: data_range = (min(gt), max(gt)) kèm clamp, khớp eval_utils.compute_slice_metrics (metric của test)
        """
        if self.val_metric_range == "gt_minmax":
            # Dải động theo từng lát cắt nên batch phải là 1 (nếu không min/max sẽ tính trên cả batch)
            assert gt.shape[0] == 1, "val_metric_range='gt_minmax' yêu cầu batch_size = 1"
            g_min, g_max = gt.amin(), gt.amax()
            if torch.isclose(g_max, g_min):
                # Lát GT hằng số: nới dải động thêm 1e-8 để tránh chia 0 (như eval_utils)
                g_max = g_min + torch.tensor(1e-8, device=gt.device, dtype=gt.dtype)
            dr = (g_min, g_max)
        else:
            dr = 1.0  # v1
        psnr_val = peak_signal_noise_ratio(pred, gt, data_range=dr)
        ssim_val = structural_similarity_index_measure(pred, gt, data_range=dr)
        return psnr_val, ssim_val

    def on_train_epoch_start(self):
        # [v2 hygiene] Đặt lại bộ đếm bộ chặn độ cong đầu mỗi epoch huấn luyện
        if self.cg_solver is not None and self.cg_solver.curv_guard:
            self.cg_solver.guard_hits = 0
            self.cg_solver.guard_checks = 0

    def on_train_epoch_end(self):
        # [v2 hygiene] Ghi log số lần bộ chặn kích hoạt trong epoch huấn luyện và tỉ lệ trên số phép kiểm tra
        if self.cg_solver is not None and self.cg_solver.curv_guard:
            hits, checks = self.cg_solver.guard_hits, self.cg_solver.guard_checks
            self.log("cg_guard_hits", float(hits))
            self.log("cg_guard_rate", float(hits) / max(checks, 1))

    def on_validation_epoch_start(self):
        # [v2 hygiene] Đặt lại bộ đếm của chế độ eval trước mỗi lượt validation
        if self.cg_solver is not None and self.cg_solver.curv_guard:
            self.cg_solver.guard_hits_eval = 0
            self.cg_solver.guard_checks_eval = 0

    def on_validation_epoch_end(self):
        # [v2 hygiene] Ghi log bộ chặn ở lượt validation (để báo cáo tỉ lệ kích hoạt cả ở eval)
        if self.cg_solver is not None and self.cg_solver.curv_guard:
            hits, checks = self.cg_solver.guard_hits_eval, self.cg_solver.guard_checks_eval
            self.log("val_cg_guard_hits", float(hits))
            self.log("val_cg_guard_rate", float(hits) / max(checks, 1))

    def training_step(self, batch, batch_idx):
        phantom, fbp_u, sino = batch
        x_recon, sino_restored = self(fbp_u, sino)

        loss_img = F.mse_loss(x_recon, phantom)
        if self.sino_target == "consistent":
            with torch.no_grad():
                # [v2 sino-t] Sinogram mục tiêu nhất quán với toán tử của mô hình: y* = A_256(x_gt): (B, 1, V, D)
                sino_tgt = self.forward_module(phantom)
        else:
            # Mục tiêu v1: chính sinogram đo đạc y: (B, 1, V, D)
            sino_tgt = sino
        # Loss sinogram: 'abs' = MSE như v1; 'rel' = sai số tương đối theo từng mẫu (xem _sino_loss)
        loss_sino = self._sino_loss(sino_restored, sino_tgt)
        self.last_loss_sino = loss_sino.detach()  # Lưu để job smoke in loss_sino ở step 0 (đối chiếu eps^2 của T-F2b)
        total_loss = loss_img + self.sino_loss_weight * loss_sino

        self.log("train_loss", total_loss, on_step=True, on_epoch=True, prog_bar=True)
        self.log("loss_img", loss_img, on_step=False, on_epoch=True)
        self.log("loss_sino", loss_sino, on_step=False, on_epoch=True)
        return total_loss

    def validation_step(self, batch, batch_idx):
        phantom, fbp_u, sino = batch
        x_recon, _ = self(fbp_u, sino)

        loss = F.mse_loss(x_recon, phantom)
        # [v2 hygiene] data_range=1.0 (unit, v1) hoặc (min,max) của GT từng lát (gt_minmax, như test)
        psnr_val, ssim_val = self._slice_metrics(x_recon, phantom)

        self.log("val_loss", loss, prog_bar=True)
        self.log("val_psnr", psnr_val, prog_bar=True)
        self.log("val_ssim", ssim_val, prog_bar=True)
        return loss

    def test_step(self, batch, batch_idx):
        phantom, fbp_u, sino = batch
        x_recon, _ = self(fbp_u, sino)

        loss = F.mse_loss(x_recon, phantom)
        # [v2 hygiene] Cùng quy tắc dải động với validation_step để val và test dùng một metric
        psnr_val, ssim_val = self._slice_metrics(x_recon, phantom)
        rmse_val = torch.sqrt(loss)

        self.log("test_loss", loss)
        self.log("test_psnr", psnr_val)
        self.log("test_ssim", ssim_val)
        self.log("test_rmse", rmse_val)
        return {"test_loss": loss, "test_psnr": psnr_val, "test_ssim": ssim_val, "test_rmse": rmse_val}


    def configure_optimizers(self):
        if self.no_wd_on_scalars:
            # [v2 hygiene H-c] Không phạt trọng số cho tham số vô hướng λ/μ/α, bias, norm, bảng bias vị trí tương đối
            decay, no_decay = [], []
            for n, p in self.named_parameters():
                if p.ndim <= 1 or n.startswith(("raw_lambda", "raw_mu", "raw_alpha")) or "relative_position_bias_table" in n:
                    no_decay.append(p)  # Nhóm weight_decay = 0
                else:
                    decay.append(p)     # Nhóm weight_decay = 1e-4
            optimizer = torch.optim.AdamW(
                [{"params": decay, "weight_decay": 1e-4}, {"params": no_decay, "weight_decay": 0.0}],
                lr=self.initial_lr,
            )
        else:
            optimizer = torch.optim.AdamW(self.parameters(), lr=self.initial_lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=self.trainer.max_epochs if self.trainer else 50,
            eta_min=self.final_lr,
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "epoch",
            },
        }
