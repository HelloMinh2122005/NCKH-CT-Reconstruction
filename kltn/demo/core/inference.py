"""
Module thực thi suy luận cho từng phương pháp (FBP, LEARN, SOLAR_DualMamba, Stub)
và đo thời gian suy luận chính xác kèm tên thiết bị thực tế.
"""

from dataclasses import dataclass
import time
from typing import Optional

import torch
import torch.nn as nn

from demo.core.operators import build_cache_fbp_op, resolve_device

# Tập lưu các cặp (id_model, device_str) đã chạy warm-up một lần trong phiên
_WARMED_UP_KEYS: set[tuple[int, str]] = set()
# Bộ đệm toán tử FBP 512->256 dùng lại theo khóa (angle, device_str) khi caller không truyền fbp_op
_CACHED_FBP_OPS: dict[tuple[int, str], nn.Module] = {}


def _get_cached_fbp_op(angle: int, dev: torch.device) -> nn.Module:
    """
    Lấy từ bộ đệm hoặc dựng mới toán tử FBP 512->256 cho cặp (góc quét, thiết bị).
    Giúp tránh dựng lại hình học ODL/ASTRA nhiều lần khi đo trên nhiều lát mẫu.
    """
    cache_key = (int(angle), str(dev))
    if cache_key not in _CACHED_FBP_OPS:
        _CACHED_FBP_OPS[cache_key] = build_cache_fbp_op(angle=angle, device=dev)
    return _CACHED_FBP_OPS[cache_key]


@dataclass(frozen=True)
class Result:
    """
    Kết quả suy luận một lát cắt của một phương pháp trên một thiết bị cụ thể.
    """

    image: torch.Tensor                  # Ảnh tái tạo thô chưa clip về CPU, shape (1, 1, 256, 256)
    sino_restored: Optional[torch.Tensor]  # Sinogram phục hồi (1, 1, 64, 512) nếu có, ngược lại None
    seconds: float                       # Thời gian suy luận tính bằng giây (> 0)
    device_name: str                     # Tên thiết bị đo ('CPU' hoặc tên GPU CUDA)


def _format_device_name(dev: torch.device) -> str:
    """
    Trả về chuỗi mô tả thiết bị đo thời gian để hiển thị rõ ràng theo quy tắc R7.
    """
    if dev.type == "cuda":
        return str(torch.cuda.get_device_name(dev))
    return "CPU"


def _sync_if_cuda(dev: torch.device) -> None:
    """
    Đồng bộ hàng đợi CUDA trước và sau khi bấm giờ khi suy luận trên GPU.
    """
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


def run_method(
    method: str,
    model: Optional[nn.Module],
    sino: torch.Tensor,
    fbp_u: Optional[torch.Tensor],
    device: str | torch.device = "cpu",
    angle: int = 90,
    fbp_op: Optional[nn.Module] = None,
) -> Result:
    """
    Chạy suy luận một phương pháp trên một lát CT ở chế độ inference_mode(),
    warm-up 1 lần/phiên và trả về ảnh thô chưa clip trên CPU.

    Đầu vào:
        method: Tên phương pháp ('FBP', 'LEARN', 'SOLAR_DualMamba', ...).
        model: Mô hình đã nạp (None nếu method == 'FBP').
        sino: Sinogram đầu vào (1, 1, 64, 512).
        fbp_u: Ảnh FBP đầu vào (1, 1, 256, 256) hoặc None (khi tải lên sinogram rời).
        device: 'cpu', 'cuda', 'auto' hoặc torch.device.
        angle: Góc quét (90 hoặc 120) dùng dựng toán tử FBP nếu fbp_u is None.
        fbp_op: Toán tử FBP dựng sẵn (tùy chọn).
    """
    dev = resolve_device(device)
    dev_name = _format_device_name(dev)
    method_norm = method.strip().upper()

    sino_dev = sino.detach().to(device=dev, dtype=torch.float32)  # (1, 1, 64, 512)

    # Chuẩn bị toán tử FBP 512->256 (build_cache_fbp_op) khớp phân bố cache fbp_u lúc huấn luyện/test
    # [2026-12-04 T7.2-T7.3] Dùng pipeline 512->256 (build_cache_fbp_op) khớp phân bố cache fbp_u lúc huấn luyện/test
    # [2026-12-22 P0-4] Khi method == 'FBP', luôn chạy toán tử FBP thật kể cả chế độ lát mẫu (fbp_u != None)
    local_fbp_op = fbp_op
    if local_fbp_op is None and (method_norm == "FBP" or fbp_u is None):
        local_fbp_op = _get_cached_fbp_op(angle=angle, dev=dev)

    with torch.inference_mode():
        if method_norm == "FBP":
            # [2026-12-22 P0-4] Chạy toán tử FBP thật (512->256) trên sinogram với 1 lần warm-up và đồng bộ CUDA;
            # ảnh hiển thị chính là ảnh vừa tính để thời gian đo phản ánh đúng phép tính thật
            assert local_fbp_op is not None
            warm_key = (id(local_fbp_op), str(dev))
            if warm_key not in _WARMED_UP_KEYS:
                _ = local_fbp_op(sino_dev)  # (1, 1, 64, 512) -> (1, 1, 256, 256)
                _sync_if_cuda(dev)
                _WARMED_UP_KEYS.add(warm_key)

            _sync_if_cuda(dev)
            t0 = time.perf_counter()
            recon = local_fbp_op(sino_dev)  # (1, 1, 256, 256)
            _sync_if_cuda(dev)
            elapsed = max(time.perf_counter() - t0, 1e-9)

            return Result(
                image=recon.detach().cpu().float(),  # (1, 1, 256, 256)
                sino_restored=None,
                seconds=float(elapsed),
                device_name=dev_name,
            )

        if model is None:
            raise ValueError(f"Phương pháp '{method}' yêu cầu đối tượng model nhưng nhận được None.")

        model.eval()
        # Chuẩn bị đầu vào ảnh FBP ban đầu (1, 1, 256, 256)
        if fbp_u is not None:
            fbp_dev = fbp_u.detach().to(device=dev, dtype=torch.float32)  # (1, 1, 256, 256)
        else:
            assert local_fbp_op is not None
            fbp_dev = local_fbp_op(sino_dev).to(device=dev, dtype=torch.float32)

        # Thực hiện warm-up đúng 1 lần cho cặp (mô hình, thiết bị)
        warm_key = (id(model), str(dev))
        if warm_key not in _WARMED_UP_KEYS:
            _ = model(fbp_dev, sino_dev)
            _sync_if_cuda(dev)
            _WARMED_UP_KEYS.add(warm_key)

        # Đo thời gian suy luận thực tế (có đồng bộ CUDA trước và sau)
        _sync_if_cuda(dev)
        t0 = time.perf_counter()
        raw_out = model(fbp_dev, sino_dev)
        _sync_if_cuda(dev)
        elapsed = max(time.perf_counter() - t0, 1e-9)

        if isinstance(raw_out, (tuple, list)):
            pred_tensor = raw_out[0]       # (1, 1, 256, 256)
            sino_restored = raw_out[1]     # (1, 1, 64, 512)
        else:
            pred_tensor = raw_out          # (1, 1, 256, 256)
            sino_restored = None

        return Result(
            image=pred_tensor.detach().cpu().float(),
            sino_restored=sino_restored.detach().cpu().float() if sino_restored is not None else None,
            seconds=float(elapsed),
            device_name=dev_name,
        )
