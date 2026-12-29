"""Mảng số → PNG 8 bit bằng numpy + Pillow (không cần matplotlib lúc chạy)."""

from pathlib import Path

import numpy as np
from PIL import Image


def to_uint8(arr: np.ndarray, vmin: float = 0.0, vmax: float = 1.0) -> np.ndarray:
    """Cắt về [vmin, vmax] rồi trải đều ra 0..255 (vmin thành đen, vmax thành trắng)."""
    a = np.asarray(arr, dtype=np.float32)
    span = max(float(vmax) - float(vmin), 1e-12)
    return np.rint(np.clip((a - vmin) / span, 0.0, 1.0) * 255.0).astype(np.uint8)


def _hot_palette() -> list[int]:
    """Bảng màu "hot" 256 mức: đen → đỏ → vàng → trắng, cùng các điểm gãy với matplotlib."""
    t = np.linspace(0.0, 1.0, 256)
    r = np.interp(t, [0.0, 0.365079, 1.0], [0.0416, 1.0, 1.0])
    g = np.interp(t, [0.0, 0.365079, 0.746032, 1.0], [0.0, 0.0, 1.0, 1.0])
    b = np.interp(t, [0.0, 0.746032, 1.0], [0.0, 0.0, 1.0])
    return np.rint(np.stack([r, g, b], axis=1) * 255).astype(np.uint8).reshape(-1).tolist()


_HOT = _hot_palette()


def _save(img: Image.Image, path: Path) -> None:
    """Ghi ra tệp tạm rồi đổi tên, để web không bao giờ đọc phải ảnh ghi dở."""
    tmp = path.with_suffix(".tmp")
    img.save(tmp, format="PNG", optimize=True)
    tmp.replace(path)


def save_gray(arr: np.ndarray, path: Path, vmin: float = 0.0, vmax: float = 1.0) -> None:
    """Ảnh xám (H, W)."""
    _save(Image.fromarray(to_uint8(arr, vmin, vmax)), path)


def save_error(arr: np.ndarray, path: Path, vmax: float) -> None:
    """Bản đồ sai số (H, W), bảng màu hot, thang [0, vmax] chung cho một góc."""
    img = Image.fromarray(to_uint8(arr, 0.0, vmax)).convert("P")
    img.putpalette(_HOT)
    _save(img, path)
