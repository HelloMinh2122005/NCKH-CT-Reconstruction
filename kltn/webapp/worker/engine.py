"""Nạp 4 mô hình + 2 toán tử FBP và chạy một run.

Thứ tự khởi tạo là bắt buộc: import torch trước odl/astra (nếu không GPU báo thiếu thư viện CUDA),
và cuda_compat.install() trước khi dựng bất kỳ toán tử hay mô hình nào (chỉ thay đường CPU).
"""

import torch  # noqa: I001  (phải đứng trước odl/astra)

from worker import cuda_compat

cuda_compat.install()

from collections.abc import Iterator  # noqa: E402
from dataclasses import dataclass, field  # noqa: E402
import gc  # noqa: E402
import io  # noqa: E402
import logging  # noqa: E402
from pathlib import Path  # noqa: E402
import time  # noqa: E402

from demo.core.inference import Result, run_method  # noqa: E402
from demo.core.loaders import load_model  # noqa: E402
from demo.core.metrics import slice_metrics  # noqa: E402
from demo.core.operators import build_cache_fbp_op, resolve_device  # noqa: E402
from demo.core.registry import load_registry_config  # noqa: E402
from demo.core.upload import load_uploaded_sinogram  # noqa: E402
from worker import dicom_input  # noqa: E402

log = logging.getLogger("worker.engine")

ANGLES = (90, 120)
# FBP xong gần như ngay nên chạy trước để người xem thấy ảnh sớm
METHODS = ("FBP", "LEARN", "SOLAR_DualMamba")


class GpuFailure(RuntimeError):
    """Lỗi khi đang chạy trên GPU: worker phải chuyển hẳn sang CPU rồi chạy lại run."""


@dataclass
class Case:
    """Đầu vào đã chuẩn bị của một run."""

    sinos: dict[int, torch.Tensor]        # góc -> sinogram (1, 1, 64, 512)
    gt: torch.Tensor | None = None        # ảnh gốc (1, 1, 256, 256), None khi đầu vào là .npy


@dataclass
class MethodOutput:
    """Kết quả một phương pháp ở một góc; đúng một trong hai trường result/error có giá trị."""

    angle: int
    method: str
    result: Result | None = None
    metrics: dict[str, float] = field(default_factory=dict)
    error: str | None = None
    sha256: str | None = None


class Engine:
    def __init__(self, registry_path: Path, device: str = "auto", threads: int = 4):
        torch.set_num_threads(max(1, threads))
        self.registry = load_registry_config(registry_path)
        self.device = str(resolve_device(device))
        self.models: dict[tuple[int, str], torch.nn.Module] = {}
        self.fbp_ops: dict[int, torch.nn.Module] = {}
        self.projectors: dict[int, torch.nn.Module] = {}

    # ---------- Khởi tạo ----------
    def load(self) -> None:
        """Dựng toán tử và nạp mô hình (load_model tự kiểm SHA-256 và góc của checkpoint)."""
        for angle in ANGLES:
            self.fbp_ops[angle] = build_cache_fbp_op(angle, self.device)
            self.projectors[angle] = dicom_input.build_projector(angle, self.device)
            for method in METHODS[1:]:
                self.models[angle, method] = load_model(self.registry.angles[angle][method], angle, self.device)
        log.info("Đã nạp %d mô hình trên %s", len(self.models), self.device)

    def fallback_to_cpu(self) -> None:
        """Bỏ mọi thứ trên GPU và dựng lại trên CPU."""
        self.models.clear()
        self.fbp_ops.clear()
        self.projectors.clear()
        gc.collect()
        try:
            torch.cuda.empty_cache()
        except Exception:  # driver có thể đã mất, không còn gì để dọn
            log.warning("Không giải phóng được bộ nhớ GPU")
        self.device = "cpu"
        self.load()

    # ---------- Chuẩn bị đầu vào ----------
    def _guard(self, exc: Exception) -> None:
        """Trên GPU thì mọi lỗi tính toán đều dẫn tới chuyển sang CPU."""
        if self.device.startswith("cuda"):
            raise GpuFailure(f"{type(exc).__name__}: {exc}") from exc

    def prepare_dicom(self, path: Path | str) -> Case:
        phantom = dicom_input.load_phantom(path)              # (1, 512, 512)
        try:
            # Không thêm nhiễu, đúng thiết lập của khóa luận
            sinos = {a: self.projectors[a](phantom).reshape(1, 1, 64, 512).float() for a in ANGLES}
        except Exception as exc:
            self._guard(exc)
            raise
        return Case(sinos=sinos, gt=dicom_input.ground_truth(phantom))

    def prepare_npy(self, path: Path | str, angle: int) -> Case:
        sino = load_uploaded_sinogram(io.BytesIO(Path(path).read_bytes()))  # (1, 1, 64, 512)
        return Case(sinos={int(angle): sino})

    # ---------- Suy luận ----------
    def run(self, case: Case, deadline: float | None = None) -> Iterator[MethodOutput]:
        """Trả lần lượt từng kết quả. Một phương pháp lỗi không làm hỏng các phương pháp sau.

        deadline tính theo time.monotonic(); quá hạn thì các phương pháp còn lại bị đánh dấu lỗi.
        """
        fbp_images: dict[int, torch.Tensor] = {}
        for method in METHODS:
            for angle, sino in case.sinos.items():
                entry = self.registry.angles[angle].get(method)
                out = MethodOutput(angle=angle, method=method, sha256=entry.sha256 if entry else None)
                if deadline is not None and time.monotonic() > deadline:
                    out.error = "Quá thời gian cho phép"
                    yield out
                    continue
                try:
                    res = run_method(
                        method, self.models.get((angle, method)), sino, fbp_images.get(angle),
                        device=self.device, angle=angle, fbp_op=self.fbp_ops[angle],
                    )
                    if not torch.isfinite(res.image).all():
                        raise RuntimeError("Ảnh tái tạo chứa NaN/Inf")
                    if method == "FBP":
                        fbp_images[angle] = res.image         # (1, 1, 256, 256), dùng lại cho LEARN và SOLAR
                    out.result = res
                    # Độ đo tính trên ảnh thô, chưa cắt ngưỡng
                    out.metrics = slice_metrics(res.image, case.gt) if case.gt is not None else {}
                except Exception as exc:
                    self._guard(exc)
                    log.exception("Lỗi %s %d°", method, angle)
                    out.result, out.metrics = None, {}
                    out.error = "Không tính được kết quả này"
                yield out
