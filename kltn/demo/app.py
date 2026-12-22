"""
Giao diện web Streamlit cho ứng dụng demo "LA-CT Viewer" (chạy cục bộ trên 127.0.0.1).
Tệp này chỉ đảm nhiệm giao diện và điều phối; toàn bộ logic tính toán nằm trong demo/core/.
"""

import math
import os
from pathlib import Path
import sys
from typing import Any, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import torch

# Bảo đảm thư mục gốc repo luôn nằm trong sys.path khi khởi chạy qua streamlit run
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from demo.core.inference import Result, run_method  # noqa: E402
from demo.core.loaders import load_model  # noqa: E402
from demo.core.metrics import clip_for_display, compute_error_maps, slice_metrics  # noqa: E402
from demo.core.operators import build_cache_fbp_op, resolve_device  # noqa: E402
from demo.core.registry import ModelEntry, RegistryConfig, load_registry_config  # noqa: E402
from demo.core.samples import SampleRef, list_samples, load_sample  # noqa: E402
from demo.core.ui_helpers import (  # noqa: E402
    format_slice_label,
    method_display_name,
    patient_widget_key,
    resolve_valid_option,
    slice_widget_key,
    step_option,
)
from demo.core.upload import load_uploaded_sinogram  # noqa: E402

# Đường dẫn mặc định tới registry mô hình chính thức
DEFAULT_REGISTRY_PATH = REPO_ROOT / "demo" / "config" / "models.yaml"
# Thông báo cảnh báo cố định khi suy luận chạy trên CPU (P0-2)
CPU_WARNING_MESSAGE = (
    "Đang chạy trên CPU: toán tử chiếu ASTRA trên CPU khác bản CUDA dùng khi huấn luyện, "
    "nên độ đo của FBP, LEARN và SOLAR v2-F khác số trong khóa luận "
    "(với LEARN và SOLAR v2-F có thể lệch hàng chục dB). Dùng GPU để tái lập số của Chương 5."
)
# Ba phương pháp hiển thị cố định theo đúng thứ tự yêu cầu R4
DISPLAY_METHODS: tuple[str, ...] = ("FBP", "LEARN", "SOLAR_DualMamba")


def _resolve_registry_path() -> Path:
    """
    Xác định tệp cấu hình registry thông qua biến môi trường DEMO_REGISTRY hoặc dùng mặc định.
    """
    env_val = os.environ.get("DEMO_REGISTRY", "").strip()
    if not env_val:
        return DEFAULT_REGISTRY_PATH
    candidate = Path(env_val)
    if candidate.is_file():
        return candidate
    repo_candidate = REPO_ROOT / candidate
    return repo_candidate if repo_candidate.is_file() else candidate


@st.cache_resource(show_spinner=False)
def _cached_load_model(
    cls_ref: str,
    ckpt_str: Optional[str],
    sha256: Optional[str],
    stub: bool,
    overrides_items: tuple[tuple[str, Any], ...],
    train_job: Optional[str],
    test_job: Optional[str],
    angle: int,
    device_str: str,
):
    """
    Nạp và lưu đệm mô hình trong suốt phiên chạy với khóa (method/cls, angle, device).
    """
    entry = ModelEntry(
        cls=cls_ref,
        ckpt=Path(ckpt_str) if ckpt_str is not None else None,
        train_job=train_job,
        test_job=test_job,
        overrides=dict(overrides_items),
        sha256=sha256,
        stub=stub,
    )
    return load_model(entry, angle=angle, device=device_str)


@st.cache_resource(show_spinner=False)
def _cached_fbp_op(angle: int, device_str: str):
    """
    Dựng và lưu đệm toán tử FBP theo khóa (angle, device) cho chế độ tải lên sinogram rời.
    """
    # [2026-12-04 T7.2-T7.3] Dùng build_cache_fbp_op (512->256) khớp pipeline sinh cache fbp_u của CTSlice_Provider_LA
    return build_cache_fbp_op(angle=angle, device=device_str)


@st.cache_data(show_spinner=False)
def _cached_sample_inference(
    method: str,
    angle: int,
    file_stem: str,
    samples_root_str: str,
    device_str: str,
    cls_ref: str,
    ckpt_str: Optional[str],
    sha256: Optional[str],
    stub: bool,
    overrides_items: tuple[tuple[str, Any], ...],
    train_job: Optional[str],
    test_job: Optional[str],
) -> dict[str, Any]:
    """
    Chạy suy luận trên lát mẫu và lưu đệm theo khóa (method, angle, file_stem, device, ckpt).
    Trả về mảng numpy thô chưa clip để đảm bảo tính metric chính xác.
    """
    _, sino, fbp_u = load_sample(samples_root_str, angle=angle, file_stem=file_stem)
    model = None
    fbp_op = None
    if method == "FBP":
        # Tái sử dụng toán tử FBP 512->256 đã cache để đo thời gian FBP thật trong chế độ lát mẫu (P0-4)
        fbp_op = _cached_fbp_op(angle=angle, device_str=device_str)
    else:
        model = _cached_load_model(
            cls_ref=cls_ref,
            ckpt_str=ckpt_str,
            sha256=sha256,
            stub=stub,
            overrides_items=overrides_items,
            train_job=train_job,
            test_job=test_job,
            angle=angle,
            device_str=device_str,
        )
    # LEARN và SOLAR vẫn nhận fbp_u từ bộ đệm (không đổi đường suy luận của mô hình)
    res = run_method(method, model, sino, fbp_u, device=device_str, angle=angle, fbp_op=fbp_op)
    return {
        "image": res.image.numpy(),  # (1, 1, 256, 256)
        "sino_restored": res.sino_restored.numpy() if res.sino_restored is not None else None,
        "seconds": res.seconds,
        "device_name": res.device_name,
    }


def _plot_heatmap(
    arr_2d: np.ndarray,
    title: str,
    cmap: str = "gray",
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
    aspect: str = "auto",
):
    """
    Vẽ biểu đồ 2D kèm thanh màu cho sinogram hoặc bản đồ sai số |ảnh - gốc|.
    """
    fig, ax = plt.subplots(figsize=(4.2, 3.2), dpi=120)
    im = ax.imshow(arr_2d, cmap=cmap, vmin=vmin, vmax=vmax, aspect=aspect)
    ax.set_title(title, fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    return fig


def _format_psnr(val: float) -> str:
    """
    Định dạng chỉ số PSNR, xử lý trường hợp vô cực (ảnh trùng khớp hoàn toàn).
    """
    if math.isinf(val):
        return "∞"
    return f"{val:.2f}"


def _format_provenance_line(method_name: str, entry: Optional[ModelEntry]) -> str:
    """
    Tạo dòng thông tin nguồn gốc mô hình kèm tên checkpoint và mã job hpc-uit.
    """
    # P1-1: Hiển thị tên thống nhất với khóa luận (ví dụ SOLAR v2-F) nhưng giữ khóa nội bộ trong registry
    disp_name = method_display_name(method_name)
    if entry is None:
        return f"- **{disp_name}**: Chưa cấu hình"
    if not entry.is_available:
        return f"- **{disp_name}**: Chưa có checkpoint"

    ckpt_label = "Stub (kiểm thử)" if entry.stub else (entry.ckpt.name if entry.ckpt else "—")
    job_parts = []
    if entry.train_job:
        job_parts.append(entry.train_job)
    if entry.test_job:
        job_parts.append(f"test {entry.test_job}")
    job_text = " · ".join(job_parts) if job_parts else "chưa gắn job"
    return f"- **{disp_name}**: `{ckpt_label}` · {job_text}"


def _step_slice(state_key: str, file_stems: list[str], delta: int) -> None:
    """
    Hàm callback cho nút ◀ / ▶ để dịch lát cắt hiện tại theo danh sách file_stem
    của đúng khóa ngữ cảnh và kẹp chặt trong giới hạn hợp lệ [0, len(file_stems) - 1].
    """
    # Không làm gì nếu danh sách lát cắt rỗng
    if not file_stems:
        return
    # Dịch chọn an toàn bằng hàm thuần dựa trên danh sách file_stem (không gọi int())
    st.session_state[state_key] = step_option(
        st.session_state.get(state_key),
        file_stems,
        delta,
    )


def _render_sidebar(reg_cfg: RegistryConfig) -> dict[str, Any]:
    """
    Dựng toàn bộ thanh điều khiển bên trái (Sidebar) theo bố cục IMPLEMENTATION_PLAN §4.
    """
    st.sidebar.header("Cấu hình tái tạo")

    # R1: Chọn góc quét 90° hoặc 120° (kiểm tra hợp lệ giá trị lưu trong session_state trước khi dựng widget)
    angle_options = [90, 120]
    if "angle" in st.session_state:
        st.session_state["angle"] = resolve_valid_option(st.session_state["angle"], angle_options)
    angle = int(
        st.sidebar.radio(
            "Góc quét",
            options=angle_options,
            format_func=lambda a: f"{a}°",
            key="angle",
            horizontal=True,
        )
    )

    # R2 / R3: Chọn nguồn dữ liệu (Lát mẫu hoặc Tải .npy) — kiểm tra hợp lệ trước khi dựng widget
    source_options = ["Lát mẫu", "Tải .npy"]
    if "source_mode" in st.session_state:
        st.session_state["source_mode"] = resolve_valid_option(st.session_state["source_mode"], source_options)
    source_mode = st.sidebar.radio(
        "Nguồn",
        options=source_options,
        key="source_mode",
        horizontal=True,
    )

    selected_ref: Optional[SampleRef] = None
    uploaded_file = None

    if source_mode == "Lát mẫu":
        samples = list_samples(reg_cfg.samples_root, angle)
        patients = sorted({s.patient_id for s in samples})
        if patients:
            # Khóa widget bệnh nhân gắn theo góc quét để tránh xung đột trạng thái khi đổi góc
            patient_key = patient_widget_key(angle)
            st.session_state[patient_key] = resolve_valid_option(
                st.session_state.get(patient_key),
                patients,
            )
            patient_id = st.sidebar.selectbox("Bệnh nhân", options=patients, key=patient_key)
            patient_samples = [s for s in samples if s.patient_id == patient_id]

            # Dùng file_stem (chuỗi duy nhất) làm giá trị option; format_func chỉ tra nhãn tiếng Việt chuẩn (P1-1)
            file_stems = [s.file_stem for s in patient_samples]
            stem_to_ref = {s.file_stem: s for s in patient_samples}
            stem_to_label = {
                s.file_stem: format_slice_label(idx, s.slice_idx)
                for idx, s in enumerate(patient_samples)
            }
            # Khóa widget lát cắt gắn theo cặp (góc, bệnh nhân) và xác thực trước khi dựng widget
            slice_key = slice_widget_key(angle, patient_id)
            st.session_state[slice_key] = resolve_valid_option(
                st.session_state.get(slice_key),
                file_stems,
            )

            selected_stem = st.sidebar.selectbox(
                "Lát cắt",
                options=file_stems,
                format_func=lambda stem: stem_to_label.get(stem, str(stem)),
                key=slice_key,
            )
            # Nút ◀ / ▶ thao tác trực tiếp trên danh sách file_stem của đúng khóa ngữ cảnh
            col_prev, col_next = st.sidebar.columns(2)
            col_prev.button(
                "◀ Trước",
                on_click=_step_slice,
                args=(slice_key, file_stems, -1),
                key="slice_prev",
            )
            col_next.button(
                "Sau ▶",
                on_click=_step_slice,
                args=(slice_key, file_stems, 1),
                key="slice_next",
            )
            selected_ref = stem_to_ref[resolve_valid_option(selected_stem, file_stems)]
        else:
            st.sidebar.warning(
                f"Chưa có lát mẫu góc {angle}° trong '{reg_cfg.samples_root}'. "
                "Vui lòng kéo dữ liệu mẫu (S1) hoặc chuyển sang chế độ 'Tải .npy'."
            )
    else:
        uploaded_file = st.sidebar.file_uploader(
            "Tải lên sinogram (.npy)",
            type=["npy"],
            key="uploaded_sino",
        )

    # R10: Hộp chọn phương pháp; khóa LEARN/SOLAR nếu ckpt: null
    st.sidebar.subheader("Phương pháp")
    angle_entries = reg_cfg.angles.get(angle, {})
    learn_entry = angle_entries.get("LEARN")
    solar_entry = angle_entries.get("SOLAR_DualMamba")

    learn_avail = learn_entry is not None and learn_entry.is_available
    solar_avail = solar_entry is not None and solar_entry.is_available

    use_fbp = st.sidebar.checkbox(method_display_name("FBP"), value=True, key="method_fbp")
    use_learn = st.sidebar.checkbox(
        method_display_name("LEARN"),
        value=learn_avail,
        disabled=not learn_avail,
        key="method_learn",
    )
    use_solar = st.sidebar.checkbox(
        method_display_name("SOLAR_DualMamba"),
        value=solar_avail,
        disabled=not solar_avail,
        key="method_solar",
    )

    # R9: Chọn thiết bị (auto / cpu)
    device_choice = st.sidebar.radio(
        "Thiết bị",
        options=["auto", "cpu"],
        key="device",
        horizontal=True,
    )

    # R12: Thiết lập phóng to vùng quan tâm (ROI) đồng bộ trên mọi ảnh
    st.sidebar.subheader("Vùng quan tâm (ROI)")
    enable_roi = st.sidebar.checkbox("Phóng to ROI", value=False, key="enable_roi")
    roi_x = int(
        st.sidebar.number_input(
            "Tọa độ x", min_value=0, max_value=240, value=80, step=8, key="roi_x", disabled=not enable_roi
        )
    )
    roi_y = int(
        st.sidebar.number_input(
            "Tọa độ y", min_value=0, max_value=240, value=80, step=8, key="roi_y", disabled=not enable_roi
        )
    )
    roi_size = int(
        st.sidebar.number_input(
            "Kích thước ROI", min_value=16, max_value=128, value=64, step=8, key="roi_size", disabled=not enable_roi
        )
    )

    run_clicked = st.sidebar.button("Tái tạo", type="primary", key="reconstruct_btn")
    # P0-6: Nút nạp trước và warm-up cả 4 mô hình qua _cached_load_model
    preload_clicked = st.sidebar.button("Nạp trước mô hình", key="preload_models_btn")

    return {
        "angle": angle,
        "source_mode": source_mode,
        "selected_ref": selected_ref,
        "uploaded_file": uploaded_file,
        "selected_methods": {
            "FBP": use_fbp,
            "LEARN": use_learn and learn_avail,
            "SOLAR_DualMamba": use_solar and solar_avail,
        },
        "angle_entries": angle_entries,
        "device_choice": device_choice,
        "roi": (enable_roi, roi_x, roi_y, roi_size),
        "run_clicked": run_clicked,
        "preload_clicked": preload_clicked,
    }


def _collect_preload_targets(reg_cfg: RegistryConfig) -> list[tuple[int, str, ModelEntry]]:
    """
    Thu thập danh sách có thứ tự tất cả các mô hình khả dụng (90°/120° x LEARN/SOLAR_DualMamba)
    trong registry để nạp trước và warm-up (P0-6).
    """
    # Danh sách các bộ (góc, tên_phương_pháp, cấu_hình_mô_hình)
    targets: list[tuple[int, str, ModelEntry]] = []
    # Duyệt lần lượt theo thứ tự cố định 90° rồi 120°
    for angle in (90, 120):
        # Lấy bảng mô hình của góc quét hiện tại
        angle_entries = reg_cfg.angles.get(angle, {})
        # Duyệt hai mô hình học sâu LEARN và SOLAR_DualMamba
        for method_name in ("LEARN", "SOLAR_DualMamba"):
            # Lấy mục cấu hình nếu tồn tại và sẵn sàng checkpoint/stub
            entry = angle_entries.get(method_name)
            if entry is not None and entry.is_available:
                # Thêm vào danh sách nạp trước
                targets.append((angle, method_name, entry))
    # Trả về danh sách đầy đủ
    return targets


def _is_stub_registry(reg_cfg: RegistryConfig) -> bool:
    """
    Kiểm tra xem registry hiện tại có chứa mô hình stub hay không (tránh tự nạp trước trong stub).
    """
    # Duyệt toàn bộ mục trong mọi góc quét
    for angle_entries in reg_cfg.angles.values():
        for entry in angle_entries.values():
            # Trả về True ngay khi phát hiện ít nhất một mục stub
            if entry.stub:
                return True
    # Không có mục stub nào -> đây là registry mô hình thật
    return False


def _preload_all_models(reg_cfg: RegistryConfig, device_str: str) -> int:
    """
    Nạp và warm-up toàn bộ mô hình khả dụng (4 mô hình trên cấu hình bảo vệ) qua _cached_load_model,
    hiển thị tiến độ trực quan trên giao diện Streamlit (P0-6).
    """
    # Lấy danh sách mô hình cần nạp trước
    targets = _collect_preload_targets(reg_cfg)
    # Nếu không có mô hình nào khả dụng thì trả về 0
    if not targets:
        return 0

    # Tensor giả lập đúng kích thước chuẩn để kích hoạt biên dịch/warm-up CUDA kernel
    dummy_sino = torch.zeros((1, 1, 64, 512), dtype=torch.float32)  # (1, 1, 64, 512)
    dummy_fbp = torch.zeros((1, 1, 256, 256), dtype=torch.float32)  # (1, 1, 256, 256)
    # Thanh tiến độ tổng thể từ 0.0 tới 1.0
    progress_bar = st.progress(0.0, text="Đang chuẩn bị nạp trước các mô hình...")
    # Duyệt từng mô hình kèm chỉ số bước
    for idx, (angle, method_name, entry) in enumerate(targets, start=1):
        # Tên hiển thị thân thiện khớp khóa luận (SOLAR v2-F thay cho SOLAR_DualMamba)
        disp_name = method_display_name(method_name)
        # Cập nhật thông điệp tiến độ trước khi nạp mô hình
        progress_bar.progress(
            (idx - 1) / len(targets),
            text=f"Đang nạp và warm-up {disp_name} ({angle}°) [{idx}/{len(targets)}]...",
        )
        # Nạp và lưu đệm mô hình qua đúng _cached_load_model để tái sử dụng khi bấm Tái tạo
        model = _cached_load_model(
            cls_ref=str(entry.cls),
            ckpt_str=str(entry.ckpt) if entry.ckpt is not None else None,
            sha256=entry.sha256,
            stub=entry.stub,
            overrides_items=tuple(sorted((entry.overrides or {}).items())),
            train_job=entry.train_job,
            test_job=entry.test_job,
            angle=angle,
            device_str=device_str,
        )
        # Chạy warm-up một lượt (không đổi đường suy luận của mô hình)
        run_method(method_name, model, dummy_sino, dummy_fbp, device=device_str, angle=angle)
        # Cập nhật tiến độ hoàn thành cho mô hình vừa nạp
        progress_bar.progress(
            idx / len(targets),
            text=f"Đã nạp trước {disp_name} ({angle}°) [{idx}/{len(targets)}].",
        )
    # Xóa thanh tiến độ tạm sau khi nạp xong toàn bộ để giao diện gọn gàng
    progress_bar.empty()
    # Trả về số mô hình đã nạp trước thành công
    return len(targets)


def _execute_reconstruction(reg_cfg: RegistryConfig, state: dict[str, Any]) -> Optional[dict[str, Any]]:
    """
    Thực thi suy luận cho các phương pháp đã chọn và đóng gói kết quả hiển thị.
    """
    angle = state["angle"]
    source_mode = state["source_mode"]
    device_str = str(resolve_device(state["device_choice"]))
    angle_entries = state["angle_entries"]

    gt_tensor: Optional[torch.Tensor] = None
    sino_tensor: torch.Tensor
    fbp_tensor: Optional[torch.Tensor] = None
    sample_stem: Optional[str] = None

    if source_mode == "Lát mẫu":
        ref: Optional[SampleRef] = state["selected_ref"]
        if ref is None:
            st.error("Không có lát mẫu nào được chọn để tái tạo.")
            return None
        sample_stem = ref.file_stem
        gt_tensor, sino_tensor, fbp_tensor = load_sample(reg_cfg.samples_root, angle, ref.file_stem)
    else:
        try:
            sino_tensor = load_uploaded_sinogram(state["uploaded_file"])  # (1, 1, 64, 512)
        except ValueError as err:
            st.error(str(err))
            return None

    results: dict[str, Result] = {}
    for method in DISPLAY_METHODS:
        if not state["selected_methods"][method]:
            continue

        if source_mode == "Lát mẫu" and sample_stem is not None:
            entry = angle_entries.get(method)
            cached = _cached_sample_inference(
                method=method,
                angle=angle,
                file_stem=sample_stem,
                samples_root_str=str(reg_cfg.samples_root),
                device_str=device_str,
                cls_ref=str(entry.cls) if entry else "",
                ckpt_str=str(entry.ckpt) if (entry and entry.ckpt is not None) else None,
                sha256=entry.sha256 if entry else None,
                stub=entry.stub if entry else False,
                overrides_items=tuple(sorted((entry.overrides or {}).items())) if entry else (),
                train_job=entry.train_job if entry else None,
                test_job=entry.test_job if entry else None,
            )
            results[method] = Result(
                image=torch.from_numpy(cached["image"]).float(),
                sino_restored=(
                    torch.from_numpy(cached["sino_restored"]).float()
                    if cached["sino_restored"] is not None
                    else None
                ),
                seconds=float(cached["seconds"]),
                device_name=str(cached["device_name"]),
            )
        else:
            # Chế độ tải lên .npy: tuyệt đối không cache kết quả
            fbp_op = _cached_fbp_op(angle=angle, device_str=device_str)
            model = None
            if method != "FBP":
                entry = angle_entries[method]
                model = _cached_load_model(
                    cls_ref=str(entry.cls),
                    ckpt_str=str(entry.ckpt) if entry.ckpt is not None else None,
                    sha256=entry.sha256,
                    stub=entry.stub,
                    overrides_items=tuple(sorted((entry.overrides or {}).items())),
                    train_job=entry.train_job,
                    test_job=entry.test_job,
                    angle=angle,
                    device_str=device_str,
                )
            results[method] = run_method(
                method=method,
                model=model,
                sino=sino_tensor,
                fbp_u=fbp_tensor,
                device=device_str,
                angle=angle,
                fbp_op=fbp_op,
            )

    return {
        "angle": angle,
        "source_mode": source_mode,
        "gt": gt_tensor,
        "sino": sino_tensor,
        "results": results,
    }


def _render_results(payload: dict[str, Any], state: dict[str, Any]) -> None:
    """
    Hiển thị sinogram, ảnh tái tạo [0, 1], ROI zoom, bản đồ sai số và bảng metric.
    """
    gt_tensor: Optional[torch.Tensor] = payload["gt"]
    sino_tensor: torch.Tensor = payload["sino"]
    results: dict[str, Result] = payload["results"]
    angle_entries: dict[str, ModelEntry] = state["angle_entries"]
    enable_roi, roi_x, roi_y, roi_size = state["roi"]

    # Cảnh báo rõ ràng ở đầu vùng kết quả khi thiết bị thực tế là CPU (P0-2)
    resolved_dev = resolve_device(state["device_choice"])
    is_cpu = resolved_dev.type == "cpu"
    if is_cpu:
        st.warning(CPU_WARNING_MESSAGE)

    # 1. Hàng Sinogram (R4 + R11: Sinogram đầu vào và Sinogram SOLAR phục hồi)
    st.subheader("Miền chiếu (Sinogram 64×512)")
    solar_res = results.get("SOLAR_DualMamba")
    sino_cols = st.columns(2)
    with sino_cols[0]:
        fig_in = _plot_heatmap(
            sino_tensor.squeeze().cpu().numpy(),
            title="Sinogram đầu vào (64×512)",
            cmap="gray",
        )
        st.pyplot(fig_in, width="stretch")
        plt.close(fig_in)

    with sino_cols[1]:
        solar_disp = method_display_name("SOLAR_DualMamba")
        if solar_res is not None and solar_res.sino_restored is not None:
            fig_rest = _plot_heatmap(
                solar_res.sino_restored.squeeze().cpu().numpy(),
                title=f"Sinogram {solar_disp} phục hồi (64×512)",
                cmap="gray",
            )
            st.pyplot(fig_rest, width="stretch")
            plt.close(fig_rest)
        else:
            solar_entry = angle_entries.get("SOLAR_DualMamba")
            if solar_entry is None or not solar_entry.is_available:
                st.info(f"{solar_disp}: Chưa có checkpoint")
            else:
                st.caption(f"Không hiển thị sinogram phục hồi (chưa chạy {solar_disp}).")

    # 2. Hàng ảnh tái tạo (R4 + R10): hiển thị trên cùng cửa sổ [0, 1]
    st.subheader("Ảnh tái tạo (cửa sổ hiển thị [0, 1])")
    has_gt = gt_tensor is not None
    col_labels = (["Gốc"] if has_gt else []) + list(DISPLAY_METHODS)
    img_cols = st.columns(len(col_labels))

    display_arrays: dict[str, np.ndarray] = {}
    for col, label in zip(img_cols, col_labels):
        with col:
            if label == "Gốc" and gt_tensor is not None:
                gt_disp = clip_for_display(gt_tensor.squeeze().cpu().numpy())  # (256, 256)
                display_arrays["Gốc"] = gt_disp
                st.image(gt_disp, caption="Gốc", clamp=True, width="stretch")
                continue

            disp_label = method_display_name(label)
            entry = angle_entries.get(label)
            if label in ("LEARN", "SOLAR_DualMamba") and (entry is None or not entry.is_available):
                st.markdown(f"**{disp_label}**")
                st.info("Chưa có checkpoint")
                continue

            res = results.get(label)
            if res is None:
                st.markdown(f"**{disp_label}**")
                st.caption("Không được chọn.")
                continue

            # Cắt cửa sổ [0, 1] CHỈ khi hiển thị ảnh (metric vẫn dùng res.image thô)
            pred_disp = clip_for_display(res.image.squeeze().cpu().numpy())  # (256, 256)
            display_arrays[label] = pred_disp
            st.image(pred_disp, caption=disp_label, clamp=True, width="stretch")

    # 3. Hàng phóng to vùng quan tâm ROI (R12) tại cùng tọa độ (x, y, size)
    if enable_roi and display_arrays:
        x0 = max(0, min(255, roi_x))
        y0 = max(0, min(255, roi_y))
        x1 = min(256, x0 + roi_size)
        y1 = min(256, y0 + roi_size)
        st.subheader(f"Phóng to ROI (x={x0}:{x1}, y={y0}:{y1})")
        roi_cols = st.columns(len(col_labels))
        for col, label in zip(roi_cols, col_labels):
            with col:
                if label in display_arrays:
                    disp_label = "Gốc" if label == "Gốc" else method_display_name(label)
                    crop = display_arrays[label][y0:y1, x0:x1]
                    st.image(crop, caption=f"ROI — {disp_label}", clamp=True, width="stretch")

    # 4. Hàng bản đồ sai số |ảnh - gốc| dùng chung thang màu vmax (R5)
    if has_gt and gt_tensor is not None and results:
        st.subheader("Bản đồ sai số tuyệt đối |ảnh − gốc| (cùng thang màu)")
        raw_preds = {m: r.image for m, r in results.items()}
        err_maps, vmax = compute_error_maps(raw_preds, gt_tensor)
        vmax_safe = max(vmax, 1e-8)

        err_cols = st.columns(len(col_labels))
        for col, label in zip(err_cols, col_labels):
            with col:
                if label == "Gốc":
                    st.caption(f"Thang màu chung: [0.0000, {vmax:.4f}]")
                elif label in err_maps:
                    disp_label = method_display_name(label)
                    fig_err = _plot_heatmap(
                        err_maps[label],
                        title=f"|{disp_label} − Gốc|",
                        cmap="hot",
                        vmin=0.0,
                        vmax=vmax_safe,
                        aspect="equal",
                    )
                    st.pyplot(fig_err, width="stretch")
                    plt.close(fig_err)

    # 5. Bảng định lượng PSNR / SSIM / RMSE và thời gian suy luận (R6, R7)
    st.subheader("Bảng chỉ số định lượng lát hiện tại và thời gian suy luận")
    # P0-2: Nhắc lại cảnh báo CPU ngay phía trên bảng độ đo khi thiết bị thực tế là CPU
    if is_cpu:
        st.warning(CPU_WARNING_MESSAGE)
    table_rows = []
    for method in DISPLAY_METHODS:
        if method not in results:
            continue
        res = results[method]
        if has_gt and gt_tensor is not None:
            # Tính metric trên ảnh thô chưa clip của mô hình (R6)
            m = slice_metrics(res.image, gt_tensor)
            psnr_str = _format_psnr(m["psnr"])
            ssim_str = f"{m['ssim']:.4f}"
            rmse_str = f"{m['rmse']:.6f}"
        else:
            psnr_str = "—"
            ssim_str = "—"
            rmse_str = "—"

        table_rows.append(
            {
                "Phương pháp": method_display_name(method),
                "PSNR (dB)": psnr_str,
                "SSIM": ssim_str,
                "RMSE": rmse_str,
                "Thời gian (s)": f"{res.seconds:.4f}",
                "Thiết bị": res.device_name,
            }
        )

    df = pd.DataFrame(
        table_rows,
        columns=["Phương pháp", "PSNR (dB)", "SSIM", "RMSE", "Thời gian (s)", "Thiết bị"],
    )
    st.dataframe(df, hide_index=True, width="stretch")
    # P0-2: Hiển thị thiết bị thực tế và backend ASTRA ngay dưới bảng độ đo
    astra_backend = "astra_cuda" if resolved_dev.type == "cuda" else "astra_cpu"
    actual_dev_label = (
        str(torch.cuda.get_device_name(resolved_dev)) if resolved_dev.type == "cuda" else "CPU"
    )
    st.caption(f"Thiết bị thực tế: {actual_dev_label} · Backend ASTRA: {astra_backend}.")
    # P0-4: Ghi chú phương pháp đo thời gian dưới bảng độ đo (không so với độ trễ HPC-UIT)
    st.caption("Thời gian là một lần chạy sau warm-up, có đồng bộ CUDA; không so sánh với độ trễ HPC-UIT ở Chương 5.")


def main() -> None:
    """
    Điểm chạy chính của ứng dụng Streamlit LA-CT Viewer.
    """
    st.set_page_config(page_title="LA-CT Viewer", layout="wide")
    st.title("LA-CT Viewer — Minh họa Tái tạo Ảnh CT Góc Giới Hạn")

    reg_path = _resolve_registry_path()
    reg_cfg = load_registry_config(reg_path)
    state = _render_sidebar(reg_cfg)

    # Cảnh báo bắt buộc ở chế độ tải lên (R3 / T-UI2)
    if state["source_mode"] == "Tải .npy":
        st.warning("Sinogram không ghi góc quét; hãy chắc chắn đã chọn đúng góc.")

    # Phân giải thiết bị thực tế và tập phương pháp đang chọn để đưa vào run_key (P0-5)
    resolved_device_str = str(resolve_device(state["device_choice"]))
    # P0-6: Tự động nạp trước 4 mô hình thật trên GPU ở lần mở đầu phiên (ngoài pytest),
    # hoặc khi người dùng chủ động bấm nút "Nạp trước mô hình".
    preload_key = (str(reg_path), resolved_device_str)
    disable_auto_preload = os.environ.get("LA_CT_DISABLE_AUTO_PRELOAD", "").strip() == "1"
    in_pytest = "PYTEST_CURRENT_TEST" in os.environ
    should_auto_preload = (
        not disable_auto_preload
        and not in_pytest
        and not _is_stub_registry(reg_cfg)
        and torch.cuda.is_available()
        and resolved_device_str.startswith("cuda")
        and st.session_state.get("models_preloaded_for") != preload_key
    )
    if state["preload_clicked"] or should_auto_preload:
        # Thực thi nạp và warm-up các mô hình với thanh tiến độ
        preloaded_count = _preload_all_models(reg_cfg, device_str=resolved_device_str)
        # Ghi nhận đã nạp trước cho cặp (registry, device) hiện tại để không lặp lại mỗi lần rerun
        st.session_state["models_preloaded_for"] = preload_key
        st.session_state["models_preloaded_count"] = preloaded_count
    # Hiển thị trạng thái ngắn gọn ở thanh bên nếu đã nạp trước mô hình thành công
    if st.session_state.get("models_preloaded_for") == preload_key:
        pre_n = int(st.session_state.get("models_preloaded_count", 0))
        if pre_n > 0:
            st.sidebar.caption(f"Đã nạp trước {pre_n} mô hình trên {resolved_device_str.upper()}.")

    selected_methods_key = tuple(
        method for method in DISPLAY_METHODS if state["selected_methods"].get(method)
    )
    run_key = (
        state["angle"],
        state["source_mode"],
        state["selected_ref"].file_stem if state["selected_ref"] else None,
        resolved_device_str,
        selected_methods_key,
    )

    # Cờ theo dõi trường hợp kết quả cũ vừa bị xóa vì người dùng đổi lựa chọn
    stale_result_cleared = False
    if state["run_clicked"]:
        payload = _execute_reconstruction(reg_cfg, state)
        if payload is not None:
            st.session_state["last_payload"] = payload
            st.session_state["last_run_key"] = run_key
    elif (
        state["source_mode"] == "Lát mẫu"
        and st.session_state.get("last_run_key") == run_key
        and "last_payload" in st.session_state
    ):
        payload = st.session_state["last_payload"]
    else:
        # Khóa chạy đã thay đổi: xóa kết quả cũ khỏi session_state để tránh hiển thị số/thiết bị sai
        if "last_payload" in st.session_state or "last_run_key" in st.session_state:
            st.session_state.pop("last_payload", None)
            st.session_state.pop("last_run_key", None)
            stale_result_cleared = True
        payload = None

    if payload is not None:
        _render_results(payload, state)
    else:
        if stale_result_cleared:
            # Nhắc rõ người dùng bấm "Tái tạo" sau khi đổi góc, lát, thiết bị hoặc phương pháp
            st.info("Cấu hình đã thay đổi nên kết quả cũ đã được xóa. Vui lòng bấm **Tái tạo** để cập nhật.")
        else:
            st.info("Chọn góc quét, lát cắt (hoặc tải sinogram .npy) ở thanh bên trái và bấm **Tái tạo**.")
        # Hiển thị sẵn ô trạng thái nếu mô hình chưa có checkpoint (R10)
        for method_name in ("LEARN", "SOLAR_DualMamba"):
            entry = state["angle_entries"].get(method_name)
            if entry is None or not entry.is_available:
                st.caption(f"{method_display_name(method_name)}: Chưa có checkpoint")

    # R8: Luôn ghi nguồn gốc mô hình (tên checkpoint + hpc-uit:<jobid>)
    st.subheader("Nguồn gốc mô hình")
    for method_name in ("LEARN", "SOLAR_DualMamba"):
        st.markdown(_format_provenance_line(method_name, state["angle_entries"].get(method_name)))

    # §6 PLAN: Dòng liêm chính cố định ở chân trang (Chương 5: Kết quả và thảo luận)
    st.divider()
    st.caption("Kết quả trên một lát minh họa. Số liệu chính thức: Chương 5 của khóa luận.")


if __name__ == "__main__":
    main()
