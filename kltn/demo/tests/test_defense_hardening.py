"""
Bộ kiểm thử TDD (pha RED) cho đợt hoàn thiện demo bảo vệ KLTN (20261222-demo-defense-hardening).
Bao gồm các kiểm thử tái hiện lỗi trước khi sửa mã nguồn:
- T-UI5b (P0-1): Tái hiện crash ValueError tại demo/app.py:226 khi đổi bệnh nhân L058 -> L094 ở góc 120°.
- T-UI4' (P0-3): Kiểm tra chân trang tham chiếu đúng Chương 5 (không còn Chương 4).
- T-UI7 (P0-5): Kiểm tra xóa kết quả cũ khi đổi thiết bị hoặc bỏ chọn phương pháp mà chưa bấm Tái tạo.
- T-INT5 (P0-4): Kiểm tra FBP ở chế độ lát mẫu chạy toán tử thật trên GPU (> 1e-3 s) và khớp bộ đệm fbp_u.
- T-UI6 (P0-2): Kiểm tra cảnh báo khi chạy trên CPU (chọn cpu hoặc auto khi không có CUDA).
"""

import csv
import hashlib
import io
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest
import torch
import yaml

from demo.core.inference import run_method
from demo.core.registry import load_registry
from demo.core.samples import list_samples, load_sample
from demo.core.ui_helpers import (
    DISPLAY_NAMES,
    format_slice_label,
    method_display_name,
    patient_widget_key,
    resolve_valid_option,
    slice_widget_key,
    step_option,
)


# Đường dẫn thư mục gốc repo cha và tệp ứng dụng Streamlit chính
REPO_ROOT = Path(__file__).resolve().parents[2]
# Đường dẫn tuyệt đối tới demo/app.py để AppTest khởi chạy đúng bối cảnh
APP_PATH = str(REPO_ROOT / "demo" / "app.py")
# Đường dẫn thư mục dữ liệu mẫu thật phục vụ kiểm thử GPU/T-INT5 và T-UI5b
SAMPLES_ROOT = REPO_ROOT / "demo" / "samples"
# Đường dẫn tệp manifest.csv chính thức (120 dòng = 40 bộ lát mẫu x 3 tệp)
MANIFEST_PATH = SAMPLES_ROOT / "manifest.csv"
# Đường dẫn tệp cấu hình registry thật có checkpoint
MODELS_YAML = REPO_ROOT / "demo" / "config" / "models.yaml"
# Đường dẫn tệp CSV tham chiếu tự đủ phục vụ preflight và T-INT2 không có reports/
REFERENCE_METRICS_CSV = REPO_ROOT / "demo" / "config" / "reference_metrics.csv"


def _all_rendered_text(at: AppTest) -> str:
    """
    Gom toàn bộ chuỗi văn bản hiển thị trên màn hình chính để kiểm tra thông báo và chú thích.
    """
    # Danh sách gom từng mảnh văn bản từ các loại phần tử Streamlit phổ biến
    parts: list[str] = []
    # Duyệt lần lượt các nhóm phần tử hiển thị văn bản tĩnh/thông báo
    for getter in (
        at.markdown,
        at.text,
        at.caption,
        at.info,
        at.warning,
        at.error,
        at.subheader,
        at.header,
        at.title,
    ):
        # Chuyển giá trị từng phần tử về chuỗi an toàn trước khi nối
        for el in getter:
            parts.append(str(el.value))
    # Ghép các dòng văn bản bằng ký tự xuống dòng để dễ tìm kiếm chuỗi con
    return "\n".join(parts)


def _has_real_models_and_samples() -> tuple[bool, str]:
    """
    Kiểm tra xem máy hiện tại có đủ manifest.csv, models.yaml và toàn bộ tệp checkpoint thật hay không.
    Trả về cặp (sẵn_sàng, lý_do_thiếu).
    """
    # Kiểm tra tệp manifest dữ liệu mẫu
    if not MANIFEST_PATH.is_file():
        return False, "Thiếu demo/samples/manifest.csv."
    # Kiểm tra tệp YAML cấu hình registry thật
    if not MODELS_YAML.is_file():
        return False, "Thiếu demo/config/models.yaml."
    # Đọc cấu hình YAML để xác minh sự tồn tại của từng checkpoint đã khai báo
    raw_cfg = yaml.safe_load(MODELS_YAML.read_text(encoding="utf-8")) or {}
    # Duyệt qua từng góc quét (90, 120)
    for angle_items in (raw_cfg.get("angles") or {}).values():
        # Duyệt qua từng phương pháp trong góc quét hiện tại
        for entry_cfg in (angle_items or {}).values():
            # Lấy đường dẫn checkpoint tương đối hoặc tuyệt đối
            ckpt_rel = (entry_cfg or {}).get("ckpt")
            if ckpt_rel:
                # Chuẩn hóa đường dẫn checkpoint theo thư mục gốc repo cha
                ckpt_file = Path(ckpt_rel) if Path(ckpt_rel).is_absolute() else (REPO_ROOT / str(ckpt_rel))
                # Báo thiếu nếu tệp checkpoint chưa có trên đĩa
                if not ckpt_file.is_file():
                    return False, f"Thiếu tệp checkpoint thật '{ckpt_rel}'."
    # Đủ toàn bộ dữ liệu mẫu và checkpoint thật
    return True, ""


def test_t_u12_slice_option_helper():
    """
    T-U12 (P0-1): Kiểm thử đơn vị cho các hàm thuần trong demo/core/ui_helpers.py:
    giá trị lạ (chuỗi nhãn, None, số ngoài biên, bool, stem bệnh nhân khác) -> trả về phần tử đầu.
    Đồng thời kiểm tra step_option kẹp biên chặt tại [0, len(options) - 1].
    """
    # Danh sách file_stem giả lập của bệnh nhân L058
    l058_stems = [
        "L058_FD_3_1.CT.00000022",
        "L058_FD_3_1.CT.00000064",
        "L058_FD_3_1.CT.00000105",
    ]
    # Kiểm tra các giá trị không hợp lệ đều đặt lại an toàn về phần tử đầu tiên
    for weird_val in (
        None,
        "Lát 0 (slice 22)",
        "Lát 2 (chỉ số 105)",
        "L094_FD_3_1.CT.00000069",
        "",
        0,
        99,
        -1,
        True,
        object(),
    ):
        assert resolve_valid_option(weird_val, l058_stems) == l058_stems[0]

    # Giá trị hợp lệ phải được giữ nguyên
    assert resolve_valid_option(l058_stems[1], l058_stems) == l058_stems[1]

    # Kiểm tra phân biệt kiểu int và bool (tránh True khớp 1)
    assert resolve_valid_option(True, [0, 1]) == 0
    assert resolve_valid_option(1, [0, 1]) == 1

    # Danh sách rỗng phải báo ValueError rõ ràng
    with pytest.raises(ValueError):
        resolve_valid_option("x", [])

    # Kiểm tra step_option: lùi tại đầu và tiến tại cuối phải kẹp chặt biên
    assert step_option(l058_stems[0], l058_stems, -1) == l058_stems[0]
    assert step_option(l058_stems[0], l058_stems, 1) == l058_stems[1]
    assert step_option(l058_stems[-1], l058_stems, 1) == l058_stems[-1]
    assert step_option(l058_stems[-1], l058_stems, -1) == l058_stems[1]
    # Nếu giá trị hiện tại là chuỗi lạ, step_option bắt đầu từ phần tử đầu rồi mới bước
    assert step_option("Lát 2 (slice 69)", l058_stems, 1) == l058_stems[1]
    assert step_option("Lát 2 (slice 69)", l058_stems, -1) == l058_stems[0]

    # Kiểm tra tạo khóa ngữ cảnh rõ ràng và không đụng nhau
    assert patient_widget_key(90) == "patient_90"
    assert patient_widget_key(120) == "patient_120"
    assert slice_widget_key(90, "L058") != slice_widget_key(120, "L058")
    assert slice_widget_key(120, "L058") != slice_widget_key(120, "L094")


def test_t_ui5_state_transition_matrix(monkeypatch):
    """
    T-UI5 (P0-1): Ma trận chuyển trạng thái đầy đủ trên dữ liệu mẫu và models.yaml thật:
    với mỗi góc {90, 120} x mỗi bệnh nhân (4) x lát {đầu, cuối}:
    chọn lát -> đổi sang từng bệnh nhân khác -> bấm ◀ và ▶ ở biên -> đổi góc ->
    đổi nguồn 'Lát mẫu' <-> 'Tải .npy' -> quay lại.
    Mỗi bước assert at.exception rỗng, lát thuộc đúng (góc, bệnh nhân), nhãn khớp file_stem.
    """
    ready, reason = _has_real_models_and_samples()
    if not ready:
        pytest.skip(reason)

    # Dùng models.yaml thật (4 bệnh nhân x 5 lát x 2 góc)
    monkeypatch.delenv("DEMO_REGISTRY", raising=False)
    at = AppTest.from_file(APP_PATH, default_timeout=60)
    at.run()
    assert not at.exception

    # Tiền tải danh sách mẫu hợp lệ theo từng (góc, bệnh nhân)
    samples_by_angle = {ang: list_samples(SAMPLES_ROOT, ang) for ang in (90, 120)}
    patients_by_angle = {
        ang: sorted({s.patient_id for s in samples_by_angle[ang]}) for ang in (90, 120)
    }
    assert all(len(patients_by_angle[ang]) == 4 for ang in (90, 120))

    # Duyệt toàn bộ ma trận góc x bệnh nhân x lát (đầu/cuối)
    for angle in (90, 120):
        other_angle = 120 if angle == 90 else 90
        patients = patients_by_angle[angle]

        for patient_id in patients:
            p_samples = [s for s in samples_by_angle[angle] if s.patient_id == patient_id]
            p_stems = [s.file_stem for s in p_samples]
            p_key = patient_widget_key(angle)
            s_key = slice_widget_key(angle, patient_id)

            for pos_idx in (0, len(p_stems) - 1):
                # 1. Chọn góc, nguồn 'Lát mẫu', bệnh nhân và lát đầu/cuối
                at.radio(key="angle").set_value(angle).run()
                assert not at.exception
                at.radio(key="source_mode").set_value("Lát mẫu").run()
                assert not at.exception
                at.selectbox(key=p_key).set_value(patient_id).run()
                assert not at.exception
                target_stem = p_stems[pos_idx]
                at.selectbox(key=s_key).set_value(target_stem).run()
                assert not at.exception

                # Xác nhận giá trị lát đúng stem và nhãn hiển thị khớp slice_idx của stem đó
                sb = at.selectbox(key=s_key)
                assert sb.value == target_stem
                assert sb.value in p_stems
                expected_slice_idx = p_samples[pos_idx].slice_idx
                assert f"Lát {pos_idx} " in sb.options[pos_idx]
                assert f"{expected_slice_idx})" in sb.options[pos_idx]

                # 2. Kiểm tra bấm ◀ ở biên đầu và ▶ ở biên cuối không vượt biên
                if pos_idx == 0:
                    at.button(key="slice_prev").click().run()
                    assert not at.exception
                    assert at.selectbox(key=s_key).value == p_stems[0]
                    at.button(key="slice_next").click().run()
                    assert not at.exception
                    assert at.selectbox(key=s_key).value == p_stems[1]
                    at.button(key="slice_prev").click().run()
                    assert not at.exception
                    assert at.selectbox(key=s_key).value == p_stems[0]
                else:
                    at.button(key="slice_next").click().run()
                    assert not at.exception
                    assert at.selectbox(key=s_key).value == p_stems[-1]
                    at.button(key="slice_prev").click().run()
                    assert not at.exception
                    assert at.selectbox(key=s_key).value == p_stems[-2]
                    at.button(key="slice_next").click().run()
                    assert not at.exception
                    assert at.selectbox(key=s_key).value == p_stems[-1]

                # 3. Đổi sang từng bệnh nhân khác trong cùng góc
                for other_pid in patients:
                    if other_pid == patient_id:
                        continue
                    other_stems = [
                        s.file_stem for s in samples_by_angle[angle] if s.patient_id == other_pid
                    ]
                    other_s_key = slice_widget_key(angle, other_pid)
                    at.selectbox(key=p_key).set_value(other_pid).run()
                    assert not at.exception
                    assert at.selectbox(key=other_s_key).value in other_stems

                # 4. Đổi góc sang góc còn lại rồi kiểm tra bệnh nhân và lát hợp lệ
                at.radio(key="angle").set_value(other_angle).run()
                assert not at.exception
                oa_p_key = patient_widget_key(other_angle)
                oa_pid = at.selectbox(key=oa_p_key).value
                assert oa_pid in patients_by_angle[other_angle]
                oa_stems = [
                    s.file_stem for s in samples_by_angle[other_angle] if s.patient_id == oa_pid
                ]
                assert at.selectbox(key=slice_widget_key(other_angle, oa_pid)).value in oa_stems

                # 5. Đổi nguồn 'Lát mẫu' <-> 'Tải .npy' rồi quay lại
                at.radio(key="source_mode").set_value("Tải .npy").run()
                assert not at.exception
                at.radio(key="source_mode").set_value("Lát mẫu").run()
                assert not at.exception
                assert at.selectbox(key=slice_widget_key(other_angle, oa_pid)).value in oa_stems


def test_t_ui5b_patient_switch_crash_repro(monkeypatch, stub_registry_yaml: Path):
    """
    T-UI5b (P0-1): Tái hiện đúng thao tác gây crash trong báo cáo cũ (2026-12-17):
    chọn góc 120° -> chọn bệnh nhân L058 -> chọn lát -> đổi sang bệnh nhân L094.
    Cũng kiểm tra tiêm trực tiếp chuỗi nhãn cũ 'Lát 2 (slice 69)' vào session_state không gây crash.
    """
    # --- Phần 1: Kịch bản đúng báo cáo cũ với models.yaml thật (120°, L058 -> L094 -> L107) ---
    ready, reason = _has_real_models_and_samples()
    if not ready:
        # Bỏ qua nếu môi trường thiếu dữ liệu mẫu hoặc checkpoint thật
        pytest.skip(reason)

    # Xóa biến môi trường DEMO_REGISTRY để dùng models.yaml thật
    monkeypatch.delenv("DEMO_REGISTRY", raising=False)
    # Khởi tạo AppTest với timeout đủ lớn cho môi trường nạp thật
    at_real = AppTest.from_file(APP_PATH, default_timeout=60)
    # Chạy lần đầu để dựng giao diện mặc định
    at_real.run()
    # Không được có ngoại lệ ở bước khởi động
    assert not at_real.exception, f"Lỗi khi khởi động ứng dụng: {at_real.exception}"

    # Danh sách file_stem thật ở góc 120° cho L058, L094, L107
    samples_120 = list_samples(SAMPLES_ROOT, 120)
    l058_stems = [s.file_stem for s in samples_120 if s.patient_id == "L058"]
    l094_stems = [s.file_stem for s in samples_120 if s.patient_id == "L094"]
    l107_stems = [s.file_stem for s in samples_120 if s.patient_id == "L107"]

    # Bước 1: Chọn góc quét 120°
    at_real.radio(key="angle").set_value(120).run()
    assert not at_real.exception, f"Lỗi khi đổi góc sang 120°: {at_real.exception}"

    # Bước 2: Bảo đảm nguồn là 'Lát mẫu' và chọn bệnh nhân L058
    p_key_120 = patient_widget_key(120)
    at_real.radio(key="source_mode").set_value("Lát mẫu").run()
    at_real.selectbox(key=p_key_120).set_value("L058").run()
    assert not at_real.exception, f"Lỗi khi chọn bệnh nhân L058: {at_real.exception}"

    # Bước 3: Chọn lát đầu của L058 theo file_stem
    s_key_l058 = slice_widget_key(120, "L058")
    at_real.selectbox(key=s_key_l058).set_value(l058_stems[0]).run()
    assert not at_real.exception, f"Lỗi khi chọn lát 0 của L058: {at_real.exception}"

    # Bước 4: Đổi bệnh nhân từ L058 sang L094 (bước từng gây ValueError tại app.py:226)
    s_key_l094 = slice_widget_key(120, "L094")
    at_real.selectbox(key=p_key_120).set_value("L094").run()
    assert not at_real.exception, f"Crash khi đổi bệnh nhân L058 -> L094: {at_real.exception}"
    assert at_real.selectbox(key=s_key_l094).value in l094_stems

    # Bước 5: Chọn lát 2 của L094 rồi đổi qua L058 -> L107 (chuỗi từng tái hiện đỏ ở T-E2E5)
    at_real.selectbox(key=s_key_l094).set_value(l094_stems[2]).run()
    assert not at_real.exception
    at_real.selectbox(key=p_key_120).set_value("L058").run()
    assert not at_real.exception
    at_real.selectbox(key=p_key_120).set_value("L107").run()
    assert not at_real.exception, f"Crash khi đổi nhanh L094 -> L058 -> L107: {at_real.exception}"
    assert at_real.selectbox(key=slice_widget_key(120, "L107")).value in l107_stems

    # Bước 6: Mô phỏng trạng thái nhiễm bẩn (nhãn chuỗi cũ) vào khóa L107 khi đang ở L058,
    # sau đó chuyển lại L107 để kiểm chứng app.py tự đặt lại an toàn trước khi dựng widget
    at_real.selectbox(key=p_key_120).set_value("L058").run()
    assert not at_real.exception
    at_real.session_state[slice_widget_key(120, "L107")] = "Lát 2 (slice 69)"
    at_real.selectbox(key=p_key_120).set_value("L107").run()
    assert not at_real.exception, f"Crash khi session_state chứa nhãn chuỗi cũ: {at_real.exception}"
    assert at_real.selectbox(key=slice_widget_key(120, "L107")).value == l107_stems[0]

    # --- Phần 2: Kịch bản tương đương với registry stub (120°, L058 lát cuối -> L064 chỉ có 3 lát) ---
    monkeypatch.setenv("DEMO_REGISTRY", str(stub_registry_yaml))
    at_stub = AppTest.from_file(APP_PATH, default_timeout=30)
    at_stub.run()
    assert not at_stub.exception
    # Chọn góc 120°, bệnh nhân L058, lát cuối cùng
    at_stub.radio(key="angle").set_value(120).run()
    at_stub.selectbox(key=patient_widget_key(120)).set_value("L058").run()
    l058_stub_key = slice_widget_key(120, "L058")
    at_stub.selectbox(key=l058_stub_key).set_value("L058_FD_3_1.CT.00000088").run()
    assert not at_stub.exception
    # Đổi sang bệnh nhân L064 (chỉ có 3 lát)
    at_stub.selectbox(key=patient_widget_key(120)).set_value("L064").run()
    assert not at_stub.exception, f"Crash trên stub khi đổi L058 -> L064: {at_stub.exception}"
    assert at_stub.selectbox(key=slice_widget_key(120, "L064")).value == "L064_FD_3_1.CT.00000003"


def test_t_ui4_prime_footer_chapter_5(monkeypatch, stub_registry_yaml: Path):
    """
    T-UI4' (P0-3): Chân trang phải ghi 'Chương 5' (Kết quả và thảo luận)
    và không còn ghi sai 'Chương 4' (Thiết lập thực nghiệm).
    """
    # Dùng registry stub để kiểm thử giao diện nhanh, không phụ thuộc GPU/checkpoint thật
    monkeypatch.setenv("DEMO_REGISTRY", str(stub_registry_yaml))
    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()
    assert not at.exception

    # Gom toàn bộ caption ở màn hình chính để kiểm tra dòng chân trang
    captions_text = "\n".join(str(c.value) for c in at.caption)
    # Kiểm tra chân trang phải nhắc đúng 'Chương 5'
    assert "Chương 5" in captions_text, f"Chân trang chưa ghi 'Chương 5'. Nội dung caption: {captions_text!r}"
    # Kiểm tra tuyệt đối không còn chuỗi sai 'Chương 4'
    assert "Chương 4" not in captions_text, f"Chân trang vẫn còn ghi sai 'Chương 4'. Nội dung caption: {captions_text!r}"


def test_t_ui7_stale_results_on_device_or_method_change(monkeypatch, stub_registry_yaml: Path):
    """
    T-UI7 (P0-5): Khi đã chạy Tái tạo rồi đổi thiết bị (auto -> cpu) hoặc bỏ chọn LEARN
    mà chưa bấm Tái tạo lại, bảng kết quả cũ phải biến mất và có lời nhắc bấm 'Tái tạo'.
    """
    # Dùng registry stub để kiểm thử nhanh logic xóa kết quả cũ (run_key)
    monkeypatch.setenv("DEMO_REGISTRY", str(stub_registry_yaml))
    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()
    assert not at.exception

    # Bước 1: Chạy Tái tạo lần đầu trên thiết bị 'auto' với đủ 3 phương pháp
    at.radio(key="device").set_value("auto").run()
    at.button(key="reconstruct_btn").click().run()
    assert not at.exception
    # Phải có 1 bảng kết quả gồm đủ 3 dòng (FBP, LEARN, SOLAR_DualMamba)
    assert len(at.dataframe) == 1
    assert len(at.dataframe[0].value) == 3

    # Bước 2: Đổi thiết bị sang 'cpu' mà KHÔNG bấm nút Tái tạo
    at.radio(key="device").set_value("cpu").run()
    assert not at.exception
    # Bảng kết quả cũ phải biến mất vì run_key đã đổi theo thiết bị thực tế
    assert len(at.dataframe) == 0, "Bảng kết quả cũ vẫn còn hiển thị sau khi đổi thiết bị auto -> cpu!"
    # Phải có lời nhắc người dùng bấm 'Tái tạo'
    info_text_after_dev = "\n".join(str(el.value) for el in at.info)
    assert "Tái tạo" in info_text_after_dev, (
        f"Thiếu lời nhắc bấm 'Tái tạo' sau khi đổi thiết bị. Info hiện tại: {info_text_after_dev!r}"
    )

    # Bước 3: Bấm Tái tạo lại trên 'cpu', kiểm tra cột 'Thiết bị' cập nhật đúng 'CPU'
    at.button(key="reconstruct_btn").click().run()
    assert not at.exception
    assert len(at.dataframe) == 1
    df_cpu = at.dataframe[0].value
    assert (df_cpu["Thiết bị"].astype(str) == "CPU").all(), (
        f"Cột 'Thiết bị' chưa cập nhật thành 'CPU': {df_cpu['Thiết bị'].tolist()}"
    )

    # Bước 4: Bỏ chọn LEARN mà KHÔNG bấm nút Tái tạo
    at.checkbox(key="method_learn").set_value(False).run()
    assert not at.exception
    # Bảng kết quả cũ phải biến mất vì tập phương pháp đã thay đổi
    assert len(at.dataframe) == 0, "Bảng kết quả cũ vẫn còn hiển thị sau khi bỏ chọn LEARN!"
    info_text_after_method = "\n".join(str(el.value) for el in at.info)
    assert "Tái tạo" in info_text_after_method, (
        f"Thiếu lời nhắc bấm 'Tái tạo' sau khi bỏ chọn LEARN. Info hiện tại: {info_text_after_method!r}"
    )

    # Bước 5: Bấm Tái tạo lại, kiểm tra bảng chỉ còn 2 dòng (không còn LEARN)
    at.button(key="reconstruct_btn").click().run()
    assert not at.exception
    assert len(at.dataframe) == 1
    df_no_learn = at.dataframe[0].value
    assert len(df_no_learn) == 2
    assert "LEARN" not in df_no_learn["Phương pháp"].astype(str).tolist()


def test_t_int5_real_fbp_timing_in_sample_mode():
    """
    T-INT5 (P0-4): Ở chế độ lát mẫu trên GPU (truyền cả sino và fbp_u),
    run_method('FBP', ...) phải chạy toán tử FBP thật (thời gian > 1e-3 s, không phải thời gian clone()),
    và ảnh đầu ra (1, 1, 256, 256) phải khớp bộ đệm fbp_u với sai số max|Δ| <= 1e-6.
    """
    # Bắt buộc phải có CUDA để kiểm thử thời gian và độ khớp astra_cuda
    if not torch.cuda.is_available():
        pytest.skip("Máy hiện tại không có CUDA GPU cho kiểm thử T-INT5.")
    # Bắt buộc phải có dữ liệu mẫu thật trong demo/samples/
    if not MANIFEST_PATH.is_file():
        pytest.skip("Thiếu demo/samples/manifest.csv cho kiểm thử T-INT5.")

    # Danh sách lưu các vi phạm ngưỡng độ khớp hoặc ngưỡng thời gian để báo cáo đầy đủ
    failures: list[str] = []

    # Duyệt qua cả 2 góc quét chuẩn (90° và 120°)
    for angle in (90, 120):
        # Lấy danh sách đúng 20 lát mẫu của góc hiện tại
        refs = list_samples(SAMPLES_ROOT, angle)
        assert len(refs) == 20, f"Kỳ vọng 20 lát mẫu cho góc {angle}°, thực tế có {len(refs)}."

        # Mảng thống kê thời gian chạy và sai số tuyệt đối lớn nhất trên 20 lát
        elapsed_list: list[float] = []
        max_diff_list: list[float] = []

        # Duyệt từng lát mẫu (gt, sino, fbp_u)
        for ref in refs:
            # Nạp bộ ba dữ liệu mẫu: sino (1, 1, 64, 512), fbp_u (1, 1, 256, 256)
            _, sino, fbp_u = load_sample(SAMPLES_ROOT, angle, ref.file_stem)
            # Xóa bộ đệm warm-up chỉ nếu cần kiểm chứng thực tế trên phép chạy lặp lại bình thường
            # Gọi đúng chữ ký của chế độ lát mẫu (có truyền fbp_u != None)
            res = run_method("FBP", None, sino, fbp_u, device="cuda", angle=angle)

            # Kiểm tra hình dạng tensor đầu ra (1, 1, 256, 256) và hữu hạn
            assert tuple(res.image.shape) == (1, 1, 256, 256)
            assert torch.isfinite(res.image).all()

            # Tính sai số tuyệt đối lớn nhất giữa ảnh FBP trả về và bộ đệm fbp_u
            max_abs_diff = float(torch.max(torch.abs(res.image - fbp_u)))
            max_diff_list.append(max_abs_diff)
            elapsed_list.append(float(res.seconds))

            # Kiểm tra ngưỡng khớp astra_cuda trên GPU: max|Δ| <= 1e-6
            if max_abs_diff > 1e-6:
                failures.append(
                    f"FBP {angle}° {ref.file_stem}: max|Δ|={max_abs_diff:.8e} > 1e-6"
                )
            # Kiểm tra thời gian đo là thời gian chạy toán tử thật (> 1e-3 s), không phải clone() (~0.0003 s)
            if res.seconds <= 1e-3:
                failures.append(
                    f"FBP {angle}° {ref.file_stem}: seconds={res.seconds:.6f} s <= 1e-3 s (nghi đang clone fbp_u)"
                )

        # In thống kê thật để đối chiếu log kiểm thử T-INT5
        print(
            f"[T-INT5] angle={angle}° cuda ({torch.cuda.get_device_name(0)}) n={len(refs)} "
            f"max|Δ|={max(max_diff_list):.8e} "
            f"time_min={min(elapsed_list):.6f}s time_mean={sum(elapsed_list)/len(elapsed_list):.6f}s "
            f"time_max={max(elapsed_list):.6f}s"
        )

    # Xác nhận không có vi phạm nào trong toàn bộ 40 phép đo (20 lát x 2 góc)
    assert not failures, (
        f"T-INT5 thất bại ({len(failures)} vi phạm). Mẫu đầu: " + "; ".join(failures[:6])
    )


def test_t_ui6_cpu_warning(monkeypatch, stub_registry_yaml: Path):
    """
    T-UI6 (P0-2): Kiểm tra cảnh báo rõ ràng khi thiết bị thực tế là CPU:
    1) Chọn thiết bị 'cpu' và bấm Tái tạo -> có st.warning chứa 'CPU' và 'khác số trong khóa luận'.
    2) Giả lập máy không có CUDA (torch.cuda.is_available() = False) với 'auto' -> cũng có cảnh báo tương tự.
    3) Trên máy có CUDA khi chọn 'auto' -> KHÔNG có cảnh báo CPU này.
    """
    # Dùng registry stub để kiểm thử giao diện mà không phụ thuộc tệp checkpoint thật
    monkeypatch.setenv("DEMO_REGISTRY", str(stub_registry_yaml))

    # --- Trường hợp 1: Người dùng chủ động chọn 'cpu' ---
    at_cpu = AppTest.from_file(APP_PATH, default_timeout=30)
    at_cpu.run()
    at_cpu.radio(key="device").set_value("cpu").run()
    at_cpu.button(key="reconstruct_btn").click().run()
    assert not at_cpu.exception

    # Kiểm tra có ít nhất một st.warning chứa cả 'CPU' và 'khác số trong khóa luận'
    cpu_warnings = [str(w.value) for w in at_cpu.warning]
    assert any(("CPU" in msg and "khác số trong khóa luận" in msg) for msg in cpu_warnings), (
        f"Thiếu cảnh báo CPU khi chọn thiết bị 'cpu'. Warnings hiện tại: {cpu_warnings}"
    )

    # --- Trường hợp 2: Chọn 'auto' nhưng giả lập máy không có CUDA ---
    orig_is_available = torch.cuda.is_available
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    at_auto_nocuda = AppTest.from_file(APP_PATH, default_timeout=30)
    at_auto_nocuda.run()
    at_auto_nocuda.radio(key="device").set_value("auto").run()
    at_auto_nocuda.button(key="reconstruct_btn").click().run()
    assert not at_auto_nocuda.exception

    auto_nocuda_warnings = [str(w.value) for w in at_auto_nocuda.warning]
    assert any(("CPU" in msg and "khác số trong khóa luận" in msg) for msg in auto_nocuda_warnings), (
        f"Thiếu cảnh báo CPU khi chọn 'auto' lúc không có CUDA. Warnings hiện tại: {auto_nocuda_warnings}"
    )

    # Khôi phục hàm kiểm tra CUDA gốc cho trường hợp 3
    monkeypatch.setattr(torch.cuda, "is_available", orig_is_available)

    # --- Trường hợp 3: Chọn 'auto' trên máy có CUDA -> KHÔNG được hiện cảnh báo CPU ---
    if orig_is_available():
        at_auto_cuda = AppTest.from_file(APP_PATH, default_timeout=30)
        at_auto_cuda.run()
        at_auto_cuda.radio(key="device").set_value("auto").run()
        at_auto_cuda.button(key="reconstruct_btn").click().run()
        assert not at_auto_cuda.exception

        auto_cuda_warnings = [str(w.value) for w in at_auto_cuda.warning]
        assert not any("khác số trong khóa luận" in msg for msg in auto_cuda_warnings), (
            f"Không được hiện cảnh báo CPU khi chạy 'auto' trên máy CUDA. Warnings: {auto_cuda_warnings}"
        )


def test_t_ui8_display_names_and_slice_label(monkeypatch, stub_registry_yaml: Path):
    """
    T-UI8 (P1-1): Kiểm tra giao diện thống nhất tên hiển thị 'SOLAR v2-F' với khóa luận
    (giữ nguyên khóa nội bộ 'SOLAR_DualMamba' trong registry) và nhãn lát cắt dạng 'Lát k (chỉ số n)'.
    """
    # Kiểm tra hàm thuần ánh xạ tên và định dạng nhãn lát
    assert DISPLAY_NAMES["SOLAR_DualMamba"] == "SOLAR v2-F"
    assert method_display_name("SOLAR_DualMamba") == "SOLAR v2-F"
    assert method_display_name("LEARN") == "LEARN"
    assert method_display_name("FBP") == "FBP"
    assert format_slice_label(0, 22) == "Lát 0 (chỉ số 22)"

    # Kiểm tra khóa nội bộ trong registry stub (và models.yaml thật nếu có) vẫn là 'SOLAR_DualMamba'
    reg_stub = load_registry(stub_registry_yaml)
    assert "SOLAR_DualMamba" in reg_stub[90]
    assert "SOLAR_DualMamba" in reg_stub[120]
    if MODELS_YAML.is_file():
        reg_real = load_registry(MODELS_YAML)
        assert "SOLAR_DualMamba" in reg_real[90]
        assert "SOLAR_DualMamba" in reg_real[120]

    # Khởi chạy AppTest với registry stub để kiểm tra hộp chọn, nhãn ảnh, bảng metric và provenance
    monkeypatch.setenv("DEMO_REGISTRY", str(stub_registry_yaml))
    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()
    assert not at.exception

    # 1. Nhãn checkbox phương pháp hiển thị 'SOLAR v2-F'
    assert at.checkbox(key="method_solar").label == "SOLAR v2-F"

    # 2. Mọi nhãn lát cắt trong selectbox đúng mẫu 'Lát k (chỉ số n)', không còn '(slice '
    slice_options = at.selectbox(key=slice_widget_key(90, "L058")).options
    assert len(slice_options) > 0
    for idx, label in enumerate(slice_options):
        assert re.fullmatch(rf"Lát {idx} \(chỉ số \d+\)", label), (
            f"Nhãn lát cắt sai định dạng P1-1: {label!r}"
        )
        assert "slice " not in label

    # 3. Bấm Tái tạo và kiểm tra tiêu đề ảnh, ROI, bảng metric và dòng provenance
    at.checkbox(key="enable_roi").set_value(True).run()
    at.radio(key="device").set_value("cpu").run()
    at.button(key="reconstruct_btn").click().run()
    assert not at.exception

    # Nhãn ảnh tái tạo & ROI dùng 'SOLAR v2-F', không dùng 'SOLAR_DualMamba'
    captions = [cap for img_el in at.image for cap in img_el.captions]
    assert "SOLAR v2-F" in captions
    assert "ROI — SOLAR v2-F" in captions
    assert all("SOLAR_DualMamba" not in c for c in captions)

    # Cột 'Phương pháp' trong bảng định lượng hiển thị ['FBP', 'LEARN', 'SOLAR v2-F']
    assert len(at.dataframe) == 1
    methods_col = at.dataframe[0].value["Phương pháp"].astype(str).tolist()
    assert methods_col == ["FBP", "LEARN", "SOLAR v2-F"]

    # Toàn bộ văn bản giao diện hiển thị 'SOLAR v2-F' và không lộ khóa nội bộ 'SOLAR_DualMamba'
    rendered = _all_rendered_text(at)
    assert "SOLAR v2-F" in rendered
    assert "SOLAR_DualMamba" not in rendered


def test_t_ref_reference_metrics_matches_source_csvs(tmp_path: Path):
    """
    T-REF (P0-8): Kiểm tra demo/config/reference_metrics.csv có đúng 120 dòng
    (20 lát x 2 góc x {FBP, LEARN, SOLAR_DualMamba}), khớp tuyệt đối với các CSV gốc _ssimfp64
    trong reports/hpc-uit-55p/, MD5 trong header khớp và chạy lại build_reference.py cho tệp giống hệt.
    """
    # Bỏ qua nếu không có thư mục reports/hpc-uit-55p/ (ví dụ khi chạy trên đĩa CD)
    reports_dir = REPO_ROOT / "reports" / "hpc-uit-55p"
    if not reports_dir.is_dir():
        pytest.skip("Không có thư mục reports/hpc-uit-55p/ để đối chiếu T-REF.")
    # Kiểm tra tệp tham chiếu đã được sinh sẵn trong repo demo
    assert REFERENCE_METRICS_CSV.is_file(), f"Thiếu tệp {REFERENCE_METRICS_CSV}."

    # Nhập module build_reference để tái sử dụng ánh xạ nguồn chính thức và hàm MD5
    from demo.tools.build_reference import SOURCE_CSV_BY_KEY, build_reference_csv, compute_md5

    # Đọc toàn bộ dòng văn bản của tệp reference_metrics.csv
    raw_text = REFERENCE_METRICS_CSV.read_text(encoding="utf-8")
    # Tách các dòng chú thích header bắt đầu bằng '#'
    header_comments = [line for line in raw_text.splitlines() if line.startswith("#")]
    # Tách các dòng dữ liệu CSV hợp lệ (bỏ chú thích và dòng trống)
    data_lines = [line for line in raw_text.splitlines() if line.strip() and not line.startswith("#")]

    # Kiểm tra đầu tệp có ghi mã job chính thức hpc-uit:276245
    assert any("hpc-uit:276245" in line for line in header_comments)
    # Kiểm tra MD5 từng tệp nguồn ghi trong header khớp tuyệt đối với tệp gốc
    source_md5_entries: dict[str, str] = {}
    for line in header_comments:
        # Khớp cả dòng source_csv và crosscheck_csv để xác minh đầy đủ
        match = re.match(r"^#\s*(?:source_csv|crosscheck_csv):\s*(\S+)\s*\|\s*md5=([0-9a-f]{32})", line)
        if match:
            csv_name, expected_md5 = match.group(1), match.group(2)
            source_md5_entries[csv_name] = expected_md5
            actual_md5 = compute_md5(reports_dir / csv_name)
            assert actual_md5 == expected_md5, f"MD5 không khớp cho {csv_name}: {actual_md5} != {expected_md5}"

    # Bảo đảm mọi tệp CSV nguồn chính đều được ghi nhận MD5 trong header
    for csv_name, _ in SOURCE_CSV_BY_KEY.values():
        assert csv_name in source_md5_entries, f"Thiếu MD5 của nguồn {csv_name} trong header."

    # Phân tích 120 dòng dữ liệu tham chiếu
    ref_rows = list(csv.DictReader(data_lines))
    assert len(ref_rows) == 120, f"Kỳ vọng 120 dòng tham chiếu, thực tế có {len(ref_rows)}."

    # Kiểm tra từng dòng tham chiếu khớp tuyệt đối chuỗi PSNR/SSIM/RMSE với tệp CSV gốc
    src_cache: dict[str, dict[tuple[int, str, str, int], dict[str, str]]] = {}
    for row in ref_rows:
        src_name = row["source_csv"]
        if src_name not in src_cache:
            table: dict[tuple[int, str, str, int], dict[str, str]] = {}
            with (reports_dir / src_name).open("r", encoding="utf-8") as f:
                for s_row in csv.DictReader(f):
                    if str(s_row.get("job_id", "")).strip() != "276245":
                        continue
                    key = (
                        int(float(s_row["angle"])),
                        str(s_row["method"]).strip(),
                        str(s_row["patient_id"]).strip(),
                        int(float(s_row["slice_idx"])),
                    )
                    table[key] = s_row
            src_cache[src_name] = table

        # Xác minh quy ước chỉ số: FBP từ fbp_90/fbp_120 là 0-indexed (slice_idx - 1), LEARN/SOLAR là 1-indexed
        manifest_slice_idx = int(row["slice_idx"])
        source_slice_idx = int(row["source_slice_idx"])
        if row["demo_method"] == "FBP":
            assert source_slice_idx == manifest_slice_idx - 1
        else:
            assert source_slice_idx == manifest_slice_idx

        lookup_key = (
            int(row["angle"]),
            row["method"].strip(),
            row["patient_id"].strip(),
            source_slice_idx,
        )
        assert lookup_key in src_cache[src_name], f"Không tìm thấy {lookup_key} trong {src_name}."
        orig = src_cache[src_name][lookup_key]
        # So khớp tuyệt đối cả chuỗi và giá trị số thực
        assert row["psnr"] == str(orig["psnr"]).strip()
        assert row["ssim"] == str(orig["ssim"]).strip()
        assert row["rmse"] == str(orig["rmse"]).strip()

    # Chạy lại build_reference.py sang tệp tạm và kiểm tra giống hệt từng byte
    rerun_out = tmp_path / "reference_metrics_rerun.csv"
    count, _ = build_reference_csv(REPO_ROOT, MANIFEST_PATH, rerun_out)
    assert count == 120
    assert rerun_out.read_bytes() == REFERENCE_METRICS_CSV.read_bytes(), (
        "Chạy lại build_reference.py không tạo tệp giống hệt reference_metrics.csv."
    )


def test_t_int2_ref_fallback_without_reports():
    """
    T-INT2-REF (P0-8): Kiểm tra T-INT2 vẫn chạy đầy đủ (không skip) và PASS
    bằng demo/config/reference_metrics.csv khi bật LA_CT_FORCE_REFERENCE_CSV=1.
    """
    # Bỏ qua nếu thiếu dữ liệu mẫu hoặc checkpoint thật
    ready, reason = _has_real_models_and_samples()
    if not ready:
        pytest.skip(reason)
    # Kiểm tra tệp tham chiếu đã tồn tại
    assert REFERENCE_METRICS_CSV.is_file(), f"Thiếu tệp {REFERENCE_METRICS_CSV}."

    # Sao chép môi trường hiện tại và bật cờ ép dùng reference_metrics.csv
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_ROOT)
    env["LA_CT_FORCE_REFERENCE_CSV"] = "1"
    # Chạy pytest con chỉ cho 4 ca test T-INT2 và thu toàn bộ stdout
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            str(REPO_ROOT / "demo" / "tests" / "test_integration.py"),
            "-k",
            "test_t_int2_matches_official_test_job_csv",
            "-q",
            "-s",
            "-rs",
        ],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    # In log gọn nếu có lỗi để dễ truy vết nguyên nhân
    combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
    assert proc.returncode == 0, f"T-INT2-REF thất bại (rc={proc.returncode}):\n{combined}"
    # Bảo đảm không có ca nào bị skip và nhật ký xác nhận đọc từ reference_metrics.csv
    assert "skipped" not in combined.lower(), f"T-INT2-REF bị skip ngoài ý muốn:\n{combined}"
    assert "4 passed" in combined, f"Kỳ vọng đủ 4 ca T-INT2 PASS:\n{combined}"
    assert "reference_metrics.csv" in combined, f"T-INT2 không dùng reference_metrics.csv:\n{combined}"


def test_t_ui2_prime_upload_examples_and_invalid_files(monkeypatch, stub_registry_yaml: Path):
    """
    T-UI2' (P1-2): Kiểm tra hai tệp .npy mẫu trong demo/samples/upload_examples/
    (khớp đúng sinogram gốc 64x512, hiện đủ 3 phương pháp, không có cột 'Gốc', có cảnh báo góc)
    và kiểm tra tải lên các tệp lỗi (64x256, 3 chiều sai (2, 64, 512), dtype object)
    đều hiện thông báo lỗi tiếng Việt rõ ràng và không có traceback.
    """
    # Thư mục chứa hai tệp sinogram mẫu phục vụ chế độ Tải .npy
    examples_dir = SAMPLES_ROOT / "upload_examples"
    # Bỏ qua nếu môi trường chưa có dữ liệu mẫu thật
    if not MANIFEST_PATH.is_file():
        pytest.skip("Thiếu demo/samples/manifest.csv cho kiểm thử T-UI2'.")

    # Dùng registry stub để chạy kiểm thử giao diện ổn định và nhanh
    monkeypatch.setenv("DEMO_REGISTRY", str(stub_registry_yaml))
    # Nhập hàm kiểm tra trực tiếp để xác minh cả tầng logic lõi lẫn tầng giao diện AppTest
    from demo.core.upload import load_uploaded_sinogram

    # 1. Kiểm tra hai tệp mẫu hợp lệ ở đúng góc quét (90° và 120°)
    for angle in (90, 120):
        # Đường dẫn tệp .npy mẫu và sinogram gốc đối chiếu
        example_path = examples_dir / f"L058_00000022_{angle}.npy"
        source_path = SAMPLES_ROOT / str(angle) / "sino" / "L058_FD_3_1.CT.00000022.npy"
        # Xác nhận tệp mẫu tồn tại trên đĩa
        assert example_path.is_file(), f"Thiếu tệp mẫu tải lên: {example_path}"
        # Nạp hai mảng không cho phép pickle và xác nhận giống hệt nhau
        ex_arr = np.load(example_path, allow_pickle=False)
        src_arr = np.load(source_path, allow_pickle=False)
        assert ex_arr.shape == (64, 512)
        assert ex_arr.dtype == np.float32
        assert np.array_equal(ex_arr, src_arr.reshape(64, 512))

        # Mở giao diện AppTest ở chế độ Tải .npy với đúng góc quét
        at = AppTest.from_file(APP_PATH, default_timeout=30)
        at.run()
        at.radio(key="angle").set_value(angle).run()
        at.radio(key="source_mode").set_value("Tải .npy").run()
        at.radio(key="device").set_value("cpu").run()
        # Tải bytes thật của tệp .npy mẫu vào widget file_uploader
        at.file_uploader(key="uploaded_sino").upload(
            example_path.name,
            example_path.read_bytes(),
        ).run()
        # Bấm nút Tái tạo
        at.button(key="reconstruct_btn").click().run()
        # Tuyệt đối không có exception hay traceback
        assert not at.exception
        rendered = _all_rendered_text(at)
        assert "Traceback" not in rendered

        # Xác nhận không có cột ảnh 'Gốc' và đủ 3 phương pháp (FBP, LEARN, SOLAR v2-F)
        captions = [cap for img_el in at.image for cap in img_el.captions]
        assert "Gốc" not in captions
        for expected_cap in ("FBP", "LEARN", "SOLAR v2-F"):
            assert expected_cap in captions
        assert len(at.dataframe) == 1
        assert len(at.dataframe[0].value) == 3

        # Xác nhận có cảnh báo chọn đúng góc quét ở chế độ tải lên
        warnings_text = "\n".join(str(w.value) for w in at.warning)
        assert "góc" in warnings_text.lower()

    # 2. Chuẩn bị 3 tệp sinogram không hợp lệ: sai shape 2D, sai shape 3D, và dtype object (pickle)
    buf_2d = io.BytesIO()
    np.save(buf_2d, np.zeros((64, 256), dtype=np.float32), allow_pickle=False)
    buf_3d_bad = io.BytesIO()
    np.save(buf_3d_bad, np.zeros((2, 64, 512), dtype=np.float32), allow_pickle=False)
    buf_obj = io.BytesIO()
    np.save(buf_obj, np.array(["khong_hop_le", "object"], dtype=object), allow_pickle=True)

    # Danh sách các trường hợp tải tệp lỗi kèm từ khóa tiếng Việt kỳ vọng
    invalid_cases = [
        ("bad_shape_64x256.npy", buf_2d.getvalue(), "Kích thước"),
        ("bad_shape_3d_2x64x512.npy", buf_3d_bad.getvalue(), "Kích thước"),
        ("bad_dtype_object.npy", buf_obj.getvalue(), "pickle"),
    ]
    # Kiểm thử cả ở tầng hàm lõi load_uploaded_sinogram và qua giao diện AppTest
    for fname, raw_bytes, expected_kw in invalid_cases:
        # Tầng lõi: phải ném ValueError chứa thông báo tiếng Việt hợp lý
        with pytest.raises(ValueError) as exc_info:
            load_uploaded_sinogram(io.BytesIO(raw_bytes))
        assert expected_kw.lower() in str(exc_info.value).lower()

        # Tầng giao diện: hiện st.error tiếng Việt, không có exception hay traceback
        at_bad = AppTest.from_file(APP_PATH, default_timeout=30)
        at_bad.run()
        at_bad.radio(key="source_mode").set_value("Tải .npy").run()
        at_bad.radio(key="device").set_value("cpu").run()
        at_bad.file_uploader(key="uploaded_sino").upload(fname, raw_bytes).run()
        at_bad.button(key="reconstruct_btn").click().run()
        assert not at_bad.exception
        errors_text = "\n".join(str(e.value) for e in at_bad.error)
        assert expected_kw.lower() in errors_text.lower(), (
            f"Thông báo lỗi cho {fname} thiếu '{expected_kw}': {errors_text!r}"
        )
        assert "Traceback" not in _all_rendered_text(at_bad)
