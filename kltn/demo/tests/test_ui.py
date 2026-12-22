"""
Kiểm thử giao diện Streamlit (T-UI1..T-UI4) bằng streamlit.testing.v1.AppTest
và registry stub qua biến môi trường DEMO_REGISTRY.
"""

import io
from pathlib import Path

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest


REPO_ROOT = Path(__file__).resolve().parents[2]
APP_PATH = str(REPO_ROOT / "demo" / "app.py")


def _all_rendered_text(at: AppTest) -> str:
    """
    Gom toàn bộ văn bản hiển thị trên màn hình chính để kiểm tra thông báo và chú thích.
    """
    parts = []
    for getter in (at.markdown, at.text, at.caption, at.info, at.warning, at.error, at.subheader, at.header, at.title):
        for el in getter:
            parts.append(str(el.value))
    return "\n".join(parts)


def test_t_ui1_sample_mode_reconstruction(monkeypatch, stub_registry_yaml: Path):
    """
    T-UI1: AppTest với registry stub: chọn 90°, L058, lát 0, bấm Tái tạo ->
    không có exception; có 4 ảnh CT (Gốc, FBP, LEARN, SOLAR_DualMamba) và 1 bảng gồm 3 dòng metric.
    """
    monkeypatch.setenv("DEMO_REGISTRY", str(stub_registry_yaml))
    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()
    assert not at.exception

    # Chọn góc 90°, nguồn 'Lát mẫu', bệnh nhân L058, lát đầu (theo file_stem), thiết bị cpu
    at.radio(key="angle").set_value(90).run()
    at.radio(key="source_mode").set_value("Lát mẫu").run()
    at.selectbox(key="patient_90").set_value("L058").run()
    first_stem = at.selectbox(key="slice_90_L058").value
    assert str(first_stem).startswith("L058_")
    at.selectbox(key="slice_90_L058").set_value(first_stem).run()
    at.radio(key="device").set_value("cpu").run()

    # Bấm nút Tái tạo
    at.button(key="reconstruct_btn").click().run()
    assert not at.exception

    # Kiểm tra 4 ảnh CT chính (Gốc, FBP, LEARN, SOLAR v2-F) theo tên hiển thị P1-1
    captions = [cap for img_el in at.image for cap in img_el.captions]
    ct_captions = [c for c in captions if c in ("Gốc", "FBP", "LEARN", "SOLAR v2-F")]
    assert ct_captions == ["Gốc", "FBP", "LEARN", "SOLAR v2-F"]

    # Kiểm tra 1 bảng metric có đúng 3 dòng cho 3 phương pháp
    assert len(at.dataframe) == 1
    df = at.dataframe[0].value
    assert len(df) == 3


def test_t_ui2_upload_mode_no_gt_and_angle_warning(monkeypatch, stub_registry_yaml: Path):
    """
    T-UI2: AppTest ở chế độ tải lên với sinogram .npy hợp lệ (64, 512) ->
    không có cột 'Gốc', các cột metric hiển thị '—', có cảnh báo chọn đúng góc.
    """
    monkeypatch.setenv("DEMO_REGISTRY", str(stub_registry_yaml))
    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()

    at.radio(key="angle").set_value(90).run()
    at.radio(key="source_mode").set_value("Tải .npy").run()
    at.radio(key="device").set_value("cpu").run()

    # Tạo tệp .npy hợp lệ shape (64, 512) trong bộ nhớ và tải qua AppTest FileUploader
    rng = np.random.default_rng(77)
    sino_arr = rng.uniform(0.0, 5.0, size=(64, 512)).astype(np.float32)
    buf = io.BytesIO()
    np.save(buf, sino_arr)
    at.file_uploader(key="uploaded_sino").upload("test_sino.npy", buf.getvalue()).run()

    # Bấm Tái tạo trên CPU (FBP thật trên sinogram tải lên + LEARN/SOLAR stub)
    at.button(key="reconstruct_btn").click().run()
    assert not at.exception

    # Kiểm tra không có ảnh 'Gốc'
    captions = [cap for img_el in at.image for cap in img_el.captions]
    assert "Gốc" not in captions
    assert "FBP" in captions

    # Kiểm tra bảng metric hiển thị dấu '—' cho PSNR/SSIM/RMSE khi không có GT
    assert len(at.dataframe) == 1
    df = at.dataframe[0].value
    assert (df["PSNR (dB)"].astype(str) == "—").all()
    assert (df["SSIM"].astype(str) == "—").all()
    assert (df["RMSE"].astype(str) == "—").all()

    # Kiểm tra cảnh báo sinogram không ghi góc quét
    warnings_text = "\n".join(str(w.value) for w in at.warning)
    assert "góc" in warnings_text.lower()


def test_t_ui3_missing_solar_ckpt_disables_checkbox_and_shows_notice(
    monkeypatch, missing_solar_registry_yaml: Path
):
    """
    T-UI3: Khi SOLAR_DualMamba có ckpt: null, checkbox SOLAR bị khóa và ô kết quả hiện 'Chưa có checkpoint'.
    """
    monkeypatch.setenv("DEMO_REGISTRY", str(missing_solar_registry_yaml))
    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()
    assert not at.exception

    solar_cb = at.checkbox(key="method_solar")
    assert solar_cb.disabled is True
    assert solar_cb.value is False

    at.radio(key="device").set_value("cpu").run()
    at.button(key="reconstruct_btn").click().run()
    assert not at.exception

    rendered = _all_rendered_text(at)
    assert "Chưa có checkpoint" in rendered


def test_t_ui4_footer_and_model_provenance(monkeypatch, stub_registry_yaml: Path):
    """
    T-UI4': Chân trang chứa 'Kết quả trên một lát minh họa', tham chiếu đúng 'Chương 5'
    (không còn 'Chương 4') và dòng nguồn mô hình chứa 'hpc-uit:'.
    """
    monkeypatch.setenv("DEMO_REGISTRY", str(stub_registry_yaml))
    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()
    assert not at.exception

    rendered = _all_rendered_text(at)
    captions_text = "\n".join(str(c.value) for c in at.caption)
    assert "Kết quả trên một lát minh họa" in rendered
    assert "Chương 5" in captions_text
    assert "Chương 4" not in captions_text
    assert "hpc-uit:" in rendered


def test_ui_roi_zoom_and_default_registry(monkeypatch, stub_registry_yaml: Path):
    """
    Kiểm tra bật ROI zoom (R12) hiển thị ảnh phóng to cùng vùng trên mọi cột
    và app khởi động an toàn với config/models.yaml mặc định (khi tất cả ckpt: null).
    """
    # 1. Kiểm tra chế độ ROI zoom với stub registry
    monkeypatch.setenv("DEMO_REGISTRY", str(stub_registry_yaml))
    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()
    at.radio(key="device").set_value("cpu").run()
    at.checkbox(key="enable_roi").set_value(True).run()
    at.button(key="reconstruct_btn").click().run()
    assert not at.exception

    captions = [cap for img_el in at.image for cap in img_el.captions]
    assert any(c.startswith("ROI — Gốc") for c in captions)
    assert any(c.startswith("ROI — FBP") for c in captions)

    # 2. Kiểm tra khởi động app bằng demo/config/models.yaml chính thức (mọi ckpt: null)
    # [2026-12-02 S4] Cập nhật sau S4: giữ kiểm tra cấu hình toàn null qua YAML tạm,
    # đồng thời kiểm tra models.yaml thật (90° có LEARN+SOLAR; 120° có LEARN, SOLAR ckpt=null).
    import yaml

    all_null_cfg = {
        "samples_root": "demo/samples",
        "angles": {
            90: {
                "LEARN": {"class": "baselines.LEARN.models.LEARN_LA", "ckpt": None},
                "SOLAR_DualMamba": {
                    "class": "baselines.SOLAR_DualMamba.models.SOLAR_DualMamba_LA",
                    "ckpt": None,
                    "overrides": {"scan_impl": "python"},
                },
            },
            120: {
                "LEARN": {"class": "baselines.LEARN.models.LEARN_LA", "ckpt": None},
                "SOLAR_DualMamba": {
                    "class": "baselines.SOLAR_DualMamba.models.SOLAR_DualMamba_LA",
                    "ckpt": None,
                    "overrides": {"scan_impl": "python"},
                },
            },
        },
    }
    all_null_path = stub_registry_yaml.parent / "models_all_null.yaml"
    all_null_path.write_text(yaml.safe_dump(all_null_cfg, sort_keys=False), encoding="utf-8")
    monkeypatch.setenv("DEMO_REGISTRY", str(all_null_path))
    at_null = AppTest.from_file(APP_PATH, default_timeout=30)
    at_null.run()
    assert not at_null.exception
    assert at_null.checkbox(key="method_learn").disabled is True
    assert at_null.checkbox(key="method_solar").disabled is True

    # [2026-12-02 S4] Kiểm tra models.yaml chính thức với checkpoint thật (R8, R10)
    # [2026-12-04 S4-03] Tự động skip phần kiểm tra models.yaml thật nếu thiếu manifest.csv hoặc checkpoint trên đĩa
    default_models_yaml = REPO_ROOT / "demo" / "config" / "models.yaml"
    manifest_path = REPO_ROOT / "demo" / "samples" / "manifest.csv"
    if not manifest_path.is_file() or not default_models_yaml.is_file():
        pytest.skip("Thiếu demo/samples/manifest.csv hoặc demo/config/models.yaml cho phần kiểm thử checkpoint thật.")
    raw_cfg = yaml.safe_load(default_models_yaml.read_text(encoding="utf-8")) or {}
    for angle_items in (raw_cfg.get("angles") or {}).values():
        for entry_cfg in (angle_items or {}).values():
            ckpt_rel = (entry_cfg or {}).get("ckpt")
            if ckpt_rel:
                ckpt_file = Path(ckpt_rel) if Path(ckpt_rel).is_absolute() else (REPO_ROOT / str(ckpt_rel))
                if not ckpt_file.is_file():
                    pytest.skip(f"Thiếu tệp checkpoint thật '{ckpt_rel}' khi kiểm thử models.yaml mặc định.")

    monkeypatch.delenv("DEMO_REGISTRY", raising=False)
    at_default = AppTest.from_file(APP_PATH, default_timeout=60)
    at_default.run()
    assert not at_default.exception
    assert at_default.checkbox(key="method_learn").disabled is False
    assert at_default.checkbox(key="method_solar").disabled is False
    rendered_90 = _all_rendered_text(at_default)
    assert "hpc-uit:225093" in rendered_90
    assert "hpc-uit:242359" in rendered_90
    # [2026-12-06 SSIM-FP64-GATE] Cập nhật test_job sang lượt rescore SSIM float64 (hpc-uit:276245)
    assert "hpc-uit:276245" in rendered_90

    # Bấm Tái tạo trên lát mẫu 90° với models.yaml thật (đủ cả FBP + LEARN + SOLAR v2-F)
    at_default.radio(key="device").set_value("auto").run()
    at_default.button(key="reconstruct_btn").click().run()
    assert not at_default.exception
    captions_90 = [cap for img_el in at_default.image for cap in img_el.captions]
    assert [c for c in captions_90 if c in ("Gốc", "FBP", "LEARN", "SOLAR v2-F")] == [
        "Gốc",
        "FBP",
        "LEARN",
        "SOLAR v2-F",
    ]
    assert len(at_default.dataframe) == 1
    assert len(at_default.dataframe[0].value) == 3

    # Chuyển sang góc 120°: LEARN sẵn sàng, SOLAR_DualMamba chưa có checkpoint (khóa checkbox, R10)
    # [2026-12-04 T7.2-T7.3] Cập nhật sau V2.9: góc 120° đã nạp SOLAR_DualMamba_v2F (hpc-uit:241140, test hpc-uit:262088); trạng thái ckpt: null được kiểm ở all_null_cfg & T-UI3
    at_default.radio(key="angle").set_value(120).run()
    assert not at_default.exception
    assert at_default.checkbox(key="method_learn").disabled is False
    assert at_default.checkbox(key="method_solar").disabled is False
    rendered_120 = _all_rendered_text(at_default)
    assert "hpc-uit:126792" in rendered_120
    assert "hpc-uit:241140" in rendered_120
    # [2026-12-06 SSIM-FP64-GATE] Cập nhật test_job góc 120° sang hpc-uit:276245
    assert "hpc-uit:276245" in rendered_120

    # Bấm Tái tạo trên lát mẫu 120° với models.yaml thật (FBP + LEARN, SOLAR chưa có ckpt)
    # [2026-12-04 T7.2-T7.3] Chạy đủ 3 phương pháp (FBP + LEARN + SOLAR v2-F) trên góc 120°
    at_default.radio(key="device").set_value("auto").run()
    at_default.button(key="reconstruct_btn").click().run()
    assert not at_default.exception
    captions_real = [cap for img_el in at_default.image for cap in img_el.captions]
    assert [c for c in captions_real if c in ("Gốc", "FBP", "LEARN", "SOLAR v2-F")] == [
        "Gốc",
        "FBP",
        "LEARN",
        "SOLAR v2-F",
    ]
    assert len(at_default.dataframe) == 1
    assert len(at_default.dataframe[0].value) == 3
