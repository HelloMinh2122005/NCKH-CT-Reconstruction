"""
Kiểm thử đơn vị Mức A (T-U1 đến T-U11) cho các module lõi trong demo/core/ và demo/tools/.
Tất cả chạy thuần CPU trên dữ liệu tổng hợp trong tmp_path.
"""

import math
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from baselines.eval_utils import compute_slice_metrics
from demo.core.inference import run_method
from demo.core.metrics import clip_for_display, compute_error_maps, slice_metrics
from demo.core.registry import load_registry
from demo.core.samples import list_samples, load_sample
from demo.core.stub import StubModel
from demo.core.upload import validate_sinogram
from demo.tools.select_samples import select_indices, select_patient_files


def test_t_u1_slice_metrics_identical():
    """
    T-U1: slice_metrics(gt, gt) phải trả về RMSE=0, SSIM=1, PSNR là inf hoặc rất lớn và format không lỗi.
    """
    torch.manual_seed(7)
    # Tensor ảnh GT tổng hợp có shape (1, 1, 256, 256)
    gt = torch.rand(1, 1, 256, 256, dtype=torch.float32)
    res = slice_metrics(gt, gt)

    assert res["rmse"] == pytest.approx(0.0, abs=1e-7)
    assert res["ssim"] == pytest.approx(1.0, abs=1e-5)
    assert math.isinf(res["psnr"]) or res["psnr"] > 80.0
    # Bảo đảm format hiển thị giá trị PSNR lớn/inf không gây lỗi
    psnr_text = "∞" if math.isinf(res["psnr"]) else f"{res['psnr']:.2f}"
    assert isinstance(psnr_text, str) and len(psnr_text) > 0


def test_t_u2_slice_metrics_matches_eval_utils():
    """
    T-U2: slice_metrics phải khớp tuyệt đối với eval_utils.compute_slice_metrics trên 5 cặp ngẫu nhiên.
    """
    torch.manual_seed(1234)
    for i in range(5):
        # Ảnh GT và ảnh dự đoán có shape (1, 1, 256, 256), dải giá trị thay đổi theo mẫu
        scale = 0.5 + 0.3 * i
        gt = torch.rand(1, 1, 256, 256, dtype=torch.float32) * scale
        pred = gt + torch.randn(1, 1, 256, 256, dtype=torch.float32) * 0.05

        expected_psnr, expected_ssim, expected_rmse = compute_slice_metrics(pred, gt)
        actual = slice_metrics(pred, gt)

        assert actual["psnr"] == pytest.approx(expected_psnr, rel=0.0, abs=1e-12)
        assert actual["ssim"] == pytest.approx(expected_ssim, rel=0.0, abs=1e-12)
        assert actual["rmse"] == pytest.approx(expected_rmse, rel=0.0, abs=1e-12)


def test_t_u3_metrics_use_unclipped_values():
    """
    T-U3: Metric phải tính trên ảnh thô chưa clip; chỉ ảnh hiển thị mới clip về [0, 1].
    """
    torch.manual_seed(99)
    # Trường hợp 1: GT trong [0, 1], pred_raw vượt ngoài [0, 1] -> RMSE trên ảnh thô khác với ảnh đã clip
    gt_unit = torch.rand(1, 1, 256, 256, dtype=torch.float32)  # (1, 1, 256, 256)
    pred_over = gt_unit.clone()
    pred_over[:, :, :64, :64] = -0.35
    pred_over[:, :, 64:128, 64:128] = 1.45

    raw_unit_m = slice_metrics(pred_over, gt_unit)
    clipped_unit_m = slice_metrics(pred_over.clamp(0.0, 1.0), gt_unit)
    assert raw_unit_m["rmse"] > clipped_unit_m["rmse"]

    # Trường hợp 2: GT và pred_raw đều có giá trị > 1.0 -> cắt về [0, 1] làm sai lệch cả PSNR, SSIM, RMSE
    gt_wide = torch.rand(1, 1, 256, 256, dtype=torch.float32) * 1.5  # (1, 1, 256, 256)
    pred_wide = gt_wide + torch.randn(1, 1, 256, 256, dtype=torch.float32) * 0.02

    raw_wide_m = slice_metrics(pred_wide, gt_wide)
    clipped_wide_m = slice_metrics(pred_wide.clamp(0.0, 1.0), gt_wide)
    assert raw_wide_m["rmse"] < clipped_wide_m["rmse"]
    assert raw_wide_m["psnr"] > clipped_wide_m["psnr"]
    assert raw_wide_m["ssim"] > clipped_wide_m["ssim"]

    # Hàm hiển thị mới cắt về [0.0, 1.0] và không làm thay đổi tensor gốc
    disp = clip_for_display(pred_over)
    assert float(disp.min()) >= 0.0
    assert float(disp.max()) <= 1.0
    assert float(pred_over.min()) < 0.0 and float(pred_over.max()) > 1.0


@pytest.mark.parametrize("shape", [(64, 512), (1, 64, 512), (1, 1, 64, 512)])
def test_t_u4_validate_sinogram_accepts_valid_shapes(shape):
    """
    T-U4: validate_sinogram chấp nhận (64,512), (1,64,512), (1,1,64,512) và chuẩn hóa về (1,1,64,512) float32.
    """
    rng = np.random.default_rng(11)
    arr = rng.normal(0.0, 1.0, size=shape).astype(np.float64)
    out = validate_sinogram(arr)

    assert isinstance(out, torch.Tensor)
    assert tuple(out.shape) == (1, 1, 64, 512)
    assert out.dtype == torch.float32
    assert np.allclose(out.numpy().reshape(-1), arr.astype(np.float32).reshape(-1))


@pytest.mark.parametrize(
    "bad_arr",
    [
        np.zeros((64, 256), dtype=np.float32),
        np.zeros((128, 512), dtype=np.float32),
        np.where(np.arange(64 * 512).reshape(64, 512) == 0, np.nan, 0.0).astype(np.float32),
        np.where(np.arange(64 * 512).reshape(64, 512) == 10, np.inf, 0.0).astype(np.float32),
        np.empty((64, 512), dtype=object),
    ],
)
def test_t_u5_validate_sinogram_rejects_invalid_inputs(bad_arr):
    """
    T-U5: validate_sinogram từ chối sai shape, NaN/Inf, dtype object với thông báo lỗi rõ ràng, không crash.
    """
    with pytest.raises(ValueError) as exc_info:
        validate_sinogram(bad_arr)

    msg = str(exc_info.value)
    assert len(msg) > 0


def test_t_u6_list_and_load_samples(sample_root: Path):
    """
    T-U6: list_samples và load_sample trả đúng số lát, thứ tự ổn định, và đúng shape tensor float32.
    """
    refs_90 = list_samples(sample_root, 90)
    assert len(refs_90) == 8  # 5 lát L058 + 3 lát L064

    # Kiểm tra thứ tự sắp xếp ổn định theo (patient_id, slice_idx)
    keys = [(r.patient_id, r.slice_idx) for r in refs_90]
    assert keys == [
        ("L058", 1),
        ("L058", 10),
        ("L058", 25),
        ("L058", 42),
        ("L058", 88),
        ("L064", 3),
        ("L064", 15),
        ("L064", 30),
    ]

    gt, sino, fbp_u = load_sample(sample_root, 90, refs_90[0].file_stem)
    assert tuple(gt.shape) == (1, 1, 256, 256) and gt.dtype == torch.float32
    assert tuple(sino.shape) == (1, 1, 64, 512) and sino.dtype == torch.float32
    assert tuple(fbp_u.shape) == (1, 1, 256, 256) and fbp_u.dtype == torch.float32


@pytest.mark.parametrize(
    "n,expected_indices",
    [
        (1, [0, 0, 0, 0, 0]),
        (5, [0, 1, 2, 3, 4]),
        (100, [10, 30, 50, 69, 89]),
        (189, [19, 56, 94, 132, 169]),
    ],
)
def test_t_u7_select_samples_rule(n: int, expected_indices: list[int]):
    """
    T-U7: select_samples.py áp đúng quy tắc round(p*(n-1)) với p in {0.1,0.3,0.5,0.7,0.9},
    và không trùng chỉ số khi n >= 5.
    """
    indices = select_indices(n)
    assert indices == expected_indices
    if n >= 5:
        assert len(set(indices)) == 5

    # Kiểm tra chọn tên file trên danh sách chưa sắp xếp (phải sort trước khi lấy chỉ số)
    fake_files = [f"L058_FD_3_1.CT.{i:08d}.npy" for i in reversed(range(n))]
    chosen = select_patient_files(fake_files, patient_id="L058")
    sorted_files = sorted(fake_files)
    expected_unique = list(dict.fromkeys(sorted_files[idx] for idx in expected_indices))
    assert chosen == expected_unique


def test_t_u8_load_registry_null_checkpoint(tmp_path: Path):
    """
    T-U8: load_registry xử lý ckpt: null là 'chưa có checkpoint' và không raise lỗi.
    """
    cfg = {
        "samples_root": "demo/samples",
        "angles": {
            90: {
                "SOLAR_DualMamba": {
                    "class": "baselines.SOLAR_DualMamba.models.SOLAR_DualMamba_LA",
                    "ckpt": None,
                    "train_job": None,
                    "test_job": None,
                    "overrides": {"scan_impl": "python"},
                }
            }
        },
    }
    cfg_path = tmp_path / "models.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    reg = load_registry(cfg_path)
    entry = reg[90]["SOLAR_DualMamba"]
    assert entry.ckpt is None
    assert entry.is_available is False


def test_t_u9_load_registry_missing_checkpoint_file_raises(tmp_path: Path):
    """
    T-U9: load_registry phải raise lỗi kèm tên tệp khi ckpt trỏ tới tệp không tồn tại.
    """
    missing_name = "khong_ton_tai_epoch=99.ckpt"
    cfg = {
        "samples_root": "demo/samples",
        "angles": {
            90: {
                "LEARN": {
                    "class": "baselines.LEARN.models.LEARN_LA",
                    "ckpt": f"demo/checkpoints/{missing_name}",
                    "train_job": "hpc-uit:225093",
                    "test_job": None,
                }
            }
        },
    }
    cfg_path = tmp_path / "models_missing.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    with pytest.raises(FileNotFoundError) as exc_info:
        load_registry(cfg_path)

    assert missing_name in str(exc_info.value)


def test_t_u10_run_method_with_stub_model():
    """
    T-U10: run_method với StubModel trả về ảnh (1,1,256,256), seconds > 0 và tên thiết bị.
    """
    torch.manual_seed(1)
    sino = torch.rand(1, 1, 64, 512, dtype=torch.float32)    # (1, 1, 64, 512)
    fbp_u = torch.rand(1, 1, 256, 256, dtype=torch.float32)  # (1, 1, 256, 256)

    res = run_method("SOLAR_DualMamba", StubModel(), sino, fbp_u, device="cpu")
    assert tuple(res.image.shape) == (1, 1, 256, 256)
    assert res.image.device.type == "cpu"
    assert res.sino_restored is not None
    assert tuple(res.sino_restored.shape) == (1, 1, 64, 512)
    assert res.seconds > 0.0
    assert isinstance(res.device_name, str) and len(res.device_name) > 0


def test_t_u11_error_maps_share_common_vmax():
    """
    T-U11: Bản đồ sai số |pred - gt| của mọi phương pháp trên cùng một lát phải dùng chung một vmax.
    """
    gt = torch.zeros(1, 1, 256, 256, dtype=torch.float32)  # (1, 1, 256, 256)
    pred_fbp = torch.full((1, 1, 256, 256), 0.25, dtype=torch.float32)
    pred_learn = torch.full((1, 1, 256, 256), -0.60, dtype=torch.float32)
    pred_solar = torch.full((1, 1, 256, 256), 0.10, dtype=torch.float32)

    err_maps, vmax = compute_error_maps(
        {"FBP": pred_fbp, "LEARN": pred_learn, "SOLAR_DualMamba": pred_solar},
        gt,
    )

    assert set(err_maps.keys()) == {"FBP", "LEARN", "SOLAR_DualMamba"}
    assert vmax == pytest.approx(0.60, abs=1e-6)
    assert float(err_maps["FBP"].max()) == pytest.approx(0.25, abs=1e-6)
    assert float(err_maps["LEARN"].max()) == pytest.approx(0.60, abs=1e-6)
    assert float(err_maps["SOLAR_DualMamba"].max()) == pytest.approx(0.10, abs=1e-6)


def test_build_manifest_creates_valid_csv(sample_root: Path):
    """
    Kiểm tra build_manifest.py tạo manifest.csv đủ số dòng (8 lát x 2 góc x 3 loại = 48 dòng)
    với đúng 6 cột và sha256 hợp lệ.
    """
    import csv
    import hashlib
    from demo.tools.build_manifest import MANIFEST_COLUMNS, build_manifest

    out_csv = build_manifest(sample_root)
    assert out_csv.is_file()

    with out_csv.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == MANIFEST_COLUMNS
        rows = list(reader)

    assert len(rows) == 48  # (5 + 3) lát * 2 góc * 3 tệp (gt, sino, fbp_u)
    for row in rows:
        rel_file = sample_root / row["source_path"]
        assert rel_file.is_file()
        assert hashlib.sha256(rel_file.read_bytes()).hexdigest() == row["sha256"]


def test_load_registry_reads_csv_method_and_skips_quarantined_pilot(tmp_path: Path):
    """
    [2026-12-04 S4-04] Kiểm tra ModelEntry.csv_method và bộ lọc bỏ qua status=='quarantined_pilot'.
    """
    from demo.tests.test_integration import _find_official_per_slice_rows

    cfg = {
        "samples_root": "demo/samples",
        "angles": {
            90: {
                "LEARN": {
                    "class": "baselines.LEARN.models.LEARN_LA",
                    "ckpt": None,
                    "csv_method": "LEARN_90_rerun",
                }
            }
        },
    }
    cfg_path = tmp_path / "models_csv_method.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    reg = load_registry(cfg_path)
    assert reg[90]["LEARN"].csv_method == "LEARN_90_rerun"

    reports_dir = tmp_path / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    csv_file = reports_dir / "mixed.csv"
    csv_file.write_text(
        "method,angle,patient_id,slice_idx,psnr,ssim,rmse,job_id,status\n"
        "LEARN_90_rerun,90.0,L058,22,20.0000,0.5000,0.100000,262088,quarantined_pilot\n"
        "LEARN_90_rerun,90.0,L058,64,31.5000,0.9100,0.025000,262088,official\n",
        encoding="utf-8",
    )
    matched_files, rows = _find_official_per_slice_rows(
        reports_dir,
        target_job_id="262088",
        method_name="LEARN_90_rerun",
        angle=90,
    )
    assert matched_files == [csv_file]
    assert ("L058", 22) not in rows
    assert ("L058", 64) in rows
