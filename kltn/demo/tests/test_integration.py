"""
Kiểm thử Mức C (T-DATA1, T-INT1..T-INT4): tích hợp trên dữ liệu mẫu thật và checkpoint thật.
Tự động pytest.skip kèm lý do rõ ràng nếu chưa có demo/samples/, checkpoint thật hoặc CSV test_job.
"""

import csv
import hashlib
import os
from pathlib import Path

import numpy as np
import pytest
import torch

import demo.core.inference as inference_mod
from demo.core.inference import run_method
from demo.core.loaders import load_model
from demo.core.metrics import slice_metrics
from demo.core.operators import build_cache_fbp_op
from demo.core.registry import ModelEntry, load_registry
from demo.core.samples import list_samples, load_sample


REPO_ROOT = Path(__file__).resolve().parents[2]
DEMO_DIR = REPO_ROOT / "demo"
SAMPLES_ROOT = DEMO_DIR / "samples"
MANIFEST_PATH = SAMPLES_ROOT / "manifest.csv"
MODELS_YAML = DEMO_DIR / "config" / "models.yaml"
# Đường dẫn tệp CSV tham chiếu tự đủ đóng gói cùng demo (dùng khi không có thư mục reports/)
REFERENCE_METRICS_CSV = DEMO_DIR / "config" / "reference_metrics.csv"
# Tập cột bắt buộc của tệp CSV kết quả đánh giá từng lát cắt (per-slice) trên hpc-uit
REQUIRED_PER_SLICE_COLUMNS: set[str] = {
    "method",
    "angle",
    "patient_id",
    "slice_idx",
    "psnr",
    "ssim",
    "rmse",
    "job_id",
}


def _require_real_samples() -> list[dict[str, str]]:
    """
    Kiểm tra sự tồn tại của demo/samples/manifest.csv; bỏ qua test nếu chưa rsync dữ liệu thật (bước S1).
    """
    if not MANIFEST_PATH.is_file():
        pytest.skip("Chưa có demo/samples/manifest.csv (chờ bước S1 kéo dữ liệu từ hpc-uit).")
    with MANIFEST_PATH.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _find_official_per_slice_rows(
    reports_dir: Path,
    target_job_id: str,
    method_name: str,
    angle: int,
) -> tuple[list[Path], dict[tuple[str, int], dict[str, str]]]:
    """
    [2026-12-02 S4 - sửa F-01] Quét mọi tệp CSV trong reports/**/*.csv và khớp theo cột bên trong
    (job_id, method, angle), thay vì lọc theo tên tệp *<job_id>*.csv.
    """
    matched_files: list[Path] = []
    official_rows: dict[tuple[str, int], dict[str, str]] = {}

    if not reports_dir.is_dir():
        return matched_files, official_rows

    for csv_path in sorted(reports_dir.glob("**/*.csv")):
        with csv_path.open("r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            if not reader.fieldnames or not REQUIRED_PER_SLICE_COLUMNS.issubset(set(reader.fieldnames)):
                # Bỏ qua các tệp CSV tổng hợp theo bệnh nhân hoặc theo bảng không có slice_idx
                continue

            file_has_match = False
            for row in reader:
                # [2026-12-04 S4-04] Bỏ qua các dòng thử nghiệm đã cách ly (quarantined_pilot)
                row_status = str(row.get("status", "")).strip()
                if row_status == "quarantined_pilot":
                    continue
                row_job = str(row.get("job_id", "")).strip()
                row_method = str(row.get("method", "")).strip()
                row_angle_raw = str(row.get("angle", "")).strip()
                if row_job != target_job_id or row_method != method_name or not row_angle_raw:
                    continue
                if int(float(row_angle_raw)) != int(angle):
                    continue

                pid = str(row["patient_id"]).strip()
                s_idx = int(float(row["slice_idx"]))
                key = (pid, s_idx)
                # [2026-12-06 SSIM-FP64-GATE] Khi cùng (job_id, method, angle) xuất hiện ở cả
                # benchmark_per_slice_results_ssimfp64.csv và wave_c_120_per_slice_results_ssimfp64.csv,
                # kiểm tra các cột metric khớp nhau tuyệt đối (không trùng lặp hay xung đột số liệu).
                if key in official_rows:
                    prev = official_rows[key]
                    for col in ("psnr", "ssim", "rmse"):
                        if abs(float(prev[col]) - float(row[col])) > 1e-9:
                            raise AssertionError(
                                f"Xung đột giá trị {col} tại {key} (job={target_job_id}, method={method_name}, angle={angle}): "
                                f"{prev[col]} vs {row[col]} ({csv_path.name})"
                            )
                else:
                    official_rows[key] = row
                file_has_match = True

            if file_has_match:
                matched_files.append(csv_path)

    return matched_files, official_rows


def _load_reference_metrics_rows(
    ref_csv_path: Path,
    target_job_id: str,
    method_name: str,
    angle: int,
) -> tuple[list[Path], dict[tuple[str, int], dict[str, str]]]:
    """
    Đọc số liệu tham chiếu từ demo/config/reference_metrics.csv (bỏ qua dòng chú thích '#')
    khi không có thư mục reports/ (ví dụ chạy từ đĩa CD) hoặc khi bật LA_CT_FORCE_REFERENCE_CSV=1.
    """
    # Kiểm tra tệp tham chiếu có tồn tại trên đĩa
    if not ref_csv_path.is_file():
        # Trả về rỗng để test báo lỗi rõ ràng thay vì im lặng bỏ qua
        return [], {}
    # Bảng ánh xạ (patient_id, slice_idx) -> dòng số liệu tham chiếu
    official_rows: dict[tuple[str, int], dict[str, str]] = {}
    # Đọc toàn bộ tệp bằng mã hóa UTF-8 và lọc bỏ các dòng chú thích bắt đầu bằng '#'
    with ref_csv_path.open("r", encoding="utf-8") as f:
        # Tạo danh sách dòng dữ liệu hợp lệ (bỏ dòng chú thích đầu tệp và dòng trắng)
        data_lines = [line for line in f if line.strip() and not line.lstrip().startswith("#")]
    # Phân tích bảng CSV từ các dòng dữ liệu đã lọc
    reader = csv.DictReader(data_lines)
    # Kiểm tra tệp tham chiếu có đủ các cột bắt buộc
    if not reader.fieldnames or not REQUIRED_PER_SLICE_COLUMNS.issubset(set(reader.fieldnames)):
        # Báo lỗi rõ ràng nếu cấu trúc tệp tham chiếu bị sai lệch
        raise AssertionError(
            f"Tệp tham chiếu {ref_csv_path} thiếu các cột bắt buộc: {REQUIRED_PER_SLICE_COLUMNS}"
        )
    # Duyệt từng dòng trong bảng tham chiếu
    for row in reader:
        # Lọc đúng job_id, method và angle mục tiêu
        if str(row.get("job_id", "")).strip() != target_job_id:
            continue
        if str(row.get("method", "")).strip() != method_name:
            continue
        if int(float(str(row.get("angle", "")).strip())) != int(angle):
            continue
        # Tạo khóa (patient_id, slice_idx) khớp với refs_by_key của demo/samples
        key = (str(row["patient_id"]).strip(), int(float(row["slice_idx"])))
        # Lưu dòng dữ liệu tham chiếu
        official_rows[key] = row
    # Trả về đường dẫn tệp tham chiếu cùng từ điển các dòng đã khớp
    return ([ref_csv_path] if official_rows else []), official_rows


def _resolve_csv_method_name(angle: int, method_name: str, entry: ModelEntry, target_job_id: str) -> str:
    """
    Ánh xạ cặp (angle, method_name, entry) sang tên cột 'method' tương ứng trong CSV per-slice chính thức.
    """
    if entry.csv_method:
        return str(entry.csv_method).strip()
    if int(angle) == 90 and method_name == "LEARN" and (
        target_job_id in ("262088", "276245") or "225093" in str(entry.train_job or "")
    ):
        return "LEARN_90_rerun"
    if method_name == "SOLAR_DualMamba" and (
        target_job_id in ("262088", "276245") or (entry.ckpt is not None and "SOLAR_DualMamba_v2F" in str(entry.ckpt))
    ):
        return "SOLAR_DualMamba_v2F"
    return method_name


def _device_label(dev: str) -> str:
    """
    Trả về tên thiết bị rõ ràng phục vụ ghi nhận số đo T-INT1..T-INT4.
    """
    if dev == "cuda" and torch.cuda.is_available():
        return str(torch.cuda.get_device_name(0))
    return "CPU"


def test_t_data1_manifest_and_sample_triplets():
    """
    T-DATA1: Đủ 40 bộ mẫu (gt, sino, fbp_u), mỗi cặp (góc, bệnh nhân) đúng 5 lát, sha256 khớp manifest.csv.
    """
    rows = _require_real_samples()
    assert len(rows) == 120, f"Kỳ vọng 120 dòng (40 bộ x 3 tệp), thực tế có {len(rows)} dòng."

    counts_per_group: dict[tuple[int, str], set[str]] = {}
    for row in rows:
        angle = int(row["angle"])
        pid = row["patient_id"]
        stem = row["file_stem"]
        counts_per_group.setdefault((angle, pid), set()).add(stem)

        # Kiểm tra sha256 của tệp thực tế tại local demo/samples/<angle>/<kind>/<stem>.npy
        kind = Path(row["source_path"]).parent.name
        local_file = SAMPLES_ROOT / str(angle) / kind / f"{stem}.npy"
        assert local_file.is_file(), f"Thiếu tệp mẫu {local_file}"
        actual_sha = hashlib.sha256(local_file.read_bytes()).hexdigest()
        assert actual_sha == row["sha256"], f"Sai sha256 cho {local_file}"

    for angle in (90, 120):
        for pid in ("L058", "L064", "L094", "L107"):
            assert len(counts_per_group.get((angle, pid), set())) == 5, (
                f"Cặp ({angle}°, {pid}) không đủ 5 lát."
            )


def test_t_int1_fbp_recompute_vs_cached_fbp_u():
    """
    T-INT1: So sánh fbp_op(sino) tính lại với fbp_u trong cache trên CPU (và CUDA nếu có).
    """
    _require_real_samples()
    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    failures: list[str] = []

    for angle in (90, 120):
        refs = list_samples(SAMPLES_ROOT, angle)
        assert len(refs) > 0, f"Không tìm thấy lát mẫu cho góc {angle}°"
        # Nạp sinogram mẫu (1, 1, 64, 512) và fbp_u cache (1, 1, 256, 256)
        _, sino, fbp_u = load_sample(SAMPLES_ROOT, angle, refs[0].file_stem)

        for dev in devices:
            # [2026-12-04 T7.2-T7.3] Dùng build_cache_fbp_op (lưới 512x512 -> resize 256x256) khớp CTSlice_Provider_LA
            fbp_op = build_cache_fbp_op(angle, device=dev)
            expected_impl = "astra_cuda" if dev == "cuda" else "astra_cpu"
            assert fbp_op.impl == expected_impl
            assert tuple(fbp_op.ray_operator.domain.shape) == (512, 512)

            with torch.inference_mode():
                sino_dev = sino.to(dev)              # (1, 1, 64, 512)
                recomputed = fbp_op(sino_dev).cpu()  # (1, 1, 256, 256)
            rel_l2 = float(torch.norm(recomputed - fbp_u) / (torch.norm(fbp_u) + 1e-8))

            # Kiểm tra thêm sai số L2 tương đối tối đa trên toàn bộ 20 lát của góc hiện tại
            max_rel_l2 = rel_l2
            with torch.inference_mode():
                for ref in refs[1:]:
                    _, sino_i, fbp_i = load_sample(SAMPLES_ROOT, angle, ref.file_stem)
                    recomp_i = fbp_op(sino_i.to(dev)).cpu()  # (1, 1, 256, 256)
                    rel_i = float(torch.norm(recomp_i - fbp_i) / (torch.norm(fbp_i) + 1e-8))
                    max_rel_l2 = max(max_rel_l2, rel_i)

            print(
                f"[T-INT1] angle={angle}° device={dev} ({_device_label(dev)}) "
                f"impl={fbp_op.impl} (512->256) sample0_rel_l2={rel_l2:.8e} max20_rel_l2={max_rel_l2:.8e}"
            )
            assert np.isfinite(rel_l2) and np.isfinite(max_rel_l2)
            # Cache fbp_u trên cụm được sinh bằng astra_cuda (512->256):
            # - Trên cuda (astra_cuda): sai số phải < 1e-2 (thực tế khớp ~0.0).
            # - Trên cpu (astra_cpu): khác backend GPU khi sinh cache (~3.3-4.3%), giữ dung sai backend < 5e-2.
            tol = 1e-2 if dev == "cuda" else 5e-2
            if rel_l2 >= tol or max_rel_l2 >= tol:
                failures.append(
                    f"Sai số tương đối FBP trên {dev} ({angle}°, {fbp_op.impl}, 512->256): "
                    f"sample0={rel_l2:.6f}, max20={max_rel_l2:.6f} (>= {tol:.0e})"
                )

    assert not failures, "\n".join(failures)


@pytest.mark.parametrize(
    "angle,method_name",
    [
        (90, "LEARN"),
        (90, "SOLAR_DualMamba"),
        (120, "LEARN"),
        (120, "SOLAR_DualMamba"),
    ],
)
def test_t_int2_matches_official_test_job_csv(angle: int, method_name: str):
    """
    T-INT2: So khớp PSNR/SSIM/RMSE từng lát trên demo với CSV chính thức của test_job trên hpc-uit.
    """
    _require_real_samples()
    if not MODELS_YAML.is_file():
        pytest.skip("Chưa có demo/config/models.yaml.")

    reg = load_registry(MODELS_YAML)
    entry = reg.get(angle, {}).get(method_name)
    if entry is None or not entry.is_available:
        pytest.skip(f"{method_name} góc {angle}°: chưa có checkpoint (ckpt=null).")
    if not entry.test_job:
        pytest.skip(f"{method_name} góc {angle}°: chưa có test_job (train_job={entry.train_job}).")

    # Tìm CSV chính thức tương ứng trong reports/ theo cột job_id, method và angle (sửa F-01);
    # nếu không có thư mục reports/ (chạy trên đĩa CD) hoặc bật LA_CT_FORCE_REFERENCE_CSV=1,
    # tự động dùng demo/config/reference_metrics.csv thay vì bỏ qua kiểm thử.
    target_job_id = str(entry.test_job).replace("hpc-uit:", "").strip()
    csv_method_name = _resolve_csv_method_name(angle, method_name, entry, target_job_id)
    # Kiểm tra điều kiện dùng tệp tham chiếu tự đủ đóng gói cùng demo (P0-8)
    force_ref_csv = os.environ.get("LA_CT_FORCE_REFERENCE_CSV", "").strip() == "1"
    reports_dir = REPO_ROOT / "reports"
    if force_ref_csv or not reports_dir.is_dir():
        # Dùng tệp tham chiếu tự đủ thay cho reports/
        csv_files, official_rows = _load_reference_metrics_rows(
            REFERENCE_METRICS_CSV,
            target_job_id=target_job_id,
            method_name=csv_method_name,
            angle=angle,
        )
        # Bảo đảm tệp tham chiếu cung cấp đủ số liệu (không cho phép skip im lặng)
        assert len(csv_files) > 0 and len(official_rows) > 0, (
            f"Không tìm thấy dữ liệu tham chiếu trong {REFERENCE_METRICS_CSV} cho "
            f"job_id={target_job_id}, method={csv_method_name}, angle={angle}°."
        )
    else:
        csv_files, official_rows = _find_official_per_slice_rows(
            reports_dir,
            target_job_id=target_job_id,
            method_name=csv_method_name,
            angle=angle,
        )
        assert len(csv_files) > 0 and len(official_rows) > 0, (
            f"Không tìm thấy dữ liệu CSV per-slice trong reports/ cho "
            f"job_id={target_job_id}, method={csv_method_name}, angle={angle}°."
        )

    refs = list_samples(SAMPLES_ROOT, angle)
    refs_by_key = {(r.patient_id, r.slice_idx): r for r in refs}
    matched_keys = sorted(set(refs_by_key.keys()) & set(official_rows.keys()))

    # Bắt buộc khớp đủ 20 lát trước khi so sánh; nếu thiếu/lệch chỉ số thì fail và in rõ cách đánh số hai bên
    if len(matched_keys) != 20 or len(refs_by_key) != 20:
        sample_numbering = {
            pid: sorted(s_idx for p, s_idx in refs_by_key if p == pid)
            for pid in sorted({p for p, _ in refs_by_key})
        }
        csv_numbering = {
            pid: {
                "min": min(s_idx for p, s_idx in official_rows if p == pid),
                "max": max(s_idx for p, s_idx in official_rows if p == pid),
                "count": len([s_idx for p, s_idx in official_rows if p == pid]),
                "head": sorted(s_idx for p, s_idx in official_rows if p == pid)[:5],
            }
            for pid in sorted({p for p, _ in official_rows})
        }
        pytest.fail(
            f"T-INT2 yêu cầu khớp đủ 20 lát cho {method_name} {angle}° (job={target_job_id}), "
            f"nhưng chỉ khớp {len(matched_keys)}/{len(refs_by_key)} lát.\n"
            f"Cách đánh số slice_idx phía demo/samples: {sample_numbering}\n"
            f"Cách đánh số slice_idx phía CSV chính thức: {csv_numbering}"
        )

    assert len(matched_keys) == len(refs_by_key) == 20

    # Chạy đối chiếu trên cả GPU (nếu có) và CPU trước khi kiểm ngưỡng GPU để ghi đủ chênh lệch đo được
    devices = (["cuda"] if torch.cuda.is_available() else []) + ["cpu"]
    csv_rel_names = ", ".join(str(p.relative_to(REPO_ROOT)) for p in csv_files)
    gpu_violations: list[str] = []

    for dev in devices:
        model = load_model(entry, angle=angle, device=dev)
        d_psnr_vals: list[float] = []
        d_ssim_vals: list[float] = []
        d_rmse_vals: list[float] = []

        for key in matched_keys:
            ref = refs_by_key[key]
            # Nạp bộ ba mẫu: gt (1,1,256,256), sino (1,1,64,512), fbp_u (1,1,256,256)
            gt, sino, fbp_u = load_sample(SAMPLES_ROOT, angle, ref.file_stem)
            res = run_method(method_name, model, sino, fbp_u, device=dev, angle=angle)
            m = slice_metrics(res.image, gt)
            ref_row = official_rows[key]

            d_psnr = abs(m["psnr"] - float(ref_row["psnr"]))
            d_ssim = abs(m["ssim"] - float(ref_row["ssim"]))
            d_rmse = abs(m["rmse"] - float(ref_row["rmse"]))
            assert np.isfinite(d_psnr) and np.isfinite(d_ssim) and np.isfinite(d_rmse)

            d_psnr_vals.append(d_psnr)
            d_ssim_vals.append(d_ssim)
            d_rmse_vals.append(d_rmse)

            if dev == "cuda":
                if d_psnr > 0.05:
                    gpu_violations.append(
                        f"{method_name} {angle}° {key} lệch PSNR trên GPU: "
                        f"demo={m['psnr']:.4f}, csv={ref_row['psnr']}, |Δ|={d_psnr:.4f}"
                    )
                if d_ssim > 1e-3:
                    gpu_violations.append(
                        f"{method_name} {angle}° {key} lệch SSIM trên GPU: "
                        f"demo={m['ssim']:.4f}, csv={ref_row['ssim']}, |Δ|={d_ssim:.6f}"
                    )

        print(
            f"[T-INT2] {method_name} {angle}° vs job {target_job_id} ({csv_rel_names}) "
            f"trên {dev} ({_device_label(dev)}): n={len(matched_keys)}, "
            f"max|ΔPSNR|={max(d_psnr_vals):.6f} dB (mean={np.mean(d_psnr_vals):.6f}), "
            f"max|ΔSSIM|={max(d_ssim_vals):.6f} (mean={np.mean(d_ssim_vals):.6f}), "
            f"max|ΔRMSE|={max(d_rmse_vals):.6f} (mean={np.mean(d_rmse_vals):.6f})"
        )

    assert not gpu_violations, (
        f"Vượt ngưỡng GPU T-INT2 ({len(gpu_violations)} vi phạm):\n" + "\n".join(gpu_violations)
    )


@pytest.mark.parametrize(
    "angle,method_name",
    [
        (90, "FBP"),
        (90, "LEARN"),
        (90, "SOLAR_DualMamba"),
        (120, "FBP"),
        (120, "LEARN"),
        (120, "SOLAR_DualMamba"),
    ],
)
def test_t_int3_and_t_int4_timing_on_real_slice(angle: int, method_name: str):
    """
    T-INT3 & T-INT4: Đo thời gian suy luận trên lát thật và kiểm tra ngưỡng CPU <= 60s.
    """
    _require_real_samples()

    entry = None
    if method_name != "FBP":
        if not MODELS_YAML.is_file():
            pytest.skip("Chưa có demo/config/models.yaml.")
        reg = load_registry(MODELS_YAML)
        entry = reg.get(angle, {}).get(method_name)
        if entry is None or not entry.is_available or entry.stub:
            pytest.skip(f"{method_name} góc {angle}°: chưa có checkpoint thật (ckpt=null).")

    refs = list_samples(SAMPLES_ROOT, angle)
    assert len(refs) > 0, f"Không tìm thấy lát mẫu cho góc {angle}°"
    # Nạp lát mẫu đầu tiên: sino (1, 1, 64, 512), fbp_u (1, 1, 256, 256)
    _, sino, fbp_u = load_sample(SAMPLES_ROOT, angle, refs[0].file_stem)

    devices = (["cuda"] if torch.cuda.is_available() else []) + ["cpu"]
    cpu_seconds: float | None = None

    for dev in devices:
        if method_name == "FBP":
            # [2026-12-04 T7.2-T7.3] Đo thời gian toán tử FBP 512->256 giống chế độ tải lên .npy
            fbp_op = build_cache_fbp_op(angle=angle, device=dev)
            # Xóa khóa cũ nếu trùng địa chỉ bộ nhớ để bảo đảm run_method thực sự warm-up 1 lần rồi mới đo
            inference_mod._WARMED_UP_KEYS.discard((id(fbp_op), str(torch.device(dev))))
            # Truyền fbp_u=None để đo thời gian tính toán toán tử FBP thật trên thiết bị
            res = run_method("FBP", None, sino, None, device=dev, angle=angle, fbp_op=fbp_op)
        else:
            assert entry is not None
            model = load_model(entry, angle=angle, device=dev)
            inference_mod._WARMED_UP_KEYS.discard((id(model), str(torch.device(dev))))
            res = run_method(method_name, model, sino, fbp_u, device=dev, angle=angle)
            if method_name == "SOLAR_DualMamba":
                # Kiểm tra thêm nhánh sinogram phục hồi (1, 1, 64, 512) và ép scan_impl='python'
                assert getattr(model, "scan_impl", None) == "python"
                assert res.sino_restored is not None
                assert tuple(res.sino_restored.shape) == (1, 1, 64, 512)
                assert torch.isfinite(res.sino_restored).all()

        assert res.seconds > 0.0
        assert tuple(res.image.shape) == (1, 1, 256, 256)
        assert torch.isfinite(res.image).all()
        print(
            f"[T-INT3] {method_name} {angle}° trên {dev} ({res.device_name}) "
            f"[slice={refs[0].file_stem}]: {res.seconds:.4f} s"
        )
        if dev == "cpu":
            cpu_seconds = res.seconds

    assert cpu_seconds is not None
    # Giữ nguyên ngưỡng mục tiêu trình diễn CPU <= 60.0s cho T-INT4 (không nới ngưỡng)
    assert cpu_seconds <= 60.0, (
        f"T-INT4: {method_name} {angle}° trên CPU mất {cpu_seconds:.4f} s (> 60.0 s)."
    )
