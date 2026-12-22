# Bộ kiểm thử Demo "LA-CT Viewer"

## Cách chạy

```bash
cd temp-github/NCKH-CT-Reconstruction
source demo/.venv/bin/activate
PYTHONPATH=. pytest demo/tests -q
```

## Các mức kiểm thử

| Mức | File | Mục tiêu | Trạng thái cổng |
| :--- | :--- | :--- | :--- |
| Môi trường | `test_env.py` | `T-ENV0..2` (venv `demo/.venv`, phiên bản ghim, không cần `mamba_ssm`) | T7.1 |
| Mức A (Đơn vị) | `test_unit.py` | `T-U1..11` (metric, upload, samples, select_samples, registry, stub, vmax) | T7.1 |
| Mức B (Toán tử & Ckpt) | `test_operators_and_checkpoints.py` | `T-OP1..3`, `T-CK1..5` (ODL/ASTRA CPU, `build_cache_fbp_op` 512→256, checkpoint nhỏ LEARN/SOLAR) | T7.2 |
| Mức B (Giao diện) | `test_ui.py` | `T-UI1..4` (`AppTest` với registry stub qua `DEMO_REGISTRY` và `models.yaml` thật; tự skip phần thật nếu thiếu dữ liệu/ckpt) | T7.1, T7.2 |
| Mức C (Tích hợp thật) | `test_integration.py` | `T-DATA1`, `T-INT1..4` (tự skip nếu thiếu dữ liệu/ckpt thật hoặc `test_job`) | T7.2, T7.3 |

## Ghi nhận số đo thực tế (Cập nhật `T7.2-T7.3-SSIMFP64-GATE`, ngày `2026-12-06` — Thiết bị laptop đo kiểm)

- **GPU đo kiểm:** `NVIDIA GeForce RTX 3050 6GB Laptop GPU` (`cuda`, backend ASTRA `astra_cuda`)
- **CPU đo kiểm:** `12th Gen Intel(R) Core(TM) i7-12650H` (`cpu`, backend ASTRA `astra_cpu`)
- **Dữ liệu mẫu:** `demo/samples/manifest.csv` (120 dòng = 40 bộ `gt/sino/fbp_u`, 5 lát/bệnh nhân/góc).
- **Cấu hình mặc định PyTorch:** giữ nguyên `torch.backends.cudnn.allow_tf32 = True`, `torch.backends.cuda.matmul.allow_tf32 = False` (không tắt `allow_tf32` trong `demo/`).

> Lưu ý liêm chính khoa học: mọi thời gian và sai số dung sai cài đặt dưới đây được đo trên laptop phục vụ kiểm tra kỹ thuật demo; **không** dùng thay cho bảng kết quả hay bảng latency HPC-UIT trong luận văn.

### 1. `T-INT1` — FBP tính lại `build_cache_fbp_op(sino)` (`512→256`) so với `fbp_u` cache

*(Ghi chú kỹ thuật: đã đối chiếu `data/aapm/CTSlice_Provider_LA.py:245-380` và `prepare_data_sinogram_LA.py:451-453`: `fbp_u` cache được sinh trên cụm bằng `astra_cuda` ở lưới `512×512` rồi `transforms.Resize((256, 256))`. Hàm `build_cache_fbp_op` trong `demo/core/operators.py` tái lập chính xác chuỗi `512→256` cho chế độ `Tải .npy` và `T-INT1` (trong khi `build_ops` giữ nguyên lưới `256×256` cho `T-OP1`/`T-OP2`). Trên `astra_cuda`, sai số L2 tương đối giảm từ `4.84–6.12%` xuống **`0.00000000e+00`**; trên `astra_cpu`, sai số giảm từ `7.88–10.05%` xuống `3.31–4.29%` (khớp đúng sai khác cố hữu giữa thuật toán `astra_cpu` và `astra_cuda` đo trực tiếp là `3.308e-2` ở 90° và `3.338e-2` ở 120°), đạt ngưỡng dung sai `< 1e-2` trên CUDA và `< 5e-2` trên CPU.)*

| Góc quét | Thiết bị | Backend ASTRA (`512→256`) | Sai số L2 mẫu đầu (`L058:22`) | Sai số L2 tối đa (20 lát) | Ngưỡng / Trạng thái |
| :---: | :--- | :---: | ---: | ---: | :---: |
| 90° | `NVIDIA GeForce RTX 3050 6GB Laptop GPU` | `astra_cuda` | `0.00000000e+00` (`0.000000`) | `0.00000000e+00` (`0.000000`) | `< 1e-2` **PASS** |
| 90° | `12th Gen Intel(R) Core(TM) i7-12650H` (`CPU`) | `astra_cpu` | `3.30807120e-02` (`0.033081`) | `4.29118387e-02` (`0.042912`) | `< 5e-2` **PASS** |
| 120° | `NVIDIA GeForce RTX 3050 6GB Laptop GPU` | `astra_cuda` | `0.00000000e+00` (`0.000000`) | `0.00000000e+00` (`0.000000`) | `< 1e-2` **PASS** |
| 120° | `12th Gen Intel(R) Core(TM) i7-12650H` (`CPU`) | `astra_cpu` | `3.33778262e-02` (`0.033378`) | `4.13215011e-02` (`0.041322`) | `< 5e-2` **PASS** |

### 2. `T-INT2` — Đối chiếu với CSV chính thức trên `hpc-uit` (`hpc-uit:276245` `*_ssimfp64.csv`, `n = 20` lát khớp theo `(patient_id, slice_idx)`)

| Góc quét | Phương pháp (`csv_method`) | `test_job` / CSV | Thiết bị | max \|ΔPSNR\| (mean) | max \|ΔSSIM\| (mean) | max \|ΔRMSE\| (mean) | Trạng thái (`PSNR <= 0.05 dB`, `SSIM <= 1e-3` trên GPU) |
| :---: | :--- | :--- | :--- | ---: | ---: | ---: | :---: |
| 90° | `LEARN` (`225093`, `LEARN_90_rerun`) | `hpc-uit:276245` (`solar_v2_test_per_slice_results_ssimfp64.csv`) | `cuda` (`RTX 3050`) | `0.002011` dB (`0.000392`) | `0.000083` (`0.000028`) | `0.000004` (`0.000001`) | **PASS** (`PSNR` & `SSIM` & `RMSE`) |
| 90° | `LEARN` (`225093`, `LEARN_90_rerun`) | `hpc-uit:276245` (`solar_v2_test_per_slice_results_ssimfp64.csv`) | `cpu` (`i7-12650H`) | `17.047935` dB (`11.376021`) | `0.765380` (`0.653913`) | `0.127571` (`0.085856`) | Ghi nhận số đo CPU |
| 90° | `SOLAR_DualMamba` v2-F (`242359`, `SOLAR_DualMamba_v2F`) | `hpc-uit:276245` (`solar_v2_test_per_slice_results_ssimfp64.csv`) | `cuda` (`RTX 3050`) | `0.049417` dB (`0.003574`) | `0.000289` (`0.000054`) | `0.000104` (`0.000009`) | **PASS** (`PSNR` & `SSIM` & `RMSE`) |
| 90° | `SOLAR_DualMamba` v2-F (`242359`, `SOLAR_DualMamba_v2F`) | `hpc-uit:276245` (`solar_v2_test_per_slice_results_ssimfp64.csv`) | `cpu` (`i7-12650H`) | `5.628496` dB (`1.454196`) | `0.030584` (`0.015772`) | `0.013321` (`0.004369`) | Ghi nhận số đo CPU |
| 120° | `LEARN` (`126792`, `LEARN`) | `hpc-uit:276245` (`benchmark_per_slice_results_ssimfp64.csv`, `wave_c_120_per_slice_results_ssimfp64.csv`) | `cuda` (`RTX 3050`) | `0.001473` dB (`0.000333`) | `0.000062` (`0.000025`) | `0.000002` (`0.000001`) | **PASS** (`PSNR` & `SSIM` & `RMSE`) |
| 120° | `LEARN` (`126792`, `LEARN`) | `hpc-uit:276245` (`benchmark_per_slice_results_ssimfp64.csv`, `wave_c_120_per_slice_results_ssimfp64.csv`) | `cpu` (`i7-12650H`) | `23.138525` dB (`18.755081`) | `0.769552` (`0.656450`) | `0.377943` (`0.193233`) | Ghi nhận số đo CPU |
| 120° | `SOLAR_DualMamba` v2-F (`241140`, `SOLAR_DualMamba_v2F`) | `hpc-uit:276245` (`solar_v2_test_per_slice_results_ssimfp64.csv`) | `cuda` (`RTX 3050`) | `0.002260` dB (`0.000631`) | `0.000051` (`0.000023`) | `0.000004` (`0.000001`) | **PASS** (`PSNR` & `SSIM` & `RMSE`) |
| 120° | `SOLAR_DualMamba` v2-F (`241140`, `SOLAR_DualMamba_v2F`) | `hpc-uit:276245` (`solar_v2_test_per_slice_results_ssimfp64.csv`) | `cpu` (`i7-12650H`) | `12.586217` dB (`4.197200`) | `0.071391` (`0.029872`) | `0.028021` (`0.010748`) | Ghi nhận số đo CPU |

#### Khắc phục lỗi SSIM/TF32 bằng `float64` & đối chứng `hpc-uit:276245` (`*_ssimfp64.csv`)
- **Nguyên nhân gốc trước đây (`hpc-uit:142523` / `262088`):** `baselines/eval_utils.py:compute_slice_metrics` gọi `torchmetrics.functional.image.structural_similarity_index_measure` trực tiếp trên Tensor `float32` CUDA dưới cấu hình mặc định `cudnn.allow_tf32=True`, khiến phép tích chập Gaussian `11×11` dùng nhân TF32 (~10 bit mantissa) trên Hopper H200 và làm sai số hiệu phương sai `E[X^2] - (E[X])^2` trên các vùng mô phẳng lên tới `0.0326–0.0353` (`18–19/20` lát vượt ngưỡng `1e-3`).
- **Biện pháp sửa (`SSIM-FP64-FIX`, commit `638fa24`):** Nâng `pred_slice.double()`, `gt_slice.double()` và `data_range` sang `float64` riêng cho phép tính SSIM trong `baselines/eval_utils.py` và `scripts/evaluate_fbp.py` (không dùng TF32 bất kể cờ CUDA), trong khi giữ nguyên hoàn toàn `forward()` mô hình, `PSNR`, `RMSE` ở `float32` và giữ nguyên ngưỡng `T-INT2` (`PSNR <= 0.05 dB`, `SSIM <= 1e-3`).
- **Kết quả sau rescore trên cụm (`hpc-uit:276245`, toàn bộ `4/4` cấu hình PASS):** `max|ΔSSIM|` giảm từ `0.032577–0.035285` xuống **`0.000051–0.000289`** (`mean = 0.000023–0.000054`), thấp hơn ngưỡng `1e-3` từ `3.5×` đến `19.6×`; đồng thời `max|ΔPSNR|` giữ nguyên `0.001473–0.049417 dB` (`<= 0.05 dB`) và `max|ΔRMSE|` giữ nguyên `0.000002–0.000104`.
- **Đối chứng TF32 lịch sử trên RTX 3050 (`2026-12-04`, trước `SSIM-FP64-FIX`):** Khi giữ mặc định PyTorch (`cudnn.allow_tf32=True`, `matmul.allow_tf32=False`), `PSNR` của cả 4 cấu hình đã khớp `<= 0.05 dB`; việc giữ nguyên mặc định TF32 trong `demo/` đảm bảo `90° SOLAR_DualMamba` không bị trôi quá `0.05 dB` tại `L094:95` (`0.049417 dB` vs `0.050485 dB` nếu tắt hết TF32).

### 3. `T-INT3` & `T-INT4` — Thời gian suy luận 1 lát mẫu (`L058_FD_3_1.CT.00000022`, warm-up 1 lần, `torch.cuda.synchronize`)

| Góc quét | Phương pháp | Thiết bị GPU (`NVIDIA GeForce RTX 3050 6GB Laptop GPU`) | Thiết bị CPU (`12th Gen Intel(R) Core(TM) i7-12650H`) | Mục tiêu CPU `≤ 60 s` (`T-INT4`) |
| :---: | :--- | ---: | ---: | :---: |
| 90° | `FBP` (`build_cache_fbp_op`, `512→256`) | `0.0042 s` | `0.0473 s` | PASS |
| 90° | `LEARN` (`225093`) | `0.0927 s` | `1.1479 s` | PASS |
| 90° | `SOLAR_DualMamba` v2-F (`242359`, `scan_impl=python`) | `0.3236 s` | `3.4480 s` | PASS |
| 120° | `FBP` (`build_cache_fbp_op`, `512→256`) | `0.0043 s` | `0.0509 s` | PASS |
| 120° | `LEARN` (`126792`) | `0.1010 s` | `1.1259 s` | PASS |
| 120° | `SOLAR_DualMamba` v2-F (`241140`, `scan_impl=python`) | `0.3278 s` | `3.3898 s` | PASS |
