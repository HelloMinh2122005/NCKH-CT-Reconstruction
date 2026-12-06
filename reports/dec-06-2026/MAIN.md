# BÁO CÁO TIẾN ĐỘ VÀ KẾT QUẢ THỰC NGHIỆM (06/12/2026)

**Dự án:** Tái tạo ảnh CT góc giới hạn (*Limited-Angle CT Reconstruction*) trên tập AAPM Mayo Clinic  
**Ngày chốt báo cáo:** 2026-12-06  
**Mốc cập nhật:** Từ báo cáo `30/11/2026` đến sau khi hoàn tất chiến dịch `SOLAR_DualMamba v2`, đánh giá `T4.1–T4.5`, demo `T7.2 PASS`, và đánh giá lại toàn bộ SSIM tập kiểm thử ở độ chính xác `float64` (`hpc-uit:276245`).

---

## Phạm vi số liệu, giao thức & nguồn chứng thực

1. **Cách ly tuyệt đối khỏi Pilot 1-BN & Legacy DGX-A100:** Toàn bộ số liệu định lượng dưới đây thuộc chiến dịch **55 bệnh nhân (`8,218` lát cắt huấn luyện)** trên cụm **HPC-UIT** (`NVIDIA H200 SXM 141GB`). Không sử dụng bất kỳ số liệu nào từ pilot 1 bệnh nhân (`L143`, `99` lát train, như `hpc-uit:10667`, `26535`, `42423`, `reports/nov-07-2026/`) hay từ cụm DGX-A100 trước đây.
2. **Phân chia dữ liệu đóng băng (`60` BN AAPM Mayo Clinic, `256×256`):**
   - **Train:** `55` bệnh nhân (**`8,218`** lát cắt), kiểm chứng `[SPLIT GUARD OK] AAPM stage='fit': {'train': 8218, 'val': 133}` trong toàn bộ log huấn luyện.
   - **Validation:** `1` bệnh nhân (`L110`, **`133`** lát cắt) — chỉ dùng để chọn checkpoint tốt nhất và quyết định cấu hình `v2` (`V2.9`, `hpc-uit:261450`), **không** dùng làm kết quả kiểm thử.
   - **Test (Frozen Cohort):** `4` bệnh nhân mù độc lập (`L058`: `210`, `L064`: `209`, `L094`: `136`, `L107`: `202` = **`757` lát cắt**).
3. **Hình học quét, ngân sách & điều kiện tái lập:**
   - **Hình học Fan-Beam:** $D_{SO} = 600\text{ mm}$, $D_{OD} = 290\text{ mm}$ ($D_{SD} = 890\text{ mm}$), đầu thu `512` kênh trong $[-480, 480]\text{ mm}$, `64` views, lưới ảnh $256 \times 256$, **không nhiễu** (`poisson_level = 0`, `gaussian_level = 0`). Cung **`LA-90°`** ($[-45^\circ, +45^\circ]$) bỏ trống $50\%$ không gian Fourier ($180^\circ/360^\circ$); cung **`LA-120°`** ($[-60^\circ, +60^\circ]$) bỏ trống $\approx 33.3\%$ ($120^\circ/360^\circ$).
   - **Huấn luyện & Phần cứng:** `MAX_EPOCHS = 30`, `batch_size = 1`, `FP32` mặc định, `seed = 42` (`pl.seed_everything(42, workers=True)`), **single run** cho mỗi cấu hình (trừ `LEARN 90°` có rerun sạch `hpc-uit:225093` công bố cùng run 1 phân kỳ `hpc-uit:92482`). Toàn bộ huấn luyện, kiểm thử và đo độ trễ chạy trên **`NVIDIA H200 MIG 2g.35gb`** (`partition=normal`); riêng sinh dữ liệu/FBP (`10432`, `42456`, `78390`), chẩn đoán GPU (`221520`), rescore validation `L110` (`261450`), và kết xuất định tính (`265874`) chạy trên `MIG 1g.18gb` (`partition=small`).
4. **Quy chuẩn Metric, `float64` SSIM & Thống kê:**
   - Mọi phép đo test tính từng lát cắt (`batch_size = 1`) với dải động `data_range = (gt_slice.amin(), gt_slice.amax())` (`gt_minmax`).
   - Sau phát hiện `cudnn.allow_tf32=True` gây sai số tích chập Gaussian TF32 trong `torchmetrics`, toàn bộ tập kiểm thử 4 BN (`757` lát × `16` checkpoint + `FBP` `90°`/`120°`) đã được **chấm lại SSIM ở `float64`** tại job **`hpc-uit:276245`** (`commit 638fa24`, dùng đúng các checkpoint đóng băng). **PSNR và RMSE giữ nguyên 100%** từ các job kiểm thử gốc (`max|ΔPSNR| = 0.000000 dB`, `max|ΔRMSE| = 0.00000000`).
   - Giá trị tổng hợp là **Mean ± Std (`ddof = 1`) trên `n = 4` trung bình theo bệnh nhân**. Với `n = 4` mẫu độc lập cấp bệnh nhân, xác suất cực trị hai phía nhỏ nhất là $p_{\min} = 2 \times 0.5^4 = 0.125 > 0.05$, nên báo cáo **không tuyên bố ý nghĩa thống kê** và chỉ báo cáo hiệu số bắt cặp `Δ ± Std (ddof=1)` cùng tỷ số thắng `k/4`.
5. **Tệp dữ liệu CSV kèm theo (sinh hoàn toàn bằng Python từ `reports/hpc-uit-55p/` và log cụm):**
   - [benchmark_results.csv](benchmark_results.csv) — Bảng chính 4 BN (`90°` & `120°`), `float64` SSIM `276245`, chi phí `T4.3` & độ trễ/VRAM `T4.4` (`263211`).
   - [ablation_results.csv](ablation_results.csv) — Wave B (`90°`) & Wave C (`120°`) ablation trên `v1` (`141770`/`143289` + `276245`).
   - [per_patient_results.csv](per_patient_results.csv) — Kết quả từng bệnh nhân (`L058`, `L064`, `L094`, `L107`) cho toàn bộ `18` nhóm mô hình/ablation, kèm `psnr_job` và `ssim_job`.
   - [paired_deltas_main.csv](paired_deltas_main.csv) — Hiệu số bắt cặp `SOLAR_v2F − Baseline` theo từng bệnh nhân, `ddof=1` và `wins k/4`.
   - [ssim_tf32_vs_fp64.csv](ssim_tf32_vs_fp64.csv) — Đối chiếu SSIM `TF32` cũ vs `float64` mới (`hpc-uit:276245`) kèm `ΔSSIM` theo 4 BN và từng lát (`N=757`).

---

## 1. Tiến độ tổng thể & những gì đã làm (cập nhật từ mốc 30/11 → 06/12/2026)

### 1.1. Tổng quan tiến độ theo pha trong `.lab/THESIS_CHECKPOINT.md` (`73/86` hoàn tất)

| Pha / Nhóm hạng mục | Hoàn tất / Tổng | Trạng thái chính | Ghi chú xác minh |
|:---|:---:|:---|:---|
| Quyết định dự án & Tiền mốc 20/11 | `17/17` | **Hoàn tất** | Split 55/1/4, hình học `600/290 mm`, env `9610`, FBP `10432`/`42456`, spec ablation `v1`, Change 35 |
| `T0` Gỡ chặn hạ tầng & bảo vệ cache | `9/9` | **Hoàn tất** | Quota `/datastore`, đọc thuần cache `gt_size_256/` (`14088c2`), `split_guards` (`438a4e5`), Slurm lint (`44819aa`) |
| `T0b` Vệ sinh & cách ly hồ sơ pilot | `4/4` | **Hoàn tất** | Gắn `QUARANTINED` lên báo cáo pilot 1-BN, sửa `CHECKPOINT.md`, đính chính số lát test (`757`) |
| `T1` Dữ liệu 55 BN, ngân sách & công cụ | `13/13` | **Hoàn tất** | Raw SHA-256 `9,108/9,108`, cache `78390` (khớp `10432` `T1.2b`), chốt `E = 30`, tách `saved_models_55p/`, dispatcher v2 |
| `T2` Huấn luyện & kiểm thử Wave A (`90°`) | `9/9` | **Hoàn tất** | `90890`, `91646`, `92482`, `98349`, `99107`, `100299`, `106034`, `111206`; cổng `T2.G` bổ sung rerun `225093` |
| `T3` Huấn luyện & kiểm thử Wave C (`120°` + `abl-b`) | `5/5` | **Hoàn tất** | `115155`, `126792`, `129061`, `131003`, `135245`; kiểm thử `142523` & `143289` |
| `V2.1–V2.10` Chiến dịch `SOLAR_DualMamba v2` & `LEARN_90_rerun` | `10/10` | **Hoàn tất** | Triển khai 5 spec (`45c530c`), diag `221520`, smoke `222568`, train `v2-P`/`v2-F`, chọn `v2-F` (`261450`), test `262088` |
| `T4` Phân tích kết quả, chi phí, độ trễ & hình | `5/5` | **Hoàn tất** | `campaign.md` (`T4.1`–`T4.2` cập nhật `276245`), `cost-table-T4.3.md` (`T4.3`–`T4.4` `263211`), `T4.5` (`265874`, `11/11` MD5) |
| `T7` Ứng dụng Demo (`demo/`, nhánh `main`) | `1/4` | **Code & `T7.2` PASS; chờ ghi hình `T7.3`** | **`T7.2 [x]` PASS** (`53/53` pytest trên `99d82b8`/`638fa24` & `276245`); **`T7.3 PARTIAL_PASS`** (chỉ chờ user chạy & lưu ảnh/video vào `kltn/`); `T7.1` đã có code & UI test trong `demo/` nhưng giữ `[ ]`; `T7.4` chờ user duyệt |
| `T5` Viết đề cương & luận văn | `0/6` | **Đang mở** | Chưa tới hạn (`2026-12-24`): `T5.1–T5.6` dùng trực tiếp kết quả `T4` đã khóa |
| `T6` Kiểm duyệt tự động, 4-lens & nộp | `0/4` | **Đang mở** | Chưa tới hạn (`2026-12-29`): `T6.1–T6.4` |
| **Tổng cộng** | **`73/86`** | **Còn `13` hạng mục mở** | Dữ liệu thực nghiệm, kiểm thử cụm & phần mềm demo đã sẵn sàng cho pha viết luận văn |

### 1.2. Các mốc hoàn thành mới từ `30/11` đến `06/12/2026`

1. **Chẩn đoán toán tử & smoke tốc độ (`V2.1–V2.3`):** Triển khai đầy đủ kiến trúc `v2` tại commit `45c530c` (`untie_regularizer`, `selective_scan_fn` CUDA, `sino_target=consistent/rel`, `val_metric_range=gt_minmax`, `cg_curv_guard=True`); xác minh toán tử CUDA và tương đương `fastscan` tại `hpc-uit:221520` (`gate-diag.md`) và đo tốc độ 200 bước tại `hpc-uit:222568` (`gate-smoke.md`).
2. **Huấn luyện `v2-P` (`K=14` untied), `v2-F` (`K=8` untied) & `LEARN 90° rerun` (`V2.4–V2.8`):** `LEARN_90_rerun` (`hpc-uit:225093`) hoàn tất 30 epoch sạch sẽ không tái phân kỳ. Dù 3 job `v2` đầu bị ngắt giữa epoch 14–15 ngày `2026-12-01` do lỗi hạn mức đĩa tài khoản dùng chung (`OSError: [Errno 122] Disk quota exceeded`), cả 3 được khôi phục nguyên trạng từ `last.ckpt` (`ALLOW_RESUME=1`) và hoàn tất đủ 30/30 epoch với `0` `nonfinite_steps` và `0` `cg_guard_hits`.
3. **Cổng chọn cấu hình `V2.9` & Test đơn lần `V2.10`:** Rescore validation `L110` (`hpc-uit:261450`, `gate-selection.md`) cho thấy `v2-F` dẫn trung bình 2 góc (`34.4881` vs `33.4247 dB` của `v2-P`, `+1.0634 dB > 0.05 dB`), từ đó đóng băng **`SOLAR_DualMamba_v2F`** cho cả `90°` và `120°`, và chạy test 4 BN đúng một lần tại `hpc-uit:262088`.
4. **Hoàn tất phân tích `T4.3–T4.5` & Demo `T7.2`:** Đo độ trễ/Peak VRAM suy luận trên `MIG 2g.35gb` (`hpc-uit:263211`), kết xuất lưới hình định tính 4 lát cắt đại diện (`hpc-uit:265874`, `11/11` tệp MD5 khớp máy cục bộ), sửa triệt để lệch lưới FBP `T-INT1` và lỗi SSIM `TF32` (`commit 638fa24`, `demo/ commit 99d82b8`, `53/53` pytest PASS).
5. **Nghiệm thu đánh giá lại SSIM `float64` (`hpc-uit:276245`):** Chấm lại toàn bộ 4 BN test (`757` lát) cho `16` checkpoint đóng băng + `FBP 90°/120°` ở `float64`; script `verify_ssimfp64_rescore.py` kiểm định **PASS 100%** với `max|ΔPSNR| = 0.000000 dB`, `max|ΔRMSE| = 0.00000000`.

### 1.3. Bảng truy xuất toàn bộ Slurm job trên HPC-UIT (chiến dịch 55 BN)

| Nhóm | Job ID | Script / Vai trò | Cấu hình / Góc | Trạng thái (`Elapsed`, `MIG`) | Kết quả / Đầu ra chính |
|:---|:---|:---|:---|:---|:---|
| Dữ liệu / FBP | `hpc-uit:10432` | `generate_la_dataset.sh` | `LA-90°` cache + FBP test | `COMPLETED` (`02:13`, `small`) | FBP `90°` 4 BN: `12.2725 dB` (`10432.out`) |
| Dữ liệu / FBP | `hpc-uit:42456` | `generate_la_dataset_120.sh` | `LA-120°` cache + FBP test | `COMPLETED` (`05:09`, `small`) | FBP `120°` 4 BN: `13.9015 dB` (`42456.out`) |
| Dữ liệu / FBP | `hpc-uit:78390` | `generate_la_dataset.sh` | Tái sinh cache train `90°` + `T1.2b` | `COMPLETED` (`08:02`, `small`) | Khớp 100% FBP `10432` (`8,218/133/757`) |
| Wave A (`90°`) | `hpc-uit:90890` | `train_solar_dualmamba_la.sh` | `v1` `K=8` tied `90°` | `COMPLETED` (`39h34m35s`, `2g.35gb`) | Best ep28 (`val_psnr=32.0122` unit), VRAM `5386.12 MB` |
| Wave A (`90°`) | `hpc-uit:92482` | `train_learn_la.sh` | `LEARN 90°` Run 1 (đã thay thế) | `COMPLETED` (`10h21m35s`, `2g.35gb`) | Phân kỳ ep9 (`30.80→4.35 dB`); best ep8 (`30.8147`) |
| Wave A (`90°`) | `hpc-uit:99107` | `train_regformer_la.sh` | `RegFormer 90°` | `COMPLETED` (`18h02m09s`, `2g.35gb`) | Best ep25 (`val_psnr=32.0065`), VRAM `4296.71 MB` |
| Wave A (`90°`) | `hpc-uit:98349` | `train_dudotrans_la.sh` | `DuDoTrans 90°` | `COMPLETED` (`02h10m33s`, `2g.35gb`) | Best ep28 (`val_psnr=24.2597`), VRAM `735.47 MB` |
| Wave A Test | `hpc-uit:136448` | `test_benchmark_hpcuit.sh` | Test 4 BN `90°` & `120°` (bản gốc) | `COMPLETED` (`11:18`, `2g.35gb`) | `benchmark_per_slice_results.csv` (`6,056` dòng) |
| Wave B (`90°`) | `hpc-uit:106034` | `train_*_ablate_a.sh` | `abl-a` (No Sino, `v1`) | `COMPLETED` (`25h49m52s`, `2g.35gb`) | Best ep28 (`31.7462`), VRAM `2551.35 MB` |
| Wave B (`90°`) | `hpc-uit:91646` | `train_*_ablate_b.sh` | `abl-b` (GD DC, `v1`) | `COMPLETED` (`23h28m07s`, `2g.35gb`) | Best ep25 (`30.2868`), VRAM `5355.79 MB` |
| Wave B (`90°`) | `hpc-uit:111206` | `train_*_ablate_c.sh` | `abl-c` (Conv2D Sino, `v1`) | `COMPLETED` (`26h18m30s`, `2g.35gb`) | Best ep25 (`31.5671`), VRAM `2606.71 MB` |
| Wave B (`90°`) | `hpc-uit:100299` | `train_*_ablate_d.sh` | `abl-d` (Res-CNN Reg, `v1`) | `COMPLETED` (`37h57m03s`, `2g.35gb`) | Best ep28 (`31.7615`), VRAM `3824.58 MB` |
| Wave B Test | `hpc-uit:141770` | `test_wave_b_ablation_hpcuit.sh` | Test `abl-a/b/c/d 90°` | `COMPLETED` (`08:53`, `2g.35gb`) | `wave_b_ablation_90_per_slice_results.csv` (`3,028`) |
| Wave C (`120°`) | `hpc-uit:115155` | `train_solar_dualmamba_la_120.sh` | `v1` `K=8` tied `120°` | `COMPLETED` (`39h39m50s`, `2g.35gb`) | Best ep17 (`val_psnr=34.5662` unit), VRAM `5386.12 MB` |
| Wave C (`120°`) | `hpc-uit:126792` | `train_learn_la_120.sh` | `LEARN 120°` | `COMPLETED` (`10h09m58s`, `2g.35gb`) | Best ep27 (`val_psnr=35.9203`), VRAM `422.56 MB` |
| Wave C (`120°`) | `hpc-uit:129061` | `train_regformer_la_120.sh` | `RegFormer 120°` | `COMPLETED` (`17h41m14s`, `2g.35gb`) | Best ep25 (`val_psnr=35.6023`), VRAM `4296.71 MB` |
| Wave C (`120°`) | `hpc-uit:131003` | `train_dudotrans_la_120.sh` | `DuDoTrans 120°` | `COMPLETED` (`02h04m49s`, `2g.35gb`) | Best ep18 (`val_psnr=26.6571`), VRAM `735.47 MB` |
| Wave C (`120°`) | `hpc-uit:135245` | `train_*_ablate_b.sh` (`120°`) | `abl-b 120°` (`v1`) | `COMPLETED` (`23h24m47s`, `2g.35gb`) | Best ep25 (`33.3483`), VRAM `5355.79 MB` |
| Wave C Tests | `hpc-uit:142523` / `143289` | `test_wave_c_120*` / `test_wave_b*` | Test 4 BN `120°` & `abl-b 120°` | `COMPLETED` (`05:44` / `01:27`, `2g.35gb`) | `wave_c_120` (`3,028`) & `wave_b_ablation_120` (`757`) |
| `v2` Chẩn đoán | `hpc-uit:221520` | `diag_solar_v2_gpu_hpcuit.sh` | `T-FS1/2`, `T-F3a–e`, `T-F2b`, `T-D1` | `FAILED` ở Bước 1 (`01:02`, `1g.18gb`) | Bước 2 hoàn tất đủ 2 JSON (`diag_gpu_{90,120}_221520.json`) |
| `v2` Smoke | `hpc-uit:222568` | `smoke_solar_v2_timing_hpcuit.sh` | 200 bước `v2-P/F` & `V1_PY/CUDA` | `COMPLETED` (`08:30`, `2g.35gb`) | `V1_CUDA` giảm `-22.92 min/ep`, VRAM `5.26→3.04 GB` |
| `LEARN` Rerun | `hpc-uit:225093` | `train_learn_la_90_rerun.sh` | `LEARN 90°` rerun sạch (`seed=42`) | `COMPLETED` (`09h56m43s`, `2g.35gb`) | Không phân kỳ ep9 (`31.10 dB`); best ep28 (`32.5138`) |
| `v2-P 90°` | `hpc-uit:223613+243141` | `train_solar_v2p_90.sh` | `K=14` untied (`val-only`) | `223613` `Errno 122` ep15 → `243141` `COMPLETED` (`26h43m+25h09m`, `2g.35gb`) | Best ep18 (`30.0971`); val bất ổn; VRAM `4910.49 MB` |
| `v2-P 120°` | `hpc-uit:224315+241755` | `train_solar_v2p_120.sh` | `K=14` untied (`val-only`) | `224315` `Errno 122` ep15 → `241755` `COMPLETED` (`25h35m+24h59m`, `2g.35gb`) | Best ep28 (`36.7523`); `0` `cg_guard`; VRAM `4910.49 MB` |
| `v2-F 90°` | `hpc-uit:225869+242359` | `train_solar_v2f_90.sh` | `K=8` untied (**Final**) | `225869` `Errno 122` ep14 → `242359` `COMPLETED` (`14h22m+15h54m`, `2g.35gb`) | Best ep29 (`32.6964`); `0` `cg_guard`; VRAM `3117.55 MB` |
| `v2-F 120°` | `hpc-uit:241140` *(sau `231221`)* | `train_solar_v2f_120.sh` | `K=8` untied (**Final**) | `231221` `Errno 122` 21s → `241140` `COMPLETED` (`29h41m30s`, `2g.35gb`) | Best ep28 (`36.2798`); `0` `cg_guard`; VRAM `3117.55 MB` |
| `v2` Chọn & Test | `hpc-uit:261450` | `rescore_val_l110_hpcuit.sh` | `V2.9` val `L110` (`133` lát × `6`) | `COMPLETED` (`05:30`, `1g.18gb`) | Chốt `v2-F` (`34.4881` vs `v2-P` `33.4247 dB`), SSIM TF32 |
| `v2` Chọn & Test | `hpc-uit:262088` | `test_solar_v2_hpcuit.sh` | `V2.10` test `v2-F` (`90°/120°`) + `LEARN_90_rerun` | `COMPLETED` (`06:00`, `2g.35gb`) | `solar_v2_test_per_slice_results.csv` (`2,271` dòng) |
| Phân tích `T4` | `hpc-uit:263211` | `benchmark_latency_hpcuit.sh` | `T4.4` latency & Peak VRAM (`6` mô hình) | `COMPLETED` (`01:57`, `2g.35gb`) | `benchmark_latency_t4_results.csv` (`20` warm / `100` test) |
| Phân tích `T4` | `hpc-uit:265874` | `render_t4_qualitative_hpcuit.sh` | `T4.5` 4 lát cắt đại diện (`7` cột × `2` góc) | `COMPLETED` (`00:36`, `1g.18gb`) | `10` PNG + `qualitative_metadata.json` (`11/11` MD5) |
| Sửa `SSIM-FP64` | `hpc-uit:276245` | `rescore_test_ssimfp64_hpcuit.sh` | Đánh giá lại SSIM `float64` toàn bộ test (`7` CSV) | `COMPLETED` (`36:06`, `2g.35gb`) | Toàn bộ `*_ssimfp64.csv` (`max\|ΔPSNR\|=0`, `max\|ΔRMSE\|=0`) |

---

## 2. Kết quả thực nghiệm chính thức (55 BN, SSIM `float64 hpc-uit:276245`)

### 2.1. Bảng kết quả chính (`90°` & `120°`, `Mean ± Std ddof=1` trên `4` BN / `757` lát)

**Chú thích nguồn:** `PSNR` và `RMSE` giữ nguyên từ các job kiểm thử gốc (`10432`, `42456`, `136448`, `142523`, `262088`), trong khi toàn bộ giá trị `SSIM` trong Bảng 2.1 là **`float64`** từ **`hpc-uit:276245`**. Chi tiết từng bệnh nhân xem [per_patient_results.csv](per_patient_results.csv).

| Góc | Phương pháp | Train Job | PSNR (dB) [Nguồn] | SSIM `float64` (`hpc-uit:276245`) | RMSE [Nguồn] | Vai trò |
|:---:|:---|:---|:---:|:---:|:---:|:---|
| **90°** | `FBP` (Ram-Lak) | — | 12.2725 ± 0.1567 (`10432`) | 0.5165 ± 0.1164 (`276245`) | 0.289391 ± 0.010774 (`10432`) | Chính thức |
| **90°** | `DuDoTrans` | `98349` | 22.3081 ± 0.8144 (`136448`) | 0.6962 ± 0.0276 (`276245`) | 0.089993 ± 0.008791 (`136448`) | Chính thức |
| **90°** | `LEARN_90_rerun` | `225093` | 31.0464 ± 2.1455 (`262088`) | 0.9113 ± 0.0123 (`276245`) | 0.028325 ± 0.006972 (`262088`) | **Chính thức** |
| **90°** | `RegFormer` | `99107` | 30.6476 ± 1.7726 (`136448`) | 0.8958 ± 0.0126 (`276245`) | 0.029510 ± 0.006056 (`136448`) | Chính thức |
| **90°** | `SOLAR_DualMamba_v1` (`K=8` tied) | `90890` | 30.3109 ± 1.7958 (`136448`) | 0.8780 ± 0.0109 (`276245`) | 0.030732 ± 0.006417 (`136448`) | Mốc `v1` |
| **90°** | **`SOLAR_DualMamba_v2F`** (`K=8` untied) | `225869+242359` | **31.5998 ± 2.1644** (`262088`) | **0.9139 ± 0.0190** (`276245`) | **0.026724 ± 0.006458** (`262088`) | **Đề xuất cuối** |
| **90°** | *`LEARN` (ep 8 pre-div, công bố phụ)* | `92482` | *28.9083 ± 1.5884* (`136448`) | *0.8769 ± 0.0117* (`276245`) | *0.036073 ± 0.007200* (`136448`) | *Công bố minh bạch (đã thay bởi `225093`)* |
| **120°** | `FBP` (Ram-Lak) | — | 13.9015 ± 0.6163 (`42456`) | 0.5560 ± 0.1031 (`276245`) | 0.218877 ± 0.019228 (`42456`) | Chính thức |
| **120°** | `DuDoTrans` | `131003` | 24.8938 ± 0.7976 (`142523`) | 0.7344 ± 0.0301 (`276245`) | 0.063017 ± 0.008616 (`142523`) | Chính thức |
| **120°** | `LEARN` | `126792` | 34.8805 ± 1.9183 (`142523`) | 0.9469 ± 0.0068 (`276245`) | 0.018088 ± 0.003850 (`142523`) | Chính thức |
| **120°** | `RegFormer` | `129061` | 34.8671 ± 2.0487 (`142523`) | 0.9506 ± 0.0102 (`276245`) | 0.018234 ± 0.003953 (`142523`) | Chính thức |
| **120°** | `SOLAR_DualMamba_v1` (`K=8` tied) | `115155` | 33.1607 ± 1.7929 (`142523`) | 0.9144 ± 0.0109 (`276245`) | 0.022288 ± 0.004341 (`142523`) | Mốc `v1` |
| **120°** | **`SOLAR_DualMamba_v2F`** (`K=8` untied) | `241140` | **35.7114 ± 2.2679** (`262088`) | **0.9529 ± 0.0100** (`276245`) | **0.016567 ± 0.003930** (`262088`) | **Đề xuất cuối** |

### 2.2. Hiệu số bắt cặp theo bệnh nhân (`SOLAR_DualMamba_v2F − Baseline`, `ddof=1`, `thắng k/4`)

Toàn bộ giá trị đầy đủ xem [paired_deltas_main.csv](paired_deltas_main.csv) (không tuyên bố ý nghĩa thống kê do $n = 4, p_{\min} = 0.125 > 0.05$).

| Góc | Cặp so sánh (`v2-F − Ref`) | $\Delta\text{PSNR}$ (dB) [Thắng] | $\Delta\text{SSIM}$ (`float64`) [Thắng] | $\Delta\text{RMSE}$ [Thắng] | Chi tiết `ΔSSIM` từng BN (`L058 / L064 / L094 / L107`) |
|:---:|:---|:---:|:---:|:---:|:---|
| **90°** | `v2-F − LEARN_90_rerun` | **+0.5534 ± 0.1540** [`4/4`] | **+0.0027 ± 0.0085** [**`2/4`**] | **-0.001601 ± 0.000583** [`4/4`] | `-0.0012 / +0.0002 / +0.0152 / -0.0035` |
| **90°** | `v2-F − RegFormer` | **+0.9522 ± 0.4603** [`4/4`] | **+0.0182 ± 0.0271** [`4/4`] | **-0.002786 ± 0.000779** [`4/4`] | `+0.0046 / +0.0051 / +0.0588 / +0.0043` |
| **90°** | `v2-F − SOLAR_v1` | **+1.2889 ± 0.3746** [`4/4`] | **+0.0359 ± 0.0243** [`4/4`] | **-0.004007 ± 0.000194** [`4/4`] | `+0.0234 / +0.0267 / +0.0721 / +0.0214` |
| **90°** | `v2-F − DuDoTrans` | **+9.2917 ± 1.7555** [`4/4`] | **+0.2178 ± 0.0138** [`4/4`] | **-0.063269 ± 0.006637** [`4/4`] | `+0.2348 / +0.2177 / +0.2177 / +0.2009` |
| **90°** | `v2-F − FBP` | **+19.3273 ± 2.2882** [`4/4`] | **+0.3974 ± 0.0980** [`4/4`] | **-0.262666 ± 0.013872** [`4/4`] | `+0.4718 / +0.4588 / +0.2578 / +0.4013` |
| **120°** | `v2-F − LEARN` | **+0.8309 ± 0.5029** [`4/4`] | **+0.0060 ± 0.0057** [`4/4`] | **-0.001521 ± 0.000659** [`4/4`] | `+0.0061 / +0.0026 / +0.0140 / +0.0014` |
| **120°** | `v2-F − RegFormer` | **+0.8443 ± 0.2205** [`4/4`] | **+0.0023 ± 0.0007** [`4/4`] | **-0.001667 ± 0.000077** [`4/4`] | `+0.0033 / +0.0019 / +0.0024 / +0.0015` |
| **120°** | `v2-F − SOLAR_v1` | **+2.5507 ± 0.4827** [`4/4`] | **+0.0385 ± 0.0191** [`4/4`] | **-0.005721 ± 0.000700** [`4/4`] | `+0.0311 / +0.0306 / +0.0668 / +0.0254` |
| **120°** | `v2-F − DuDoTrans` | **+10.8176 ± 1.6510** [`4/4`] | **+0.2185 ± 0.0217** [`4/4`] | **-0.046450 ± 0.005318** [`4/4`] | `+0.2469 / +0.2242 / +0.2008 / +0.2023` |
| **120°** | `v2-F − FBP` | **+21.8099 ± 2.8475** [`4/4`] | **+0.3969 ± 0.0933** [`4/4`] | **-0.202310 ± 0.022093** [`4/4`] | `+0.4720 / +0.4486 / +0.2637 / +0.4034` |

- **Đánh đổi PSNR–SSIM tại `LA-90°` (`v2-F` vs `LEARN_90_rerun`):** Ở bài toán khuyết góc nặng `90°`, `SOLAR_DualMamba_v2F` dẫn **`4/4`** bệnh nhân về PSNR (`+0.5534 ± 0.1540 dB`: `L058 +0.6196`, `L064 +0.5754`, `L094 +0.6859`, `L107 +0.3327`) và RMSE (`-0.001601 ± 0.000583`, `4/4`), nhưng trên `SSIM float64` chỉ thắng **`2/4`** bệnh nhân (`L094 +0.0152`, `L064 +0.0002`) và thua nhẹ ở `L058` (`-0.0012`) cùng `L107` (`-0.0035`), đạt trung bình `+0.0027 ± 0.0085`. Ngược lại, tại **`LA-120°`**, `v2-F` dẫn **`4/4`** bệnh nhân trên **cả 3 metric** trước toàn bộ mô hình đối sánh (`+0.8309 dB` / `+0.0060` trước `LEARN`; `+0.8443 dB` / `+0.0023` trước `RegFormer`).

### 2.3. Nghiên cứu bóc tách trên `v1` (`Ablation A–D`) & Chuyển tiếp `v1 → v2`

#### Bảng 2.3a. Nghiên cứu bóc tách Wave B (`90°`) & Wave C (`120°`) trên cấu hình `v1` ([ablation_results.csv](ablation_results.csv))

> **Lưu ý tham chiếu (`review-v2-test-20261204.md`):** Các biến thể `Ablations A–D` được huấn luyện dưới cấu hình **`v1`** (`K=8` tied, `scan_impl=python`, `sino_target=measured`, `val_metric_range=unit`, `cg_curv_guard=False`), nên được đối chiếu trực tiếp với **`SOLAR_DualMamba_v1`** (`90890`/`115155`). Tại `120°`, `abl-a/c/d` giữ nguyên `not run` theo quyết định phạm vi `H1`.

| Biến thể (`v1`) | Góc | Mô tả thay đổi | PSNR (`ddof=1`) | SSIM `fp64` (`276245`) | RMSE | $\Delta\text{PSNR}$ vs `v1` [Thắng] | $\Delta\text{SSIM}$ vs `v1` (`fp64`) [Thắng] |
|:---|:---:|:---|:---:|:---:|:---:|:---:|:---:|
| **`SOLAR_v1` (Ref)** | `90°` | Đầy đủ (`v1`, `136448`) | 30.3109 ± 1.7958 | 0.8780 ± 0.0109 | 0.030732 ± 0.006417 | — | — |
| `abl-a` (`106034/141770`) | `90°` | Bỏ nhánh sinogram | 30.1770 ± 1.9148 | 0.8776 ± 0.0087 | 0.031378 ± 0.006821 | -0.1339 ± 0.1753 [`1/4`] | **-0.0004 ± 0.0042** [`1/4`] |
| `abl-b` (`91646/141770`) | `90°` | Thay CG bằng 1 bước GD | 28.5133 ± 2.0542 | 0.8523 ± 0.0104 | 0.038119 ± 0.009205 | **-1.7976 ± 0.2725** [`0/4`] | **-0.0257 ± 0.0044** [`0/4`] |
| `abl-c` (`111206/141770`) | `90°` | Conv2D thay Bi-Mamba sino | 29.8647 ± 1.9047 | 0.8714 ± 0.0089 | 0.032675 ± 0.007096 | -0.4462 ± 0.1391 [`0/4`] | **-0.0066 ± 0.0039** [**`0/4`**] |
| `abl-d` (`100299/141770`) | `90°` | Res-CNN thay Swin prior | 30.1309 ± 1.7620 | 0.8757 ± 0.0101 | 0.031437 ± 0.006375 | -0.1800 ± 0.0588 [`0/4`] | -0.0023 ± 0.0022 [`1/4`] |
| **`SOLAR_v1` (Ref)** | `120°` | Đầy đủ (`v1`, `142523`) | 33.1607 ± 1.7929 | 0.9144 ± 0.0109 | 0.022288 ± 0.004341 | — | — |
| `abl-b` (`135245/143289`) | `120°` | Thay CG bằng 1 bước GD | 31.6583 ± 2.0918 | 0.9021 ± 0.0108 | 0.026738 ± 0.006392 | **-1.5024 ± 0.3940** [`0/4`] | -0.0124 ± 0.0173 [`1/4`] |

*(Cập nhật quan trọng sau `hpc-uit:276245`: **`abl-c` chuyển từ `1/4` (TF32) xuống `0/4` (`float64`)** ở SSIM vì `L094` đảo từ `+0.0001` thành `-0.0011`, và `abl-a` có trung bình `ΔSSIM` đổi dấu nhẹ từ `+0.0000` sang `-0.0004`.)*

#### Bảng 2.3b. Chuyển tiếp `v1 → v2-F` trên tập test 4 BN vs so sánh độ sâu `v2-P` trên **VALIDATION ONLY (`L110`, `hpc-uit:261450`)**

1. **Trên tập test 4 BN (`757` lát, `v2-F` `262088` vs `v1` `136448`/`142523`, SSIM `276245`):**
   - **`90°`:** `30.3109 → 31.5998 dB` (**`+1.2889 ± 0.3746 dB`**, `4/4`); SSIM `0.8780 → 0.9139` (**`+0.0359 ± 0.0243`**, `4/4`); RMSE `0.030732 → 0.026724` (**`-0.004007 ± 0.000194`**, `4/4`).
   - **`120°`:** `33.1607 → 35.7114 dB` (**`+2.5507 ± 0.4827 dB`**, `4/4`); SSIM `0.9144 → 0.9529` (**`+0.0385 ± 0.0191`**, `4/4`); RMSE `0.022288 → 0.016567` (**`-0.005721 ± 0.000700`**, `4/4`).
2. **VALIDATION ONLY — `L110` (`1` BN / `133` lát, `hpc-uit:261450`, **KHÔNG PHẢI TẬP TEST**; SSIM giữ `TF32` val-only):**

| Ứng viên | Cấu hình (`K`, untying) | Params | `L110` Val PSNR `90°` | `L110` Val PSNR `120°` | Mean 2 góc PSNR | `L110` Val SSIM `TF32` (`90° / 120°`) | Quyết định §5 (`V2.9`) |
|:---|:---|---:|---:|---:|---:|:---:|:---|
| `SOLAR_DualMamba_v1` | `K=8` tied | `225,414` | 31.5046 | 34.0482 | 32.7764 | `0.8958 / 0.9254` *(TF32)* | Mốc so sánh |
| `SOLAR_DualMamba_v2P` | `K=14` untied | `1,366,579` | 30.0972 | **36.7523** | 33.4247 | `0.8720 / 0.9555` *(TF32)* | Loại (**chỉ báo cáo val `L110`**, không test) |
| **`SOLAR_DualMamba_v2F`** | **`K=8` untied** | **`839,881`** | **32.6964** | 36.2798 | **34.4881** | `0.9181 / 0.9517` *(TF32)* | **CHỌN ĐÓNG BĂNG (`+1.0634 dB > 0.05 dB`)** |

*(Cảnh báo: `v2-P` không được đánh giá trên tập test 4 BN theo giao thức tiền đăng ký một cấu hình cho cả 2 góc `gate-selection.md`. Rescore `float64` trên `L110` không chạy vì tùy chọn và cổng `V2.9` chỉ xét `PSNR`.)*

### 2.4. Chi phí huấn luyện (`T4.3`), Độ trễ & Peak VRAM suy luận (`T4.4`), Hình định tính (`T4.5`) & Demo (`T7.2`)

#### Bảng 2.4a. Chi phí huấn luyện (`T4.3`) và hiệu năng suy luận (`T4.4`, `hpc-uit:263211` trên `MIG 2g.35gb`, `batch=1`, `FP32`)

| Mô hình / Biến thể | Params | Toán tử / `forward()` | Train `min/ep` (`90° / 120°`) | Wall-clock `30 ep` (`90° / 120°`) | Peak Train VRAM | Latency `90°` (`ms`) [`263211`] | Throughput | Infer Peak VRAM |
|:---|---:|:---|:---:|:---:|---:|---:|---:|---:|
| `FBP` | `0` | `F = 1` | — | — | — | `2.053 ± 0.022` | `487.08 FPS` | `0.62 MB` |
| `DuDoTrans` | `129,554` | `A=0, F=1` *(+1A train)* | `4.29 / 4.10` | `02h10m33s / 02h04m48s` | `735.47 MB` | `11.307 ± 0.127` | `88.44 FPS` | `141.77 MB` |
| `LEARN` (`90°` rerun `225093`) | `841,372` | `A=14, F=14` | `19.73 / 20.17` | `09h56m43s / 10h09m56s` | `422.56 MB` | `56.766 ± 16.770` | `17.62 FPS` | `52.46 MB` |
| `RegFormer` | `1,228,948` | `A=14, F=14` | `35.78 / 35.09` | `18h02m08s / 17h41m13s` | `4296.71 MB` | `112.230 ± 1.894` | `8.91 FPS` | `274.27 MB` |
| `SOLAR_v1` (`python`) | `225,414` | `A ≤ 40, F ≤ 41` | `78.67 / 78.84` | `39h34m35s / 39h39m50s` | `5386.12 MB` | `194.276 ± 15.853` | `5.15 FPS` | `270.47 MB` |
| **`SOLAR_v2F` (`cuda`)** | **`839,881`** | **`A = 40, F = 41`** *(+1A train)* | **`58.87 / 58.93`** | `30h15m28s / 29h41m29s` | **`3117.55 MB`** | **`177.241 ± 12.806`** | **`5.64 FPS`** | **`273.07 MB`** |
| `SOLAR_v2P` (`val-only`) | `1,366,579` | `A = 70, F = 71` *(+1A train)* | `100.75 / 97.78` | `51h52m04s / 50h33m58s` | `4910.49 MB` | *not profiled* | — | — |
| `abl-a` / `abl-c` / `abl-d` (`90°`) | `87.8K / 172K / 268K` | `A ≤ 40, F ≤ 41` | `51.25 / 52.21 / 75.43` | `25h50m / 26h18m / 37h57m` | `2551 / 2607 / 3825 MB` | *not profiled* | — | — |
| `abl-b` (`90° / 120°`) | `225,406` | `A = 8, F = 9` | `46.70 / 46.59` | `23h28m06s / 23h24m46s` | `5355.79 MB` | *not profiled* | — | — |

- **`T4.5` Hình định tính (`hpc-uit:265874`, `11/11` tệp MD5 khớp trong `reports/hpc-uit-55p/figures_t4/`):** Bốn lát đại diện chọn không cherry-picking (trung vị `v2-F 90°`) là **`L058:210`**, **`L064:31`**, **`L094:84`**, **`L107:188`**, cửa sổ chung `[0.0, 1.0]`, thang sai số chung `vmax_err = 0.6045` (`90°`) và `0.4752` (`120°`). *Lưu ý minh bạch:* tiêu đề trên ảnh PNG `265874` (kết xuất trước commit `638fa24`) mang SSIM `TF32`, còn đối chiếu `float64` (`hpc-uit:276245`) cho 4 lát trên lần lượt là (`SOLAR v2-F` vs `LEARN` / `RegFormer` / `SOLAR v1`, PSNR dB & SSIM `fp64`):
  - `L058:210`: `90°` v2-F `29.7364 / 0.9124` vs LEARN `30.1898 / 0.9196`, RegFormer `29.5537 / 0.9059`, v1 `28.6183 / 0.8959`; `120°` v2-F `32.3693 / 0.9507` vs LEARN `32.3793 / 0.9446`, RegFormer `32.4133 / 0.9500`, v1 `31.6673 / 0.9286`.
  - `L064:31`: `90°` v2-F `31.1810 / 0.9040` vs LEARN `29.6818 / 0.9025`, RegFormer `29.5284 / 0.8963`, v1 `30.9062 / 0.8832`; `120°` v2-F `35.9659 / 0.9447` vs LEARN `34.4220 / 0.9374`, RegFormer `35.5927 / 0.9417`, v1 `34.1553 / 0.9153`.
  - `L094:84`: `90°` v2-F `34.5741 / 0.9415` vs LEARN `34.2780 / 0.9306`, RegFormer `33.5092 / 0.8806`, v1 `33.0310 / 0.8715`; `120°` v2-F `38.9227 / 0.9661` vs LEARN `38.0015 / 0.9570`, RegFormer `38.1498 / 0.9695`, v1 `36.0607 / 0.8983`.
  - `L107:188`: `90°` v2-F `31.9670 / 0.9277` vs LEARN `32.7216 / 0.9333`, RegFormer `31.7728 / 0.9268`, v1 `31.3793 / 0.9169`; `120°` v2-F `35.5021 / 0.9567` vs LEARN `35.1794 / 0.9565`, RegFormer `35.2418 / 0.9574`, v1 `33.8463 / 0.9402`.
- **`T7.2` Demo (`PASS`, `demo/ commit 99d82b8`, `NCKH-CT-Reconstruction commit 638fa24`):** Bộ kiểm thử **`53/53` pytest PASSED (`0` failed, `0` skipped)** trên RTX 3050 Laptop / i7-12650H: `T-INT1` khớp `fbp_u` cache với sai lệch **`0.00000000e+00`** trên CUDA (`3.31–4.29%` trên CPU), `T-INT2` **`4/4` PASS** đối chiếu `hpc-uit:276245` trên 20 lát mẫu (`max|ΔPSNR| <= 0.049417 dB <= 0.05`, **`max|ΔSSIM| = 0.000051–0.000289 <= 1e-3`**), `T-INT3/4` **`6/6` PASS** (RTX 3050 `0.331–0.341 s`, CPU `3.35–3.48 s` cho `SOLAR v2-F`), và Streamlit `/_stcore/health` HTTP 200. Cổng `T7.3` đạt **`PARTIAL_PASS`** (chờ người dùng chạy tương tác lưu ảnh/video vào `kltn/`).

---

## 3. Tổng hợp các giả thiết đã kiểm chứng

| # | Giả thiết / Câu hỏi khoa học | Kết luận | Bằng chứng chính & Provenance |
|:-:|:---|:---|:---|
| **H1** | Thắt cổ chai dung lượng/trói trọng số (`F1/H1`): mở trói `K=8` (`v2-F`) cùng gói cải tiến `v2` lấp khoảng trống hiệu năng của `v1` trước `LEARN`/`RegFormer` | **ĐÃ CHỨNG MINH** *(với công bố tách gói thay đổi)* | `v1` (`225K` params) thua `RegFormer`/`LEARN` tới `-1.71/-1.72 dB` ở `120°` (`142523`). `v2-F` (`839,881` params) tăng lên `31.5998 dB` (`90°`) & `35.7114 dB` (`120°`), dẫn `4/4` PSNR & RMSE ở cả 2 góc (`262088`). Theo `solar-v2-proposal.md §6`, `v2−v1` (`+1.2889`/`+2.5507 dB`) là hiệu ứng cả gói (`untie`, `sino-t`, `cuda` scan, `gt_minmax`, `cg_curv_guard`). |
| **H2** | Tăng độ sâu `K=14` untied (`v2-P`, `1.37M`) vượt `K=8` untied (`v2-F`, `840K`) | **XÁC NHẬN TRÊN VAL `120°`, BÁC BỎ Ở `90°`** | Trên validation `L110` (`hpc-uit:261450`), `v2-P` hơn `v2-F` `+0.4725 dB` ở `120°` (`36.7523` vs `36.2798`), nhưng mất ổn định nặng ở `90°` (`30.0972` vs `32.6964`, `-2.5993 dB`). Trung bình 2 góc `v2-F` dẫn `+1.0634 dB > 0.05 dB` và được chốt đóng băng (`V2.9`). |
| **H3** | Bất ổn `v2-P 90°` do chu kỳ LR `CosineAnnealingLR(T_max=5)` hoặc lỗi resume tại ep 15 | **ĐÃ BÁC BỎ CẢ HAI** | `v2p90-instability.md` (`223613+243141`): `v2-P 90°` dùng `T_max = 30` (tương quan với sai số LR chỉ `r = -0.0254`); dao động bắt đầu từ **ep 2** và sụt mạnh tới `20.30 dB` tại **ep 9** (*trước* khi resume ở ep 15). Sau resume `243141` khôi phục sạch trạng thái và đạt best `30.10 dB` trong ep 15–18. |
| **H4** | Bước CG tiền điều kiện FBP (`FBP∘A`) là thành phần quyết định của `SOLAR` | **ĐÃ CHỨNG MINH** | Thay 4 bước CG bằng 1 bước GD (`abl-b`) làm tụt mạnh nhất: `-1.7976 dB` (`90°`, `0/4`, `141770`) và `-1.5024 dB` (`120°`, `0/4`, `143289`). `T-F3a/e` (`221520`) chứng minh GPU `M = FBP∘A` không đối xứng tuyệt đối ($\rho_{\max} = 0.00284 > 10^{-3}$), cần đủ 4 bước CG (tại `k=3` residual Stage 0 còn `0.0582`/`0.0577 > 10^{-2}$), với `0` vi phạm `cg_guard`. |
| **H5** | Đóng góp của nhánh Sinogram Bi-Mamba & Swin prior trên `v1`; khả năng "ngoại suy góc khuyết" (`F2`) | **XÁC NHẬN BIÊN ĐỘ NHỎ / BÁC BỎ NGOẠI SUY** | Trên `v1`: bỏ nhánh sino (`abl-a`) giảm `-0.1339 dB` (`1/4`), `-0.0004` SSIM (`1/4`); thay Bi-Mamba bằng Conv2D (`abl-c`) giảm `-0.4462 dB` (`0/4`) và `-0.0066` SSIM (**`0/4`** sau sửa `fp64`); thay Swin bằng CNN (`abl-d`) giảm `-0.1800 dB` (`0/4`). Kiểm tra mã nguồn (`models.py:282-289`): nhánh sino nhận/trả đúng `64` views đo được, **không** ngoại suy vùng góc khuyết. |
| **H6** | Nhân CUDA `selective_scan_fn` (`F5`) tăng tốc và giảm VRAM mà không làm lệch kết quả | **ĐÃ CHỨNG MINH** | `T-FS1/2` (`221520`): lệch mức khối `fwd ≤ 1.957e-7`, `grad ≤ 3.455e-7`, lệch toàn mạng `abs_dpsnr ≤ 0.000328 dB`. `222568`: `V1_CUDA` giảm `79.38→56.46 min/ep` (`-22.92`) và Peak Train VRAM `5386.24→3110.24 MB`. `263211`: `v2-F` (`cuda`, `840K`) suy luận nhanh hơn `v1` (`python`, `225K`: `177.241` vs `194.276 ms`). |
| **H7** | Phân kỳ `LEARN 90°` tại ep 9 trong `92482` có thể kiểm chứng tái lập sạch hay do bất ổn hệ thống | **ĐÃ CHỨNG MINH TÁI LẬP SẠCH** | Run 1 (`92482`) sụp ở ep 9 (`30.80→4.35 dB`; ckpt ep8 `28.9083 dB`). Chạy lại cùng cấu hình & `seed = 42` (`225093`) hoàn tất 30/30 ep êm (`ep 9 val=31.10 dB`, best ep28 `32.5138`, test `31.0464 dB`, `262088`). Cả hai lần chạy đều được công bố minh bạch. |
| **H8** | Sai lệch SSIM `~0.035` giữa GPU và local là do `cudnn.allow_tf32=True` trong `torchmetrics` | **ĐÃ CHỨNG MINH** | Khi tắt TF32 / ép `float64` trong `baselines/eval_utils.py` (`638fa24`) và chấm lại cụm tại `hpc-uit:276245`, `T-INT2` chuyển từ **`0/4 FAIL` (`0.0326–0.0353`) → `4/4 PASS` (`0.000051–0.000289`)**, trong khi `max|ΔPSNR| = 0.000000 dB` & `max|ΔRMSE| = 0.00000000`. |
| **H9** | Sai lệch `T-INT1` (`4.84–6.12%`) là do lưới tái tạo trực tiếp `256` khác pipeline cache `512→256` | **ĐÃ CHỨNG MINH** | Sau khi bổ sung `CacheFBPOperator` mô phỏng chính xác pipeline tạo cache `512→256` (`demo/ commit 99d82b8`), sai lệch FBP so với `fbp_u` mẫu kiểm thử giảm từ `4.84–6.12%` về **`0.00000000e+00`** trên CUDA (`3.31–4.29% < 5%` trên CPU). |

---

## 4. Sự cố đã xử lý, ảnh hưởng của sửa SSIM & các giới hạn trung thực

### 4.1. Các sự cố kỹ thuật đã xử lý triệt để

- **Chạm trần quota đĩa `/datastore/doanhbc` (`Errno 122`) ngày `2026-12-01`:** Gây ngắt 3 job `v2` ở epoch 14–15 (`223613`, `224315`, `225869`) và hủy sớm `231221` sau 21s; cả 3 job nối tiếp (`243141`, `241755`, `242359`) cùng job chạy mới `241140` đều hoàn tất `30/30` epoch từ trạng thái optimizer/scheduler khôi phục chính xác, `0` lỗi NaN.
- **Lệch `cudnn.allow_tf32=True` trong SSIM GPU:** Gỡ bỏ hoàn toàn sai số cắt cụt 10-bit TF32 bằng `float64` SSIM (`commit 638fa24`, `hpc-uit:276245`) mà không chạm lại trọng số checkpoint hay làm thay đổi PSNR/RMSE/cổng `V2.9`.
- **Sai lệch đối xứng toán tử `astra_cuda` (`T-F3a`):** Thêm `--cg_curv_guard true` cho `v2` (`0` lần kích hoạt trên toàn bộ quá trình huấn luyện) và loại bỏ tuyên bố "Strictly SPD".

### 4.2. Ảnh hưởng của sửa SSIM (`TF32 → float64`, `hpc-uit:276245`)

- **Biên độ thay đổi ([ssim_tf32_vs_fp64.csv](ssim_tf32_vs_fp64.csv)):** Trên `757` lát test, SSIM `float64` tăng đồng nhất trên 100% lát cắt: trung bình từ `+0.006239` (`DuDoTrans 120°`) đến `+0.008923` (`RegFormer 120°`) mỗi lát, lớn nhất tại mô đồng nhất trên `L094` (tối đa `+0.042200` mỗi lát ở `LEARN 120°`, `+0.0491` trung bình BN ở `FBP 90°`).
- **Kết luận bảo toàn vs điều chỉnh:**
  1. **`v2-F` vs `LEARN_90_rerun` ở `90°`:** Giữ nguyên trạng thái thắng **`2/4` BN** về SSIM (biên độ trung bình hẹp từ `+0.0035` về `+0.0027 ± 0.0085`; `L064` còn `+0.0002`, `L058 -0.0012`, `L107 -0.0035`), củng cố kết luận đánh đổi PSNR–SSIM ở `90°`.
  2. **`120°`:** `v2-F` tiếp tục thắng **`4/4` BN** trước mọi đối thủ (`+0.0060 ± 0.0057` trước `LEARN`, `+0.0023 ± 0.0007` trước `RegFormer` — hẹp nhẹ do `RegFormer 120°` nhận mức sửa TF32 `+0.0108`).
  3. **Ablation `v1`:** **`abl-c` chuyển từ `1/4` (TF32) thành `0/4` (`float64`)** thắng SSIM trước `v1` (`L094` từ `+0.0001` thành `-0.0011`), khẳng định `v1` vượt `abl-c` trên `4/4` BN ở cả 3 metric; `abl-a` có trung bình `ΔSSIM` đổi dấu nhẹ sang `-0.0004 ± 0.0042` (giữ `1/4`).
- **Lưu ý minh bạch về tiêu đề PNG `T4.5` (`hpc-uit:265874`):** 10 ảnh PNG trong `figures_t4/` được kết xuất ở `d0277d8` trước `638fa24`, nên số SSIM in trên tiêu đề PNG là `TF32`; luận văn cần hiển thị giá trị `float64` từ `hpc-uit:276245` kèm chú thích minh bạch.
- **Đoạn công bố chuẩn cho Chương Thực nghiệm (4 câu tiếng Việt):**
  > Trong quá trình kiểm tra tái lập, chúng tôi phát hiện toàn bộ giá trị SSIM ban đầu trên cụm HPC-UIT được tính bằng PyTorch GPU với mặc định `cudnn.allow_tf32=True`, khiến phép tích chập Gaussian $11\times 11$ trong `torchmetrics` sử dụng độ chính xác TF32 (10 bit phần định trị) và gây sai lệch ở các vùng mô đồng nhất (đặc biệt trên bệnh nhân `L094`, tối đa `+0.0422` mỗi lát ở các mô hình học sâu và `+0.0491` trung bình bệnh nhân ở FBP `90°`). Để khắc phục triệt để mà không huấn luyện lại hay thay đổi lựa chọn mô hình (cổng `V2.9` chỉ dựa trên PSNR), toàn bộ tập kiểm thử 4 bệnh nhân (`757` lát cắt, `seed = 42`, *single run* trên `NVIDIA H200 MIG 2g.35gb`) cho FBP, các mô hình đối sánh và các biến thể ablation đã được đánh giá lại bằng hàm SSIM độ chính xác `float64` (`pred.double()`, `gt.double()`, `data_range` `float64`; job `hpc-uit:276245`, commit `638fa24`) trên đúng các checkpoint đóng băng ban đầu. Kiểm định nghiệm thu tự động (`verify_ssimfp64_rescore.py`) xác nhận PSNR và RMSE hoàn toàn bất biến trên mọi cấu hình (`max|ΔPSNR| = 0.000000 dB <= 1e-3 dB`, `max|ΔRMSE| = 0.00000000 <= 1e-6`; FBP `90°`/`120°` khớp `10432`/`42456`), trong khi SSIM `float64` tăng đồng nhất trên toàn bộ lát cắt (trung bình từ `+0.0062` đến `+0.0089` mỗi lát trên các mô hình học sâu). Các kết luận chính đều được bảo toàn: `SOLAR_DualMamba_v2F` vẫn dẫn `4/4` bệnh nhân về PSNR/RMSE ở cả hai góc và `4/4` về SSIM tại `120°` (`+0.0060 ± 0.0057` trước LEARN; `+0.0023 ± 0.0007` trước RegFormer), đồng thời giữ nguyên trạng thái đánh đổi PSNR–SSIM tại `90°` trước `LEARN_90_rerun` (`ΔSSIM = +0.0027 ± 0.0085`, thắng `2/4` bệnh nhân), còn trong nghiên cứu bóc tách trên `v1` thì biến thể `abl-c` chuyển từ `1/4` sang `0/4` bệnh nhân thắng SSIM.

### 4.3. Đánh đổi chi phí tính toán & bất đối xứng công bằng (`A=40, F=41`)

`SOLAR_DualMamba_v2F` thực thi **`A = 40, F = 41`** (`81` lần gọi toán tử/forward; `+1A` lúc train), lớn hơn rõ rệt so với `LEARN`/`RegFormer` (`A = 14, F = 14`, tổng `28`) và `DuDoTrans` (`A = 0, F = 1`), dẫn đến thời gian train `58.87–58.93 min/ep` (~`1.66×` `RegFormer`, ~`2.95×` `LEARN`, ~`14.0×` `DuDoTrans`) và độ trễ suy luận `177.241 ms` (`5.64 FPS`, chậm hơn `RegFormer` `112.230 ms`, `LEARN` `56.766 ms`, `DuDoTrans` `11.307 ms`). Các mô hình đối sánh cũng được giữ nguyên cấu hình mặc định trong repo (`CosineAnnealingLR T_max=5`, không tinh chỉnh hyperparameter).

### 4.4. Các giới hạn thực nghiệm & Danh sách tuyên bố BỊ CẤM trong luận văn (`solar-v2-proposal.md §8`)

- **Giới hạn thiết lập:** Chỉ `4` bệnh nhân test ($p_{\min} = 0.125$, **cấm tuyên bố ý nghĩa thống kê**), `1` seed (`42`), single run, `1` bộ dữ liệu không nhiễu (`AAPM`), `E = 30` trên `H200 MIG`. Các biến thể Tier 2 (`LEARN_Longformer/LongNet/Mamba`), `LIDC-IDRI` và kiểm thử đa seed chuyển sang *Future Work*.
- **Danh sách tuyên bố không được phép viết trong luận văn (`solar-v2-proposal.md §8`):**
  1. **Không** viết nhánh sinogram "ngoại suy / lấp đầy góc khuyết" hay *Sinogram Extrapolator* (thực tế chỉ nhận và xuất `64` views đo được).
  2. **Không** tuyên bố *"Strictly SPD"*, *"loại bỏ 100% lỗi NaN"*, hay *"hội tụ tuyệt đối"* (cặp `astra_cuda` lệch đối xứng $\rho_{\max} \approx 2.8 \times 10^{-3}$; "0 NaN" chỉ là quan sát thực nghiệm).
  3. **Không** viết Hessian là $\lambda A^T A + \mu I$ hay `backward_module` là adjoint thuần $A^T$ (công thức thực tế là $\lambda\sqrt{2} A^* G A + \mu I$ với `backward_module = FBP`).
  4. **Không** gọi bước giải là *"Newton-CG bậc hai hội tụ siêu tuyến tính"* hay *"1 stage SOLAR = 3–4 stage bậc một"* (thực chất là proximal-gradient dùng CG giải tuyến tính 4 bước xấp xỉ cho phần dữ liệu).
  5. **Không** ghi *"~150K params / siêu nhẹ"* hoặc *"8 stages dùng chung 1 Sinogram Bi-Mamba"* (số tham số chuẩn là **`225,414`** cho `v1` và **`839,881`** cho `v2-F`; nhánh sinogram chạy đúng 1 lần trước vòng lặp stage).
  6. **Không** viết Swin tạo *"tường lửa / giam hãm artifact"* hay `RegFormer` dùng *Shifted Window MSA* (cả hai không shift window và có trộn toàn ảnh qua conv/fusion/bước dữ liệu).
  7. **Không** viết *"missing wedge 270° / 240°"* cho cung quét `90°` / `120°` (đúng là **`180°` (50%)** và **`120°` (33.3%)** theo đối xứng Radon $180^\circ$).
  8. **Không** nhắc các mô-đun không tồn tại trong code (*Masked FBP*, *angular weight $W(\theta)$*, *multi-scale 3×3/5×5*), **không** trích khẩu hiệu SOTA/giảm liều *"50–75%"*, và **không** trộn số legacy (thiếu thẻ `hpc-uit`) hoặc số pilot `1-BN` (`L143`).

---

## 5. Công việc còn lại đến hạn nộp luận văn (`13/86` hạng mục mở)

| Mã | Người phụ trách | Nội dung còn lại | Hạn / Điều kiện hoàn thành (DoD) |
|:---|:---|:---|:---|
| `T5.1` | `phd-literature-specialist` | Sửa 6 trích dẫn sai (`review-soict.md §GÓI 6`) & kiểm toàn bộ bib luận văn | `2026-12-24`; `bibtex_auditor.py` PASS |
| `T5.2` | `phd-researcher` | Cập nhật `proposal.md` (§6.2 HPC-UIT, Phần 4 legacy/lost ckpt, §4.1 `600/290 mm`) | `2026-12-24` |
| `T5.3` | `phd-researcher` | Chương Phương pháp (hình học, khoảng trống Fourier `180°/120°`, CG với `F`, ký hiệu `K=8` untied cho `v2-F`) | `2026-12-24` |
| `T5.4` | `phd-researcher` | Chương Thực nghiệm — Thiết lập (split `55/1/4`, `E=30`, `H200 MIG`, `seed=42`, thiết kế ablation & công bố `TF32→fp64`) | `2026-12-24` |
| `T5.5` | `phd-researcher` | Chương Kết quả & Thảo luận từ `T4` (bao gồm `90°` SSIM `2/4`, `v2-P` val-only, `A=40/F=41`, PNG title note) | `2026-12-24` |
| `T5.6` | `phd-researcher` | Mục Hạn chế & Hướng phát triển (`n=4` BN, 1 seed, noiseless AAPM, Tier 2 `Longformer/LongNet/Mamba`, `LIDC`, adjoint thật) | `2026-12-24` |
| `T7.1` | `ml-engineer` | Xác nhận đóng tick hạng mục khung giao diện Streamlit (`demo/app.py` đã cài & qua test UI trong `T7.2`) | `2026-12-24`; đối chiếu trạng thái check `[x]` |
| `T7.3` | `hpc-operator` / `user` | Chạy tương tác demo `99d82b8` trên 4 BN (`L058/L064/L094/L107`), chụp ảnh & quay video lưu vào `kltn/` *(code & `T-INT2` đã PASS)* | `2026-12-24`; có ảnh & video trong `kltn/` |
| `T7.4` | `user` | Người dùng chạy thử ứng dụng demo hoàn chỉnh và duyệt | `2026-12-24` |
| `T6.1` | `phd-researcher` | Chạy bộ auditor tự động (`table_consistency_auditor.py`, `bibtex_auditor.py`, `quad_audit.py`) | `2026-12-29`; 0 lỗi đối soát |
| `T6.2` | `professor` | Cổng phản biện 4 lens (A trích dẫn, B nhất quán/vật lý/provenance, C phương pháp, D đọc sâu trung thực) | `2026-12-29`; mọi veto CLEAR, điểm $\ge 0.80$ |
| `T6.3` | `user` | Đọc duyệt bản thảo cuối cùng | `2026-12-29` |
| `T6.4` | `user` | Nộp luận văn hoàn chỉnh | Cuối tháng `12/2026` |
