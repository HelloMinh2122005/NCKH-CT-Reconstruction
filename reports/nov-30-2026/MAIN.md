# BÁO CÁO TIẾN ĐỘ (30/11/2026)
**Dự án:** Limited-Angle CT Reconstruction (AAPM, HPC-UIT)  
**Tác giả:** MinhPD  
**Phạm vi số liệu:**
- Tất cả số liệu lấy từ log HPC-UIT và CSV per-slice. Mỗi số đều kèm `hpc-uit:<jobid>`.
- Không dùng số legacy A100.
- Mỗi cấu hình chỉ có 1 seed (42). Std trong bảng là độ lệch giữa 4 bệnh nhân (ddof = 1), không phải độ biến thiên giữa các lần chạy.
- n = 4 bệnh nhân, nên báo cáo không đưa ra kết luận ý nghĩa thống kê.

Chi tiết: [benchmark_results.csv](benchmark_results.csv), [ablation_results.csv](ablation_results.csv), [per_patient_results.csv](per_patient_results.csv), [paired_deltas_main.csv](paired_deltas_main.csv). Phân tích nguyên nhân: [ROOTCAUSE_DATA.md](ROOTCAUSE_DATA.md).

---

## 1. Những gì đã làm
- **Khởi động lại trên HPC-UIT.** Toàn bộ chạy trên H200, MIG 2g.35gb (partition `normal`), với code ở commit `071c818`. Riêng solar90 chạy ở `67fdb92`; learn90 và ablb90 chạy ở `f09de48`. Giữa ba commit này không có thay đổi nào trong `baselines/`, chỉ khác `scripts/` và `tests/`.
- **Chia dữ liệu 55/1/4 bệnh nhân.**
  - Train: 8218 lát.
  - Val: L110, 133 lát.
  - Test: L058, L064, L094, L107, tổng 757 lát.
  - Mọi log train đều in `SPLIT GUARD OK {'train': 8218, 'val': 133}`.
- **Cấu hình chung:** 30 epoch (0–29), batch 1, loss MSE. Checkpoint được chọn theo val_psnr cao nhất trên L110, sau đó test một lần trên 4 bệnh nhân.
- **FBP.** Cache và đánh giá 90° là `hpc-uit:10432`, được `hpc-uit:78390` chạy lại cho kết quả trùng. 120° là `hpc-uit:42456`.
- **17 job (13 train + 4 test), tất cả `cleanup rc=0`.** Log nằm ở `temp-github/NCKH-CT-Reconstruction/scripts/output-hpc-uit/<script>/log/<jobid>.out|.err`.

| Cấu hình | Góc | Train job | Log train (`<script>/log/`) | Test job |
|:--|:--|:--|:--|:--|
| SOLAR_DualMamba | 90° | 90890 | `train_solar_dualmamba_la/` | 136448 |
| LEARN | 90° | 92482 | `train_learn_la/` | 136448 |
| DuDoTrans | 90° | 98349 | `train_dudotrans_la/` | 136448 |
| RegFormer | 90° | 99107 | `train_regformer_la/` | 136448 |
| SOLAR abl-a (bỏ nhánh sinogram) | 90° | 106034 | `train_solar_dualmamba_la_ablate_a/` | 141770 |
| SOLAR abl-b (GD thay Newton-CG) | 90° | 91646 | `train_solar_dualmamba_la_ablate_b/` | 141770 |
| SOLAR abl-c (Conv2D thay Bi-Mamba) | 90° | 111206 | `train_solar_dualmamba_la_ablate_c/` | 141770 |
| SOLAR abl-d (CNN thay Swin) | 90° | 100299 | `train_solar_dualmamba_la_ablate_d/` | 141770 |
| SOLAR_DualMamba | 120° | 115155 | `train_solar_dualmamba_la_120/` | 142523 |
| LEARN | 120° | 126792 | `train_learn_la_120/` | 142523 |
| RegFormer | 120° | 129061 | `train_regformer_la_120/` | 142523 |
| DuDoTrans | 120° | 131003 | `train_dudotrans_la_120/` | 142523 |
| SOLAR abl-b | 120° | 135245 | `train_solar_dualmamba_la_ablate_b/` | 143289 |

Log test: `test_benchmark_hpcuit/log/136448.out`, `test_wave_b_ablation_hpcuit/log/141770.out`, `test_wave_c_120_hpcuit/log/142523.out`, `test_wave_b_ablation_hpcuit/log/143289.out`.

---

## 2. Kết quả
### 2.1 Bảng chính (757 lát; mean ± std qua 4 bệnh nhân, ddof = 1)
| Phương pháp | 90° PSNR (dB) | 90° SSIM | 90° RMSE | 120° PSNR (dB) | 120° SSIM | 120° RMSE |
|:--|--:|--:|--:|--:|--:|--:|
| FBP | 12.27 ± 0.16 | 0.5008 ± 0.0954 | 0.2894 ± 0.0108 | 13.90 ± 0.62 | 0.5426 ± 0.0844 | 0.2189 ± 0.0192 |
| LEARN (90°: ckpt epoch 8, xem §4) | 28.91 ± 1.59 | 0.8669 ± 0.0109 | 0.0361 ± 0.0072 | **34.88 ± 1.92** | 0.9364 ± 0.0101 | **0.0181 ± 0.0038** |
| RegFormer | **30.65 ± 1.77** | **0.8867 ± 0.0207** | **0.0295 ± 0.0061** | 34.87 ± 2.05 | **0.9398 ± 0.0052** | 0.0182 ± 0.0040 |
| DuDoTrans | 22.31 ± 0.81 | 0.6883 ± 0.0224 | 0.0900 ± 0.0088 | 24.89 ± 0.80 | 0.7269 ± 0.0243 | 0.0630 ± 0.0086 |
| SOLAR_DualMamba | 30.31 ± 1.80 | 0.8685 ± 0.0202 | 0.0307 ± 0.0064 | 33.16 ± 1.79 | 0.9047 ± 0.0222 | 0.0223 ± 0.0043 |

Provenance của bảng:
- 90°: `hpc-uit:136448`; FBP `hpc-uit:10432`.
- 120°: `hpc-uit:142523`; FBP `hpc-uit:42456`.
- Train job của từng mô hình: xem §1.

Ghi chú về std:
- Std trong log test (ví dụ RegFormer 90° in "1.54") là ddof = 0. Ở đây std được tính lại với ddof = 1 từ trung bình từng bệnh nhân.
- Log FBP vốn đã dùng ddof = 1.

**Hiệu cặp theo bệnh nhân (SOLAR − X, ΔPSNR, số bệnh nhân SOLAR thắng k/4):**
- 90°:
  - vs RegFormer: −0.34 ± 0.16 dB (0/4); ΔSSIM −0.0182 ± 0.0022 (0/4).
  - vs LEARN: +1.40 ± 0.39 dB (4/4); ΔSSIM +0.0017 ± 0.0127 (3/4).
  - vs DuDoTrans: +8.00 ± 1.39 dB (4/4).
- 120°:
  - vs LEARN: −1.72 ± 0.41 dB (0/4).
  - vs RegFormer: −1.71 ± 0.28 dB (0/4); ΔSSIM −0.0351 ± 0.0178 (0/4).
  - vs DuDoTrans: +8.27 ± 1.22 dB (4/4).
- Ở 120°, LEARN và RegFormer gần như bằng nhau: RegFormer − LEARN = −0.01 ± 0.36 dB (2/4); ΔSSIM +0.0034 (3/4).

### 2.2 Ablation SOLAR (cùng phần cứng, cùng cấu hình, 1 seed)
| Biến thể | Góc | Ckpt (epoch, val_psnr) | PSNR (dB) | SSIM | ΔPSNR vs full (wins k/4) | ΔSSIM vs full | Params | Thời gian/epoch | Provenance (test; train) |
|:--|:--|:--|--:|--:|:--|:--|--:|--:|:--|
| Full | 90° | 28, 32.0122 | 30.31 ± 1.80 | 0.8685 ± 0.0202 | — | — | 225K | 1:17:55 | hpc-uit:136448; 90890 |
| a: bỏ nhánh sinogram | 90° | 28, 31.7462 | 30.18 ± 1.91 | 0.8686 ± 0.0159 | −0.13 ± 0.18 (1/4) | +0.0000 ± 0.0047 | 87.8K | 52:11 | hpc-uit:141770; 106034 |
| b: GD thay Newton-CG | 90° | 25, 30.2868 | 28.51 ± 2.05 | 0.8436 ± 0.0169 | −1.80 ± 0.27 (0/4) | −0.0250 ± 0.0051 | 225K | 46:29 | hpc-uit:141770; 91646 |
| c: Conv2D thay Bi-Mamba | 90° | 25, 31.5671 | 29.86 ± 1.90 | 0.8623 ± 0.0164 | −0.45 ± 0.14 (0/4) | −0.0062 ± 0.0043 | 172K | 52:10 | hpc-uit:141770; 111206 |
| d: CNN thay Swin | 90° | 28, 31.7615 | 30.13 ± 1.76 | 0.8668 ± 0.0179 | −0.18 ± 0.06 (0/4) | −0.0018 ± 0.0028 | 267K | 1:16:10 | hpc-uit:141770; 100299 |
| Full | 120° | 17, 34.5662 | 33.16 ± 1.79 | 0.9047 ± 0.0222 | — | — | 225K | 1:18:38 | hpc-uit:142523; 115155 |
| b: GD thay Newton-CG | 120° | 25, 33.3483 | 31.66 ± 2.09 | 0.8936 ± 0.0077 | −1.50 ± 0.39 (0/4) | −0.0112 ± 0.0190 | 225K | 46:35 | hpc-uit:143289; 135245 |

Cách đọc bảng:
- Thời gian/epoch là pha train của epoch 29.
- Params lấy từ bảng tóm tắt Lightning trong `.err`.
- Các ablation a, c, d chưa chạy ở 120°.

Kết quả chính:
- Thành phần có đóng góp lớn nhất là bước Newton-CG: −1.80 dB khi bỏ ở 90°, −1.50 dB ở 120°.
- Nhánh sinogram chỉ góp +0.13 dB (full thắng 3/4 bệnh nhân), trong khi tốn thêm 137K tham số và thêm 26 phút mỗi epoch.

---

## 3. Vì sao SOLAR_DualMamba chưa phải tốt nhất, và tốt nhất ở điều kiện nào
Phần này tóm tắt [ROOTCAUSE_DATA.md](ROOTCAUSE_DATA.md). Các số theo lát cắt chỉ mang tính mô tả: 757 lát thuộc 4 bệnh nhân nên không độc lập (pseudo-replication).

1. **SOLAR thua baseline mạnh nhất ở mọi bệnh nhân, và không có tập con lát cắt nào đảo ngược điều này.**
   - So với RegFormer, SOLAR thắng 29.9 % số lát ở 90° và 5.3 % ở 120°. So với LEARN ở 120°, SOLAR thắng 5.8 %.
   - Đã chia lát theo bệnh nhân, theo vị trí lát và theo 5 mức độ khó. Không nhóm nào có Δ trung bình dương.
2. **Mức thua tập trung ở lát khó.**
   - Thước đo độ khó là PSNR của DuDoTrans, một mô hình thứ ba độc lập với cả hai bên so sánh.
   - Ở 90°, nhóm khó nhất có Δ = −0.74 dB, nhóm dễ nhất −0.16 dB.
   - Ở 120°, nhóm khó nhất là −2.6 đến −3.1 dB, nhóm dễ là −1.1 đến −1.4 dB.
   - Gần mức ngang nhau nhất là lát dễ và bệnh nhân L094/L058 ở 90°: Δ khoảng −0.2 dB, SOLAR thắng 30–39 % số lát.
3. **SOLAR không bị overfit; nó khớp tập train kém hơn baseline.**
   - Median train loss theo step ở cuối huấn luyện cao hơn RegFormer 1.04 dB ở 90° và 1.75 dB ở 120°. So với LEARN ở 120°, mức cao hơn là 2.08 dB.
   - Train loss của SOLAR xấp xỉ val loss.
   - Ở 120°, khoảng cách khi train gần bằng khoảng cách trên test (1.71 dB). Điều này phù hợp với giả thuyết thiếu năng lực biểu diễn: 1 regularizer dùng chung cho K = 8 stage, so với 14 khối không chia sẻ ở RegFormer và LEARN.
   - Có một yếu tố gây nhiễu: lịch LR khác nhau. Baseline dùng `CosineAnnealingLR(T_max=5)`, LR dao động với chu kỳ 10 epoch; SOLAR dùng cosine đơn điệu 30 epoch. Đây là giả thuyết, chưa kiểm chứng.
   - Train loss của SOLAR có cộng thêm 0.1·loss_sino. Phần tách riêng chỉ có trong TensorBoard trên server. Ablation a (loss_sino ≡ 0) cũng có train loss cao hơn RegFormer, nên kết luận vẫn giữ.
4. **Khoảng cách ở 120° lớn hơn.**
   - Mức tăng từ 90° lên 120°: SOLAR +2.85 dB, RegFormer +4.22 dB, LEARN +5.97 dB (bị phóng đại vì LEARN 90° phân kỳ), DuDoTrans +2.59 dB.
   - Lợi ích của Newton-CG giảm từ 1.80 dB xuống 1.50 dB.
   - Ở 120°, val của SOLAR dừng cải thiện từ epoch 17, trong khi baseline còn tăng đến epoch 25–27.
   - Giả thuyết H1–H3 (năng lực biểu diễn, lịch LR, số hạng dữ liệu FBP∘A) được trình bày ở rootcause §5.
5. **Đánh đổi PSNR–SSIM.**
   - Ở 90°, SOLAR thắng LEARN +1.40 dB PSNR nhưng SSIM gần như bằng (+0.0017).
   - Trên L094: +1.94 dB PSNR nhưng −0.0173 SSIM.
   - So với RegFormer ở 90°, SOLAR thắng SSIM chỉ trên 2.5 % số lát. Mức thua SSIM ổn định hơn mức thua PSNR.
   - SSIM của SOLAR trên L094 là thấp nhất trong ba mô hình mạnh ở cả hai góc (0.8406 và 0.8721).
6. **SOLAR tốt nhất ở đâu.**
   - Thắng DuDoTrans và FBP ở cả hai góc (4/4).
   - Thắng LEARN ở 90° (4/4), nhưng đó là LEARN đã phân kỳ.
   - Thắng mọi biến thể ablation của chính nó ở 90°. Riêng abl-a thắng full trên 1/4 bệnh nhân.
   - Về chi phí: SOLAR chỉ có 19 % số tham số của RegFormer (225K so với 1.2M) và thua 0.34 dB ở 90°. Đổi lại, thời gian mỗi epoch gấp 2.2 lần (1:17:55 so với 35:22) và tổng thời gian train 39h34m so với 18h02m.

---

## 4. Sự cố và cảnh báo
1. **LEARN 90° (`hpc-uit:92482`) phân kỳ ở epoch 9.**
   - train_loss_step tăng từ 0.011 lên 7.01 trong khoảng step 1729–1732 trên 8218. Giá trị lớn nhất trong epoch 9 là 6.93e11. Train loss trung bình epoch đạt đỉnh 6.63e12 ở epoch 13.
   - val_psnr giảm từ 30.8 (ep8) xuống 4.35 (ep9), chỉ hồi lại 26.2 ở ep29.
   - Checkpoint được chọn là `epoch=08-val_psnr=30.8147`, trước lúc phân kỳ.
   - Log không có NaN. Không trainer nào đặt gradient clipping.
   - Theo công thức scheduler (T_max = 5), lúc phân kỳ LR đang tăng (khoảng 9.1e-5). Đây là giả thuyết.
   - Hệ quả: so sánh "SOLAR vs LEARN ở 90°" là so sánh yếu.
2. **DuDoTrans: val không còn tăng rõ ở ep28.**
   - 90° (`98349`): val_psnr hiển thị 24.1–24.3 trong ep20–29 (std 0.06). Checkpoint tốt nhất ở ep28 (24.2597) nằm trong dao động đó, nên không phải xu hướng tăng rõ.
   - 120° (`131003`): đạt đỉnh ở ep18 (26.6571) rồi giảm còn 25.5–26.0.
   - Train loss của DuDoTrans dao động theo chu kỳ LR. Thang giá trị của nó (0.09–4.2) khác các mô hình khác vì có cộng 0.1·MSE(Ax, y) trên sinogram.
3. **Val chỉ có 1 bệnh nhân nên phân biệt mô hình yếu.**
   - val_psnr dao động 0.14–0.65 dB (std trong ep20–29). Ví dụ RegFormer 90° giảm từ 31.8 (ep28) xuống 29.9 (ep29).
   - SOLAR tính val PSNR/SSIM với `data_range=1.0`; baseline dùng min–max của từng lát. Trên lát test, cách tính của SOLAR cho kết quả cao hơn trung bình +0.44 dB (từ +0.29 đến +0.65 dB tùy bệnh nhân).
   - Vì vậy, "val SOLAR 32.0122 vs RegFormer 32.0065" không phải so sánh cùng thang đo.
   - Test thì dùng cùng một cách tính cho mọi mô hình, nên bảng test vẫn so sánh được.
4. **Báo cáo chat Antigravity ngày 30/11 có cột RMSE sai.** Theo brief, 16/17 dòng không truy vết được về log. Báo cáo này không dùng số nào từ đó; RMSE ở §2 tính lại từ CSV per-slice và khớp với bảng trong log test (sai lệch tối đa 5.2e-5, do làm tròn).
5. **Provenance 120°: 136448 vs 142523.**
   - Job 136448 (bắt đầu 25/11 00:49) cũng có các dòng 120°. Lúc đó train SOLAR-120 (`115155`) vẫn chạy đến 15:49, nên 136448 test một checkpoint lấy giữa lúc train.
   - Kết quả vẫn trùng khớp hoàn toàn với 142523 (3028 dòng, sai lệch 0), vì checkpoint tốt nhất vẫn là epoch 17.
   - Mọi số 120° trong báo cáo trích từ `hpc-uit:142523`.
6. **Các cảnh báo khác.**
   - `slice_idx` không phải thứ tự giải phẫu: tự tương quan lag-1 của PSNR là −0.27 đến +0.04. Vì vậy không kết luận gì theo vị trí lát.
   - Log FBP (10432, 42456) ghi nhãn cũ "VALIDATION (L333)" và "TEST (L310)", nhưng số lát 133/757 khớp với chia 55/1/4. Đây chỉ là nhãn in sai.
   - `collect_metrics.py` không đọc được định dạng log test theo lô; số liệu được parse bằng script trong `experiments/`.

---

## 5. Hướng đi đề xuất (chưa chạy; mọi mức cải thiện là giả thuyết)
Chi tiết: `ROOTCAUSE_ARCHITECTURE.md` và `SOLAR_V2_PROPOSAL.md` trong thư mục này; 5 spec `spec-v2-*.md` nằm ở `.lab/20261130-solar-rootcause/theory/`.

### 5.1 Nguyên nhân phía kiến trúc (đã đối chiếu với code)
1. **Thiếu năng lực biểu diễn (F1, đã xác nhận).**
   - SOLAR có **một** khối prior ảnh dùng chung cho cả K = 8 stage (`baselines/SOLAR_DualMamba/models.py:564-570`). Chỉ có λ_t và μ_t là riêng cho từng stage.
   - RegFormer có 14 khối riêng (`baselines/RegFormer/models.py:264`), mỗi khối cùng thiết kế với khối của SOLAR. LEARN cũng có 14 khối riêng (`baselines/LEARN/models.py:179`).
   - Kết quả là 225K tham số, so với 1.2M của RegFormer và 841K của LEARN. Điều này khớp với việc SOLAR khớp tập train kém hơn (§3.3).
2. **Nhánh sinogram về cấu trúc không lấp được vùng trống Fourier (F2, đã xác nhận).**
   - Đầu ra vẫn chỉ gồm 64 góc đã đo (`:282-289`).
   - Đích của loss phụ chính là đầu vào của nhánh (`:685`), và dữ liệu không có nhiễu (`noise_0`). Vì vậy nhánh bị kéo về hàm đồng nhất.
   - Điều này khớp với ablation a: −0.13 dB.
   - Docstring "ngoại suy góc khuyết" không đúng với code.
3. **Bước "Newton-CG" thực chất là CG trên FBP∘A (F3, xác nhận một nửa).**
   - Trong ODL 2D, FBP∘A = √2·A*·G·A, với G là bộ lọc ramp (đệm, lọc, cắt). Toán tử này đối xứng PSD về lý thuyết.
   - Độ lệch thực tế đến từ cặp projector astra_cuda không khớp và float32, nên cần đo bằng thử nghiệm T-F3 (`spec-v2-diag.md`).
   - Mỗi stage tương đương một bước proximal-gradient kiểu MoDL. Không nên gọi là "Newton" hay "Strictly SPD".
4. **Swin không có shifted window (F4).** RegFormer trong repo cũng không có, nên đây không phải điểm khác biệt.
5. **Chi phí tính toán (F5).**
   - Vòng lặp Python của Bi-Mamba chiếm khoảng 33 % thời gian mỗi epoch; `selective_scan_fn` đã import nhưng không dùng.
   - Khoảng 51 % thời gian nằm ở các lần gọi toán tử trong CG.
6. **Hai yếu tố gây nhiễu khi so sánh.**
   - Val của SOLAR dùng `data_range=1.0`, khác với thước đo test.
   - Lịch learning rate khác nhau: baseline dùng `T_max=5` (chu kỳ 10 epoch), SOLAR dùng một chu kỳ 30 epoch.

### 5.2 SOLAR_DualMamba v2: chỉ train lại mô hình đầy đủ
| Hạng | Thay đổi | Lý do (giả thuyết) | Chi phí ước tính |
|:--|:--|:--|:--|
| 1 | Prior riêng cho từng stage, K = 14 (≈ 1.37M tham số) | Nhắm vào khoảng cách 1.71 dB ở 120° | ≈ 93 phút/epoch nếu có fast scan |
| 2 | Prior riêng cho từng stage, K = 8 (≈ 0.84M tham số) | Thêm năng lực biểu diễn mà giữ nguyên số stage | ≈ 55 phút/epoch |
| 3 | `selective_scan_fn` (CUDA) thay vòng lặp Python | Cùng phép truy hồi, chỉ nhanh hơn | tiết kiệm ≈ 24 phút/epoch |
| 4 | Đích sinogram nhất quán A·x_gt, loss tương đối | Cho nhánh sinogram một nhiệm vụ xác định; mức lợi tối đa cỡ 0.13 dB | ≈ 0 |
| 5 | Val dùng cùng thước đo với test, thêm guard độ cong cho CG | Chọn checkpoint đúng | ≈ 0 |
| Loại | AᵀA thật (dự đoán làm kém đi vì mất bộ tiền điều kiện ramp), shifted window, L1/SSIM loss | Mức lợi nhỏ hoặc âm | — |
| Hoãn | Biến nhánh Mamba thành bộ ngoại suy góc thật sự | Có cơ sở vật lý tốt nhất nhưng rủi ro cao (DuDoTrans chỉ đạt ≈ 22 dB) | 1.0–2.2× |

- **Cấu hình chính v2-P:** hạng 1 + 3 + 4 + 5, E = 30. Ước tính ≈ 47 h cho mỗi lần train.
- **Cấu hình dự phòng v2-F:** giống v2-P nhưng K = 8. Ước tính ≈ 27 h. So sánh v2-P với v2-F sẽ tách được ảnh hưởng của độ sâu.
- **Lịch dự kiến:**
  - 03/12: nộp v2-P ở 90° và 120°, và chạy lại LEARN-90 cùng cấu hình, cùng seed.
  - 04/12: nộp v2-F ở 90°.
  - 05/12: nộp v2-F ở 120°.
  - Trước khi nộp: chạy thử nghiệm chẩn đoán (CPU và một job GPU ngắn) và một job smoke 200 bước để đo thời gian.
- **Giao thức chọn mô hình:**
  - So sánh v1 (chấm lại cùng thước đo), v2-P và v2-F trên val L110 bằng thước đo test.
  - Hai cấu hình chênh nhau ≤ 0.05 dB thì chọn cấu hình ít tham số hơn.
  - Chỉ test một lần trên cấu hình đã chốt, và báo cáo mọi biến thể đã thử.
  - Baseline giữ nguyên cấu hình trong repo.
- **Đánh đổi cần nêu rõ:** v2-P không còn là mô hình "nhẹ", vì có ≈ 1.37M tham số so với 1.2M của RegFormer.
- **Tuyên bố không được lặp lại trong luận văn** (danh sách đủ ở `solar-v2-proposal.md` §8): "ngoại suy góc khuyết", "Strictly SPD", "Newton/hội tụ siêu tuyến tính", "~150K params" (code cho 225,414), "RegFormer có shifted window", vùng trống 270°/240° (đúng là 180°/360° ở 90° và 120°/360° ở 120°), "SOTA".

### 5.3 Các bước phía dữ liệu, chưa chạy
- Kéo file TensorBoard của 90890 và 115155 về để tách `loss_img` và `loss_sino`.
- Tính val PSNR của SOLAR theo cùng `data_range` với baseline.
- Kéo `reports/fbp_benchmark/per_slice_test.csv` về để có thước đo độ khó FBP cho từng lát.
- Mọi biến thể SOLAR v2 chỉ chọn theo val, và chỉ test một lần.
