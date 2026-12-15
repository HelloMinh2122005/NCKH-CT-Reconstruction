# Chương 5. Kết quả và thảo luận

<!--
Nguồn số liệu duy nhất (run 20261206-thesis-writing, W3/T5.5):
- .lab/20261026-restart-intake/experiments/campaign.md (§3, §4, §5, §6, §7)
- .lab/20261026-restart-intake/experiments/cost-table-T4.3.md
- .lab/20261026-restart-intake/experiments/ssimfp64-acceptance-and-delta.md
- .lab/20261130-solar-rootcause/gate-selection.md
- .lab/20261130-solar-rootcause/experiments/v2p90-instability.md
- .lab/20261026-restart-intake/experiments/qualitative-slice-selection.md
Mọi giá trị đã được tính lại từ CSV trong reports/hpc-uit-55p/ (SSIM từ *_ssimfp64.csv, job 276245;
PSNR/RMSE từ CSV gốc). W5 (2026-12-06) đồng bộ các chênh lệch ở chữ số cuối theo CSV (gate-W3):
hàng FBP của Bảng 5.3 lấy theo fbp_*_ssimfp64.csv; ΔSSIM 90° v2-F − v1 tại L094 có giá trị
chính xác 1443/20000 = 0.07215 trên CSV, làm tròn 4 chữ số là +0.0722 (giá trị +0.0721 chỉ là
sai số dấu phẩy động khi trừ hai trung bình float).
Mục 5.9 (tập kiểm thử mở rộng ext40, run 20261207-extended-test) chỉ lấy số từ
.lab/20261207-extended-test/experiments/stats-report.md và các tệp stats-ext40-12groups.csv,
stats-partA-tests.csv, stats-partA-vendor.csv cùng thư mục (gate PASS: reviews/stats-gate-1.md),
nguồn gốc hpc-uit:348780.
Mục 5.10 (ba seed, remediation cycle 1, 2026-12-11) chỉ lấy số từ stats-report.md §5–§7 và các tệp
stats-partB-seed-summary.csv, stats-partB-seed-deltas.csv, stats-partB-exploratory-seedavg-wilcoxon.csv
cùng thư mục; nguồn gốc: seed 42 ext40 hpc-uit:348780; seed 42 tập 4 bệnh nhân PSNR/RMSE
hpc-uit:262088 (v2-F ở cả hai góc, LEARN 90°) / hpc-uit:142523 (LEARN 120°), SSIM hpc-uit:276245;
seed 43/44 cả hai tập hpc-uit:355925. (Trước B4) LEARN 120° seed 43/44 là lượt 50 epoch (DEV-1).
Cập nhật B4 (2026-12-15): mục 5.10 nay lấy số từ .lab/20261215-cvc2027-paper/experiments/multiseed_b4.py
và các tệp multiseed-per-seed.csv, multiseed-deltas.csv, multiseed-exploratory-seedavg-wilcoxon.csv
cùng thư mục (17/17 giá trị đối chiếu khớp; bootstrap và Holm theo đúng thủ tục của stats_ext40_multiseed.py,
tái tạo đúng các dòng LEARN 90° của Bảng 5.17 cũ). Nguồn gốc mới: LEARN 120° seed 43/44 30 epoch
(huấn luyện hpc-uit:382534, 383161) và RegFormer 90° seed 43 kiểm thử trong hpc-uit:407375; RegFormer 90°
seed 44 và RegFormer 120° seed 43/44 kiểm thử trong hpc-uit:409657. RegFormer seed 42: tập 4 bệnh nhân
PSNR/RMSE hpc-uit:136448 (90°) / hpc-uit:142523 (120°), SSIM hpc-uit:276245; ext40 hpc-uit:348780.
Số LEARN 120° 50 epoch (hpc-uit:355925) chỉ còn được nhắc như phân tích độ nhạy ở mục 5.10.2.
-->

Chương này trình bày kết quả thực nghiệm theo thiết lập ở Chương 4. Mọi con số đều lấy từ các lần chạy trên cụm HPC-UIT. Các quy ước sau áp dụng cho toàn chương.

- **Phân chia dữ liệu (train/val/test = 55/1/4 bệnh nhân, theo bệnh nhân, đóng băng):** huấn luyện trên 55 bệnh nhân (8,218 lát). **Tập kiểm thử:** 4 bệnh nhân của bộ dữ liệu `LDCT-and-Projection-data` [@moen2021ldct] (gọi tắt là dữ liệu AAPM, mục 4.1) được đóng băng trước khi huấn luyện: L058 (210 lát), L064 (209 lát), L094 (136 lát), L107 (202 lát), tổng cộng 757 lát. Bệnh nhân validation L110 (133 lát) chỉ dùng để chọn checkpoint và chọn cấu hình; số liệu của L110 luôn được gắn nhãn "validation".
- **Tập kiểm thử mở rộng ext40:** 40 bệnh nhân khác (5,935 lát), không thuộc 60 bệnh nhân của phân chia trên, được chấm bằng cùng các checkpoint và báo cáo riêng ở mục 5.9 (mục 4.1 mô tả cách chọn). Ngoài mục 5.9 và những chỗ ghi rõ, "tập kiểm thử" trong chương này là tập 4 bệnh nhân.
- **Cách tổng hợp:** mỗi ô là trung bình của 4 giá trị trung bình theo bệnh nhân ± độ lệch chuẩn mẫu (ddof = 1) qua 4 bệnh nhân (ở mục 5.9: 40 bệnh nhân). So sánh giữa hai phương pháp dùng hiệu số bắt cặp theo bệnh nhân $\Delta_p = Q_p(\text{mô hình}) - Q_p(\text{tham chiếu})$, với $Q_p$ là giá trị của một độ đo trên bệnh nhân $p$, và số bệnh nhân thắng $w/4$ (ở mục 5.9: $w/40$).
- **Không tuyên bố ý nghĩa thống kê trên tập kiểm thử 4 bệnh nhân:** với $n = 4$ bệnh nhân, giá trị $p$ nhỏ nhất mà kiểm định dấu hoặc Wilcoxon bắt cặp hai phía có thể đạt là $p_{\min} = 2/2^4 = 0.125$. Vì vậy mọi so sánh trên tập này chỉ mang tính mô tả. Kiểm định trên 757 lát sẽ coi các lát tương quan của cùng một bệnh nhân là độc lập (pseudo-replication), nên không được dùng. Kiểm định ở cấp bệnh nhân, theo giao thức đăng ký trước, chỉ có ở mục 5.9 (ext40, $n = 40$).
- **Nguồn gốc số liệu:** PSNR và RMSE giữ thẻ của job kiểm thử gốc (`hpc-uit:10432`, `hpc-uit:42456`, `hpc-uit:136448`, `hpc-uit:142523`, `hpc-uit:262088`, `hpc-uit:141770`, `hpc-uit:143289`). Toàn bộ SSIM kiểm thử là giá trị tính lại ở độ chính xác `float64` trên cùng các checkpoint đóng băng, thẻ `hpc-uit:276245` (mục 4.10 mô tả lý do; mục 5.11.3 và mục 6.2 nêu hệ quả). Mọi số của ext40 (PSNR, SSIM `float64`, RMSE) mang thẻ `hpc-uit:348780`. Số của seed 43 và 44 (mục 5.10) mang thẻ `hpc-uit:355925` (v2-F ở cả hai góc, LEARN 90°), `hpc-uit:407375` hoặc `hpc-uit:409657` (LEARN 120°, RegFormer).
- **Phần cứng và số lần chạy:** HPC-UIT, NVIDIA H200 MIG 2g.35gb. Mục 5.1–5.9 dùng seed 42, mỗi cấu hình một lần chạy; độ lệch chuẩn trong các mục này là độ lệch chuẩn giữa bệnh nhân, không phải giữa các seed. Mục 5.10 báo cáo ba seed (42, 43, 44) cho SOLAR v2-F, LEARN và RegFormer.
- **Ký hiệu mô hình:** SOLAR v1 là cấu hình tiền nhiệm ($K = 8$ tầng, một khối điều hòa dùng chung cho mọi tầng). SOLAR v2-F là cấu hình được chọn ($K = 8$, mỗi tầng một khối điều hòa riêng). SOLAR v2-P ($K = 14$, không dùng chung) chỉ có số liệu validation. Mô tả kiến trúc ở mục 3.2–3.7.
- RMSE được tính trên cùng thang cường độ với ảnh tham chiếu (mục 4.1 và mục 4.3). Mũi tên ↑/↓ chỉ chiều tốt hơn của chỉ số.

## 5.1. Kết quả chính trên tập kiểm thử

Bảng 5.1 và Bảng 5.2 tổng hợp kết quả của sáu phương pháp ở hai góc quét. Ở 90°, LEARN là lần chạy lại `LEARN_90_rerun` (huấn luyện `hpc-uit:225093`, kiểm thử `hpc-uit:262088`). Lần chạy LEARN 90° đầu tiên (`hpc-uit:92482`) bị phân kỳ ở epoch 9 và được thay thế theo quy tắc đã định trước; số liệu của nó được công bố ở cuối mục này.

**Bảng 5.1.** Kết quả kiểm thử ở LA-90° (vùng quét $[-45^\circ, 45^\circ]$, 64 góc chiếu, thiếu 50 % không gian Fourier). Trung bình 4 bệnh nhân ± độ lệch chuẩn mẫu (ddof = 1), 757 lát. HPC-UIT, NVIDIA H200 MIG 2g.35gb, seed 42, một lần chạy. SSIM: `float64`, `hpc-uit:276245`. PSNR/RMSE: thẻ ở cột cuối.

| Phương pháp | PSNR (dB) ↑ | SSIM ↑ (`hpc-uit:276245`) | RMSE ↓ | Nguồn PSNR/RMSE |
|:---|:---:|:---:|:---:|:---|
| FBP (Ram-Lak, giải tích) | 12.2725 ± 0.1567 | 0.5165 ± 0.1164 | 0.289391 ± 0.010774 | `hpc-uit:10432` |
| DuDoTrans [@wang2022dudotrans] | 22.3081 ± 0.8144 | 0.6962 ± 0.0276 | 0.089993 ± 0.008791 | `hpc-uit:136448` |
| LEARN [@chen2018learn] (`LEARN_90_rerun`) | 31.0464 ± 2.1455 | 0.9113 ± 0.0123 | 0.028325 ± 0.006972 | `hpc-uit:262088` |
| RegFormer [@xia2022regformer] | 30.6476 ± 1.7726 | 0.8958 ± 0.0126 | 0.029510 ± 0.006056 | `hpc-uit:136448` |
| SOLAR v1 ($K=8$, dùng chung) | 30.3109 ± 1.7958 | 0.8780 ± 0.0109 | 0.030732 ± 0.006417 | `hpc-uit:136448` |
| SOLAR v2-F ($K=8$, không dùng chung) | **31.5998 ± 2.1644** | **0.9139 ± 0.0190** | **0.026724 ± 0.006458** | `hpc-uit:262088` |

**Bảng 5.2.** Kết quả kiểm thử ở LA-120° (vùng quét $[-60^\circ, 60^\circ]$, 64 góc chiếu, thiếu khoảng 33.3 % không gian Fourier). Cùng quy ước với Bảng 5.1. HPC-UIT, NVIDIA H200 MIG 2g.35gb, seed 42, một lần chạy. SSIM: `float64`, `hpc-uit:276245`.

| Phương pháp | PSNR (dB) ↑ | SSIM ↑ (`hpc-uit:276245`) | RMSE ↓ | Nguồn PSNR/RMSE |
|:---|:---:|:---:|:---:|:---|
| FBP (Ram-Lak, giải tích) | 13.9015 ± 0.6163 | 0.5560 ± 0.1031 | 0.218877 ± 0.019228 | `hpc-uit:42456` |
| DuDoTrans [@wang2022dudotrans] | 24.8938 ± 0.7976 | 0.7344 ± 0.0301 | 0.063017 ± 0.008616 | `hpc-uit:142523` |
| LEARN [@chen2018learn] | 34.8805 ± 1.9183 | 0.9469 ± 0.0068 | 0.018088 ± 0.003850 | `hpc-uit:142523` |
| RegFormer [@xia2022regformer] | 34.8671 ± 2.0487 | 0.9506 ± 0.0102 | 0.018234 ± 0.003953 | `hpc-uit:142523` |
| SOLAR v1 ($K=8$, dùng chung) | 33.1607 ± 1.7929 | 0.9144 ± 0.0109 | 0.022288 ± 0.004341 | `hpc-uit:142523` |
| SOLAR v2-F ($K=8$, không dùng chung) | **35.7114 ± 2.2679** | **0.9529 ± 0.0100** | **0.016567 ± 0.003930** | `hpc-uit:262088` |

Giá trị in đậm là trung bình cao nhất (PSNR, SSIM) hoặc thấp nhất (RMSE) trong bảng. Việc in đậm chỉ phản ánh giá trị trung bình; các so sánh theo bệnh nhân ở mục 5.2 mới là căn cứ để nhận xét.

Ba quan sát rút ra từ hai bảng:

1. **Độ lệch chuẩn giữa bệnh nhân lớn hơn khoảng cách giữa các phương pháp học sâu mạnh nhất.** Ví dụ, ở 90° độ lệch chuẩn PSNR của SOLAR v2-F là 2.1644 dB, trong khi trung bình của nó chỉ cao hơn LEARN 0.5534 dB (mục 5.2). Phần lớn biến thiên đến từ độ khó khác nhau giữa các bệnh nhân: L094 cho PSNR cao nhất với mọi phương pháp học sâu, L058 cho PSNR thấp nhất. Do đó việc so sánh hai giá trị trung bình ± độ lệch chuẩn trong Bảng 5.1–5.2 không đủ để kết luận; mục 5.2 dùng hiệu số bắt cặp theo bệnh nhân.
2. **Khoảng cách giữa nhóm unrolling và hai phương pháp còn lại.** Ba phương pháp unrolling có bước dữ liệu lặp (LEARN, RegFormer, SOLAR) cách DuDoTrans hơn 8 dB PSNR ở 90° và hơn 8 dB ở 120°. FBP cho PSNR 12.2725 dB (90°) và 13.9015 dB (120°), phù hợp với lượng tần số bị thiếu.
3. **Ở 120°, LEARN và RegFormer gần như bằng nhau về PSNR** (34.8805 so với 34.8671 dB), còn RegFormer có SSIM trung bình cao hơn (0.9506 so với 0.9469). Ở 90°, thứ tự PSNR trung bình của ba mô hình đối sánh unrolling là LEARN > RegFormer > SOLAR v1.

**Công bố về lần chạy LEARN 90° bị phân kỳ.** Lần chạy đầu tiên (`hpc-uit:92482`) có `val_psnr` giảm từ 30.8147 dB (epoch 8; theo tên checkpoint) xuống 4.35 dB (epoch 9). Checkpoint tốt nhất trước phân kỳ (epoch 8) đạt 28.9083 ± 1.5884 dB PSNR (`hpc-uit:136448`) và 0.8769 ± 0.0117 SSIM (`hpc-uit:276245`) trên tập kiểm thử. Lần chạy lại dùng cùng siêu tham số và cùng seed 42 (`hpc-uit:225093`), không phân kỳ, và đạt 31.0464 ± 2.1455 dB (`hpc-uit:262088`). Theo quy tắc định trước, lần chạy lại thay thế lần đầu trong mọi so sánh chính. Như vậy SOLAR v2-F được so sánh với LEARN 90° mạnh hơn trong hai lần chạy.

## 5.2. Hiệu số bắt cặp theo bệnh nhân

Bảng 5.3 (PSNR) và Bảng 5.4 (SSIM) cho hiệu số $\Delta_p = Q_p(\text{v2-F}) - Q_p(\text{baseline})$ trên từng bệnh nhân, trung bình ± độ lệch chuẩn mẫu (ddof = 1) của 4 hiệu số, và số bệnh nhân thắng. Một bệnh nhân được tính là "thắng" khi $\Delta\text{PSNR} > 0$, $\Delta\text{SSIM} > 0$ hoặc $\Delta\text{RMSE} < 0$.

**Bảng 5.3.** Hiệu số PSNR bắt cặp (dB), v2-F − baseline. HPC-UIT, NVIDIA H200 MIG 2g.35gb, seed 42, một lần chạy. Thẻ: v2-F `hpc-uit:262088`; baseline theo cột "Nguồn baseline". Riêng hàng FBP, PSNR theo bệnh nhân được lấy từ CSV chấm lại `hpc-uit:276245` (`fbp_*_per_slice_results_ssimfp64.csv`), nên có thể lệch ở chữ số thập phân cuối so với log gốc `hpc-uit:10432`/`hpc-uit:42456` (PSNR trung bình của FBP lệch 0.000044 dB ở 90° và 0.000001 dB ở 120°, `hpc-uit:276245`). $n = 4$, $p_{\min} = 0.125$.

| Góc | Baseline (nguồn) | $\Delta$PSNR (mean ± std) | Thắng | L058 | L064 | L094 | L107 |
|:---:|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| 90° | LEARN_90_rerun (`hpc-uit:262088`) | +0.5534 ± 0.1540 | 4/4 | +0.6196 | +0.5754 | +0.6859 | +0.3327 |
| 90° | RegFormer (`hpc-uit:136448`) | +0.9522 ± 0.4603 | 4/4 | +0.6913 | +0.6863 | +1.6387 | +0.7926 |
| 90° | SOLAR v1 (`hpc-uit:136448`) | +1.2889 ± 0.3746 | 4/4 | +0.9188 | +1.1753 | +1.8083 | +1.2533 |
| 90° | DuDoTrans (`hpc-uit:136448`) | +9.2917 ± 1.7555 | 4/4 | +7.9358 | +8.7023 | +11.8717 | +8.6570 |
| 90° | FBP (`hpc-uit:10432`) | +19.3273 ± 2.2882 | 4/4 | +16.7253 | +18.7551 | +22.2508 | +19.5782 |
| 120° | LEARN (`hpc-uit:142523`) | +0.8309 ± 0.5029 | 4/4 | +0.7288 | +0.7243 | +1.5332 | +0.3374 |
| 120° | RegFormer (`hpc-uit:142523`) | +0.8443 ± 0.2205 | 4/4 | +0.6363 | +0.7718 | +1.1547 | +0.8143 |
| 120° | SOLAR v1 (`hpc-uit:142523`) | +2.5507 ± 0.4827 | 4/4 | +1.9680 | +2.5336 | +3.1500 | +2.5511 |
| 120° | DuDoTrans (`hpc-uit:142523`) | +10.8176 ± 1.6510 | 4/4 | +9.5175 | +10.4727 | +13.2236 | +10.0566 |
| 120° | FBP (`hpc-uit:42456`) | +21.8099 ± 2.8476 | 4/4 | +19.0304 | +20.9220 | +25.7752 | +21.5119 |

**Bảng 5.4.** Hiệu số SSIM bắt cặp (`float64`, `hpc-uit:276245`), v2-F − baseline. HPC-UIT, NVIDIA H200 MIG 2g.35gb, seed 42, một lần chạy. $n = 4$, $p_{\min} = 0.125$.

| Góc | Baseline | $\Delta$SSIM (mean ± std) | Thắng | L058 | L064 | L094 | L107 |
|:---:|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| 90° | LEARN_90_rerun | +0.0027 ± 0.0085 | **2/4** | -0.0012 | +0.0002 | +0.0152 | -0.0035 |
| 90° | RegFormer | +0.0182 ± 0.0271 | 4/4 | +0.0046 | +0.0051 | +0.0588 | +0.0043 |
| 90° | SOLAR v1 | +0.0359 ± 0.0243 | 4/4 | +0.0234 | +0.0267 | +0.0722 | +0.0214 |
| 90° | DuDoTrans | +0.2178 ± 0.0138 | 4/4 | +0.2348 | +0.2177 | +0.2177 | +0.2009 |
| 90° | FBP | +0.3974 ± 0.0980 | 4/4 | +0.4718 | +0.4588 | +0.2578 | +0.4013 |
| 120° | LEARN | +0.0060 ± 0.0057 | 4/4 | +0.0061 | +0.0026 | +0.0140 | +0.0014 |
| 120° | RegFormer | +0.0023 ± 0.0007 | 4/4 | +0.0033 | +0.0019 | +0.0024 | +0.0015 |
| 120° | SOLAR v1 | +0.0385 ± 0.0191 | 4/4 | +0.0311 | +0.0306 | +0.0668 | +0.0254 |
| 120° | DuDoTrans | +0.2185 ± 0.0217 | 4/4 | +0.2469 | +0.2242 | +0.2008 | +0.2023 |
| 120° | FBP | +0.3969 ± 0.0933 | 4/4 | +0.4720 | +0.4486 | +0.2637 | +0.4034 |

Từ Bảng 5.3 và 5.4:

- **PSNR:** SOLAR v2-F có PSNR cao hơn trên 4/4 bệnh nhân trong cả 10 phép so sánh (5 baseline × 2 góc). Biên nhỏ nhất theo bệnh nhân là +0.3327 dB (90°, L107, so với LEARN_90_rerun) và +0.3374 dB (120°, L107, so với LEARN).
- **RMSE:** cũng 4/4 trong cả 10 phép so sánh, ví dụ -0.001601 ± 0.000583 so với LEARN_90_rerun ở 90° (`hpc-uit:262088`) và -0.001521 ± 0.000659 so với LEARN ở 120° (`hpc-uit:262088` vs `hpc-uit:142523`).
- **SSIM:** 4/4 trong 9/10 phép so sánh. Ngoại lệ duy nhất là 90° so với LEARN_90_rerun: 2/4 bệnh nhân (mục 5.3).
- **Biên SSIM ở 120° so với RegFormer nhỏ** (+0.0023 ± 0.0007, các hiệu số theo bệnh nhân từ +0.0015 đến +0.0033), dù cùng dấu trên cả 4 bệnh nhân. Độ lớn này cùng bậc với mức hiệu chỉnh SSIM từ TF32 sang `float64` của từng mô hình (ví dụ +0.0108 cho trung bình 4 bệnh nhân của RegFormer 120°, `hpc-uit:276245`; mục 4.10)<!-- nguồn: campaign.md Bảng 7.1a -->. Vì cả hai mô hình được tính lại theo cùng một cách trên cùng checkpoint, dấu của hiệu số không đổi sau hiệu chỉnh (4/4 cả trước và sau). Chúng tôi mô tả kết quả này là một chênh lệch nhỏ, nhất quán về dấu.
- Với $n = 4$, kết quả 4/4 là kết quả cực trị có thể quan sát được, nhưng vẫn ứng với $p = 0.125$ hai phía. Đây là bằng chứng mô tả về tính nhất quán qua bệnh nhân, không phải bằng chứng thống kê.

## 5.3. Đánh đổi PSNR–SSIM ở 90° so với LEARN

Ở 90°, so với LEARN_90_rerun, SOLAR v2-F có:

- PSNR cao hơn trên 4/4 bệnh nhân: +0.5534 ± 0.1540 dB (`hpc-uit:262088`);
- RMSE thấp hơn trên 4/4 bệnh nhân: -0.001601 ± 0.000583 (`hpc-uit:262088`);
- SSIM cao hơn chỉ trên 2/4 bệnh nhân: +0.0027 ± 0.0085 (`hpc-uit:276245`).

Phân tích theo bệnh nhân (Bảng 5.4) cho thấy kết quả SSIM là hỗn hợp:

- L094: v2-F cao hơn +0.0152. Đây là hiệu số lớn nhất và quyết định dấu dương của giá trị trung bình.
- L064: +0.0002. Chúng tôi coi đây là **gần như hoà**, không phải một chiến thắng.
- L058 (-0.0012) và L107 (-0.0035): LEARN có SSIM cao hơn.

Trên ba bệnh nhân ngoài L094, hiệu số SSIM đều không vượt quá +0.0002. Vì vậy kết luận đúng cho 90° là: **SOLAR v2-F đổi được PSNR và RMSE cao hơn một cách nhất quán, nhưng không có lợi thế SSIM nhất quán so với LEARN.** Giá trị trung bình SSIM cao hơn (0.9139 so với 0.9113) chủ yếu do một bệnh nhân, và độ lệch chuẩn giữa bệnh nhân của SSIM v2-F (0.0190) lớn hơn của LEARN (0.0123) cũng vì L094. Kết luận đánh đổi này đã có trước khi hiệu chỉnh SSIM (2/4 ở bản TF32) và giữ nguyên sau hiệu chỉnh; biên trung bình thu hẹp từ +0.0035 xuống +0.0027 và biên ở L064 thu hẹp từ +0.0006 xuống +0.0002 (`hpc-uit:276245`).<!-- nguồn: campaign.md Bảng 7.1b; ssimfp64-acceptance-and-delta.md §5 -->

**Hai chỉ số đo hai tiêu chí khác nhau.** PSNR là một hàm đơn điệu của MSE toàn ảnh: nó đo năng lượng sai số $\ell_2$ trên mọi pixel và chịu ảnh hưởng mạnh bởi các sai số biên độ lớn, chẳng hạn vệt nhiễu (streak) hoặc lệch cường độ trên vùng rộng. SSIM [@wang2004ssim] so sánh trung bình, phương sai và hiệp phương sai cục bộ trong cửa sổ Gauss 11×11 rồi lấy trung bình trên ảnh. Trên vùng mô đồng nhất, phương sai cục bộ nhỏ, nên SSIM nhạy với các dao động biên độ nhỏ mà hầu như không làm thay đổi MSE. Do đó một mô hình có thể giảm MSE toàn cục mà không tăng SSIM ở mọi bệnh nhân.

**Điều đã đo được.** Hai mô hình được huấn luyện với cùng hàm mất mát ảnh MSE, cùng tập 55 bệnh nhân và cùng ngân sách 30 epoch (mục 4.4 và mục 4.5). SOLAR v2-F còn có thêm hạng mục phụ trên sinogram (relative MSE, trọng số 0.1). Khác biệt kiến trúc quan trọng nhất về phía dữ liệu là số lần gọi toán tử: mỗi lượt suy luận của v2-F thực hiện 40 phép chiếu $A$ và 41 phép $F$ (bước dữ liệu kiểu Gauss-Newton/CG trên hệ phương trình chuẩn có trọng số ramp, 4 bước CG mỗi tầng), trong khi LEARN thực hiện 14 phép $A$ và 14 phép $F$ (một bước gradient mỗi tầng; Bảng 5.9).<!-- nguồn: cost-table-T4.3.md §3.2 --> Khối điều hòa của LEARN ở mỗi tầng là ba lớp tích chập 5×5 (1→48→48→1); khối điều hòa của v2-F ở mỗi tầng gồm một nhánh CNN cục bộ và một nhánh attention theo cửa sổ (mục 3.4.2).

**Giả thuyết (chưa kiểm chứng).** Chúng tôi đề xuất cách giải thích sau, nhưng không có thí nghiệm nào trong khóa luận tách riêng được cơ chế này:

- *Giả thuyết H-a:* bước dữ liệu CG giải gần đúng hệ phương trình chuẩn ở mỗi tầng, nên kéo nghiệm về gần dữ liệu đo trên toàn ảnh hơn so với một bước gradient. Điều này có thể làm giảm sai số biên độ lớn và giải thích PSNR/RMSE cao hơn 4/4. Ablation abl-b trên v1 (thay CG bằng một bước gradient làm mất 1.7976 dB PSNR ở 90°, mục 5.6) phù hợp với H-a nhưng không tách riêng được nó: abl-b bỏ đồng thời bước dữ liệu proximal và hệ số cỡ bước theo tầng $1/\mu_k$ (mục 4.8), và nó so v1 với một biến thể của v1, không so v2-F với LEARN.
- *Giả thuyết H-b:* chuỗi 14 tầng tích chập 5×5 của LEARN hoạt động như một tiên nghiệm làm trơn cục bộ, giữ tương phản và cấu trúc cục bộ trên vùng mô đồng nhất. Điều này có thể giải thích vì sao LEARN có SSIM cao hơn trên L058 và L107.

Hai giả thuyết có giới hạn rõ. v2-F cũng có nhánh CNN cục bộ, nên khác biệt không thể quy về "có hay không có tích chập". Hai mô hình còn khác nhau về số tầng (8 so với 14), về nhánh attention và về trọng số hàm mất mát phụ. Để kiểm chứng cần các phân tích chưa được thực hiện: bản đồ SSIM theo vùng (mô đồng nhất so với biên), phân tích sai số theo dải tần trong và ngoài vùng Fourier bị thiếu, và nhiều seed hơn: với ba seed hiện có, hiệu số SSIM ở 90° so với LEARN đổi chiều giữa các seed (mục 5.10), nên chưa biết một hiệu số SSIM cỡ $10^{-3}$ có ổn định hay không.

**Đối chiếu với LEARN bị phân kỳ.** So với checkpoint epoch 8 của lần chạy LEARN 90° đầu tiên, v2-F có SSIM cao hơn trên 4/4 bệnh nhân (+0.0370 ± 0.0111, `hpc-uit:276245`). Chúng tôi không dùng so sánh này để kết luận, vì lần chạy đó đã được thay thế; nó chỉ cho thấy kết luận SSIM ở 90° phụ thuộc vào việc baseline được huấn luyện ổn định hay không.

**Đối chiếu với tập ext40.** Cùng phép so sánh v2-F − LEARN_90_rerun ở 90° được kiểm định trên 40 bệnh nhân ext40 (mục 5.9). PSNR và RMSE của v2-F tốt hơn trên 38/40 bệnh nhân. SSIM trung bình cao hơn có ý nghĩa sau Holm ($p = 1.60\times10^{-3}$), nhưng v2-F chỉ có SSIM cao hơn trên 23/40 bệnh nhân: 21/21 bệnh nhân GE và 2/19 bệnh nhân Siemens (`hpc-uit:348780`; mục 5.9.3–5.9.4). Trên tập kiểm thử 4 bệnh nhân, L094 là bệnh nhân GE duy nhất (mục 4.1) và cũng là bệnh nhân quyết định dấu dương của hiệu số SSIM trung bình; ba bệnh nhân Siemens cho hiệu số từ -0.0035 đến +0.0002 (Bảng 5.4). Như vậy, với các checkpoint seed 42, ext40 cho cùng bức tranh như mục này ở cấp bệnh nhân: ở 90°, v2-F có PSNR/RMSE tốt hơn LEARN trên đa số bệnh nhân, còn lợi thế SSIM thì không nhất quán và đi theo nhóm hãng máy. Sự trùng khớp với tập 4 bệnh nhân chỉ dựa trên một bệnh nhân GE (L094), nên nó là một quan sát nhất quán, không phải một kiểm chứng độc lập. Cả hai tập đều không tách được giả thuyết H-a và H-b.

**Phụ thuộc vào seed.** Mọi kết quả ở trên dùng một cặp checkpoint seed 42. Với seed 43, LEARN có PSNR cao hơn v2-F ở 90° trên cả hai tập: hiệu số v2-F − LEARN là -0.1303 dB trên tập 4 bệnh nhân (v2-F thắng 1/4) và -0.2625 dB trên ext40 (9/40), và SSIM của LEARN cũng cao hơn (`hpc-uit:355925`; mục 5.10). Vì vậy lợi thế PSNR/RMSE của v2-F so với LEARN ở 90° là kết quả của cặp checkpoint seed 42 và không lặp lại ở mọi seed.

## 5.4. Từ SOLAR v1 đến SOLAR v2

### 5.4.1. So sánh v1 và v2-F trên tập kiểm thử

**Bảng 5.5.** SOLAR v1 ($K = 8$, dùng chung, 225,414 tham số) và SOLAR v2-F ($K = 8$, không dùng chung, 839,881 tham số) trên tập kiểm thử 4 bệnh nhân (757 lát). HPC-UIT, NVIDIA H200 MIG 2g.35gb, seed 42, một lần chạy. PSNR/RMSE: v1 `hpc-uit:136448` (90°) / `hpc-uit:142523` (120°), v2-F `hpc-uit:262088`. SSIM: `hpc-uit:276245`.

| Góc | Chỉ số | v1 | v2-F | $\Delta$ (v2-F − v1) | Thắng |
|:---:|:---|:---:|:---:|:---:|:---:|
| 90° | PSNR (dB) | 30.3109 ± 1.7958 | 31.5998 ± 2.1644 | +1.2889 ± 0.3746 | 4/4 |
| 90° | SSIM | 0.8780 ± 0.0109 | 0.9139 ± 0.0190 | +0.0359 ± 0.0243 | 4/4 |
| 90° | RMSE | 0.030732 ± 0.006417 | 0.026724 ± 0.006458 | -0.004007 ± 0.000194 | 4/4 |
| 120° | PSNR (dB) | 33.1607 ± 1.7929 | 35.7114 ± 2.2679 | +2.5507 ± 0.4827 | 4/4 |
| 120° | SSIM | 0.9144 ± 0.0109 | 0.9529 ± 0.0100 | +0.0385 ± 0.0191 | 4/4 |
| 120° | RMSE | 0.022288 ± 0.004341 | 0.016567 ± 0.003930 | -0.005721 ± 0.000700 | 4/4 |

v2-F cải thiện so với v1 trên 4/4 bệnh nhân ở cả ba chỉ số và cả hai góc. Mức tăng PSNR ở 120° (+2.5507 dB) lớn hơn ở 90° (+1.2889 dB). Ở 120°, v1 thấp hơn cả LEARN và RegFormer; v2-F thì cao hơn cả hai (Bảng 5.2).

**v2 là một gói thay đổi.** So với v1, v2-F thay đổi đồng thời: (i) mỗi tầng một khối điều hòa riêng; (ii) quét Mamba theo góc bằng nhân CUDA thay cho vòng lặp Python (cùng phép tính, khác cách thực thi); (iii) mục tiêu phụ của nhánh sinogram là $Ax_{\rm gt}$ thay cho sinogram đo, với relative MSE; (iv) chỉ số validation dùng cùng `data_range` với tập kiểm thử; (v) bộ chặn độ cong trong CG. Hiệu số v2-F − v1 vì vậy là hiệu ứng của cả gói. Khóa luận không quy hiệu số này cho một thành phần đơn lẻ nào, và không có lần chạy nào tách riêng từng thay đổi trên cấu hình v2.

### 5.4.2. Chọn cấu hình theo quy tắc định trước

Quy tắc chọn được đăng ký trước khi có số liệu validation của v2 (mục 4.7):<!-- nguồn: solar-v2-proposal.md §5 -->

1. Ứng viên: v1 (chấm lại trên L110 bằng chỉ số của tập kiểm thử), v2-P, v2-F; mỗi ứng viên dùng checkpoint có `val_psnr` tốt nhất.
2. Chọn **một cấu hình cho cả hai góc**: ứng viên có PSNR trung bình hai góc cao nhất trên L110. Nếu hai ứng viên đứng đầu cách nhau không quá 0.05 dB, chọn ứng viên ít tham số hơn.
3. Chỉ chạy kiểm thử một lần trên cấu hình đã đóng băng.
4. Báo cáo mọi biến thể đã thử, kể cả biến thể không được chọn.

**Bảng 5.6.** **Tập validation L110, không phải kết quả kiểm thử.** Một bệnh nhân, 133 lát, `hpc-uit:261450` (chấm lại trên NVIDIA H200 MIG 1g.18gb; các mô hình huấn luyện trên HPC-UIT, NVIDIA H200 MIG 2g.35gb, seed 42, một lần chạy). Giá trị: trung bình ± độ lệch chuẩn theo lát (ddof = 1 qua 133 lát của một bệnh nhân; không phải độ lệch chuẩn giữa bệnh nhân hay giữa seed). SSIM ở cột này vẫn là bản TF32 vì tập validation không được chấm lại bằng `float64`; quy tắc chọn chỉ dùng PSNR.

| Ứng viên | Cấu hình | Tham số | Góc | PSNR L110 (dB) | SSIM L110 (TF32) | PSNR trung bình 2 góc (dB) | Quyết định |
|:---|:---|---:|:---:|:---:|:---:|:---:|:---|
| SOLAR v1 | $K=8$, dùng chung | 225,414 | 90° | 31.5046 ± 1.9871 | 0.8958 ± 0.0178 | 32.7764 | không chọn |
| SOLAR v1 | $K=8$, dùng chung | 225,414 | 120° | 34.0482 ± 2.0134 | 0.9254 ± 0.0114 | 32.7764 | không chọn |
| SOLAR v2-P | $K=14$, không dùng chung | 1,366,579 | 90° | 30.0972 ± 2.3825 | 0.8720 ± 0.0253 | 33.4247 | không chọn; không kiểm thử |
| SOLAR v2-P | $K=14$, không dùng chung | 1,366,579 | 120° | 36.7523 ± 1.5498 | 0.9555 ± 0.0067 | 33.4247 | không chọn; không kiểm thử |
| SOLAR v2-F | $K=8$, không dùng chung | 839,881 | 90° | 32.6964 ± 1.9593 | 0.9181 ± 0.0144 | 34.4881 | **chọn, đóng băng** |
| SOLAR v2-F | $K=8$, không dùng chung | 839,881 | 120° | 36.2798 ± 1.7218 | 0.9517 ± 0.0078 | 34.4881 | **chọn, đóng băng** |

Áp dụng quy tắc:<!-- nguồn: gate-selection.md §1, §5 -->

- v2-F có PSNR trung bình hai góc cao nhất: 34.4881 dB, so với 33.4247 dB của v2-P và 32.7764 dB của v1 (`hpc-uit:261450`). Khoảng cách v2-F − v2-P là +1.0634 dB, lớn hơn ngưỡng hoà 0.05 dB, nên không cần dùng tiêu chí số tham số. Khoảng cách v2-F − v1 là +1.7117 dB.
- **Kết quả theo từng góc không đồng nhất.** v2-P cao hơn v2-F ở 120° trên L110 (36.7523 so với 36.2798 dB, tức -0.4725 dB cho v2-F) nhưng thấp hơn nhiều ở 90° (+2.5993 dB cho v2-F). Quy tắc định trước cấm chọn cấu hình riêng cho từng góc sau khi đã thấy số liệu, nên v2-F được dùng cho cả hai góc.
- v2-P không được chạy trên tập kiểm thử. Khóa luận chỉ báo cáo số liệu validation của nó. Vì vậy không thể nói gì về việc tăng độ sâu lên $K = 14$ có giúp ích ở 120° trên tập kiểm thử hay không; chênh lệch -0.4725 dB ở 120° chỉ đo trên một bệnh nhân.
- Checkpoint của v1 được huấn luyện với chỉ số validation theo `data_range = 1`. Khi chấm lại cùng checkpoint theo chỉ số của tập kiểm thử (`gt_minmax`), PSNR validation của v1 ở 90° là 31.5046 dB thay cho 32.0122 dB trong tên checkpoint (`hpc-uit:261450`). Bảng 5.6 dùng giá trị chấm lại để ba ứng viên cùng thang đo.

## 5.5. Chế độ lỗi của v2-P ở 90°

Trong thiết kế 2×2 (độ sâu $K \in \{8, 14\}$ × góc quét $\{90^\circ, 120^\circ\}$, cùng các công tắc v2 và seed 42), chỉ có v2-P ở 90° không ổn định. Ba lần chạy còn lại (v2-F 90°, v2-P 120°, v2-F 120°) có `train_loss_epoch` giảm đơn điệu qua 30 epoch và không có bước huấn luyện nào với `train_loss_step` > 0.05.<!-- nguồn: v2p90-instability.md §1, §3, §4 --> Mọi số liệu dưới đây là validation trên L110 trong quá trình huấn luyện (`hpc-uit:223613+243141` cho v2-P 90°, `hpc-uit:225869+242359` cho v2-F 90°), không phải số liệu kiểm thử.

**Điều quan sát được.**

- v2-P 90° có các cụm bước huấn luyện với mất mát tăng đột biến. Mất mát bước lớn nhất là 4.09 (epoch 9, 61 bước > 0.05) và 4.18 (epoch 22). Không có giá trị NaN/Inf trong các mất mát bước được ghi lại.
- Sau mỗi cụm, `val_psnr` giảm mạnh. Lớn nhất là ở epoch 9: `val_psnr` 20.30 dB, `val_ssim` 0.357, giảm 8.40 dB so với epoch 8.
- Ngay cả ở các epoch không có đột biến, `train_loss_epoch` của v2-P 90° vẫn cao hơn của v2-F 90° (0.00102 so với 0.000448 ở epoch 29). Ngược lại, ở 120° v2-P khớp dữ liệu huấn luyện tốt hơn v2-F (0.000144 so với 0.000168 ở epoch 29).

**Điều đã bị loại trừ.**

1. *Dao động tốc độ học theo chu kỳ 5 epoch:* SOLAR dùng `CosineAnnealingLR` với `T_max = 30` (giảm đơn điệu từ $10^{-4}$ về $10^{-5}$); `T_max = 5` chỉ có ở các baseline. Các lần giảm `val_psnr` của v2-P 90° rơi vào nhiều pha khác nhau của chu kỳ 5 epoch, và chuỗi $\Delta$`val_psnr` của v2-P 90° và v2-F 90° hầu như không tương quan (Pearson $r = -0.0254$, epoch 1–29).
2. *Lỗi trạng thái optimizer/scheduler khi tiếp tục huấn luyện ở epoch 15* (job bị dừng do hết hạn mức đĩa): phần lớn bất ổn (epoch 2, 4, 8, 9) và phần lớn khoảng cách so với v2-F đã xảy ra trước khi tiếp tục. Log xác nhận khôi phục toàn bộ trạng thái, và cùng cơ chế tiếp tục được dùng cho v2-F 90° và v2-P 120° mà không gây bất ổn.

**Điều còn mở.** Dữ liệu phù hợp với một tương tác giữa độ sâu $K = 14$ và góc quét 90°, nhưng cơ chế kích hoạt chưa được tách riêng. Cụ thể, các log cục bộ không cho biết:

- đột biến bắt nguồn từ mất mát ảnh hay mất mát sinogram (chỉ biết mất mát sinogram trung bình ở epoch 15–29 của v2-P 90° là 1.465e-4, so với 1.673e-5 của v2-F 90°);
- bộ chặn độ cong trong CG có kích hoạt trước epoch 29 hay không (ở epoch 29 là 0 lần);
- cắt gradient (hiện không bật), khởi động tốc độ học (warm-up) hoặc tốc độ học nhỏ hơn có ổn định được v2-P 90° hay không;
- hành vi này có lặp lại với seed khác hay không (chỉ có một lần chạy).

Vì vậy khóa luận chỉ ghi nhận đây là một chế độ lỗi quan sát được trong một lần chạy, trên một bệnh nhân validation. Kết quả này không cho phép kết luận rằng $K = 14$ kém hơn $K = 8$ nói chung.

## 5.6. Nghiên cứu bóc tách trên SOLAR v1

**Các ablation trong mục này được thực hiện trên SOLAR v1, không phải trên SOLAR v2-F.** Mọi biến thể (Wave B ở 90°, Wave C ở 120°) dùng cấu hình v1 ($K = 8$, dùng chung, quét Python, mục tiêu sinogram là dữ liệu đo, chỉ số validation `data_range = 1`), và được so với chính SOLAR v1 làm mốc. Hàng ablation không được đặt cạnh v2-F. Các biến thể:

- **abl-a:** bỏ toàn bộ nhánh sinogram (bao hàm abl-c);
- **abl-b:** thay bước dữ liệu CG bằng một bước gradient bậc nhất mỗi tầng ($K = 8$);
- **abl-c:** thay khối Bi-Mamba theo góc trong nhánh sinogram bằng khối Conv2D;
- **abl-d:** thay khối điều hòa hai nhánh (CNN cục bộ + attention theo cửa sổ) bằng khối điều hòa chỉ gồm CNN.

Ở 120°, chỉ abl-b được chạy. abl-a, abl-c và abl-d ở 120° **chưa được chạy** do quyết định phạm vi; các ô tương ứng để trống có chủ đích.

**Bảng 5.7.** Ablation trên SOLAR v1, tập kiểm thử 4 bệnh nhân (757 lát). Trung bình 4 bệnh nhân ± ddof = 1. HPC-UIT, NVIDIA H200 MIG 2g.35gb, seed 42, một lần chạy. PSNR/RMSE: v1 `hpc-uit:136448` (90°) / `hpc-uit:142523` (120°); ablation `hpc-uit:141770` (90°) / `hpc-uit:143289` (120°). SSIM: `hpc-uit:276245`. Số tham số đếm từ mã nguồn và log huấn luyện (`hpc-uit:90890`, `hpc-uit:106034`, `hpc-uit:91646`, `hpc-uit:111206`, `hpc-uit:100299`).<!-- nguồn: cost-table-T4.3.md §3.1 -->

| Góc | Biến thể (trên v1) | Tham số | PSNR (dB) ↑ | SSIM ↑ | RMSE ↓ |
|:---:|:---|---:|:---:|:---:|:---:|
| 90° | v1 (mốc) | 225,414 | 30.3109 ± 1.7958 | 0.8780 ± 0.0109 | 0.030732 ± 0.006417 |
| 90° | abl-a: bỏ nhánh sinogram | 87,797 | 30.1770 ± 1.9148 | 0.8776 ± 0.0087 | 0.031378 ± 0.006821 |
| 90° | abl-b: gradient bậc nhất thay CG | 225,406 | 28.5133 ± 2.0542 | 0.8523 ± 0.0104 | 0.038119 ± 0.009205 |
| 90° | abl-c: Conv2D thay Bi-Mamba (sinogram) | 172,038 | 29.8647 ± 1.9047 | 0.8714 ± 0.0089 | 0.032675 ± 0.007096 |
| 90° | abl-d: khối điều hòa chỉ CNN | 267,906 | 30.1309 ± 1.7620 | 0.8757 ± 0.0101 | 0.031437 ± 0.006375 |
| 120° | v1 (mốc) | 225,414 | 33.1607 ± 1.7929 | 0.9144 ± 0.0109 | 0.022288 ± 0.004341 |
| 120° | abl-b: gradient bậc nhất thay CG | 225,406 | 31.6583 ± 2.0918 | 0.9021 ± 0.0108 | 0.026738 ± 0.006392 |

**Bảng 5.8.** Hiệu số bắt cặp theo bệnh nhân, ablation − v1 ($n = 4$, ddof = 1, $p_{\min} = 0.125$). HPC-UIT, NVIDIA H200 MIG 2g.35gb, seed 42, một lần chạy. Thẻ như Bảng 5.7.

| Góc | Biến thể | $\Delta$PSNR (dB) | Thắng | $\Delta$SSIM (`hpc-uit:276245`) | Thắng | $\Delta$RMSE | Thắng |
|:---:|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| 90° | abl-a | -0.1339 ± 0.1753 | 1/4 | -0.0004 ± 0.0042 | 1/4 | +0.000647 ± 0.000706 | 1/4 |
| 90° | abl-b | -1.7976 ± 0.2725 | 0/4 | -0.0257 ± 0.0044 | 0/4 | +0.007388 ± 0.002821 | 0/4 |
| 90° | abl-c | -0.4462 ± 0.1391 | 0/4 | -0.0066 ± 0.0039 | 0/4 | +0.001943 ± 0.000806 | 0/4 |
| 90° | abl-d | -0.1800 ± 0.0588 | 0/4 | -0.0023 ± 0.0022 | 1/4 | +0.000705 ± 0.000298 | 0/4 |
| 120° | abl-b | -1.5024 ± 0.3940 | 0/4 | -0.0124 ± 0.0173 | 1/4 | +0.004450 ± 0.002240 | 0/4 |

"Thắng" ở đây nghĩa là biến thể ablation tốt hơn v1 trên bệnh nhân đó.

Nhận xét (chỉ trong phạm vi v1):

- **Ở 90°, abl-b làm giảm PSNR nhiều nhất trong bốn biến thể.** Thay bước CG bằng một bước gradient bậc nhất (abl-b) làm giảm PSNR -1.7976 dB ở 90°, nhiều hơn mọi ablation khác ở góc này, và -1.5024 dB ở 120°, đều 0/4. Ở 120° chỉ abl-b được chạy, nên không có biến thể nào để so thứ hạng ở góc này. abl-b bỏ đồng thời hai thứ, bước dữ liệu proximal và hệ số cỡ bước theo tầng $1/\mu_k$ (mục 4.8), nên mức giảm này không quy riêng cho bộ giải CG. Đổi lại, abl-b chỉ gọi 8 phép $A$ và 9 phép $F$ mỗi lượt (17 so với tối đa 81 của v1) và huấn luyện nhanh hơn (46.70 so với 78.67 phút/epoch ở 90°, `hpc-uit:91646` so với `hpc-uit:90890`).<!-- nguồn: cost-table-T4.3.md §1 -->
- **abl-c hiện là 0/4 trên cả ba chỉ số.** Trước hiệu chỉnh SSIM, abl-c có SSIM cao hơn v1 trên 1/4 bệnh nhân (L094, +0.0001 ở bản TF32). Sau khi tính lại bằng `float64`, hiệu số ở L094 là -0.0011, nên v1 tốt hơn abl-c trên 4/4 bệnh nhân ở PSNR, SSIM và RMSE.
- **Đóng góp của nhánh sinogram là nhỏ.** Bỏ toàn bộ nhánh sinogram (abl-a) chỉ làm PSNR giảm -0.1339 ± 0.1753 dB, và abl-a còn cao hơn v1 trên một bệnh nhân (L094: 32.6700 so với 32.5506 dB). Trung bình SSIM đổi dấu nhẹ sau hiệu chỉnh `float64`, từ +0.0000 thành -0.0004 ± 0.0042 (vẫn 1/4). Trong khi đó abl-a giảm tham số từ 225,414 xuống 87,797. Kết quả này không ủng hộ việc mô tả nhánh Bi-Mamba theo góc như một thành phần đóng góp lớn trong v1.
- **Thay Bi-Mamba bằng Conv2D (abl-c, -0.4462 dB) làm giảm nhiều hơn so với bỏ hẳn nhánh sinogram (abl-a, -0.1339 dB).** Nói cách khác, một nhánh sinogram dạng Conv2D cho kết quả thấp hơn không có nhánh nào. Chúng tôi không có thí nghiệm giải thích điều này; một giả thuyết là nhánh sinogram kém phù hợp có thể đưa sai lệch vào dữ liệu mà bước CG sau đó khớp theo.
- **Khối điều hòa hai nhánh** (abl-d): thay bằng khối điều hòa chỉ CNN làm giảm -0.1800 ± 0.0588 dB, 0/4 về PSNR, với SSIM 1/4 (L094).

**Giới hạn của các kết luận ablation.** v2-F thay đổi mục tiêu phụ của nhánh sinogram, bỏ dùng chung trọng số và đổi chỉ số validation, nên đóng góp của từng thành phần trong v2-F có thể khác với v1. Chạy lại các ablation trên v2-F là việc của hướng phát triển (mục 6.3).

## 5.7. Chi phí tính toán và độ trễ suy luận

Bảng 5.9 tổng hợp chi phí huấn luyện (từ log các job huấn luyện) và độ trễ suy luận đo trong job `hpc-uit:263211`. Giao thức đo độ trễ: NVIDIA H200 MIG 2g.35gb (driver 580.126.20, CUDA driver 13.0 theo `263211.out`; môi trường được ghim PyTorch 2.8.0+cu128 trong `scripts/setup_env_hpcuit.sh`, log đo không in phiên bản PyTorch lúc chạy), batch 1, FP32, ảnh 256×256, 64 góc chiếu (LA-90°), 20 lượt khởi động, 100 lượt đo, `torch.no_grad()`, `torch.cuda.synchronize()` trước và sau mỗi lượt; độ lệch chuẩn tính với ddof = 0 qua 100 lượt; VRAM đỉnh qua `torch.cuda.max_memory_allocated()`. Độ trễ đo trên checkpoint 90° của mỗi mô hình. Mọi số trong bảng đến từ cùng một loại phần cứng.

**Bảng 5.9.** Chi phí huấn luyện và suy luận. HPC-UIT, NVIDIA H200 MIG 2g.35gb, seed 42, một lần chạy cho mỗi cấu hình. Thời gian huấn luyện: trung bình phút/epoch của vòng huấn luyện 8,218 bước, từ log của job huấn luyện ghi trong cột cuối. Độ trễ, FPS, VRAM suy luận: `hpc-uit:263211`. Số lần gọi toán tử: mỗi lượt `forward()`, $A$ = phép chiếu, $F$ = phép chiếu ngược lọc (FBP) dùng trong mã.

| Mô hình | Tham số | Gọi toán tử / forward ($A$ / $F$ / tổng) | Huấn luyện (phút/epoch) 90° / 120° | VRAM đỉnh huấn luyện (MB) | Độ trễ suy luận (ms) | FPS | VRAM đỉnh suy luận (MB) | Job huấn luyện 90° / 120° |
|:---|---:|:---:|:---:|---:|:---:|---:|---:|:---|
| FBP | 0 | không áp dụng (giải tích) | không áp dụng | không áp dụng | 2.053 ± 0.022 | 487.08 | 0.62 | không áp dụng |
| DuDoTrans | 129,554 | 0 / 1 / 1 | 4.29 / 4.10 | 735.47 | 11.307 ± 0.127 | 88.44 | 141.77 | `hpc-uit:98349` / `hpc-uit:131003` |
| LEARN | 841,372 | 14 / 14 / 28 | 19.73 / 20.17 | 422.56 | 56.766 ± 16.770 | 17.62 | 52.46 | `hpc-uit:225093` / `hpc-uit:126792` |
| RegFormer | 1,228,948 | 14 / 14 / 28 | 35.78 / 35.09 | 4296.71 | 112.230 ± 1.894 | 8.91 | 274.27 | `hpc-uit:99107` / `hpc-uit:129061` |
| SOLAR v1 | 225,414 | ≤ 40 / ≤ 41 / ≤ 81 | 78.67 / 78.84 | 5386.12 | 194.276 ± 15.853 | 5.15 | 270.47 | `hpc-uit:90890` / `hpc-uit:115155` |
| SOLAR v2-F | 839,881 | 40 / 41 / 81 | 58.87 / 58.93 | 3117.55 | 177.241 ± 12.806 | 5.64 | 273.07 | `hpc-uit:225869+242359` / `hpc-uit:241140` |
| SOLAR v2-P (chỉ validation) | 1,366,579 | 70 / 71 / 141 | 100.75 / 97.78 | 4910.49 | chưa đo | chưa đo | chưa đo | `hpc-uit:223613+243141` / `hpc-uit:224315+241755` |

Ghi chú cho Bảng 5.9:

- Trong `training_step`, v2-F và v2-P gọi thêm một phép $A$ không lấy gradient để tạo mục tiêu sinogram $Ax_{\rm gt}$; DuDoTrans gọi thêm một phép $A$ có gradient cho hàm mất mát sinogram.
- Với v2-F, số lần gọi 40/41 là số thực thi: bộ đếm của bộ chặn độ cong cho thấy CG chạy đủ 4 bước ở mọi tầng (262,976 lần kiểm tra trong epoch huấn luyện cuối, không lần nào dừng sớm). Với v1, bộ đếm này không bật nên 40/41 là cận trên.
- Thời gian huấn luyện của v2-F 90° và v2-P là trung bình qua hai đoạn job (job bị dừng do hết hạn mức đĩa và được tiếp tục từ checkpoint).
- LEARN 90° dùng lần chạy lại `hpc-uit:225093`; lần chạy đầu `hpc-uit:92482` có thời gian 20.56 phút/epoch.

Nhận xét:

- **v2-F là mô hình chậm thứ hai khi suy luận** theo độ trễ trung bình (177.241 ± 12.806 ms/lát, 5.64 FPS); chỉ v1 có độ trễ trung bình cao hơn (194.276 ± 15.853 ms). Nó chậm hơn RegFormer (112.230 ms), LEARN (56.766 ms), DuDoTrans (11.307 ms) và FBP (2.053 ms). Điều này phù hợp với số lần gọi toán tử: 81 lần mỗi lượt so với 28 của LEARN và RegFormer.
- **v2-F huấn luyện nhanh hơn v1 dù có nhiều tham số hơn** (839,881 so với 225,414): 58.87 so với 78.67 phút/epoch ở 90°, với VRAM huấn luyện thấp hơn (3117.55 so với 5386.12 MB). Độ trễ suy luận trung bình của v2-F thấp hơn v1 17.035 ms (*suy ra* từ Bảng 5.9), nhưng khoảng ± độ lệch chuẩn của hai mô hình chồng lấn và chỉ có một lượt đo (`hpc-uit:263211`); chúng tôi không kết luận chênh lệch độ trễ này ổn định. Một phép đo có kiểm soát trong `hpc-uit:222568` cho thấy riêng việc chuyển quét Mamba từ Python sang nhân CUDA trên v1 làm thời gian dự kiến giảm từ 79.38 xuống 56.46 phút/epoch và VRAM từ 5386.24 xuống 3110.24 MB. Với độ trễ suy luận, chúng tôi không có phép đo tách riêng tương tự, nên chỉ nói khác biệt này phù hợp với thay đổi cách quét.
- **Độ lệch chuẩn độ trễ của LEARN lớn** (16.770 ms trên trung bình 56.766 ms), trong khi RegFormer, có cùng 28 lần gọi toán tử, chỉ có 1.894 ms. SOLAR v1 (15.853 ms) và v2-F (12.806 ms) cũng có độ lệch chuẩn lớn. Chúng tôi báo cáo các giá trị này đúng như đo được; nguyên nhân của độ dao động chưa được khảo sát và không suy diễn ở đây.
- **Chi phí huấn luyện:** v2-F cần thời gian mỗi epoch khoảng 1.66× RegFormer, 2.95× LEARN và 14.0× DuDoTrans (tỷ lệ giữa các thời gian huấn luyện mỗi epoch ở Bảng 5.9, lấy trung bình hai góc 90° và 120°).<!-- nguồn: cost-table-T4.3.md §5 --> Ngoài ra các baseline giữ cấu hình mặc định trong repo và không được tinh chỉnh. Hai điểm này là một phần của lưu ý về tính công bằng (mục 5.11.3, mục 6.2).

## 5.8. Hình ảnh định tính

Các lát hiển thị được chọn theo một quy tắc đăng ký trước để tránh chọn lọc có lợi.<!-- nguồn: qualitative-slice-selection.md §2 --> Với mỗi bệnh nhân kiểm thử, chọn lát có PSNR của SOLAR v2-F ở 90° gần trung vị PSNR 90° của bệnh nhân đó nhất. Nếu hoà, chọn lát có PSNR v2-F ở 120° gần trung vị 120° nhất, rồi đến chỉ số lát nhỏ nhất. Kết quả: **L058 lát 210, L064 lát 31, L094 lát 84, L107 lát 188**. Cùng bốn lát được dùng cho cả hai góc. Hình được kết xuất trong job `hpc-uit:265874`.

![**Hình 5.1.** Lưới định tính LA-90°. Hàng: bốn bệnh nhân kiểm thử (L058 lát 210, L064 lát 31, L094 lát 84, L107 lát 188), chọn theo quy tắc trung vị PSNR của v2-F ở 90° đăng ký trước. Cột: ảnh tham chiếu (GT), FBP, DuDoTrans, LEARN (checkpoint `LEARN_90_rerun`), RegFormer, SOLAR v1, SOLAR v2-F. Mỗi bệnh nhân có một hàng ảnh tái tạo (cửa sổ hiển thị chung [0.0, 1.0]) và một hàng bản đồ sai số tuyệt đối |Pred − GT| với thang màu chung, cực đại 0.6045. Tiêu đề trong ảnh ghi PSNR và SSIM bản TF32 (hình được kết xuất trước khi hiệu chỉnh SSIM); giá trị SSIM `float64` ở Bảng 5.10. Tiêu đề in đậm của cột SOLAR v2-F chỉ đánh dấu cột, không có nghĩa là giá trị tốt nhất. `hpc-uit:265874`; HPC-UIT, seed 42, một lần chạy.](../reports/hpc-uit-55p/figures_t4/qualitative_90_grid.png)

![**Hình 5.2.** Lưới định tính LA-120°, cùng bốn lát và cùng bố cục với Hình 5.1. Cửa sổ hiển thị chung [0.0, 1.0]; thang màu sai số chung, cực đại 0.4752 (khác với Hình 5.1, nên không so sánh trực tiếp màu sai số giữa hai hình). Tiêu đề trong ảnh ghi SSIM bản TF32; giá trị `float64` ở Bảng 5.10. Tiêu đề in đậm của cột SOLAR v2-F chỉ đánh dấu cột. `hpc-uit:265874`; HPC-UIT, seed 42, một lần chạy.](../reports/hpc-uit-55p/figures_t4/qualitative_120_grid.png)

**Bảng 5.10.** PSNR (dB) / SSIM `float64` trên bốn lát hiển thị. PSNR: `hpc-uit:265874` (khớp với CSV kiểm thử); SSIM: `hpc-uit:276245`. HPC-UIT, NVIDIA H200 MIG 2g.35gb, seed 42, một lần chạy. Đây là giá trị của từng lát, không phải trung bình bệnh nhân.

| Bệnh nhân (lát) | Góc | FBP | DuDoTrans | LEARN | RegFormer | SOLAR v1 | SOLAR v2-F |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| L058 (210) | 90° | 11.9800 / 0.4281 | 24.0296 / 0.7378 | 30.1898 / 0.9196 | 29.5537 / 0.9059 | 28.6183 / 0.8959 | 29.7364 / 0.9124 |
| L064 (31) | 90° | 11.6497 / 0.4709 | 22.0747 / 0.7000 | 29.6818 / 0.9025 | 29.5284 / 0.8963 | 30.9062 / 0.8832 | 31.1810 / 0.9040 |
| L094 (84) | 90° | 12.0105 / 0.6946 | 22.5760 / 0.7249 | 34.2780 / 0.9306 | 33.5092 / 0.8806 | 33.0310 / 0.8715 | 34.5741 / 0.9415 |
| L107 (188) | 90° | 12.0675 / 0.5742 | 23.1095 / 0.7471 | 32.7216 / 0.9333 | 31.7728 / 0.9268 | 31.3793 / 0.9169 | 31.9670 / 0.9277 |
| L058 (210) | 120° | 14.1846 / 0.4789 | 26.2523 / 0.7515 | 32.3793 / 0.9446 | 32.4133 / 0.9500 | 31.6673 / 0.9286 | 32.3693 / 0.9507 |
| L064 (31) | 120° | 13.4457 / 0.4919 | 24.6117 / 0.7370 | 34.4220 / 0.9374 | 35.5927 / 0.9417 | 34.1553 / 0.9153 | 35.9659 / 0.9447 |
| L094 (84) | 120° | 12.7566 / 0.7106 | 25.6517 / 0.7852 | 38.0015 / 0.9570 | 38.1498 / 0.9695 | 36.0607 / 0.8983 | 38.9227 / 0.9661 |
| L107 (188) | 120° | 13.9824 / 0.6193 | 25.5424 / 0.7719 | 35.1794 / 0.9565 | 35.2418 / 0.9574 | 33.8463 / 0.9402 | 35.5021 / 0.9567 |

**Những gì nhìn thấy trong hình.**

- **FBP:** ở cả hai góc, ảnh FBP có các vệt và vùng nhoè theo hướng của cung quét, cường độ bị sai lệch trên vùng rộng của cơ thể, và bản đồ sai số sáng trên phần lớn diện tích cơ thể. Hai hình dùng thang màu sai số khác nhau, nên chúng tôi không so sánh độ rộng vùng sai số giữa 90° và 120° bằng mắt.
- **DuDoTrans:** giảm phần lớn sai lệch cường độ của FBP, nhưng vẫn còn các mẫu vệt nhìn thấy được trong ảnh và trong bản đồ sai số, nhất là ở 90°.
- **LEARN, RegFormer, SOLAR v1, SOLAR v2-F:** ở độ phân giải của hình, ảnh tái tạo của bốn mô hình rất giống nhau. Sai số tập trung ở các biên tương phản cao: viền xương và đường bao cơ thể (ví dụ phần mép phải của L058 lát 210 xuất hiện ở cả bốn mô hình, ở cả hai góc). Khác biệt giữa bốn mô hình khó phân biệt bằng mắt; Bảng 5.10 cho giá trị định lượng.

**Những lát mà v2-F không đứng đầu.** Ở mức từng lát, kết quả không đồng nhất như ở mức trung bình bệnh nhân:

- Ở 90°, PSNR của v2-F cao hơn LEARN trên 2/4 lát (L064, L094); LEARN cao hơn trên L058 (30.1898 so với 29.7364 dB) và L107 (32.7216 so với 31.9670 dB). SSIM `float64` theo cùng mẫu: v2-F cao hơn LEARN ở L064 và L094, thấp hơn ở L058 và L107.
- Ở 120°, PSNR của v2-F cao nhất trên 3/4 lát. Trên L058 lát 210, RegFormer (32.4133 dB) và LEARN (32.3793 dB) cao hơn v2-F (32.3693 dB) một chút.

Các hình chỉ minh hoạ bốn lát đại diện cho mức trung vị của v2-F. Chúng không đại diện cho các lát khó nhất hoặc dễ nhất, và không được dùng làm căn cứ cho bất kỳ nhận định nào về giá trị chẩn đoán.

## 5.9. Kết quả trên tập kiểm thử mở rộng ext40

Mục này báo cáo kết quả trên ext40: 40 bệnh nhân không thuộc 60 bệnh nhân của phân chia chính, 5,935 lát, 21 GE và 19 Siemens (mục 4.1). Danh sách bệnh nhân và các mục chính của giao thức thống kê (mục 4.3; chốt nội bộ trong `plan.md`, không đăng ký công khai) được chốt ngày 2026-12-07, trước khi bất kỳ mô hình nào được chạy trên nhóm này; các chi tiết cài đặt được chọn sau lượt chấm (mục 4.3). Mọi số trong mục đến từ một job chấm duy nhất, `hpc-uit:348780` (HPC-UIT, NVIDIA H200 MIG 2g.35gb), dùng đúng các checkpoint seed 42 của Bảng 5.1–5.2, không huấn luyện lại; SSIM được tính bằng `float64`. Mọi số trong mục này là của các checkpoint seed 42; kết quả seed 43 và 44 của SOLAR v2-F và LEARN được báo cáo riêng ở mục 5.10.

Trên tập kiểm thử 4 bệnh nhân (mục 5.1–5.8), các so sánh chỉ được báo cáo bằng số bệnh nhân thắng $w/4$, không kèm kiểm định, vì $p_{\min} = 0.125$. Kiểm định ý nghĩa thống kê của khóa luận nằm ở mục này. ext40 được báo cáo riêng và không gộp với 4 bệnh nhân cũ.

### 5.9.1. Kết quả của sáu phương pháp

**Bảng 5.11.** Kết quả trên ext40 ở LA-90° và LA-120°. Trung bình của 40 giá trị trung bình theo bệnh nhân ± độ lệch chuẩn mẫu (ddof = 1, $n = 40$), 5,935 lát. HPC-UIT, NVIDIA H200 MIG 2g.35gb, checkpoint seed 42 của Bảng 5.1–5.2, không huấn luyện lại. PSNR, SSIM (`float64`) và RMSE: `hpc-uit:348780`. Bảng không in đậm vì ở 120°, SSIM trung bình của SOLAR v2-F và RegFormer bằng nhau ở 4 chữ số thập phân.

| Góc | Phương pháp | PSNR (dB) ↑ | SSIM ↑ | RMSE ↓ |
|:---:|:---|:---:|:---:|:---:|
| 90° | FBP (Ram-Lak, giải tích) | 12.0940 ± 0.3433 | 0.5938 ± 0.1015 | 0.314214 ± 0.028033 |
| 90° | DuDoTrans | 22.4621 ± 0.8682 | 0.7148 ± 0.0226 | 0.089819 ± 0.009958 |
| 90° | LEARN (`LEARN_90_rerun`) | 32.9856 ± 1.7845 | 0.9231 ± 0.0147 | 0.022573 ± 0.004571 |
| 90° | RegFormer | 32.3731 ± 1.5450 | 0.8953 ± 0.0195 | 0.024270 ± 0.004092 |
| 90° | SOLAR v1 | 32.0473 ± 1.4583 | 0.8820 ± 0.0187 | 0.025050 ± 0.004034 |
| 90° | SOLAR v2-F | 33.6005 ± 1.8302 | 0.9311 ± 0.0181 | 0.021106 ± 0.004186 |
| 120° | FBP (Ram-Lak, giải tích) | 13.4246 ± 0.6755 | 0.6199 ± 0.0922 | 0.246207 ± 0.034519 |
| 120° | DuDoTrans | 25.3338 ± 0.6214 | 0.7523 ± 0.0224 | 0.060517 ± 0.004800 |
| 120° | LEARN | 36.6401 ± 1.6751 | 0.9550 ± 0.0087 | 0.014692 ± 0.002763 |
| 120° | RegFormer | 36.8799 ± 1.8434 | 0.9619 ± 0.0122 | 0.014421 ± 0.002936 |
| 120° | SOLAR v1 | 34.5125 ± 1.2725 | 0.9113 ± 0.0192 | 0.018814 ± 0.002702 |
| 120° | SOLAR v2-F | 37.5907 ± 1.8767 | 0.9619 ± 0.0091 | 0.013332 ± 0.002702 |

Nhận xét (mô tả; chỉ 4 so sánh ở mục 5.9.2–5.9.3 được kiểm định):

- Ở cả hai góc, SOLAR v2-F có PSNR trung bình cao nhất và RMSE trung bình thấp nhất trong sáu phương pháp. Ở 90°, thứ tự PSNR trung bình là v2-F > LEARN > RegFormer > SOLAR v1 > DuDoTrans > FBP, giống thứ tự trên tập kiểm thử 4 bệnh nhân (Bảng 5.1).
- Ở 120°, PSNR trung bình của RegFormer cao hơn LEARN trên ext40 (36.8799 so với 36.6401 dB), trong khi trên tập kiểm thử 4 bệnh nhân hai mô hình gần như bằng nhau (34.8671 so với 34.8805 dB, Bảng 5.2). SSIM trung bình của RegFormer và v2-F bằng nhau ở 4 chữ số (0.9619); mục 5.9.3 xét so sánh này theo bệnh nhân.
- SOLAR v1 ở 120° vẫn thấp hơn LEARN và RegFormer về PSNR (34.5125 so với 36.6401 và 36.8799 dB), như trên tập kiểm thử 4 bệnh nhân.
- Mức tuyệt đối của mọi phương pháp học sâu trên ext40 cao hơn trên tập kiểm thử 4 bệnh nhân, ví dụ PSNR của v2-F ở 90° là 33.6005 dB so với 31.5998 dB. Hai tập gồm những bệnh nhân khác nhau, với tỷ lệ hãng máy khác nhau (mục 4.1). Vì vậy khóa luận chỉ so sánh các phương pháp trong cùng một tập, không so sánh mức tuyệt đối giữa hai tập.

### 5.9.2. Các so sánh chính: PSNR (đăng ký trước)

**Bảng 5.12.** Hiệu số PSNR (dB) theo bệnh nhân, v2-F − baseline, trên ext40: 4 so sánh chính đăng ký trước. $n = 40$ bệnh nhân. Wilcoxon signed-rank bắt cặp, hai phía, phân phối null chính xác; Holm trên 4 so sánh. KTC 95 %: bootstrap theo bệnh nhân, $B = 10{,}000$, `default_rng(20261207)`. HPC-UIT, NVIDIA H200 MIG 2g.35gb, seed 42, `hpc-uit:348780`. Cột v2-F và baseline: trung bình ± độ lệch chuẩn (ddof = 1) qua 40 bệnh nhân.

| Góc | Baseline | v2-F (dB) | Baseline (dB) | $\Delta$PSNR (mean ± std) | Trung vị $\Delta$ | KTC 95 % | $W$ | $p$ thô | $p$ Holm | Thắng |
|:---:|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 90° | LEARN_90_rerun | 33.6005 ± 1.8302 | 32.9856 ± 1.7845 | +0.6149 ± 0.3864 | +0.5961 | [+0.5014, +0.7357] | 5 | $1.82\times10^{-11}$ | $1.82\times10^{-11}$ | 38/40 |
| 90° | RegFormer | 33.6005 ± 1.8302 | 32.3731 ± 1.5450 | +1.2274 ± 0.4459 | +1.2302 | [+1.0918, +1.3633] | 0 | $1.82\times10^{-12}$ | $7.28\times10^{-12}$ | 40/40 |
| 120° | LEARN | 37.5907 ± 1.8767 | 36.6401 ± 1.6751 | +0.9506 ± 0.4928 | +0.9404 | [+0.7987, +1.1006] | 1 | $3.64\times10^{-12}$ | $1.09\times10^{-11}$ | 39/40 |
| 120° | RegFormer | 37.5907 ± 1.8767 | 36.8799 ± 1.8434 | +0.7107 ± 0.3291 | +0.6968 | [+0.6092, +0.8121] | 2 | $5.46\times10^{-12}$ | $1.09\times10^{-11}$ | 39/40 |

Cả 4 so sánh chính bác bỏ giả thuyết không sau hiệu chỉnh Holm ($p$ Holm lớn nhất là $1.82\times10^{-11}$), và cả 4 khoảng tin cậy bootstrap đều nằm hoàn toàn trên 0. Biên nhỏ nhất là so với LEARN ở 90° (+0.6149 dB, KTC 95 % [+0.5014, +0.7357]). Các bệnh nhân mà v2-F có PSNR thấp hơn: 2 bệnh nhân so với LEARN ở 90° (đều là Siemens), 1 bệnh nhân so với LEARN ở 120° (Siemens) và 1 bệnh nhân so với RegFormer ở 120° (GE); không có bệnh nhân nào so với RegFormer ở 90° (Bảng 5.14). Trên tập kiểm thử 4 bệnh nhân, cùng 4 so sánh này đều là 4/4 (Bảng 5.3); ext40 cho cùng chiều.

Các giá trị $p$ này coi 40 bệnh nhân là mẫu ngẫu nhiên và coi checkpoint của mỗi mô hình là cố định. Chúng không chứa biến thiên giữa các lần huấn luyện: các kiểm định chỉ dùng lần huấn luyện seed 42 của mỗi mô hình, và mục 4.6 cho thấy hai lần huấn luyện LEARN 90° với cùng seed đã cho kết quả rất khác nhau. Vì vậy các kết luận trong mục này là kết luận về các checkpoint seed 42 đã đóng băng, không phải về mọi lần huấn luyện của cùng kiến trúc. Điều này quan trọng nhất ở 90° so với LEARN, nơi biên nhỏ nhất: với seed 43, LEARN có PSNR trung bình cao hơn v2-F trên ext40 (-0.2625 dB, v2-F thắng 9/40; `hpc-uit:355925`), còn với seed 44 biên của v2-F lớn hơn nhiều (+2.2648 dB, 40/40). Mục 5.10 trình bày đầy đủ kết quả ba seed.

### 5.9.3. Chỉ số phụ: SSIM và RMSE

**Bảng 5.13.** Hiệu số SSIM (`float64`) và RMSE theo bệnh nhân, v2-F − baseline, trên ext40. Cùng phép kiểm định và cùng KTC với Bảng 5.12; Holm áp dụng riêng cho từng chỉ số (mỗi họ 4 so sánh). Với RMSE, "thắng" là $\Delta\mathrm{RMSE} < 0$. HPC-UIT, NVIDIA H200 MIG 2g.35gb, seed 42, `hpc-uit:348780`.

| Chỉ số | Góc | Baseline | $\Delta$ (mean ± std) | Trung vị $\Delta$ | KTC 95 % | $W$ | $p$ thô | $p$ Holm | Thắng |
|:---|:---:|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| SSIM | 90° | LEARN_90_rerun | +0.00798 ± 0.01075 | +0.01518 | [+0.00464, +0.01123] | 168 | $7.98\times10^{-4}$ | $1.60\times10^{-3}$ | **23/40** |
| SSIM | 90° | RegFormer | +0.03581 ± 0.02772 | +0.05566 | [+0.02728, +0.04415] | 0 | $1.82\times10^{-12}$ | $7.28\times10^{-12}$ | 40/40 |
| SSIM | 120° | LEARN | +0.00689 ± 0.00517 | +0.00927 | [+0.00534, +0.00850] | 12 | $1.27\times10^{-10}$ | $3.82\times10^{-10}$ | 38/40 |
| SSIM | 120° | RegFormer | +0.00004 ± 0.00381 | -0.00095 | [-0.00089, +0.00136] | 270 | $6.03\times10^{-2}$ | $6.03\times10^{-2}$ | **15/40** |
| RMSE | 90° | LEARN_90_rerun | -0.001468 ± 0.001259 | -0.001344 | [-0.001892, -0.001129] | 7 | $3.46\times10^{-11}$ | $5.09\times10^{-11}$ | 38/40 |
| RMSE | 90° | RegFormer | -0.003165 ± 0.001071 | -0.003186 | [-0.003505, -0.002847] | 0 | $1.82\times10^{-12}$ | $7.28\times10^{-12}$ | 40/40 |
| RMSE | 120° | LEARN | -0.001360 ± 0.000855 | -0.001388 | [-0.001629, -0.001109] | 6 | $2.55\times10^{-11}$ | $5.09\times10^{-11}$ | 38/40 |
| RMSE | 120° | RegFormer | -0.001090 ± 0.000657 | -0.001029 | [-0.001304, -0.000900] | 3 | $9.09\times10^{-12}$ | $2.73\times10^{-11}$ | 38/40 |

Giá trị in đậm ở cột "Thắng" đánh dấu hai so sánh mà v2-F không thắng trên đa số rõ rệt các bệnh nhân, không phải giá trị tốt nhất.

- **RMSE cùng chiều với PSNR ở cả 4 so sánh:** v2-F có RMSE thấp hơn trên 38/40 đến 40/40 bệnh nhân, $p$ Holm $\le 5.09\times10^{-11}$.
- **SSIM cao hơn rõ ràng trong hai so sánh:** so với RegFormer ở 90° (+0.03581, 40/40) và so với LEARN ở 120° (+0.00689, KTC 95 % [+0.00534, +0.00850], 38/40).
- **SSIM so với LEARN ở 90°: có ý nghĩa nhưng không nhất quán.** Hiệu số trung bình là +0.00798 (KTC 95 % [+0.00464, +0.01123], $p$ Holm $= 1.60\times10^{-3}$), nhưng v2-F chỉ có SSIM cao hơn trên 23/40 bệnh nhân. Kiểm định bác bỏ giả thuyết không vì các bệnh nhân mà v2-F thắng có hiệu số lớn hơn (hạng cao hơn) các bệnh nhân mà v2-F thua, chứ không vì đa số rõ rệt bệnh nhân thắng. Mục 5.9.4 cho thấy hai nhóm này trùng với hai hãng máy. Hai sự kiện, $p$ nhỏ và 23/40, phải được đọc cùng nhau.
- **SSIM so với RegFormer ở 120°: không bác bỏ giả thuyết không.** Hiệu số trung bình +0.00004, trung vị -0.00095, KTC 95 % [-0.00089, +0.00136], $p$ Holm $= 6.03\times10^{-2}$; RegFormer có SSIM cao hơn trên 25/40 bệnh nhân. Đây là so sánh duy nhất trong 12 phép kiểm định (4 chính, 8 phụ) không bác bỏ giả thuyết không. Kết quả không có ý nghĩa này không chứng minh hai mô hình tương đương (khóa luận không làm kiểm định tương đương); nó chỉ cho thấy ext40 không ủng hộ lợi thế SSIM của v2-F so với RegFormer ở 120°. Trên tập kiểm thử 4 bệnh nhân, so sánh này là 4/4 với biên nhỏ (+0.0023 ± 0.0007, Bảng 5.4); kết quả 4/4 đó không lặp lại trên ext40.

Ở 120°, v2-F vì vậy đổi được PSNR và RMSE tốt hơn RegFormer (39/40 và 38/40) mà không có lợi thế SSIM. Ở 90°, lợi thế SSIM của v2-F so với LEARN phụ thuộc vào nhóm bệnh nhân.

### 5.9.4. Phân tích theo hãng máy (mô tả)

Phân tích này được đăng ký trước là phân tích mô tả: không có kiểm định nào theo từng hãng.

**Bảng 5.14.** Hiệu số theo bệnh nhân, v2-F − baseline, tách theo hãng máy trên ext40 (GE $n = 21$, Siemens $n = 19$). Trung bình ± độ lệch chuẩn (ddof = 1) trong từng nhóm và số bệnh nhân thắng. Mô tả, không kiểm định. HPC-UIT, NVIDIA H200 MIG 2g.35gb, seed 42, `hpc-uit:348780`.

| Chỉ số | Góc | Baseline | GE: $\Delta$ (mean ± std) | GE: thắng | Siemens: $\Delta$ (mean ± std) | Siemens: thắng |
|:---|:---:|:---|:---:|:---:|:---:|:---:|
| PSNR (dB) | 90° | LEARN_90_rerun | +0.7284 ± 0.2124 | 21/21 | +0.4894 ± 0.4917 | 17/19 |
| PSNR (dB) | 90° | RegFormer | +1.5482 ± 0.2376 | 21/21 | +0.8728 ± 0.3396 | 19/19 |
| PSNR (dB) | 120° | LEARN | +1.2034 ± 0.2917 | 21/21 | +0.6711 ± 0.5240 | 18/19 |
| PSNR (dB) | 120° | RegFormer | +0.7395 ± 0.3022 | 20/21 | +0.6789 ± 0.3622 | 19/19 |
| SSIM | 90° | LEARN_90_rerun | +0.01729 ± 0.00179 | 21/21 | -0.00231 ± 0.00583 | 2/19 |
| SSIM | 90° | RegFormer | +0.06138 ± 0.00299 | 21/21 | +0.00755 ± 0.00703 | 19/19 |
| SSIM | 120° | LEARN | +0.01050 ± 0.00097 | 21/21 | +0.00291 ± 0.00499 | 17/19 |
| SSIM | 120° | RegFormer | -0.00161 ± 0.00067 | 0/21 | +0.00185 ± 0.00492 | 15/19 |
| RMSE | 90° | LEARN_90_rerun | -0.001430 ± 0.000511 | 21/21 | -0.001509 ± 0.001773 | 17/19 |
| RMSE | 90° | RegFormer | -0.003576 ± 0.000411 | 21/21 | -0.002711 ± 0.001372 | 19/19 |
| RMSE | 120° | LEARN | -0.001473 ± 0.000409 | 21/21 | -0.001236 ± 0.001169 | 17/19 |
| RMSE | 120° | RegFormer | -0.000906 ± 0.000366 | 20/21 | -0.001293 ± 0.000839 | 18/19 |

- **PSNR và RMSE:** hiệu số trung bình nghiêng về v2-F ở cả hai hãng trong cả 4 so sánh. So với LEARN, biên PSNR trên GE lớn hơn trên Siemens (90°: +0.7284 so với +0.4894 dB; 120°: +1.2034 so với +0.6711 dB), và độ phân tán giữa bệnh nhân Siemens lớn hơn.
- **SSIM so với LEARN ở 90°:** v2-F có SSIM cao hơn trên cả 21 bệnh nhân GE (+0.01729 ± 0.00179) và thấp hơn trên 17/19 bệnh nhân Siemens (-0.00231 ± 0.00583). Toàn bộ hiệu số SSIM trung bình dương ở góc này đến từ nhóm GE. Kết quả này cùng chiều với tập kiểm thử 4 bệnh nhân, nơi bệnh nhân GE duy nhất (L094) là bệnh nhân có hiệu số SSIM lớn nhất (mục 5.3); vì tập đó chỉ có một bệnh nhân GE, đây chỉ là sự nhất quán, không phải kiểm chứng độc lập.
- **SSIM so với RegFormer ở 120°:** RegFormer có SSIM cao hơn trên cả 21 bệnh nhân GE (-0.00161 ± 0.00067 cho v2-F), còn v2-F cao hơn trên 15/19 bệnh nhân Siemens (+0.00185 ± 0.00492). Hai chiều ngược nhau này cho hiệu số trung bình gần 0 trên cả 40 bệnh nhân (mục 5.9.3).
- **Hai so sánh SSIM còn lại** (RegFormer 90°, LEARN 120°) nghiêng về v2-F ở cả hai hãng (21/21 và 19/19; 21/21 và 17/19).

**Giới hạn của phân tích theo hãng.** Hãng máy không phải biến duy nhất khác nhau giữa hai nhóm: nó trùng với khác biệt về máy chụp, giao thức chụp, cách tái tạo ảnh gốc và nhóm bệnh nhân. Mọi phương pháp, kể cả FBP, đều có mức tuyệt đối khác nhau giữa hai hãng; ví dụ SSIM của FBP ở 90° là 0.6867 ± 0.0121 trên GE và 0.4911 ± 0.0306 trên Siemens (`hpc-uit:348780`, `stats-ext40-12groups.csv`). Tập huấn luyện có số bệnh nhân hai hãng gần bằng nhau (28 GE, 27 Siemens; mục 4.1), nên khác biệt theo hãng không do một hãng vắng mặt trong dữ liệu huấn luyện. Khóa luận không có thí nghiệm giải thích vì sao hiệu số SSIM đổi chiều theo hãng. Một giả thuyết chưa kiểm chứng: ảnh chuẩn là ảnh tái tạo liều đầy đủ của từng hãng, với kết cấu nhiễu và độ sắc nét khác nhau; SSIM nhạy với các dao động biên độ nhỏ trên vùng mô đồng nhất (mục 5.3), nên mức độ mỗi mô hình giữ lại hay làm trơn kết cấu này có thể ảnh hưởng tới SSIM theo cách khác nhau ở mỗi hãng. Kiểm chứng giả thuyết này cần bản đồ SSIM theo vùng và phân tích phổ sai số theo từng hãng.

### 5.9.5. Tóm tắt kết quả ext40

- Trên 40 bệnh nhân chưa từng được dùng, với các checkpoint seed 42, cả 4 so sánh PSNR chính đăng ký trước có ý nghĩa sau Holm, với biên từ +0.6149 dB (LEARN, 90°) đến +1.2274 dB (RegFormer, 90°) và 38/40 đến 40/40 bệnh nhân thắng (`hpc-uit:348780`). RMSE cho cùng kết luận.
- SSIM cho kết quả hỗn hợp (`hpc-uit:348780`). v2-F cao hơn rõ ràng so với RegFormer ở 90° và so với LEARN ở 120°. So với LEARN ở 90°, hiệu số trung bình có ý nghĩa nhưng chỉ 23/40 bệnh nhân thắng, tách theo hãng máy. So với RegFormer ở 120°, không có khác biệt SSIM theo kiểm định đăng ký trước (v2-F cao hơn trên 15/40).
- Mọi kết quả trên ext40 trong mục này là của các checkpoint seed 42, trên dữ liệu mô phỏng in silico không nhiễu từ cùng bộ dữ liệu với tập huấn luyện. Các kiểm định không đo biến thiên giữa các lần huấn luyện, và ext40 không phải đánh giá trên dữ liệu ngoài. Biến thiên theo seed của v2-F, LEARN và RegFormer được báo cáo ở mục 5.10.

## 5.10. Kết quả với ba seed huấn luyện (42, 43, 44)

Mục này báo cáo SOLAR v2-F, LEARN và RegFormer với ba seed huấn luyện, trên cả hai tập kiểm thử, theo `plan.md` §B của run `20261207-extended-test` và đợt bổ sung B4 (mục 4.4). Mỗi seed cho một giá trị trên mỗi tập, là trung bình của các giá trị trung bình theo bệnh nhân; qua seed, khóa luận báo cáo trung bình ± độ lệch chuẩn mẫu (ddof = 1, $n = 3$ seed) (mục 4.3). Với ba seed, các kết quả chỉ được mô tả, không kiểm định giữa các seed. Hai tập được báo cáo riêng và không gộp. Seed 42 là các checkpoint của Bảng 5.1–5.14. Seed 43 và 44 được kiểm thử trong `hpc-uit:355925` (v2-F ở cả hai góc, LEARN 90°), `hpc-uit:407375` (LEARN 120°, RegFormer 90° seed 43) và `hpc-uit:409657` (RegFormer 90° seed 44, RegFormer 120°). Phần cứng: HPC-UIT, NVIDIA H200 MIG 2g.35gb.

Năm điểm cần biết khi đọc mục này (chi tiết ở mục 4.4):

- **DEV-1 đã được xử lý.** LEARN 120° seed 43 và 44 trong mục này là hai lượt chạy lại đúng 30 epoch (`hpc-uit:382534`, `hpc-uit:383161`). Hai lượt 50 epoch đầu (`hpc-uit:327043`, `hpc-uit:333081`) không được dùng trong bảng nào; mục 5.10.2 chỉ nhắc chúng như một phân tích độ nhạy.
- **Chạy tiếp sau khi treo.** v2-F 120° seed 43 được chạy tiếp một lần từ `last.ckpt` sau khi job đầu bị treo (`hpc-uit:320479` → `hpc-uit:349499`; log của `hpc-uit:320479` dừng giữa epoch 16, còn `hpc-uit:349499` chạy tiếp từ cuối epoch 15, mục 4.4).
- **Chạy tiếp sau lỗi hạn mức đĩa (DEV-2).** Ba lượt RegFormer (90° seed 44, 120° seed 43 và 44) được chạy tiếp một lần từ `last.ckpt` (`hpc-uit:384727` → `hpc-uit:408902`, `hpc-uit:389139` → `hpc-uit:408142`, `hpc-uit:389215` → `hpc-uit:406312`).
- **LEARN 90°** là cấu hình `LEARN_90_rerun` (mục 4.6) ở cả ba seed.
- **DuDoTrans và SOLAR v1 chỉ có seed 42**; mọi so sánh với hai mô hình này là kết quả của một seed.

### 5.10.1. Giá trị theo seed

**Bảng 5.15.** PSNR, SSIM (`float64`) và RMSE của SOLAR v2-F, LEARN và RegFormer theo seed, trên tập kiểm thử 4 bệnh nhân (757 lát) và trên ext40 (40 bệnh nhân, 5,935 lát). Mỗi ô seed là trung bình của các giá trị trung bình theo bệnh nhân của tập đó. Cột cuối: trung bình ± độ lệch chuẩn mẫu qua seed (ddof = 1, $n = 3$ seed), không phải độ lệch chuẩn giữa bệnh nhân. HPC-UIT, NVIDIA H200 MIG 2g.35gb. Seed 42: tập 4 bệnh nhân PSNR/RMSE `hpc-uit:262088` (v2-F ở cả hai góc, LEARN 90°), `hpc-uit:142523` (LEARN 120°, RegFormer 120°) và `hpc-uit:136448` (RegFormer 90°), SSIM `hpc-uit:276245`; ext40 `hpc-uit:348780`. Seed 43 và 44: `hpc-uit:355925` (v2-F ở cả hai góc, LEARN 90°), `hpc-uit:407375` (LEARN 120°, 30 epoch; RegFormer 90° seed 43), `hpc-uit:409657` (RegFormer 90° seed 44, RegFormer 120°).

| Tập | Góc | Mô hình | Chỉ số | Seed 42 | Seed 43 | Seed 44 | Trung bình ± độ lệch chuẩn (3 seed) |
|:---|:---:|:---|:---|:---:|:---:|:---:|:---:|
| 4 bệnh nhân | 90° | SOLAR v2-F | PSNR (dB) | 31.5998 | 31.2402 | 31.6705 | 31.5035 ± 0.2308 |
| 4 bệnh nhân | 90° | SOLAR v2-F | SSIM | 0.9139 | 0.9038 | 0.9117 | 0.9098 ± 0.0053 |
| 4 bệnh nhân | 90° | SOLAR v2-F | RMSE | 0.026724 | 0.027848 | 0.026511 | 0.027028 ± 0.000718 |
| 4 bệnh nhân | 90° | LEARN (`LEARN_90_rerun`) | PSNR (dB) | 31.0464 | 31.3705 | 29.7661 | 30.7277 ± 0.8484 |
| 4 bệnh nhân | 90° | LEARN (`LEARN_90_rerun`) | SSIM | 0.9113 | 0.9163 | 0.8910 | 0.9062 ± 0.0134 |
| 4 bệnh nhân | 90° | LEARN (`LEARN_90_rerun`) | RMSE | 0.028325 | 0.027371 | 0.032699 | 0.029465 ± 0.002841 |
| 4 bệnh nhân | 90° | RegFormer | PSNR (dB) | 30.6476 | 31.1456 | 31.1526 | 30.9819 ± 0.2896 |
| 4 bệnh nhân | 90° | RegFormer | SSIM | 0.8958 | 0.9163 | 0.9141 | 0.9087 ± 0.0113 |
| 4 bệnh nhân | 90° | RegFormer | RMSE | 0.029510 | 0.028090 | 0.028029 | 0.028543 ± 0.000838 |
| 4 bệnh nhân | 120° | SOLAR v2-F | PSNR (dB) | 35.7114 | 35.6286 | 35.6177 | 35.6526 ± 0.0512 |
| 4 bệnh nhân | 120° | SOLAR v2-F | SSIM | 0.9529 | 0.9528 | 0.9533 | 0.9530 ± 0.0003 |
| 4 bệnh nhân | 120° | SOLAR v2-F | RMSE | 0.016567 | 0.016738 | 0.016701 | 0.016668 ± 0.000090 |
| 4 bệnh nhân | 120° | LEARN | PSNR (dB) | 34.8805 | 34.9257 | 34.7942 | 34.8668 ± 0.0668 |
| 4 bệnh nhân | 120° | LEARN | SSIM | 0.9469 | 0.9495 | 0.9477 | 0.9480 ± 0.0013 |
| 4 bệnh nhân | 120° | LEARN | RMSE | 0.018088 | 0.018164 | 0.018285 | 0.018179 ± 0.000100 |
| 4 bệnh nhân | 120° | RegFormer | PSNR (dB) | 34.8671 | 34.9900 | 34.7911 | 34.8827 ± 0.1004 |
| 4 bệnh nhân | 120° | RegFormer | SSIM | 0.9506 | 0.9485 | 0.9521 | 0.9504 ± 0.0018 |
| 4 bệnh nhân | 120° | RegFormer | RMSE | 0.018234 | 0.017933 | 0.018435 | 0.018201 ± 0.000252 |
| ext40 | 90° | SOLAR v2-F | PSNR (dB) | 33.6005 | 33.1373 | 33.6073 | 33.4484 ± 0.2695 |
| ext40 | 90° | SOLAR v2-F | SSIM | 0.9311 | 0.9200 | 0.9265 | 0.9259 ± 0.0056 |
| ext40 | 90° | SOLAR v2-F | RMSE | 0.021106 | 0.022212 | 0.021039 | 0.021452 ± 0.000658 |
| ext40 | 90° | LEARN (`LEARN_90_rerun`) | PSNR (dB) | 32.9856 | 33.3997 | 31.3425 | 32.5760 ± 1.0881 |
| ext40 | 90° | LEARN (`LEARN_90_rerun`) | SSIM | 0.9231 | 0.9310 | 0.9013 | 0.9185 ± 0.0154 |
| ext40 | 90° | LEARN (`LEARN_90_rerun`) | RMSE | 0.022573 | 0.021569 | 0.027231 | 0.023791 ± 0.003021 |
| ext40 | 90° | RegFormer | PSNR (dB) | 32.3731 | 33.2372 | 33.2145 | 32.9416 ± 0.4925 |
| ext40 | 90° | RegFormer | SSIM | 0.8953 | 0.9329 | 0.9291 | 0.9191 ± 0.0207 |
| ext40 | 90° | RegFormer | RMSE | 0.024270 | 0.022054 | 0.022117 | 0.022814 ± 0.001262 |
| ext40 | 120° | SOLAR v2-F | PSNR (dB) | 37.5907 | 37.6154 | 37.7845 | 37.6635 ± 0.1055 |
| ext40 | 120° | SOLAR v2-F | SSIM | 0.9619 | 0.9602 | 0.9625 | 0.9615 ± 0.0012 |
| ext40 | 120° | SOLAR v2-F | RMSE | 0.013332 | 0.013237 | 0.012981 | 0.013183 ± 0.000181 |
| ext40 | 120° | LEARN | PSNR (dB) | 36.6401 | 36.8013 | 36.3322 | 36.5912 ± 0.2383 |
| ext40 | 120° | LEARN | SSIM | 0.9550 | 0.9605 | 0.9581 | 0.9579 ± 0.0027 |
| ext40 | 120° | LEARN | RMSE | 0.014692 | 0.014556 | 0.015230 | 0.014826 ± 0.000356 |
| ext40 | 120° | RegFormer | PSNR (dB) | 36.8799 | 36.9911 | 36.8080 | 36.8930 ± 0.0923 |
| ext40 | 120° | RegFormer | SSIM | 0.9619 | 0.9581 | 0.9633 | 0.9611 ± 0.0027 |
| ext40 | 120° | RegFormer | RMSE | 0.014421 | 0.014258 | 0.014609 | 0.014430 ± 0.000176 |

Nhận xét (mô tả):

- **Độ lệch chuẩn qua seed (mô tả).** Độ lệch chuẩn qua seed của v2-F nhỏ hơn của LEARN trong cả 12 so sánh (3 chỉ số × 2 góc × 2 tập) và nhỏ hơn của RegFormer trong 10/12 so sánh; hai ngoại lệ là PSNR và RMSE ở 120° trên ext40 (PSNR: 0.1055 so với 0.0923 dB; RMSE: 0.000181 so với 0.000176). Các so sánh này không độc lập: cùng ba checkpoint của mỗi mô hình được chấm trên hai tập, và ba chỉ số tương quan mạnh với nhau. Với PSNR trên ext40, độ lệch chuẩn của v2-F, LEARN và RegFormer là 0.2695, 1.0881 và 0.4925 dB ở 90°, 0.1055, 0.2383 và 0.0923 dB ở 120°. Với $n = 3$ seed, các độ lệch chuẩn này là ước lượng thô và chỉ cho biết chiều của khác biệt; chúng không cho phép kết luận rằng v2-F ổn định hơn khi huấn luyện.
- **LEARN 90° seed 44 là lượt LEARN yếu nhất:** `val_psnr` trên L110 là 32.5138 dB (seed 42) và 32.3716 dB (seed 43), so với 30.8320 dB (seed 44) (`hpc-uit:225093`, `hpc-uit:314176`, `hpc-uit:315761`); PSNR của lượt seed 44 là 31.3425 dB trên ext40 và 29.7661 dB trên tập 4 bệnh nhân. Độ lệch chuẩn lớn của LEARN 90° chủ yếu do lượt này.
- **RegFormer 90° seed 42 là lượt RegFormer yếu nhất ở góc này**, trên cả hai tập: 32.3731 dB trên ext40 so với 33.2372 và 33.2145 dB (seed 43, 44), 30.6476 dB trên tập 4 bệnh nhân so với 31.1456 và 31.1526 dB. Vì Bảng 5.1–5.14 dùng seed 42, biên của v2-F so với RegFormer ở 90° trong các bảng đó (ví dụ +1.2274 dB trên ext40, mục 5.9.2) là biên lớn nhất trong ba seed (mục 5.10.2).
- **Ở 90°, seed 43 là seed thấp nhất của v2-F và cao nhất của LEARN** về PSNR, trên cả hai tập (v2-F: 31.2402 và 33.1373 dB; LEARN: 31.3705 và 33.3997 dB). Trên L110, LEARN cũng cao hơn v2-F ở seed 43: `val_psnr` của v2-F seed 43 là 32.2520 dB (theo tên checkpoint `epoch=29-val_psnr=32.2520`, in trong log `hpc-uit:355925`; checkpoint của lượt huấn luyện `hpc-uit:313400`), của LEARN seed 43 là 32.3716 dB (`hpc-uit:314176`).

### 5.10.2. Hiệu số v2-F − baseline theo seed

**Bảng 5.16.** Hiệu số v2-F − LEARN (a) và v2-F − RegFormer (b) theo seed (hiệu của hai giá trị cùng seed, cùng tập ở Bảng 5.15), trong ngoặc là số bệnh nhân mà v2-F tốt hơn ở seed đó; với RMSE, "tốt hơn" là $\Delta\mathrm{RMSE} < 0$. Cột "Trung bình ± độ lệch chuẩn": qua 3 seed (ddof = 1). Cột cuối: số seed có hiệu số nghiêng về v2-F. Mô tả, không kiểm định. Nguồn như Bảng 5.15.

*(a) So với LEARN*

| Tập | Góc | Chỉ số | Seed 42 | Seed 43 | Seed 44 | Trung bình ± độ lệch chuẩn (3 seed) | Số seed v2-F tốt hơn |
|:---|:---:|:---|:---:|:---:|:---:|:---:|:---:|
| 4 bệnh nhân | 90° | PSNR (dB) | +0.5534 (4/4) | -0.1303 (1/4) | +1.9044 (4/4) | +0.7758 ± 1.0354 | 2/3 |
| 4 bệnh nhân | 90° | SSIM | +0.00267 (2/4) | -0.01246 (0/4) | +0.02069 (4/4) | +0.00363 ± 0.01659 | 2/3 |
| 4 bệnh nhân | 90° | RMSE | -0.001601 (4/4) | +0.000478 (0/4) | -0.006187 (4/4) | -0.002437 ± 0.003410 | 2/3 |
| 4 bệnh nhân | 120° | PSNR (dB) | +0.8309 (4/4) | +0.7028 (4/4) | +0.8235 (4/4) | +0.7858 ± 0.0719 | 3/3 |
| 4 bệnh nhân | 120° | SSIM | +0.00604 (4/4) | +0.00334 (4/4) | +0.00564 (4/4) | +0.00500 ± 0.00146 | 3/3 |
| 4 bệnh nhân | 120° | RMSE | -0.001521 (4/4) | -0.001426 (4/4) | -0.001585 (4/4) | -0.001510 ± 0.000080 | 3/3 |
| ext40 | 90° | PSNR (dB) | +0.6149 (38/40) | -0.2625 (9/40) | +2.2648 (40/40) | +0.8724 ± 1.2832 | 2/3 |
| ext40 | 90° | SSIM | +0.00798 (23/40) | -0.01097 (1/40) | +0.02525 (40/40) | +0.00742 ± 0.01812 | 2/3 |
| ext40 | 90° | RMSE | -0.001468 (38/40) | +0.000643 (8/40) | -0.006191 (40/40) | -0.002339 ± 0.003499 | 2/3 |
| ext40 | 120° | PSNR (dB) | +0.9506 (39/40) | +0.8141 (40/40) | +1.4523 (40/40) | +1.0723 ± 0.3361 | 3/3 |
| ext40 | 120° | SSIM | +0.00689 (38/40) | -0.00028 (19/40) | +0.00436 (38/40) | +0.00365 ± 0.00364 | 2/3 |
| ext40 | 120° | RMSE | -0.001360 (38/40) | -0.001320 (40/40) | -0.002249 (40/40) | -0.001643 ± 0.000525 | 3/3 |

*(b) So với RegFormer*

| Tập | Góc | Chỉ số | Seed 42 | Seed 43 | Seed 44 | Trung bình ± độ lệch chuẩn (3 seed) | Số seed v2-F tốt hơn |
|:---|:---:|:---|:---:|:---:|:---:|:---:|:---:|
| 4 bệnh nhân | 90° | PSNR (dB) | +0.9522 (4/4) | +0.0946 (3/4) | +0.5179 (4/4) | +0.5216 ± 0.4288 | 3/3 |
| 4 bệnh nhân | 90° | SSIM | +0.01818 (4/4) | -0.01246 (0/4) | -0.00232 (0/4) | +0.00113 ± 0.01561 | 1/3 |
| 4 bệnh nhân | 90° | RMSE | -0.002786 (4/4) | -0.000242 (4/4) | -0.001518 (4/4) | -0.001515 ± 0.001272 | 3/3 |
| 4 bệnh nhân | 120° | PSNR (dB) | +0.8443 (4/4) | +0.6385 (4/4) | +0.8266 (4/4) | +0.7698 ± 0.1140 | 3/3 |
| 4 bệnh nhân | 120° | SSIM | +0.00227 (4/4) | +0.00430 (4/4) | +0.00118 (3/4) | +0.00258 ± 0.00158 | 3/3 |
| 4 bệnh nhân | 120° | RMSE | -0.001667 (4/4) | -0.001196 (4/4) | -0.001735 (4/4) | -0.001532 ± 0.000294 | 3/3 |
| ext40 | 90° | PSNR (dB) | +1.2274 (40/40) | -0.0999 (16/40) | +0.3928 (37/40) | +0.5068 ± 0.6710 | 2/3 |
| ext40 | 90° | SSIM | +0.03581 (40/40) | -0.01291 (0/40) | -0.00257 (8/40) | +0.00678 ± 0.02567 | 1/3 |
| ext40 | 90° | RMSE | -0.003165 (40/40) | +0.000158 (16/40) | -0.001078 (37/40) | -0.001362 ± 0.001679 | 2/3 |
| ext40 | 120° | PSNR (dB) | +0.7107 (39/40) | +0.6243 (40/40) | +0.9765 (40/40) | +0.7705 ± 0.1836 | 3/3 |
| ext40 | 120° | SSIM | +0.00004 (15/40) | +0.00211 (30/40) | -0.00078 (19/40) | +0.00045 ± 0.00149 | 2/3 |
| ext40 | 120° | RMSE | -0.001090 (38/40) | -0.001021 (40/40) | -0.001628 (40/40) | -0.001246 ± 0.000332 | 3/3 |

- **Ở 90°, chiều của hiệu số phụ thuộc vào seed.** v2-F có PSNR trung bình cao hơn LEARN ở 2/3 seed trên cả hai tập. Ở seed 43, LEARN cao hơn: $-0.2625$ dB trên ext40 (v2-F tốt hơn trên 9/40 bệnh nhân) và $-0.1303$ dB trên tập 4 bệnh nhân (1/4); SSIM và RMSE cũng nghiêng về LEARN ở seed này (trên ext40, $\Delta\mathrm{SSIM} = -0.01097$, 1/40; $\Delta\mathrm{RMSE} = +0.000643$, 8/40). Ở seed 44, biên nghiêng về v2-F lớn (+2.2648 dB, 40/40 trên ext40), chủ yếu vì LEARN seed 44 là lượt LEARN yếu nhất (mục 5.10.1). Trung bình qua seed là +0.8724 ± 1.2832 dB trên ext40 và +0.7758 ± 1.0354 dB trên tập 4 bệnh nhân; độ lệch chuẩn qua seed lớn hơn trung bình. Kết quả có ý nghĩa ở mục 5.9.2 (+0.6149 dB, `hpc-uit:348780`) vì vậy là kết quả của cặp checkpoint seed 42; nó không có nghĩa là v2-F cho PSNR cao hơn LEARN ở 90° với mọi seed huấn luyện.
- **Ở 120°, so với LEARN, PSNR và RMSE nghiêng về v2-F ở cả ba seed trên cả hai tập.** Biên PSNR là +0.9506, +0.8141 và +1.4523 dB trên ext40 (39/40, 40/40 và 40/40 bệnh nhân) và +0.8309, +0.7028 và +0.8235 dB trên tập 4 bệnh nhân. SSIM nghiêng về v2-F ở 3/3 seed trên tập 4 bệnh nhân và ở seed 42 và 44 trên ext40; ở seed 43 trên ext40 hiệu số gần bằng 0 ($-0.00028$, v2-F tốt hơn trên 19/40).
- **Phân tích độ nhạy với hai lượt LEARN 120° 50 epoch (DEV-1).** Với hai lượt 50 epoch đầu (`hpc-uit:355925`; số lấy từ `stats-partB-seed-deltas.csv` của đợt trước B4), biên PSNR trên ext40 ở seed 43 và 44 là +0.5433 và +0.2110 dB, so với +0.8141 và +1.4523 dB với hai lượt 30 epoch. LEARN vì vậy được lợi từ 20 epoch huấn luyện thêm. v2-F không được huấn luyện quá 30 epoch, nên phân tích này không cho biết mô hình nào được lợi nhiều hơn khi tăng số epoch; nó chỉ cho thấy so sánh ở 120° nhạy với ngân sách huấn luyện của LEARN.
- **So với RegFormer, PSNR nghiêng về v2-F ở cả ba seed ở 120°, nhưng ở 90° thì không.** Ở 120°, biên PSNR là +0.7107, +0.6243 và +0.9765 dB trên ext40 (39/40, 40/40, 40/40) và dương ở 3/3 seed trên tập 4 bệnh nhân. Ở 90°, trên ext40, RegFormer seed 43 cao hơn v2-F seed 43 ($-0.0999$ dB, v2-F tốt hơn trên 16/40), và biên ở seed 44 nhỏ hơn nhiều so với seed 42 (+0.3928 so với +1.2274 dB); trên tập 4 bệnh nhân, biên dương ở 3/3 seed nhưng chỉ +0.0946 dB (3/4) ở seed 43. Biên lớn ở seed 42 chủ yếu do RegFormer 90° seed 42 là lượt RegFormer yếu nhất (mục 5.10.1).
- **SSIM so với RegFormer.** Ở 90°, SSIM chỉ nghiêng về v2-F ở seed 42 (ext40: +0.03581, 40/40); ở seed 43 và 44, RegFormer có SSIM cao hơn trên ext40 ($-0.01291$, 0/40; $-0.00257$, 8/40) và trên tập 4 bệnh nhân. Ở 120° trên ext40, hiệu số SSIM nhỏ và không nhất quán ở cả ba seed (+0.00004, 15/40; +0.00211, 30/40; $-0.00078$, 19/40).
- **SSIM so với LEARN ở 90° trên ext40** nghiêng về v2-F ở seed 42 (+0.00798, 23/40) và seed 44 (+0.02525, 40/40), và nghiêng về LEARN ở seed 43 ($-0.01097$, 1/40). Phân tích theo hãng máy ở mục 5.9.4 chỉ được làm cho seed 42.

### 5.10.3. Tóm tắt kết quả ba seed

- Ở 90°, hiệu số PSNR v2-F − LEARN đổi chiều theo seed trên cả hai tập: dương ở seed 42 và 44, âm ở seed 43 (`hpc-uit:348780`, `hpc-uit:262088`, `hpc-uit:355925`). Khóa luận không kết luận rằng v2-F cho PSNR cao hơn LEARN ở 90° bất kể seed huấn luyện.
- Ở 90°, so với RegFormer, hiệu số PSNR trên ext40 cũng đổi chiều theo seed: dương ở seed 42 và 44, âm ở seed 43 (`hpc-uit:348780`, `hpc-uit:407375`, `hpc-uit:409657`). Biên +1.2274 dB của seed 42 là biên lớn nhất trong ba seed.
- Ở 120°, PSNR và RMSE nghiêng về v2-F ở cả ba seed trên cả hai tập, so với cả LEARN (30 epoch ở mọi seed sau khi xử lý DEV-1) và RegFormer. Trung bình qua seed của biên PSNR trên ext40 là +1.0723 ± 0.3361 dB so với LEARN và +0.7705 ± 0.1836 dB so với RegFormer. SSIM ở góc này so với RegFormer trên ext40 nhỏ và không nhất quán ở cả ba seed ($|\Delta| \le 0.00211$).
- Với ba seed, độ lệch chuẩn qua seed của v2-F nhỏ hơn của LEARN trong 12/12 so sánh chỉ số × góc × tập và nhỏ hơn của RegFormer trong 10/12. Các so sánh này không độc lập (cùng các checkpoint chấm trên hai tập, ba chỉ số tương quan), và độ lệch chuẩn của LEARN ở 90° chủ yếu do lượt seed 44. Khác biệt này chỉ mang tính mô tả và không cho phép kết luận rằng v2-F ổn định hơn khi huấn luyện.
- Ba seed chỉ đủ để mô tả. DuDoTrans và SOLAR v1 chỉ có seed 42.

### 5.10.4. Phân tích thăm dò hậu nghiệm: Wilcoxon trên giá trị trung bình qua seed (không đăng ký trước)

Phân tích này được yêu cầu sau khi các lượt chạy đã kết thúc và không thuộc giao thức đăng ký trước (mục 4.3). Với mỗi bệnh nhân ext40, giá trị của một mô hình là trung bình của ba giá trị trung bình theo bệnh nhân ở seed 42, 43 và 44; sau đó v2-F được so với LEARN và với RegFormer bằng phép Wilcoxon bắt cặp hai phía, $n = 40$, ở từng góc.

**Bảng 5.17.** Phân tích thăm dò hậu nghiệm, không đăng ký trước: hiệu số v2-F − LEARN và v2-F − RegFormer trên ext40 sau khi lấy trung bình qua ba seed cho từng bệnh nhân ($n = 40$). Wilcoxon signed-rank bắt cặp, hai phía, phân phối null chính xác (`scipy.stats.wilcoxon`, `method="exact"`) ở cả 12 dòng (không có hiệu số bằng 0 hay hai $\lvert\Delta_p\rvert$ trùng nhau); Holm trên 2 góc cho từng chỉ số và từng baseline, chỉ để tham khảo. KTC 95 %: bootstrap theo bệnh nhân, cùng thủ tục và cùng ma trận chỉ số như mục 5.9 (`numpy.random.default_rng(20261207)`, $B = 10{,}000$). HPC-UIT, NVIDIA H200 MIG 2g.35gb; `hpc-uit:348780` (seed 42), `hpc-uit:355925` (v2-F và LEARN 90°, seed 43, 44), `hpc-uit:407375` và `hpc-uit:409657` (LEARN 120° 30 epoch và RegFormer, seed 43, 44). Nguồn: `multiseed-exploratory-seedavg-wilcoxon.csv` (run `20261215-cvc2027-paper`).

| So với | Chỉ số | Góc | $\Delta$ (mean ± std) | KTC 95 % | $W$ | $p$ thô | $p$ Holm (2 góc) | Thắng |
|:---|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| LEARN | PSNR (dB) | 90° | +0.8724 ± 0.2983 | [+0.7830, +0.9644] | 0 | $1.82\times10^{-12}$ | $3.64\times10^{-12}$ | 40/40 |
| LEARN | PSNR (dB) | 120° | +1.0723 ± 0.3527 | [+0.9657, +1.1832] | 0 | $1.82\times10^{-12}$ | $3.64\times10^{-12}$ | 40/40 |
| LEARN | SSIM | 90° | +0.00742 ± 0.00650 | [+0.00543, +0.00941] | 55 | $1.04\times10^{-7}$ | $1.04\times10^{-7}$ | 33/40 |
| LEARN | SSIM | 120° | +0.00365 ± 0.00220 | [+0.00308, +0.00440] | 0 | $1.82\times10^{-12}$ | $3.64\times10^{-12}$ | 40/40 |
| LEARN | RMSE | 90° | -0.002339 ± 0.001004 | [-0.002665, -0.002063] | 0 | $1.82\times10^{-12}$ | $3.64\times10^{-12}$ | 40/40 |
| LEARN | RMSE | 120° | -0.001643 ± 0.000589 | [-0.001837, -0.001476] | 0 | $1.82\times10^{-12}$ | $3.64\times10^{-12}$ | 40/40 |
| RegFormer | PSNR (dB) | 90° | +0.5068 ± 0.2379 | [+0.4412, +0.5849] | 0 | $1.82\times10^{-12}$ | $3.64\times10^{-12}$ | 40/40 |
| RegFormer | PSNR (dB) | 120° | +0.7705 ± 0.2101 | [+0.7090, +0.8388] | 0 | $1.82\times10^{-12}$ | $3.64\times10^{-12}$ | 40/40 |
| RegFormer | SSIM | 90° | +0.00678 ± 0.00922 | [+0.00391, +0.00955] | 166 | $7.14\times10^{-4}$ | $1.43\times10^{-3}$ | 23/40 |
| RegFormer | SSIM | 120° | +0.00045 ± 0.00385 | [-0.00058, +0.00174] | 407 | 0.973 | 0.973 | 19/40 |
| RegFormer | RMSE | 90° | -0.001362 ± 0.000846 | [-0.001650, -0.001143] | 0 | $1.82\times10^{-12}$ | $3.64\times10^{-12}$ | 40/40 |
| RegFormer | RMSE | 120° | -0.001246 ± 0.000550 | [-0.001428, -0.001093] | 0 | $1.82\times10^{-12}$ | $3.64\times10^{-12}$ | 40/40 |

Phép thử này coi bệnh nhân là đơn vị và lấy trung bình bỏ đi biến thiên giữa các seed. Nó không kiểm định việc hiệu số có ổn định qua các seed hay không: ba seed là quá ít cho việc đó, và Bảng 5.16 cho thấy ở 90° chiều của hiệu số PSNR đổi ở seed 43, so với cả LEARN và RegFormer. Ở 120°, SSIM so với RegFormer không khác biệt ($p = 0.973$, v2-F tốt hơn trên 19/40). Kết quả cùng chiều với kiểm định đăng ký trước ở mục 5.9, nhưng nó không phải một kiểm định xác nhận, và khóa luận không dùng nó làm căn cứ cho kết luận nào.

## 5.11. Thảo luận

### 5.11.1. Kết quả ủng hộ điều gì

- **Trên tập kiểm thử đóng băng 4 bệnh nhân, với các checkpoint seed 42, SOLAR v2-F có PSNR và RMSE tốt hơn từng baseline trên 4/4 bệnh nhân ở cả hai góc.** So với baseline gần nhất, biên PSNR là +0.5534 ± 0.1540 dB (LEARN, 90°; `hpc-uit:262088`) và +0.8309 ± 0.5029 dB (LEARN, 120°; +0.8443 ± 0.2205 dB so với RegFormer; `hpc-uit:262088`, `hpc-uit:142523`). Ở 90°, biên so với LEARN không lặp lại ở seed 43 (mục 5.10); biên so với RegFormer vẫn dương ở seed 43 trên tập này nhưng chỉ +0.0946 dB (3/4).
- **Ở 120°, SSIM của v2-F cũng cao hơn trên 4/4 bệnh nhân** trước mọi baseline (seed 42), với biên nhỏ so với RegFormer (+0.0023 ± 0.0007) và LEARN (+0.0060 ± 0.0057) (`hpc-uit:276245`). Trên ext40 (`hpc-uit:348780`), phần so với LEARN được giữ (38/40, có ý nghĩa sau Holm), còn phần so với RegFormer thì không (xem mục 5.11.2).
- **Ở 90°, có đánh đổi PSNR–SSIM so với LEARN (seed 42):** 4/4 về PSNR và RMSE, nhưng SSIM chỉ 2/4, với L064 gần như hoà (+0.0002) và giá trị trung bình do L094 quyết định.
- **Trên ext40 (40 bệnh nhân chưa từng được dùng, danh sách và các mục chính của giao thức chốt trước khi chấm), các biên PSNR của cặp checkpoint seed 42 có ý nghĩa thống kê ở cấp bệnh nhân.** Cả 4 so sánh chính bác bỏ giả thuyết không sau Holm: +0.6149 dB so với LEARN ở 90° (38/40), +1.2274 dB so với RegFormer ở 90° (40/40), +0.9506 dB so với LEARN ở 120° (39/40) và +0.7107 dB so với RegFormer ở 120° (39/40), $p$ Holm $\le 1.82\times10^{-11}$ (`hpc-uit:348780`), cho một cặp checkpoint seed 42 và không gồm biến thiên giữa các lần huấn luyện. RMSE cùng chiều trong cả 4 so sánh. ext40 không bị chọn lọc theo các hiệu số trên 4 bệnh nhân test đã dùng để định hướng thiết kế v2 (mục 4.7), nhưng vẫn cùng nguồn dữ liệu và cùng hai hãng máy với tập huấn luyện.
- **Trên ext40, đánh đổi ở 90° so với LEARN được xác nhận ở cấp bệnh nhân cho seed 42:** PSNR 38/40 nhưng SSIM 23/40, với SSIM cao hơn trên 21/21 bệnh nhân GE và thấp hơn trên 17/19 bệnh nhân Siemens (`hpc-uit:348780`; mục 5.9.3–5.9.4).
- **Ở 120°, PSNR và RMSE của v2-F cao hơn LEARN và RegFormer ở cả ba seed trên cả hai tập.** Biên PSNR trên ext40 theo seed 42, 43, 44 là +0.9506, +0.8141, +1.4523 dB so với LEARN và +0.7107, +0.6243, +0.9765 dB so với RegFormer, với 39/40 đến 40/40 bệnh nhân thắng ở mỗi seed (`hpc-uit:348780`, `hpc-uit:407375`, `hpc-uit:409657`, `hpc-uit:355925`). Mọi mô hình ở góc này đều được huấn luyện đúng 30 epoch sau khi DEV-1 được xử lý (mục 4.4). Đây là kết quả nhất quán nhất của nghiên cứu ba seed; SSIM ở góc này thì không nhất quán (mục 5.11.2).
- **Cấu hình được chọn bằng một quy tắc định trước trên validation**, và chỉ được kiểm thử một lần; biến thể không được chọn (v2-P) được báo cáo đầy đủ.
- **Trong v1 ở 90°, thay bước CG bằng một bước gradient (abl-b) làm giảm PSNR nhiều hơn mọi ablation khác** (abl-b: -1.7976 dB ở 90°, 0/4; `hpc-uit:141770`). abl-b bỏ đồng thời bước dữ liệu proximal và cỡ bước theo tầng (mục 4.8). Ở 120° chỉ abl-b được chạy (-1.5024 dB, 0/4; `hpc-uit:143289`), nên không có thứ hạng ở góc này.

### 5.11.2. Kết quả không ủng hộ điều gì

- **Không có tuyên bố ý nghĩa thống kê trên tập kiểm thử 4 bệnh nhân.** $n = 4$ bệnh nhân cho $p_{\min} = 0.125$. Kết quả 4/4 cho thấy tính nhất quán về dấu qua bốn bệnh nhân này, không hơn. Kiểm định chỉ được thực hiện trên ext40, theo giao thức đăng ký trước (mục 4.3, mục 5.9).
- **ext40 không ủng hộ lợi thế SSIM của v2-F so với RegFormer ở 120°.** Hiệu số trung bình +0.00004, trung vị -0.00095, $p$ Holm $= 6.03\times10^{-2}$ (`hpc-uit:348780`); RegFormer có SSIM cao hơn trên 25/40 bệnh nhân, trong đó có cả 21 bệnh nhân GE. Kết quả 4/4 trên tập kiểm thử 4 bệnh nhân (+0.0023 ± 0.0007) không lặp lại. Với seed 43 và 44, hiệu số SSIM trên ext40 cũng nhỏ và đổi dấu (+0.00211, 30/40; $-0.00078$, 19/40; `hpc-uit:409657`), và phân tích thăm dò trên trung bình ba seed cho $p = 0.973$ (mục 5.10.4). Không bác bỏ giả thuyết không cũng không có nghĩa là hai mô hình tương đương.
- **ext40 không ủng hộ một lợi thế SSIM nhất quán của v2-F so với LEARN ở 90°.** Với seed 42, hiệu số trung bình dương và có ý nghĩa, nhưng chỉ 23/40 bệnh nhân thắng, và chiều của hiệu số đi theo hãng máy (`hpc-uit:348780`). Với seed 43, SSIM của LEARN cao hơn trên 39/40 bệnh nhân ($-0.01097$; `hpc-uit:355925`).
- **Ở 120°, lợi thế SSIM của v2-F so với LEARN không giữ ở mọi seed trên ext40.** v2-F có SSIM cao hơn trên 38/40 bệnh nhân ext40 ở seed 42 và seed 44, nhưng ở seed 43 hiệu số gần bằng 0 ($-0.00028$, v2-F tốt hơn trên 19/40; `hpc-uit:407375`). Trên tập 4 bệnh nhân, SSIM nghiêng về v2-F ở 3/3 seed.
- **Ở 90°, kết quả không ủng hộ lợi thế SSIM của v2-F so với RegFormer độc lập với seed.** Lợi thế rõ ở seed 42 (ext40: +0.03581, 40/40) không lặp lại ở seed 43 và 44, khi RegFormer có SSIM cao hơn ($-0.01291$, 0/40; $-0.00257$, 8/40; `hpc-uit:407375`, `hpc-uit:409657`).
- **Kết quả không ủng hộ một lợi thế PSNR của v2-F so với LEARN ở 90° độc lập với seed huấn luyện.** v2-F có PSNR trung bình cao hơn ở seed 42 và 44, nhưng thấp hơn ở seed 43 trên cả hai tập (ext40: $-0.2625$ dB, v2-F tốt hơn trên 9/40 bệnh nhân; tập 4 bệnh nhân: $-0.1303$ dB, 1/4; `hpc-uit:355925`). Trung bình qua ba seed trên ext40 là +0.8724 ± 1.2832 dB, với độ lệch chuẩn lớn hơn trung bình (mục 5.10.2). Các kiểm định trên ext40 coi checkpoint là cố định và bệnh nhân là đơn vị ngẫu nhiên, nên không đo biến thiên này: biên +0.6149 dB có ý nghĩa ở mục 5.9.2 là biên của một cặp checkpoint seed 42. Điều tương tự đúng với RegFormer ở 90°: trên ext40, v2-F thấp hơn RegFormer ở seed 43 ($-0.0999$ dB, 16/40), và biên +1.2274 dB của seed 42 là biên lớn nhất trong ba seed chủ yếu vì RegFormer seed 42 là lượt yếu nhất của nó (mục 5.10). Lần chạy LEARN 90° đầu tiên phân kỳ, còn lần chạy lại với cùng seed thì không (mục 4.6), cũng cho thấy kết quả của một lần chạy có thể nhạy với các yếu tố không được kiểm soát.
- **Biến thiên theo seed chỉ được đo cho ba mô hình và với ba seed.** DuDoTrans và SOLAR v1 chỉ có seed 42, nên mọi so sánh với hai mô hình này là kết quả của một lần huấn luyện. Với $n = 3$ seed, độ lệch chuẩn qua seed là ước lượng thô, và không có kiểm định nào giữa các seed. Việc độ lệch chuẩn của v2-F nhỏ hơn của LEARN trong 12/12 và của RegFormer trong 10/12 so sánh chỉ số × góc × tập không cho phép kết luận rằng v2-F ổn định hơn khi huấn luyện: các so sánh không độc lập, và độ lệch chuẩn của LEARN ở 90° chủ yếu do lượt seed 44 (mục 5.10.1). Ba lượt RegFormer seed 43/44 được chạy tiếp sau lỗi hạn mức đĩa (DEV-2, mục 4.4).
- **ext40 không phải một đánh giá trên dữ liệu ngoài.** 40 bệnh nhân lấy từ cùng bộ dữ liệu, cùng hai hãng máy, cùng hình học mô phỏng và cùng tiền xử lý với tập huấn luyện. ext40 cho biết kết quả trên những bệnh nhân khác của cùng nguồn dữ liệu, không cho biết kết quả trên máy chụp, cơ sở hay giải phẫu khác.
- **Không quy được mức cải thiện v1 → v2-F cho một thành phần.** v2 là một gói thay đổi, và ablation chỉ được chạy trên v1.
- **Nhánh sinogram Bi-Mamba theo góc không được ủng hộ như một nguồn cải thiện lớn.** Trong v1, bỏ hẳn nhánh này chỉ làm giảm -0.1339 dB (1/4). Khóa luận không có số liệu về đóng góp của nhánh này trong v2-F. Nhánh sinogram chỉ xử lý 64 góc chiếu đo được trong cung quét; nó không ngoại suy dữ liệu ra ngoài cung quét.
- **Không có kết luận về độ sâu $K = 14$.** v2-P chỉ có số liệu validation trên một bệnh nhân, và lần chạy ở 90° không ổn định với nguyên nhân chưa được tách riêng.
- **Không có kết luận về chất lượng chẩn đoán hay ứng dụng lâm sàng.** Nghiên cứu là mô phỏng in silico, không nhiễu, trên dữ liệu AAPM của 4 bệnh nhân kiểm thử và 40 bệnh nhân ext40. PSNR, SSIM và RMSE là các chỉ số so sánh với ảnh tham chiếu, không phải đánh giá của bác sĩ.

### 5.11.3. Tính công bằng của phép so sánh

Ba yếu tố cần được cân nhắc khi đọc các biên ở trên.

- **Ngân sách tính toán khác nhau.** v2-F dùng 81 lần gọi toán tử mỗi lượt so với 28 của LEARN và RegFormer, và thời gian huấn luyện mỗi epoch dài hơn. Phép so sánh giữ cố định số epoch (30 cho mọi mô hình và mọi seed, sau khi DEV-1 được xử lý, mục 4.4), không giữ cố định thời gian tính toán hay số lần gọi toán tử. Phân tích độ nhạy ở mục 5.10.2 cho thấy LEARN 120° được lợi khi huấn luyện thêm 20 epoch.
- **Baseline không được tinh chỉnh.** LEARN, RegFormer và DuDoTrans giữ cấu hình mặc định trong repo (Adam, tốc độ học $10^{-4}$, `CosineAnnealingLR` với `T_max = 5`, batch 1, 30 epoch). Ngược lại, SOLAR v2 được thiết kế sau một vòng phân tích nguyên nhân trên v1, và vòng phân tích đó có dùng các hiệu số của v1 so với baseline trên chính tập kiểm thử này (ví dụ khoảng cách của v1 so với LEARN và RegFormer ở 120°). Việc chọn giữa các ứng viên v2 chỉ dùng validation, và v2-F chỉ được kiểm thử một lần, nhưng tập kiểm thử không hoàn toàn độc lập với quá trình thiết kế v2. Người đọc nên coi biên của v2-F so với baseline là có thể lạc quan hơn so với một tập kiểm thử chưa từng được nhìn thấy.<!-- nguồn: solar-v2-proposal.md §1 mục 1 dẫn hpc-uit:142523 (test) làm động lực thiết kế --> Tập ext40 được chọn sau khi v2-F đã đóng băng, nên nó không bị chọn lọc theo các hiệu số test đã dùng để định hướng thiết kế v2 (mục 4.7); nó vẫn cùng nguồn dữ liệu và cùng hai hãng máy với tập huấn luyện. Trên ext40, với các checkpoint seed 42, biên PSNR của v2-F so với LEARN và RegFormer vẫn dương ở cả hai góc (+0.6149 đến +1.2274 dB, `hpc-uit:348780`, mục 5.9.2). Hai yếu tố còn lại, ngân sách tính toán khác nhau và baseline không được tinh chỉnh, áp dụng như nhau cho ext40 và cho các seed 43, 44 (mục 5.10).
- **Chỉ số SSIM đã được hiệu chỉnh sau khi có kết quả.** SSIM ban đầu được tính trên GPU với TF32 bật mặc định, làm SSIM bị ước lượng thấp trên mọi lát (đặc biệt trên L094, bệnh nhân có nhiều vùng mô đồng nhất). Toàn bộ SSIM kiểm thử được tính lại bằng `float64` trên cùng các checkpoint đóng băng (`hpc-uit:276245`); PSNR và RMSE không đổi (max |$\Delta$PSNR| = 0.000000 dB). Việc chọn cấu hình chỉ dùng PSNR nên không bị ảnh hưởng. Thay đổi kết luận duy nhất do hiệu chỉnh là abl-c chuyển từ 1/4 sang 0/4 về SSIM; các tỷ lệ thắng SSIM của v2-F trước baseline giữ nguyên.
