# Chương 4. Thiết lập thực nghiệm

Chương này mô tả dữ liệu (kể cả tập kiểm thử mở rộng 40 bệnh nhân), mô phỏng, độ đo và giao thức thống kê, ngân sách huấn luyện (kể cả nghiên cứu ba seed), phần cứng, các phương pháp so sánh, giao thức chọn cấu hình, thiết kế nghiên cứu bóc tách và giao thức đo độ trễ. Chương không chứa bảng kết quả; mọi kết quả nằm ở Chương 5. Toàn bộ thực nghiệm mới được chạy trên cụm HPC-UIT. Số liệu cũ từ cụm DGX-A100 (đã ngừng hoạt động, checkpoint đã mất) không được dùng ở bất kỳ đâu trong chương này.

## 4.1. Dữ liệu và phân chia

**Nguồn dữ liệu.** Mọi ảnh dùng trong khóa luận lấy từ bộ dữ liệu `LDCT-and-Projection-data` trên TCIA [@moen2021ldct]: chuỗi ảnh liều đầy đủ vùng bụng (độ dày lát 5 mm, khoảng cách giữa các lát 3 mm, theo header DICOM của cả 60/60 bệnh nhân, kiểm tra ngày 2026-12-07) của 60 bệnh nhân cho phân chia chính, tổng 9,108 lát cắt, và của 40 bệnh nhân khác cho tập kiểm thử mở rộng ext40 (mô tả dưới đây). Trong kho mã và trong khóa luận, bộ dữ liệu này được gọi tắt là "dữ liệu AAPM" (`SYSTEM_SPEC.md` §5 ghi "AAPM Mayo Clinic Low Dose CT (TCIA *LDCT-and-Projection-data*)"). Hai khóa trích dẫn về dữ liệu chỉ hai tài liệu khác nhau: [@moen2021ldct] mô tả bộ dữ liệu ảnh và hình chiếu mà khóa luận dùng, còn [@mccollough2017low] mô tả cuộc thi AAPM Low Dose CT Grand Challenge 2016. Khóa luận dẫn tài liệu sau chỉ khi nói tới bối cảnh của cuộc thi (mục 2.4.7) và không dựa vào giả định nào về quan hệ giữa dữ liệu của cuộc thi và bộ dữ liệu TCIA. Ảnh DICOM được đổi sang đơn vị Hounsfield (`RescaleSlope`, `RescaleIntercept`), rồi chuẩn hóa min–max **theo từng lát** về $[0,1]$ (`data/aapm/CTSlice_Provider_LA.py:235-242`). Ảnh chuẩn hóa này là ảnh chuẩn $x_{\rm gt}$, nên RMSE ở các chương sau tính theo đơn vị cường độ đã chuẩn hóa này, không theo HU.

**Phân chia theo bệnh nhân (đóng băng, người dùng phê duyệt ngày 2026-11-01).** Các tập không chung bệnh nhân (Bảng 4.1).

**Bảng 4.1.** Phân chia dữ liệu theo bệnh nhân, và tập kiểm thử mở rộng ext40 (không thuộc 60 bệnh nhân của phân chia chính).

| Tập | Bệnh nhân | Số lát |
| :--- | :--- | ---: |
| Huấn luyện | 55 bệnh nhân còn lại (L004–L179) | 8,218 |
| Validation | L110 | 133 |
| Test | L058 (210), L064 (209), L094 (136), L107 (202) | 757 |
| Test mở rộng (ext40) | 40 bệnh nhân khác, 21 GE và 19 Siemens (`patients-new-40.csv`) | 5,935 |

Mọi log huấn luyện đều in dòng kiểm tra `[SPLIT GUARD OK] AAPM stage='fit': {'train': 8218, 'val': 133}`. Tập validation chỉ được dùng để chọn checkpoint và chọn cấu hình v2 (mục 4.7). Tập test chỉ được dùng cho các lượt kiểm thử cuối cùng.

Kế hoạch ban đầu yêu cầu ít nhất 8 bệnh nhân test. Phân chia cuối cùng chỉ có 4 bệnh nhân test; người dùng chấp nhận sai khác này kèm hệ quả thống kê nêu ở mục 4.3. Để có một phép kiểm định ở cấp bệnh nhân, khóa luận bổ sung sau đó một tập kiểm thử thứ hai gồm 40 bệnh nhân, gọi là ext40, mô tả dưới đây. Tập test 4 bệnh nhân và các kết quả trên nó giữ nguyên.

**Tập kiểm thử mở rộng ext40.** Tập này được thêm vào sau khi cấu hình v2-F đã được đóng băng và kiểm thử trên 4 bệnh nhân test (mục 4.7). Nó không thay đổi phân chia 55/1/4 ở Bảng 4.1.

- *Quy tắc chọn bệnh nhân.* Lấy **mọi** bệnh nhân vùng bụng (mã `L…`) có chuỗi ảnh `Full Dose Images` trong bộ dữ liệu `LDCT-and-Projection-data` trên TCIA [@moen2021ldct] mà không thuộc 60 bệnh nhân đã dùng (huấn luyện, validation hay test). Theo chỉ mục `idc-index-data` 25.0.5 của IDC, bộ dữ liệu có 100 bệnh nhân mã `L…`; cả 60 bệnh nhân đã dùng đều có trong chỉ mục và khớp mã chuỗi ảnh. Quy tắc chỉ cho phép loại một ca vì lý do kỹ thuật (không giải mã được DICOM, trùng ảnh với bệnh nhân khác, hoặc thiếu chuỗi liều đầy đủ) và cấm loại ca sau khi đã thấy PSNR/SSIM. Không ca nào bị loại: ext40 gồm đúng 40 bệnh nhân còn lại.
- *Đóng băng trước khi đánh giá.* Danh sách 40 bệnh nhân và các mục chính của giao thức thống kê (mục 4.3) được chốt ngày 2026-12-07, trước khi bất kỳ mô hình nào được chạy trên nhóm này (`plan.md` §A của run `20261207-extended-test`). Đây là bản chốt nội bộ trong thư mục run, không phải một đăng ký công khai. Mã SHA-256 của ba tệp là: `plan.md` `66762f29b46daedb6a8ec75fe113fd646414aee27126b9ed99d0d3b31ae7b841`, `patients-new-40.csv` `ca267891d41edfb90a7bff73f1094535c5ae3f09d71171539c83bb00d0659907`, `patients-used-60.csv` `b8aa9f03bfcb75d504d989b02800054df253138cf9cb2a2349456b20bff934f8`. Các mã này được tính ngày 2026-12-11, không phải ngày 2026-12-07, nên chúng chỉ xác nhận rằng các tệp không thay đổi kể từ ngày 2026-12-11. Ngày 2026-12-07 dựa trên thời điểm sửa đổi (mtime) do hệ thống tệp ghi: 23:53:22, 23:24:50 và 23:20:51 (giờ +07) cho ba tệp theo thứ tự trên. Không mô hình nào được sửa sau khi xem kết quả.
- *Thành phần.* 40 bệnh nhân, 5,935 lát. 21 bệnh nhân được chụp trên máy GE (Discovery CT750 HD) và 19 bệnh nhân trên máy Siemens (18 SOMATOM Definition AS+, 1 Somatom Definition Flash). Để đối chiếu, 55 bệnh nhân huấn luyện gồm 28 GE và 27 Siemens, bệnh nhân validation L110 là Siemens, và trong 4 bệnh nhân test chỉ L094 là GE (`patients-used-60.csv`).
- *Kiểm tra toàn vẹn (không có thẻ job).* Hai kiểm tra không chạy qua Slurm nên không có job ID. (i) Kiểm tra thủ công trên máy cục bộ ngày 2026-12-07, ghi trong `handoff-antigravity.md` của run `20261207-extended-test` (không có log lưu trong kho mã): mọi tệp đều đọc được, không có ảnh trùng trong 40 ca hay với 60 ca cũ (so `SOPInstanceUID` và hash điểm ảnh), và theo header DICOM, độ dày lát 5 mm, khoảng cách giữa các lát khoảng 3 mm, hệ số đổi sang HU và kernel tái tạo giống 60 ca cũ. (ii) Trên cụm, lệnh `sha256sum -c` với manifest của 5,935 tệp đạt 5,935/5,935; lệnh được chạy trực tiếp, và kết quả được ghi trong biên bản của run (`progress-for-claude.md`, bước A1).
- *Tiền xử lý và hình học.* Cùng chuẩn hóa min–max theo lát, cùng hình học và mô phỏng ở Bảng 4.2, ở cả 90° và 120°, như tập test 4 bệnh nhân. Lát được sắp theo vị trí z trong header DICOM, vì tên tệp tải về từ IDC là mã ngẫu nhiên. Thứ tự này khác thứ tự lát trong bộ đệm cũ: khi L094 được đưa qua đường xử lý mới (cổng tương đương bên dưới), 133/136 lát đổi chỉ số và được ghép lại theo `SOPInstanceUID` (`hpc-uit:321130`). Độ đo được tính theo từng lát rồi lấy trung bình theo bệnh nhân, nên thứ tự lát không làm thay đổi giá trị báo cáo; tuy vậy chỉ số lát của ext40 không so trực tiếp được với chỉ số lát của tập test cũ. Bộ đệm sinogram/FBP của ext40 được sinh trong `hpc-uit:341565` (5,935 lát cho mỗi góc) và lưu tách khỏi bộ đệm của 60 bệnh nhân. Bước kiểm tra số lát dùng một cấu hình riêng cho ext40 (40 bệnh nhân, 5,935 lát, số lát của từng bệnh nhân); kiểm tra của phân chia chính không bị tắt.
- *Cổng tương đương.* Trước khi chấm, bệnh nhân test cũ L094 được đưa qua đúng đường xử lý mới vào một thư mục tạm và so với bộ đệm cũ (`hpc-uit:321130`). Kết quả: đủ 136/136 lát (ghép theo `SOPInstanceUID`), và ảnh chuẩn, sinogram, ảnh FBP trùng nhau hoàn toàn ở cả 90° và 120° (sai lệch tuyệt đối lớn nhất bằng 0). Ngưỡng chấp nhận, $10^{-5}$ lần giá trị lớn nhất của mảng, được đặt trước trong yêu cầu kỹ thuật (`handoff-antigravity.md`, bước A3) và không được in trong log. Cổng chỉ kiểm một bệnh nhân, chụp trên máy GE; không bệnh nhân Siemens nào được đưa qua cổng. L094 không nằm trong kết quả ext40.
- *Không huấn luyện lại.* Sáu phương pháp của bảng chính (FBP, DuDoTrans, LEARN với lượt chạy lại `LEARN_90_rerun` ở 90°, RegFormer, SOLAR v1, SOLAR v2-F) được chấm bằng đúng các checkpoint seed 42 của Bảng 5.1–5.2; đường dẫn checkpoint in trong log trùng với các job kiểm thử gốc. Cả 12 nhóm (6 phương pháp × 2 góc) được chấm trong một job, `hpc-uit:348780` (NVIDIA H200 MIG 2g.35gb), cho 71,220 dòng theo lát (12 × 5,935), không có giá trị NaN/Inf.
- *Báo cáo riêng.* Kết quả ext40 được trình bày riêng ở mục 5.9 và không bao giờ được gộp với 4 bệnh nhân test cũ.

ext40 lấy từ cùng bộ dữ liệu `LDCT-and-Projection-data` và cùng hai hãng máy với phân chia chính. Nó là một nhóm bệnh nhân chưa từng được dùng, không phải một bộ dữ liệu ngoài (mục 6.2, hạn chế 3).

## 4.2. Mô phỏng và hình học

Sinogram được mô phỏng bằng ODL [@adler2017odl] với lõi ASTRA [@vanaarle2016astra] theo hình học chùm quạt cố định (`geometry-decision.md`; `CTSlice_Provider_LA.py:252-282`, `models.py:680-719`), tóm tắt trong Bảng 4.2.

**Bảng 4.2.** Hình học và mô phỏng.

| Tham số | Giá trị |
| :--- | :--- |
| Hình học | chùm quạt, đầu thu phẳng |
| Khoảng cách nguồn – tâm quay $D_{SO}$ | 600 mm |
| Khoảng cách tâm quay – đầu thu $D_{OD}$ | 290 mm (nguồn – đầu thu 890 mm) |
| Đầu thu | 512 kênh trên $[-480,480]$ mm |
| Miền ảnh | $[-200,200]^2$ mm |
| Lưới mô phỏng sinogram | 512×512 |
| Lưới của mô hình và của phép đánh giá | 256×256 (điểm ảnh 1.5625 mm) |
| Số góc chiếu | 64, phân bố đều trên cung quét |
| Cung quét | LA-90°: $[-45^\circ,45^\circ]$; LA-120°: $[-60^\circ,60^\circ]$ |
| Nhiễu | không (`poisson_level = 0`, `gaussian_level = 0`) |
| FBP | Ram-Lak, cắt tần 0.9, nhân $\sqrt2$ (`odl.tomo.fbp_op`) |

Theo mục 3.1.3, LA-90° để trống 50 % miền Fourier (180°/360°) và LA-120° để trống khoảng 33.3 % (120°/360°), tính theo hình học song song.

Sinogram $y$ và ảnh FBP được tính một lần trên lưới 512×512, lưu vào bộ đệm (`hpc-uit:10432` cho 90°, `hpc-uit:42456` cho 120°), rồi ảnh chuẩn và ảnh FBP được đổi kích thước về 256×256. Toán tử $A$ bên trong các mô hình làm việc trên lưới 256×256, nên $y$ không trùng chính xác với $Ax_{\rm gt}$. Sai lệch tương đối trung bình là 0.00453 (90°) và 0.00421 (120°) trên 32 lát huấn luyện (`hpc-uit:221520`). Mọi phương pháp dùng cùng bộ đệm, cùng ảnh chuẩn và cùng ảnh FBP.

## 4.3. Độ đo và quy tắc tổng hợp

**Độ đo theo lát** (`metrics-decision.md`, `baselines/eval_utils.py`). Với mỗi lát test, PSNR, SSIM [@wang2004ssim] và RMSE được tính trên ảnh 256×256, mỗi lần một lát (batch 1):

- PSNR và SSIM dùng hàm của `torchmetrics` [@detlefsen2022torchmetrics] với `data_range = (gt.min(), gt.max())` của chính lát đó. Với dải động dạng cặp, `torchmetrics` kẹp ảnh dự đoán vào $[g_{\min},g_{\max}]$ trước khi tính:
$$
\mathrm{PSNR}=10\log_{10}\frac{(g_{\max}-g_{\min})^2}{\mathrm{MSE}\big(\mathrm{clip}(\hat x,g_{\min},g_{\max}),\,x_{\rm gt}\big)} .
$$
- SSIM dùng cửa sổ Gauss 11×11 mặc định và được tính bằng `float64` (mục 4.10).
- RMSE là căn bậc hai của MSE giữa ảnh dự đoán và ảnh chuẩn, theo đơn vị cường độ đã chuẩn hóa.

FBP được chấm theo đúng quy tắc trên, trên cùng ảnh chuẩn.

**Tổng hợp.** Giá trị của một bệnh nhân là trung bình trên các lát của bệnh nhân đó. Trên tập test, giá trị báo cáo là **trung bình của 4 giá trị trung bình theo bệnh nhân ± độ lệch chuẩn mẫu** (`ddof = 1`, $n=4$). Trên ext40, giá trị báo cáo là trung bình của 40 giá trị trung bình theo bệnh nhân ± độ lệch chuẩn mẫu (`ddof = 1`, $n=40$). Các script test in độ lệch chuẩn với `ddof = 0`; khóa luận không dùng các giá trị đó.

**So sánh bắt cặp.** Với hai phương pháp, chênh lệch theo bệnh nhân của một độ đo $Q$ là $\Delta_p=Q_p(\text{mô hình})-Q_p(\text{tham chiếu})$, báo cáo dưới dạng trung bình ± độ lệch chuẩn (`ddof = 1`) cùng số bệnh nhân thắng $w/4$ (tập test) hoặc $w/40$ (ext40). Một bệnh nhân được tính là thắng khi $\Delta\mathrm{PSNR}>0$, $\Delta\mathrm{SSIM}>0$ hoặc $\Delta\mathrm{RMSE}<0$. Chênh lệch rất nhỏ (ví dụ $|\Delta\mathrm{SSIM}|$ cỡ $10^{-4}$) được mô tả là "gần như hòa" chứ không phải là thắng.

**Không tuyên bố ý nghĩa thống kê trên tập test 4 bệnh nhân.** Với $n=4$ bệnh nhân, giá trị $p$ hai phía nhỏ nhất mà kiểm định dấu hoặc Wilcoxon bắt cặp chính xác có thể đạt là $p_{\min}=2/2^4=0.125>0.05$. Vì vậy mọi so sánh trên tập test 4 bệnh nhân chỉ mang tính mô tả (số bệnh nhân thắng $w/4$, không có giá trị $p$). Kiểm định ý nghĩa thống kê ở cấp bệnh nhân chỉ được thực hiện trên ext40, theo giao thức dưới đây. Kiểm định trên 757 lát (hay trên 5,935 lát của ext40) bị loại vì coi các lát tương quan của cùng một bệnh nhân là quan sát độc lập (giả lặp, pseudo-replication). Trên tập validation (một bệnh nhân, 133 lát), độ lệch chuẩn được báo cáo là độ phân tán theo lát trong một bệnh nhân, không phải độ biến thiên giữa bệnh nhân hay giữa các seed.

**Giao thức thống kê đăng ký trước cho ext40.** `plan.md` §A của run `20261207-extended-test`, chốt ngày 2026-12-07 cùng với danh sách bệnh nhân và trước khi có bất kỳ kết quả nào trên ext40 (mục 4.1), cố định các mục sau. Các mục này được áp dụng đúng như đã chốt.

1. **Đơn vị phân tích:** bệnh nhân ($Q_p$ là trung bình theo lát của bệnh nhân $p$), $n=40$.
2. **Chỉ số chính:** $\Delta\mathrm{PSNR}$ của SOLAR v2-F so với LEARN và so với RegFormer, ở 90° và 120°, tức 4 so sánh. Ở 90°, LEARN là lượt chạy lại `LEARN_90_rerun` (mục 4.6).
3. **Phép kiểm định:** Wilcoxon signed-rank bắt cặp, hai phía. Giá trị $p$ được hiệu chỉnh Holm trên 4 so sánh, mức ý nghĩa $\alpha=0.05$.
4. **Chỉ số phụ:** $\Delta\mathrm{SSIM}$ và $\Delta\mathrm{RMSE}$ trên cùng 4 cặp, cùng phép kiểm định, hiệu chỉnh Holm riêng cho từng chỉ số (mỗi họ 4 so sánh).
5. **Đại lượng báo cáo:** trung bình ± độ lệch chuẩn (`ddof = 1`); khoảng tin cậy 95 % bootstrap theo bệnh nhân; số bệnh nhân thắng $w/40$.
6. **Phân tích theo hãng máy** (GE, $n=21$; Siemens, $n=19$): chỉ mô tả, không kiểm định.
7. **Báo cáo riêng:** ext40 không gộp với 4 bệnh nhân test cũ.

**Chi tiết cài đặt chọn khi viết script phân tích.** `plan.md` §A không quy định các chi tiết dưới đây. Chúng được chọn khi viết script phân tích ngày 2026-12-11, sau lượt chấm `hpc-uit:348780`, và không có bản ghi nào có dấu thời gian trước lượt chấm cho chúng:

- phân phối null chính xác của phép Wilcoxon, và quy tắc loại hiệu số bằng 0 (trong cả 12 phép kiểm định không có hiệu số nào bằng 0 hay hai $\lvert\Delta_p\rvert$ nào trùng nhau, nên quy tắc này không được dùng tới);
- khoảng tin cậy bootstrap dạng bách phân vị của trung bình $\Delta_p$, với $B=10{,}000$ lần lấy mẫu lại 40 bệnh nhân có hoàn lại, bộ sinh `numpy.random.default_rng(20261207)`, và một ma trận chỉ số $10{,}000\times40$ dùng chung cho mọi so sánh;
- các đại lượng báo cáo thêm: trung vị của $\Delta_p$, thống kê $W=\min(W^{+},W^{-})$, và $p$ thô bên cạnh $p$ sau Holm.

Các so sánh khác trên ext40 (với SOLAR v1, DuDoTrans, FBP) không nằm trong giao thức, nên chỉ được báo cáo dạng mô tả, không kèm giá trị $p$. Hiệu chỉnh Holm chỉ áp dụng trong từng họ 4 so sánh (PSNR, SSIM, RMSE); không có hiệu chỉnh chung cho cả 12 phép kiểm định, nên kết quả SSIM và RMSE được đọc như chỉ số phụ. Phép Wilcoxon kiểm định vị trí với giả định phân phối của hiệu số đối xứng. Khi hiệu số tách thành hai cụm, ví dụ theo hãng máy, một giá trị $p$ nhỏ không có nghĩa là đa số bệnh nhân thắng; vì vậy $w/40$ luôn được báo cáo cùng giá trị $p$.

Mọi đại lượng được tính bằng một script tất định, `.lab/20261207-extended-test/experiments/stats_ext40_multiseed.py` (thư mục run của nhóm; script và các CSV kết quả của nó chưa được đưa vào kho mã), từ CSV theo lát của `hpc-uit:348780` (`reports/hpc-uit-ext40/ext40_all12_per_slice_results.csv`). Giá trị $p$ chính xác được đối chiếu với `scipy.stats.wilcoxon(method='exact')` (scipy 1.18.1) và khớp cả 12 phép kiểm định. Trong CSV này, PSNR và SSIM theo lát của các mô hình học sâu được lưu làm tròn 4 chữ số thập phân, RMSE 6 chữ số; chỉ FBP được lưu đủ độ chính xác. Chỉ số lát của FBP bắt đầu từ 0, của các mô hình học sâu từ 1; phân tích chỉ dùng trung bình theo bệnh nhân nên không ghép theo chỉ số lát. Sai số làm tròn của một lát tối đa là $5\times10^{-5}$ (dB hoặc đơn vị SSIM) và $5\times10^{-7}$ (RMSE); đây cũng là cận trên của sai số trung bình bệnh nhân. Trong trường hợp điển hình, sai số làm tròn của các lát có dấu khác nhau và bù trừ một phần khi lấy trung bình, nên sai số của trung bình bệnh nhân nhỏ hơn cận này và không ảnh hưởng tới các giá trị ở độ chính xác báo cáo. Tuy nhiên cận xấu nhất lớn hơn độ phân giải $10^{-5}$ của $\Delta\mathrm{SSIM}$ báo cáo, nên với các hiệu số SSIM rất nhỏ (cỡ $10^{-4}$ trở xuống), số bệnh nhân thắng có thể lệch một đơn vị trong trường hợp xấu nhất. Khi báo cáo ext40, khóa luận làm tròn PSNR và SSIM tới 4 chữ số thập phân, $\Delta\mathrm{SSIM}$ tới 5 chữ số, RMSE tới 6 chữ số, và giá trị $p$ tới 3 chữ số có nghĩa.

**Tổng hợp qua seed (mục 5.10).** Với SOLAR v2-F, LEARN và RegFormer, mỗi seed (42, 43, 44) cho một giá trị trên mỗi tập: trung bình của các giá trị trung bình theo bệnh nhân (4 bệnh nhân hoặc 40 bệnh nhân), tính như trên. Khóa luận báo cáo giá trị của từng seed và trung bình ± độ lệch chuẩn mẫu qua seed (`ddof = 1`, $n = 3$ seed). Hiệu số theo seed là hiệu của hai giá trị này ở cùng seed, kèm số bệnh nhân thắng ở seed đó. Với $n = 3$ seed, không có kiểm định nào giữa các seed; kết quả nhiều seed chỉ mang tính mô tả, và hai tập được báo cáo riêng. Một phép Wilcoxon trên giá trị trung bình qua seed của từng bệnh nhân ext40 được yêu cầu sau khi các lượt chạy đã kết thúc. Phép này là phân tích thăm dò hậu nghiệm (post-hoc), không thuộc giao thức đăng ký trước, và chỉ được báo cáo kèm nhãn đó (mục 5.10.4). CSV theo lát của các job kiểm thử seed 43/44 (`hpc-uit:355925`, `hpc-uit:407375`, `hpc-uit:409657`) được làm tròn giống CSV của ext40.

## 4.4. Ngân sách huấn luyện, phần cứng và phần mềm

**Ngân sách chung.** Mọi mô hình và mọi biến thể ablation, ở cả 90° và 120°, được huấn luyện $E=30$ epoch (epoch 0..29), batch 1, seed 42 (`pl.seed_everything(42, workers=True)`). Mọi bảng của Chương 5, trừ mục 5.10, dùng các lượt seed 42 này, mỗi cấu hình một lượt. Riêng SOLAR v2-F, LEARN và RegFormer được huấn luyện thêm với seed 43 và 44 (nghiên cứu ba seed, mô tả cuối mục này). Checkpoint được chọn theo `val_psnr` tốt nhất trên L110; `last.ckpt` chỉ dùng để chạy tiếp. Số epoch được chọn theo giới hạn 72 giờ mỗi job của cụm và hạn thời gian của khóa luận, và áp dụng như nhau cho mọi phương pháp (`training-budget.md`). Với 8,218 lát và batch 1, $E=30$ tương ứng 246,540 bước cập nhật (*suy ra*).

**Phần cứng.** HPC-UIT, NVIDIA H200 MIG 2g.35gb. Mọi job huấn luyện và kiểm thử chạy trên phân vùng `normal` với một lát MIG 2g.35gb của GPU H200. Một số job phụ chạy trên lát MIG 1g.18gb (phân vùng `small`): sinh bộ đệm sinogram/FBP (`hpc-uit:10432`, `hpc-uit:42456`), chấm lại validation (`hpc-uit:261450`), chẩn đoán toán tử (`hpc-uit:221520`), kết xuất hình định tính (`hpc-uit:265874`), cổng tương đương và sinh bộ đệm cho ext40 (`hpc-uit:321130`, `hpc-uit:341565`). Job chấm ext40 (`hpc-uit:348780`), các job huấn luyện seed 43/44 và các job kiểm thử của chúng (`hpc-uit:355925`, `hpc-uit:407375`, `hpc-uit:409657`) chạy trên phân vùng `normal`. Lát MIG có thể dùng chung nút với các job khác, nên thời gian mỗi epoch được xem là chỉ báo chi phí, không phải phép đo hiệu năng chuẩn hóa.

**Phần mềm.** PyTorch 2.8.0+cu128, ODL 0.8.3, ASTRA Toolbox 2.3.0, `mamba-ssm` 2.3.1 (ghim trong `scripts/setup_env_hpcuit.sh:66`, `:89-93`, `:107`; ba phiên bản đầu được in trong log `hpc-uit:221520`). Toàn bộ tính toán dùng FP32.

**Các lượt huấn luyện bị gián đoạn.** Bốn lượt huấn luyện v2 bị dừng giữa chừng và được chạy tiếp từ `last.ckpt` (trạng thái bộ tối ưu và lịch học được khôi phục): ba lượt seed 42 và một lượt seed 43.

- v2-F 90°, seed 42: `hpc-uit:225869` dừng giữa epoch 14 do vượt hạn mức đĩa (`Disk quota exceeded`); chạy tiếp từ cuối epoch 13 trong `hpc-uit:242359`;
- v2-P 90°, seed 42: `hpc-uit:223613` dừng giữa epoch 15; chạy tiếp trong `hpc-uit:243141`;
- v2-P 120°, seed 42: `hpc-uit:224315`, chạy tiếp từ epoch 15 trong `hpc-uit:241755`;
- v2-F 120°, seed 43: `hpc-uit:320479` ngừng ghi log giữa epoch 16 hơn 7 giờ và bị hủy; chạy tiếp từ `last.ckpt` cuối epoch 15 trong `hpc-uit:349499`, hoàn tất 30 epoch. Log của `hpc-uit:320479` trong kho mã (`scripts/output-hpc-uit/train_solar_v2f_120/log/320479.out`) kết thúc giữa epoch 16; biên bản về lần treo nằm trong thư mục run (`stall-320479.md` của run `20261207-extended-test`). Log `hpc-uit:349499` in dòng chạy tiếp từ `last.ckpt` (`ALLOW_RESUME=1`) và bắt đầu từ epoch 16.

v2-F 120° seed 42 (`hpc-uit:241140`) chạy liền một lượt. Loss theo bước của các bước đầu sau khi chạy tiếp khác với lượt trước khi dừng, tức thứ tự mẫu sau khi chạy tiếp không trùng với một lượt chạy liền mạch (`v2p90-instability.md` §1). Kết quả của các mô hình này vì vậy là kết quả của một lượt có gián đoạn, không phải của một lượt liền mạch với cùng seed.

**Nghiên cứu ba seed (42, 43, 44).** Theo `plan.md` §B của run `20261207-extended-test` (duyệt ngày 2026-12-07), SOLAR v2-F và LEARN (ở 90° là cấu hình `LEARN_90_rerun`, mục 4.6) được huấn luyện thêm với seed 43 và 44, ở cả 90° và 120°. Kế hoạch chỉ đổi seed: dữ liệu, siêu tham số, 30 epoch và quy tắc chọn checkpoint trên L110 giữ nguyên, và mỗi seed có thư mục checkpoint riêng. Tám job huấn luyện (commit `7138ca0`; danh sách đầy đủ trong `metrics/b2-completed-training.md` của run) chạy ở commit khác với các lượt seed 42, theo dòng commit in trong log: `45c530c` cho v2-F 90° (`hpc-uit:225869`, `hpc-uit:242359`) và LEARN 90° (`hpc-uit:225093`), `071c818` cho LEARN 120° (`hpc-uit:126792`); v2-F 120° (`hpc-uit:241140`) cũng chạy ở `45c530c` theo `gate-selection.md`, vì log của job này không có trong kho mã. Theo `git diff` giữa các commit, từ `45c530c` đến `7138ca0` không có tệp mô hình hay script huấn luyện Python nào thay đổi; các thay đổi nằm ở script kiểm thử và đánh giá, chuẩn bị dữ liệu, mô-đun kiểm tra số lát (`data/split_guards.py`, thêm cấu hình cho ext40) và các script shell (gồm tham số seed). Từ `071c818` đến `7138ca0`, tệp mô hình LEARN không đổi, và script huấn luyện LEARN chỉ thêm một tùy chọn in tốc độ học mỗi epoch (mặc định tắt, chỉ đọc giá trị):

- v2-F 90°: `hpc-uit:313400` (seed 43), `hpc-uit:314934` (seed 44);
- LEARN 90°: `hpc-uit:314176` (seed 43), `hpc-uit:315761` (seed 44);
- v2-F 120°: `hpc-uit:349499` (seed 43, chạy tiếp lượt `hpc-uit:320479`, xem trên), `hpc-uit:331872` (seed 44);
- LEARN 120°: `hpc-uit:327043` (seed 43), `hpc-uit:333081` (seed 44), cả hai 50 epoch; đã được thay bằng lượt chạy lại 30 epoch trong đợt B4 (xem sai lệch DEV-1 và đợt B4 dưới đây).

Tám checkpoint seed 43/44 được kiểm thử trên cả tập test 4 bệnh nhân và ext40 trong một job, `hpc-uit:355925` (commit `ab99c62`); số của hai checkpoint LEARN 120° 50 epoch trong job này không được dùng. Giá trị seed 42 lấy từ các job kiểm thử đã có: `hpc-uit:348780` cho ext40; `hpc-uit:262088` (v2-F ở cả hai góc, LEARN 90°) và `hpc-uit:142523` (LEARN 120°, RegFormer 120°) và `hpc-uit:136448` (RegFormer 90°) cho PSNR/RMSE trên tập 4 bệnh nhân, với SSIM `float64` từ `hpc-uit:276245`.

**Đợt bổ sung B4: LEARN 120° 30 epoch và RegFormer seed 43/44.** Sau khi phát hiện DEV-1, run `20261207-extended-test` bổ sung hai việc, cùng quy tắc như trên (chỉ đổi seed; dữ liệu, siêu tham số mặc định, 30 epoch và quy tắc chọn checkpoint trên L110 giữ nguyên): chạy lại LEARN 120° seed 43 và 44 với đúng 30 epoch, và huấn luyện RegFormer với seed 43 và 44 ở cả hai góc. Log của sáu lượt in `MAX_EPOCHS: 30` và đúng seed; tất cả chạy trên phân vùng `normal` (MIG 2g.35gb), ở commit `6203bc5` (`hpc-uit:382534`) và `d6e70d4` (các lượt còn lại). Theo `git diff`, từ `7138ca0` đến `d6e70d4` không có tệp Python mô hình hay huấn luyện nào thay đổi (chỉ thêm script thống kê và test); tệp Python của RegFormer không đổi từ commit `071c818` của các lượt RegFormer seed 42 (`hpc-uit:99107`, `hpc-uit:129061`), còn hai script shell của RegFormer chỉ thêm tham số `SEED` và tùy chọn chạy tiếp `ALLOW_RESUME`.

- LEARN 120°, 30 epoch: `hpc-uit:382534` (seed 43), `hpc-uit:383161` (seed 44);
- RegFormer 90°: `hpc-uit:383957` (seed 43), `hpc-uit:384727` → `hpc-uit:408902` (seed 44);
- RegFormer 120°: `hpc-uit:389139` → `hpc-uit:408142` (seed 43), `hpc-uit:389215` → `hpc-uit:406312` (seed 44).

Sáu checkpoint này được kiểm thử trên cả hai tập trong hai job: `hpc-uit:407375` (LEARN 120° seed 43 và 44, RegFormer 90° seed 43) và `hpc-uit:409657` (RegFormer 90° seed 44, RegFormer 120° seed 43 và 44), với SSIM `float64` như mọi job kiểm thử khác.

**Sai lệch DEV-2 (RegFormer seed 43/44, chạy tiếp sau lỗi hạn mức đĩa).** Ba lượt RegFormer dừng ngày 2026-12-13 với lỗi `Disk quota exceeded` (`hpc-uit:384727`, lượt chạy tiếp bắt đầu ở epoch 25, `hpc-uit:389139` ở epoch 23, `hpc-uit:389215` ở epoch 9; bằng chứng: `metrics/384727-quota-err.log`, `quota-evidence.md` và `quota-evidence-b4.md` của run, gồm trạng thái `FAILED` của cả ba job theo `sacct` và epoch lúc dừng; trong kho mã, chỉ `389139.err` có dòng lỗi hạn mức, còn `384727.out`, `384727.err` và `389215.err` được chép về trước khi job dừng nên chưa có đoạn cuối) và được chạy tiếp từ `last.ckpt` (trạng thái bộ tối ưu và lịch học được khôi phục) trong `hpc-uit:408902`, `hpc-uit:408142` và `hpc-uit:406312`, hoàn tất 30 epoch. Như với các lượt v2 ở trên, kết quả của ba mô hình này là kết quả của một lượt có gián đoạn, không phải của một lượt liền mạch.

**Sai lệch giao thức DEV-1 (LEARN 120°, seed 43 và 44), đã xử lý.** Hai lượt đầu được huấn luyện 50 epoch thay vì 30 epoch như `plan.md` §B quy định: log in `MAX_EPOCHS: 50` (`hpc-uit:327043`, `hpc-uit:333081`), vì giá trị mặc định của `scripts/train_learn_la_120.sh` là 50 và không được ghi đè; lượt seed 42 (`hpc-uit:126792`) in `MAX_EPOCHS: 30`. Checkpoint được chọn nằm ở epoch 48 (seed 43) và epoch 45 (seed 44), ngoài ngân sách 30 epoch. Script huấn luyện LEARN chỉ giữ checkpoint tốt nhất (`save_top_k=1`), nên không có checkpoint nào trong 30 epoch đầu để dùng thay. Lịch học của LEARN (`CosineAnnealingLR`, $T_{\max}=5$) không phụ thuộc số epoch, nên 30 epoch đầu đi theo cùng lịch; khác biệt là 20 epoch huấn luyện thêm và cửa sổ chọn checkpoint rộng hơn. Theo thanh tiến trình trong log (làm tròn 0.1 dB), `val_psnr` tốt nhất trong epoch 0–29 là 35.8 dB (seed 43, epoch 26) và 35.5 dB (seed 44, epoch 23), so với 36.1960 dB và 36.4014 dB của checkpoint được chọn. Sai lệch này có lợi cho LEARN ở bước huấn luyện và chọn checkpoint. Theo quy tắc đã định trước, hai lượt được chạy lại với đúng 30 epoch trước ngày chốt số liệu 2026-12-18 (`hpc-uit:382534`, `hpc-uit:383161`; checkpoint được chọn ở epoch 25 và 23, `val_psnr` trên L110 là 35.6993 và 35.6966 dB). Mục 5.10 chỉ dùng hai lượt 30 epoch này; hai lượt 50 epoch (`hpc-uit:327043`, `hpc-uit:333081`) không được dùng trong bảng nào và chỉ được nhắc như một phân tích độ nhạy ở mục 5.10.2. Thư mục checkpoint của chúng được giữ nguyên. Sau khi chạy lại, mọi mô hình ở mọi seed và cả hai góc đều dùng đúng 30 epoch. Các kết quả seed 42 (Bảng 5.1–5.14) không bị ảnh hưởng.

## 4.5. Phương pháp so sánh

Mọi phương pháp học sâu dùng cùng dữ liệu, cùng bộ đệm, cùng $F$ (FBP Ram-Lak ×$\sqrt2$) ở vị trí chiếu ngược trong số hạng dữ liệu, cùng ngân sách ($E=30$, batch 1, seed 42) và cùng quy tắc chọn checkpoint (`val_psnr` tốt nhất trên L110). Cấu hình của từng phương pháp giữ nguyên như trong kho mã (Bảng 4.3).

**Bảng 4.3.** Các phương pháp so sánh, theo cài đặt trong kho mã.

| Phương pháp | Mô tả (như cài đặt trong kho mã) | Hàm mất mát | Bộ tối ưu / lịch học | Số tham số |
| :--- | :--- | :--- | :--- | ---: |
| FBP | giải tích, Ram-Lak cắt tần 0.9, ×$\sqrt2$; cũng là ảnh khởi tạo của các phương pháp mở cuộn | — | — | 0 |
| DuDoTrans [@wang2022dudotrans] | hai miền, truyền thẳng: mạng phục hồi sinogram (3 khối transformer, 48 kênh) → $F$ → mạng tinh chỉnh ảnh (4 khối) trên ảnh ghép [FBP, ảnh cầu nối], cộng phần dư | MSE ảnh + 0.1·MSE$(y, A\hat x)$ | Adam, lr $10^{-4}$, cosine $T_{\max}=5$, lr tối thiểu $10^{-5}$ | 129,554 (`hpc-uit:98349`) |
| LEARN [@chen2018learn] | mở cuộn bậc nhất, $K=14$ tầng trọng số riêng; $x_{k+1}=x_k-\big[\alpha_kF(Ax_k-y)+R_k(x_k)\big]$, $R_k$ gồm 3 tích chập 5×5 ($1\to48\to48\to1$), $\alpha_k$ khởi tạo 0.1 | MSE ảnh | như trên | 841,372 (`hpc-uit:225093`) |
| RegFormer [@xia2022regformer; @xia2024regformer] | mở cuộn bậc nhất như LEARN, $K=14$ tầng trọng số riêng, khối điều hòa Swin–CNN hai nhánh (cùng cấu trúc với khối của SOLAR), cửa sổ 8×8 không dịch | MSE ảnh | như trên | 1,228,948 (`hpc-uit:99107`) |
| SOLAR v1 | $K=8$, **một** khối điều hòa dùng chung, CG 4 vòng không có bộ chặn, quét Python, mục tiêu sinogram $y$ (MSE tuyệt đối), chọn checkpoint với `data_range = 1.0` | MSE ảnh + 0.1·MSE$(\hat y, y)$ | AdamW, wd $10^{-4}$, cosine $T_{\max}=30$ | 225,414 (`hpc-uit:222568`) |
| SOLAR v2-F | mục 3.2–3.6 | (3.2) | AdamW, wd $10^{-4}$, cosine $T_{\max}=30$ | 839,881 (`hpc-uit:241140`) |

Cài đặt RegFormer trong kho mã không dùng cửa sổ dịch (shifted window); khóa luận mô tả baseline đúng như đã cài đặt. Lịch học của ba baseline học sâu đặt cứng $T_{\max}=5$ trong mã (`LEARN/models.py:217-221`, `RegFormer/models.py:289-293`, `DuDoTrans/models.py:252-256`). Với 30 epoch, lịch này tuần hoàn: learning rate dao động giữa $10^{-4}$ và $10^{-5}$ với chu kỳ 10 epoch. SOLAR dùng một chu kỳ cosine trên 30 epoch.

**Ghi chú công bằng** (`solar-v2-proposal.md` §6, `cost-table-T4.3.md` §5):

1. **Baseline không được tinh chỉnh.** LEARN, RegFormer và DuDoTrans giữ cấu hình của kho mã; không có tìm kiếm siêu tham số cho bất kỳ phương pháp nào, kể cả SOLAR.
2. **SOLAR v2-F dùng nhiều lần gọi toán tử hơn.** Mỗi lượt truyền thuận, v2-F gọi $A$ 40 lần và $F$ 41 lần (81 lần); LEARN và RegFormer gọi mỗi toán tử 14 lần (28 lần); DuDoTrans gọi $F$ một lần (*đếm từ mã*; với v2-F, bộ đếm trong log `hpc-uit:241140`, `hpc-uit:242359` xác nhận không có lần dừng sớm CG nào). Thời gian huấn luyện mỗi epoch và độ trễ suy luận vì vậy cao hơn; số đo nằm ở mục 5.7. So sánh chất lượng trong khóa luận là so sánh ở cùng số epoch, không phải ở cùng chi phí tính toán.
3. **Độ đo validation.** v2 chọn checkpoint bằng đúng độ đo test, mà ở batch 1 cũng là quy tắc validation sẵn có của các baseline. v1 và các biến thể ablation được huấn luyện với `data_range = 1.0` ở validation; checkpoint tốt nhất của v1 được chấm lại bằng độ đo test trước khi chọn cấu hình (mục 4.7).
4. **Không chọn trên tập test.** Mọi checkpoint đều được chọn trên L110.

## 4.6. Lượt chạy lại LEARN 90°

Lượt huấn luyện LEARN 90° đầu tiên (`hpc-uit:92482`) bị phân kỳ ở epoch 9: `val_psnr` trên L110 giảm từ 30.8147 dB (epoch 8) xuống 4.35 dB (epoch 9). Checkpoint được chọn của lượt này là epoch 8 và đã được kiểm thử trong `hpc-uit:136448`. Theo quy tắc đặt trước (`solar-v2-proposal.md` §6), LEARN 90° được chạy lại với cùng siêu tham số và seed 42, không tinh chỉnh tay (`hpc-uit:225093`). Lượt chạy lại hoàn tất 30 epoch không phân kỳ, checkpoint tốt nhất ở epoch 28 (`val_psnr` 32.5138 dB), và được kiểm thử trong `hpc-uit:262088`.

Lượt chạy lại **thay thế** lượt đầu trong bảng so sánh chính ở 90°; kết quả test của lượt đầu vẫn được công bố ở mục 5.1 dưới dạng dòng công bố riêng. Hai lượt dùng cùng seed nhưng cho quỹ đạo huấn luyện khác nhau. Vì chúng chạy ở hai commit khác nhau của kho mã (`f09de48` và `45c530c`), khóa luận không tách được nguyên nhân của khác biệt (thay đổi mã ngoài mô hình hay tính không tất định của phép tính trên GPU). Điều chắc chắn là một lượt chạy đơn không cho ước lượng độ biến thiên giữa các lần huấn luyện, và kết quả của một lượt có thể khác đáng kể giữa các lần chạy.

## 4.7. Giao thức chọn cấu hình (tiền đăng ký)

Giao thức dưới đây được viết trong `solar-v2-proposal.md` §5 ngày 2026-11-30, trước khi huấn luyện các ứng viên v2. Quy tắc được áp dụng ngày 2026-12-04 (`gate-selection.md`).

1. **Ứng viên:** v1 (checkpoint tốt nhất, chấm lại trên L110 bằng độ đo test), v2-P ($K=14$) và v2-F ($K=8$).
2. **Độ đo chọn:** PSNR validation ở epoch tốt nhất trên L110 (133 lát), với `data_range = (gt.min, gt.max)` theo từng lát, tức đúng độ đo test. Việc chấm lại được thực hiện trong `hpc-uit:261450`.
3. **Một cấu hình cho cả hai góc:** chọn ứng viên có trung bình PSNR validation cao nhất trên hai góc 90° và 120°. Không được tách cấu hình theo góc sau khi đã xem kết quả.
4. **Ngưỡng hòa:** nếu hai ứng viên đứng đầu cách nhau không quá 0.05 dB trên trung bình hai góc, chọn ứng viên có ít tham số hơn. Ngưỡng 0.05 dB được đặt trước, không suy ra từ kết quả. Lý do đặt ngưỡng: độ phân giải của một bệnh nhân validation thấp.
5. **Một lượt test duy nhất** (4 bệnh nhân, 757 lát, cả hai góc) cho cấu hình đã đóng băng. Nếu v1 được chọn thì không chạy test mới.
6. **Báo cáo mọi biến thể đã thử:** ứng viên không được chọn chỉ được báo cáo bằng số liệu validation, kể cả khi lượt chạy thất bại hoặc bất ổn.

Quy tắc chọn chỉ dùng PSNR, nên không bị ảnh hưởng bởi việc sửa SSIM ở mục 4.10. SSIM validation trên L110 trong `hpc-uit:261450` vẫn ở dạng TF32 và chỉ được dùng để mô tả. Kết quả áp dụng quy tắc (v2-F được chọn) được trình bày ở mục 5.4.2.

**Tập test không hoàn toàn độc lập với thiết kế v2.** Giao thức trên chỉ bảo vệ việc chọn **giữa các ứng viên v2**. Bản thân thiết kế v2 (mục 3.7) được đề xuất sau khi đã có kết quả của v1 và các baseline **trên chính tập test này**. Phân tích nguyên nhân dùng làm động lực cho v2 (`solar-v2-proposal.md` §1) lấy các hiệu số test của v1 làm đầu vào: khoảng cách của v1 so với LEARN và RegFormer ở 120° (`hpc-uit:142523`), và kết quả ablation trên v1 ở 90° và 120° (`hpc-uit:141770`, `hpc-uit:143289`). Sau đó cấu hình v2 được chọn chỉ trên validation L110 và được kiểm thử một lần. Dù vậy, tập test không hoàn toàn độc lập với quá trình thiết kế v2, và biên của v2-F so với các baseline có thể lạc quan hơn so với biên đo trên một tập test chưa từng được dùng. Điểm này được nhắc lại ở mục 5.11.3 và mục 6.2 (hạn chế 8).

Tập ext40 (mục 4.1) được chọn và đóng băng sau khi cấu hình v2-F đã được chốt, và không được dùng trong bất kỳ bước thiết kế, huấn luyện, chọn checkpoint hay chọn cấu hình nào. Vì vậy kết quả trên ext40 (mục 5.9) không bị chọn lọc theo các hiệu số trên 4 bệnh nhân test đã dùng để định hướng thiết kế v2. ext40 vẫn lấy từ cùng bộ dữ liệu và cùng hai hãng máy với tập huấn luyện và tập test, nên nó không độc lập với các dữ liệu này về nguồn (mục 4.1). Việc chấm ext40 không thay đổi giao thức ở trên: không có cấu hình nào được chọn lại và v2-P vẫn không được kiểm thử.

## 4.8. Thiết kế nghiên cứu bóc tách (trên v1)

Các biến thể ablation được xây dựng và huấn luyện **trên cấu hình v1** ($K=8$, dùng chung trọng số, quét Python, mục tiêu sinogram $y$, MSE tuyệt đối, validation `data_range = 1.0`, không có bộ chặn độ cong), trước khi có v2. Mỗi biến thể được so với v1 ở cùng góc (`hpc-uit:136448` ở 90°, `hpc-uit:142523` ở 120°). Không bao giờ so một biến thể ablation với v2-F. Ablation chưa được chạy lại trên v2-F; đây là một hạn chế của khóa luận.

**Bảng 4.4.** Các biến thể ablation (`spec-1-decisions.md` Q1–Q8; số tham số suy ra từ mã, khớp log Lightning; số lần gọi toán tử mỗi lượt truyền thuận theo `cost-table-T4.3.md` §3).

| Biến thể | Thay đổi so với v1 | Số tham số | Lần gọi $A$ / $F$ | Góc đã chạy (job huấn luyện) |
| :--- | :--- | ---: | :---: | :--- |
| v1 (tham chiếu) | — | 225,414 | ≤ 40 / ≤ 41 | 90° (`hpc-uit:90890`), 120° (`hpc-uit:115155`) |
| abl-a | bỏ toàn bộ nhánh sinogram: $\hat y=y$ | 87,797 | ≤ 40 / ≤ 41 | 90° (`hpc-uit:106034`) |
| abl-b | thay bước dữ liệu CG bằng một bước gradient tường minh kiểu LEARN ở cùng $K=8$: $x_{k+1}=x_k-\alpha_kF(Ax_k-\hat y)-R_\theta(x_k)$ | 225,406 | 8 / 9 | 90° (`hpc-uit:91646`), 120° (`hpc-uit:135245`) |
| abl-c | thay hai khối Bi-Mamba trong nhánh sinogram bằng hai khối tích chập dư 3×3 (GroupNorm 4 nhóm, SiLU); giữ phần còn lại của nhánh | 172,038 | ≤ 40 / ≤ 41 | 90° (`hpc-uit:111206`) |
| abl-d | thay nhánh Swin trong khối điều hòa bằng một nhánh CNN dư thứ hai; giữ nguyên lớp hợp nhất | 267,906 | ≤ 40 / ≤ 41 | 90° (`hpc-uit:100299`) |

Các điểm cần lưu ý khi đọc kết quả ablation:

- **(a) bao hàm (c).** abl-a bỏ cả nhánh sinogram, nên ảnh hưởng của nó gồm cả ảnh hưởng của việc thay Bi-Mamba mà abl-c đo riêng. Hai biến thể được báo cáo như hai mức lồng nhau, không phải hai yếu tố độc lập.
- **(b) giữ nguyên $K$ nhưng đổi chi phí.** abl-b có cùng $K=8$ để cô lập bộ giải. Tuy nhiên mỗi lượt truyền thuận chỉ gọi 8 lần $A$ và 9 lần $F$ (lần gọi $F\hat y$ trước vòng lặp vẫn chạy nhưng không được dùng), so với tối đa 40 và 41 lần ở v1. abl-b vì thế vừa yếu hơn về bộ giải vừa rẻ hơn về tính toán; không có biến thể nào so ở cùng chi phí. Ngoài ra, abl-b trừ trực tiếp $R_\theta(x_k)$ mà không có hệ số $1/\mu_k$ theo tầng. Vì vậy abl-b bỏ cùng lúc hai thứ: bước proximal dữ liệu và cỡ bước theo tầng của tiên nghiệm (mục 3.4.3).
- **(c) và (d) thay, không xóa.** Theo quyết định Q3/Q4, mô-đun bị thay bằng một khối có cùng vai trò (tích chập cục bộ), để không lẫn hiệu ứng bỏ dung lượng với hiệu ứng đổi loại mô-đun.
- **Phạm vi góc.** Ở 120° chỉ abl-b được chạy (`hpc-uit:143289` là job test); abl-a, abl-c, abl-d ở 120° **chưa chạy** theo quyết định phạm vi.
- Các job test của ablation là `hpc-uit:141770` (90°) và `hpc-uit:143289` (120°); SSIM của chúng được chấm lại trong `hpc-uit:276245`.

## 4.9. Giao thức đo chi phí và độ trễ

**Độ trễ suy luận** được đo trong một job duy nhất, `hpc-uit:263211` (nút `h200node02`, commit `d0277d8`, 2026-12-04), cho FBP và cho checkpoint 90° của mọi mô hình học sâu ở bảng chính, kể cả v1 và v2-F (Bảng 4.5).

**Bảng 4.5.** Giao thức đo độ trễ suy luận.

| Mục | Giá trị |
| :--- | :--- |
| GPU | NVIDIA H200 MIG 2g.35gb (một lát MIG) |
| Trình điều khiển / CUDA | driver 580.126.20, CUDA 13.0 (theo `nvidia-smi` trong log) |
| PyTorch | 2.8.0+cu128 (phiên bản ghim của môi trường; log `hpc-uit:263211` không in phiên bản PyTorch) |
| Đầu vào | batch 1, ảnh 256×256, 64 góc chiếu (LA-90°), 512 kênh, FP32 |
| Lặp | 20 lượt khởi động (không tính), 100 lượt đo |
| Đồng bộ | `torch.no_grad()`; `torch.cuda.synchronize()` trước và sau mỗi lượt truyền thuận được đo |
| Thống kê | trung bình ± độ lệch chuẩn (`np.std`, `ddof = 0`) theo ms; FPS = 1000 / trung bình |
| Bộ nhớ | đỉnh VRAM suy luận qua `torch.cuda.max_memory_allocated()`, đặt lại trước khởi động |

Mọi số độ trễ trong khóa luận đến từ job này, trên cùng một loại phần cứng; không trộn số đo từ phần cứng khác. Thời gian đo gồm cả chi phí chép dữ liệu GPU → NumPy → ASTRA → GPU của `OperatorModule` trong ODL ở mỗi lần gọi toán tử (mục 3.4.5). Vì vậy số đo phản ánh cài đặt hiện tại, không phải giới hạn của thuật toán. Một lượt đo thử trước đó trên mô hình huấn luyện với 1 bệnh nhân (`hpc-uit:42423`) bị loại hoàn toàn.

**Chi phí huấn luyện** được lấy từ log huấn luyện: số tham số (in trong log), thời gian mỗi epoch (từ thanh tiến trình và dòng `[TIMING]`), đỉnh VRAM huấn luyện, và số lần gọi toán tử (đếm từ mã, đối chiếu bộ đếm trong log). Riêng ảnh hưởng của bộ quét CUDA được cô lập bằng một job 200 bước trên cùng nút cho bốn cấu hình (`hpc-uit:222568`). Số liệu chi phí ở mục 5.7.

## 4.10. Công bố về việc sửa cách tính SSIM

Trong quá trình kiểm tra tái lập, chúng tôi phát hiện rằng giá trị SSIM ban đầu trên HPC-UIT được tính trên GPU với thiết lập mặc định của PyTorch `cudnn.allow_tf32=True`. Do đó phép tích chập Gauss 11×11 bên trong hàm SSIM của `torchmetrics` chạy ở độ chính xác TF32 (10 bit phần định trị). Lỗi làm tròn này làm SSIM bị đánh giá thấp. Trên 11,355 lát chung giữa bộ kết quả cũ và mới, SSIM mới luôn lớn hơn SSIM cũ, với chênh lệch nhỏ nhất $+0.0002$ mỗi lát. Trung bình theo lát, chênh lệch nằm trong khoảng $+0.0062$ đến $+0.0089$ ở các mô hình học sâu, và lớn nhất $+0.0422$ ở một lát (`hpc-uit:276245`; `review-ssimfp64-20261206.md`, `campaign.md` §7).

Chúng tôi xử lý như sau:

- Toàn bộ SSIM của tập test (4 bệnh nhân, 757 lát) được tính lại bằng `float64` (`pred.double()`, `gt.double()`, `data_range` ở `float64`) trong job `hpc-uit:276245` (commit `638fa24`, NVIDIA H200 MIG 2g.35gb). Việc tính lại áp dụng cho FBP, mọi phương pháp so sánh, v1, v2-F, dòng công bố LEARN 90° lượt đầu và mọi biến thể ablation, trên **đúng các checkpoint đã đóng băng**; không mô hình nào được huấn luyện lại.
- Kiểm tra nghiệm thu tự động xác nhận PSNR và RMSE không đổi: $\max|\Delta\mathrm{PSNR}|=0.000000$ dB và $\max|\Delta\mathrm{RMSE}|=0.00000000$. PSNR và RMSE của FBP khớp với `hpc-uit:10432` và `hpc-uit:42456`.
- Việc chọn cấu hình (mục 4.7) chỉ dùng PSNR, nên không bị ảnh hưởng.
- Ba nhóm giá trị vẫn là TF32 và chỉ được dùng để mô tả, không dùng để chọn: SSIM validation trên L110 (`hpc-uit:261450`), SSIM in trong tên checkpoint khi huấn luyện, và SSIM ghi trong tiêu đề các hình định tính (kết xuất trong `hpc-uit:265874`, trước khi tính lại). Giá trị `float64` của các lát trong hình được báo cáo ở Bảng 5.10 (mục 5.8).

Trong toàn bộ khóa luận, SSIM của tập test 4 bệnh nhân là giá trị `float64` mang thẻ `hpc-uit:276245`; PSNR và RMSE giữ thẻ của job kiểm thử gốc. SSIM của ext40 được tính bằng `float64` ngay trong lượt chấm `hpc-uit:348780`, nên PSNR, SSIM và RMSE của ext40 cùng mang thẻ job này. Việc tính lại làm thay đổi một số kết quả bắt cặp theo SSIM, ví dụ số bệnh nhân thắng SSIM của abl-c so với v1 đổi từ 1/4 thành 0/4. Các thay đổi này được trình bày ở mục 5.6 và mục 5.11.3.
