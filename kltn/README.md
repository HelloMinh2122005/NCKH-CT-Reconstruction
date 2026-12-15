# Khóa luận tốt nghiệp: bản thảo Markdown

Thư mục này chứa bản thảo khóa luận (KLTN) về tái tạo ảnh CT góc giới hạn với SOLAR v2-F. Mỗi chương là một tệp Markdown riêng.

## Định dạng và quy ước

- **Định dạng:** Markdown, công thức LaTeX (`$...$`, `$$...$$`), trích dẫn kiểu Pandoc `[@key]`. Bản thảo sẽ được chuyển sang LaTeX hoặc Word ở bước sau (quyết định của người dùng ngày 2026-12-06). Chưa có mẫu trình bày chính thức; không chỉnh định dạng trang ở giai đoạn này.
- **Thư mục tham khảo:** `kltn/refs.bib` (W1 xây dựng từ `papers/soict2026/refs.bib`, 52 khóa; W5 bổ sung 6 khóa đã kiểm chứng: `parker1982optimal`, `adler2017odl`, `loshchilov2019adamw`, `loshchilov2017sgdr`, `armato2011lidc`, `yan2018deeplesion`). Nguồn kiểm chứng của từng khóa: `.lab/20261206-thesis-writing/lit/citation-ledger.md`. Bản thảo hiện không còn khóa `[@TODO-key: ...]`. Công trình tiền đề MVA của nhóm chưa có bản công bố kiểm chứng được, nên chỉ được nhắc bằng lời ("công trình chưa công bố của nhóm nghiên cứu"), không có khóa trích dẫn.
- **Đánh số:** mục `## c.n.` và `### c.n.m.`; bảng có chú thích đặt trước bảng dạng `**Bảng c.n.**`; hình dạng `**Hình c.n.**`; phương trình chỉ được đánh số khi được tham chiếu, bằng `\tag{c.n}`. Tham chiếu chéo trỏ tới mục cụ thể ("mục 4.7", "Bảng 5.3"); "Chương c" chỉ dùng khi nói tới cả chương. Trong ô bảng, dùng `\lvert\cdot\rvert`/`\lVert\cdot\rVert` thay cho `|`/`\|` để không làm vỡ bảng.
- **Gợi ý chuyển đổi (chưa chạy):** `pandoc README.md ch1-gioi-thieu.md ... ch6-ket-luan.md --citeproc --bibliography refs.bib -o kltn.docx` (hoặc `-o kltn.tex`). Các khối `Thuật toán` viết bằng khối mã và sẽ được chuyển thủ công sang `algorithm2e`/`algorithmic` khi sang LaTeX.
- **Thẻ nguồn gốc số liệu:** mọi con số thực nghiệm đi kèm thẻ `hpc-uit:<jobid>` ở lần dùng đầu tiên trong bảng, chú thích hoặc đoạn văn. SSIM tập test mang thẻ `hpc-uit:276245` (đánh giá lại bằng `float64`); PSNR/RMSE giữ thẻ job gốc. Mọi số của tập kiểm thử mở rộng ext40 (PSNR, SSIM `float64`, RMSE) mang thẻ `hpc-uit:348780`; ext40 luôn báo cáo riêng, không gộp với 4 bệnh nhân test. Số của seed 43 và 44 (cả hai tập) mang thẻ `hpc-uit:355925` (SOLAR v2-F, LEARN 90°) hoặc `hpc-uit:407375` / `hpc-uit:409657` (LEARN 120°, RegFormer); LEARN 120° seed 43/44 là lượt chạy lại 30 epoch (`hpc-uit:382534`, `hpc-uit:383161`), thay cho hai lượt 50 epoch của sai lệch DEV-1 (mục 4.4). Số suy ra từ mã nguồn hoặc từ phép tính số học được ghi rõ là *suy ra*. Số liệu cũ của cụm A100 (bệnh nhân L310) chỉ được nhắc trong một đoạn lịch sử có đánh dấu, không bao giờ nằm chung bảng với số `hpc-uit`.
- **Từ cấm:** xem `goal-tree.md` của run `20261206-thesis-writing`. Không có tuyên bố lâm sàng: nghiên cứu là mô phỏng in silico, không nhiễu, trên 4 bệnh nhân test và 40 bệnh nhân của tập kiểm thử mở rộng ext40 (cùng bộ dữ liệu `LDCT-and-Projection-data` [@moen2021ldct], không phải tập ngoài), với seed 42 cho bảng chính và các kiểm định, và ba seed (42, 43, 44) chỉ cho SOLAR v2-F, LEARN và RegFormer (mô tả, mục 5.10).

## Dàn ý

| Tệp | Nội dung | Người viết (task) |
| :--- | :--- | :--- |
| `README.md` | dàn ý, bảng ký hiệu, bản đồ nguồn, ghi chú chuyển đổi | W2 (T5.3) |
| `ch1-gioi-thieu.md` | bối cảnh và động cơ, bài toán, mục tiêu, đóng góp, phạm vi, cấu trúc khóa luận | W5 (tích hợp) |
| `ch2-co-so-ly-thuyet.md` | vật lý LA-CT (biến đổi Radon, định lý lát cắt Fourier, nêm khuyết, tính khả kiến vi địa phương, không gian nhân), mở cuộn và bước dữ liệu (gradient so với CG/Gauss-Newton), mô hình chuỗi (Swin/Mamba), công trình liên quan, khoảng trống nghiên cứu | W5, từ bản nháp W1 (`.lab/<run>/lit/related-work.md`) |
| `ch3-phuong-phap.md` | phương pháp SOLAR v2-F; các thay đổi từ v1 sang v2 | W2 (T5.3) |
| `ch4-thiet-lap-thuc-nghiem.md` | dữ liệu, phân chia, tập kiểm thử mở rộng ext40, hình học, độ đo, giao thức thống kê đăng ký trước cho ext40, ngân sách huấn luyện, phần cứng, phương pháp so sánh và ghi chú công bằng, giao thức chọn cấu hình, thiết kế ablation, giao thức đo độ trễ, công bố sửa SSIM | W2 (T5.4) |
| `ch5-ket-qua-thao-luan.md` | bảng chính, chênh lệch bắt cặp, v1→v2, ablation (trên v1), chế độ lỗi của v2-P ở 90°, chi phí/độ trễ, hình định tính, đánh đổi PSNR/SSIM, kết quả và kiểm định trên ext40 (mục 5.9), kết quả ba seed của v2-F, LEARN và RegFormer (mục 5.10), thảo luận (mục 5.11) | W3 (T5.5); mục 5.9 và 5.10 do phd-researcher thêm (run `20261207-extended-test`) |
| `ch6-ket-luan.md` | kết luận, hạn chế, hướng phát triển (Tier 2) | W3 (T5.6) |
| `refs.bib` | thư mục tham khảo đã kiểm chứng | W1 (T5.1) |

## Bảng ký hiệu (dùng thống nhất cho mọi chương)

| Ký hiệu | Ý nghĩa | Kích thước / kiểu |
| :--- | :--- | :--- |
| $x$, $x_{\rm gt}$ | ảnh (ước lượng, ảnh chuẩn), lưới $H=W=256$, điểm ảnh 1.5625 mm, miền $[-200,200]^2$ mm | $\mathbb R^{256\times256}$; tensor `(B,1,256,256)` |
| $y$ | sinogram đo (không nhiễu), $N_\theta=64$ góc chiếu trên cung quét, $N_s=512$ kênh đầu thu | $\mathbb R^{64\times512}$; `(B,1,64,512)` |
| $\Theta$ | cung quét: $[-45^\circ,45^\circ]$ (LA-90°) hoặc $[-60^\circ,60^\circ]$ (LA-120°) | khoảng góc |
| $A$ | toán tử chiếu thuận (biến đổi Radon rời rạc, chùm quạt, $D_{SO}=600$ mm, $D_{OD}=290$ mm) | ảnh → sinogram |
| $A^{*}$ | toán tử liên hợp (adjoint) của $A$ | sinogram → ảnh |
| $G$ | bộ lọc ramp (Ram-Lak, cắt tần ở $0.9\,\xi_{\max}$) theo trục đầu thu | sinogram → sinogram |
| $F=\sqrt2\,A^{*}G$ | phép chiếu ngược có lọc (FBP) dùng trong mã ở vị trí "chiếu ngược"; **không phải** adjoint | sinogram → ảnh |
| $M=FA$ | toán tử chuẩn có trọng số ramp dùng trong bước CG | ảnh → ảnh |
| $x_{\rm FBP}$ | ảnh FBP khởi tạo, $x_0=x_{\rm FBP}$ | `(B,1,256,256)` |
| $\hat y=y+\Delta_\phi(y)$ | đầu ra của nhánh sinogram Bi-Mamba (tham số $\phi$) | `(B,1,64,512)` |
| $y^{\star}=Ax_{\rm gt}$ | sinogram mục tiêu nhất quán với toán tử (chỉ dùng khi huấn luyện) | `(B,1,64,512)` |
| $K$ | số tầng mở cuộn (v2-F: $K=8$; v2-P: $K=14$; v1: $K=8$ dùng chung trọng số) | số nguyên |
| $k$ | chỉ số tầng, $k=0,\dots,K-1$ | số nguyên |
| $R_{\theta_k}$ | khối điều hòa (tiên nghiệm) của tầng $k$ (Swin–CNN hai nhánh); v2: $\theta_k$ riêng từng tầng | `(B,1,256,256)` → `(B,1,256,256)` |
| $\lambda_k,\mu_k$ | hệ số dữ liệu và hệ số tắt dần (damping) của tầng $k$, $\mathrm{softplus}(\cdot)+10^{-4}$ | vô hướng |
| $b_k$ | vế phải của hệ tuyến tính tại tầng $k$ | `(B,1,256,256)` |
| $H_k=\lambda_kM+\mu_kI$ | toán tử của hệ tuyến tính giải bằng CG tại tầng $k$ | ảnh → ảnh |
| $n_{\rm cg}$, $j$ | số vòng CG mỗi tầng ($n_{\rm cg}=4$) và chỉ số vòng CG | số nguyên |
| $\eta$ | hệ số của bộ chặn độ cong trong CG ($\eta=0.5$) | vô hướng |
| $w_s$ | trọng số loss sinogram ($w_s=0.1$) | vô hướng |
| $P_\Omega$, $P_\Omega^{\perp}$ | phép chiếu (miền Fourier) lên nêm kép đã đo và lên vùng khuyết | ảnh → ảnh |
| $\mathcal N(A)$ | không gian nhân của $A$ | không gian con của $\mathbb R^{256\times256}$ |
| $\varepsilon$ | sai lệch toán tử $\lVert y-Ax_{\rm gt}\rVert/\lVert Ax_{\rm gt}\rVert$ (sinogram sinh trên lưới 512, mô hình dùng lưới 256) | vô hướng |
| $\hat x$ | ảnh dự đoán của một phương pháp bất kỳ, dùng khi định nghĩa độ đo (mục 4.3) | `(B,1,256,256)` |
| $Q_p$ | giá trị của một độ đo (PSNR, SSIM hoặc RMSE) trên bệnh nhân $p$ (trung bình theo lát) | vô hướng |
| $\Delta_p$ | chênh lệch bắt cặp theo bệnh nhân $p$: $Q_p(\text{mô hình})-Q_p(\text{tham chiếu})$; số bệnh nhân thắng viết $w/4$ (tập test) hoặc $w/40$ (ext40) | vô hướng |
| $\mathcal R$, $\boldsymbol e_\theta$, $s$ | biến đổi Radon liên tục, vectơ hướng $(\cos\theta,\sin\theta)$, tọa độ đầu thu (chỉ dùng trong mục 2.1) | — |
| $\lvert\Theta\rvert$, $\Omega_\Theta$ | độ rộng cung quét; nêm kép tần số đã đo (mục 2.1.3) | góc; tập con của $\mathbb R^2$ |
| $\Psi$ | hàm điều chuẩn thủ công trong bài toán biến phân (2.5) | ảnh → vô hướng |
| $A_{\rm s}$, $B$, $C$, $D$, $\Delta$ | ma trận trạng thái và tham số của khối Mamba (mục 2.3.2, mục 3.3.1); $A_{\rm s}$ khác toán tử chiếu $A$ | — |

Thuật ngữ dùng cho mọi chương (quyết định ở gate-W2, đã áp dụng khi tích hợp W5):

| Khái niệm | Thuật ngữ dùng | Tránh |
| :--- | :--- | :--- |
| unrolled stage | stage (tầng) | — |
| regularizer $R_{\theta_k}$ | khối điều hòa (tiên nghiệm) | "bộ chuẩn hoá": "chuẩn hóa" đã dùng cho normalization (GroupNorm, LayerNorm, chuẩn hóa min–max ảnh) |
| curvature guard | bộ chặn độ cong | "bộ kiểm tra độ cong" (bộ này không chỉ kiểm tra mà còn chặn dưới $p^{\mathsf T}Hp$) |
| data step | bước dữ liệu Gauss-Newton/CG trên phương trình chuẩn có trọng số ramp | tên gợi ý bộ giải bậc hai cho toàn bộ hàm mục tiêu |
| $F$ | phép chiếu ngược có lọc (FBP) | "toán tử liên hợp", "adjoint" |
| thesis | khóa luận | "luận văn" |
| view / projection angle | góc chiếu | "view" |
| fan-beam | chùm quạt | "fan-beam" trong câu văn |
| Gauss-Newton | "Gauss-Newton" (gạch nối thường) | "Newton" đứng một mình, "Gauss–Newton" (gạch dài) |

Quy ước: "stage (tầng)" được viết đầy đủ ở lần dùng đầu tiên (mục 1.1 và mục 2.2.2), sau đó chỉ dùng "tầng". Số tầng luôn là $K$, chỉ số tầng là $k$; không dùng $T$. Bước dữ liệu gọi là "bước dữ liệu Gauss-Newton/CG trên phương trình chuẩn có trọng số ramp"; không mô tả nó như một bộ giải bậc hai cho toàn bộ hàm mục tiêu, và không gọi $F$ là toán tử liên hợp.

## Bản đồ nguồn (chỉ lấy số liệu từ các tệp này)

| Nội dung | Tệp nguồn (đường dẫn tính từ gốc workspace) |
| :--- | :--- |
| Mọi số liệu test, chênh lệch bắt cặp, ablation, v1→v2, chi phí, độ trễ, hình | `.lab/20261026-restart-intake/experiments/campaign.md` |
| Tập kiểm thử mở rộng ext40: kết quả 12 nhóm, kiểm định đăng ký trước, phân tích theo hãng máy (`hpc-uit:348780`) | `.lab/20261207-extended-test/experiments/stats-report.md` §3–4, `stats-ext40-12groups.csv`, `stats-partA-tests.csv`, `stats-partA-vendor.csv` (gate: `reviews/stats-gate-1.md`) |
| Ba seed (42, 43, 44) của SOLAR v2-F, LEARN và RegFormer, cả hai tập; phân tích thăm dò hậu nghiệm (`hpc-uit:355925`, `hpc-uit:407375`, `hpc-uit:409657`; seed 42 như trên). Từ 2026-12-15 (đợt B4) số của mục 5.10 lấy từ `.lab/20261215-cvc2027-paper/experiments/multiseed_b4.py` và `multiseed-*.csv`; LEARN 120° seed 43/44 là lượt chạy lại 30 epoch (`hpc-uit:382534`, `hpc-uit:383161`); báo cáo đợt B4: `.lab/20261207-extended-test/progress-b4-for-claude.md` | `.lab/20261215-cvc2027-paper/experiments/multiseed-*.csv`; (Trước B4) `.lab/20261207-extended-test/experiments/stats-report.md` §5–§7, `stats-partB-seed-summary.csv`, `stats-partB-seed-deltas.csv`, `stats-partB-exploratory-seedavg-wilcoxon.csv`; job huấn luyện và checkpoint: `metrics/b2-completed-training.md`, `stall-320479.md`; sai lệch DEV-1: `reviews/stats-gate-1.md` |
| ext40: quy tắc chọn, danh sách bệnh nhân, giao thức thống kê, cổng tương đương, bộ đệm | `.lab/20261207-extended-test/plan.md` §A, `patients-new-40.csv`, `patients-used-60.csv`, `handoff-antigravity.md` (A2–A3), `progress-for-claude.md` (`hpc-uit:321130`, `hpc-uit:341565`, `hpc-uit:348780`) |
| Bảng chi phí, số tham số, số lần gọi toán tử | `.lab/20261026-restart-intake/experiments/cost-table-T4.3.md` |
| Sửa SSIM float64 | `.lab/20261026-restart-intake/experiments/ssimfp64-acceptance-and-delta.md`, `.lab/20261130-solar-rootcause/reviews/review-ssimfp64-20261206.md` |
| Thiết kế v2, giao thức chọn cấu hình, ghi chú công bằng | `.lab/20261130-solar-rootcause/theory/solar-v2-proposal.md` (§3, §5, §6), `theory/spec-v2-*.md`, `theory/rootcause-architecture.md` |
| Chẩn đoán toán tử (đối xứng, phổ, phần dư CG, sai lệch toán tử, bộ quét CUDA) | `.lab/20261130-solar-rootcause/gate-diag.md` (`hpc-uit:221520`) |
| Kết quả chọn cấu hình (validation) | `.lab/20261130-solar-rootcause/gate-selection.md` |
| Chế độ lỗi của v2-P ở 90° | `.lab/20261130-solar-rootcause/experiments/v2p90-instability.md` |
| Hình học, phân chia, độ đo, ngân sách | `.lab/20261026-restart-intake/theory/geometry-decision.md`, `experiments/split.md`, `experiments/metrics-decision.md`, `experiments/training-budget.md` |
| Định nghĩa ablation | `.lab/20261026-restart-intake/theory/spec-1-decisions.md` (Q1–Q8) |
| Hình định tính | `reports/hpc-uit-55p/figures_t4/` (kèm `qualitative_metadata.json`), `.lab/20261026-restart-intake/experiments/qualitative-slice-selection.md` |
| Mã nguồn (sự thật về cài đặt) | `SYSTEM_SPEC.md`, `baselines/SOLAR_DualMamba/models.py`, `baselines/SOLAR_DualMamba/train_solar_dualmamba_la.py`, `scripts/train_solar_v2f_{90,120}.sh` |
| Tài liệu cũ (viết lại, không tin số liệu) | `proposal.md`, `papers/soict2026/main.tex`, `papers/soict2026/review-soict.md`, docstring trong `models.py`, `SOLAR_ARCHITECTURE.md` |
