# Chương 3. Phương pháp đề xuất

Chương này trình bày SOLAR v2-F, cấu hình được chọn bằng quy tắc tiền đăng ký trên tập validation (mục 4.7; phân chia train/val/test = 55/1/4 theo bệnh nhân, mục 4.1). Mục 3.1 phát biểu bài toán CT góc giới hạn và chỉ ra phần thông tin mà dữ liệu đo không xác định được. Mục 3.2–3.6 mô tả kiến trúc, bước dữ liệu, hàm mất mát và quá trình tối ưu đúng như mã nguồn (`baselines/SOLAR_DualMamba/models.py`). Mục 3.7 so sánh v1 với v2 và nêu lý do của từng thay đổi. Mục 3.8 cho giả mã của lượt truyền thuận kèm kích thước tensor. Ký hiệu theo bảng trong `README.md`.

## 3.1. Phát biểu bài toán

### 3.1.1. Mô hình đo rời rạc

Ảnh cần tái tạo là $x\in\mathbb R^{H\times W}$ với $H=W=256$, biểu diễn hệ số suy giảm trên miền vuông $[-200,200]^2$ mm (điểm ảnh 1.5625 mm). Phép đo là biến đổi Radon rời rạc theo hình học chùm quạt:
$$
y = A x, \qquad y\in\mathbb R^{N_\theta\times N_s},\quad N_\theta=64,\ N_s=512 .
$$
Toán tử $A$ được xây dựng bằng ODL [@adler2017odl] với lõi chiếu ASTRA [@vanaarle2016astra]: nguồn cách tâm quay $D_{SO}=600$ mm, đầu thu phẳng cách tâm quay $D_{OD}=290$ mm (khoảng cách nguồn–đầu thu 890 mm), 512 kênh trải trên $[-480,480]$ mm, 64 góc chiếu phân bố đều trên cung quét $\Theta$. Khóa luận chỉ xét dữ liệu không nhiễu; nhiễu Poisson và Gauss đều đặt bằng 0 (mục 4.2).

Phép chiếu ngược có lọc (FBP) được dùng ở hai chỗ: làm ảnh khởi tạo và làm "cầu nối" từ miền sinogram sang miền ảnh trong bước dữ liệu. Trong mã, FBP là
$$
F = \sqrt2\,A^{*}G ,
$$
với $A^{*}$ là toán tử liên hợp của $A$ (phép chiếu ngược của ODL/ASTRA) và $G$ là bộ lọc ramp Ram-Lak theo trục đầu thu, cắt tần ở $0.9\,\xi_{\max}$ (`models.py:712-716`). Hệ số $\sqrt2$ là hằng số của cài đặt. Vì có bộ lọc $G$, $F$ **không** phải là toán tử liên hợp của $A$; mọi phương pháp mở cuộn trong khóa luận (LEARN, RegFormer, SOLAR) đều dùng $F$ ở vị trí này.

### 3.1.2. Hình học góc giới hạn

Ở chụp CT đầy đủ, nguồn quét một cung đủ để mọi đường thẳng qua vật được đo. Trong bài toán góc giới hạn (LA-CT), cung quét bị thu hẹp. Khóa luận xét hai cấu hình:

- **LA-90°:** $\Theta=[-45^\circ,45^\circ]$;
- **LA-120°:** $\Theta=[-60^\circ,60^\circ]$.

Cả hai đều dùng 64 góc chiếu, nên mật độ góc trên cung quét ở LA-90° dày hơn ở LA-120°; phần thiếu là do cung, không phải do số góc.

### 3.1.3. Khoảng trống trong miền Fourier

Theo định lý lát cắt Fourier và đối xứng Hermite (mục 2.1.2), với hình học song song, một cung quét có độ rộng $|\Theta|$ phủ một **nêm kép** gồm hai nêm đối đỉnh, mỗi nêm rộng $|\Theta|$, tổng cộng $2|\Theta|$ trên $360^\circ$ hướng của mặt phẳng tần số. Phần không đo được là $(180^\circ-|\Theta|)/180^\circ$, theo (2.4). Bảng 3.1 áp dụng công thức này cho hai cấu hình của khóa luận.

**Bảng 3.1.** Nêm kép đã đo và vùng khuyết trong miền Fourier của hai cấu hình (hình học song song, tương đương tại tâm quay).

| Cấu hình | Cung $\lvert\Theta\rvert$ | Nêm kép đã đo | Vùng khuyết | Tỷ lệ khuyết |
| :--- | :---: | :---: | :---: | :---: |
| LA-90° | 90° | 180°/360° | 180°/360° | 50 phần trăm |
| LA-120° | 120° | 240°/360° | 120°/360° (tức 60°/180°) | ≈ 33.3 phần trăm |

Các tỷ lệ trên là giá trị của hình học song song (tương đương tại tâm quay). Với chùm quạt, độ phủ góc tại mỗi điểm ảnh thay đổi theo vị trí của điểm, nên hai con số này được dùng như đặc trưng danh nghĩa của cấu hình chứ không phải độ phủ chính xác tại mọi điểm. Ký hiệu $P_\Omega$ là phép chiếu (trong miền Fourier) lên nêm kép đã đo và $P_\Omega^\perp=I-P_\Omega$ là phép chiếu lên vùng khuyết.

### 3.1.4. Không gian nhân của $A$

Mọi ảnh $n$ có phổ nằm hoàn toàn trong vùng khuyết đều cho phép chiếu (gần) bằng 0 trên cung đo, tức nằm trong (hoặc gần) không gian nhân $\mathcal N(A)=\{n: An=0\}$. Hai ảnh $x$ và $x+n$ với $n\in\mathcal N(A)$ khớp dữ liệu như nhau, nên ràng buộc dữ liệu đơn thuần không xác định được thành phần $P_\Omega^\perp x$. Ở dạng rời rạc, $A$ ánh xạ $256^2=65{,}536$ ẩn số vào $64\times512=32{,}768$ phép đo, nên $\dim\mathcal N(A)\ge 32{,}768$ (*suy ra* từ kích thước ma trận). Hệ quả cho thiết kế: phần ảnh nằm trong vùng khuyết phải đến từ tiên nghiệm học được, còn bước dữ liệu chỉ có thể điều chỉnh phần nằm trong nêm đã đo. Mục 3.4.3 cho thấy bước dữ liệu của SOLAR phân chia vai trò theo đúng hai phần này.

## 3.2. Tổng quan SOLAR v2-F

SOLAR v2-F là một mạng mở cuộn (unrolled) hai miền gồm ba khâu nối tiếp (Hình 3.1, mô tả bằng chữ):

1. **Nhánh sinogram Bi-Mamba theo trục góc** (mục 3.3): nhận $y$ và trả về $\hat y=y+\Delta_\phi(y)$ cùng kích thước 64×512. Nhánh này chạy **một lần**, trước các tầng.
2. **Khởi tạo vật lý** (mục 3.4.1): $x_0=x_{\rm FBP}$, ảnh FBP của $y$; đồng thời tính $F\hat y$ một lần để dùng trong mọi tầng.
3. **$K=8$ tầng mở cuộn** (mục 3.4): mỗi tầng $k$ gồm một khối điều hòa tiên nghiệm $R_{\theta_k}$ (Swin–CNN hai nhánh, trọng số riêng cho từng tầng) và một bước dữ liệu Gauss-Newton/CG trên phương trình chuẩn có trọng số ramp, với hệ số tắt dần $\mu_k$, 4 vòng CG và bộ chặn độ cong.

```
y (1,1,64,512) ──► nhánh sinogram Bi-Mamba ──► ŷ (1,1,64,512) ──► F ──► Fŷ (1,1,256,256)
                                                                           │
x_FBP (1,1,256,256) = x_0 ──► [tầng 0] ──► x_1 ──► ... ──► [tầng 7] ──► x_8 = ảnh tái tạo
                                   │
          tầng k: g_k = R_θk(x_k);  b_k = λ_k Fŷ + μ_k x_k − g_k;  giải (λ_k FA + μ_k I) x = b_k bằng 4 vòng CG
```
**Hình 3.1.** Sơ đồ khối SOLAR v2-F (bản chữ; hình vẽ chính thức sẽ bổ sung khi chuyển định dạng).

Các siêu tham số kiến trúc được tóm tắt trong Bảng 3.2.

**Bảng 3.2.** Siêu tham số kiến trúc của SOLAR v2-F (từ `scripts/train_solar_v2f_90.sh` và giá trị mặc định trong `models.py`).

| Thành phần | Giá trị |
| :--- | :--- |
| Số tầng $K$ | 8, khối điều hòa riêng cho từng tầng (untied) |
| Vòng CG mỗi tầng $n_{\rm cg}$ | 4 |
| Bộ chặn độ cong | bật, $\eta=0.5$ |
| Kênh đặc trưng | 48 (cả hai nhánh) |
| Khối Bi-Mamba trong nhánh sinogram | 2; $d_{\rm inner}=96$, $d_{\rm state}=16$, tích chập nhân quả độ dài 4 |
| Bộ quét | nhân CUDA `selective_scan_fn` (`scan_impl=cuda`) |
| Cửa sổ attention | 8×8, 4 đầu, tỷ lệ MLP 2, không dịch cửa sổ |
| Hệ số $\lambda_k,\mu_k$ | $\mathrm{softplus}(\cdot)+10^{-4}$, khởi tạo thô 0.54 và −2.25 |
| Loss sinogram | mục tiêu $y^\star=Ax_{\rm gt}$, sai số tương đối, $w_s=0.1$ |
| Tổng tham số | 839,881 (`hpc-uit:241140`, `hpc-uit:242359`) |

## 3.3. Nhánh sinogram Bi-Mamba theo trục góc

### 3.3.1. Kiến trúc

Nhánh sinogram (`SinogramMambaRestorationNet`, `models.py:278-311`) gồm:

1. một tích chập 3×3 nâng 1 kênh lên 48 kênh, theo sau là LeakyReLU (hệ số 0.2);
2. hai khối `AngularSinogramMambaBlock`;
3. một tích chập 3×3 hạ 48 kênh về 1 kênh, cho phần dư $\Delta_\phi(y)$; đầu ra $\hat y=y+\Delta_\phi(y)$.

Mỗi khối Bi-Mamba (`models.py:38-238`) xử lý đặc trưng $f\in\mathbb R^{48\times64\times512}$ như sau:

- tích chập $1\times3$ dọc trục đầu thu, GroupNorm (4 nhóm), SiLU;
- sắp lại thành $512$ chuỗi (một chuỗi cho mỗi kênh đầu thu), mỗi chuỗi dài $V=64$ theo trục góc, chuẩn hóa LayerNorm;
- chiếu tuyến tính $48\to2\times96$ thành nhánh dữ liệu $u$ và nhánh cổng $z$;
- quét xuôi trên $u$ và quét ngược trên $u$ đảo chiều (hai bộ tham số riêng);
- gộp $(h^{\rm fwd}+h^{\rm bwd})\odot\mathrm{SiLU}(z)$, chiếu $96\to48$, sắp lại về $48\times64\times512$ và cộng phần dư với đầu vào của khối.

Mỗi lượt quét là một mô hình không gian trạng thái chọn lọc theo Mamba [@gu2023mamba]. Với một chuỗi, một kênh $d\in\{1..96\}$ và trạng thái $n\in\{1..16\}$:
$$
\tilde u=\mathrm{SiLU}\big(\mathrm{DWConv1d}_{4}(u)\big),\quad
[\tilde\delta,B,C]=\mathrm{Linear}(\tilde u),\quad
\Delta=\mathrm{softplus}\big(\mathrm{Linear}(\tilde\delta)\big),\quad
A_{\rm s}=-\exp(A_{\log}),
$$
$$
h_v=\exp(\Delta_vA_{\rm s})\odot h_{v-1}+\Delta_vB_v\tilde u_v,\qquad
o_v=\langle C_v,h_v\rangle+D\,\tilde u_v,\qquad v=1,\dots,64 .
$$
Ở đây $A_{\rm s}$ là ma trận trạng thái của khối Mamba (ký hiệu riêng để không nhầm với toán tử chiếu $A$). Phép rời rạc hóa dùng dạng mũ cho $A_{\rm s}$ và dạng Euler cho $B$, đúng như vòng lặp Python của v1 (`models.py:164-187`).

**Bộ quét CUDA.** v2 thay vòng lặp Python bằng nhân `selective_scan_fn` của thư viện `mamba_ssm` (`models.py:147-162`), gọi với `delta_softplus=False` (softplus đã áp dụng), `delta_bias=None` và `z=None` (cổng SiLU áp dụng bên ngoài). Hai cách cài đặt dùng cùng một công thức truy hồi; thay đổi này không thêm tham số. Kiểm tra tương đương trên GPU (`hpc-uit:221520`, H200 MIG 1g.18gb):

- mức khối ($B_{\rm eff}=64$, $V=64$, $d_{\rm inner}=96$, $d_{\rm state}=16$): sai lệch tương đối lớn nhất của đầu ra $1.957\times10^{-7}$ và của gradient $3.455\times10^{-7}$, đạt ngưỡng đã đặt trước;
- mức mô hình (checkpoint v1 90°, 4 lát validation): $|\Delta\mathrm{PSNR}|$ lớn nhất $0.000328$ dB, đạt ngưỡng $0.001$ dB; sai lệch $\ell_2$ tương đối lớn nhất $1.299\times10^{-4}$, **vượt nhẹ** ngưỡng $10^{-4}$ đặt trước. Sai lệch float32 cỡ $2\times10^{-7}$ ở khối Mamba được khuếch đại qua 8 tầng × 4 vòng CG trên cặp toán tử `astra_cuda`.

Như vậy hai bộ quét tương đương ở mức PSNR, nhưng không trùng nhau từng bit. Lợi ích của bộ quét CUDA là thời gian: trên cùng kiến trúc v1, thời gian mỗi epoch dự phóng giảm từ 79.38 xuống 56.46 phút và đỉnh VRAM huấn luyện giảm từ 5386.24 MB xuống 3110.24 MB (`hpc-uit:222568`, 200 bước, H200 MIG 2g.35gb).

### 3.3.2. Vai trò và giới hạn của nhánh

Đầu vào và đầu ra của nhánh đều là 64 góc chiếu **trong** cung đo: nhánh không dự đoán góc chiếu nằm ngoài cung, và không "ngoại suy" sinogram. Hơn nữa, $\hat y$ chỉ đi vào mô hình qua $F\hat y$ trong vế phải $b_k$ (mục 3.4.2). Theo phân tích ở mục 3.4.3, thành phần này chủ yếu tác động lên phần ảnh trong nêm đã đo, không lấp được vùng khuyết. Nhánh cũng chỉ chạy một lần trước các tầng, nên tương tác giữa hai miền là một chiều (sinogram → ảnh), khác với Learned Primal-Dual [@adler2018learned], nơi hai miền luân phiên ở mọi tầng.

Ở v2, nhánh được giao một nhiệm vụ vật lý xác định: biến $y$ thành sinogram mà chính toán tử của mô hình sinh ra từ ảnh chuẩn, $y^{\star}=Ax_{\rm gt}$. Hai sinogram này khác nhau vì $y$ được mô phỏng từ ảnh gốc trên lưới 512×512, còn $A$ của mô hình làm việc trên lưới 256×256. Sai lệch đo được là $\varepsilon=\|y-Ax_{\rm gt}\|/\|Ax_{\rm gt}\|\approx0.00453$ trung bình trên 32 lát huấn luyện ở 90° và $0.00421$ ở 120° (`hpc-uit:221520`). Đây là phần duy nhất trong cung đo mà nhánh có thể học để hiệu chỉnh một cách hợp lệ.

**Đóng góp đo được (trên v1).** Nghiên cứu bóc tách được thực hiện trên v1, không trên v2-F (mục 4.8). Trên v1 ở 90°, bỏ toàn bộ nhánh sinogram (abl-a) làm PSNR thay đổi $-0.1339\pm0.1753$ dB, chỉ 1/4 bệnh nhân có PSNR cao hơn khi bỏ nhánh (`hpc-uit:141770` so với `hpc-uit:136448`), và SSIM thay đổi $-0.0004\pm0.0042$ (`hpc-uit:276245`). Đóng góp đo được của nhánh trên v1 vì vậy nhỏ, cùng bậc với độ lệch chuẩn giữa bệnh nhân. Vì v2 đổi mục tiêu loss của nhánh, con số này không chuyển trực tiếp sang v2-F; đóng góp của nhánh trong v2-F chưa được đo riêng. Kết quả đầy đủ của các biến thể ablation, kể cả abl-c (thay Bi-Mamba bằng tích chập), ở mục 5.6.

## 3.4. Các tầng mở cuộn

### 3.4.1. Khởi tạo vật lý

Ảnh khởi tạo $x_0=x_{\rm FBP}$ là ảnh FBP (Ram-Lak, cắt tần 0.9, nhân $\sqrt2$) của $y$, được tính trên lưới 512×512 khi sinh bộ đệm dữ liệu rồi đổi kích thước về 256×256 (`data/aapm/CTSlice_Provider_LA.py:359-377`). Ảnh này cũng chính là đầu ra của phương pháp FBP trong các bảng so sánh. Trước vòng lặp, mô hình tính $d=F\hat y$ một lần (`models.py:742`) và dùng lại $d$ ở mọi tầng.

### 3.4.2. Khối điều hòa tiên nghiệm $R_{\theta_k}$

Mỗi tầng $k$ có một khối `RegFormerDualBranchRegularizer` riêng (`models.py:504-533`, `:642-655`), gồm:

- tích chập nông 3×3 ($1\to48$ kênh) với LeakyReLU;
- **nhánh cục bộ**: khối dư gồm ba tích chập 3×3 (48 kênh);
- **nhánh phi cục bộ**: một khối Swin dạng cửa sổ [@liu2021swin] (W-MSA trong cửa sổ 8×8, 4 đầu, độ lệch vị trí tương đối, MLP tỷ lệ 2). Cài đặt này **không** dịch cửa sổ giữa các tầng; thông tin vẫn được trộn giữa các cửa sổ qua các tích chập, lớp hợp nhất và bước dữ liệu toàn cục;
- **hợp nhất**: ghép 96 kênh, tích chập 1×1 ($96\to48$), LeakyReLU, tích chập 3×3 ($48\to1$).

Đầu ra $g_k=R_{\theta_k}(x_k)\in\mathbb R^{256\times256}$ đóng vai trò một bước hiệu chỉnh kiểu gradient của tiên nghiệm. Mỗi khối có 87,781 tham số (*suy ra* từ mã, `cost-table-T4.3.md` §3.1). Kiến trúc khối trùng với khối điều hòa của RegFormer trong kho mã [@xia2022regformer].

### 3.4.3. Bước dữ liệu Gauss-Newton/CG trên phương trình chuẩn có trọng số ramp

Tại tầng $k$, mô hình lập vế phải
$$
b_k=\lambda_k\,F\hat y+\mu_k\,x_k-R_{\theta_k}(x_k)
$$
(`models.py:765`) và giải gần đúng hệ tuyến tính
$$
H_k\,x=b_k,\qquad H_k=\lambda_k\,FA+\mu_k I=\lambda_k\sqrt2\,A^{*}GA+\mu_kI, \tag{3.1}
$$
bằng $n_{\rm cg}=4$ vòng gradient liên hợp (CG) [@hestenes1952cg], xuất phát từ $x_k$; nghiệm sau 4 vòng là $x_{k+1}$ (`models.py:343-390`, `:768-775`).

**Diễn giải.** Gọi $c>0$ là hằng số sao cho $A^{*}=c\,A^{\mathsf T}$ trong tích vô hướng Euclid trên mảng điểm ảnh (hai không gian của ODL có trọng số ô hằng), và đặt $W=\sqrt2\,c\,G$. Khi đó $F=A^{\mathsf T}W$ và $FA=A^{\mathsf T}WA$. Với giả thiết $A^{*}$ đúng là chuyển vị (nhân hằng số) của $A$, nghiệm chính xác của (3.1) là điểm cực tiểu của
$$
\Phi_k(x)=\frac{\lambda_k}{2}\,\big\|Ax-\hat y\big\|_{W}^{2}+\frac{\mu_k}{2}\,\Big\|x-\Big(x_k-\tfrac{1}{\mu_k}R_{\theta_k}(x_k)\Big)\Big\|_2^{2},
\qquad \|r\|_W^2=r^{\mathsf T}Wr .
$$
Mỗi tầng do đó là một bước tách tiến–lùi (forward-backward, proximal-gradient):

1. một bước tường minh $z_k=x_k-R_{\theta_k}(x_k)/\mu_k$ theo tiên nghiệm, với cỡ bước $1/\mu_k$;
2. ánh xạ proximal của số hạng dữ liệu bình phương tối thiểu có trọng số ramp $W$, tính gần đúng bằng CG.

Số hạng dữ liệu là hàm bậc hai của $x$, nên hệ phương trình chuẩn Gauss-Newton của nó ($A^{\mathsf T}WA$, cộng số hạng proximal $\mu_kI$) chính là (3.1). Vì thế chúng tôi gọi khâu này là *bước dữ liệu Gauss-Newton/CG trên phương trình chuẩn có trọng số ramp*. Đây **không** phải một bước bậc hai trên toàn bộ hàm mục tiêu: $R_{\theta_k}$ không được lấy đạo hàm, và CG chỉ chạy 4 vòng. Toán tử $FA$ cũng khác toán tử chuẩn thông thường $A^{*}A$, vì $F$ chứa bộ lọc ramp. Lược đồ "tiên nghiệm học được + khối CG nhất quán dữ liệu" tương tự MoDL [@aggarwal2019modl]; khác biệt ở đây là trọng số ramp $W$ và tiên nghiệm không dùng chung giữa các tầng.

**Phân vùng theo dải tần (lập luận heuristic).** Với dữ liệu song song liên tục, $\sqrt2A^{*}GA$ xấp xỉ một bội của $P_\Omega$ ở các tần số dưới ngưỡng cắt. Khi đó, trong nêm đã đo, nghiệm của (3.1) bị kéo về dữ liệu với trọng số gần 1 (khi $\lambda_k \gamma\gg\mu_k$, $\gamma$ là hệ số khuếch đại của $M$ trên dải đo). Trong vùng khuyết, $H_k\approx\mu_kI$, nên $x_{k+1}\approx z_k$: chỉ tiên nghiệm tác động, với cỡ bước $1/\mu_k$. Bước CG do đó hoạt động như một phép chiếu mềm lên không gian nhân, gần với ý tưởng học không gian nhân [@schwab2019nullspace]. Đây là lập luận gần đúng (bỏ qua độ phóng đại của chùm quạt và rời rạc hóa), không phải kết quả đo. Phép đo thương Rayleigh $q(x)=\langle x,Mx\rangle/\|x\|^2$ trên GPU ở 90° phù hợp về định tính với lập luận này: $q=1.315$ cho vectơ trong dải đo và $q=0.184$ cho vectơ trong vùng khuyết (`hpc-uit:221520`).

**Tính đối xứng và bộ chặn độ cong.** Trong số học chính xác và với cặp chiếu/chiếu ngược khớp nhau, $G$ đối xứng nửa xác định dương. Lý do: $G$ là khối con chính của một ma trận vòng thực có trị riêng $\hat g(\xi)\ge0$. Khi đó $M=FA=A^{\mathsf T}WA$ đối xứng nửa xác định dương và $H_k$ xác định dương với $\lambda_{\min}(H_k)\ge\mu_k$. Tuy nhiên, khi chạy trên GPU (`astra_cuda`), phép chiếu và phép chiếu ngược là hai cách rời rạc hóa khác nhau. Độ bất đối xứng đo được
$$
\rho(x,y)=\frac{|\langle Mx,y\rangle-\langle x,My\rangle|}{\tfrac12(\|Mx\|\|y\|+\|x\|\|My\|)}
$$
đạt giá trị lớn nhất $0.00284$ ở 90° và $0.00278$ ở 120° trên GPU, so với không quá $2.09\times10^{-8}$ trên CPU (`hpc-uit:221520`). Vì vậy khóa luận **không** khẳng định (3.1) là hệ đối xứng xác định dương khi huấn luyện. CG được dùng như một lớp giải 4 bước cố định, khả vi, huấn luyện đầu–cuối, và không có bảo đảm hội tụ. Phép lặp lũy thừa dịch chuyển cho trị riêng nhỏ nhất dương ($+0.000144$ ở 90°, $+0.000113$ ở 120°, `hpc-uit:221520`), nhưng điều đó không thay cho tính đối xứng.

Để mọi bước CG luôn xác định và hữu hạn, v2 thêm bộ chặn độ cong (`models.py:364-377`):
$$
\kappa_j=\max\big(p_j^{\mathsf T}H_kp_j,\ \eta\,\mu_k\|p_j\|^2\big),\qquad \eta=0.5,\qquad
\alpha_j=\frac{\|r_j\|^2}{\kappa_j+10^{-7}} .
$$
Nếu $H_k$ đối xứng xác định dương thì $p^{\mathsf T}H_kp\ge\mu_k\|p\|^2>\eta\mu_k\|p\|^2$, nên bộ chặn không bao giờ kích hoạt và kết quả trùng với CG thường. Bộ đếm cho thấy bộ chặn không kích hoạt lần nào trong epoch cuối (epoch 29) của v2-F 90°: 0 trên 262,976 lần kiểm tra khi huấn luyện và 0 trên 4,256 lần khi validation (`hpc-uit:242359`). Bộ đếm của các epoch trước nằm trong log TensorBoard chưa được đồng bộ về máy cục bộ, nên khóa luận chỉ báo cáo epoch 29. Điều kiện dừng sớm $\|r\|^2<10^{-6}$ (`models.py:383`) không xảy ra lần nào trong các lần kiểm tra đã ghi: mọi tầng đều chạy đủ 4 vòng CG (`cost-table-T4.3.md` §3.2).

**Mức hội tụ của 4 vòng CG.** Với hệ số $\lambda_k,\mu_k$ đã học của v1 và vế phải thực trên 8 lát validation, phần dư tương đối $\|r_4\|/\|b\|$ tại tầng 0 có trung bình 0.0437 ở 90° và 0.0383 ở 120° (`hpc-uit:221520`). Như vậy 4 vòng CG là một lời giải không chính xác của (3.1). Số liệu này đo trên tham số của v1; với v2-F chưa có phép đo tương ứng.

### 3.4.4. Hệ số theo tầng và trọng số không dùng chung

Mỗi tầng có hai hệ số vô hướng học được:
$$
\lambda_k=\mathrm{softplus}(\varrho_k)+10^{-4},\qquad \mu_k=\mathrm{softplus}(\nu_k)+10^{-4},
$$
khởi tạo $\varrho_k=0.54$ và $\nu_k=-2.25$, tức $\lambda_k\approx0.9993$ và $\mu_k\approx0.1003$ lúc bắt đầu (*suy ra*; `models.py:673-678`, `:758-759`). Ở v1, cả 8 tầng dùng chung **một** khối điều hòa, chỉ $\lambda_k,\mu_k$ thay đổi theo tầng. Ở v2-F, mỗi tầng có khối $R_{\theta_k}$ riêng, khởi tạo độc lập (`--untie_regularizer true`).

Bảng 3.3 cho số tham số của ba cấu hình.

**Bảng 3.3.** Số tham số (*suy ra* từ mã và khớp với log).

| Cấu hình | Nhánh sinogram | Khối điều hòa | $\lambda_k,\mu_k$ | Tổng | Nguồn |
| :--- | ---: | ---: | ---: | ---: | :--- |
| v1 ($K=8$, dùng chung) | 137,617 | 1 × 87,781 | 16 | 225,414 | `hpc-uit:222568` |
| v2-F ($K=8$, riêng) | 137,617 | 8 × 87,781 | 16 | 839,881 | `hpc-uit:241140` |
| v2-P ($K=14$, riêng) | 137,617 | 14 × 87,781 | 28 | 1,366,579 | `hpc-uit:241755` |

Việc bỏ dùng chung trọng số tăng số tham số lên 3.73 lần so với v1; v2-F do đó không còn là mô hình "nhẹ" theo nghĩa chia sẻ trọng số.

### 3.4.5. Số lần gọi toán tử

Mỗi lượt truyền thuận của v2-F gọi $F$ một lần trước vòng lặp, và mỗi tầng gọi $(1+n_{\rm cg})$ cặp $(A,F)$: một cặp cho phần dư ban đầu và một cặp cho mỗi vòng CG. Tổng cộng có $A=8\times5=40$ và $F=1+40=41$ lần gọi (81 lần). Khi huấn luyện, mô hình gọi thêm một lần $A$ (không lấy gradient) để tính $y^\star$ (*đếm từ mã*, khớp bộ đếm trong log `hpc-uit:241140`, `hpc-uit:242359`; `cost-table-T4.3.md` §3.2). Trong cài đặt hiện tại, mỗi lần gọi đi qua `OperatorModule` của ODL, nên dữ liệu được chép GPU → NumPy → ASTRA → GPU. Đây là một phần chi phí thời gian được thảo luận ở mục 5.7.

## 3.5. Hàm mất mát

Hàm mất mát cho một mẫu huấn luyện là
$$
\mathcal L=\underbrace{\frac{1}{HW}\big\|x_K-x_{\rm gt}\big\|_2^2}_{\mathcal L_{\rm img}}
+w_s\,\underbrace{\frac{\|\hat y-y^{\star}\|_2^2}{\|y^{\star}\|_2^2+10^{-8}}}_{\mathcal L_s},
\qquad y^{\star}=Ax_{\rm gt},\quad w_s=0.1 , \tag{3.2}
$$
lấy trung bình trên lô (`models.py:779-791`, `:839-859`). $y^\star$ được tính không lấy gradient. Gradient của $\mathcal L_s$ chỉ đi vào nhánh sinogram, còn gradient của $\mathcal L_{\rm img}$ đi qua toàn bộ mô hình (kể cả nhánh sinogram, qua $F\hat y$). Dạng tương đối của $\mathcal L_s$ không phụ thuộc thang đo của sinogram. Ở v1, $\mathcal L_s$ là MSE tuyệt đối với mục tiêu $y$, trong khi tích phân đường có độ lớn cỡ hàng chục ($\max|y|=291.59$, trung bình $|y|=61.41$ ở 90°, `hpc-uit:221520`); với thang đo đó, số hạng này kéo $\Delta_\phi$ về 0. Validation và test không tính $\mathcal L_s$. Khi so sánh với baseline, chỉ dùng $\mathcal L_{\rm img}$ (log `loss_img`), vì `train_loss` trong log đã gồm $w_s\mathcal L_s$.

## 3.6. Tối ưu hóa

**Bảng 3.4.** Thiết lập tối ưu hóa của SOLAR v2-F.

| Mục | Giá trị (`models.py:890-916`, `train_solar_dualmamba_la.py`, `scripts/train_solar_v2f_90.sh`) |
| :--- | :--- |
| Bộ tối ưu | AdamW [@loshchilov2019adamw], lr ban đầu $10^{-4}$, weight decay $10^{-4}$ cho mọi tham số (`--no_wd_on_scalars false`) |
| Lịch học | cosine annealing [@loshchilov2017sgdr] một chu kỳ, $T_{\max}=E=30$ epoch, lr tối thiểu $10^{-5}$, cập nhật theo epoch |
| Số epoch, lô | $E=30$ (epoch 0..29), batch 1 |
| Độ chính xác | FP32; không cắt gradient |
| Seed | 42 (`pl.seed_everything(42, workers=True)`) |
| Chọn checkpoint | `val_psnr` tốt nhất trên L110 với dải động theo từng lát (`--val_metric_range gt_minmax`), lưu 1 checkpoint tốt nhất và `last.ckpt` (chỉ để chạy tiếp) |

Lịch học của SOLAR khác các baseline trong kho mã (Adam, cosine với $T_{\max}=5$ cố định, tức tuần hoàn sau mỗi 10 epoch); xem mục 4.5.

## 3.7. Từ v1 đến v2

SOLAR v1 là cấu hình gốc được huấn luyện và kiểm thử trong cùng chiến dịch 55 bệnh nhân. Trên tập test, ở 120°, v1 đạt PSNR $33.1607\pm1.7929$ dB, thấp hơn LEARN ($34.8805\pm1.9183$ dB) và RegFormer ($34.8671\pm2.0487$ dB) trên cả 4 bệnh nhân (`hpc-uit:142523`). Phân tích nguyên nhân (`rootcause-architecture.md`) dẫn đến một gói thay đổi gồm năm hạng mục. Cả hai ứng viên v2 cùng dùng gói này và chỉ khác nhau ở $K$.

**Bảng 3.5.** Công tắc cấu hình của v1, v2-F và v2-P (`solar-v2-proposal.md` §3; giá trị khớp với `scripts/train_solar_v2f_90.sh:133-167`).

| Công tắc | v1 | v2-F | v2-P | Lý do thay đổi |
| :--- | :---: | :---: | :---: | :--- |
| `--n_iterations` ($K$) | 8 | 8 | 14 | v2-P kiểm tra giả thuyết về độ sâu: hai baseline mạnh nhất đều có 14 tầng riêng trọng số |
| `--untie_regularizer` | false | true | true | v1 dùng một khối điều hòa (87,781 tham số) cho cả 8 tầng; khối không biết mình ở tầng nào, chỉ $\lambda_k,\mu_k$ đổi theo tầng. Giả thuyết: thiếu dung lượng là nguyên nhân chính của khoảng cách ở 120° |
| `--cg_iters` | 4 | 4 | 4 | giữ nguyên là 4, không được khảo sát lại: ablation (b) trên v1 (thay CG bằng một bước gradient, bỏ đồng thời cỡ bước theo tầng) làm giảm PSNR nhiều nhất ở 90°; phần dư tương đối sau 4 vòng là 0.0437 (90°) và 0.0383 (120°) (`hpc-uit:221520`, mục 3.4.3); chưa thử 3 hoặc 5 vòng |
| `--scan_impl` | python | cuda | cuda | vòng lặp Python 64 bước chiếm khoảng một phần ba thời gian epoch (*suy ra* từ mô hình chi phí); nhân CUDA cùng công thức truy hồi giải phóng thời gian cho các thay đổi khác |
| `--sino_target` | measured ($y$) | consistent ($Ax_{\rm gt}$) | consistent | mục tiêu của v1 chính là đầu vào của nhánh, nên lời giải tầm thường $\Delta_\phi=0$ là tối ưu cho số hạng này; mục tiêu mới cho nhánh một nhiệm vụ xác định (bù sai lệch toán tử $\varepsilon$) |
| `--sino_loss_norm` | abs | rel | rel | MSE tuyệt đối trên tích phân đường cỡ hàng chục lấn át $\mathcal L_{\rm img}$ và kéo $\Delta_\phi\to0$; dạng tương đối bất biến theo thang đo |
| `--sino_loss_weight` ($w_s$) | 0.1 | 0.1 | 0.1 | không đổi |
| `--val_metric_range` | unit | gt_minmax | gt_minmax | v1 chọn checkpoint theo PSNR với `data_range=1.0`, khác độ đo test và độ đo validation của baseline; v2 dùng đúng độ đo test |
| `--cg_curv_guard` ($\eta$) | false | true (0.5) | true (0.5) | v1 không chặn $p^{\mathsf T}Hp$; cặp toán tử CUDA không đối xứng chính xác ($\rho_{\max}=0.00284$, `hpc-uit:221520`) |
| `--no_wd_on_scalars` | false | false | false | hiệu ứng *suy ra* không đáng kể (hệ số co 0.9986 sau 30 epoch); giữ như v1 |
| Còn lại | AdamW, lr $10^{-4}\to10^{-5}$ cosine theo $E$, wd $10^{-4}$, batch 1, MSE, seed 42, $E=30$ | như v1 | như v1 | |

Ba điểm cần nói rõ khi đọc Bảng 3.5:

1. **v2 − v1 là một gói thay đổi, không phải thí nghiệm một yếu tố.** Bộ quét CUDA tương đương về số học (mục 3.3.1), nên nó chủ yếu thay đổi thời gian. Các thay đổi còn lại (bỏ dùng chung trọng số, mục tiêu sinogram mới, độ đo validation, bộ chặn độ cong) được áp dụng cùng lúc và **không** được bóc tách riêng trên v2. Do đó chênh lệch v2-F − v1 ở mục 5.4.1 không được quy cho riêng một thành phần nào. Riêng phần của nhánh sinogram có một cận tham khảo từ abl-a trên v1 (mục 3.3.2), nhưng đó là phép đo trên v1.
2. **v2-P và v2-F chỉ khác nhau ở $K$.** Việc chọn giữa chúng (và v1) theo quy tắc tiền đăng ký chỉ dùng validation (mục 4.7). v2-P không được đánh giá trên tập test.
3. **Một số mô tả cũ không khớp với mã và không được dùng trong khóa luận:** nhánh sinogram "ngoại suy góc khuyết"; Hessian "$\lambda A^{\mathsf T}A+\mu I$" với "toán tử liên hợp"; bước CG là bộ giải "bậc hai" cho toàn bộ hàm mục tiêu với "hội tụ siêu tuyến tính"; "đối xứng xác định dương nghiêm ngặt", "không NaN tuyệt đối"; "khoảng 150K tham số"; cửa sổ Swin "giam" vệt nhiễu (`solar-v2-proposal.md` §8).

## 3.8. Giả mã

Thuật toán 3.1 mô tả lượt truyền thuận của SOLAR v2-F cho một lát cắt (batch $B=1$), kèm kích thước tensor. Thuật toán 3.2 là một lượt quét chọn lọc dùng ở dòng 6.

```
Thuật toán 3.1. Lượt truyền thuận của SOLAR v2-F
Vào : y      ∈ R^{1×1×64×512}   sinogram đo (64 góc chiếu, 512 kênh)
      x_FBP  ∈ R^{1×1×256×256}  ảnh FBP khởi tạo
Tham số: K = 8, n_cg = 4, η = 0.5; θ_0..θ_7 (khối điều hòa riêng), ϱ_k, ν_k, φ (nhánh sinogram)
Ra  : x_K    ∈ R^{1×1×256×256}, ŷ ∈ R^{1×1×64×512}

    ── Nhánh sinogram (chạy một lần) ──
 1: f ← LeakyReLU_0.2(Conv3×3_{1→48}(y))                         ▷ (1,48,64,512)
 2: for blk = 1, 2 do                                            ▷ 2 khối Bi-Mamba
 3:     g ← SiLU(GroupNorm_4(Conv1×3_{48→48}(f)))                ▷ (1,48,64,512)
 4:     s ← LayerNorm(reshape(g))                                ▷ (512,64,48): 512 chuỗi, độ dài 64
 5:     [u, z] ← Linear_{48→192}(s)                              ▷ u, z: (512,64,96)
 6:     o_fwd ← Scan_fwd(u);  o_bwd ← flip(Scan_bwd(flip(u)))    ▷ (512,64,96), Thuật toán 3.2
 7:     f ← f + reshape(Linear_{96→48}((o_fwd + o_bwd) ⊙ SiLU(z)))  ▷ (1,48,64,512)
 8: ŷ ← y + Conv3×3_{48→1}(f)                                    ▷ (1,1,64,512)
    ── Cầu nối và khởi tạo ──
 9: d ← F ŷ                                                      ▷ (1,1,256,256); 1 lần gọi F
10: x_0 ← x_FBP
    ── K tầng mở cuộn ──
11: for k = 0, …, K−1 do
12:     λ_k ← softplus(ϱ_k) + 1e−4;  μ_k ← softplus(ν_k) + 1e−4  ▷ vô hướng
13:     g_k ← R_{θ_k}(x_k)                                       ▷ (1,1,256,256)
14:     b_k ← λ_k d + μ_k x_k − g_k                              ▷ (1,1,256,256)
15:     x ← x_k;  r ← b_k − (λ_k F(A x) + μ_k x);  p ← r         ▷ 1 A + 1 F
16:     for j = 1, …, n_cg do
17:         q ← λ_k F(A p) + μ_k p                               ▷ 1 A + 1 F; (1,1,256,256)
18:         κ ← max(⟨p, q⟩, η μ_k ‖p‖²)                          ▷ bộ chặn độ cong
19:         α ← ‖r‖² / (κ + 1e−7)
20:         x ← x + α p;  r' ← r − α q
21:         if ‖r'‖² < 1e−6 then break                           ▷ không xảy ra trong các log đã ghi
22:         β ← ‖r'‖² / (‖r‖² + 1e−7);  p ← r' + β p;  r ← r'
23:     x_{k+1} ← x
24: return x_K, ŷ
```

```
Thuật toán 3.2. Một lượt quét chọn lọc Scan(u), u ∈ R^{B_eff×V×96}, B_eff = 512·B, V = 64
 1: ũ ← SiLU(DWConv1d_{k=4, nhân quả}(u))                        ▷ (B_eff,64,96)
 2: [δ̃, B_v, C_v] ← Linear_{96→96+16+16}(ũ)                      ▷ δ̃: (B_eff,64,96); B_v, C_v: (B_eff,64,16)
 3: Δ ← softplus(Linear_{96→96}(δ̃));  A_s ← −exp(A_log)          ▷ Δ: (B_eff,64,96); A_s: (96,16)
 4: h_0 ← 0                                                      ▷ (B_eff,96,16)
 5: for v = 1, …, 64 do                                          ▷ nhân CUDA selective_scan_fn tính cùng truy hồi
 6:     h_v ← exp(Δ_v A_s) ⊙ h_{v−1} + Δ_v B_v ũ_v
 7:     o_v ← ⟨C_v, h_v⟩ + D ⊙ ũ_v                               ▷ (B_eff,96)
 8: return o = (o_1, …, o_64)                                    ▷ (B_eff,64,96)
```

Thuật toán 3.1 đúng với mã khi `ablate='none'` và `untie_regularizer=True`. Với v1, dòng 13 dùng chung một $R_\theta$ cho mọi $k$, dòng 18 không có bộ chặn, và Thuật toán 3.2 chạy bằng vòng lặp Python.
