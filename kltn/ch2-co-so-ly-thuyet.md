# Chương 2. Cơ sở lý thuyết và các công trình liên quan

<!--
Nguồn (run 20261206-thesis-writing, W5): bản nháp công trình liên quan của W1
(.lab/20261206-thesis-writing/lit/related-work.md, giữ nguyên trích dẫn và cách mô tả baseline),
proposal.md Phần 2 §2.2 (đã làm sạch: bỏ các khẳng định không có nguồn), và refs.bib đã kiểm chứng
(.lab/20261206-thesis-writing/lit/citation-ledger.md). Chương này không chứa số liệu thực nghiệm.
-->

Chương này trình bày nền tảng mà các chương sau dựa vào. Mục 2.1 nêu vật lý của CT góc giới hạn: biến đổi Radon, định lý lát cắt Fourier, nêm khuyết trong miền tần số, tính khả kiến vi địa phương và không gian nhân. Mục 2.2 trình bày tối ưu hóa mở cuộn và hai cách hiện thực bước nhất quán dữ liệu: bước gradient và bước giải hệ phương trình chuẩn bằng gradient liên hợp (CG). Mục 2.3 giới thiệu các mô hình chuỗi được dùng làm tiên nghiệm: attention theo cửa sổ (Swin) và mô hình không gian trạng thái chọn lọc (Mamba). Mục 2.4 tổng quan các công trình liên quan, và mục 2.5 nêu khoảng trống nghiên cứu cùng vị trí của khóa luận. Mô hình đo rời rạc, hình học cụ thể và các tỷ lệ khuyết của hai cấu hình thực nghiệm được phát biểu ở mục 3.1; chương này chỉ nêu phần lý thuyết chung và dẫn chiếu tới đó. Ký hiệu theo bảng trong `README.md`.

## 2.1. Vật lý của CT góc giới hạn

### 2.1.1. Biến đổi Radon và điều kiện đủ dữ liệu

Trong mục này, ảnh $x$ được xem là một hàm liên tục trên $\mathbb R^2$, biểu diễn hệ số suy giảm tuyến tính và có giá compact. Ký hiệu $\boldsymbol e_\theta=(\cos\theta,\sin\theta)$ là vectơ đơn vị theo hướng $\theta$ và $\boldsymbol e_\theta^{\perp}=(-\sin\theta,\cos\theta)$. Với hình học chùm song song, phép đo tại góc $\theta$ và vị trí đầu thu $s$ là tích phân đường của $x$ dọc theo đường thẳng $\{\mathbf r:\mathbf r\cdot\boldsymbol e_\theta=s\}$:
$$
(\mathcal R x)(\theta,s)=\int_{\mathbb R}x\big(s\,\boldsymbol e_\theta+t\,\boldsymbol e_\theta^{\perp}\big)\,dt . \tag{2.1}
$$
Ánh xạ $\mathcal R$ là biến đổi Radon [@radon1986translation; @kak2001principles; @natterer2001mathematics]. Vì $(\mathcal Rx)(\theta+180^\circ,s)=(\mathcal Rx)(\theta,-s)$, dữ liệu chùm song song trên một cung $180^\circ$ đã chứa mọi tích phân đường. Với chùm quạt, mỗi tia có một góc lệch so với tia trung tâm, nên một tập dữ liệu đầy đủ tối thiểu cần cung quét bằng $180^\circ$ cộng góc quạt [@parker1982optimal].

Khóa luận dùng hình học chùm quạt rời rạc. Mô hình đo rời rạc $y=Ax$, toán tử $A$, phép chiếu ngược có lọc $F=\sqrt2\,A^{*}G$ và các tham số hình học được phát biểu ở mục 3.1.1 và mục 4.2. Phần còn lại của mục 2.1 dùng mô hình song song liên tục để giải thích cấu trúc của bài toán.

### 2.1.2. Định lý lát cắt Fourier và đối xứng Hermite

Dùng quy ước biến đổi Fourier $\hat x(\boldsymbol\xi)=\int_{\mathbb R^2}x(\mathbf r)\,e^{-2\pi i\,\mathbf r\cdot\boldsymbol\xi}\,d\mathbf r$. Định lý lát cắt Fourier [@kak2001principles] phát biểu rằng biến đổi Fourier một chiều theo $s$ của hình chiếu tại góc $\theta$ bằng giá trị của $\hat x$ trên đường thẳng qua gốc theo hướng $\boldsymbol e_\theta$:
$$
\mathcal F_{1}\big[(\mathcal Rx)(\theta,\cdot)\big](\omega)=\hat x(\omega\,\boldsymbol e_\theta),\qquad \omega\in\mathbb R . \tag{2.2}
$$
Vì $x$ là hàm thực, phổ của nó có đối xứng Hermite:
$$
\hat x(-\boldsymbol\xi)=\overline{\hat x(\boldsymbol\xi)} . \tag{2.3}
$$
Theo (2.2), mỗi góc chiếu xác định $\hat x$ trên cả đường thẳng qua gốc, tức trên cả hai hướng $\boldsymbol e_\theta$ và $-\boldsymbol e_\theta=\boldsymbol e_{\theta+180^\circ}$. Theo (2.3), giá trị ở hướng $-\boldsymbol e_\theta$ không mang thêm thông tin. Vì vậy góc quét quyết định phần nào của mặt phẳng Fourier được đo, và một cung $180^\circ$ phủ đủ mọi hướng.

### 2.1.3. Nêm khuyết trong miền Fourier

Với cung quét $\Theta$ có độ rộng $|\Theta|<180^\circ$, tập tần số được đo là
$$
\Omega_\Theta=\{\omega\,\boldsymbol e_\theta:\ \theta\in\Theta,\ \omega\in\mathbb R\},
$$
một **nêm kép** gồm hai nêm đối đỉnh, mỗi nêm rộng $|\Theta|$. Phần bù của $\Omega_\Theta$ là hai nêm đối đỉnh còn lại, mỗi nêm rộng $180^\circ-|\Theta|$. Tỷ lệ hướng không được đo trên toàn bộ $360^\circ$ hướng của mặt phẳng tần số là
$$
\frac{360^\circ-2|\Theta|}{360^\circ}=\frac{180^\circ-|\Theta|}{180^\circ} . \tag{2.4}
$$
Với LA-90° ($\Theta=[-45^\circ,45^\circ]$), hai nêm đo được rộng tổng cộng $180^\circ$ và phần khuyết là $180^\circ/360^\circ$, tức 50 % mặt phẳng Fourier. Với LA-120° ($\Theta=[-60^\circ,60^\circ]$), phần khuyết là $60^\circ/180^\circ\approx33.3$ %. Bảng 3.1 (mục 3.1.3) liệt kê hai cấu hình này và nêu giới hạn của các tỷ lệ trên với hình học chùm quạt: độ phủ góc tại một điểm ảnh thay đổi theo vị trí của điểm, nên hai con số chỉ là đặc trưng danh nghĩa của cấu hình. Phép chiếu $P_\Omega$ lên nêm kép đã đo và phần bù $P_\Omega^{\perp}$ được định nghĩa ở cùng mục.

Cấu trúc của phần dữ liệu bị thiếu là điểm khác nhau cơ bản giữa CT góc giới hạn (LA-CT) và CT thưa góc chiếu (sparse-view CT). Bảng 2.1 tóm tắt sự khác biệt này.

**Bảng 2.1.** So sánh định tính CT thưa góc chiếu và CT góc giới hạn (mô hình chùm song song).

| Tiêu chí | CT thưa góc chiếu | CT góc giới hạn |
| :--- | :--- | :--- |
| Phân bố góc chiếu | ít góc, trải đều trên cung $180^\circ$ hoặc $360^\circ$ | nhiều hoặc ít góc, nằm trong một cung liên tục có độ rộng $\lvert\Theta\rvert<180^\circ$ |
| Lấy mẫu trong miền Fourier | các đường qua gốc trải đều theo mọi hướng; khoảng hở giữa hai hướng kề nhau nhỏ | một nêm kép được đo; hai nêm đối đỉnh hoàn toàn không có dữ liệu |
| Biên ảnh khả kiến (mục 2.1.4) | mọi hướng pháp tuyến đều nằm gần một hướng đo | biên có pháp tuyến nằm trong nêm khuyết là vô hình |
| Bản chất của phần cần ước lượng | chủ yếu là nội suy giữa các hướng đã đo | ngoại suy sang các hướng không có dữ liệu, chỉ dựa vào tiên nghiệm |

Ở khóa luận, cả hai cấu hình đều dùng 64 góc chiếu, nên phần thiếu là do cung quét chứ không do số góc (mục 3.1.2).

### 2.1.4. Tính khả kiến vi địa phương

Giải tích vi địa phương mô tả bài toán ở mức biên ảnh. Một điểm kỳ dị của $x$ (ví dụ một đoạn biên giữa hai mô) tại vị trí $\mathbf r$ có hướng pháp tuyến $\boldsymbol e_\phi$. Tích phân đường $(\mathcal Rx)(\theta,s)$ chỉ "nhìn thấy" điểm kỳ dị này khi đường đo đi qua $\mathbf r$ và tiếp xúc với biên, tức khi $\theta\equiv\phi\pmod{180^\circ}$ và $s=\mathbf r\cdot\boldsymbol e_\theta$. Quinto đã xác định chính xác các điểm kỳ dị khả kiến một cách ổn định từ dữ liệu X-quang giới hạn. Đối với góc giới hạn, đó là các biên có hướng pháp tuyến nằm trong cung đo. Các biên còn lại không thể được khôi phục ổn định, bất kể thuật toán nghịch đảo tốt đến đâu [@quinto1993singularities]. Như vậy, với cung $[-45^\circ,45^\circ]$, các biên có pháp tuyến hướng gần trục $\boldsymbol e_{90^\circ}$ thuộc phần vô hình.

Phân tích này cũng giải thích ảnh giả của các phương pháp giải tích. Frikel và Quinto chỉ ra rằng các vệt sọc (streak) quen thuộc của FBP khi dữ liệu góc giới hạn xuất hiện tại hai đầu của cung quét, và đề xuất điều chỉnh toán tử FBP và toán tử lambda để chúng không sinh thêm ảnh giả [@frikel2013characterization]. Bubba và cộng sự dùng cùng cách tách để chia hệ số shearlet thành phần "khả kiến", xử lý bằng điều chuẩn thưa, và phần "vô hình", giao cho mạng nơ-ron suy luận [@bubba2019invisible]. Hệ quả chung cho thiết kế mô hình là: dữ liệu đo chỉ ràng buộc phần khả kiến; phần vô hình phải đến từ tiên nghiệm về ảnh.

### 2.1.5. Không gian nhân và tính phi chỉnh

Ở mô hình liên tục, nếu $x$ có giá compact thì $\hat x$ là hàm giải tích, nên $\hat x$ được xác định duy nhất bởi giá trị của nó trên nêm kép $\Omega_\Theta$. Dữ liệu góc giới hạn vì vậy xác định $x$ duy nhất về mặt lý thuyết. Tuy nhiên, việc khôi phục phần phổ trong nêm khuyết tương đương với thác triển giải tích, một phép toán không ổn định; đây chính là nội dung của kết quả vi địa phương ở mục 2.1.4: các biên vô hình không thể được khôi phục ổn định [@quinto1993singularities]. Bài toán vì vậy là bài toán ngược phi chỉnh nặng (severely ill-posed) [@bubba2019invisible].

Ở mô hình rời rạc, tính phi chỉnh hiện ra dưới dạng không gian nhân $\mathcal N(A)=\{n:\ An=0\}$ và các hướng có hệ số khuếch đại rất nhỏ (không gian "gần nhân"). Hai ảnh $x$ và $x+n$ với $n\in\mathcal N(A)$ khớp dữ liệu như nhau, nên không bước nhất quán dữ liệu nào phân biệt được chúng. Một ảnh có phổ tập trung trong nêm khuyết cho phép chiếu gần bằng 0 trên cung đo, nên nằm gần $\mathcal N(A)$. Mục 3.1.4 đưa ra cận dưới của $\dim\mathcal N(A)$ cho toán tử của khóa luận, và mục 3.4.3 báo cáo một phép đo thương Rayleigh cho thấy toán tử chuẩn có trọng số ramp khuếch đại vectơ trong vùng khuyết yếu hơn nhiều so với vectơ trong dải đo. Hệ quả này dẫn trực tiếp tới cách phân vai trong các mạng mở cuộn ở mục 2.2: bước dữ liệu chỉ có thể điều chỉnh phần ảnh nằm ngoài (hoặc xa) không gian nhân; phần còn lại thuộc về tiên nghiệm.

## 2.2. Tối ưu hóa mở cuộn và bước nhất quán dữ liệu

### 2.2.1. Bài toán biến phân và các phương pháp lặp cổ điển

Cách tiếp cận dựa trên mô hình xem tái tạo ảnh là bài toán cực tiểu hóa
$$
\min_x\ \frac12\|Ax-y\|_2^2+\Psi(x), \tag{2.5}
$$
trong đó số hạng thứ nhất đo sai lệch dữ liệu và $\Psi$ là một hàm điều chuẩn mã hóa tiên nghiệm về ảnh. Các phương pháp đại số như ART [@gordon1970art] và SART [@andersen1984sart] giải $Ax=y$ bằng các bước chiếu lặp và cho phép thêm ràng buộc. Hướng cảm biến nén chọn $\Psi$ thúc đẩy tính thưa; ví dụ, ASD-POCS của Sidky và Pan cực tiểu hóa biến phân toàn phần (TV) với ràng buộc sai lệch dữ liệu và không âm, và được các tác giả nhận định là có thể đặc biệt hữu ích khi dải góc bị giới hạn hoặc số góc lấy mẫu thấp [@sidky2008image]. Hạn chế chung của nhóm này là tiên nghiệm được thiết kế thủ công, số vòng lặp lớn và việc chọn tham số điều chuẩn vẫn là bài toán mở [@chen2018learn].

### 2.2.2. Mở cuộn thuật toán và bước gradient

Hướng mở cuộn thuật toán (algorithm unrolling) cố định số vòng lặp $K$ của một thuật toán tối ưu, biến mỗi vòng thành một **stage (tầng)** của mạng có tham số học được, và huấn luyện toàn bộ chuỗi tầng đầu–cuối [@monga2021unrolling]. Từ đây trở đi, khóa luận dùng từ "tầng" với số tầng $K$ và chỉ số tầng $k=0,\dots,K-1$.

Cách mở cuộn đơn giản nhất xuất phát từ phương pháp gradient cho (2.5):
$$
x_{k+1}=x_k-\alpha_k\Big[A^{*}(Ax_k-y)+\nabla\Psi(x_k)\Big], \tag{2.6}
$$
trong đó $\nabla\Psi$ được thay bằng một mạng nơ-ron và cỡ bước $\alpha_k$ được học. LEARN [@chen2018learn] thuộc họ này (mục 2.4.3). Một tính chất quan trọng của (2.6) trong bài toán góc giới hạn: số hạng dữ liệu $A^{*}(Ax_k-y)$ nằm trong miền giá trị của $A^{*}$, là phần bù trực giao của $\mathcal N(A)$. Do đó bước dữ liệu không đóng góp gì cho thành phần của ảnh trong không gian nhân; mọi cập nhật ở đó đến từ mạng tiên nghiệm. Trong các cài đặt của khóa luận, vị trí của $A^{*}$ được thay bằng $F=\sqrt2\,A^{*}G$ (mục 3.1.1). Vì miền giá trị của $F$ nằm trong miền giá trị của $A^{*}$, nhận xét trên vẫn đúng.

### 2.2.3. Bước dữ liệu giải hệ phương trình chuẩn bằng CG

Một cách khác để thực thi nhất quán dữ liệu là, ở mỗi tầng, cực tiểu hóa chính xác hơn số hạng dữ liệu quanh một điểm $z_k$ do tiên nghiệm đề xuất:
$$
x_{k+1}=\arg\min_x\ \frac{\lambda_k}{2}\|Ax-y\|_2^2+\frac{\mu_k}{2}\|x-z_k\|_2^2 . \tag{2.7}
$$
Điều kiện tối ưu bậc nhất của (2.7) là hệ phương trình chuẩn có số hạng tắt dần
$$
\big(\lambda_kA^{*}A+\mu_kI\big)\,x=\lambda_kA^{*}y+\mu_kz_k . \tag{2.8}
$$
Với bài toán bình phương tối thiểu phi tuyến, phương pháp Gauss-Newton thay hàm mục tiêu bằng một xấp xỉ bậc hai dựng từ Jacobian của phần dư và giải hệ phương trình chuẩn tương ứng [@nocedal2006numerical]. Khi phần dư $Ax-y$ tuyến tính theo $x$, xấp xỉ này trùng với chính số hạng dữ liệu, và bài toán con Gauss-Newton chính là hệ (2.8) không có số hạng $\mu_k$. Vì toán tử ở vế trái của (2.8) đối xứng xác định dương khi $\mu_k>0$, hệ này có thể giải bằng gradient liên hợp (CG) [@hestenes1952cg]. CG chỉ cần áp dụng toán tử lên vectơ, tức chỉ cần các lần gọi $A$ và $A^{*}$, không cần lập ma trận. Trong số học chính xác, CG hội tụ sau không quá $N$ vòng với hệ $N$ ẩn; tốc độ hội tụ thực tế phụ thuộc vào phân bố trị riêng của toán tử, nên một bộ tiền điều kiện (preconditioning) làm phổ co cụm lại sẽ tăng tốc hội tụ [@nocedal2006numerical]. Mạng mở cuộn dùng một số vòng CG cố định và nhỏ, nên chỉ thu được nghiệm gần đúng của (2.8).

Cấu trúc phổ của (2.8) cho thấy vai trò của từng thành phần. Trên $\mathcal N(A)$, toán tử ở vế trái bằng $\mu_kI$, nên thành phần tương ứng của nghiệm bằng thành phần của $z_k$: bước dữ liệu giữ nguyên phần mà tiên nghiệm đề xuất. Trên các hướng mà $A^{*}A$ khuếch đại mạnh ($\lambda_k$ nhân hệ số khuếch đại lớn hơn nhiều so với $\mu_k$), nghiệm bị kéo về phía dữ liệu đo. So với một bước gradient (2.6), bước CG tận dụng độ cong của số hạng dữ liệu trong không gian Krylov, thay vì chỉ đi theo hướng gradient với một cỡ bước vô hướng.

MoDL [@aggarwal2019modl] là ví dụ tiêu biểu của lược đồ này: mỗi tầng gồm một bộ khử nhiễu CNN, dùng chung trọng số giữa các vòng lặp, và một khối nhất quán dữ liệu giải bằng CG. Nhóm tác giả báo cáo rằng khối CG cho hội tụ nhanh hơn trên mỗi vòng lặp so với các bước proximal-gradient, và lợi ích này rõ nhất khi bộ nhớ GPU giới hạn số vòng lặp [@aggarwal2019modl]. Bước dữ liệu của SOLAR thuộc cùng lược đồ, với hai khác biệt: toán tử chuẩn là $FA=\sqrt2\,A^{*}GA$ (có trọng số ramp) thay cho $A^{*}A$, và khối điều hòa (tiên nghiệm) không dùng chung giữa các tầng. Mục 3.4.3 phát biểu hệ tuyến tính cụ thể, chứng minh nó tương ứng với một bước tách tiến–lùi (proximal-gradient), và giải thích vì sao khóa luận gọi nó là "bước dữ liệu Gauss-Newton/CG trên phương trình chuẩn có trọng số ramp" chứ không phải một bước bậc hai trên toàn bộ hàm mục tiêu.

### 2.2.4. Dùng chung và không dùng chung trọng số

Một quyết định thiết kế của mạng mở cuộn là các tầng có dùng chung tham số của khối tiên nghiệm hay không.

- **Dùng chung (tied):** mọi tầng dùng cùng một mạng tiên nghiệm, như MoDL [@aggarwal2019modl]. Số tham số không tăng theo $K$, và số vòng lặp tách khỏi độ phức tạp của mạng.
- **Không dùng chung (untied):** mỗi tầng có tham số riêng, nên mạng có thể học một tiên nghiệm khác nhau ở các giai đoạn khác nhau của quá trình lặp, đổi lại số tham số tăng tuyến tính theo $K$.

Trong khóa luận, LEARN và RegFormer được cài đặt với $K=14$ tầng không dùng chung, SOLAR v1 dùng chung một khối điều hòa cho cả 8 tầng, và SOLAR v2-F dùng 8 khối riêng (mục 3.4.4 và mục 4.5). Cả hai phiên bản SOLAR đều có hệ số vô hướng $\lambda_k,\mu_k$ riêng cho từng tầng.

## 2.3. Mô hình chuỗi làm tiên nghiệm

### 2.3.1. Attention và attention theo cửa sổ

Tự chú ý (self-attention) [@vaswani2017attention] cho mọi phần tử của chuỗi tương tác với nhau, với chi phí bậc hai theo độ dài chuỗi. ViT xem ảnh như một chuỗi mảnh (patch) [@dosovitskiy2021vit]. Với ảnh $256\times256$, nếu mỗi điểm ảnh là một token thì chi phí bậc hai trở nên quá lớn. Swin Transformer [@liu2021swin] giới hạn attention trong các cửa sổ không chồng lấn kích thước $M\times M$ (W-MSA), nên với $M$ cố định, chi phí tăng tuyến tính theo số điểm ảnh. Để thông tin đi qua ranh giới cửa sổ, Swin dịch cửa sổ giữa hai lớp liên tiếp (shifted windows). Các biến thể attention hiệu quả cho chuỗi dài khác gồm cửa sổ trượt kèm token toàn cục (Longformer) [@beltagy2020longformer], attention giãn đa tỉ lệ (LongNet) [@ding2023longnet] và xấp xỉ Nyström [@xiong2021nystromformer].

Khối điều hòa của RegFormer và của SOLAR trong kho mã dùng W-MSA với cửa sổ $8\times8$ nhưng **không** dịch cửa sổ; thông tin giữa các cửa sổ được trộn qua các tích chập, lớp hợp nhất và bước dữ liệu toàn cục (mục 3.4.2).

### 2.3.2. Mô hình không gian trạng thái và Mamba

Một mô hình không gian trạng thái (SSM) tuyến tính ánh xạ tín hiệu vào $u(t)$ thành tín hiệu ra $o(t)$ qua trạng thái ẩn $h(t)$:
$$
\dot h(t)=A_{\rm s}\,h(t)+B\,u(t),\qquad o(t)=C\,h(t)+D\,u(t), \tag{2.9}
$$
trong đó ký hiệu $A_{\rm s}$ dùng cho ma trận trạng thái để phân biệt với toán tử chiếu $A$. Rời rạc hóa với bước $\Delta$ cho truy hồi $h_v=\bar A_{\rm s}h_{v-1}+\bar Bu_v$, $o_v=Ch_v+Du_v$, với $\bar A_{\rm s}=\exp(\Delta A_{\rm s})$. Truy hồi này có chi phí tuyến tính theo độ dài chuỗi. S4 [@gu2022s4] tham số hóa có cấu trúc $A_{\rm s}$ để mô hình hóa hiệu quả các phụ thuộc dài.

Mamba [@gu2023mamba] cho các tham số $\Delta$, $B$, $C$ phụ thuộc vào đầu vào tại từng vị trí (cơ chế chọn lọc). Nhờ đó mô hình có thể giữ hoặc bỏ thông tin theo nội dung của từng token, điều mà một SSM bất biến theo thời gian không làm được. Vì tham số thay đổi theo vị trí, truy hồi không còn viết được dưới dạng tích chập, và Mamba dùng một thuật toán quét song song nhận biết phần cứng để giữ chi phí tuyến tính theo độ dài chuỗi. Mamba-2 nêu mối liên hệ đối ngẫu giữa SSM có cấu trúc và một họ cơ chế attention, từ đó đưa ra thuật toán hiệu quả hơn [@dao2024mamba2]. Mục 3.3.1 cho dạng truy hồi cụ thể được dùng trong nhánh sinogram của SOLAR (dạng mũ cho $A_{\rm s}$, dạng Euler cho $B$) và mô tả bộ quét CUDA.

### 2.3.3. Thứ tự quét: từ ảnh đến sinogram

Một mô hình chuỗi một chiều cần một thứ tự trên dữ liệu. Với ảnh hai chiều, việc trải ảnh thành chuỗi làm hai điểm kề nhau theo một trục trở nên cách xa nhau trong chuỗi, và thứ tự quét quyết định điểm nào được xem là "lân cận". Vì vậy Vision Mamba quét chuỗi mảnh theo hai chiều [@zhu2024visionmamba], còn VMamba quét theo bốn hướng [@liu2024vmamba]. Trong ảnh y tế, Mamba đã được dùng cho phân đoạn [@ma2024umamba], phục hồi ảnh [@guo2024mambair] và tái tạo ảnh kèm ước lượng độ bất định [@huang2024mambamir].

Sinogram có một trục với thứ tự vật lý tự nhiên: trục góc. Hai góc chiếu kề nhau nhìn vật từ hai hướng gần nhau, nên hai hình chiếu tương ứng tương quan chặt. Trục góc vì vậy là một ứng viên tự nhiên cho mô hình chuỗi. SOLAR dùng một nhánh Bi-Mamba quét xuôi và ngược theo trục góc, mỗi kênh đầu thu là một chuỗi (mục 3.3). Cần lưu ý rằng nhánh này chỉ nhận và trả về các góc chiếu **trong** cung đo. Theo mục 2.1.3, nó chỉ có thể điều chỉnh nội dung trong nêm kép đã đo và không bổ sung thông tin cho nêm khuyết.

## 2.4. Các công trình liên quan

### 2.4.1. Phương pháp giải tích

Phép chiếu ngược có lọc (FBP) lọc từng hình chiếu bằng bộ lọc dốc (ramp) rồi chiếu ngược [@kak2001principles]. FBP nhanh và tuyến tính nhưng giả định dữ liệu đủ góc; khi thiếu một nêm lớn, ảnh chứa vệt sọc ở hai đầu cung quét và biến dạng theo hướng thiếu [@frikel2013characterization]. Các phương pháp lặp cổ điển và phương pháp dựa trên TV đã được nêu ở mục 2.2.1.

### 2.4.2. Học sâu trong miền ảnh

FBPConvNet dùng kiến trúc U-Net [@ronneberger2015unet] để học phần dư giữa ảnh FBP và ảnh chuẩn [@jin2017fbpconvnet]; RED-CNN dùng mạng mã hóa–giải mã có kết nối dư cho CT liều thấp [@chen2017redcnn]. Nhóm phương pháp hậu xử lý này có chi phí suy luận thấp nhưng không có cơ chế bắt buộc nhất quán với dữ liệu đo [@wang2020deeplearning]. Với CT góc giới hạn, Huang và cộng sự đặt vấn đề về độ bền vững của mạng nơ-ron, cụ thể là liệu nhiễu hoặc nhiễu loạn nhỏ có thể khiến mạng làm mất một tổn thương có thật hay không [@huang2018robustness].

### 2.4.3. Mạng mở cuộn

Ngoài khung chung ở mục 2.2, các ví dụ tiêu biểu gồm ISTA-Net [@zhang2018ista], mạng biến phân cho MRI [@hammernik2018vn] và gradient lặp học được [@adler2017iterative]. Trong CT, LEARN [@chen2018learn] mở rộng sơ đồ lặp dựa trên "fields of experts" thành mạng nhiều tầng, học cả số hạng điều chuẩn lẫn tham số, cho CT dữ liệu thưa (sparse-data CT), và được đánh giá trên dữ liệu Mayo Clinic của AAPM. Mỗi tầng của LEARN gồm một bước gradient lên số hạng dữ liệu, như (2.6), và một khối điều hòa tích chập gọn. Thiết kế này nhẹ và mang thiên kiến cục bộ rõ, có thể giúp giữ tính liên tục cấu trúc của mô mềm.

MoDL [@aggarwal2019modl] thay bước gradient bằng khối CG (mục 2.2.3). Mạng không gian nhân của Schwab và cộng sự giới hạn phần do mạng thêm vào trong không gian nhân của toán tử đo, nhờ đó giữ nhất quán dữ liệu và có phân tích hội tụ [@schwab2019nullspace]; với góc giới hạn, không gian nhân (và gần nhân) gắn với nêm khuyết.

RegFormer của Xia và cộng sự [@xia2022regformer] (bản tạp chí: [@xia2024regformer]) giữ sơ đồ lặp và thay gradient của số hạng điều chuẩn thủ công bằng các khối học được: lớp tích chập học tiên nghiệm cục bộ, và khối Transformer đưa vào tiên nghiệm phi cục bộ. LEARN và RegFormer đều được thiết kế và đánh giá gốc cho CT thưa góc chiếu. Khóa luận huấn luyện lại hai phương pháp này trong cấu hình góc giới hạn theo bản cài đặt trong kho mã của nhóm, không tinh chỉnh thêm (mục 4.5).

### 2.4.4. Phương pháp hai miền

Phương pháp hai miền xử lý cả trong miền sinogram và miền ảnh, nối hai miền bằng một toán tử khả vi ($A$, $A^{*}$ hoặc FBP). Learned Primal-Dual [@adler2018learned] mở rộng thuật toán primal-dual, thay các toán tử proximal ở cả hai miền bằng CNN; mô hình làm việc trực tiếp từ dữ liệu đo, không cần ảnh FBP khởi tạo, và cho hai miền luân phiên ở mọi tầng. DuDoNet [@lin2019dudonet] ghép một mạng tăng cường sinogram, một lớp nghịch đảo Radon khả vi và một mạng tăng cường ảnh cho bài toán giảm ảnh giả kim loại. Würfl và cộng sự ánh xạ thuật toán kiểu FBP thành mạng với lớp chiếu ngược khả vi, cho phép học trọng số miền chiếu từ hàm mất mát miền ảnh trong bài toán góc giới hạn [@wurfl2018dlct].

DuDoTrans [@wang2022dudotrans] dùng Transformer để phục hồi sinogram thưa góc nhờ khả năng mô hình hóa phụ thuộc xa, rồi tái tạo ảnh từ cả sinogram đã tăng cường lẫn sinogram gốc; nhóm tác giả lập luận rằng trường tiếp nhận cục bộ của CNN không khớp với cấu trúc toàn cục của sinogram. DuDoTrans là mạng truyền thẳng (không lặp) và cũng được đề xuất cho CT thưa góc chiếu.

Với góc giới hạn, một nhánh sinogram chỉ nhận và trả về các góc đã đo thì chỉ hiệu chỉnh được nội dung trong dải Fourier đã đo (mục 2.1.3). Muốn hoàn thiện sinogram ngoài cung quét, mô hình phải ngoại suy sang các góc chưa đo, như CTNet của Anirudh và cộng sự: dự đoán ảnh từ sinogram góc giới hạn, chiếu lại để có sinogram đủ góc, rồi tái tạo bằng phương pháp chuẩn [@anirudh2018lose].

### 2.4.5. Các phương pháp dành riêng cho góc giới hạn

Gu và Ye học phần dư trong miền wavelet đa tỉ lệ, dựa trên quan sát rằng ảnh giả góc giới hạn có tính định hướng và phân bố toàn cục [@gu2017wavelet]. Bubba và cộng sự tách hệ số shearlet khả kiến và vô hình như đã nêu ở mục 2.1.4 [@bubba2019invisible]. DIOR kết hợp tối ưu lặp và học sâu trong miền phần dư, dùng tích chập bất đối xứng và hàm mất mát cảm nhận [@hu2022dior]. DOLCE xen kẽ bước nhất quán dữ liệu với bước lấy mẫu của một mô hình khuếch tán có điều kiện [@liu2023dolce]. Ngoài ra còn có các hướng miền chiếu đã nêu ở mục 2.4.4 [@wurfl2018dlct; @anirudh2018lose].

Các phương pháp này đều tách, tường minh hoặc ngầm định, phần do dữ liệu xác định và phần cần tiên nghiệm. Mô hình khuếch tán như DOLCE lấy mẫu lời giải qua nhiều bước, khác về bản chất với mạng mở cuộn có số tầng cố định; khóa luận không so sánh với nhóm này.

### 2.4.6. Công trình tiền đề của nhóm nghiên cứu

Khóa luận kế thừa một công trình chưa công bố của nhóm nghiên cứu về CT thưa góc chiếu. Công trình đó tích hợp các cơ chế attention hiệu quả và mô hình chuỗi (Nyströmformer, LongNet, Mamba) vào khung mở cuộn LEARN, với token kích thước nhỏ trên ảnh. Vì công trình này chưa có bản công bố có thể kiểm chứng (DOI, arXiv hoặc bản được chấp nhận), khóa luận chỉ nhắc tới nó như bối cảnh, không trích dẫn số liệu của nó và không so sánh định lượng với nó.

### 2.4.7. Dữ liệu và độ đo

Dữ liệu Mayo Clinic của AAPM Low Dose CT Grand Challenge 2016 [@mccollough2017low] được dùng rộng rãi; LEARN được đánh giá trên dữ liệu Mayo Clinic của AAPM [@chen2018learn]. Bộ dữ liệu ảnh–hình chiếu liều thấp trên TCIA [@moen2021ldct], mà khóa luận dùng, được công bố sau đó. Mô phỏng hình chiếu thường dùng ASTRA [@vanaarle2016astra], và khóa luận dùng ASTRA qua thư viện ODL [@adler2017odl]. PSNR và SSIM [@wang2004ssim] là hai độ đo phổ biến. Vì SSIM phụ thuộc vào cách cài đặt (kích thước cửa sổ, dải động, độ chính xác số học), khóa luận dùng một cài đặt duy nhất là TorchMetrics [@detlefsen2022torchmetrics] cho mọi mô hình, tính bằng `float64` (mục 4.3 và mục 4.10). Kết quả trong các bài báo gốc được đo theo giao thức khác, nên không được đặt chung bảng với kết quả của khóa luận.

**Bảng 2.2.** Đặc điểm của các phương pháp được so sánh trong khóa luận, theo cài đặt trong kho mã (chi tiết ở mục 4.5 và Chương 3).

| Phương pháp | Họ | Bước dữ liệu | Khối điều hòa (tiên nghiệm) | Dùng chung trọng số | Thiết kế gốc cho |
| :--- | :--- | :--- | :--- | :--- | :--- |
| FBP | giải tích | — | — | — | dữ liệu đủ góc |
| DuDoTrans [@wang2022dudotrans] | hai miền, truyền thẳng | không lặp; gọi $F$ một lần làm cầu nối | khối Transformer phục hồi sinogram, mạng tinh chỉnh ảnh | — | CT thưa góc chiếu |
| LEARN [@chen2018learn] | mở cuộn bậc nhất | một bước gradient với $F$ mỗi tầng, (2.6) | CNN 3 lớp mỗi tầng | không | CT dữ liệu thưa |
| RegFormer [@xia2022regformer] | mở cuộn bậc nhất | như LEARN | Swin–CNN hai nhánh, cửa sổ không dịch | không | CT thưa góc chiếu |
| SOLAR v1 | mở cuộn hai miền | Gauss-Newton/CG trên phương trình chuẩn có trọng số ramp | Swin–CNN hai nhánh | có | (khóa luận) |
| SOLAR v2-F | mở cuộn hai miền | như v1, thêm bộ chặn độ cong | Swin–CNN hai nhánh | không | (khóa luận) |

## 2.5. Khoảng trống nghiên cứu và vị trí của khóa luận

Từ tổng quan trên, khóa luận xác định ba khoảng trống.

1. **Các mạng mở cuộn được dùng làm đối chứng ở đây được thiết kế cho CT thưa góc chiếu.** Trong góc giới hạn, phần thiếu là một nêm lớn có cấu trúc (50 % mặt phẳng Fourier ở cung 90°), và một bước gradient lên số hạng dữ liệu không cung cấp thông tin nào cho phần này (mục 2.2.2). Trong phạm vi chúng tôi khảo sát, hành vi của LEARN, RegFormer và DuDoTrans khi chuyển sang góc giới hạn, trong cùng một giao thức, ít được báo cáo một cách có hệ thống.
2. **Bước dữ liệu giải bằng CG ít được kết hợp với khối điều hòa cục bộ–phi cục bộ không dùng chung trọng số trong góc giới hạn.** MoDL [@aggarwal2019modl] dùng CG nhưng với bộ khử nhiễu CNN dùng chung trọng số. Khi bước dữ liệu được giải gần chính xác, cập nhật của tiên nghiệm chủ yếu tác động lên phần ảnh không được dữ liệu xác định (mục 2.2.3), gần với ý tưởng mạng không gian nhân [@schwab2019nullspace].
3. **Mô hình chuỗi chủ yếu được áp dụng trên lưới ảnh** [@ma2024umamba; @guo2024mambair; @huang2024mambamir]; trục góc của sinogram ít được dùng làm trục quét.

Khóa luận đề xuất SOLAR v2-F để khảo sát ba điểm này trong một mạng mở cuộn hai miền. Cấu hình được chọn trên tập validation theo một quy tắc chọn đăng ký trước (mục 4.7). Mô hình gồm $K=8$ tầng, mỗi tầng có khối điều hòa (tiên nghiệm) riêng và hai hệ số vô hướng học được $\lambda_k,\mu_k$. Bước dữ liệu là bước Gauss-Newton/CG trên phương trình chuẩn có trọng số ramp, $(\lambda_k\sqrt2\,A^{*}GA+\mu_kI)x=b_k$ với $G$ là bộ lọc ramp của FBP, theo lược đồ của MoDL. Đây không phải một bước bậc hai trên toàn bộ hàm mục tiêu, vì khối điều hòa không được lấy đạo hàm và CG chỉ chạy 4 vòng (mục 3.4.3). Một nhánh Bi-Mamba theo trục góc xử lý sinogram, được giám sát bởi mục tiêu nhất quán với toán tử $Ax_{\rm gt}$. Nhánh này chỉ làm việc trên các góc đã đo, nên theo mục 2.1.3 nó không lấp nêm khuyết; đóng góp đo được của nó trên v1 là nhỏ (mục 5.6).

Mô hình được so sánh với FBP, DuDoTrans, LEARN, RegFormer và SOLAR v1 trong cùng một giao thức, in silico, trên hai tập kiểm thử của cùng bộ dữ liệu (mục 4.1): tập test chính 4 bệnh nhân của phân chia train/val/test = 55/1/4 theo bệnh nhân, và tập kiểm thử mở rộng ext40 gồm 40 bệnh nhân khác. Trên tập 4 bệnh nhân, các so sánh chỉ mang tính mô tả ($p_{\min}=0.125$); kiểm định Wilcoxon bắt cặp với hiệu chỉnh Holm ở cấp bệnh nhân chỉ được báo cáo trên ext40, cho các checkpoint seed 42 (mục 4.3, mục 5.9). SOLAR v2-F, LEARN và RegFormer có thêm seed 43 và 44, chỉ được mô tả (mục 5.10). Khóa luận không đưa ra kết luận nào về giá trị lâm sàng. Ở cung 90°, kết quả SSIM so với LEARN không đồng nhất giữa các bệnh nhân; mục 5.3 phân tích sự đánh đổi PSNR–SSIM này.
