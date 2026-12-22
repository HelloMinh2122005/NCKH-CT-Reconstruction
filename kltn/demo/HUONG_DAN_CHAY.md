# Hướng dẫn Chi tiết và Giải thích Kỹ thuật — LA-CT Viewer

Tài liệu này mô tả đầy đủ kiến trúc, nguyên lý kỹ thuật, đặc tả đầu vào/đầu ra và quy trình chạy từng bước cho ứng dụng demo **LA-CT Viewer** (`temp-github/NCKH-CT-Reconstruction/demo/`), khớp với mã nguồn hiện tại trong `app.py`, `core/`, `config/`, `tools/` và `tests/`.

> **Khởi chạy nhanh bằng một lệnh (Linux — chế độ buổi bảo vệ):**
> ```bash
> bash demo/run_demo.sh
> ```
> Lệnh này tự chuyển về thư mục gốc repo (hoặc `LA-CT_Viewer/SOURCE` trên đĩa CD), kích hoạt `demo/.venv`, chạy `demo/tools/preflight.py --defense` (kiểm tra phiên bản, GPU/ASTRA CUDA, SHA-256 4 checkpoint, 120 tệp mẫu, cổng `8501` và đối chiếu nhanh 6 ca với `demo/config/reference_metrics.csv`), rồi mới khởi chạy ứng dụng tại `http://127.0.0.1:8501`. **Lưu ý nền tảng:** bộ mã nguồn và quy trình này **chỉ kiểm thử trên Linux** (máy bảo vệ RTX 3050 6GB Laptop GPU, Python 3.12).

---

## Mục lục
1. [Giới thiệu](#1-giới-thiệu)
2. [Giải thích kỹ thuật](#2-giải-thích-kỹ-thuật)
3. [Input (Đầu vào)](#3-input-đầu-vào)
4. [Hướng dẫn chạy từng bước](#4-hướng-dẫn-chạy-từng-bước)
5. [Output (Đầu ra)](#5-output-đầu-ra)
6. [Chạy từ bản đóng gói đĩa CD (`LA-CT_Viewer/`)](#6-chạy-từ-bản-đóng-gói-đĩa-cd-la-ct_viewer)

---

## 1. Giới thiệu

### 1.1 Mục tiêu ứng dụng
**LA-CT Viewer** là ứng dụng web cục bộ xây dựng bằng **Streamlit** (chỉ lắng nghe trên `127.0.0.1`), giúp minh họa trực quan kết quả tái tạo ảnh cắt lớp vi tính (CT) trong bài toán **góc chiếu giới hạn (Limited-Angle CT)**, phục vụ:
- So sánh trực quan trên từng lát cắt giữa ảnh gốc (Ground Truth), phương pháp giải tích **FBP**, mô hình mở cuộn bậc 1 **LEARN**, và mô hình đề xuất **SOLAR v2-F** *(khóa nội bộ: `SOLAR_DualMamba`)*.
- Chụp hình, quay video cho Chương *"Ứng dụng demo"* của luận văn và trình diễn trực tiếp trước hội đồng.

### 1.2 Các phương pháp, góc quét và nguồn dữ liệu hỗ trợ
- **3 phương pháp tái tạo** (theo thứ tự hiển thị cố định trong `DISPLAY_METHODS`):
  1. `FBP`: Chiếu ngược có lọc (Filtered Backprojection, bộ lọc Ram-Lak). Cả ở chế độ `Lát mẫu` lẫn `Tải .npy`, ứng dụng đều chạy toán tử FBP thật `build_cache_fbp_op` (lưới `512×512` → `Resize(256×256)`) có warm-up và đồng bộ CUDA để đo thời gian FBP thực tế; trên `astra_cuda`, ảnh này trùng khít bộ đệm `fbp_u` (`0.0`).
  2. `LEARN`: Mạng mở cuộn gradient bậc 1 (`baselines.LEARN.models.LEARN_LA`).
  3. `SOLAR v2-F` *(khóa nội bộ trong mã và registry: `SOLAR_DualMamba`)*: Kiến trúc hai miền với nhánh phục hồi sinogram bằng **Angular Bi-Mamba** và bộ giải ảnh bậc 2 **Newton-CG + Swin-Window Regularizer** (`baselines.SOLAR_DualMamba.models.SOLAR_DualMamba_LA`), trả về đồng thời `(ảnh tái tạo, sinogram phục hồi)`.
- **2 góc quét giới hạn**:
  - `90°` (dải góc chiếu `[-45°, +45°]`, tức `[-π/4, +π/4]` radian).
  - `120°` (dải góc chiếu `[-60°, +60°]`, tức `[-π/3, +π/3]` radian).
- **2 nguồn dữ liệu đầu vào**:
  - `Lát mẫu`: Chọn theo bệnh nhân kiểm thử (`L058`, `L064`, `L094`, `L107`) và chỉ số lát cắt đã trích xuất từ tập test AAPM trong `demo/samples/`.
  - `Tải .npy`: Tải trực tiếp một tệp sinogram `.npy` kích thước `64×512` từ máy cá nhân. Hai tệp mẫu có sẵn tại:
    - `demo/samples/upload_examples/L058_00000022_90.npy` (góc `90°`, `64×512`, `float32`);
    - `demo/samples/upload_examples/L058_00000022_120.npy` (góc `120°`, `64×512`, `float32`).

### 1.3 Sơ đồ module `app.py` + `core/` và phụ thuộc repo cha

```text
demo/app.py  (Giao diện Streamlit & điều phối luồng chạy; cache model/kết quả mẫu)
   │
   ├── demo/core/samples.py     list_samples(), load_sample() — nạp bộ (gt, sino, fbp_u) .npy
   ├── demo/core/upload.py      validate_sinogram(), load_uploaded_sinogram() — kiểm sinogram .npy
   ├── demo/core/operators.py   resolve_device(), angle_bounds_rad(), force_astra_device(), build_ops(), build_cache_fbp_op()
   ├── demo/core/registry.py    load_registry_config(), load_registry() — đọc config/models*.yaml
   ├── demo/core/loaders.py     load_model(), compute_file_sha256(), has_mamba_ssm() — nạp .ckpt an toàn
   ├── demo/core/inference.py   run_method() -> Result — suy luận inference_mode(), warm-up & đo thời gian
   ├── demo/core/metrics.py     slice_metrics(), clip_for_display(), compute_error_maps()
   ├── demo/core/ui_helpers.py  resolve_valid_option(), step_option(), method_display_name(), format_slice_label()
   ├── demo/core/stub.py        StubModel — mô hình giả lập xác định khi chưa có checkpoint thật
   └── demo/tools/              preflight.py, build_reference.py, make_package.py, select_samples.py, build_manifest.py
          │
          ▼  (Import trực tiếp từ thư mục gốc repo cha NCKH-CT-Reconstruction hoặc LA-CT_Viewer/SOURCE với PYTHONPATH=.)
   baselines/LEARN/models.py              (LEARN_LA, LEARN_LA.radon_transform)
   baselines/SOLAR_DualMamba/models.py    (SOLAR_DualMamba_LA)
   baselines/eval_utils.py                (compute_slice_metrics, parse_patient_and_slice_idx)
   data/split_guards.py                   (assert_aapm_split_counts — được baselines.eval_utils nhập)
```

> **Lưu ý phụ thuộc bắt buộc:** Thư mục `demo/` phải nằm tại `NCKH-CT-Reconstruction/demo/` và luôn chạy từ thư mục gốc `NCKH-CT-Reconstruction` với `PYTHONPATH=.` để các lệnh `import baselines.*` hoạt động đúng mà không sao chép hay chỉnh sửa mã nguồn trong `baselines/**`.

---

## 2. Giải thích kỹ thuật

### 2.1 Hình học Fan-Beam và tái sử dụng toán tử Radon/FBP
Toàn bộ hình học chiếu tia hình quạt (Fan-Beam Geometry) được giữ **một nguồn sự thật duy nhất** bằng cách gọi trực tiếp `LEARN_LA.radon_transform(...)` trong `demo/core/operators.py` (`build_ops`), không viết lại hàm ODL/ASTRA riêng:
- Không gian ảnh tái tạo: lưới rời rạc `256×256` (`float32`), phạm vi vật lý `[-200 mm, 200 mm]` theo hai trục `x, y`.
- Khoảng cách hình học Fan-Beam: nguồn tia X đến tâm quay `src_radius = 600 mm`, tâm quay đến đầu dò `det_radius = 290 mm`.
- Đầu dò (Detector): `num_detectors = 512` phần tử trải đều trên `[-480, 480]`.
- Số góc chiếu: `num_view = 64` góc chia đều từ `start_ang = np.deg2rad(-angle / 2.0)` đến `end_ang = np.deg2rad(angle / 2.0)`:
  - Góc `90°`: `[-π/4, +π/4]` radian.
  - Góc `120°`: `[-π/3, +π/3]` radian.
- Toán tử FBP: `odl.tomo.fbp_op(operator, filter_type="Ram-Lak", frequency_scaling=0.9) * np.sqrt(2)`.

### 2.2 Bộ quét `scan_impl="python"` cho `SOLAR_DualMamba` khi không có `mamba-ssm`
Trên máy tính cá nhân không cài gói biên dịch CUDA `mamba-ssm`, `baselines/SOLAR_DualMamba/models.py` tự bắt `ImportError` và đặt `selective_scan_fn = None`. Trong `demo/core/loaders.py`:
- Hàm `has_mamba_ssm()` kiểm tra `mamba_ssm.ops.selective_scan_interface.selective_scan_fn`.
- Nếu `has_mamba_ssm()` trả về `False` và chữ ký `__init__` của lớp mô hình có tham số `scan_impl`, `load_model()` tự động ép `load_kwargs["scan_impl"] = "python"` (ngoài cấu hình `overrides: {scan_impl: python}` trong `demo/config/models.yaml`).
- Trọng số mô hình (`state_dict`) không thay đổi; cơ chế `scan_impl="python"` cho phép nạp trực tiếp cả checkpoint được huấn luyện với `scan_impl="cuda"` trên cụm `hpc-uit` để suy luận trên laptop (GPU lẫn CPU).

### 2.3 Cách tính metric và cửa sổ hiển thị `[0, 1]`
- **Tính metric trên ảnh thô chưa clip:** `demo/core/metrics.py` (`slice_metrics`) chuyển ảnh tái tạo (`res.image`) và ảnh gốc (`gt`) về Tensor CPU `float32` kích thước `(1, 1, 256, 256)` **không cắt ngưỡng**, rồi gọi thẳng `baselines.eval_utils.compute_slice_metrics(pred_4d, gt_4d)`.
- **Dải động theo từng lát (`gt_minmax`):** `compute_slice_metrics` dùng `data_range = (gt_slice.amin(), gt_slice.amax())` của chính lát CT gốc đang xét (nếu `gt_max ≈ gt_min` thì nới `gt_max = gt_min + 1e-8`). `PSNR` và `SSIM` dùng `torchmetrics.functional.image`, `RMSE` tính bằng `sqrt(mean((pred - gt)^2))`.
- **Hiển thị ảnh trên `[0, 1]`:** Chỉ ở bước dựng hình trong `demo/app.py`, các ảnh (`Gốc`, `FBP`, `LEARN`, `SOLAR v2-F`) mới đi qua `clip_for_display()` để cắt về `[0.0, 1.0]` cho cửa sổ quan sát nhất quán.

### 2.4 Bản đồ sai số `|ảnh − gốc|` dùng chung `vmax`
Trong `demo/core/metrics.py`, hàm `compute_error_maps(preds, gt)` tính bản đồ sai số tuyệt đối `|pred - gt|` trên **ảnh thô chưa clip** của mọi phương pháp đang được chạy cho lát cắt đó, đồng thời tìm giá trị lớn nhất chung `vmax = max(|pred - gt|)` trên toàn bộ các phương pháp. Trên giao diện `app.py`, mọi ô heatmap sai số dùng chung bảng màu `"hot"` với `vmin=0.0` và `vmax=max(vmax, 1e-8)` để màu sắc phản ánh đúng mức độ sai lệch giữa các phương pháp.

### 2.5 Xác thực SHA-256, khớp góc checkpoint và tương thích PyTorch 2.6+
Trước khi khởi tạo trọng số từ tệp `.ckpt`, `demo/core/loaders.py` (`load_model`) thực hiện các lớp kiểm tra an toàn sau:
1. **Kiểm tra tệp & SHA-256:** Nếu `models.yaml` khai báo trường `sha256`, hàm `compute_file_sha256()` băm tệp `.ckpt` theo từng khối 1 MB và từ chối nạp (`ValueError`) nếu khác mã băm kỳ vọng.
2. **Kiểm tra khớp góc quét (`_verify_ckpt_angle_hparams`):** Đọc trước `hyper_parameters["start_ang"]` và `hyper_parameters["end_ang"]` trong tệp checkpoint (trên CPU) và đối chiếu với `angle_bounds_rad(angle)` (`abs_tol=1e-4`), chặn ngay trường hợp nạp nhầm checkpoint `90°` cho góc `120°` hoặc ngược lại.
3. **Tương thích PyTorch 2.6+ (`_torch_load_compat`):** Tạm đặt `weights_only=False` trong khi gọi `model_cls.load_from_checkpoint(...)` để Lightning nạp được siêu tham số trong checkpoint cũ một cách đồng nhất.
4. **Chế độ suy luận xác định:** `model.eval()` và chạy dưới `torch.inference_mode()` trong `run_method()`.

### 2.6 Cơ chế `ckpt: null` (`"Chưa có checkpoint"`)
- Trong `demo/core/registry.py`, nếu một mục mô hình khai báo `ckpt: null` (và `stub: false`), thuộc tính `entry.is_available` trả về `False` và `entry.status_text` là `"Chưa có checkpoint"` (không ném ngoại lệ khi đọc YAML).
- Ngược lại, nếu `ckpt` trỏ tới một đường dẫn khác `null` nhưng tệp không tồn tại trên đĩa, `load_registry_config()` sẽ ném `FileNotFoundError` kèm tên tệp ngay lúc khởi động để tránh lỗi ngầm.
- Trên giao diện `app.py` (ví dụ trong cấu hình kiểm thử `T-UI3` hoặc khi một mô hình đặt `ckpt: null`), checkbox của mô hình bị khóa (`disabled=True`), không chạy suy luận và hiển thị rõ `"Chưa có checkpoint"` ở khung ảnh cũng như mục *"Nguồn gốc mô hình"*.

### 2.7 Lưu ý thiết bị `auto` (GPU) vs `cpu` và cache `fbp_u`
- **Cơ chế chọn thiết bị (`resolve_device` & `force_astra_device`):**
  - `auto` chọn `cuda` nếu `torch.cuda.is_available()` là `True`, ngược lại chọn `cpu`.
  - Khi người dùng chọn `cpu` trên máy có GPU, `force_astra_device("cpu")` tạm thời ép `torch.cuda.is_available()` trả về `False` (có khóa luồng `_ASTRA_DEVICE_LOCK`) trong lúc dựng `LEARN_LA` / `SOLAR_DualMamba_LA` / `build_ops` để ODL dùng backend `astra_cpu` thay vì `astra_cuda`.
- **Khác biệt `astra_cpu` vs `astra_cuda` (CẢNH BÁO QUAN TRỌNG KHI CHẠY CPU):**
  - Toán tử chiếu ASTRA trên CPU khác bản CUDA dùng khi huấn luyện. Trên CPU, ảnh FBP lệch khỏi bộ đệm khoảng `3–4 %` (chuẩn L2 tương đối), còn mạng mở cuộn nhiều stage `LEARN` và `SOLAR v2-F` có thể **lệch hàng chục dB PSNR** (đo thực tế trên T7.2/T8: `LEARN 120°` CPU `max|ΔPSNR| = 23.14 dB`, `SOLAR v2-F 120°` CPU `max|ΔPSNR| = 12.59 dB`).
  - Khi thiết bị thực tế là CPU (kể cả khi chọn `auto` trên máy không có CUDA), giao diện **bắt buộc hiển thị cảnh báo màu vàng** ở đầu vùng kết quả và ngay trên bảng độ đo, đồng thời ghi rõ backend `astra_cpu` / `astra_cuda` bên dưới bảng.
  - **Bắt buộc dùng GPU (`Thiết bị = auto` trên máy có CUDA)** để tái lập số của Chương 5.
- **Đường suy luận FBP và bộ đệm `fbp_u`:**
  - Trong cả chế độ `Lát mẫu` và `Tải .npy`, phương pháp `FBP` đều chạy toán tử thật `build_cache_fbp_op` (lưới `512×512` FBP → `Resize((256, 256))`) sau warm-up và `torch.cuda.synchronize()`; trên `astra_cuda`, ảnh hiển thị trùng khít bộ đệm `fbp_u` (`0.000000`).
  - Mô hình `LEARN` và `SOLAR v2-F` ở chế độ `Lát mẫu` vẫn nhận `fbp_u` từ bộ đệm làm đầu vào đúng như khi huấn luyện và đánh giá trên HPC-UIT.

### 2.8 Lưu ý liêm chính khoa học & bảo mật dữ liệu
- **Số liệu một lát vs luận văn:** Mọi giá trị PSNR/SSIM/RMSE hiển thị trên web app là số đo của **một lát cắt đơn lẻ mang tính minh họa**. Mọi bảng tổng hợp kết quả trong luận văn chỉ được trích từ job đánh giá toàn tập trên cụm `hpc-uit:<jobid>`.
- **Thời gian chạy laptop:** Thời gian suy luận (giây) đo trên laptop sau 1 lần warm-up và `torch.cuda.synchronize()` (với CUDA); không gộp chung vào bảng latency chính thức của cụm `hpc-uit`.
- **Chú thích cố định:** Giao diện luôn hiển thị chân trang *"Kết quả trên một lát minh họa. Số liệu chính thức: Chương 5 của khóa luận."*
- **Tuân thủ thỏa thuận dữ liệu AAPM (DUA):** Chỉ chạy cục bộ trên `127.0.0.1`; tuyệt đối không công khai web ra Internet và không commit `demo/samples/`, `demo/checkpoints/`, `*.npy`, `*.ckpt`, `*.dcm`, `*.IMA` lên Git.

---

## 3. Input (Đầu vào)

### 3.1 Dữ liệu mẫu (`demo/samples/`) và `manifest.csv`
Cấu trúc thư mục dữ liệu mẫu (bị `.gitignore` chặn):
```text
demo/samples/
├── manifest.csv
├── 90/
│   ├── gt/*.npy       # Tensor float32 (1, 1, 256, 256) khi nạp qua load_sample
│   ├── sino/*.npy     # Tensor float32 (1, 1, 64, 512)
│   └── fbp_u/*.npy    # Tensor float32 (1, 1, 256, 256)
└── 120/
    ├── gt/*.npy
    ├── sino/*.npy
    └── fbp_u/*.npy
```
- **Tập bệnh nhân & quy tắc chọn lát cố định (`demo/tools/select_samples.py`):**
  - 4 bệnh nhân kiểm thử độc lập của AAPM: `L058`, `L064`, `L094`, `L107`.
  - Với mỗi bệnh nhân và mỗi góc quét (`90°`, `120°`), danh sách file được sắp xếp tăng dần theo tên và chọn 5 lát tại các phân vị cố định **`10%`, `30%`, `50%`, `70%`, `90%`** theo công thức chỉ số `round(p * (n - 1))`. Tổng cộng `4 × 5 × 2 = 40` bộ lát (`120` tệp `.npy`).
  - `_load_npy_as_4d_tensor` trong `demo/core/samples.py` đọc file bằng `np.load(..., allow_pickle=False)`, hỗ trợ mảng lưu dưới dạng `(H, W)`, `(1, H, W)` hoặc `(1, 1, H, W)` và chuẩn hóa về `torch.float32` shape:
    - `gt`: `(1, 1, 256, 256)`
    - `sino`: `(1, 1, 64, 512)`
    - `fbp_u`: `(1, 1, 256, 256)`
- **`demo/samples/manifest.csv` (`demo/tools/build_manifest.py`):**
  - Gồm 6 cột `angle,patient_id,slice_idx,file_stem,source_path,sha256` (121 dòng = 1 tiêu đề + 120 dòng cho 40 bộ × 3 loại tệp `gt`, `sino`, `fbp_u`), trích xuất `patient_id` và `slice_idx` bằng `baselines.eval_utils.parse_patient_and_slice_idx`.

### 3.2 Tệp sinogram `.npy` tải lên (chế độ `Tải .npy`)
Kiểm tra nghiêm ngặt tại `demo/core/upload.py` (`load_uploaded_sinogram` & `validate_sinogram`):
- **Định dạng tệp:** `.npy`, đọc từ bộ nhớ bằng `np.load(io.BytesIO(raw_bytes), allow_pickle=False)` — **cấm dữ liệu pickle**.
- **Kích thước hợp lệ (`VALID_SINO_SHAPES`):** `(64, 512)`, `(1, 64, 512)` hoặc `(1, 1, 64, 512)` -> tự động chuẩn hóa về Tensor `torch.float32` shape `(1, 1, 64, 512)`.
- **Kiểu dữ liệu hợp lệ:** chỉ chấp nhận mảng số thực (`np.number`); từ chối `object`, `bool`, chuỗi và số phức (`complexfloating`).
- **Tính hữu hạn:** không chứa `NaN` hoặc `Inf`. Mọi trường hợp không hợp lệ đều báo lỗi tiếng Việt rõ ràng trên giao diện, không gây sập ứng dụng.
- **Tệp sinogram mẫu có sẵn để kiểm thử nhanh (`demo/samples/upload_examples/`):**
  - `demo/samples/upload_examples/L058_00000022_90.npy` (`(64, 512)`, `float32`, trích trực tiếp từ sinogram mẫu góc `90°`).
  - `demo/samples/upload_examples/L058_00000022_120.npy` (`(64, 512)`, `float32`, trích trực tiếp từ sinogram mẫu góc `120°`).
  - Khi chạy từ đĩa CD, hai tệp này nằm tại `LA-CT_Viewer/SETUP/data/upload_examples/` (và được ánh xạ vào `SOURCE/demo/samples/upload_examples/`).
- **Lưu ý góc quét:** Tệp sinogram `64×512` của `90°` và `120°` có cùng kích thước mảng và không nhúng metadata góc; người dùng cần tự chọn đúng `Góc quét` tương ứng trên Sidebar.

### 3.3 Cấu hình registry (`config/models.yaml`, `models_stub.yaml`) và `.ckpt`
- **Tệp mặc định:** `demo/config/models.yaml` (có thể ghi đè bằng biến môi trường `DEMO_REGISTRY`, ví dụ `DEMO_REGISTRY=demo/config/models_stub.yaml`).
- **Các trường trong YAML:**
  - `samples_root`: đường dẫn thư mục dữ liệu mẫu (mặc định `demo/samples`).
  - `angles.<90|120>.<LEARN|SOLAR_DualMamba>`:
    - `class`: đường dẫn đầy đủ lớp mô hình (ví dụ `baselines.LEARN.models.LEARN_LA`, `baselines.SOLAR_DualMamba.models.SOLAR_DualMamba_LA`, hoặc `demo.core.stub.StubModel`).
    - `ckpt`: đường dẫn tệp `.ckpt` PyTorch Lightning (chứa `state_dict` và `hyper_parameters` có `start_ang`, `end_ang`), hoặc `null` nếu chưa có checkpoint.
    - `sha256`: mã băm SHA-256 của tệp `.ckpt` (hoặc `null`).
    - `train_job`, `test_job`: chuỗi mã job cụm (ví dụ `"hpc-uit:225093"`, `"hpc-uit:276245"` hoặc `null`).
    - `overrides`: từ điển tham số ghi đè khi nạp (ví dụ `{scan_impl: python}` cho `SOLAR_DualMamba`).
    - `stub`: `true`/`false` (chỉ bật trong cấu hình stub `models_stub.yaml`).
- **Trạng thái cấu hình hiện tại trong `demo/config/models.yaml`:**
  - `90°` — `LEARN`: `demo/checkpoints/LEARN_90_rerun/epoch=28-val_psnr=32.5138.ckpt` (`hpc-uit:225093`, `test hpc-uit:276245`).
  - `90°` — `SOLAR_DualMamba`: `demo/checkpoints/SOLAR_DualMamba_v2F_90/solar_dualmamba_la-epoch=29-val_psnr=32.6964-val_ssim=0.9181.ckpt` (`hpc-uit:242359`, `test hpc-uit:276245`, `scan_impl: python`).
  - `120°` — `LEARN`: `demo/checkpoints/LEARN_120/epoch=27-val_psnr=35.9203.ckpt` (`hpc-uit:126792`, `test hpc-uit:276245`).
  - `120°` — `SOLAR_DualMamba`: `demo/checkpoints/SOLAR_DualMamba_v2F_120/solar_dualmamba_la-epoch=28-val_psnr=36.2798-val_ssim=0.9517.ckpt` (`hpc-uit:241140`, `test hpc-uit:276245`, `scan_impl: python`).

### 3.4 Các điều khiển trên Sidebar (`demo/app.py`)

| Thành phần Sidebar | Key / Tùy chọn | Mô tả hoạt động |
| :--- | :--- | :--- |
| **Góc quét** | `angle`: `90°` \| `120°` | Chọn hình học Fan-Beam `90°` hoặc `120°` và tải bộ cấu hình/mẫu tương ứng |
| **Nguồn** | `source_mode`: `Lát mẫu` \| `Tải .npy` | Chuyển giữa chế độ chọn lát mẫu AAPM và tải sinogram `.npy` rời |
| **Bệnh nhân** *(khi `Lát mẫu`)* | `patient_{angle}`: `L058`, `L064`, `L094`, `L107` | Lọc danh sách lát mẫu theo mã bệnh nhân (khóa riêng theo góc) |
| **Lát cắt** *(khi `Lát mẫu`)* | `slice_{angle}_{patient_id}` + nút `◀ Trước` / `Sau ▶` | Chọn theo `file_stem` duy nhất, nhãn `"Lát k (chỉ số n)"`; kẹp biên an toàn |
| **Tải lên sinogram (.npy)** *(khi `Tải .npy`)* | `uploaded_sino` | Nút duyệt tệp `.npy` đầu vào (có tệp mẫu trong `upload_examples/`) |
| **Phương pháp** | `FBP`, `LEARN`, `SOLAR v2-F` *(khóa `SOLAR_DualMamba`)* | Tích chọn phương pháp chạy; tự động tắt & khóa nếu `ckpt: null` |
| **Thiết bị** | `device`: `auto` \| `cpu` | `auto` tự dùng GPU CUDA nếu có; `cpu` ép chạy CPU (`astra_cpu`, có cảnh báo) |
| **Vùng quan tâm (ROI)** | `Phóng to ROI`, `Tọa độ x` (`0..240`), `Tọa độ y` (`0..240`), `Kích thước ROI` (`16..128`) | Bước nhảy `8`, mặc định `(x=80, y=80, size=64)`; phóng to đồng bộ cùng vùng trên mọi ảnh |
| **Nút thực thi** | `Tái tạo` (`reconstruct_btn`) | Kích hoạt chạy suy luận các phương pháp đã chọn; đổi lựa chọn sẽ xóa kết quả cũ |
| **Nạp trước mô hình** | `Nạp trước mô hình` (`preload_models_btn`) | Nạp và warm-up cả 4 mô hình qua `_cached_load_model` (tự chạy khi mở trên GPU) |

---

## 4. Hướng dẫn chạy từng bước

### Bước 1: Kiểm tra môi trường nền
1. Đảm bảo máy đã có **Python 3.12** tại `/usr/bin/python3.12` (không dùng Python hệ thống 3.14 hay conda vì `torch==2.8.0+cu128` và `numpy==1.26.4` không tương thích Python 3.14):
   ```bash
   /usr/bin/python3.12 --version
   ```
2. Kiểm tra đang đứng ở thư mục gốc của repo cha `NCKH-CT-Reconstruction` chứa cả `baselines/` và `demo/`:
   ```bash
   cd temp-github/NCKH-CT-Reconstruction
   ls baselines/LEARN/models.py baselines/SOLAR_DualMamba/models.py baselines/eval_utils.py demo/app.py
   ```
3. *(Tùy chọn)* Kiểm tra GPU NVIDIA nếu muốn chạy ở chế độ `auto` (CUDA):
   ```bash
   nvidia-smi
   ```

### Bước 2: Tạo venv `demo/.venv` và cài đặt các gói ghim
> **Bắt buộc:** Toàn bộ thư viện cài riêng vào `demo/.venv`. Không cài vào `~/.local`, không dùng conda, **không cài `mamba-ssm`**.

```bash
cd temp-github/NCKH-CT-Reconstruction
/usr/bin/python3.12 -m venv demo/.venv
source demo/.venv/bin/activate
python -m pip install --upgrade pip

# 1. Cài PyTorch + torchvision bản CUDA 12.8
pip install "torch==2.8.0+cu128" "torchvision==0.23.0+cu128" --index-url https://download.pytorch.org/whl/cu128

# 2. Cài các thư viện khoa học, giao diện Streamlit và kiểm thử đúng phiên bản ghim
pip install "pytorch-lightning==2.5.0" "torchmetrics==1.8.2" "numpy==1.26.4" "scipy==1.13.1" \
            "matplotlib==3.9.2" "einops==0.8.0" "future==1.0.0" \
            "streamlit==1.68.0" "pyarrow==19.0.1" "pyyaml==6.0.4" "pytest==8.3.5"

# 3. Cài astra-toolbox và odl với --no-deps để không xung đột phiên bản numpy/torch
pip install --no-deps "astra-toolbox==2.3.0" "odl==0.8.3"
```

Ghi chú về các gói ghim trong `demo/requirements-demo.txt`:
- `future==1.0.0`: cần cho `odl==0.8.3` (`past.types.basestring`) khi cài bằng `--no-deps`.
- `pyarrow==19.0.1`: tương thích với `numpy==1.26.4` khi Streamlit dựng `st.dataframe` (`pyarrow >= 20` đòi `numpy >= 2.0`).
- `pytest==8.3.5` kèm `demo/pytest.ini` (`addopts = -p no:odl_plugins`): tránh plugin `odl_plugins` lỗi trên pytest ≥ 9 và ngăn nạp `astra` trước `torch`.

### Bước 3: Kiểm tra import
Luôn kiểm tra bằng cách import **`torch` trước `odl` và `astra`** (để PyTorch nạp `libcudart.so.12` từ gói `nvidia-cuda-runtime-cu12` trong `demo/.venv`):

```bash
cd temp-github/NCKH-CT-Reconstruction
source demo/.venv/bin/activate
PYTHONPATH=. python -c "
import torch, odl, astra, streamlit
from baselines.LEARN.models import LEARN_LA
from baselines.SOLAR_DualMamba.models import SOLAR_DualMamba_LA
from baselines.eval_utils import compute_slice_metrics
print('torch:', torch.__version__, '| cuda:', torch.cuda.is_available())
print('imports OK')
"
```

### Bước 4: Chuẩn bị dữ liệu mẫu & `manifest.csv` (hoặc dùng chế độ stub)

**Tùy chọn A — Chế độ stub (không cần checkpoint thật):**
- Sử dụng `DEMO_REGISTRY=demo/config/models_stub.yaml` để khởi chạy `StubModel` cho kiểm thử giao diện hoặc trình diễn cấu trúc UI.
- Nếu chưa có `demo/samples/`, vẫn có thể dùng đầy đủ chế độ `Tải .npy` với bất kỳ tệp sinogram `(64, 512)` hợp lệ nào.

**Tùy chọn B — Chuẩn bị dữ liệu mẫu thật và `manifest.csv`:**
1. Nếu cần lọc danh sách 5 lát/bệnh nhân từ danh sách file đầy đủ trên tập test theo quy tắc `10/30/50/70/90%`, chạy:
   ```bash
   PYTHONPATH=. python demo/tools/select_samples.py \
       --files-list <duong_dan_danh_sach_ten_file.txt> \
       --output selected_files.txt
   ```
   *(Hoặc dùng `--input-dir <thu_muc_chua_npy>` nếu quét trực tiếp thư mục cục bộ.)*
2. Đặt đủ 40 bộ `(gt, sino, fbp_u)` vào `demo/samples/{90,120}/{gt,sino,fbp_u}/<file_stem>.npy` và đặt các checkpoint `.ckpt` vào `demo/checkpoints/<ten_thu_muc>/`, cập nhật đường dẫn & `sha256` trong `demo/config/models.yaml`.
3. Tạo `demo/samples/manifest.csv`:
   ```bash
   PYTHONPATH=. python demo/tools/build_manifest.py --samples-root demo/samples
   ```

### Bước 5: Chạy bộ kiểm thử (`pytest`)

```bash
cd temp-github/NCKH-CT-Reconstruction
source demo/.venv/bin/activate
PYTHONPATH=. pytest demo/tests -q -rs
```

Phân loại yêu cầu tài nguyên của các bộ kiểm thử trong `demo/tests/`:

| Tệp kiểm thử | Cần GPU CUDA | Cần `demo/samples/` | Cần checkpoint thật | Ghi chú |
| :-- | :-: | :-: | :-: | :-- |
| `test_env.py` (`T-ENV0..2`) | Không | Không | Không | Xác nhận đúng `demo/.venv` và phiên bản ghim trong `requirements-demo.txt` |
| `test_unit.py` (`T-U1..11`) | Không | Không | Không | Kiểm thử đơn vị hàm lõi (metric, upload, registry, manifest, stub) |
| `test_operators_and_checkpoints.py` | Tùy chọn | Không | Không | Kiểm toán tử `build_ops`/`build_cache_fbp_op`, SHA-256 và lệch góc trên CPU/GPU |
| `test_ui.py` (`T-UI1..4'`) | Tùy chọn | Một phần | Một phần | Các test stub chạy không cần GPU; phần `models.yaml` thật tự skip nếu thiếu mẫu/ckpt |
| `test_integration.py` (`T-DATA1`, `T-INT1..4`) | **Có** (cho T-INT2 ngưỡng GPU) | **Có** (120 tệp) | **Có** (4 `.ckpt`) | Khi không có `reports/` (vd: chạy từ đĩa CD) hoặc bật `LA_CT_FORCE_REFERENCE_CSV=1`, **`T-INT2` tự dùng `demo/config/reference_metrics.csv`** và KHÔNG bị skip |
| `test_defense_hardening.py` | Một phần (`T-INT5`, `T-INT2-REF`) | Một phần (`T-UI5`, `T-UI5b`, `T-UI2'`, `T-INT5`) | Một phần (`T-UI5`, `T-UI5b`, `T-INT2-REF`) | Kiểm hồi quy bảo vệ; `T-REF` tự skip nếu không có `reports/hpc-uit-55p/` (trên đĩa CD) |

### Bước 6: Khởi chạy ứng dụng trên `127.0.0.1` và thao tác giao diện
1. **Cách khuyến nghị (một lệnh có tự kiểm tra trước khi chạy):**
   ```bash
   bash demo/run_demo.sh
   ```
   Có thể gọi `bash /đường/dẫn/tới/demo/run_demo.sh` từ bất kỳ thư mục nào; script tự `cd` về gốc repo, kích hoạt `demo/.venv`, chạy `demo/tools/preflight.py --defense` (dừng ngay nếu có `FAIL`), rồi mở Streamlit chỉ nghe trên `127.0.0.1:8501` với các cờ cấu hình dòng lệnh (`--server.headless false --browser.gatherUsageStats false --server.fileWatcherType none`; **không** dùng `demo/.streamlit/config.toml`).
   *(Ghi chú: chạy tự động không mở trình duyệt có thể đặt biến môi trường `STREAMLIT_SERVER_HEADLESS=true` trước `bash demo/run_demo.sh`.)*
2. *(Tùy chọn)* Chạy chế độ stub không cần checkpoint thật:
   ```bash
   source demo/.venv/bin/activate
   DEMO_REGISTRY=demo/config/models_stub.yaml PYTHONPATH=. streamlit run demo/app.py --server.address 127.0.0.1 --server.fileWatcherType none
   ```
3. Mở trình duyệt truy cập `http://127.0.0.1:8501`. Khi chạy lần đầu trên GPU, ứng dụng tự động nạp trước và warm-up cả 4 mô hình kèm thanh tiến độ (hoặc bấm nút **Nạp trước mô hình** ở thanh bên).
4. Trên Sidebar bên trái:
   - Chọn **Góc quét** (`90°` hoặc `120°`).
   - Chọn **Nguồn** (`Lát mẫu` -> chọn **Bệnh nhân** & **Lát cắt** hoặc bấm `◀ Trước` / `Sau ▶`; hoặc `Tải .npy` -> tải `demo/samples/upload_examples/L058_00000022_{90,120}.npy` hoặc tệp sinogram `64×512` khác).
   - Tích chọn các **Phương pháp** khả dụng (`FBP`, `LEARN`, `SOLAR v2-F`).
   - Chọn **Thiết bị** (`auto` để dùng GPU CUDA, hoặc `cpu` — có cảnh báo lệch số khóa luận).
   - *(Tùy chọn)* Tích **Phóng to ROI** và chỉnh `Tọa độ x`, `Tọa độ y`, `Kích thước ROI`.
5. Bấm nút **Tái tạo** để chạy suy luận và xem kết quả trên màn hình chính. Khi đổi góc, lát cắt, thiết bị hoặc tập phương pháp, kết quả cũ được xóa ngay và nhắc bấm **Tái tạo** lại.

---

## 5. Output (Đầu ra)

### 5.1 Đầu ra CLI
- **`demo/tools/select_samples.py`:** In danh sách tên tệp đại diện theo phân vị `10/30/50/70/90%` ra terminal hoặc ghi tệp văn bản qua `--output`.
- **`demo/tools/build_manifest.py`:** Xuất tệp `demo/samples/manifest.csv` gồm `121` dòng (1 dòng header + 120 dòng cho 40 bộ mẫu × 3 tệp `gt`, `sino`, `fbp_u`) kèm mã `sha256` từng tệp, và in `[INFO] Đã ghi manifest thành công: ...`.
- **`pytest demo/tests -v`:** Báo cáo trạng thái `PASSED` / `SKIPPED` / `FAILED` từng ca kiểm thử ở Môi trường, Mức A, Mức B và Mức C.

### 5.2 Đầu ra giao diện web (`LA-CT Viewer`)
Khi bấm **Tái tạo**, màn hình chính hiển thị lần lượt từ trên xuống dưới:

1. **Miền chiếu (Sinogram 64×512):**
   - Cột trái: `Sinogram đầu vào (64×512)` (biểu đồ thang xám kèm thanh màu).
   - Cột phải: `Sinogram SOLAR v2-F phục hồi (64×512)` nếu `SOLAR v2-F` được chạy và trả về `sino_restored`; nếu `SOLAR v2-F` có `ckpt: null`, hiển thị hộp thông báo `SOLAR v2-F: Chưa có checkpoint`.
2. **Ảnh tái tạo (cửa sổ hiển thị `[0, 1]`):**
   - Dãy cột ngang gồm `Gốc` *(chỉ hiển thị ở chế độ `Lát mẫu`)*, `FBP`, `LEARN`, `SOLAR v2-F` đã được cắt qua `clip_for_display` về `[0, 1]`.
   - Mô hình nào có `ckpt: null` sẽ hiển thị khối thông báo `Chưa có checkpoint`.
3. **Phóng to ROI (`x=x0:x1, y=y0:y1`)** *(hiển thị khi bật `Phóng to ROI`)*:
   - Cắt đúng cùng vùng `(y0:y1, x0:x1)` trên tất cả các ảnh đang hiển thị (`Gốc` nếu có và từng phương pháp đã chọn) để phóng lớn chi tiết giải phẫu.
4. **Bản đồ sai số tuyệt đối `|ảnh − gốc|` (cùng thang màu)** *(chỉ hiển thị ở chế độ `Lát mẫu`)*:
   - Cột `Gốc` hiển thị chú thích `Thang màu chung: [0.0000, <vmax>]`.
   - Các cột phương pháp hiển thị heatmap `cmap="hot"` của `|ảnh_thô − gốc|` trên cùng dải `[0.0, max(vmax, 1e-8)]`.
5. **Bảng chỉ số định lượng lát hiện tại và thời gian suy luận:**
   - Gồm 6 cột: `Phương pháp | PSNR (dB) | SSIM | RMSE | Thời gian (s) | Thiết bị`.
   - Ở chế độ `Lát mẫu`: `PSNR` (2 chữ số thập phân, hoặc `∞` nếu ảnh trùng khít tuyệt đối), `SSIM` (4 chữ số), `RMSE` (6 chữ số) tính từ ảnh thô chưa clip; `Thời gian (s)` (4 chữ số); `Thiết bị` ghi `"CPU"` hoặc tên GPU thực tế (ví dụ `"NVIDIA GeForce RTX 3050 6GB Laptop GPU"`).
   - Ở chế độ `Tải .npy`: do không có ảnh gốc `gt`, ba cột `PSNR (dB)`, `SSIM`, `RMSE` hiển thị dấu **`"—"`**, đồng thời đầu trang hiển thị cảnh báo: *"Sinogram không ghi góc quét; hãy chắc chắn đã chọn đúng góc."* (vẫn hiển thị `Thời gian (s)` và `Thiết bị`).
6. **Nguồn gốc mô hình:**
   - Hiển thị danh sách tên file checkpoint (hoặc `Stub (kiểm thử)` / `Chưa có checkpoint` / `Chưa cấu hình`) và mã job cụm `hpc-uit:<jobid>` (kèm `test <jobid>` nếu có) cho `LEARN` và `SOLAR v2-F` theo đúng góc quét đang chọn.
7. **Chân trang cố định:**
   - Dòng phân cách ngang và thông điệp: *"Kết quả trên một lát minh họa. Số liệu chính thức: Chương 5 của khóa luận."*

---

## 6. Chạy từ bản đóng gói đĩa CD (`LA-CT_Viewer/`)

Gói đĩa CD được dựng tự động bằng lệnh `python demo/tools/make_package.py --out <thư_mục_đích>` từ danh sách tường minh `demo/PACKAGE_MANIFEST.txt`. **Chỉ kiểm thử trên Linux.**

### 6.1 Cấu trúc thư mục trên đĩa CD

```text
LA-CT_Viewer/
├── SETUP/
│   ├── requirements-demo.txt     # Danh sách gói Python ghim phiên bản
│   ├── HUONG_DAN_CHAY.md         # Tài liệu này
│   ├── checkpoints/              # 4 tệp checkpoint .ckpt chính thức (LEARN, SOLAR v2-F x 90°/120°)
│   └── data/                     # 20 lát mẫu x 2 góc (120 tệp .npy), manifest.csv và upload_examples/
└── SOURCE/
    ├── baselines/                # eval_utils.py, LEARN/models.py, SOLAR_DualMamba/{__init__.py,models.py}
    ├── data/
    │   └── split_guards.py       # Mô-đun kiểm chia tập AAPM được baselines.eval_utils nhập
    └── demo/                     # app.py, run_demo.sh, config/ (gồm reference_metrics.csv), core/, tools/, tests/
        ├── samples     -> ../../SETUP/data
        └── checkpoints -> ../../SETUP/checkpoints
```

> **Lưu ý khi chép qua hệ tệp không hỗ trợ symlink (vd: FAT32 / Windows):** nếu `SOURCE/demo/samples` hoặc `SOURCE/demo/checkpoints` không còn là liên kết hợp lệ trên máy Linux đích, chạy:
> ```bash
> cd LA-CT_Viewer/SOURCE
> ln -sfn ../../SETUP/data demo/samples
> ln -sfn ../../SETUP/checkpoints demo/checkpoints
> ```

### 6.2 Các bước cài đặt và chạy kiểm thử nguyên văn (`T-PKG1`)

1. Chép thư mục `LA-CT_Viewer/` sang ổ đĩa ghi được trên máy Linux (có Python 3.12 và mạng Internet **chỉ một lần** để cài gói pip):
   ```bash
   cd LA-CT_Viewer/SOURCE
   ```
2. Tạo môi trường ảo `demo/.venv` và cài đúng phiên bản ghim trong `SETUP/requirements-demo.txt`:
   ```bash
   /usr/bin/python3.12 -m venv demo/.venv
   source demo/.venv/bin/activate
   python -m pip install --upgrade pip
   pip install "torch==2.8.0+cu128" "torchvision==0.23.0+cu128" --index-url https://download.pytorch.org/whl/cu128
   pip install "pytorch-lightning==2.5.0" "torchmetrics==1.8.2" "numpy==1.26.4" "scipy==1.13.1" \
               "matplotlib==3.9.2" "einops==0.8.0" "future==1.0.0" \
               "streamlit==1.68.0" "pyarrow==19.0.1" "pyyaml==6.0.4" "pytest==8.3.5"
   pip install --no-deps "astra-toolbox==2.3.0" "odl==0.8.3"
   ```
3. Kiểm tra tự động toàn diện bằng preflight (chế độ bảo vệ `--defense`):
   ```bash
   PYTHONPATH=. python demo/tools/preflight.py --defense
   ```
   *(Lưu ý: không có GPU thì dùng `PYTHONPATH=. python demo/tools/preflight.py` sẽ chỉ báo `WARN`; khi chạy suy luận trên CPU sẽ hiện cảnh báo lệch số khóa luận.)*
4. Chạy bộ kiểm thử tự động (`T-INT2` tự dùng `demo/config/reference_metrics.csv`, KHÔNG bị skip dù không có `reports/`):
   ```bash
   PYTHONPATH=. pytest demo/tests -q -rs
   ```
5. Khởi chạy ứng dụng bằng một lệnh (có thể tắt mạng sau bước 2):
   ```bash
   bash demo/run_demo.sh
   ```
   Mở `http://127.0.0.1:8501`, chọn lát mẫu hoặc tải `demo/samples/upload_examples/L058_00000022_90.npy` / `L058_00000022_120.npy` để tái tạo.
