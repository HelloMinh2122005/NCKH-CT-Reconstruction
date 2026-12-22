# LA-CT Viewer — Ứng dụng Demo Tái tạo Ảnh CT Góc Giới Hạn

Ứng dụng web **Streamlit** chạy cục bộ (`127.0.0.1`) để minh họa trực quan và so sánh ba phương pháp tái tạo ảnh cắt lớp vi tính góc giới hạn (Limited-Angle CT): **FBP**, **LEARN** và **SOLAR v2-F** *(khóa nội bộ: `SOLAR_DualMamba`)* trên hai cung quét **90°** (`[-45°, +45°]`) và **120°** (`[-60°, +60°]`).

Ứng dụng hỗ trợ hai nguồn đầu vào (**Lát mẫu** từ tập kiểm thử AAPM và **Tải .npy** sinogram rời kích thước `64×512`), hiển thị sinogram đầu vào & sinogram phục hồi của SOLAR v2-F, dãy ảnh tái tạo trên cùng cửa sổ `[0, 1]`, bản đồ sai số tuyệt đối `|ảnh − gốc|` dùng chung thang màu `vmax`, vùng phóng to **ROI**, bảng chỉ số **PSNR / SSIM / RMSE / Thời gian suy luận / Thiết bị**, và nguồn gốc checkpoint (`hpc-uit:<jobid>`).

> **Lưu ý nền tảng:** Bộ mã nguồn, gói đóng gói và quy trình dưới đây **chỉ được kiểm thử trên Linux** (máy bảo vệ: RTX 3050 6GB Laptop GPU, Python 3.12).
>
> **Khởi chạy nhanh bằng một lệnh (chế độ bảo vệ):**
> ```bash
> bash demo/run_demo.sh
> ```
>
> **Xem hướng dẫn chi tiết và giải thích kỹ thuật đầy đủ tại:** [`HUONG_DAN_CHAY.md`](./HUONG_DAN_CHAY.md)

---

## 1. Điều kiện phụ thuộc vào repo cha `NCKH-CT-Reconstruction`

`demo/` **không phải gói độc lập hoàn toàn** mà tái sử dụng trực tiếp toán tử hình học, kiến trúc mạng, hàm tính chỉ số và hàm kiểm chia tập dữ liệu từ repository cha `NCKH-CT-Reconstruction`:

- `baselines.LEARN.models` (`LEARN_LA` và `LEARN_LA.radon_transform` dùng chung hình học Fan-Beam `600/290 mm`, `64` góc chiếu, `512` detector, lưới ảnh `256×256`).
- `baselines.SOLAR_DualMamba.models` (`SOLAR_DualMamba_LA` với cơ chế ép `scan_impl="python"` khi máy cục bộ không cài `mamba-ssm`).
- `baselines.eval_utils` (`compute_slice_metrics` và `parse_patient_and_slice_idx`).
- `data.split_guards` (`assert_aapm_split_counts`, được `baselines.eval_utils` import).

Do đó:
1. Thư mục `demo/` **bắt buộc đặt tại `NCKH-CT-Reconstruction/demo/`** (hoặc `LA-CT_Viewer/SOURCE/demo/` khi chạy từ gói đĩa CD).
2. Mọi lệnh kiểm thử (`pytest`), chuẩn bị dữ liệu (`tools/*.py`) và khởi chạy giao diện (`streamlit run`) phải chạy từ **thư mục gốc repo cha** (`NCKH-CT-Reconstruction`) kèm `PYTHONPATH=.` (riêng `bash demo/run_demo.sh` có thể gọi từ bất kỳ thư mục nào vì script tự `cd` về gốc repo).

---

## 2. Cấu trúc thư mục `demo/`

| Đường dẫn | Vai trò | Trạng thái Git |
| :--- | :--- | :--- |
| `__init__.py` | Khai báo gói `demo` | Theo dõi |
| `app.py` | Giao diện web Streamlit (`LA-CT Viewer`), điều phối, cảnh báo CPU và lưu đệm | Theo dõi |
| `run_demo.sh` | Script khởi chạy một lệnh: kích hoạt `demo/.venv`, chạy `preflight.py --defense`, mở Streamlit chỉ nghe `127.0.0.1` với cờ dòng lệnh tường minh | Theo dõi |
| `core/` | Thư viện lõi: `samples.py`, `upload.py`, `operators.py`, `registry.py`, `loaders.py`, `inference.py`, `metrics.py`, `ui_helpers.py`, `stub.py`, `__init__.py` | Theo dõi |
| `config/` | `models.yaml` (checkpoint chính thức), `models_stub.yaml` (stub kiểm thử), `reference_metrics.csv` (120 dòng tham chiếu `hpc-uit:276245` cho `T-INT2`) | Theo dõi |
| `tools/` | `preflight.py`, `make_package.py`, `build_reference.py`, `record_demo.py`, `select_samples.py`, `build_manifest.py`, `__init__.py` | Theo dõi |
| `tests/` | Bộ **64 bài kiểm thử** (`test_env.py`, `test_unit.py`, `test_operators_and_checkpoints.py`, `test_ui.py`, `test_integration.py`, `test_defense_hardening.py`, `conftest.py`, `README.md`) | Theo dõi |
| `PACKAGE_MANIFEST.txt` | Danh sách tường minh các tệp đưa vào bản đóng gói đĩa CD `LA-CT_Viewer/{SOURCE,SETUP}` | Theo dõi |
| `requirements-demo.txt` | Danh sách gói và phiên bản ghim cho Python 3.12 | Theo dõi |
| `pytest.ini` | Tắt plugin `odl_plugins` (`-p no:odl_plugins`) tránh nạp `astra` trước `torch` | Theo dõi |
| `README.md` | Tài liệu tổng quan, cài đặt và danh mục công cụ | Theo dõi |
| `HUONG_DAN_CHAY.md` | Hướng dẫn chi tiết 6 phần (Giới thiệu, Kỹ thuật, Input, Từng bước, Output, Đĩa CD) | Theo dõi |
| `.gitignore` | Quy tắc chặn môi trường ảo, cache, dữ liệu `.npy`/DICOM và checkpoint | Theo dõi |
| `samples/` | 20 lát mẫu × 2 góc (`{90,120}/{gt,sino,fbp_u}/*.npy`), `manifest.csv` và `upload_examples/L058_00000022_{90,120}.npy` | **Bị git ignore** |
| `checkpoints/` | 4 trọng số `.ckpt` chính thức tải từ cụm `hpc-uit` | **Bị git ignore** |
| `.venv/` | Môi trường ảo Python 3.12 riêng cho `demo` | **Bị git ignore** |
| `__pycache__/`, `.pytest_cache/` | Tệp biên dịch Python và cache kiểm thử | **Bị git ignore** |

---

## 3. Cài đặt môi trường từ đầu (`demo/.venv`)

> **Bắt buộc dùng `/usr/bin/python3.12`.** Không dùng conda, không dùng Python hệ thống (3.14), không cài gói vào `~/.local`. Toàn bộ thư viện cài riêng trong `demo/.venv`. **Không cài `mamba-ssm`** và **không cài `playwright` vào `demo/.venv`**.

### 3.1 Tạo venv và cài đặt các gói ghim (khớp `demo/requirements-demo.txt`)

```bash
cd temp-github/NCKH-CT-Reconstruction   # hoặc: cd LA-CT_Viewer/SOURCE
/usr/bin/python3.12 -m venv demo/.venv
source demo/.venv/bin/activate
python -m pip install --upgrade pip

# 1. PyTorch + torchvision bản CUDA 12.8
pip install "torch==2.8.0+cu128" "torchvision==0.23.0+cu128" --index-url https://download.pytorch.org/whl/cu128

# 2. Các gói khoa học, giao diện Streamlit và kiểm thử đúng phiên bản ghim
pip install "pytorch-lightning==2.5.0" "torchmetrics==1.8.2" "numpy==1.26.4" "scipy==1.13.1" \
            "matplotlib==3.9.2" "einops==0.8.0" "future==1.0.0" \
            "streamlit==1.68.0" "pyarrow==19.0.1" "pyyaml==6.0.4" "pytest==8.3.5"

# 3. Cài astra-toolbox và odl với --no-deps để không xung đột phiên bản numpy/torch
pip install --no-deps "astra-toolbox==2.3.0" "odl==0.8.3"
```

Ghi chú phiên bản ghim trong [`requirements-demo.txt`](./requirements-demo.txt):
- `future==1.0.0`: bắt buộc cho `odl==0.8.3` (`past.types.basestring`) khi cài bằng `--no-deps`.
- `pyarrow==19.0.1`: giữ tương thích với `numpy==1.26.4` (`pyarrow >= 20` đòi `numpy >= 2.0`).
- `pytest==8.3.5` kèm [`pytest.ini`](./pytest.ini) (`-p no:odl_plugins`): tránh lỗi plugin `odl_plugins` và ngăn nạp `astra` trước `torch`.

### 3.2 Kiểm tra nhanh môi trường & import

Luôn import `torch` **trước** `odl` và `astra` để PyTorch nạp `libcudart.so.12`:

```bash
PYTHONPATH=. python -c "import torch, odl, astra, streamlit; print('torch:', torch.__version__, '| cuda:', torch.cuda.is_available())"
```

---

## 4. Khởi chạy ứng dụng & chế độ stub

### 4.1 Khởi chạy chính thức bằng một lệnh (`run_demo.sh`)

```bash
bash demo/run_demo.sh
```

Script `demo/run_demo.sh`:
1. Tự chuyển về thư mục gốc repo (`NCKH-CT-Reconstruction` hoặc `LA-CT_Viewer/SOURCE`).
2. Kích hoạt `demo/.venv` và đặt `PYTHONPATH=.`.
3. Chạy `python demo/tools/preflight.py --defense --port "${DEMO_PORT:-8501}"` (dừng ngay nếu có `FAIL`).
4. Khởi chạy Streamlit chỉ lắng nghe trên `127.0.0.1:${DEMO_PORT:-8501}` với các cờ dòng lệnh tường minh (`--server.headless "${STREAMLIT_SERVER_HEADLESS:-false}" --browser.gatherUsageStats false --server.fileWatcherType none`). Không dùng `.streamlit/config.toml`.

Mở trình duyệt tại `http://127.0.0.1:8501`.

### 4.2 Khởi chạy ở chế độ kiểm thử tự động (headless)

```bash
STREAMLIT_SERVER_HEADLESS=true DEMO_PORT=8501 bash demo/run_demo.sh
```

Endpoint sức khỏe: `http://127.0.0.1:8501/_stcore/health` (HTTP `200`, nội dung `ok`).

### 4.3 Khởi chạy ở chế độ stub (khi chưa có checkpoint thật)

```bash
cd temp-github/NCKH-CT-Reconstruction
source demo/.venv/bin/activate
DEMO_REGISTRY=demo/config/models_stub.yaml PYTHONPATH=. streamlit run demo/app.py \
    --server.address 127.0.0.1 --server.fileWatcherType none
```

### 4.4 Dữ liệu mẫu tải lên (`upload_examples/`)

Trong chế độ **Tải .npy**, có sẵn 2 tệp sinogram mẫu (`(64, 512)`, `float32`) để kiểm thử nhanh:
- `demo/samples/upload_examples/L058_00000022_90.npy` (góc `90°`)
- `demo/samples/upload_examples/L058_00000022_120.npy` (góc `120°`)

> Trong gói đĩa CD, hai tệp này nằm tại `LA-CT_Viewer/SETUP/data/upload_examples/` (và được ánh xạ vào `SOURCE/demo/samples/upload_examples/`). Vì tệp sinogram không nhúng metadata góc, phải chọn đúng **Góc quét** tương ứng trên Sidebar.

### 4.5 Cảnh báo quan trọng khi chạy trên CPU

- Khi thiết bị thực tế là CPU (`Thiết bị = cpu` hoặc `auto` trên máy không có CUDA), ODL chuyển sang backend `astra_cpu` thay vì `astra_cuda` dùng khi huấn luyện trên HPC-UIT.
- Sai lệch số liệu trên CPU có thể lên tới **hàng chục dB PSNR** (đo thực tế trên `T7.2`/bộ kiểm thử: `LEARN 120°` CPU `max|ΔPSNR| = 23.14 dB`, `SOLAR v2-F 120°` CPU `max|ΔPSNR| = 12.59 dB`).
- Giao diện `LA-CT Viewer` **hiển thị cảnh báo màu vàng rõ ràng** ở đầu vùng kết quả và ngay trên bảng chỉ số khi chạy trên CPU. **Bắt buộc dùng GPU CUDA (`Thiết bị = auto`)** để tái lập số liệu của Chương 5.

---

## 5. Bộ công cụ kiểm tra, đóng gói và quay video dự phòng (`demo/tools/`)

| Công cụ | Cách chạy (từ thư mục gốc repo, trong `demo/.venv`) | Công dụng |
| :--- | :--- | :--- |
| `preflight.py` | `PYTHONPATH=. python demo/tools/preflight.py --defense [--port 8501] [--skip-inference]` | Tự kiểm tra phiên bản Python/gói, GPU/`astra_cuda`, SHA-256 4 checkpoint, 120 tệp mẫu, cổng trống và đối chiếu nhanh 6 ca với `reference_metrics.csv`. Chế độ `--defense` báo `FAIL` nếu thiếu GPU/`astra_cuda`. |
| `make_package.py` | `PYTHONPATH=. python demo/tools/make_package.py --out <thu_muc_dich> [--copy-links]` | Đọc [`PACKAGE_MANIFEST.txt`](./PACKAGE_MANIFEST.txt) để dựng gói đĩa CD `LA-CT_Viewer/{SOURCE,SETUP}` (chỉ gồm mã nguồn, cấu hình, checkpoint chính thức và dữ liệu mẫu; loại trừ `.venv`, `.git`, cache). |
| `build_reference.py` | `PYTHONPATH=. python demo/tools/build_reference.py [--manifest demo/samples/manifest.csv] [--output demo/config/reference_metrics.csv]` | Sinh tự động [`config/reference_metrics.csv`](./config/reference_metrics.csv) (120 dòng = 20 lát mẫu × 2 góc × 3 phương pháp, job `hpc-uit:276245`) từ các CSV `_ssimfp64` trong `reports/`. |
| `record_demo.py` | `uv run --no-project --with playwright python demo/tools/record_demo.py [--out-dir ...] [--url ...] [--port 8501] [--no-start-server]` | Quay video dự phòng (`.webm` → `.mp4` qua `ffmpeg`) và chụp 6 ảnh PNG kịch bản `T-E2E1` bằng Chromium headless. **Không** cài `playwright` vào `demo/.venv`. |
| `select_samples.py` | `PYTHONPATH=. python demo/tools/select_samples.py --files-list <ds.txt> --output selected.txt` | Chọn cố định 5 lát/bệnh nhân theo phân vị `10/30/50/70/90%`. |
| `build_manifest.py` | `PYTHONPATH=. python demo/tools/build_manifest.py --samples-root demo/samples` | Sinh `demo/samples/manifest.csv` (120 dòng dữ liệu + 1 dòng tiêu đề, kèm SHA-256). |

---

## 6. Chạy bộ kiểm thử tự động (`64` bài kiểm thử)

```bash
cd temp-github/NCKH-CT-Reconstruction   # hoặc: cd LA-CT_Viewer/SOURCE
source demo/.venv/bin/activate
PYTHONPATH=. pytest demo/tests -q -rs
```

| Tệp kiểm thử | Nội dung chính | Ghi chú khi chạy từ gói CD (không có `reports/`) |
| :--- | :--- | :--- |
| `test_env.py` | Kiểm đúng `demo/.venv` và phiên bản gói ghim trong `requirements-demo.txt` | Chạy đầy đủ, không cần GPU |
| `test_unit.py` | Kiểm thử đơn vị hàm lõi (metric, upload, registry, manifest, stub) | Chạy đầy đủ, không cần GPU |
| `test_operators_and_checkpoints.py` | Kiểm toán tử `build_ops`/`build_cache_fbp_op`, SHA-256 và phát hiện lệch góc `.ckpt` | CPU luôn chạy; phần GPU tự chạy khi có CUDA |
| `test_ui.py` | Kiểm giao diện Streamlit bằng `AppTest` (stub và cấu hình thật) | Tự bỏ qua phần cần checkpoint thật nếu thiếu `.ckpt` |
| `test_integration.py` | `T-DATA1`, `T-INT1` (`fbp_op` 512→256 vs cache), **`T-INT2`** (đối chiếu 20 lát × 4 mô hình với `hpc-uit:276245`), `T-INT3/4` | Khi không có `reports/` hoặc đặt `LA_CT_FORCE_REFERENCE_CSV=1`, **`T-INT2` tự đọc `demo/config/reference_metrics.csv`** và **KHÔNG bị skip** |
| `test_defense_hardening.py` | Hồi quy bảo vệ (cảnh báo CPU, `SOLAR v2-F`, `upload_examples/`, `make_package.py`, `reference_metrics.csv`, stale state) | `T-REF` tự skip nếu không có `reports/hpc-uit-55p/` (bình thường trên đĩa CD) |

Để ép `T-INT2` dùng `demo/config/reference_metrics.csv` ngay cả khi đang đứng trong repo đầy đủ có `reports/`:

```bash
LA_CT_FORCE_REFERENCE_CSV=1 PYTHONPATH=. pytest demo/tests/test_integration.py -k t_int2 -q -rs
```

---

## 7. Đóng gói đĩa CD (`LA-CT_Viewer/`)

Chạy `python demo/tools/make_package.py --out <thu_muc_dich>` sẽ tạo cấu trúc từ [`PACKAGE_MANIFEST.txt`](./PACKAGE_MANIFEST.txt):

```text
LA-CT_Viewer/
├── SETUP/
│   ├── requirements-demo.txt
│   ├── HUONG_DAN_CHAY.md
│   ├── checkpoints/              # 4 tệp .ckpt chính thức (LEARN, SOLAR v2-F x 90°/120°)
│   └── data/                     # 120 tệp .npy, manifest.csv và upload_examples/
└── SOURCE/
    ├── baselines/                # eval_utils.py, LEARN/models.py, SOLAR_DualMamba/{__init__.py,models.py}
    ├── data/split_guards.py
    └── demo/                     # app.py, run_demo.sh, config/ (có reference_metrics.csv), core/, tools/, tests/
        ├── samples     -> ../../SETUP/data
        └── checkpoints -> ../../SETUP/checkpoints
```

*(Nếu sao chép qua hệ tệp không hỗ trợ symlink, dùng cờ `--copy-links` hoặc tạo lại symlink trên máy Linux đích như hướng dẫn trong Mục 6 của [`HUONG_DAN_CHAY.md`](./HUONG_DAN_CHAY.md).)*

---

## 8. Liêm chính khoa học & Bảo mật dữ liệu AAPM (DUA)

- **Chân trang bắt buộc:** *"Kết quả trên một lát minh họa. Số liệu chính thức: Chương 5 của khóa luận."* Mọi bảng PSNR/SSIM/RMSE chính thức trong khóa luận chỉ trích từ job đánh giá toàn tập trên cụm `hpc-uit:<jobid>`, **không** lấy từ số đo một lát đơn lẻ trên ứng dụng demo.
- **Thời gian suy luận trên laptop:** Thời gian hiển thị trong demo phản ánh phần cứng máy cá nhân (ví dụ RTX 3050 6GB Laptop GPU / CPU) và chế độ `scan_impl="python"` của SOLAR v2-F; **không** gộp chung với bảng latency chuẩn của cụm `hpc-uit`.
- **Bảo mật dữ liệu AAPM (DUA):** Chỉ khởi chạy cục bộ trên `127.0.0.1`, tuyệt đối không triển khai công khai ra Internet. Toàn bộ `samples/`, `checkpoints/`, `.venv/`, `*.npy`, `*.npz`, `*.ckpt`, `*.pt`, `*.pth`, `*.dcm`, `*.IMA` đã bị chặn trong [`.gitignore`](./.gitignore) và tuyệt đối không đưa lên Git.
