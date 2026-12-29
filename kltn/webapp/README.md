# LA-CT Web

Trang web demo cho khóa luận: tái tạo ảnh CT góc giới hạn (90° và 120°) bằng FBP, LEARN và SOLAR v2-F, rồi so với ảnh gốc. App chạy trên laptop, chỉ lắng nghe `127.0.0.1:8080`; khi cần cho người khác xem thì mở thêm ngrok.

Ứng dụng phục vụ nghiên cứu, không dùng để chẩn đoán.

## Cài đặt

Cần Python 3.12 và một thư mục chứa `demo-data.zip`, `demo-slices-100.zip` và `ngrok.txt` (authtoken, chỉ cần khi mở ra Internet).

Windows, mặc định tìm trong `Downloads\KLTN`:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup.ps1
```

Linux:

```bash
bash scripts/lact.sh setup --data-dir <thư mục dữ liệu>
```

Lần đầu tải khoảng 3 GB gói CUDA. Chạy lại nhiều lần không sao. Authtoken được chuyển vào cấu hình riêng của ngrok, không ghi vào repo.

## Bật và tắt

| Việc | Windows | Linux |
|---|---|---|
| Bật trên máy này | `scripts\start.ps1` | `bash scripts/lact.sh start` |
| Bật và mở ra Internet | `scripts\start.ps1 -Public` | `bash scripts/lact.sh start --public` |
| Tắt | `scripts\stop.ps1` | `bash scripts/lact.sh stop` |
| Kiểm tra nhanh app đang chạy | `scripts\smoke.ps1` | `bash scripts/lact.sh smoke` |
| Xem trạng thái | `.venv\Scripts\python scripts\lact.py status` | `bash scripts/lact.sh status` |

Khi mở ra Internet, **ai có link cũng vào được app**, nên chỉ mở lúc thử nghiệm, diễn tập và bảo vệ, xong thì tắt. Địa chỉ công khai lấy từ `PUBLIC_BASE_URL` trong `.env`.

## Khi có sự cố

- **GPU lỗi:** worker tự chuyển sang CPU. Muốn ép dùng CPU: đặt `DEVICE=cpu` trong `.env` rồi tắt và bật lại.
- **Mất Internet:** địa chỉ `http://127.0.0.1:8080` vẫn chạy bình thường, chỉ link ngrok ngừng.
- **ngrok báo `ERR_NGROK_320`:** authtoken trên máy thuộc tài khoản khác với tài khoản giữ tên miền trong `PUBLIC_BASE_URL`. Cấu hình lại ngrok bằng authtoken của đúng tài khoản đó.
- **Worker chết hoặc treo:** được bật lại tự động; run đang dở được chạy lại hoặc báo lỗi rõ ràng.
- **App không bật được:** đọc dòng báo lỗi của lệnh bật, rồi xem log trong `var/`.

## Kiểm thử

Chạy từ thư mục `kltn/webapp`; trên Windows thay `.venv/bin/python` bằng `.venv\Scripts\python`.

```bash
.venv/bin/python -m pytest tests/unit tests/api                          # nhanh, worker giả
.venv/bin/python -m pytest tests/integration -m "not perf"               # mô hình và dữ liệu thật
.venv/bin/python -m pytest tests/integration/test_worker.py -m perf -s   # thời gian, bộ nhớ; chạy một mình
```

Đặt biến môi trường `DEVICE=cuda` hoặc `DEVICE=cpu` để chọn thiết bị, và `REQUIRE_REAL=1` để thiếu dữ liệu thì báo trượt thay vì bỏ qua. `test_reference.py` so 120 kết quả với số trong khóa luận (job `hpc-uit:276245`): **phải qua trên máy dùng để demo** trước khi trình bày.

E2E chạy với app đang bật:

```bash
.venv/bin/python -m playwright install chromium webkit
.venv/bin/python -m pytest tests/e2e --base-url http://127.0.0.1:8080 --browser chromium --browser webkit
```

Ảnh chụp màn hình lưu ở `var/screenshots/`. Test trợ năng (E-12) cần tệp `axe.min.js` của [axe-core](https://github.com/dequelabs/axe-core), chỉ đường dẫn bằng biến `AXE_JS`; không có thì test này bị bỏ qua.

## Cấu trúc

| Thư mục | Nội dung |
|---|---|
| `app/` | Web FastAPI: trang, API, kiểm tra tệp tải lên, database. Không nạp torch |
| `worker/` | Tiến trình riêng giữ mô hình, chạy lần lượt từng run, xuất ảnh |
| `scripts/` | Cài đặt, bật, tắt, giám sát, smoke test |
| `samples/` | 100 lát có sẵn (không đưa lên Git) |
| `var/` | Database, ảnh kết quả, log (không đưa lên Git) |

Mã mô hình và hình học quét lấy từ `kltn/demo/core/`, `baselines/` và `data/`, chỉ import, không sửa.
