"""Smoke test (TEST.md mục 6). Dừng ở lỗi đầu tiên, trả mã khác 0.

    python scripts/smoke.py --base-url http://127.0.0.1:8080
"""

import argparse
import csv
from pathlib import Path
import sys
import time

import httpx
import psutil

WEBAPP = Path(__file__).resolve().parents[1]
BOX = "aapm.app.box.com/s/eaw4jddb53keg1bptavvvd1sf4x3pe9h"
TOL = 0.10
# Số của khóa luận cho L058 lát mẫu 22 (InstanceNumber 203), PSNR theo dB
THESIS_203 = {(90, "fbp"): 16.02, (90, "learn"): 31.08, (90, "solar"): 31.36,
              (120, "fbp"): 18.38, (120, "learn"): 33.73, (120, "solar"): 33.85}
KEYS = {"FBP": "fbp", "LEARN": "learn", "SOLAR_DualMamba": "solar"}


class Smoke:
    def __init__(self, base: str):
        self.base = base.rstrip("/")
        self.requests = self.bytes = 0
        # Cookie riêng nên không đụng lịch sử của ai; header để ngrok không chèn trang cảnh báo
        self.http = httpx.Client(base_url=self.base, timeout=30, headers={"ngrok-skip-browser-warning": "1"},
                                 event_hooks={"response": [self._count]})

    def _count(self, res: httpx.Response) -> None:
        res.read()
        self.requests += 1
        self.bytes += res.num_bytes_downloaded

    def ok(self, cond: bool, text: str) -> None:
        print(("  OK   " if cond else "  LỖI  ") + text, flush=True)
        if not cond:
            sys.exit(1)

    def run_and_wait(self, limit: float, **post) -> dict:
        res = self.http.post("/api/runs", **post)
        self.ok(res.status_code == 202, f"Tạo run: HTTP {res.status_code} {res.text[:120] if res.status_code != 202 else ''}")
        run_id, t0 = res.json()["id"], time.monotonic()
        self.http.get(f"/runs/{run_id}")
        while time.monotonic() - t0 < limit:
            run = self.http.get(f"/api/runs/{run_id}").json()
            if run["status"] in ("done", "partial", "failed"):
                break
            time.sleep(1.5)
        self.ok(run["status"] == "done" and run["completed"] == 6, f"Run {run['status']}, {run['completed']}/6 kết quả "
                                                                  f"sau {time.monotonic() - t0:.1f} giây")
        return run

    def compare(self, run: dict, ref: dict, what: str) -> None:
        worst = max(abs(r["psnr"] - ref[r["angle"], r["method"]]) for r in run["results"])
        self.ok(worst <= TOL, f"PSNR khớp {what}, lệch tối đa {worst:.3f} dB (thiết bị: {run['results'][-1]['device']})")

    def main(self) -> None:
        print(f"Smoke {self.base}")
        self.ok(self.http.get("/healthz").status_code == 200, "/healthz trả 200")
        t0 = time.monotonic()
        while (code := self.http.get("/readyz").status_code) != 200 and time.monotonic() - t0 < 180:
            time.sleep(2)
        self.ok(code == 200, "/readyz trả 200")

        # Đo một lượt dùng thật từ đây: mở trang chủ, chạy một lát, xem đủ ảnh
        self.requests = self.bytes = 0
        page = self.http.get("/").text
        self.ok("Chạy thử" in page and page.count('name="sample_id"') == 100 and BOX in page,
                'Trang chủ có "Chạy thử", đủ 100 lát và link Box của AAPM')
        for part in page.split('"'):
            if part.startswith("/static/"):
                self.http.get(part)
        self.http.get("/api/samples/thumbs.webp")

        with open(WEBAPP / "samples/manifest.csv", encoding="utf-8") as f:
            first = next(csv.DictReader(f))["file"]
        with open(WEBAPP / "samples/reference_metrics_100.csv", encoding="utf-8") as f:
            ref = {(int(r["angle"]), KEYS[r["method"]]): float(r["psnr"]) for r in csv.DictReader(f) if r["file"] == first}
        run = self.run_and_wait(60, files={"sample_id": (None, Path(first).stem)})
        self.compare(run, ref, "reference_metrics_100.csv")
        urls = [*run["images"].values(), *(r[k] for r in run["results"] for k in ("image", "error_image"))]
        good = [u for u in urls if u and self.http.get(u).content.startswith(b"\x89PNG\r\n\x1a\n")]
        self.ok(len(good) == len(urls) == 17, f"Tải đủ ảnh PNG: {len(good)}/17")
        used = (self.requests, self.bytes / 1e6)

        dicom = WEBAPP / "var/test-dicom/L058_203.dcm"
        self.ok(dicom.exists(), "Có tệp DICOM kiểm thử (scripts/fetch_demo_dicom.py)")
        run2 = self.run_and_wait(60, files={"file": ("L058_203.dcm", dicom.read_bytes())})
        self.compare(run2, THESIS_203, "số của khóa luận (tệp .dcm tải lên)")

        items = self.http.get("/api/runs").json()["items"]
        self.ok([x["id"] for x in items] == [run2["id"], run["id"]], "Lịch sử có đúng 2 run vừa tạo")
        for x in items:
            self.http.delete(f"/api/runs/{x['id']}")
        self.ok(self.http.get("/api/runs").json()["total"] == 0, "Xóa xong, lịch sử trống")

        hosts = {c.laddr.ip for c in psutil.net_connections("tcp") if c.status == psutil.CONN_LISTEN and c.laddr.port == 8080}
        self.ok(hosts == {"127.0.0.1"}, f"Web chỉ lắng nghe {', '.join(sorted(hosts)) or '(không thấy)'}")
        self.ok(used[0] < 60 and used[1] < 3, f"Một lượt dùng: {used[0]} yêu cầu, {used[1]:.2f} MB (giới hạn 60 và 3 MB)")
        print("Smoke đạt.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8080")
    Smoke(parser.parse_args().base_url).main()
