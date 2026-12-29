"""A-01 đến A-13: API với worker giả (kết quả được ghi thẳng vào database)."""

from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
import re

from fastapi.testclient import TestClient
import pytest

from app.db import utcnow, write_tx
from app.main import create_app
from app.models import Run, RunResult, WorkerState
from app.services import runs as svc
from app.services import storage
from tests.helpers import fake_dicom, good_sino, npy_bytes


@pytest.fixture
def app(settings, db):
    return create_app(settings)


@pytest.fixture
def browser(app):
    """Mỗi lần gọi là một trình duyệt mới (cookie riêng)."""
    def _new(base="http://127.0.0.1:8080") -> TestClient:
        c = TestClient(app, base_url=base, raise_server_exceptions=False)
        c.get("/")
        return c
    return _new


@pytest.fixture
def client(browser):
    return browser()


def post_sample(c, sample_id="L200_0000"):
    return c.post("/api/runs", files={"sample_id": (None, sample_id)})


def finish(db, settings, run_id, psnr=30.0):
    """Worker giả: 6 kết quả và đủ ảnh."""
    out = storage.run_dir(settings, run_id)
    out.mkdir(parents=True, exist_ok=True)
    for name in storage.IMAGE_NAMES:
        (out / name).write_bytes(b"\x89PNG")
    with write_tx(db) as s:
        for angle in (90, 120):
            for i, m in enumerate(storage.METHOD_KEYS):
                s.add(RunResult(run_id=run_id, angle=angle, method=m, status="done", psnr=psnr + i, ssim=.9 - i / 100,
                                rmse=.05, seconds=.1, device_name="CPU"))
        s.get(Run, run_id).status = "done"


def code(res):
    return res.json()["error"]["code"]


def test_a01_create_from_sample(client):
    r = post_sample(client)
    assert r.status_code == 202
    body = r.json()
    detail = client.get(f"/api/runs/{body['id']}").json()
    assert detail["status"] == "queued" and detail["queue_position"] == 1 and detail["expected"] == 6
    assert detail["is_owner"] and "owner_id" not in str(detail)
    assert client.get(body["url"]).status_code == 200


def test_a02_npy_needs_angle(client, settings):
    files = {"file": ("s.npy", npy_bytes(good_sino()))}
    assert code(client.post("/api/runs", files=files)) == "ANGLE_REQUIRED"
    assert code(client.post("/api/runs", files=files, data={"npy_angle": "45"})) == "ANGLE_REQUIRED"
    r = client.post("/api/runs", files=files, data={"npy_angle": "120"})
    assert r.status_code == 202
    d = client.get(f"/api/runs/{r.json()['id']}").json()
    assert d["angles"] == [120] and d["expected"] == 3 and not d["has_reference"]
    assert len(list(settings.uploads_dir.iterdir())) == 1


def test_a03_exactly_one_input(client):
    both = client.post("/api/runs", data={"sample_id": "L200_0000"}, files={"file": ("a.dcm", fake_dicom())})
    none = client.post("/api/runs", data={"npy_angle": "90"}, files={"x": (None, "")})
    assert both.status_code == none.status_code == 422


def test_a04_too_large(client, settings):
    big = b"\x93NUMPY" + b"\0" * (5 * 1024 * 1024 + 1)
    r = client.post("/api/runs", files={"file": ("a.npy", big)})
    assert r.status_code == 413 and code(r) == "FILE_TOO_LARGE"
    # Không khai Content-Length: vẫn phải bị chặn khi đếm từng khối
    head = b'--b\r\nContent-Disposition: form-data; name="file"; filename="a.npy"\r\n\r\n'
    r = client.post("/api/runs", content=iter([head] + [b"\0" * 1_000_000] * 7),
                    headers={"Content-Type": "multipart/form-data; boundary=b"})
    assert r.status_code == 413
    assert not list(settings.uploads_dir.iterdir())


def test_a05_busy(client, browser):
    first = post_sample(client).json()
    r = post_sample(client)
    assert r.status_code == 429 and code(r) == "BUSY" and r.json()["error"]["run_url"] == first["url"]
    assert post_sample(browser()).status_code == 202


def test_a05_concurrent_posts_only_one_wins(client):
    with ThreadPoolExecutor(6) as ex:
        res = list(ex.map(lambda _: post_sample(client).status_code, range(6)))
    assert sorted(res) == [202] + [429] * 5


def test_a06_queue_full(client, make_run, settings):
    for _ in range(20):
        make_run()
    r = client.post("/api/runs", files={"file": ("a.dcm", fake_dicom())})
    assert r.status_code == 503 and code(r) == "QUEUE_FULL"
    assert not list(settings.uploads_dir.iterdir())       # tệp đã ghi phải được dọn


def test_rate_limit(client, db):
    for _ in range(10):
        rid = post_sample(client).json()["id"]
        client.delete(f"/api/runs/{rid}")
    assert code(post_sample(client)) == "RATE_LIMITED"


def test_a07_a08_a09_ownership(browser, db, settings):
    a, b = browser(), browser()
    rid = post_sample(a).json()["id"]
    finish(db, settings, rid)
    assert [x["id"] for x in a.get("/api/runs").json()["items"]] == [rid]
    assert b.get("/api/runs").json()["items"] == []
    assert rid not in b.get("/history").text
    # Người khác xem được bằng link nhưng không xóa được
    assert b.get(f"/runs/{rid}").status_code == 200
    assert b.get(f"/api/runs/{rid}").json()["is_owner"] is False
    assert b.delete(f"/api/runs/{rid}").status_code == 403
    assert a.get(f"/api/runs/{rid}").json()["completed"] == 6
    assert a.delete(f"/api/runs/{rid}").status_code == 204
    assert a.get(f"/runs/{rid}").status_code == 404 and not storage.run_dir(settings, rid).exists()


def test_a10_names_from_fixed_list(client, db, settings, make_run):
    rid = make_run()
    finish(db, settings, rid)
    ok = client.get(f"/api/runs/{rid}/images/90_solar.png")
    assert ok.status_code == 200 and ok.headers["content-type"] == "image/png"
    for bad in (f"/api/runs/{rid}/images/x.png", f"/api/runs/{rid}/images/..%2F..%2Fapp.db", "/api/runs/..%2F/images/gt.png",
                "/api/samples/files/manifest.csv", "/api/samples/files/..%2Fmanifest.csv", "/api/runs/khong-co",
                "/runs/../../etc/passwd", "/runs/khong-co"):
        assert client.get(bad).status_code == 404, bad
    assert post_sample(client, "../L200_0000").status_code == 404


def test_a11_readyz(client, db):
    assert client.get("/readyz").status_code == 503 and client.get("/healthz").status_code == 200
    with write_tx(db) as s:
        s.add(WorkerState(id=1, ready=True, heartbeat_at=utcnow()))
    assert client.get("/readyz").status_code == 200
    with write_tx(db) as s:
        s.get(WorkerState, 1).heartbeat_at = utcnow() - timedelta(seconds=31)
    assert client.get("/readyz").status_code == 503 and client.get("/healthz").status_code == 200


def test_a12_html_in_name_is_escaped(client, db, settings):
    name = "<img src=x onerror=alert(1)>.dcm"
    rid = client.post("/api/runs", files={"file": (name, fake_dicom())}).json()["id"]
    finish(db, settings, rid)
    for page in (f"/runs/{rid}", "/history"):
        html = client.get(page).text
        assert "<img src=x" not in html and "onerror=alert(1)" in html


def test_a13_history_pages(client, db, make_run):
    owner = re.search(r"owner_id=([^;]+)", f"owner_id={client.cookies['owner_id']}")[1]
    ids = [make_run(owner_id=owner, status="done", created_at=utcnow() - timedelta(minutes=i)) for i in range(45)]
    got = [client.get(f"/api/runs?page={p}").json() for p in (1, 2, 3)]
    assert [len(g["items"]) for g in got] == [20, 20, 5]
    assert [x["id"] for g in got for x in g["items"]] == ids and got[0]["pages"] == 3
    assert client.get("/history?page=3").status_code == 200 and client.get("/api/runs?page=0").status_code == 422


def test_best_marks_follow_real_numbers(client, db, settings, make_run):
    """LEARN cao hơn thì LEARN được đánh dấu, không ưu ái SOLAR."""
    rid = make_run()
    finish(db, settings, rid)
    with write_tx(db) as s:
        for r in s.query(RunResult).filter_by(run_id=rid, angle=90, method="learn"):
            r.psnr = 99
    res = {(r["angle"], r["method"]): r["best"] for r in client.get(f"/api/runs/{rid}").json()["results"]}
    assert "psnr" in res[90, "learn"] and "psnr" not in res[90, "solar"]
    assert "psnr" in res[120, "solar"] and "ssim" in res[120, "fbp"]


def test_cookie_flags_and_headers(browser):
    c = TestClient(browser().app, base_url="http://127.0.0.1:8080")
    r = c.get("/")
    cookie = r.headers["set-cookie"]
    assert "HttpOnly" in cookie and "SameSite=Lax" in cookie and "Secure" not in cookie
    assert "script-src" not in r.headers["content-security-policy"] and r.headers["x-content-type-options"] == "nosniff"
    https = TestClient(c.app, base_url="https://x.ngrok-free.dev")
    assert "Secure" in https.get("/").headers["set-cookie"]
    # Cookie bịa không được chấp nhận làm danh tính
    fake = TestClient(c.app, base_url="http://127.0.0.1:8080", cookies={"owner_id": "' OR 1=1"})
    assert "owner_id=" in fake.get("/").headers["set-cookie"]


def test_worker_side_race_deleted_run(db, make_run):
    """Xóa run đang chạy: worker không ghi được trạng thái cuối và không lỗi."""
    rid = make_run()
    svc.claim_next(db)
    with write_tx(db) as s:
        s.delete(s.get(Run, rid))
    assert svc.set_status(db, rid, "done") is False


def test_web_does_not_import_torch():
    import subprocess
    import sys

    from tests.conftest import WEBAPP

    out = subprocess.run([sys.executable, "-c", "import app.main, sys; print('torch' in sys.modules)"],
                         cwd=WEBAPP, capture_output=True, text=True, timeout=60)
    assert out.stdout.strip() == "False", out.stderr
