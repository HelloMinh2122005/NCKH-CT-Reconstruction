"""Cài dữ liệu, kiểm tra, bật và tắt LA-CT Web. Chạy được trên Windows và Linux.

    python scripts/lact.py prepare [--data-dir THƯ_MỤC]   giải nén dữ liệu, tạo database, cấu hình ngrok
    python scripts/lact.py check [--public]               kiểm tra trước khi bật
    python scripts/lact.py start [--public] [--no-browser]
    python scripts/lact.py stop
    python scripts/lact.py status

setup.ps1, start.ps1, stop.ps1 (Windows) và lact.sh (Linux) chỉ gọi vào tệp này.
"""

import argparse
from collections import deque
import contextlib
import csv
from datetime import timedelta
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
import webbrowser
import zipfile

WEBAPP = Path(__file__).resolve().parents[1]
KLTN, REPO = WEBAPP.parent, WEBAPP.parents[1]
# WEBAPP và KLTN đứng trước gốc repo: gốc repo có thể còn thư mục demo/ và tests/ cũ trùng tên
PYTHONPATH = [str(WEBAPP), str(KLTN), str(REPO)]
sys.path[:0] = PYTHONPATH

import psutil  # noqa: E402

from app.config import get_settings  # noqa: E402

IS_WINDOWS = os.name == "nt"
PORT = 8080                       # cố định: ngrok và mã QR trên slide đều trỏ vào cổng này
LOCAL = f"http://127.0.0.1:{PORT}"
NGROK_API = "http://127.0.0.1:4040/api/tunnels"
DEMO_ZIP = ("demo-data.zip", "ce501d3afb3b3b1b66368804877c4b3fd8cf01af2762d65d65be0b0ae14b2be5")
SLICES_ZIP = ("demo-slices-100.zip", "6dad2494accf6b584b3ecd9b2fc7d814080486f588bb8a7c76bf99577fc01770")

settings = get_settings()
RUN_DIR = settings.data_dir / "run"
STATE_FILE = RUN_DIR / "app.json"        # PID của các tiến trình do start bật
STOP_FILE = RUN_DIR / "stop"             # có tệp này thì bộ giám sát tự tắt mọi thứ


def say(text: str) -> None:
    print(text, flush=True)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def child_env() -> dict[str, str]:
    return {**os.environ, "PYTHONPATH": os.pathsep.join(PYTHONPATH), "PYTHONUTF8": "1", "PYTHONUNBUFFERED": "1"}


def get_json(url: str, timeout: float = 3) -> tuple[int, dict]:
    """Trả về (mã HTTP, nội dung); (0, {}) khi không kết nối được."""
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return r.status, json.load(r)
    except urllib.error.HTTPError as exc:
        with contextlib.suppress(ValueError):
            return exc.code, json.load(exc)
        return exc.code, {}
    except (OSError, ValueError):
        return 0, {}


# ====================================================================== prepare
def find_zip(name: str, digest: str, data_dir: Path | None) -> Path | None:
    downloads = Path.home() / "Downloads"
    for folder in filter(None, (data_dir, downloads / "KLTN", downloads / "kltn", downloads)):
        path = folder / name
        if path.is_file():
            if sha256(path) != digest:
                raise SystemExit(f"LỖI: {path} sai SHA-256, hãy tải lại tệp này.")
            return path
    return None


def extract(path: Path, dest: Path, only: tuple[str, ...] = ()) -> None:
    """Giải nén, có thể chỉ lấy vài thư mục gốc. Tệp đã có thì không ghi đè."""
    with zipfile.ZipFile(path) as z:
        for info in z.infolist():
            if only and info.filename.split("/")[0] not in only:
                continue
            if not (dest / info.filename).exists():
                z.extract(info, dest)


def slices_ok() -> bool:
    manifest = settings.samples_dir / "manifest.csv"
    if not manifest.exists():
        return False
    with open(manifest, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    paths = [(settings.samples_dir / "dicom" / r["file"], r["sha256"]) for r in rows]
    return len(rows) == 100 and all(p.is_file() and sha256(p) == d for p, d in paths)


def setup_ngrok(token_file: Path | None) -> None:
    """Nạp authtoken vào cấu hình riêng của ngrok. Không in token, không chép tệp đi đâu."""
    exe = shutil.which("ngrok")
    if not exe:
        say("CẢNH BÁO: chưa có ngrok. Cài từ https://ngrok.com/download rồi chạy lại (chỉ cần khi mở ra Internet).")
        return
    if subprocess.run([exe, "config", "check"], capture_output=True).returncode == 0:
        say("ngrok: đã có cấu hình")
        return
    if not token_file or not token_file.is_file():
        say("CẢNH BÁO: ngrok chưa có authtoken. Chạy lại với --ngrok-token-file <đường dẫn ngrok.txt>.")
        return
    words = token_file.read_text(encoding="utf-8-sig").split()     # token là từ cuối cùng của tệp
    if not words or not re.fullmatch(r"[A-Za-z0-9_\-]{20,}", words[-1]):
        say("CẢNH BÁO: không tìm thấy authtoken hợp lệ trong tệp đã chỉ.")
        return
    done = subprocess.run([exe, "config", "add-authtoken", words[-1]], capture_output=True)
    say("ngrok: đã lưu authtoken" if done.returncode == 0 else "CẢNH BÁO: ngrok không nhận authtoken")


def prepare(args) -> int:
    settings.ensure_dirs()
    data_dir = Path(args.data_dir) if args.data_dir else None
    demo = KLTN / "demo"
    if not (demo / "checkpoints").is_dir() or not (demo / "samples" / "manifest.csv").exists():
        path = find_zip(*DEMO_ZIP, data_dir)
        if not path:
            say(f"LỖI: thiếu checkpoint và không tìm thấy {DEMO_ZIP[0]}. Chỉ thư mục chứa nó bằng --data-dir.")
            return 1
        extract(path, demo, only=("checkpoints", "samples"))
        say(f"Đã giải nén {path.name}")
    if not slices_ok():
        path = find_zip(*SLICES_ZIP, data_dir)
        if not path:
            say(f"LỖI: thiếu 100 lát có sẵn và không tìm thấy {SLICES_ZIP[0]}. Chỉ thư mục chứa nó bằng --data-dir.")
            return 1
        extract(path, settings.samples_dir)
        if not slices_ok():
            say(f"LỖI: {settings.samples_dir} có tệp hỏng. Xóa thư mục này rồi chạy lại.")
            return 1
        say(f"Đã giải nén {path.name}")
    say("Dữ liệu: đủ checkpoint và 100 lát, SHA-256 của 100 lát khớp")
    if not (WEBAPP / ".env").exists():
        shutil.copyfile(WEBAPP / ".env.example", WEBAPP / ".env")
        say("Đã tạo .env từ .env.example")
    migrate()
    say("Database: đã ở cấu trúc mới nhất")
    setup_ngrok(Path(args.ngrok_token_file) if args.ngrok_token_file else data_dir and data_dir / "ngrok.txt")
    return 0


def migrate() -> None:
    from app.db import migrate as run_migrations

    run_migrations(settings.database_url)


# ====================================================================== check
def pinned() -> dict[str, str]:
    """Các gói ghim dạng tên==phiên bản trong hai tệp requirements lúc chạy."""
    pins = {"astra-toolbox": "2.3.0", "odl": "0.8.3"}     # hai gói cài riêng với --no-deps
    for name in ("requirements-web.txt", "requirements-worker.txt"):
        for line in (WEBAPP / name).read_text(encoding="utf-8").splitlines():
            # Bỏ qua dòng có điều kiện hệ điều hành (colorama chỉ có trên Windows)
            if m := re.match(r"^([A-Za-z0-9_.\-]+)==([^\s;#]+)$", line):
                pins[m[1]] = m[2]
    return pins


def port_owner(port: int) -> str | None:
    """Tên chương trình đang chiếm cổng, None nếu cổng trống."""
    for conn in psutil.net_connections("tcp"):
        if conn.status == psutil.CONN_LISTEN and conn.laddr.port == port:
            try:
                return f"{psutil.Process(conn.pid).name()} (PID {conn.pid})" if conn.pid else "chương trình không rõ tên"
            except psutil.Error:
                return f"PID {conn.pid}"
    return None


def check(public: bool) -> bool:
    """In bảng kiểm tra; trả về False nếu có lỗi chặn việc khởi động."""
    ok = True

    def report(level: str, text: str) -> None:
        nonlocal ok
        ok = ok and level != "LỖI"
        say(f"  [{level}] {text}")

    say("Kiểm tra trước khi bật:")
    report("OK" if sys.version_info[:2] == (3, 12) else "LỖI", f"Python {sys.version.split()[0]} (cần 3.12)")
    wrong = []
    for name, want in pinned().items():
        try:
            have = version(name)
        except PackageNotFoundError:
            have = "chưa cài"
        # torch bản CPU và bản cu128 cùng phiên bản gốc đều chấp nhận được
        if have.split("+")[0] != want.split("+")[0]:
            wrong.append(f"{name} {have} (cần {want})")
    report("LỖI" if wrong else "OK", "Phiên bản gói: " + ("; ".join(wrong) or "khớp requirements"))

    probe = ("import torch, odl\nfrom odl.tomo.operators.ray_trafo import RAY_TRAFO_IMPLS as r\n"
             "print(torch.cuda.get_device_name(0) if torch.cuda.is_available() and 'astra_cuda' in r else '')")
    gpu = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, env=child_env(), cwd=WEBAPP)
    name = gpu.stdout.strip().splitlines()[-1] if gpu.returncode == 0 and gpu.stdout.strip() else ""
    if settings.DEVICE == "cpu":
        report("OK", "Thiết bị: CPU (theo DEVICE=cpu)")
    elif name:
        report("OK", f"GPU: {name}")
    else:
        report("LỖI" if settings.DEVICE == "cuda" else "CẢNH BÁO", "Không dùng được GPU với ASTRA, app sẽ chạy bằng CPU")

    import yaml

    registry = yaml.safe_load(settings.registry_path.read_text(encoding="utf-8"))
    entries = [m for methods in registry["angles"].values() for m in methods.values() if m.get("ckpt")]
    bad = [e["ckpt"] for e in entries if not (KLTN / e["ckpt"]).is_file() or sha256(KLTN / e["ckpt"]) != e["sha256"]]
    report("LỖI" if bad else "OK", f"Checkpoint: {len(entries) - len(bad)}/{len(entries)} khớp SHA-256")
    count = len(list((settings.samples_dir / "dicom").glob("*.dcm")))
    report("OK" if count == 100 else "LỖI", f"Lát có sẵn: {count}/100")
    owner = port_owner(PORT)
    report("LỖI" if owner else "OK", f"Cổng {PORT}: " + (f"đang bị {owner} chiếm. Hãy tự tắt chương trình đó" if owner else "trống"))
    free = shutil.disk_usage(settings.data_dir).free / 1e9
    report("OK" if free > 2 else "LỖI", f"Ổ đĩa còn {free:.1f} GB (cần trên 2 GB)")
    if public:
        exe = shutil.which("ngrok")
        good = bool(exe) and subprocess.run([exe, "config", "check"], capture_output=True).returncode == 0
        report("OK" if good else "LỖI", "ngrok: " + ("đã cài và có cấu hình" if good else "chưa cài hoặc chưa có authtoken"))
        report("OK" if settings.PUBLIC_BASE_URL.startswith("https://") else "LỖI",
               f"PUBLIC_BASE_URL: {settings.PUBLIC_BASE_URL or '(trống)'}")
    return ok


# ====================================================================== bộ giám sát
def identity(proc: psutil.Process) -> dict:
    """PID kèm thời điểm tạo, để không bao giờ tắt nhầm chương trình khác dùng lại PID cũ."""
    return {"pid": proc.pid, "created": proc.create_time()}


def alive(ident: dict | None) -> psutil.Process | None:
    if not ident:
        return None
    try:
        proc = psutil.Process(ident["pid"])
        same = abs(proc.create_time() - ident["created"]) < 1 and proc.status() != psutil.STATUS_ZOMBIE
        return proc if same else None
    except psutil.Error:
        return None


def kill_tree(proc: psutil.Process) -> None:
    """Tắt tiến trình và các con của nó (python.exe trong venv trên Windows chỉ là vỏ bọc tiến trình thật)."""
    with contextlib.suppress(psutil.Error):
        group = [*proc.children(recursive=True), proc]
        for p in group:
            with contextlib.suppress(psutil.Error):
                p.terminate()
        _, rest = psutil.wait_procs(group, timeout=5)
        for p in rest:
            with contextlib.suppress(psutil.Error):
                p.kill()


def read_state() -> dict:
    try:
        return json.loads(STATE_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


class Child:
    """Một tiến trình con tự bật lại khi chết, tối đa 5 lần trong 10 phút."""

    MAX_RESTARTS, WINDOW_S = 5, 600

    def __init__(self, name: str, cmd: list[str]):
        self.name, self.cmd = name, cmd
        self.starts: deque[float] = deque()
        self.proc: subprocess.Popen | None = None
        self.gave_up = False

    def start(self) -> None:
        self.starts.append(time.monotonic())
        log_path = settings.logs_dir / f"{self.name}.out.log"
        if log_path.exists() and log_path.stat().st_size > 5_000_000:
            log_path.replace(log_path.with_suffix(".old"))
        with open(log_path, "ab") as out:
            self.proc = subprocess.Popen(self.cmd, cwd=WEBAPP, env=child_env(), stdin=subprocess.DEVNULL, stdout=out,
                                         stderr=subprocess.STDOUT,
                                         creationflags=subprocess.CREATE_NO_WINDOW if IS_WINDOWS else 0)
        self.ident = identity(psutil.Process(self.proc.pid))

    def supervise(self) -> bool:
        """Trả về True nếu vừa bật lại."""
        if self.gave_up or self.proc.poll() is None:
            return False
        while self.starts and time.monotonic() - self.starts[0] > self.WINDOW_S:
            self.starts.popleft()
        if len(self.starts) > self.MAX_RESTARTS:
            self.gave_up = True
            say(f"{self.name} chết quá nhiều lần, ngừng bật lại. Xem log {self.name}.out.log")
            return False
        say(f"{self.name} đã dừng (mã {self.proc.returncode}), bật lại")
        self.start()
        return True

    def stop(self) -> None:
        if self.proc and self.proc.poll() is None:
            kill_tree(psutil.Process(self.proc.pid))


@contextlib.contextmanager
def keep_awake():
    """Giữ máy không ngủ; tự trả lại như cũ khi bộ giám sát thoát, không sửa cài đặt nguồn điện."""
    if IS_WINDOWS:
        import ctypes

        # ES_CONTINUOUS | ES_SYSTEM_REQUIRED | ES_DISPLAY_REQUIRED
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x1 | 0x2)
        try:
            yield
        finally:
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
        return
    exe = shutil.which("systemd-inhibit")
    proc = subprocess.Popen([exe, "--what=idle:sleep", "--who=LA-CT Web", "--why=Đang demo", "sleep", "infinity"],
                            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) if exe else None
    try:
        yield
    finally:
        if proc:
            kill_tree(psutil.Process(proc.pid))
            proc.wait()


def worker_hung(engine, child: Child) -> bool:
    """Tiến trình còn sống nhưng heartbeat đã dừng quá 60 giây."""
    from sqlalchemy.orm import Session

    from app.db import utcnow
    from app.models import WorkerState

    if time.monotonic() - child.starts[-1] < 90:       # đang nạp thư viện
        return False
    try:
        with Session(engine) as s:
            state = s.get(WorkerState, 1)
        return bool(state and state.heartbeat_at and utcnow() - state.heartbeat_at > timedelta(seconds=60))
    except Exception:
        return False


def supervise(public: bool) -> int:
    """Chạy nền: giữ web, worker (và ngrok) sống cho tới khi có tệp stop."""
    from app.db import make_engine
    from app.services.runs import forget_worker

    py = sys.executable
    children = [
        Child("worker", [py, "-m", "worker.main"]),
        Child("web", [py, "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", str(PORT),
                      "--proxy-headers", "--forwarded-allow-ips", "127.0.0.1"]),
    ]
    if public:
        children.append(Child("ngrok", [shutil.which("ngrok"), "http", str(PORT), "--url", settings.PUBLIC_BASE_URL,
                                        "--log", "stdout", "--log-level", "warn"]))

    def save() -> None:
        state = {"public": public, "supervisor": identity(psutil.Process()),
                 "children": {c.name: c.ident for c in children}}
        tmp = STATE_FILE.with_suffix(".tmp")
        tmp.write_text(json.dumps(state), encoding="utf-8")
        tmp.replace(STATE_FILE)

    engine = make_engine(settings.database_url)
    with keep_awake():
        try:
            forget_worker(engine)
            for c in children:
                c.start()
            save()
            ticks = 0
            while not STOP_FILE.exists():
                time.sleep(0.5)
                ticks += 1
                if any([c.supervise() for c in children]):
                    save()
                if ticks % 20 == 0 and children[0].proc.poll() is None and worker_hung(engine, children[0]):
                    say("worker không còn heartbeat, tắt để bật lại")
                    children[0].stop()
        finally:
            for c in reversed(children):
                c.stop()
            STATE_FILE.unlink(missing_ok=True)
            STOP_FILE.unlink(missing_ok=True)
    return 0


# ====================================================================== start / stop / status
def tunnel_url() -> str | None:
    """Link đang chạy, lấy từ API cục bộ của ngrok."""
    _, body = get_json(NGROK_API)
    for t in body.get("tunnels", []):
        if str(t.get("config", {}).get("addr", "")).endswith(f":{PORT}"):
            return t.get("public_url")
    return None


def show_public() -> bool:
    import segno

    for _ in range(40):
        if url := tunnel_url():
            break
        time.sleep(0.5)
    else:
        say(f"LỖI: ngrok chưa mở được đường hầm. Xem {settings.logs_dir / 'ngrok.out.log'}. Địa chỉ local vẫn dùng được.")
        return False
    if url.rstrip("/") != settings.PUBLIC_BASE_URL.rstrip("/"):
        say(f"LỖI: link đang chạy là {url}, khác PUBLIC_BASE_URL. Mã QR trên slide sẽ trỏ sai.")
        return False
    qr = segno.make(url, error="m")
    png = settings.data_dir / "qr.png"
    qr.save(str(png), scale=12, border=4)
    say(f"\nLink công khai: {url}   (người xem bấm Visit ở trang cảnh báo của ngrok)")
    qr.terminal(compact=True)
    say(f"Ảnh mã QR: {png}")
    return True


def start(args) -> int:
    settings.ensure_dirs()
    RUN_DIR.mkdir(exist_ok=True)
    state = read_state()
    if alive(state.get("supervisor")):
        say(f"App đang chạy tại {LOCAL}")
        if args.public and not state.get("public"):
            say("Đang chạy ở chế độ local. Hãy chạy stop rồi start lại với chế độ public.")
            return 1
        return 0
    if not check(args.public):
        say("Chưa bật được. Sửa các mục [LỖI] ở trên rồi chạy lại.")
        return 1
    migrate()
    STOP_FILE.unlink(missing_ok=True)
    STATE_FILE.unlink(missing_ok=True)
    flags = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW if IS_WINDOWS else 0
    with open(settings.logs_dir / "supervisor.log", "ab") as out:
        sup = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "_supervise", *(["--public"] if args.public else [])],
                               cwd=WEBAPP, env=child_env(), stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT,
                               creationflags=flags, start_new_session=not IS_WINDOWS)
    say("Đang nạp mô hình (GPU khoảng nửa phút, CPU có thể hơn một phút)…")
    t0 = time.monotonic()
    while time.monotonic() - t0 < 180:
        code, body = get_json(f"{LOCAL}/readyz")
        if code == 200:
            break
        if sup.poll() is not None:
            say(f"LỖI: bộ giám sát đã dừng. Xem {settings.logs_dir / 'supervisor.log'}")
            return 1
        time.sleep(1)
    else:
        say(f"LỖI: sau 180 giây vẫn chưa sẵn sàng. Xem log trong {settings.logs_dir}. Tắt bằng lệnh stop.")
        return 1
    say(f"Sẵn sàng sau {time.monotonic() - t0:.0f} giây trên {body.get('device')}: {LOCAL}")
    if not args.no_browser:
        webbrowser.open(LOCAL)
    return 0 if not args.public or show_public() else 1


def stop(_args) -> int:
    """Chỉ tắt các tiến trình do start bật, đối chiếu cả PID lẫn thời điểm tạo."""
    state = read_state()
    everything = [state.get("supervisor"), *state.get("children", {}).values()]
    if not any(alive(i) for i in everything):
        STATE_FILE.unlink(missing_ok=True)
        say("App không chạy.")
        return 0
    STOP_FILE.touch()
    for _ in range(40):
        if not alive(state.get("supervisor")):
            break
        time.sleep(0.5)
    for ident in everything:                 # bộ giám sát bị tắt ngang thì dọn nốt phần còn lại
        if proc := alive(ident):
            kill_tree(proc)
    STOP_FILE.unlink(missing_ok=True)
    STATE_FILE.unlink(missing_ok=True)
    say("Đã tắt app.")
    return 0


def status(_args) -> int:
    state = read_state()
    if not alive(state.get("supervisor")):
        say("App không chạy.")
        return 1
    for name, ident in state["children"].items():
        say(f"  {name}: {'đang chạy, PID ' + str(ident['pid']) if alive(ident) else 'đã dừng'}")
    code, body = get_json(f"{LOCAL}/readyz")
    say(f"  sẵn sàng: {'có' if code == 200 else 'chưa'} (thiết bị: {body.get('device')})")
    if state.get("public"):
        say(f"  link công khai: {tunnel_url() or 'chưa mở được'}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="LA-CT Web")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--data-dir", help="thư mục chứa demo-data.zip, demo-slices-100.zip, ngrok.txt")
    p.add_argument("--ngrok-token-file")
    for name in ("check", "start", "_supervise"):
        p = sub.add_parser(name)
        p.add_argument("--public", action="store_true", help="mở ra Internet qua ngrok")
        if name == "start":
            p.add_argument("--no-browser", action="store_true")
    sub.add_parser("stop")
    sub.add_parser("status")
    args = parser.parse_args()
    if args.cmd == "check":
        return 0 if check(args.public) else 1
    if args.cmd == "_supervise":
        return supervise(args.public)
    return {"prepare": prepare, "start": start, "stop": stop, "status": status}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
