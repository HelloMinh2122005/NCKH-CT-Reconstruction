"""Dữ liệu trả về cho giao diện (JSON của API, cũng là trạng thái ban đầu nhúng trong trang kết quả)."""

from datetime import datetime, timedelta, timezone

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import Settings
from app.models import Run, RunResult
from app.services import runs as runs_svc
from app.services import storage
from app.services.catalog import METHOD_LABELS, SPLIT_TEXT

# Giờ Việt Nam cố định UTC+7; không dùng zoneinfo vì Windows không có sẵn dữ liệu múi giờ
VN = timezone(timedelta(hours=7))
STATUS_TEXT = {"queued": "Đang chờ", "running": "Đang chạy", "done": "Hoàn tất",
               "partial": "Xong một phần", "failed": "Lỗi"}


def vn_time(dt: datetime | None) -> str:
    return dt.replace(tzinfo=timezone.utc).astimezone(VN).strftime("%H:%M %d/%m/%Y") if dt else ""


def _mark_best(results: list[dict]) -> None:
    """Đánh dấu giá trị tốt nhất theo số thật của lát này, chỉ khi góc đó đã đủ 3 phương pháp."""
    for angle in {r["angle"] for r in results}:
        group = [r for r in results if r["angle"] == angle]
        if len(group) < len(storage.METHOD_KEYS):
            continue
        for metric, pick in (("psnr", max), ("ssim", max), ("rmse", min)):
            values = [r[metric] for r in group if r[metric] is not None]
            for r in group:
                if values and r[metric] == pick(values):
                    r["best"].append(metric)


def run_payload(s: Session, settings: Settings, run: Run, owner_id: str | None) -> dict:
    """Toàn bộ những gì trang kết quả cần. Không trả owner_id ra ngoài."""
    base = f"/api/runs/{run.id}/images/"
    images = storage.existing_images(settings, run.id)
    results = []
    for r in s.scalars(select(RunResult).where(RunResult.run_id == run.id).order_by(RunResult.id)):
        name = f"{r.angle}_{r.method}"
        # ?v= đổi khi run được chạy lại, để trình duyệt không dùng nhầm ảnh cũ trong bộ nhớ đệm
        results.append({
            "angle": r.angle, "method": r.method, "label": METHOD_LABELS[r.method], "status": r.status,
            "psnr": r.psnr, "ssim": r.ssim, "rmse": r.rmse, "seconds": r.seconds, "device": r.device_name,
            "checkpoint_sha256": r.checkpoint_sha256, "error": r.error_message, "best": [],
            "image": f"{base}{name}.png?v={r.id}" if f"{name}.png" in images else None,
            "error_image": f"{base}{name}_err.png?v={r.id}" if f"{name}_err.png" in images else None,
        })
    _mark_best(results)
    shared = {n[:-4]: f"{base}{n}?v={run.attempts}" for n in sorted(images) if n == "gt.png" or "_sino_" in n}
    angles = [run.npy_angle] if run.input_kind == "npy" else [120, 90]
    ready, _ = runs_svc.worker_alive(s)
    return {
        "id": run.id, "url": f"/runs/{run.id}", "status": run.status, "status_text": STATUS_TEXT[run.status],
        "queue_position": runs_svc.queue_position(s, run) if run.status == "queued" else None,
        "input": {"kind": run.input_kind, "name": run.input_name, "patient": run.patient_code,
                  "split": run.split_label,
                  "split_text": None if run.input_kind == "npy" else SPLIT_TEXT[run.split_label]},
        "has_reference": run.input_kind != "npy",
        "angles": angles, "expected": len(angles) * len(storage.METHOD_KEYS), "completed": len(results),
        "results": results, "images": shared,
        "error": {"code": run.error_code, "message": run.error_message} if run.error_code else None,
        "created_at": vn_time(run.created_at), "app_version": run.app_version,
        "is_owner": owner_id == run.owner_id, "worker_ready": ready,
    }


def history_items(s: Session, settings: Settings, rows: list[Run]) -> list[dict]:
    """Thẻ lịch sử: ảnh thu nhỏ, tên, thời điểm, trạng thái, PSNR của SOLAR ở các góc đã có."""
    ids = [r.id for r in rows]
    psnr: dict[str, dict[int, float]] = {}
    for r in s.scalars(select(RunResult).where(RunResult.run_id.in_(ids), RunResult.method == "solar")):
        if r.psnr is not None:
            psnr.setdefault(r.run_id, {})[r.angle] = r.psnr
    items = []
    for run in rows:
        images = storage.existing_images(settings, run.id)
        thumb = next((n for n in ("gt.png", "120_solar.png", "90_solar.png", "120_fbp.png", "90_fbp.png")
                      if n in images), None)
        items.append({
            "id": run.id, "url": f"/runs/{run.id}", "name": run.input_name, "kind": run.input_kind,
            "status": run.status, "status_text": STATUS_TEXT[run.status], "created_at": vn_time(run.created_at),
            "thumb": f"/api/runs/{run.id}/images/{thumb}?v={run.attempts}" if thumb else None,
            "solar_psnr": {str(a): v for a, v in sorted(psnr.get(run.id, {}).items(), reverse=True)},
        })
    return items
