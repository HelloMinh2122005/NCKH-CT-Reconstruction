"""API tạo, xem, liệt kê và xóa run."""

import uuid

from fastapi import APIRouter, Query, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse, Response
from sqlalchemy.orm import Session
from starlette.datastructures import UploadFile

from app.errors import AppError
from app.models import Run
from app.schemas import history_items, run_payload
from app.services import intake, storage
from app.services import runs as runs_svc

router = APIRouter(prefix="/api/runs")
PAGE_SIZE = 20


def load_run(s: Session, run_id: str) -> Run:
    run = s.get(Run, run_id) if storage.valid_run_id(run_id) else None
    if run is None:
        raise AppError("NOT_FOUND")
    return run


@router.post("", status_code=202)
async def create(request: Request) -> JSONResponse:
    """multipart/form-data: sample_id hoặc file, thêm npy_angle khi tệp là .npy."""
    st = request.app.state
    owner = request.state.owner_id
    await run_in_threadpool(runs_svc.register_post, st.engine, st.settings, owner)
    async with request.form(max_files=1, max_fields=5) as form:
        sample_id = str(form.get("sample_id") or "").strip()
        upload = form.get("file")
        data, filename = b"", ""
        if isinstance(upload, UploadFile):
            data, filename = await upload.read(), upload.filename or ""
        angle = str(form.get("npy_angle") or "")
    has_file = bool(filename or data)
    if bool(sample_id) == has_file:
        raise AppError("INVALID_INPUT")
    if len(data) > st.settings.max_upload_bytes:
        raise AppError("FILE_TOO_LARGE")
    run = await run_in_threadpool(_create, st, owner, sample_id, data, filename, angle)
    return JSONResponse({"id": run.id, "url": f"/runs/{run.id}", "status": "queued"}, status_code=202)


def _create(st, owner: str, sample_id: str, data: bytes, filename: str, angle: str) -> Run:
    run = Run(id=str(uuid.uuid4()), owner_id=owner, status="queued", attempts=0, app_version=st.version)
    if sample_id:
        sample = st.catalog.samples.get(sample_id)
        if sample is None:
            raise AppError("NOT_FOUND", "Không có lát này trong danh sách.")
        run.input_kind, run.sample_id, run.input_name = "sample", sample.sample_id, sample.label
        run.input_sha256, run.patient_code, run.split_label = sample.sha256, sample.patient, sample.split
        runs_svc.create_run(st.engine, st.settings, run)
        return run

    info = intake.inspect_upload(data, st.catalog)
    run.input_kind, run.input_sha256, run.input_name = info.kind, info.sha256, intake.clean_name(filename)
    run.patient_code, run.split_label = info.patient_code, info.split_label
    if info.kind == "npy":
        if angle not in ("90", "120"):
            raise AppError("ANGLE_REQUIRED")
        run.npy_angle = int(angle)
    path = storage.upload_path(st.settings, run.id)
    try:
        # Ghi tệp trước khi có dòng trong hàng đợi, để worker không nhận run thiếu tệp
        path.write_bytes(data)
        runs_svc.create_run(st.engine, st.settings, run)
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    return run


@router.get("")
def history(request: Request, page: int = Query(1, ge=1, le=10_000)) -> dict:
    st = request.app.state
    with Session(st.engine) as s:
        rows, total = runs_svc.list_runs(s, request.state.owner_id, page, PAGE_SIZE)
        return {"items": history_items(s, st.settings, rows), "page": page, "total": total,
                "pages": max(1, -(-total // PAGE_SIZE))}


@router.get("/{run_id}")
def detail(request: Request, run_id: str) -> JSONResponse:
    st = request.app.state
    with Session(st.engine) as s:
        payload = run_payload(s, st.settings, load_run(s, run_id), request.state.owner_id)
    return JSONResponse(payload, headers={"Cache-Control": "no-store"})


@router.get("/{run_id}/images/{name}")
def image(request: Request, run_id: str, name: str) -> FileResponse:
    if name not in storage.IMAGE_NAMES or not storage.valid_run_id(run_id):
        raise AppError("NOT_FOUND")
    path = storage.run_dir(request.app.state.settings, run_id) / name
    if not path.is_file():
        raise AppError("NOT_FOUND")
    return FileResponse(path, media_type="image/png", headers={"Cache-Control": "private, max-age=604800"})


@router.delete("/{run_id}", status_code=204)
def remove(request: Request, run_id: str) -> Response:
    """Chỉ chủ sở hữu. Nếu run đang chạy, worker sẽ tự dừng khi thấy dòng này không còn."""
    st = request.app.state
    if not storage.valid_run_id(run_id):
        raise AppError("NOT_FOUND")
    runs_svc.delete_run(st.engine, run_id, request.state.owner_id)
    storage.delete_run_files(st.settings, run_id)
    return Response(status_code=204)
