"""100 lát có sẵn: danh sách, ảnh ghép thu nhỏ và các tệp mẫu cho tải về."""

from fastapi import APIRouter, Request
from fastapi.responses import FileResponse

from app.errors import AppError

router = APIRouter(prefix="/api/samples")


@router.get("")
def list_samples(request: Request) -> dict:
    cat = request.app.state.catalog
    return {
        "sprite": {"url": "/api/samples/thumbs.webp", "columns": 10, "rows": 10, "tile": 128},
        "items": [{"sample_id": x.sample_id, "patient": x.patient, "slice": x.slice_no, "split": x.split,
                   "label": x.label, "index": x.index} for x in cat.samples.values()],
    }


@router.get("/thumbs.webp")
def sprite(request: Request) -> FileResponse:
    path = request.app.state.settings.samples_dir / "thumbs.webp"
    if not path.is_file():
        raise AppError("NOT_FOUND")
    return FileResponse(path, media_type="image/webp", headers={"Cache-Control": "public, max-age=604800"})


@router.get("/files/{name}")
def download(request: Request, name: str) -> FileResponse:
    """Chỉ các tên trong danh sách cố định, không ghép tên người dùng gửi vào đường dẫn."""
    path = request.app.state.catalog.download_files().get(name)
    if path is None:
        raise AppError("NOT_FOUND")
    return FileResponse(path, media_type="application/octet-stream", filename=name)
