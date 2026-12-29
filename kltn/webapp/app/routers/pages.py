"""Các trang HTML (Jinja2)."""

from fastapi import APIRouter, Query, Request
from fastapi.responses import HTMLResponse
from sqlalchemy.orm import Session

from app.routers.runs import PAGE_SIZE, load_run
from app.schemas import history_items, run_payload
from app.services import runs as runs_svc

router = APIRouter(default_response_class=HTMLResponse)

# Địa chỉ ngoài dùng ở trang chạy thử và trang hướng dẫn
LINKS = {
    # Cùng thư mục chia sẻ mà tài liệu bàn giao nêu, nhưng trỏ thẳng vào Training_Image_Data/3mm B30.
    # Mã thư mục 144598281619 trong tài liệu là Testing_Projection_Data: toàn dữ liệu chiếu thô, app sẽ
    # từ chối (mở bằng trình duyệt kiểm tra ngày 29/12/2026).
    "box": "https://aapm.app.box.com/s/eaw4jddb53keg1bptavvvd1sf4x3pe9h/folder/145241239366",
    "aapm": "https://www.aapm.org/GrandChallenge/LowDoseCT/",
    "tcia": "https://www.cancerimagingarchive.net/collection/ldct-and-projection-data/",
    "idc": "https://portal.imaging.datacommons.cancer.gov/collections/ldct_and_projection_data",
}


def render(request: Request, name: str, status: int = 200, **ctx) -> HTMLResponse:
    st = request.app.state
    ctx = {"links": LINKS, "asset_v": st.asset_version, "retention": st.settings.RETENTION_DAYS, **ctx}
    # Trang có nội dung riêng của từng trình duyệt nên không cho lưu đệm dùng chung
    return st.templates.TemplateResponse(request, name, ctx, status_code=status,
                                         headers={"Cache-Control": "private, no-cache"})


@router.get("/")
def index(request: Request):
    cat = request.app.state.catalog
    patients = sorted({x.patient for x in cat.samples.values()})
    return render(request, "index.html", samples=list(cat.samples.values()), patients=patients,
                  downloads=list(cat.download_files()), max_mb=request.app.state.settings.MAX_UPLOAD_MB)


@router.get("/runs/{run_id}")
def run_page(request: Request, run_id: str):
    st = request.app.state
    with Session(st.engine) as s:
        payload = run_payload(s, st.settings, load_run(s, run_id), request.state.owner_id)
    models = [m for m in st.catalog.models if m["angle"] in payload["angles"]]
    return render(request, "run.html", run=payload, models=models)


@router.get("/history")
def history_page(request: Request, page: int = Query(1, ge=1, le=10_000)):
    st = request.app.state
    with Session(st.engine) as s:
        rows, total = runs_svc.list_runs(s, request.state.owner_id, page, PAGE_SIZE)
        items = history_items(s, st.settings, rows)
    return render(request, "history.html", items=items, page=page, pages=max(1, -(-total // PAGE_SIZE)))


@router.get("/guide")
def guide(request: Request):
    return render(request, "guide.html", downloads=list(request.app.state.catalog.download_files()))
