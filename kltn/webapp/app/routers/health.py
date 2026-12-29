"""/healthz: web và database sống. /readyz: thêm điều kiện worker sẵn sàng."""

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.services.runs import worker_alive

router = APIRouter()


@router.get("/healthz")
def healthz(request: Request) -> JSONResponse:
    try:
        with request.app.state.engine.connect() as conn:
            conn.execute(text("SELECT 1 FROM runs LIMIT 1"))
    except Exception:
        return JSONResponse({"ok": False, "database": False}, status_code=503)
    return JSONResponse({"ok": True, "version": request.app.state.version})


@router.get("/readyz")
def readyz(request: Request) -> JSONResponse:
    try:
        with Session(request.app.state.engine) as s:
            ready, state = worker_alive(s)
            device = state.device if state else None
    except Exception:
        return JSONResponse({"ready": False, "database": False}, status_code=503)
    return JSONResponse({"ready": ready, "device": device}, status_code=200 if ready else 503)
