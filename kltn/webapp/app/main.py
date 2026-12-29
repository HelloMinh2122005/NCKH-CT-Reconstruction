"""Tạo ứng dụng FastAPI. Chạy: python -m uvicorn app.main:app --host 127.0.0.1 --port 8080"""

from contextlib import asynccontextmanager
import hashlib
import logging
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from starlette.exceptions import HTTPException
from starlette.middleware.gzip import GZipMiddleware

from app.config import REPO_ROOT, Settings, get_settings
from app.db import make_engine
from app.errors import AppError
from app.middleware import AppMiddleware
from app.routers import health, pages, runs, samples
from app.services.catalog import Catalog

APP_DIR = Path(__file__).resolve().parent
log = logging.getLogger("app")


def git_commit(root: Path = REPO_ROOT) -> str:
    """Đọc mã commit thẳng từ thư mục .git, không gọi lệnh git."""
    try:
        head = (root / ".git" / "HEAD").read_text(encoding="utf-8").strip()
        if not head.startswith("ref: "):
            return head[:12]
        ref = head[5:]
        loose = root / ".git" / ref
        if loose.exists():
            return loose.read_text(encoding="utf-8").strip()[:12]
        for line in (root / ".git" / "packed-refs").read_text(encoding="utf-8").splitlines():
            if line.endswith(" " + ref):
                return line[:12]
    except OSError:
        pass
    return "khong-ro"


class CachedStatic(StaticFiles):
    """Tệp tĩnh có ?v=<mã băm> trong link nên cho lưu đệm lâu, đỡ tốn hạn mức ngrok."""

    def file_response(self, *args, **kwargs) -> Response:
        response = super().file_response(*args, **kwargs)
        response.headers["Cache-Control"] = "public, max-age=604800"
        return response


def _asset_version() -> str:
    digest = hashlib.sha256()
    for path in sorted((APP_DIR / "static").glob("*")):
        digest.update(path.read_bytes())
    return digest.hexdigest()[:10]


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        settings.ensure_dirs()
        yield
        app.state.engine.dispose()

    app = FastAPI(title="LA-CT Web", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.state.settings = settings
    app.state.engine = make_engine(settings.database_url)
    app.state.catalog = Catalog(settings)
    app.state.version = git_commit()
    app.state.asset_version = _asset_version()
    app.state.templates = Jinja2Templates(APP_DIR / "templates")

    app.add_middleware(GZipMiddleware, minimum_size=500)
    app.add_middleware(AppMiddleware, max_upload_bytes=settings.max_upload_bytes)
    app.mount("/static", CachedStatic(directory=APP_DIR / "static"), name="static")
    for module in (health, samples, runs, pages):
        app.include_router(module.router)
    _install_error_handlers(app)
    return app


def _install_error_handlers(app: FastAPI) -> None:
    """API trả JSON có mã lỗi, trang web trả trang lỗi tiếng Việt."""

    def respond(request: Request, exc: AppError) -> Response:
        if request.url.path.startswith("/api/"):
            return JSONResponse(exc.body(), status_code=exc.status)
        return pages.render(request, "error.html", status=exc.status, message=exc.message)

    @app.exception_handler(AppError)
    async def on_app_error(request: Request, exc: AppError):
        return respond(request, exc)

    @app.exception_handler(HTTPException)
    async def on_http_error(request: Request, exc: HTTPException):
        err = AppError("NOT_FOUND" if exc.status_code == 404 else "INVALID_INPUT",
                       None if exc.status_code == 404 else "Yêu cầu không hợp lệ.")
        err.status = exc.status_code
        return respond(request, err)

    @app.exception_handler(RequestValidationError)
    async def on_validation_error(request: Request, exc: RequestValidationError):
        return respond(request, AppError("INVALID_INPUT", "Yêu cầu không hợp lệ."))

    @app.exception_handler(Exception)
    async def on_unexpected(request: Request, exc: Exception):
        # Không trả chi tiết kỹ thuật ra ngoài; chi tiết nằm trong log của web
        log.error("Lỗi không lường trước tại %s: %s", request.url.path, type(exc).__name__)
        err = AppError("INVALID_INPUT", "Hệ thống gặp lỗi. Hãy thử lại sau ít phút.")
        err.code, err.status = "INTERNAL", 500
        return respond(request, err)


app = create_app()
