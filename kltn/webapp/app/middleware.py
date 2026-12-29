"""Middleware ASGI thuần: giới hạn dung lượng, cookie ẩn danh, header bảo mật."""

from http.cookies import SimpleCookie
import uuid

from starlette.datastructures import Headers, MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.errors import AppError

COOKIE = "owner_id"
COOKIE_MAX_AGE = 180 * 24 * 3600
# Chỉ cho phép tài nguyên của chính app
CSP = ("default-src 'self'; img-src 'self' data:; object-src 'none'; base-uri 'none'; "
       "form-action 'self'; frame-ancestors 'none'")
# Phần bao ngoài của multipart (ranh giới, tên trường) không tính vào dung lượng tệp
FORM_OVERHEAD = 16 * 1024


def _valid_uuid(value: str | None) -> bool:
    try:
        return value is not None and str(uuid.UUID(value)) == value
    except ValueError:
        return False


class AppMiddleware:
    def __init__(self, app: ASGIApp, max_upload_bytes: int):
        self.app = app
        self.max_body = max_upload_bytes + FORM_OVERHEAD

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        path = scope["path"]
        headers = Headers(scope=scope)
        owner = self._owner_from_cookie(headers)
        is_new = owner is None
        scope.setdefault("state", {})["owner_id"] = owner = owner or str(uuid.uuid4())
        plain = path.startswith("/static/") or path in ("/healthz", "/readyz", "/api/samples/thumbs.webp")

        async def send_wrapped(message: Message) -> None:
            if message["type"] == "http.response.start":
                out = MutableHeaders(scope=message)
                out["X-Content-Type-Options"] = "nosniff"
                out["Referrer-Policy"] = "same-origin"
                out["Content-Security-Policy"] = CSP
                # Gia hạn cookie mỗi lần mở trang; API chỉ đặt khi trình duyệt chưa có
                if not plain and (is_new or not path.startswith("/api/")):
                    cookie = f"{COOKIE}={owner}; Max-Age={COOKIE_MAX_AGE}; Path=/; HttpOnly; SameSite=Lax"
                    # Qua ngrok là HTTPS; mở bằng 127.0.0.1 thì không đặt Secure
                    out.append("Set-Cookie", cookie + ("; Secure" if scope["scheme"] == "https" else ""))
            await send(message)

        await self.app(scope, self._limited(headers, receive), send_wrapped)

    @staticmethod
    def _owner_from_cookie(headers: Headers) -> str | None:
        try:
            jar = SimpleCookie(headers.get("cookie", ""))
        except Exception:  # cookie hỏng do trang khác đặt
            return None
        value = jar[COOKIE].value if COOKIE in jar else None
        return value if _valid_uuid(value) else None

    def _limited(self, headers: Headers, receive: Receive) -> Receive:
        """Từ chối theo Content-Length, và vẫn đếm khi đọc từng khối (client có thể khai sai)."""
        declared = headers.get("content-length", "")
        too_big = declared.isdigit() and int(declared) > self.max_body
        seen = 0

        async def wrapped() -> Message:
            nonlocal seen
            if too_big:
                raise AppError("FILE_TOO_LARGE")
            message = await receive()
            if message["type"] == "http.request":
                seen += len(message.get("body", b""))
                if seen > self.max_body:
                    raise AppError("FILE_TOO_LARGE")
            return message

        return wrapped
