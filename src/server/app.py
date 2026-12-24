import hmac
import json
from collections import deque
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from time import monotonic
from typing import Any, TypeVar
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, ValidationError
from starlette.applications import Starlette
from starlette.datastructures import Headers, MutableHeaders
from starlette.requests import HTTPConnection, Request
from starlette.responses import FileResponse, JSONResponse, Response, StreamingResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from src.sandbox.artifacts import TYPES
from src.sandbox.config import MIB
from src.sandbox.errors import TransferError
from src.server.runs import Conflict, RunManager, Settings
from src.server.store import LOGIN_DAYS

STATIC = Path(__file__).with_name("static")
# The __Host- prefix makes browsers require HTTPS and refuse other subdomains.
COOKIE = "__Host-sciagent"
MAX_JSON = 64 * 1024
MAX_FAILURES = 10
MAX_DISCARD = 100 * MIB
HEADERS = {
    "Content-Security-Policy": (
        "default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self'; "
        "connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
    ),
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
}


class Body(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


T = TypeVar("T", bound=Body)


class Login(Body):
    token: str = Field(max_length=512)


class Rename(Body):
    title: str = Field(min_length=1, max_length=120)


class Question(Body):
    question: str = Field(min_length=1, max_length=8000)
    web_search: bool = True
    strict: bool = False
    history: bool = True


class Refused(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


async def _read(request: Request, limit: int) -> bytes:
    size = request.headers.get("content-length", "")
    if size.isdecimal() and int(size) > limit:
        raise Refused(
            413,
            f"The limit is {limit // MIB or limit // 1024} {'MB' if limit >= MIB else 'KB'}.",
        )
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > limit:
            raise Refused(413, "The upload is too large.")
        body.extend(chunk)
    return bytes(body)


async def _parse(request: Request, kind: type[T]) -> T:
    return kind.model_validate_json(await _read(request, MAX_JSON))


class Guard:
    """Add security headers and require a sign-in for the API.

    Hypercorn closes the whole HTTP/2 connection, live streams included, when
    request data arrives after its response. The rest of an unread body is
    therefore discarded before any response starts.
    """

    def __init__(self, app: ASGIApp):
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        path = scope["path"]
        api = path.startswith("/api/")

        unread = scope["method"] not in {"GET", "HEAD"}

        async def tracked() -> Message:
            nonlocal unread
            message = await receive()
            unread = message["type"] == "http.request" and message.get("more_body", False)
            return message

        async def secured(message: Message) -> None:
            if message["type"] == "http.response.start":
                discarded = 0
                while unread and discarded < MAX_DISCARD:
                    discarded += len((await tracked()).get("body", b""))
                headers = MutableHeaders(scope=message)
                for name, value in HEADERS.items():
                    headers.setdefault(name, value)
                headers.setdefault("Cache-Control", "no-store" if api else "no-cache")
            await send(message)

        headers = Headers(scope=scope)
        origin = headers.get("origin")
        if (
            scope["method"] not in {"GET", "HEAD"}
            and origin
            and urlsplit(origin).netloc != headers.get("host")
        ):
            response = JSONResponse({"error": "Cross-site request refused."}, 403)
            await response(scope, tracked, secured)
            return
        if api and path != "/api/login":
            cookie = HTTPConnection(scope).cookies.get(COOKIE, "")
            manager: RunManager = scope["app"].state.manager
            if not cookie or not manager.store.signed_in(cookie):
                response = JSONResponse({"error": "Sign in to continue."}, 401)
                await response(scope, tracked, secured)
                return
        await self.app(scope, tracked, secured)


def _error(status: int) -> Callable[[Request, Exception], Awaitable[Response]]:
    async def handle(request: Request, exc: Exception) -> Response:
        return JSONResponse({"error": str(exc)}, status)

    return handle


async def _refused(request: Request, exc: Exception) -> Response:
    assert isinstance(exc, Refused)
    return JSONResponse({"error": str(exc)}, exc.status)


async def _missing(request: Request, exc: Exception) -> Response:
    return JSONResponse({"error": "Not found."}, 404)


async def _invalid(request: Request, exc: Exception) -> Response:
    assert isinstance(exc, ValidationError)
    issue = exc.errors(include_input=False, include_url=False, include_context=False)[0]
    field = ".".join(map(str, issue["loc"]))
    return JSONResponse({"error": f"{field}: {issue['msg']}".lstrip(": ")}, 422)


def _run_view(run: dict[str, Any]) -> dict[str, Any]:
    return {k: run[k] for k in ("id", "question", "options", "files", "status", "result")}


def create_app(settings: Settings, access_token: str) -> Starlette:
    failures: deque[float] = deque(maxlen=MAX_FAILURES)

    @asynccontextmanager
    async def lifespan(app: Starlette) -> AsyncIterator[None]:
        app.state.manager = RunManager(settings)
        try:
            yield
        finally:
            await app.state.manager.close()

    def manager(request: Request) -> RunManager:
        found: RunManager = request.app.state.manager
        return found

    async def index(request: Request) -> Response:
        return FileResponse(STATIC / "index.html")

    async def login(request: Request) -> Response:
        if len(failures) == MAX_FAILURES and monotonic() - failures[0] < 60:
            raise Refused(429, "Too many attempts. Wait a minute and try again.")
        body = await _parse(request, Login)
        if not hmac.compare_digest(body.token.encode(), access_token.encode()):
            failures.append(monotonic())
            raise Refused(403, "That access token is not valid.")
        response = JSONResponse({"ok": True})
        response.set_cookie(
            COOKIE,
            manager(request).store.login(),
            max_age=LOGIN_DAYS * 86400,
            secure=True,
            httponly=True,
            samesite="strict",
        )
        return response

    async def logout(request: Request) -> Response:
        manager(request).store.logout(request.cookies[COOKIE])
        response = JSONResponse({"ok": True})
        response.delete_cookie(COOKIE, secure=True, httponly=True, samesite="strict")
        return response

    async def info(request: Request) -> Response:
        return JSONResponse(
            {
                "model": settings.model_name,
                "ready": settings.model is not None,
                "file_types": sorted(TYPES),
                "max_file_bytes": settings.sandbox.max_artifact_size_mb * MIB,
            }
        )

    async def sessions(request: Request) -> Response:
        store = manager(request).store
        if request.method == "POST":
            return JSONResponse(store.create_session(), 201)
        return JSONResponse(store.sessions())

    async def session(request: Request) -> Response:
        app, key = manager(request), request.path_params["session"]
        found = app.store.session(key)
        if request.method == "DELETE":
            await app.delete_session(key)
            return Response(status_code=204)
        if request.method == "PATCH":
            app.store.rename_session(key, (await _parse(request, Rename)).title)
            found = app.store.session(key)
        return JSONResponse(
            {
                **found,
                "files": app.store.files(key),
                "runs": [_run_view(run) for run in app.store.runs(key)],
            }
        )

    async def file(request: Request) -> Response:
        app = manager(request)
        key, name = request.path_params["session"], request.path_params["name"]
        app.store.session(key)
        if request.method == "PUT":
            limit = settings.sandbox.max_artifact_size_mb * MIB
            data = await _read(request, limit)
            app.store.session(key)
            await app.upload(key, name, data)
            return JSONResponse(app.store.files(key), 201)
        if request.method == "DELETE":
            if not app.delete_file(key, name):
                raise KeyError(name)
            return JSONResponse(app.store.files(key))
        return FileResponse(
            app.file_path(key, name), filename=name, media_type="application/octet-stream"
        )

    async def start(request: Request) -> Response:
        body = await _parse(request, Question)
        run = manager(request).start(
            request.path_params["session"],
            body.question,
            body.model_dump(exclude={"question"}),
        )
        return JSONResponse(_run_view(run), 201)

    async def stop(request: Request) -> Response:
        app, key = manager(request), request.path_params["run"]
        app.store.run(key)
        await app.stop(key)
        return JSONResponse({"ok": True}, 202)

    async def resume(request: Request) -> Response:
        app, key = manager(request), request.path_params["run"]
        app.resume(key)
        return JSONResponse(_run_view(app.store.run(key)), 202)

    async def events(request: Request) -> Response:
        app, key = manager(request), request.path_params["run"]
        app.store.run(key)
        last = request.headers.get("last-event-id") or request.query_params.get("after", "")
        after = int(last) if last.isdecimal() else 0
        return StreamingResponse(app.stream(key, after), media_type="text/event-stream")

    async def history(request: Request) -> Response:
        app, key = manager(request), request.path_params["run"]
        app.store.run(key)
        return JSONResponse(
            [
                {"sequence": number, "kind": kind, "data": json.loads(data)}
                for number, kind, data in app.store.events(key)
            ]
        )

    async def artifact(request: Request) -> Response:
        path, name, mime = manager(request).artifact(
            request.path_params["run"], request.path_params["artifact"]
        )
        # Generated files are untrusted. Only images are displayed.
        inline = mime == "image/png" and "download" not in request.query_params
        return FileResponse(
            path,
            filename=name,
            media_type=mime if inline else "application/octet-stream",
            content_disposition_type="inline" if inline else "attachment",
        )

    app = Starlette(
        lifespan=lifespan,
        routes=[
            Route("/", index),
            Route("/api/login", login, methods=["POST"]),
            Route("/api/logout", logout, methods=["POST"]),
            Route("/api/info", info),
            Route("/api/sessions", sessions, methods=["GET", "POST"]),
            Route("/api/sessions/{session}", session, methods=["GET", "PATCH", "DELETE"]),
            Route(
                "/api/sessions/{session}/files/{name}", file, methods=["GET", "PUT", "DELETE"]
            ),
            Route("/api/sessions/{session}/runs", start, methods=["POST"]),
            Route("/api/runs/{run}/events", events),
            Route("/api/runs/{run}/history", history),
            Route("/api/runs/{run}/stop", stop, methods=["POST"]),
            Route("/api/runs/{run}/resume", resume, methods=["POST"]),
            Route("/api/runs/{run}/artifacts/{artifact}", artifact),
            Mount("/static", StaticFiles(directory=STATIC)),
        ],
        exception_handlers={
            KeyError: _missing,
            Refused: _refused,
            Conflict: _error(409),
            TransferError: _error(422),
            ValidationError: _invalid,
        },
    )
    app.add_middleware(Guard)
    return app
