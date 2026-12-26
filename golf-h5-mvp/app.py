import asyncio
import os
import tempfile
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response
from starlette.concurrency import run_in_threadpool
from analyzer import analyze

app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
limit = 80 * 1024**2
slots = asyncio.Semaphore(int(os.getenv("ANALYSIS_SLOTS", "2")))


@app.middleware("http")
async def private(request, call_next):
    try:
        response = await call_next(request)
    except Exception:
        response = JSONResponse({"detail": "分析失败，请换一段视频重试"}, 500)
    response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Permissions-Policy"] = "camera=(), microphone=()"
    return response


@app.get("/healthz")
def health():
    return {"status": "ok"}


@app.get("/")
def home():
    return HTMLResponse(Path(__file__).with_name("templates").joinpath("index.html").read_text("utf8"))


@app.post("/analyze")
async def diagnose(request: Request):
    if request.headers.get("sec-fetch-site") == "cross-site":
        raise HTTPException(403, "请在本站上传")
    if slots.locked():
        raise HTTPException(429, "分析繁忙，请稍后重试")
    async with slots:
        # Linux can reopen an anonymous file through procfs for both OpenCV passes.
        anonymous = Path("/proc/self/fd").is_dir()
        with (tempfile.TemporaryFile() if anonymous else
              tempfile.NamedTemporaryFile(suffix=".mp4", delete=False, prefix="swing-")) as f:
            try:
                async with asyncio.timeout(100):
                    async for chunk in request.stream():
                        if f.tell() + len(chunk) > limit:
                            raise HTTPException(413, "文件超过 80 MB")
                        f.write(chunk)
                f.seek(0)
                if f.read(12)[4:8] not in (b"ftyp", b"moov", b"mdat", b"wide"):
                    raise HTTPException(415, "请选择 MP4 或 MOV 视频")
                if anonymous:
                    path = f"/proc/self/fd/{f.fileno()}"
                else:
                    path = f.name
                    f.close()
                png = await run_in_threadpool(analyze, path)
                return Response(png, media_type="image/png")
            except TimeoutError as error:
                raise HTTPException(408, "上传超时，请重试") from error
            except ValueError as error:
                raise HTTPException(422, str(error)) from error
            finally:
                f.close()
                if not anonymous:
                    os.unlink(f.name)
