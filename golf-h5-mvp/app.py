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
slots = asyncio.Semaphore(2)


@app.middleware("http")
async def private(request, call_next):
    try:
        response = await call_next(request)
    except Exception:
        response = JSONResponse({"detail": "分析失败，请换一段视频重试"}, 500)
    response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate"
    return response


@app.get("/")
def home():
    return HTMLResponse(Path(__file__).with_name("templates").joinpath("index.html").read_text("utf8"))


@app.post("/analyze")
async def diagnose(request: Request):
    async with slots:
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False, prefix="swing-") as f:
            try:
                async for chunk in request.stream():
                    if f.tell() + len(chunk) > limit:
                        raise HTTPException(413, "文件超过 80 MB")
                    f.write(chunk)
                f.close()
                with open(f.name, "rb") as source:
                    if source.read(12)[4:8] not in (b"ftyp", b"moov", b"mdat", b"wide"):
                        raise HTTPException(415, "请选择 MP4 或 MOV 视频")
                png = await run_in_threadpool(analyze, f.name)
                return Response(png, media_type="image/png")
            except ValueError as error:
                raise HTTPException(422, str(error)) from error
            finally:
                f.close()
                os.unlink(f.name)
