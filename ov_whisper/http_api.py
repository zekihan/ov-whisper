"""HTTP API compatible with whisper-asr-webservice (/asr, /detect-language) for Bazarr."""

from __future__ import annotations

import asyncio
import json
import logging
import shutil
from contextlib import suppress

import numpy as np
from aiohttp import web

from .engine import SAMPLE_RATE, Engine, Result
from .languages import LANGUAGES

_LOGGER = logging.getLogger(__name__)

MAX_UPLOAD = 4 * 1024**3


def _ts(seconds: float, sep: str) -> str:
    ms = int(round(seconds * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}{sep}{ms:03d}"


def format_result(result: Result, output: str) -> tuple[str, str]:
    if output == "srt":
        body = "\n".join(
            f"{i}\n{_ts(s.start, ',')} --> {_ts(s.end, ',')}\n{s.text}\n" for i, s in enumerate(result.segments, 1)
        )
        return body, "text/plain"
    if output == "vtt":
        body = "WEBVTT\n\n" + "\n".join(
            f"{_ts(s.start, '.')} --> {_ts(s.end, '.')}\n{s.text}\n" for s in result.segments
        )
        return body, "text/vtt"
    if output == "tsv":
        body = "start\tend\ttext\n" + "".join(
            f"{round(s.start * 1000)}\t{round(s.end * 1000)}\t{s.text}\n" for s in result.segments
        )
        return body, "text/tab-separated-values"
    if output == "json":
        body = json.dumps(
            {
                "text": result.text,
                "language": result.language,
                "segments": [
                    {"id": i, "start": s.start, "end": s.end, "text": s.text} for i, s in enumerate(result.segments)
                ],
            },
            ensure_ascii=False,
        )
        return body, "application/json"
    return result.text + "\n", "text/plain"


async def _decode_with_ffmpeg(data: bytes) -> bytes:
    if not shutil.which("ffmpeg"):
        raise web.HTTPBadRequest(
            text="encode=true needs ffmpeg, which is not installed; send 16 kHz mono s16le with encode=false"
        )
    proc = await asyncio.create_subprocess_exec(
        "ffmpeg",
        "-nostdin",
        "-threads",
        "0",
        "-i",
        "pipe:0",
        "-f",
        "s16le",
        "-ac",
        "1",
        "-acodec",
        "pcm_s16le",
        "-ar",
        str(SAMPLE_RATE),
        "pipe:1",
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    # Keep the pipe readers alive until the child exits, even if the request is cancelled.
    communication = asyncio.create_task(proc.communicate(data))
    try:
        out, err = await asyncio.shield(communication)
    except BaseException:
        if proc.returncode is None:
            with suppress(ProcessLookupError):
                proc.kill()
        await asyncio.gather(communication, return_exceptions=True)
        await proc.wait()
        raise
    if proc.returncode != 0:
        raise web.HTTPBadRequest(text=f"ffmpeg failed: {err.decode(errors='replace')[-500:]}")
    return out


async def _read_audio(request: web.Request) -> np.ndarray:
    data: bytes | None = None
    reader = await request.multipart()
    async for part in reader:
        if part.name == "audio_file":
            data = bytes(await part.read())
    if not data:
        raise web.HTTPBadRequest(text="missing audio_file")
    if request.query.get("encode", "true").lower() == "true":
        data = await _decode_with_ffmpeg(data)
    if len(data) % 2:
        data = data[:-1]
    if not data:
        raise web.HTTPBadRequest(text="no audio samples")
    return np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0


def _language_param(request: web.Request) -> str | None:
    lang = (request.query.get("language") or "").strip().lower() or None
    if lang and lang not in LANGUAGES:
        raise web.HTTPBadRequest(text=f"unsupported language: {lang}")
    return lang


def build_app(engine: Engine) -> web.Application:
    async def asr(request: web.Request) -> web.Response:
        task = request.query.get("task", "transcribe")
        if task not in ("transcribe", "translate"):
            raise web.HTTPBadRequest(text=f"unsupported task: {task}")
        output = request.query.get("output", "txt")
        language = _language_param(request)
        audio = await _read_audio(request)
        _LOGGER.info(
            "ASR request: %.0fs audio, task=%s, language=%s, output=%s, video=%s",
            len(audio) / SAMPLE_RATE,
            task,
            language,
            output,
            request.query.get("video_file"),
        )
        result = await engine.transcribe_long(audio, language, task)
        body, content_type = format_result(result, output)
        return web.Response(text=body, content_type=content_type, charset="utf-8")

    async def detect_language(request: web.Request) -> web.Response:
        audio = await _read_audio(request)
        code = await engine.detect_language(audio) or "und"
        _LOGGER.info("Detected language %s for %s", code, request.query.get("video_file"))
        return web.json_response({"detected_language": LANGUAGES.get(code, "unknown"), "language_code": code})

    async def health(_: web.Request) -> web.Response:
        return web.json_response({"status": "ok", "model": engine.model_name, "device": engine.device})

    app = web.Application(client_max_size=MAX_UPLOAD)
    app.add_routes(
        [
            web.post("/asr", asr),
            web.post("/detect-language", detect_language),
            web.get("/health", health),
            web.get("/", health),
        ]
    )
    return app
