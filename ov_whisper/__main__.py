"""Whisper speech-to-text on OpenVINO: Wyoming (Home Assistant) and whisper-asr HTTP (Bazarr)."""

from __future__ import annotations

import argparse
import asyncio
import logging
from functools import partial
from pathlib import Path

from aiohttp import web
from wyoming.info import AsrModel, AsrProgram, Attribution, Info
from wyoming.server import AsyncServer

from . import __version__
from .engine import Engine
from .http_api import build_app
from .languages import LANGUAGES
from .wyoming_handler import WhisperEventHandler

_LOGGER = logging.getLogger("ov_whisper")


def _resolve_model(model: str, revision: str | None, data_dir: Path) -> Path:
    path = Path(model)
    if path.is_dir():
        return path
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    cache_dir = str(data_dir / "models")
    try:
        return Path(snapshot_download(model, revision=revision, cache_dir=cache_dir, local_files_only=True))
    except LocalEntryNotFoundError:
        _LOGGER.info("Fetching %s (revision %s) into %s", model, revision or "main", cache_dir)
        return Path(snapshot_download(model, revision=revision, cache_dir=cache_dir))


async def _main(args: argparse.Namespace) -> None:
    model_dir = _resolve_model(args.model, args.model_revision, args.data_dir)
    engine = Engine(model_dir, args.device, args.data_dir / "ov-cache", args.model)
    await asyncio.get_running_loop().run_in_executor(None, engine.warmup)

    attribution = Attribution(name="OpenAI", url="https://github.com/openai/whisper")
    info = Info(
        asr=[
            AsrProgram(
                name="ov-whisper",
                description="Whisper on OpenVINO",
                attribution=attribution,
                installed=True,
                version=__version__,
                models=[
                    AsrModel(
                        name=args.model,
                        description=f"{args.model} ({engine.device})",
                        attribution=attribution,
                        installed=True,
                        languages=list(LANGUAGES),
                        version=None,
                    )
                ],
            )
        ]
    )

    runner = web.AppRunner(build_app(engine), access_log=None)
    try:
        await runner.setup()
        await web.TCPSite(runner, args.http_host, args.http_port).start()
        _LOGGER.info("HTTP API listening on %s:%s", args.http_host, args.http_port)

        server = AsyncServer.from_uri(args.wyoming_uri)
        _LOGGER.info("Wyoming server listening on %s", args.wyoming_uri)
        await server.run(partial(WhisperEventHandler, info, engine, args.language))
    finally:
        await runner.cleanup()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        default="OpenVINO/whisper-large-v3-turbo-int8-ov",
        help="Hugging Face repo id of an OpenVINO Whisper export, or a local directory",
    )
    parser.add_argument("--model-revision", default=None, help="Hugging Face revision (commit) to pin the model to")
    parser.add_argument("--device", default="GPU", help="OpenVINO device (GPU, CPU, NPU); falls back to CPU")
    parser.add_argument("--data-dir", type=Path, default=Path("/data"), help="model and compiled-kernel cache")
    parser.add_argument(
        "--language", default=None, help="default Wyoming language when the client sends none (auto-detect if unset)"
    )
    parser.add_argument("--wyoming-uri", default="tcp://0.0.0.0:10300")
    parser.add_argument("--http-host", default="0.0.0.0")
    parser.add_argument("--http-port", type=int, default=9000)
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()
    logging.basicConfig(level=args.log_level.upper(), format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    for noisy in ("httpx", "httpx2", "huggingface_hub"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    if args.language and args.language not in LANGUAGES:
        parser.error(f"unsupported language: {args.language}")
    asyncio.run(_main(args))


if __name__ == "__main__":
    main()
