"""Whisper speech-to-text on OpenVINO with Wyoming and whisper-asr-webservice compatible APIs."""

from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

try:
    __version__ = version("ov-whisper")
except PackageNotFoundError:
    _bundled = Path(__file__).with_name("VERSION")
    __version__ = _bundled.read_text().strip() if _bundled.is_file() else "dev"
