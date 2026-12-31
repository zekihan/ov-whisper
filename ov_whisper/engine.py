"""OpenVINO GenAI Whisper engine with a priority lock between interactive and batch work."""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

_LOGGER = logging.getLogger(__name__)

SAMPLE_RATE = 16000
WINDOW_S = 30.0
MIN_CUT_S = 20.0
CUT_FRAME_S = 0.1
SILENCE_RMS = 0.003
SPEECH_RMS = 0.01
EDGE_PAD_S = 0.3


@dataclass
class Segment:
    start: float
    end: float
    text: str


@dataclass
class Result:
    text: str
    language: str | None
    segments: list[Segment] = field(default_factory=list)


class PriorityLock:
    """One holder at a time; waiting interactive callers always go before batch callers."""

    def __init__(self) -> None:
        self._cond = asyncio.Condition()
        self._busy = False
        self._high_waiting = 0

    async def acquire(self, interactive: bool) -> None:
        async with self._cond:
            if interactive:
                self._high_waiting += 1
            try:
                await self._cond.wait_for(lambda: not self._busy and (interactive or self._high_waiting == 0))
            finally:
                if interactive:
                    self._high_waiting -= 1
            self._busy = True

    async def release(self) -> None:
        async with self._cond:
            self._busy = False
            self._cond.notify_all()


def _split_windows(audio: np.ndarray) -> list[tuple[int, int]]:
    """Split audio into <=30 s windows, cutting at the quietest 100 ms frame after 20 s."""
    win = int(WINDOW_S * SAMPLE_RATE)
    min_cut = int(MIN_CUT_S * SAMPLE_RATE)
    frame = int(CUT_FRAME_S * SAMPLE_RATE)
    windows: list[tuple[int, int]] = []
    start = 0
    n = len(audio)
    while start < n:
        if n - start <= win:
            windows.append((start, n))
            break
        region = audio[start + min_cut : start + win]
        frames = len(region) // frame
        energy = np.sqrt(np.mean(region[: frames * frame].reshape(frames, frame) ** 2, axis=1))
        cut = start + min_cut + int(np.argmin(energy)) * frame + frame // 2
        windows.append((start, cut))
        start = cut
    return windows


def _loudest_window(audio: np.ndarray) -> np.ndarray:
    """Find the highest-energy 30 s interval, including windows between block boundaries."""
    win = int(WINDOW_S * SAMPLE_RATE)
    best = 0
    energy = peak = 0.0
    # Track energy relative to the first window, one block at a time to bound temporary storage.
    for start in range(0, len(audio) - win, win):
        incoming = audio[start + win : start + 2 * win]
        outgoing = audio[start : start + len(incoming)]
        changes = np.cumsum(incoming**2 - outgoing**2, dtype=np.float64)
        index = int(np.argmax(changes))
        if energy + changes[index] > peak:
            peak = energy + changes[index]
            best = start + index + 1
        energy += changes[-1]
    return audio[best : best + win]


def _trim_silence(audio: np.ndarray, start: float, end: float) -> tuple[float, float]:
    """Pull segment edges in from leading/trailing silence so subtitles don't linger over it."""
    frame = int(CUT_FRAME_S * SAMPLE_RATE)
    s = int(start * SAMPLE_RATE) // frame
    e = -(-int(end * SAMPLE_RATE) // frame)
    frames = e - s
    if frames <= 0:
        return start, end
    region = audio[s * frame : e * frame]
    region = np.pad(region, (0, frames * frame - len(region)))
    voiced = np.flatnonzero(np.sqrt(np.mean(region.reshape(frames, frame) ** 2, axis=1)) >= SPEECH_RMS)
    if len(voiced) == 0:
        return start, end
    new_start = max(start, (s + voiced[0]) * CUT_FRAME_S - EDGE_PAD_S)
    new_end = min(end, (s + voiced[-1] + 1) * CUT_FRAME_S + EDGE_PAD_S)
    return new_start, new_end


def _prune_blobs(cache_dir: Path, started_at: float, maps: Path = Path("/proc/self/maps")) -> None:
    """Delete compiled models left by other GPUs or drivers; OpenVINO never evicts them.

    A blob is in use when it was loaded (memory-mapped) or compiled by this start.
    """
    try:
        mapped = maps.read_text()
        blobs = list(cache_dir.glob("*.blob"))
        stale = [b for b in blobs if str(b) not in mapped and b.stat().st_mtime < started_at]
        if len(stale) == len(blobs):  # nothing recognised as in use: do not guess
            return
        for blob in stale:
            size = blob.stat().st_size
            blob.unlink()
            _LOGGER.info("Removed unused compiled model %s (%d MB)", blob.name, size // 1_000_000)
    except OSError as err:
        _LOGGER.warning("Could not prune %s: %s", cache_dir, err)


class Engine:
    def __init__(self, model_dir: Path, device: str, cache_dir: Path, model_name: str) -> None:
        import openvino as ov
        import openvino_genai as og

        available = ov.Core().available_devices
        if device not in available and not any(d.startswith(f"{device}.") for d in available):
            _LOGGER.warning("Device %s not available (have %s); falling back to CPU", device, available)
            device = "CPU"
        self.device = device
        self.model_name = model_name
        cache_dir.mkdir(parents=True, exist_ok=True)
        started_at = time.time()
        started = time.monotonic()
        self._pipe = og.WhisperPipeline(str(model_dir), device, CACHE_DIR=str(cache_dir))
        _LOGGER.info("Loaded %s on %s in %.1fs", model_name, device, time.monotonic() - started)
        _prune_blobs(cache_dir, started_at)
        self._lock = PriorityLock()
        self._loop: asyncio.AbstractEventLoop | None = None

    def warmup(self) -> None:
        self._generate(np.zeros(SAMPLE_RATE, dtype=np.float32), "en", "transcribe", False)

    def _generate(self, audio: np.ndarray, language: str | None, task: str, timestamps: bool):
        kwargs = {"task": task, "return_timestamps": timestamps}
        if language:
            kwargs["language"] = f"<|{language}|>"
        return self._pipe.generate(audio, **kwargs)

    async def _run(self, interactive: bool, fn, *args):
        loop = asyncio.get_running_loop()
        cancelled = threading.Event()

        def run():
            if not cancelled.is_set():
                return fn(*args)

        def finish_cancelled(future: asyncio.Future) -> None:
            # A cancelled caller can leave the worker running, with no one awaiting a late error.
            loop.create_task(self._lock.release())
            if not future.cancelled():
                future.exception()

        await self._lock.acquire(interactive)
        try:
            worker = loop.run_in_executor(None, run)
            try:
                return await asyncio.shield(worker)
            except asyncio.CancelledError:
                cancelled.set()
                worker.add_done_callback(finish_cancelled)
                raise
        finally:
            if not cancelled.is_set():
                await self._lock.release()

    async def transcribe_short(self, audio: np.ndarray, language: str | None) -> Result:
        """Interactive transcription of a short utterance (voice commands)."""
        if not len(audio):
            return Result(text="", language=language)
        started = time.monotonic()
        res = await self._run(True, self._generate, audio, language, "transcribe", False)
        text = " ".join(t.strip() for t in res.texts).strip()
        _LOGGER.info(
            "Transcribed %.1fs of audio in %.2fs (%s): %s",
            len(audio) / SAMPLE_RATE,
            time.monotonic() - started,
            res.language or language,
            text,
        )
        return Result(text=text, language=res.language or language)

    async def transcribe_long(self, audio: np.ndarray, language: str | None, task: str) -> Result:
        """Batch transcription with timestamps; yields to interactive work between windows."""
        started = time.monotonic()
        segments: list[Segment] = []
        detected = language
        for s, e in _split_windows(audio):
            window = audio[s:e]
            if float(np.sqrt(np.mean(window**2))) < SILENCE_RMS:
                continue
            res = await self._run(False, self._generate, window, detected, task, True)
            detected = detected or res.language
            offset = s / SAMPLE_RATE
            window_end = e / SAMPLE_RATE
            for c in res.chunks or []:
                text = c.text.strip()
                if not text:
                    continue
                start = offset + max(0.0, float(c.start_ts))
                if start >= window_end:
                    continue
                end_ts = float(c.end_ts)
                end = window_end if end_ts < 0 else min(window_end, offset + end_ts)
                if end <= start:
                    end = min(window_end, start + 0.2)
                start, end = _trim_silence(audio, start, end)
                segments.append(Segment(start=start, end=end, text=text))
        dur = len(audio) / SAMPLE_RATE
        took = time.monotonic() - started
        _LOGGER.info(
            "Long %s of %.0fs audio in %.0fs (%.1fx realtime), %d segments",
            task,
            dur,
            took,
            dur / took if took else 0,
            len(segments),
        )
        return Result(text=" ".join(s.text for s in segments), language=detected, segments=segments)

    async def detect_language(self, audio: np.ndarray) -> str | None:
        """Detect language from the loudest 30 s window of the first 10 minutes."""
        if not len(audio):
            return None
        window = await asyncio.to_thread(_loudest_window, audio[: 600 * SAMPLE_RATE])
        res = await self._run(False, self._generate, window, None, "transcribe", False)
        return res.language
