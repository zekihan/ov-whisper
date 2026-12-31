"""Wyoming protocol handler (Home Assistant speech-to-text)."""

from __future__ import annotations

import logging

import numpy as np
from wyoming.asr import Transcribe, Transcript
from wyoming.audio import AudioChunk, AudioChunkConverter, AudioStart, AudioStop
from wyoming.event import Event
from wyoming.info import Describe, Info
from wyoming.server import AsyncEventHandler

from .engine import SAMPLE_RATE, Engine

_LOGGER = logging.getLogger(__name__)


class WhisperEventHandler(AsyncEventHandler):
    def __init__(self, info: Info, engine: Engine, default_language: str | None, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._info_event = info.event()
        self._engine = engine
        self._default_language = default_language
        self._language = default_language
        self._reset_audio()

    def _reset_audio(self) -> None:
        self._converter = AudioChunkConverter(rate=SAMPLE_RATE, width=2, channels=1)
        self._audio = bytearray()

    async def handle_event(self, event: Event) -> bool:
        if Describe.is_type(event.type):
            await self.write_event(self._info_event)
            return True

        if Transcribe.is_type(event.type):
            self._language = Transcribe.from_event(event).language or self._default_language
            return True

        if AudioStart.is_type(event.type):
            self._reset_audio()
            return True

        if AudioChunk.is_type(event.type):
            chunk = self._converter.convert(AudioChunk.from_event(event))
            self._audio.extend(chunk.audio)
            return True

        if AudioStop.is_type(event.type):
            audio = np.frombuffer(bytes(self._audio), dtype=np.int16).astype(np.float32) / 32768.0
            self._audio.clear()
            result = await self._engine.transcribe_short(audio, self._language)
            await self.write_event(Transcript(text=result.text, language=result.language).event())
            self._language = self._default_language
            return False

        return True
