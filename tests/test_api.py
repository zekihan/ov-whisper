import asyncio
import unittest
from unittest.mock import AsyncMock, Mock, patch

import numpy as np
from aiohttp import FormData
from aiohttp.test_utils import TestClient, TestServer
from wyoming.asr import Transcribe, Transcript
from wyoming.audio import AudioChunk, AudioStart, AudioStop
from wyoming.event import Event
from wyoming.info import AsrProgram, Attribution, Describe, Info

from ov_whisper.engine import SAMPLE_RATE, Result, Segment
from ov_whisper.http_api import _decode_with_ffmpeg, build_app, format_result
from ov_whisper.wyoming_handler import WhisperEventHandler


class FakeEngine:
    model_name = "fake-model"
    device = "CPU"

    def __init__(self):
        self.calls: list[tuple] = []

    async def transcribe_short(self, audio, language):
        self.calls.append(("short", len(audio), language))
        return Result(text="ışığı kapat", language=language or "tr")

    async def transcribe_long(self, audio, language, task):
        self.calls.append(("long", len(audio), language, task))
        return Result(
            text="Merhaba dünya. İkinci satır.",
            language=language or "tr",
            segments=[Segment(0.0, 1.5, "Merhaba dünya."), Segment(61.25, 3725.5, "İkinci satır.")],
        )

    async def detect_language(self, audio):
        self.calls.append(("detect", len(audio)))
        return "tr"


def pcm(seconds: float) -> bytes:
    return np.zeros(int(seconds * SAMPLE_RATE), dtype=np.int16).tobytes()


class FormatTest(unittest.TestCase):
    result = Result(
        text="a b",
        language="en",
        segments=[Segment(0.0, 1.5, "a"), Segment(61.25, 3725.5, "b")],
    )

    def test_srt(self):
        body, _ = format_result(self.result, "srt")
        self.assertEqual(
            body,
            "1\n00:00:00,000 --> 00:00:01,500\na\n\n2\n00:01:01,250 --> 01:02:05,500\nb\n",
        )

    def test_vtt(self):
        body, content_type = format_result(self.result, "vtt")
        self.assertTrue(body.startswith("WEBVTT\n\n00:00:00.000 --> 00:00:01.500\na\n"))
        self.assertEqual(content_type, "text/vtt")

    def test_tsv_rounds_to_the_same_milliseconds_as_srt(self):
        result = Result(text="a", language="en", segments=[Segment(1.001, 2.002, "a")])
        body, content_type = format_result(result, "tsv")
        self.assertEqual(body, "start\tend\ttext\n1001\t2002\ta\n")
        self.assertEqual(content_type, "text/tab-separated-values")
        self.assertIn("00:00:01,001 --> 00:00:02,002", format_result(result, "srt")[0])

    def test_txt_is_default(self):
        self.assertEqual(format_result(self.result, "txt")[0], "a b\n")
        self.assertEqual(format_result(self.result, "unknown")[0], "a b\n")


class DecoderTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.proc = Mock(returncode=None, wait=AsyncMock())
        self.enterContext(patch("ov_whisper.http_api.shutil.which", return_value="ffmpeg"))
        self.enterContext(patch("ov_whisper.http_api.asyncio.create_subprocess_exec", return_value=self.proc))

    async def test_completed_decode_returns_pcm(self):
        self.proc.communicate = AsyncMock(return_value=(pcm(1), b""))
        self.proc.returncode = 0
        self.assertEqual(await _decode_with_ffmpeg(b"fixture"), pcm(1))
        self.proc.communicate.assert_awaited_once_with(b"fixture")
        self.proc.kill.assert_not_called()

    async def test_cancelled_decode_stops_and_drains_decoder(self):
        started = asyncio.Event()
        killed = asyncio.Event()
        drained = asyncio.Event()

        async def communicate(data):
            started.set()
            await killed.wait()
            drained.set()
            return b"", b""

        self.proc.communicate = communicate
        self.proc.kill.side_effect = killed.set
        task = asyncio.create_task(_decode_with_ffmpeg(b"fixture"))
        await asyncio.wait_for(started.wait(), timeout=1)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=1)
        self.proc.kill.assert_called_once()
        self.assertTrue(drained.is_set())
        self.proc.wait.assert_awaited_once()

    async def test_exit_during_cleanup_preserves_pipe_error(self):
        self.proc.communicate = AsyncMock(side_effect=OSError("pipe error"))
        self.proc.kill.side_effect = ProcessLookupError
        with self.assertRaisesRegex(OSError, "pipe error"):
            await _decode_with_ffmpeg(b"fixture")
        self.proc.wait.assert_awaited_once()


class HttpApiTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.engine = FakeEngine()
        self.client = TestClient(TestServer(build_app(self.engine)))
        await self.client.start_server()

    async def asyncTearDown(self):
        await self.client.close()

    def form(self, data: bytes) -> FormData:
        form = FormData()
        form.add_field("audio_file", data, filename="audio.pcm")
        return form

    async def test_asr_srt_with_raw_pcm_like_bazarr(self):
        resp = await self.client.post(
            "/asr",
            params={"task": "transcribe", "language": "tr", "output": "srt", "encode": "false", "video_file": "x.mkv"},
            data=self.form(pcm(2)),
        )
        self.assertEqual(resp.status, 200)
        self.assertIn("00:00:00,000 --> 00:00:01,500\nMerhaba dünya.", await resp.text())
        self.assertEqual(self.engine.calls, [("long", 2 * SAMPLE_RATE, "tr", "transcribe")])

    async def test_detect_language_matches_whisper_asr_webservice(self):
        resp = await self.client.post("/detect-language", params={"encode": "false"}, data=self.form(pcm(1)))
        self.assertEqual(await resp.json(), {"detected_language": "turkish", "language_code": "tr"})

    async def test_rejects_unknown_language_and_task(self):
        for params in ({"language": "xx"}, {"task": "summarize"}):
            resp = await self.client.post("/asr", params={"encode": "false", **params}, data=self.form(pcm(1)))
            self.assertEqual(resp.status, 400)

    async def test_missing_audio_file(self):
        form = FormData()
        form.add_field("other", b"x", filename="x")
        resp = await self.client.post("/asr", params={"encode": "false"}, data=form)
        self.assertEqual(resp.status, 400)

    async def test_empty_decoded_audio_never_reaches_inference(self):
        with patch("ov_whisper.http_api._decode_with_ffmpeg", return_value=b""):
            for endpoint in ("/asr", "/detect-language"):
                with self.subTest(endpoint=endpoint):
                    resp = await self.client.post(endpoint, data=self.form(b"empty container"))
                    self.assertEqual(resp.status, 400)
        self.assertEqual(self.engine.calls, [])

    async def test_health(self):
        resp = await self.client.get("/health")
        self.assertEqual(await resp.json(), {"status": "ok", "model": "fake-model", "device": "CPU"})


class WyomingHandlerTest(unittest.IsolatedAsyncioTestCase):
    async def test_restarted_audio_stream_resets_resampling_state(self):
        engine = FakeEngine()
        engine.transcribe_short = AsyncMock(return_value=Result(text="", language="en"))
        handler = WhisperEventHandler(Info(), engine, "en", asyncio.StreamReader(), None)
        handler.write_event = AsyncMock()

        for level in (1000, 0):
            await handler.handle_event(AudioStart(rate=8000, width=2, channels=1).event())
            chunk = np.full(800, level, dtype=np.int16).tobytes()
            await handler.handle_event(AudioChunk(rate=8000, width=2, channels=1, audio=chunk).event())
        await handler.handle_event(AudioStop().event())

        audio, language = engine.transcribe_short.await_args.args
        self.assertEqual(language, "en")
        self.assertGreater(len(audio), 0)
        self.assertEqual(np.count_nonzero(audio), 0)

    async def test_transcribe_flow_and_describe(self):
        engine = FakeEngine()
        info = Info(
            asr=[
                AsrProgram(
                    name="ov-whisper",
                    description="",
                    attribution=Attribution("a", "b"),
                    installed=True,
                    version="0",
                    models=[],
                )
            ]
        )
        written: list[Event] = []
        reader = asyncio.StreamReader()
        handler = WhisperEventHandler(info, engine, "en", reader, None)

        async def write_event(event):
            written.append(event)

        handler.write_event = write_event

        self.assertTrue(await handler.handle_event(Describe().event()))
        self.assertTrue(Info.is_type(written[-1].type))

        self.assertTrue(await handler.handle_event(Transcribe(language="tr").event()))
        self.assertTrue(await handler.handle_event(AudioStart(rate=48000, width=2, channels=2).event()))
        chunk = np.zeros(48000 * 2, dtype=np.int16).tobytes()
        self.assertTrue(await handler.handle_event(AudioChunk(rate=48000, width=2, channels=2, audio=chunk).event()))
        self.assertFalse(await handler.handle_event(AudioStop().event()))

        transcript = Transcript.from_event(written[-1])
        self.assertEqual(transcript.text, "ışığı kapat")
        self.assertEqual(engine.calls, [("short", SAMPLE_RATE, "tr")])


if __name__ == "__main__":
    unittest.main()
