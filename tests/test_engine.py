import asyncio
import os
import sys
import tempfile
import threading
import unittest
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from ov_whisper.engine import SAMPLE_RATE, Engine, PriorityLock, Result, _prune_blobs, _split_windows, _trim_silence


def tone(seconds: float, amplitude: float = 0.2) -> np.ndarray:
    t = np.arange(int(seconds * SAMPLE_RATE)) / SAMPLE_RATE
    return (amplitude * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


def silence(seconds: float) -> np.ndarray:
    return np.zeros(int(seconds * SAMPLE_RATE), dtype=np.float32)


class SplitWindowsTest(unittest.TestCase):
    def test_short_audio_is_one_window(self):
        self.assertEqual(_split_windows(tone(12)), [(0, 12 * SAMPLE_RATE)])

    def test_windows_cover_audio_without_gaps_and_stay_within_30s(self):
        audio = np.concatenate([tone(25), silence(1), tone(40), silence(2), tone(10)])
        windows = _split_windows(audio)
        self.assertEqual(windows[0][0], 0)
        self.assertEqual(windows[-1][1], len(audio))
        for (_, end), (start, _) in zip(windows, windows[1:], strict=False):
            self.assertEqual(end, start)
        for start, end in windows:
            self.assertLessEqual(end - start, 30 * SAMPLE_RATE)

    def test_cut_lands_in_silence(self):
        audio = np.concatenate([tone(25), silence(1), tone(20)])
        cut = _split_windows(audio)[0][1] / SAMPLE_RATE
        self.assertGreaterEqual(cut, 25)
        self.assertLessEqual(cut, 26)


class TrimSilenceTest(unittest.TestCase):
    def test_trims_trailing_and_leading_silence(self):
        audio = np.concatenate([silence(5), tone(3), silence(10)])
        start, end = _trim_silence(audio, 0.0, 18.0)
        self.assertAlmostEqual(start, 4.7, delta=0.15)
        self.assertAlmostEqual(end, 8.3, delta=0.15)

    def test_keeps_bounds_when_everything_is_silent(self):
        self.assertEqual(_trim_silence(silence(5), 1.0, 4.0), (1.0, 4.0))

    def test_never_extends_beyond_original_bounds(self):
        audio = tone(10)
        self.assertEqual(_trim_silence(audio, 2.0, 6.0), (2.0, 6.0))
        self.assertEqual(_trim_silence(audio, 0.92, 1.0), (0.92, 1.0))


class PruneBlobsTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.cache = Path(tmp.name) / "ov-cache"
        self.cache.mkdir()
        self.maps = Path(tmp.name) / "maps"
        self.maps.write_text("")

    def add(self, name: str, mtime: float) -> Path:
        path = self.cache / name
        path.write_bytes(b"x")
        os.utime(path, (mtime, mtime))
        return path

    def names(self) -> set[str]:
        return {p.name for p in self.cache.iterdir()}

    def test_keeps_mapped_and_fresh_blobs_and_kernel_files(self):
        mapped = self.add("1.blob", 100)
        self.add("2.blob", 300)
        self.add("3.blob", 100)
        self.add("4.cl_cache", 100)
        self.maps.write_text(f"7f00-7f01 r--p 00000000 08:00 12 {mapped}\n")
        _prune_blobs(self.cache, 200, self.maps)
        self.assertEqual(self.names(), {"1.blob", "2.blob", "4.cl_cache"})

    def test_keeps_everything_when_no_blob_is_in_use(self):
        self.add("1.blob", 100)
        _prune_blobs(self.cache, 200, self.maps)
        self.assertEqual(self.names(), {"1.blob"})

    def test_unreadable_maps_do_not_stop_startup(self):
        self.add("1.blob", 100)
        with self.assertLogs("ov_whisper.engine", "WARNING"):
            _prune_blobs(self.cache, 200, self.maps / "missing")
        self.assertEqual(self.names(), {"1.blob"})


class DeviceTest(unittest.TestCase):
    def test_device_selection_respects_index_boundaries(self):
        ov, genai = Mock(), Mock()
        ov.Core.return_value.available_devices = ["CPU", "GPU.0", "GPU.10"]
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(sys.modules, openvino=ov, openvino_genai=genai),
            patch("ov_whisper.engine._prune_blobs"),
        ):
            root = Path(tmp)
            for device in ("GPU", "GPU.0", "GPU.10"):
                self.assertEqual(Engine(root, device, root, "fixture").device, device)
            with self.assertLogs("ov_whisper.engine", "WARNING"):
                engine = Engine(root, "GPU.1", root, "fixture")
                self.assertEqual(engine.device, "CPU")
            genai.WhisperPipeline.assert_called_with(tmp, "CPU", CACHE_DIR=tmp)


class EngineTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.engine = Engine.__new__(Engine)
        self.engine._lock = PriorityLock()
        self.engine._pipe = Mock()

    async def test_empty_utterance_needs_no_inference(self):
        self.engine._pipe.generate.return_value = Mock(texts=["speech"], language="en")
        result = await self.engine.transcribe_short(silence(0), "tr")
        self.assertEqual(result, Result(text="", language="tr"))
        self.engine._pipe.generate.assert_not_called()

    async def test_empty_audio_has_no_detected_language(self):
        self.engine._pipe.generate.return_value = Mock(language="en")
        self.assertIsNone(await self.engine.detect_language(silence(0)))
        self.engine._pipe.generate.assert_not_called()

    async def test_short_cues_stay_inside_their_original_intervals(self):
        self.engine._pipe.generate.return_value = Mock(
            language="en",
            chunks=[
                Mock(start_ts=0.8, end_ts=0.92, text="one"),
                Mock(start_ts=0.92, end_ts=-1.0, text="two"),
            ],
        )
        result = await self.engine.transcribe_long(tone(1), None, "transcribe")
        self.assertEqual(result.text, "one two")
        self.assertEqual([(s.start, s.end) for s in result.segments], [(0.8, 0.92), (0.92, 1.0)])

    async def test_fallback_cue_length_is_bounded_by_the_window(self):
        self.engine._pipe.generate.return_value = Mock(
            language="en",
            chunks=[
                Mock(start_ts=0.5, end_ts=0.5, text="one"),
                Mock(start_ts=0.9, end_ts=0.9, text="two"),
                Mock(start_ts=1.0, end_ts=1.2, text="outside"),
            ],
        )
        result = await self.engine.transcribe_long(tone(1), None, "transcribe")
        self.assertEqual([(s.start, s.end) for s in result.segments], [(0.5, 0.7), (0.9, 1.0)])

    async def test_language_detection_uses_the_loudest_full_window(self):
        self.engine._pipe.generate.return_value = Mock(language="tr")
        for before, speech, after in ((30, 12, 0), (15, 30, 15), (37, 30, 11), (0, 4, 0)):
            with self.subTest(before=before, speech=speech, after=after):
                audio = silence(before + speech + after)
                audio[before * SAMPLE_RATE : (before + speech) * SAMPLE_RATE] = 0.25
                self.assertEqual(await self.engine.detect_language(audio), "tr")
                selected = self.engine._pipe.generate.call_args.args[0]
                self.assertEqual(len(selected), min(len(audio), 30 * SAMPLE_RATE))
                self.assertEqual(np.count_nonzero(selected), speech * SAMPLE_RATE)

    async def test_language_detection_stops_at_ten_minutes(self):
        self.engine._pipe.generate.return_value = Mock(language="tr")
        with patch("ov_whisper.engine.SAMPLE_RATE", 10):
            audio = np.zeros(6300, dtype=np.float32)
            audio[5700:6000] = 0.25
            audio[6000:] = 0.75
            await self.engine.detect_language(audio)
            np.testing.assert_array_equal(self.engine._pipe.generate.call_args.args[0], audio[5700:6000])

    async def test_cancelled_request_holds_lock_until_worker_finishes(self):
        worker = Future()
        worker.set_running_or_notify_cancel()
        loop = asyncio.get_running_loop()
        second = loop.create_future()
        second.set_result("ready")
        with patch.object(loop, "run_in_executor", side_effect=[asyncio.wrap_future(worker), second]) as submit:
            batch = asyncio.create_task(self.engine._run(False, self.engine._generate))
            await asyncio.sleep(0)
            submit.assert_called_once()
            batch.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await asyncio.wait_for(batch, timeout=1)

            voice = asyncio.create_task(self.engine._run(True, self.engine._generate))
            await asyncio.sleep(0)
            self.assertTrue(worker.running())
            self.assertEqual(submit.call_count, 1)
            worker.set_exception(RuntimeError("late worker failure"))
            self.assertEqual(await asyncio.wait_for(voice, timeout=1), "ready")

    async def test_failed_submission_releases_lock(self):
        loop = asyncio.get_running_loop()
        with patch.object(loop, "run_in_executor", side_effect=RuntimeError("submission failed")):
            with self.assertRaisesRegex(RuntimeError, "submission failed"):
                await self.engine._run(False, self.engine._generate)
        self.assertEqual(await asyncio.wait_for(self.engine._run(True, str, 1), timeout=1), "1")

    async def test_already_finished_worker_releases_lock_before_returning(self):
        loop = asyncio.get_running_loop()
        worker = loop.create_future()
        worker.set_result("ready")
        with patch.object(loop, "run_in_executor", return_value=worker):
            self.assertEqual(await self.engine._run(True, str, "ready"), "ready")
            self.assertFalse(self.engine._lock._busy)

    async def test_cancelling_before_executor_starts_skips_inference(self):
        loop = asyncio.get_running_loop()
        loop.set_default_executor(ThreadPoolExecutor(max_workers=1))
        release = threading.Event()
        occupied = loop.run_in_executor(None, release.wait, 3)
        generate = Mock()
        try:
            pending = asyncio.create_task(self.engine._run(False, generate))
            await asyncio.sleep(0)
            pending.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await asyncio.wait_for(pending, timeout=1)
        finally:
            release.set()
        self.assertTrue(await occupied)
        await asyncio.wait_for(self.engine._run(True, str, "next"), timeout=1)
        generate.assert_not_called()


class PriorityLockTest(unittest.IsolatedAsyncioTestCase):
    async def test_interactive_waiter_goes_before_batch_waiter(self):
        lock = PriorityLock()
        order: list[str] = []
        await lock.acquire(interactive=False)

        async def worker(name: str, interactive: bool):
            await lock.acquire(interactive)
            order.append(name)
            await lock.release()

        batch = asyncio.create_task(worker("batch", False))
        await asyncio.sleep(0)
        voice = asyncio.create_task(worker("voice", True))
        await asyncio.sleep(0)
        await lock.release()
        await asyncio.gather(batch, voice)
        self.assertEqual(order, ["voice", "batch"])

    async def test_cancelled_interactive_waiter_does_not_block_batch(self):
        lock = PriorityLock()
        await lock.acquire(interactive=False)
        voice = asyncio.create_task(lock.acquire(interactive=True))
        await asyncio.sleep(0)
        voice.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await voice
        await lock.release()
        await asyncio.wait_for(lock.acquire(interactive=False), timeout=1)
        await lock.release()


if __name__ == "__main__":
    unittest.main()
