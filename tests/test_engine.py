import asyncio
import unittest

import numpy as np

from ov_whisper.engine import SAMPLE_RATE, PriorityLock, _split_windows, _trim_silence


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
