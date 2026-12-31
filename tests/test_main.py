import argparse
import asyncio
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, call, patch

from huggingface_hub.errors import LocalEntryNotFoundError

from ov_whisper.__main__ import _main, _resolve_model


class ResolveModelTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.data_dir = Path(tmp.name)
        self.model = "OpenVINO/fixture"
        self.revision = "a" * 40
        self.cache = str(self.data_dir / "models")

    @patch("huggingface_hub.snapshot_download")
    def test_local_directory_needs_no_download(self, download):
        self.assertEqual(_resolve_model(str(self.data_dir), None, self.data_dir), self.data_dir)
        download.assert_not_called()

    @patch("huggingface_hub.snapshot_download")
    def test_cached_revision_stays_offline(self, download):
        snapshot = self.data_dir / "snapshot"
        download.return_value = str(snapshot)
        self.assertEqual(_resolve_model(self.model, self.revision, self.data_dir), snapshot)
        download.assert_called_once_with(
            self.model, revision=self.revision, cache_dir=self.cache, local_files_only=True
        )

    @patch("huggingface_hub.snapshot_download")
    def test_cache_miss_fetches_the_same_revision(self, download):
        snapshot = self.data_dir / "snapshot"
        download.side_effect = [LocalEntryNotFoundError("not cached"), str(snapshot)]
        self.assertEqual(_resolve_model(self.model, self.revision, self.data_dir), snapshot)
        self.assertEqual(
            download.call_args_list,
            [
                call(self.model, revision=self.revision, cache_dir=self.cache, local_files_only=True),
                call(self.model, revision=self.revision, cache_dir=self.cache),
            ],
        )

    @patch("huggingface_hub.snapshot_download")
    def test_cache_error_does_not_trigger_download(self, download):
        download.side_effect = PermissionError("cache unreadable")
        with self.assertRaisesRegex(PermissionError, "cache unreadable"):
            _resolve_model(self.model, self.revision, self.data_dir)
        download.assert_called_once_with(
            self.model, revision=self.revision, cache_dir=self.cache, local_files_only=True
        )


class StartupTest(unittest.IsolatedAsyncioTestCase):
    async def test_http_runner_is_cleaned_up_on_partial_startup(self):
        args = argparse.Namespace(
            model="fixture",
            model_revision=None,
            data_dir=Path("."),
            device="CPU",
            http_host="test",
            http_port=0,
            wyoming_uri="fixture",
            language=None,
        )
        with (
            patch("ov_whisper.__main__._resolve_model"),
            patch("ov_whisper.__main__.Engine"),
            patch("ov_whisper.__main__.web.AppRunner") as runner,
            patch("ov_whisper.__main__.web.TCPSite") as site,
            patch("ov_whisper.__main__.AsyncServer.from_uri", side_effect=ValueError("configuration")),
        ):
            for failure, error in (("setup", OSError), ("start", asyncio.CancelledError), ("wyoming", ValueError)):
                with self.subTest(failure=failure):
                    runner.return_value.setup = AsyncMock(side_effect=error if failure == "setup" else None)
                    runner.return_value.cleanup = AsyncMock()
                    site.return_value.start = AsyncMock(side_effect=error if failure == "start" else None)
                    with self.assertRaises(error):
                        await _main(args)
                    runner.return_value.cleanup.assert_awaited_once()


if __name__ == "__main__":
    unittest.main()
