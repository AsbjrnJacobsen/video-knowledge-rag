"""Tests for cache cleanup."""

import os
import time
import tempfile
import unittest
from pathlib import Path

from app.cache import clean_temp_cache


class FakeConfig:
    def __init__(self, tmpdir: Path, retention_days: int = 0):
        self.temp_path = tmpdir / "temp_media"
        self.temp_path.mkdir(exist_ok=True)
        self.failed_media_retention_days = retention_days


class TestCleanCache(unittest.TestCase):

    def test_clean_empty_dir(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = FakeConfig(Path(tmpdir))
            removed = clean_temp_cache(cfg)
            self.assertEqual(removed, 0)

    def test_clean_old_files(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = FakeConfig(Path(tmpdir), retention_days=0)
            old_file = cfg.temp_path / "old_video.mp3"
            old_file.write_bytes(b"fake audio data")
            # Backdate by 2 days
            old_time = time.time() - (2 * 86400 + 10)
            os.utime(old_file, (old_time, old_time))
            removed = clean_temp_cache(cfg)
            self.assertEqual(removed, 1)
            self.assertFalse(old_file.exists())

    def test_keep_recent_files(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = FakeConfig(Path(tmpdir), retention_days=7)
            recent_file = cfg.temp_path / "recent_video.mp3"
            recent_file.write_bytes(b"fake audio data")
            removed = clean_temp_cache(cfg)
            self.assertEqual(removed, 0)
            self.assertTrue(recent_file.exists())

    def test_does_not_touch_output_dir(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = FakeConfig(Path(tmpdir))
            output_dir = Path(tmpdir) / "output"
            output_dir.mkdir()
            important = output_dir / "notes.md"
            important.write_text("Important!", encoding="utf-8")
            clean_temp_cache(cfg)
            self.assertTrue(important.exists())


if __name__ == "__main__":
    unittest.main()
