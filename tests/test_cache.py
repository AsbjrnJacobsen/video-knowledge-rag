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
            old_file = cfg.temp_path / "abcdefghijk_audio.mp3"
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
            recent_file = cfg.temp_path / "abcdefghijk_audio.mp3"
            recent_file.write_bytes(b"fake audio data")
            removed = clean_temp_cache(cfg)
            self.assertEqual(removed, 0)
            self.assertTrue(recent_file.exists())

    def test_only_its_own_downloads_are_deleted(self):
        """temp_dir can point at a folder that holds other files. Their age is no reason to delete them."""
        own = ["abcdefghijk_audio.mp3", "a-c_efghijk_video.mp4", "abcdefghijk_video.f137.mp4.part"]
        others = ["notes.txt", "vke.sqlite", "summer_video.mp4", "my_audio.mp3", "abcdefghijk.mp3",
                  "abcdefghijk_audio.txt", "abcdefghijk_video.sqlite"]
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = FakeConfig(Path(tmpdir))
            for name in own + others:
                path = cfg.temp_path / name
                path.write_bytes(b"x")
                os.utime(path, (1, 1))
            self.assertEqual(clean_temp_cache(cfg), len(own))
            self.assertEqual(sorted(p.name for p in cfg.temp_path.iterdir()), sorted(others))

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
