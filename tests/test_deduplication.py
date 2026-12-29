"""Tests for video deduplication logic."""

import sqlite3
import tempfile
import unittest
from pathlib import Path

from app.db import init_db
from app.discovery import _upsert_video, _record_keyword
from app.queue_manager import enqueue_discovered


class FakeConfig:
    max_videos_per_keyword = 25


def make_item(video_id, title="Test Video"):
    return {
        "id": video_id,
        "title": title,
        "channel": "Test Channel",
        "duration": 300,
        "upload_date": "20240101",
        "description": "A test video",
        "url": f"https://www.youtube.com/watch?v={video_id}",
    }


class TestDeduplication(unittest.TestCase):

    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        db_path = Path(self._tmpdir.name) / "test.sqlite"
        self.conn, _ = init_db(db_path)

    def tearDown(self):
        self.conn.close()
        self._tmpdir.cleanup()

    def test_upsert_new_video(self):
        added = _upsert_video(self.conn, make_item("abc123"), FakeConfig())
        self.assertTrue(added)

    def test_upsert_duplicate(self):
        _upsert_video(self.conn, make_item("abc123"), FakeConfig())
        added = _upsert_video(self.conn, make_item("abc123"), FakeConfig())
        self.assertFalse(added)

    def test_only_one_row_after_duplicates(self):
        for _ in range(5):
            _upsert_video(self.conn, make_item("same_id"), FakeConfig())
        count = self.conn.execute("SELECT COUNT(*) FROM videos").fetchone()[0]
        self.assertEqual(count, 1)

    def test_different_videos_both_inserted(self):
        _upsert_video(self.conn, make_item("vid001"), FakeConfig())
        _upsert_video(self.conn, make_item("vid002"), FakeConfig())
        count = self.conn.execute("SELECT COUNT(*) FROM videos").fetchone()[0]
        self.assertEqual(count, 2)

    def test_keyword_association(self):
        _upsert_video(self.conn, make_item("vid001"), FakeConfig())
        _record_keyword(self.conn, "vid001", "python")
        _record_keyword(self.conn, "vid001", "tutorial")
        rows = self.conn.execute(
            "SELECT keyword FROM video_keywords WHERE video_id='vid001' ORDER BY keyword"
        ).fetchall()
        keywords = [r[0] for r in rows]
        self.assertIn("python", keywords)
        self.assertIn("tutorial", keywords)

    def test_keyword_dedup(self):
        _upsert_video(self.conn, make_item("vid001"), FakeConfig())
        _record_keyword(self.conn, "vid001", "python")
        _record_keyword(self.conn, "vid001", "python")
        count = self.conn.execute(
            "SELECT COUNT(*) FROM video_keywords WHERE video_id='vid001' AND keyword='python'"
        ).fetchone()[0]
        self.assertEqual(count, 1)

    def test_same_video_multiple_keywords(self):
        item = make_item("shared_vid")
        _upsert_video(self.conn, item, FakeConfig())
        _record_keyword(self.conn, "shared_vid", "python")
        _upsert_video(self.conn, item, FakeConfig())
        _record_keyword(self.conn, "shared_vid", "decorators")
        video_count = self.conn.execute("SELECT COUNT(*) FROM videos").fetchone()[0]
        keyword_count = self.conn.execute(
            "SELECT COUNT(*) FROM video_keywords WHERE video_id='shared_vid'"
        ).fetchone()[0]
        self.assertEqual(video_count, 1)
        self.assertEqual(keyword_count, 2)

    def test_job_created_with_video(self):
        _upsert_video(self.conn, make_item("vid001"), FakeConfig())
        job = self.conn.execute("SELECT * FROM jobs WHERE video_id='vid001'").fetchone()
        self.assertIsNotNone(job)
        self.assertEqual(job["status"], "DISCOVERED")

    def test_enqueue_moves_to_queued(self):
        _upsert_video(self.conn, make_item("vid001"), FakeConfig())
        count = enqueue_discovered(self.conn, limit=10)
        self.assertEqual(count, 1)
        job = self.conn.execute("SELECT status FROM jobs WHERE video_id='vid001'").fetchone()
        self.assertEqual(job["status"], "QUEUED")

    def test_enqueue_idempotent(self):
        _upsert_video(self.conn, make_item("vid001"), FakeConfig())
        enqueue_discovered(self.conn, limit=10)
        count2 = enqueue_discovered(self.conn, limit=10)
        self.assertEqual(count2, 0)


if __name__ == "__main__":
    unittest.main()
