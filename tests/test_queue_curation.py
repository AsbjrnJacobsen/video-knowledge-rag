"""Tests for queue curation functions."""

import tempfile
import unittest
from pathlib import Path

from app.db import init_db, transaction
from app.utils import utc_now
from app.queue_manager import (
    list_queue,
    remove_video,
    remove_by_keyword,
    purge_status,
    reset_database,
    get_queue_summary,
    enqueue_discovered,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _insert_video(conn, video_id, title, channel="TestChannel", status="DISCOVERED", keyword=None):
    now = utc_now()
    with transaction(conn):
        conn.execute("""
            INSERT OR IGNORE INTO videos
                (video_id, source_type, url, title, channel, status, created_at, updated_at)
            VALUES (?, 'youtube', ?, ?, ?, ?, ?, ?)
        """, (video_id, f"https://youtube.com/watch?v={video_id}", title, channel, status, now, now))
        conn.execute("""
            INSERT OR IGNORE INTO jobs (video_id, status, priority, attempts, created_at, updated_at)
            VALUES (?, ?, 50, 0, ?, ?)
        """, (video_id, status, now, now))
        if keyword:
            conn.execute("""
                INSERT OR IGNORE INTO video_keywords (video_id, keyword, discovered_at)
                VALUES (?, ?, ?)
            """, (video_id, keyword, now))


class TestBase(unittest.TestCase):
    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        db_path = Path(self._tmpdir.name) / "test.sqlite"
        self.conn, _ = init_db(db_path)

    def tearDown(self):
        self.conn.close()
        self._tmpdir.cleanup()

    def _job_status(self, video_id):
        row = self.conn.execute(
            "SELECT status FROM jobs WHERE video_id=?", (video_id,)
        ).fetchone()
        return row["status"] if row else None

    def _video_exists(self, video_id):
        return self.conn.execute(
            "SELECT 1 FROM videos WHERE video_id=?", (video_id,)
        ).fetchone() is not None


# ---------------------------------------------------------------------------
# list_queue tests
# ---------------------------------------------------------------------------

class TestListQueue(TestBase):

    def test_list_discovered_by_default(self):
        _insert_video(self.conn, "v001", "Dubia roach guide", status="DISCOVERED")
        _insert_video(self.conn, "v002", "Dubai travel vlog", status="QUEUED")
        _insert_video(self.conn, "v003", "Already done", status="DONE_HIGH_CONFIDENCE")

        rows = list_queue(self.conn, statuses=["DISCOVERED"])
        ids = [r["video_id"] for r in rows]
        self.assertIn("v001", ids)
        self.assertNotIn("v002", ids)
        self.assertNotIn("v003", ids)

    def test_list_multiple_statuses(self):
        _insert_video(self.conn, "v001", "A", status="DISCOVERED")
        _insert_video(self.conn, "v002", "B", status="QUEUED")
        _insert_video(self.conn, "v003", "C", status="FAILED")

        rows = list_queue(self.conn, statuses=["DISCOVERED", "QUEUED"])
        ids = [r["video_id"] for r in rows]
        self.assertIn("v001", ids)
        self.assertIn("v002", ids)
        self.assertNotIn("v003", ids)

    def test_list_filter_by_keyword(self):
        _insert_video(self.conn, "v001", "Dubia roach", keyword="dubia")
        _insert_video(self.conn, "v002", "Dubai travel", keyword="dubai")

        rows = list_queue(self.conn, statuses=["DISCOVERED"], keyword="dubia")
        ids = [r["video_id"] for r in rows]
        self.assertIn("v001", ids)
        self.assertNotIn("v002", ids)

    def test_list_empty_returns_empty(self):
        rows = list_queue(self.conn)
        self.assertEqual(rows, [])

    def test_list_pagination(self):
        for i in range(10):
            _insert_video(self.conn, f"v{i:03d}", f"Video {i}", status="DISCOVERED")

        page1 = list_queue(self.conn, statuses=["DISCOVERED"], limit=5, offset=0)
        page2 = list_queue(self.conn, statuses=["DISCOVERED"], limit=5, offset=5)
        self.assertEqual(len(page1), 5)
        self.assertEqual(len(page2), 5)
        ids1 = {r["video_id"] for r in page1}
        ids2 = {r["video_id"] for r in page2}
        self.assertEqual(len(ids1 & ids2), 0)  # no overlap


# ---------------------------------------------------------------------------
# remove_video tests
# ---------------------------------------------------------------------------

class TestRemoveVideo(TestBase):

    def test_remove_discovered_video(self):
        _insert_video(self.conn, "v001", "Dubia roach guide", status="DISCOVERED")
        result = remove_video(self.conn, "v001")
        self.assertTrue(result)
        self.assertFalse(self._video_exists("v001"))
        self.assertIsNone(self._job_status("v001"))

    def test_remove_queued_video(self):
        _insert_video(self.conn, "v001", "Test", status="QUEUED")
        result = remove_video(self.conn, "v001")
        self.assertTrue(result)
        self.assertFalse(self._video_exists("v001"))

    def test_remove_nonexistent_returns_false(self):
        result = remove_video(self.conn, "does_not_exist")
        self.assertFalse(result)

    def test_done_video_protected_by_default(self):
        _insert_video(self.conn, "v001", "Done video", status="DONE_HIGH_CONFIDENCE")
        result = remove_video(self.conn, "v001", only_if_not_done=True)
        self.assertFalse(result)
        # Still exists
        self.assertTrue(self._video_exists("v001"))

    def test_done_video_removable_with_flag(self):
        _insert_video(self.conn, "v001", "Done video", status="DONE_HIGH_CONFIDENCE")
        result = remove_video(self.conn, "v001", only_if_not_done=False)
        self.assertTrue(result)
        self.assertFalse(self._video_exists("v001"))

    def test_remove_cleans_keywords(self):
        _insert_video(self.conn, "v001", "Test", keyword="dubia")
        remove_video(self.conn, "v001")
        kw_count = self.conn.execute(
            "SELECT COUNT(*) FROM video_keywords WHERE video_id='v001'"
        ).fetchone()[0]
        self.assertEqual(kw_count, 0)

    def test_remove_cleans_artifacts(self):
        _insert_video(self.conn, "v001", "Test")
        # Insert a fake artifact
        with transaction(self.conn):
            self.conn.execute(
                "INSERT INTO artifacts (video_id, artifact_type, path, created_at) VALUES (?,?,?,?)",
                ("v001", "metadata", "/fake/path.json", utc_now())
            )
        remove_video(self.conn, "v001")
        art_count = self.conn.execute(
            "SELECT COUNT(*) FROM artifacts WHERE video_id='v001'"
        ).fetchone()[0]
        self.assertEqual(art_count, 0)


# ---------------------------------------------------------------------------
# remove_by_keyword tests
# ---------------------------------------------------------------------------

class TestRemoveByKeyword(TestBase):

    def test_removes_all_keyword_videos(self):
        _insert_video(self.conn, "v001", "Dubia guide 1", keyword="dubia")
        _insert_video(self.conn, "v002", "Dubia guide 2", keyword="dubia")
        _insert_video(self.conn, "v003", "Unrelated", keyword="other")

        removed, skipped = remove_by_keyword(self.conn, "dubia")
        self.assertEqual(removed, 2)
        self.assertEqual(skipped, 0)
        self.assertFalse(self._video_exists("v001"))
        self.assertFalse(self._video_exists("v002"))
        self.assertTrue(self._video_exists("v003"))  # untouched

    def test_skip_done_by_default(self):
        _insert_video(self.conn, "v001", "Done dubia", keyword="dubia", status="DONE_HIGH_CONFIDENCE")
        _insert_video(self.conn, "v002", "Queued dubia", keyword="dubia", status="QUEUED")

        removed, skipped = remove_by_keyword(self.conn, "dubia", only_if_not_done=True)
        self.assertEqual(removed, 1)
        self.assertEqual(skipped, 1)
        self.assertTrue(self._video_exists("v001"))   # protected
        self.assertFalse(self._video_exists("v002"))  # removed

    def test_include_done_removes_everything(self):
        _insert_video(self.conn, "v001", "Done dubia", keyword="dubia", status="DONE_HIGH_CONFIDENCE")
        _insert_video(self.conn, "v002", "Queued dubia", keyword="dubia")

        removed, skipped = remove_by_keyword(self.conn, "dubia", only_if_not_done=False)
        self.assertEqual(removed, 2)
        self.assertEqual(skipped, 0)

    def test_missing_keyword_returns_zero(self):
        removed, skipped = remove_by_keyword(self.conn, "nonexistent_keyword_xyz")
        self.assertEqual(removed, 0)
        self.assertEqual(skipped, 0)


# ---------------------------------------------------------------------------
# purge_status tests
# ---------------------------------------------------------------------------

class TestPurgeStatus(TestBase):

    def test_purge_discovered(self):
        _insert_video(self.conn, "v001", "A", status="DISCOVERED")
        _insert_video(self.conn, "v002", "B", status="DISCOVERED")
        _insert_video(self.conn, "v003", "C", status="QUEUED")

        count = purge_status(self.conn, "DISCOVERED")
        self.assertEqual(count, 2)
        self.assertFalse(self._video_exists("v001"))
        self.assertFalse(self._video_exists("v002"))
        self.assertTrue(self._video_exists("v003"))  # untouched

    def test_purge_dry_run_does_not_delete(self):
        _insert_video(self.conn, "v001", "Test", status="FAILED")
        count = purge_status(self.conn, "FAILED", dry_run=True)
        self.assertEqual(count, 1)
        self.assertTrue(self._video_exists("v001"))  # still exists

    def test_purge_empty_status_returns_zero(self):
        count = purge_status(self.conn, "FAILED")
        self.assertEqual(count, 0)

    def test_purge_failed(self):
        for i in range(5):
            _insert_video(self.conn, f"f{i}", f"Failed {i}", status="FAILED")
        _insert_video(self.conn, "k001", "Keep me", status="QUEUED")

        count = purge_status(self.conn, "FAILED")
        self.assertEqual(count, 5)
        self.assertTrue(self._video_exists("k001"))


# ---------------------------------------------------------------------------
# reset_database tests
# ---------------------------------------------------------------------------

class TestResetDatabase(TestBase):

    def test_reset_wipes_all_tables(self):
        for i in range(3):
            _insert_video(self.conn, f"v{i}", f"Video {i}", keyword="test")

        reset_database(self.conn)

        v_count = self.conn.execute("SELECT COUNT(*) FROM videos").fetchone()[0]
        j_count = self.conn.execute("SELECT COUNT(*) FROM jobs").fetchone()[0]
        kw_count = self.conn.execute("SELECT COUNT(*) FROM video_keywords").fetchone()[0]
        self.assertEqual(v_count, 0)
        self.assertEqual(j_count, 0)
        self.assertEqual(kw_count, 0)

    def test_reset_schema_intact(self):
        """After reset, the schema still exists and inserts work."""
        _insert_video(self.conn, "before", "Before reset")
        reset_database(self.conn)
        # Can still insert after reset
        _insert_video(self.conn, "after", "After reset")
        self.assertTrue(self._video_exists("after"))

    def test_get_queue_summary_after_reset(self):
        _insert_video(self.conn, "v001", "Test", status="QUEUED")
        reset_database(self.conn)
        summary = get_queue_summary(self.conn)
        self.assertEqual(summary, {})


# ---------------------------------------------------------------------------
# Specific scenario: Dubai results queued before relevance filter was added
# ---------------------------------------------------------------------------

class TestDubaiCleanup(TestBase):
    """
    Simulates a typical clean-up: Dubai results already in DB
    that need to be cleaned up after the relevance filter was added.
    """

    def setUp(self):
        super().setUp()
        # Simulate what was in the DB before relevance filter:
        _insert_video(self.conn, "dubai_abc", "Dubai luxury weekend, three hotels compared",
                      channel="TravelVlogs", keyword="dubia", status="DISCOVERED")
        _insert_video(self.conn, "dubai_def", "Dubai airport tour — terminal walk",
                      channel="AirportTours", keyword="dubia", status="QUEUED")
        _insert_video(self.conn, "dubia_001", "Dubia roach breeding guide",
                      channel="RoachFarm", keyword="dubia", status="DISCOVERED")
        _insert_video(self.conn, "dubia_002", "Blaptica dubia care and feeding",
                      channel="FeedersPlus", keyword="dubia", status="QUEUED")

    def test_remove_keyword_removes_bad_results(self):
        """remove-keyword dubia removes all 4 (user can re-search with filter)."""
        removed, skipped = remove_by_keyword(self.conn, "dubia")
        self.assertEqual(removed, 4)
        for vid in ["dubai_abc", "dubai_def", "dubia_001", "dubia_002"]:
            self.assertFalse(self._video_exists(vid))

    def test_remove_individual_dubai_results(self):
        """User manually removes specific bad videos."""
        remove_video(self.conn, "dubai_abc")
        remove_video(self.conn, "dubai_def")

        self.assertFalse(self._video_exists("dubai_abc"))
        self.assertFalse(self._video_exists("dubai_def"))
        # Good results untouched
        self.assertTrue(self._video_exists("dubia_001"))
        self.assertTrue(self._video_exists("dubia_002"))

    def test_purge_discovered_keeps_queued(self):
        """Purge only DISCOVERED, keep QUEUED intact."""
        count = purge_status(self.conn, "DISCOVERED")
        self.assertEqual(count, 2)
        self.assertFalse(self._video_exists("dubai_abc"))
        self.assertFalse(self._video_exists("dubia_001"))
        # QUEUED ones still there
        self.assertTrue(self._video_exists("dubai_def"))
        self.assertTrue(self._video_exists("dubia_002"))

    def test_list_queue_shows_all_pending(self):
        """list-queue shows all 4 mixed results before cleanup."""
        rows = list_queue(
            self.conn,
            statuses=["DISCOVERED", "QUEUED"],
            keyword="dubia",
        )
        self.assertEqual(len(rows), 4)
        titles = [r["title"] for r in rows]
        self.assertTrue(any("Dubai" in t for t in titles))
        self.assertTrue(any("Dubia" in t or "Blaptica" in t for t in titles))


if __name__ == "__main__":
    unittest.main()
