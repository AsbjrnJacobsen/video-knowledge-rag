"""Tests for category system and search pagination."""

import tempfile
import unittest
from pathlib import Path

from app.categories import (
    CategoryDef,
    load_categories,
    resolve_category,
    category_output_dir,
    set_video_category,
    get_video_category,
    list_categories_summary,
)
from app.db import init_db, transaction
from app.utils import utc_now


# ---------------------------------------------------------------------------
# Shared fixture
# ---------------------------------------------------------------------------

def _sample_categories() -> list[CategoryDef]:
    return load_categories([
        {
            "name": "Dubia Roaches",
            "keywords": ["dubia", "dubia roach", "blaptica dubia"],
            "aliases": ["feeder roach", "blaptica"],
            "title_patterns": ["dubia", "blaptica"],
        },
        {
            "name": "Locusts",
            "keywords": ["locust", "locusts", "grasshopper", "locust farming"],
            "aliases": ["desert locust"],
            "title_patterns": ["locust", "grasshopper"],
        },
    ])


def _insert_video(conn, video_id, title, category=None, status="DISCOVERED"):
    now = utc_now()
    with transaction(conn):
        conn.execute("""
            INSERT OR IGNORE INTO videos
                (video_id, source_type, url, title, category, status, created_at, updated_at)
            VALUES (?, 'youtube', ?, ?, ?, ?, ?, ?)
        """, (video_id, f"https://youtube.com/watch?v={video_id}",
               title, category, status, now, now))
        conn.execute("""
            INSERT OR IGNORE INTO jobs (video_id, status, priority, attempts, created_at, updated_at)
            VALUES (?, ?, 50, 0, ?, ?)
        """, (video_id, status, now, now))


# ---------------------------------------------------------------------------
# load_categories
# ---------------------------------------------------------------------------

class TestLoadCategories(unittest.TestCase):

    def test_loads_name_and_keywords(self):
        cats = _sample_categories()
        self.assertEqual(len(cats), 2)
        names = [c.name for c in cats]
        self.assertIn("Dubia Roaches", names)
        self.assertIn("Locusts", names)

    def test_keywords_lowercased(self):
        cats = load_categories([{"name": "Test", "keywords": ["DUBIA", "Roach"]}])
        self.assertIn("dubia", cats[0].keywords)
        self.assertIn("roach", cats[0].keywords)

    def test_empty_list_returns_empty(self):
        self.assertEqual(load_categories([]), [])

    def test_missing_name_skipped(self):
        cats = load_categories([{"keywords": ["dubia"]}])
        self.assertEqual(cats, [])

    def test_safe_name_has_no_special_chars(self):
        cats = load_categories([{"name": "Dubia/Roaches: A Guide"}])
        self.assertNotIn("/", cats[0].safe_name)
        self.assertNotIn(":", cats[0].safe_name)


# ---------------------------------------------------------------------------
# resolve_category
# ---------------------------------------------------------------------------

class TestResolveCategory(unittest.TestCase):

    def setUp(self):
        self.cats = _sample_categories()

    def test_keyword_exact_match_dubia(self):
        cat = resolve_category("dubia", "", self.cats)
        self.assertEqual(cat, "Dubia Roaches")

    def test_keyword_exact_match_locust(self):
        cat = resolve_category("locust", "", self.cats)
        self.assertEqual(cat, "Locusts")

    def test_keyword_exact_match_grasshopper(self):
        cat = resolve_category("grasshopper", "", self.cats)
        self.assertEqual(cat, "Locusts")

    def test_keyword_alias_match(self):
        cat = resolve_category("feeder roach", "", self.cats)
        self.assertEqual(cat, "Dubia Roaches")

    def test_keyword_alias_desert_locust(self):
        cat = resolve_category("desert locust", "", self.cats)
        self.assertEqual(cat, "Locusts")

    def test_keyword_substring_match(self):
        # "dubia roaches" contains "dubia" keyword
        cat = resolve_category("dubia roaches", "", self.cats)
        self.assertEqual(cat, "Dubia Roaches")

    def test_title_pattern_fallback_dubia(self):
        # Keyword doesn't match but title does
        cat = resolve_category("feeder insects", "Blaptica dubia colony setup", self.cats)
        self.assertEqual(cat, "Dubia Roaches")

    def test_title_pattern_fallback_locust(self):
        cat = resolve_category("farming insects", "Desert locust control guide", self.cats)
        self.assertEqual(cat, "Locusts")

    def test_no_match_returns_none(self):
        cat = resolve_category("cooking recipes", "Best pasta dishes", self.cats)
        self.assertIsNone(cat)

    def test_empty_categories_returns_none(self):
        cat = resolve_category("dubia", "Dubia roach guide", [])
        self.assertIsNone(cat)

    def test_different_categories_dont_cross(self):
        # "locust" keyword should not match "Dubia Roaches"
        cat = resolve_category("locust farming", "", self.cats)
        self.assertEqual(cat, "Locusts")
        self.assertNotEqual(cat, "Dubia Roaches")


# ---------------------------------------------------------------------------
# category_output_dir
# ---------------------------------------------------------------------------

class TestCategoryOutputDir(unittest.TestCase):

    def test_with_category(self):
        base = Path("/output")
        path = category_output_dir(base, "Dubia Roaches", "abc123", "Dubia care guide")
        self.assertEqual(path.parts[-3], "output")
        self.assertIn("Dubia Roaches", str(path))
        self.assertIn("abc123", str(path))

    def test_without_category_uses_uncategorized(self):
        base = Path("/output")
        path = category_output_dir(base, None, "abc123", "Some video")
        self.assertIn("uncategorized", str(path))

    def test_category_name_is_safe(self):
        base = Path("/output")
        path = category_output_dir(base, "Dubia/Roaches: *guide*", "abc123", "title")
        # Should not contain raw special chars
        for char in ['/', '*', ':']:
            self.assertNotIn(char, path.parts[-2])

    def test_different_categories_different_dirs(self):
        base = Path("/output")
        p1 = category_output_dir(base, "Dubia Roaches", "v001", "title")
        p2 = category_output_dir(base, "Locusts", "v001", "title")
        self.assertNotEqual(p1, p2)
        self.assertNotEqual(p1.parent, p2.parent)

    def test_same_category_same_dir_prefix(self):
        base = Path("/output")
        p1 = category_output_dir(base, "Dubia Roaches", "v001", "Video 1")
        p2 = category_output_dir(base, "Dubia Roaches", "v002", "Video 2")
        self.assertEqual(p1.parent, p2.parent)


# ---------------------------------------------------------------------------
# DB helpers
# ---------------------------------------------------------------------------

class TestCategoryDB(unittest.TestCase):

    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        db_path = Path(self._tmpdir.name) / "test.sqlite"
        self.conn, _ = init_db(db_path)

    def tearDown(self):
        self.conn.close()
        self._tmpdir.cleanup()

    def test_set_and_get_category(self):
        _insert_video(self.conn, "v001", "Dubia guide")
        set_video_category(self.conn, "v001", "Dubia Roaches")
        cat = get_video_category(self.conn, "v001")
        self.assertEqual(cat, "Dubia Roaches")

    def test_set_category_to_none(self):
        _insert_video(self.conn, "v001", "Dubia guide", category="Dubia Roaches")
        set_video_category(self.conn, "v001", None)
        cat = get_video_category(self.conn, "v001")
        self.assertIsNone(cat)

    def test_get_category_nonexistent(self):
        cat = get_video_category(self.conn, "does_not_exist")
        self.assertIsNone(cat)

    def test_list_categories_summary(self):
        _insert_video(self.conn, "v001", "Dubia 1", category="Dubia Roaches", status="DISCOVERED")
        _insert_video(self.conn, "v002", "Dubia 2", category="Dubia Roaches", status="QUEUED")
        _insert_video(self.conn, "v003", "Locust 1", category="Locusts", status="DISCOVERED")
        _insert_video(self.conn, "v004", "No category", category=None, status="DISCOVERED")

        rows = list_categories_summary(self.conn)
        cat_names = {r["category"] for r in rows}
        self.assertIn("Dubia Roaches", cat_names)
        self.assertIn("Locusts", cat_names)
        self.assertIn("uncategorized", cat_names)

    def test_category_counts_correct(self):
        _insert_video(self.conn, "v001", "A", category="Dubia Roaches", status="DONE_HIGH_CONFIDENCE")
        _insert_video(self.conn, "v002", "B", category="Dubia Roaches", status="DONE_HIGH_CONFIDENCE")
        _insert_video(self.conn, "v003", "C", category="Dubia Roaches", status="QUEUED")

        rows = list_categories_summary(self.conn)
        dubia_rows = [r for r in rows if r["category"] == "Dubia Roaches"]
        total = sum(r["cnt"] for r in dubia_rows)
        self.assertEqual(total, 3)
        done = sum(r["cnt"] for r in dubia_rows if r["status"] == "DONE_HIGH_CONFIDENCE")
        self.assertEqual(done, 2)


# ---------------------------------------------------------------------------
# Migration: category column added to existing DB
# ---------------------------------------------------------------------------

class TestMigration(unittest.TestCase):

    def test_category_column_exists_after_init(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "test.sqlite"
            conn, _ = init_db(db_path)
            cols = [r[1] for r in conn.execute("PRAGMA table_info(videos)").fetchall()]
            self.assertIn("category", cols)
            conn.close()


# ---------------------------------------------------------------------------
# Paginated search deduplication (unit test — no yt-dlp needed)
# ---------------------------------------------------------------------------

class TestSearchPagination(unittest.TestCase):

    def test_page_modifiers_list_grows(self):
        """Verify the paginated logic produces unique variant queries."""
        from app.discovery import _search_paginated
        from unittest.mock import patch

        call_log = []

        def fake_search(keyword, limit):
            call_log.append(keyword)
            # Return fake results with unique IDs per call
            return [
                {"id": f"{keyword[:8]}_{i}", "title": f"Video {i} about {keyword}"}
                for i in range(min(5, limit))
            ]

        with patch("app.discovery._search_youtube", side_effect=fake_search):
            results = _search_paginated("dubia roach", total_limit=30, page_size=5)

        # Should have made multiple calls
        self.assertGreater(len(call_log), 1)
        # First call uses plain keyword
        self.assertEqual(call_log[0], "dubia roach")
        # Subsequent calls append modifiers
        for call in call_log[1:]:
            self.assertTrue(call.startswith("dubia roach "))

    def test_pagination_deduplicates(self):
        """Same video_id returned by multiple pages appears only once."""
        from app.discovery import _search_paginated
        from unittest.mock import patch

        # All pages return the same 3 videos — should deduplicate
        def fake_search(keyword, limit):
            return [
                {"id": "v001", "title": "Video 1"},
                {"id": "v002", "title": "Video 2"},
                {"id": "v003", "title": "Video 3"},
            ]

        with patch("app.discovery._search_youtube", side_effect=fake_search):
            results = _search_paginated("dubia", total_limit=50, page_size=3)

        ids = [r["id"] for r in results]
        self.assertEqual(len(ids), len(set(ids)))  # no duplicates
        self.assertEqual(len(ids), 3)

    def test_pagination_stops_at_total_limit(self):
        """Never returns more than total_limit results."""
        from app.discovery import _search_paginated
        from unittest.mock import patch

        call_count = [0]

        def fake_search(keyword, limit):
            call_count[0] += 1
            return [{"id": f"vid_{call_count[0]}_{i}", "title": f"V"} for i in range(5)]

        with patch("app.discovery._search_youtube", side_effect=fake_search):
            results = _search_paginated("dubia", total_limit=12, page_size=5)

        self.assertLessEqual(len(results), 12)

    def test_single_page_no_pagination(self):
        """When limit <= page_size, only one yt-dlp call is made."""
        from app.discovery import _search_paginated
        from unittest.mock import patch

        call_log = []

        def fake_search(keyword, limit):
            call_log.append(keyword)
            return [{"id": f"v{i}", "title": f"V"} for i in range(limit)]

        with patch("app.discovery._search_youtube", side_effect=fake_search):
            results = _search_paginated("dubia", total_limit=10, page_size=25)

        self.assertEqual(len(call_log), 1)


if __name__ == "__main__":
    unittest.main()
