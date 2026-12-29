"""Tests for the search limit in app/discovery.py. YouTube is replaced with fixed results."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app.config import Config
from app.db import init_db
from app.discovery import discover_videos


class TestSearchLimit(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.conn, _ = init_db(Path(self._tmp.name) / "test.sqlite")
        self.cfg = Config(categories=[{"name": "Mealworms", "keywords": ["mealworm"],
                                       "search_variants": ["mealworm farm", "mealworm bin"]}])

    def tearDown(self):
        self.conn.close()
        self._tmp.cleanup()

    def _search(self, limit, results):
        """results: {query: [video ids]}. Returns (new videos, queries that were run)."""
        queries = []

        def search(query, *_):
            queries.append(query)
            return [{"id": vid, "title": "Mealworm bin", "url": "https://example.com"} for vid in results[query]]
        with patch("app.discovery._search_paginated", search), patch("app.discovery._search_with_sort", search):
            return discover_videos(self.conn, self.cfg, "mealworm", limit), queries

    def test_limit_covers_all_variants_together(self):
        results = {"mealworm": ["a"], "mealworm farm": ["b", "c", "d"], "mealworm bin": ["e"]}
        self.assertEqual(self._search(3, results), (3, ["mealworm", "mealworm farm"]))
        self.assertEqual(self.conn.execute("SELECT COUNT(*) FROM videos").fetchone()[0], 3)

    def test_known_videos_do_not_use_up_the_limit(self):
        self._search(1, {"mealworm": ["a"]})
        results = {"mealworm": ["a"], "mealworm farm": ["b"], "mealworm bin": ["c"]}
        self.assertEqual(self._search(1, results), (1, ["mealworm", "mealworm farm"]))


if __name__ == "__main__":
    unittest.main()
