"""Tests for the web UI's search page and chat log."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from app.config import Config
from app.db import init_db, transaction
from app.server import VKEHandler, _log_chat_turn, _md_to_html


class TestSearchPage(unittest.TestCase):
    def test_indexed_text_is_escaped_and_matches_are_highlighted(self):
        with tempfile.TemporaryDirectory() as tmp:
            conn, _ = init_db(Path(tmp) / "test.sqlite")
            with transaction(conn):
                conn.execute("INSERT INTO videos (video_id, title) VALUES ('v1', 'T')")
                conn.execute("INSERT INTO knowledge_index (video_id, title, channel, text) "
                             "VALUES ('v1', 'T', 'C', 'mealworm <script>alert(1)</script>')")
            handler = VKEHandler.__new__(VKEHandler)  # skip the socket set-up
            handler._conn = conn
            pages = []
            handler._send_html = pages.append
            handler._serve_search({"q": ["mealworm"]})
            conn.close()
        self.assertIn("<em>mealworm</em>", pages[0])
        self.assertNotIn("<script>", pages[0])
        self.assertIn("&lt;script&gt;", pages[0])


class TestNotesAreNotRenderedAsHtml(unittest.TestCase):
    def test_raw_html_is_escaped_even_if_a_markdown_package_is_installed(self):
        text = "# Note\n<img src=x onerror=alert(1)>\n[a](javascript:alert(1))"
        passthrough = MagicMock()
        passthrough.markdown.side_effect = lambda t, **_: t  # Markdown lets raw HTML through
        with patch.dict(sys.modules, {"markdown": passthrough}):
            page = _md_to_html(text)
        self.assertNotIn("<img", page)
        self.assertNotIn("<a ", page)
        self.assertIn("&lt;img src=x onerror=alert(1)&gt;", page)


class TestChatLog(unittest.TestCase):
    def _log(self, tmp, **settings):
        """Log one turn. Returns every file it made, relative to tmp."""
        cfg = Config(output_dir="notes", _base_dir=Path(tmp), **settings)
        _log_chat_turn(cfg, "q?", "a.", ["T"], None)
        return [p.relative_to(tmp) for p in Path(tmp).rglob("*") if p.is_file()]

    def test_nothing_is_saved_by_default(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(self._log(tmp), [])

    def test_turn_is_written_to_the_chosen_folder(self):
        with tempfile.TemporaryDirectory() as tmp:
            files = self._log(tmp, chat_log_dir="private")
            self.assertEqual([str(f.parent) for f in files], ["private"])
            self.assertEqual(json.loads((Path(tmp) / files[0]).read_text(encoding="utf-8"))["question"], "q?")

    def test_the_notes_folder_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            for folder in ("notes", "notes/chat_logs", "private/../notes/logs"):
                with self.subTest(folder), self.assertLogs("app.server", level="WARNING"):
                    self.assertEqual(self._log(tmp, chat_log_dir=folder), [])


if __name__ == "__main__":
    unittest.main()
