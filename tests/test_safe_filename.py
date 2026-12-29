"""Tests for safe filename utility."""

import unittest
from app.utils import safe_filename, safe_folder_name


class TestSafeFilename(unittest.TestCase):

    def test_basic(self):
        self.assertEqual(safe_filename("Hello World"), "Hello World")

    def test_removes_unsafe_chars(self):
        result = safe_filename('file<>:"/\\|?*name')
        for c in '<>:"/\\|?*':
            self.assertNotIn(c, result)

    def test_truncates(self):
        result = safe_filename("a" * 200, max_length=80)
        self.assertLessEqual(len(result), 80)

    def test_empty_fallback(self):
        self.assertEqual(safe_filename(""), "untitled")
        self.assertEqual(safe_filename("   "), "untitled")

    def test_control_characters(self):
        result = safe_filename("hello\x00world\x1ftest")
        self.assertNotIn("\x00", result)
        self.assertNotIn("\x1f", result)

    def test_collapses_whitespace(self):
        result = safe_filename("hello    world")
        self.assertNotIn("  ", result)

    def test_safe_folder_name(self):
        result = safe_folder_name("abc123", "Python Tutorial")
        self.assertTrue(result.startswith("abc123 - "))
        self.assertIn("Python Tutorial", result)

    def test_safe_folder_name_long_title(self):
        result = safe_folder_name("vid001", "A" * 200)
        self.assertLess(len(result), 200)

    def test_unicode_preserved(self):
        result = safe_filename("Python 学习 Tutorial")
        self.assertIn("Python", result)
        self.assertIn("Tutorial", result)

    def test_trailing_dots_removed(self):
        result = safe_filename("hello...")
        self.assertFalse(result.endswith("."))


if __name__ == "__main__":
    unittest.main()
