"""Tests for video type classification and strategy selection."""

import unittest
from app.captions import CaptionInfo
from app.strategy import (
    VideoType, ProcessingStrategy,
    classify_video_type, select_strategy,
)


class FakeConfig:
    max_video_duration_minutes = 90
    run_whisper_if_only_auto_captions = True
    download_audio_fallback = True
    download_video_for_screenshots = True


class TestClassifier(unittest.TestCase):

    def test_coding_tutorial(self):
        vt = classify_video_type("Python Tutorial for Beginners", "Learn programming basics")
        self.assertEqual(vt, VideoType.CODING_TUTORIAL)

    def test_languages_that_end_in_a_sign(self):
        for title in ("C++ Tutorial for Beginners", "C# Tutorial", "Learn C++"):
            self.assertEqual(classify_video_type(title, ""), VideoType.CODING_TUTORIAL, title)

    def test_a_how_to_video_is_not_about_code(self):
        for title in ("How to build a cricket enclosure", "Dubia colony tutorial", "How eggs develop"):
            self.assertNotEqual(classify_video_type(title, ""), VideoType.CODING_TUTORIAL, title)

    def test_repair(self):
        vt = classify_video_type("How to Fix a Broken iPhone Screen", "repair guide")
        self.assertEqual(vt, VideoType.REPAIR_TUTORIAL)

    def test_lecture(self):
        vt = classify_video_type("University Lecture: Algorithms", "CS course")
        self.assertEqual(vt, VideoType.LECTURE)

    def test_interview(self):
        vt = classify_video_type("Interview with a Kernel Developer", "podcast conversation")
        self.assertEqual(vt, VideoType.INTERVIEW)

    def test_documentary(self):
        vt = classify_video_type("The History of the Internet Explained", "documentary")
        self.assertEqual(vt, VideoType.DOCUMENTARY)

    def test_product_review(self):
        vt = classify_video_type("MacBook Pro M3 Review", "Is it worth buying?")
        self.assertEqual(vt, VideoType.PRODUCT_REVIEW)

    def test_unknown(self):
        vt = classify_video_type("random video title xyz", "nothing special")
        self.assertEqual(vt, VideoType.UNKNOWN)


class TestStrategySelector(unittest.TestCase):

    def test_manual_captions(self):
        info = CaptionInfo(has_manual=True, has_auto=False)
        d = select_strategy(300, info, VideoType.LECTURE, FakeConfig())
        self.assertEqual(d.strategy, ProcessingStrategy.CAPTIONS_FIRST)
        self.assertFalse(d.should_skip)

    def test_auto_captions_with_whisper(self):
        info = CaptionInfo(has_manual=False, has_auto=True)
        d = select_strategy(300, info, VideoType.LECTURE, FakeConfig())
        self.assertEqual(d.strategy, ProcessingStrategy.AUTO_CAPTIONS_PLUS_WHISPER)

    def test_auto_captions_no_whisper(self):
        cfg = FakeConfig()
        cfg.run_whisper_if_only_auto_captions = False
        info = CaptionInfo(has_manual=False, has_auto=True)
        d = select_strategy(300, info, VideoType.UNKNOWN, cfg)
        self.assertEqual(d.strategy, ProcessingStrategy.AUTO_CAPTIONS_ONLY)

    def test_no_captions_audio_fallback(self):
        info = CaptionInfo(has_manual=False, has_auto=False)
        d = select_strategy(300, info, VideoType.UNKNOWN, FakeConfig())
        self.assertEqual(d.strategy, ProcessingStrategy.AUDIO_FIRST)

    def test_no_captions_no_fallback(self):
        cfg = FakeConfig()
        cfg.download_audio_fallback = False
        info = CaptionInfo(has_manual=False, has_auto=False)
        d = select_strategy(300, info, VideoType.UNKNOWN, cfg)
        self.assertTrue(d.should_skip)

    def test_too_long(self):
        info = CaptionInfo(has_manual=True)
        d = select_strategy(99999, info, VideoType.LECTURE, FakeConfig())
        self.assertEqual(d.strategy, ProcessingStrategy.SKIP_TOO_LONG)
        self.assertTrue(d.should_skip)

    def test_screenshots_for_coding(self):
        info = CaptionInfo(has_manual=True)
        d = select_strategy(300, info, VideoType.CODING_TUTORIAL, FakeConfig())
        self.assertTrue(d.use_screenshots)

    def test_no_screenshots_talking_head(self):
        info = CaptionInfo(has_manual=True)
        d = select_strategy(300, info, VideoType.TALKING_HEAD, FakeConfig())
        self.assertFalse(d.use_screenshots)

    def test_no_screenshots_interview(self):
        info = CaptionInfo(has_manual=True)
        d = select_strategy(300, info, VideoType.INTERVIEW, FakeConfig())
        self.assertFalse(d.use_screenshots)

    def test_screenshots_disabled_in_config(self):
        cfg = FakeConfig()
        cfg.download_video_for_screenshots = False
        info = CaptionInfo(has_manual=True)
        d = select_strategy(300, info, VideoType.CODING_TUTORIAL, cfg)
        self.assertFalse(d.use_screenshots)


if __name__ == "__main__":
    unittest.main()
