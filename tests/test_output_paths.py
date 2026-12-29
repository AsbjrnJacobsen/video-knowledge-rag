"""Tests for output path generation, metadata, and confidence scoring."""

import json
import tempfile
import unittest
from pathlib import Path

from app.db import init_db
from app.notes import (
    write_metadata, write_processing_report,
    compute_confidence_score, determine_done_status,
)
from app.utils import safe_folder_name


class TestOutputPaths(unittest.TestCase):

    def test_safe_folder_name_format(self):
        result = safe_folder_name("demo0000001", "Mealworm Bin Basics")
        self.assertEqual(result, "demo0000001 - Mealworm Bin Basics")

    def test_output_folder_created(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            folder = Path(tmpdir) / safe_folder_name("testvid", "Test Video")
            folder.mkdir(parents=True, exist_ok=True)
            self.assertTrue(folder.exists())

    def test_metadata_json_written(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            out = Path(tmpdir)
            path = write_metadata(
                output_dir=out,
                video_id="vid001",
                title="Test Video",
                channel="Test Channel",
                url="https://youtube.com/watch?v=vid001",
                duration_seconds=300,
                published_at="2024-01-01",
                description="A test video",
                video_type="lecture",
            )
            self.assertTrue(path.exists())
            data = json.loads(path.read_text())
            self.assertEqual(data["video_id"], "vid001")
            self.assertEqual(data["title"], "Test Video")
            self.assertEqual(data["channel"], "Test Channel")
            self.assertEqual(data["duration_seconds"], 300)
            self.assertEqual(data["video_type"], "lecture")

    def test_processing_report_written(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = write_processing_report(
                output_dir=Path(tmpdir),
                video_id="vid001",
                title="Test Video",
                url="https://youtube.com/watch?v=vid001",
                strategy="captions_first",
                caption_info_dict={"has_any": True, "has_manual": True, "has_auto": False},
                whisper_used=False,
                screenshot_paths=[],
                llm_used=False,
                temp_media_deleted=True,
                errors_or_warnings=[],
                confidence_score=0.6,
                started_at="2024-01-01T00:00:00Z",
                finished_at="2024-01-01T00:01:00Z",
            )
            self.assertTrue(path.exists())
            data = json.loads(path.read_text())
            self.assertEqual(data["video_id"], "vid001")
            self.assertEqual(data["chosen_strategy"], "captions_first")
            self.assertTrue(data["manual_captions_found"])
            self.assertAlmostEqual(data["confidence_score"], 0.6)


class TestConfidenceScore(unittest.TestCase):

    def test_manual_captions_base(self):
        score = compute_confidence_score(
            has_manual_captions=True,
            has_auto_captions=False,
            has_whisper=False,
            has_llm_notes=False,
            has_screenshots=False,
            transcript_length=6000,
        )
        self.assertGreaterEqual(score, 0.5)

    def test_no_transcript_zero(self):
        score = compute_confidence_score(
            has_manual_captions=False,
            has_auto_captions=False,
            has_whisper=False,
            has_llm_notes=False,
            has_screenshots=False,
            transcript_length=0,
        )
        self.assertEqual(score, 0.0)

    def test_full_score_capped_at_one(self):
        score = compute_confidence_score(
            has_manual_captions=True,
            has_auto_captions=True,
            has_whisper=True,
            has_llm_notes=True,
            has_screenshots=True,
            transcript_length=10000,
        )
        self.assertEqual(score, 1.0)

    def test_score_range(self):
        for manual in [True, False]:
            for llm in [True, False]:
                score = compute_confidence_score(manual, False, False, llm, False, 1000)
                self.assertGreaterEqual(score, 0.0)
                self.assertLessEqual(score, 1.0)


class TestDoneStatus(unittest.TestCase):

    def test_no_transcript_is_failed(self):
        status = determine_done_status(
            confidence_score=0.8, has_transcript=False,
            has_llm=False, has_screenshots_required=False,
            has_screenshots=False, warnings=[],
        )
        self.assertEqual(status, "FAILED")

    def test_high_confidence(self):
        status = determine_done_status(
            confidence_score=0.75, has_transcript=True,
            has_llm=True, has_screenshots_required=False,
            has_screenshots=False, warnings=[],
        )
        self.assertEqual(status, "DONE_HIGH_CONFIDENCE")

    def test_warnings_present(self):
        status = determine_done_status(
            confidence_score=0.6, has_transcript=True,
            has_llm=False, has_screenshots_required=False,
            has_screenshots=False, warnings=["LLM unavailable"],
        )
        self.assertEqual(status, "DONE_WITH_WARNINGS")

    def test_low_confidence(self):
        # Score 0.35: no warnings -> DONE_LOW_CONFIDENCE (0.3 <= score < 0.6)
        status = determine_done_status(
            confidence_score=0.35, has_transcript=True,
            has_llm=False, has_screenshots_required=False,
            has_screenshots=False, warnings=[],
        )
        self.assertEqual(status, "DONE_LOW_CONFIDENCE")

    def test_very_low_confidence_is_warnings(self):
        # Score below 0.3 with no warnings -> DONE_WITH_WARNINGS
        status = determine_done_status(
            confidence_score=0.1, has_transcript=True,
            has_llm=False, has_screenshots_required=False,
            has_screenshots=False, warnings=[],
        )
        self.assertEqual(status, "DONE_WITH_WARNINGS")

    def test_screenshots_required_but_missing(self):
        warnings = []
        status = determine_done_status(
            confidence_score=0.7, has_transcript=True,
            has_llm=True, has_screenshots_required=True,
            has_screenshots=False, warnings=warnings,
        )
        self.assertEqual(status, "DONE_WITH_WARNINGS")
        self.assertTrue(any("screenshot" in w.lower() for w in warnings))


if __name__ == "__main__":
    unittest.main()
