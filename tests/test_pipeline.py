"""Integration and unit tests for the processing pipeline."""

from __future__ import annotations

import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from app.db import init_db
from app.discovery import _upsert_video, register_local_video
from app.queue_manager import (
    claim_next_job,
    enqueue_discovered,
    enqueue_specific_video,
    mark_job_started,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_item(video_id, title="Test Video"):
    return {
        "id": video_id,
        "title": title,
        "channel": "Test Channel",
        "duration": 300,
        "upload_date": "20240101",
        "description": "A test video about programming",
        "url": f"https://www.youtube.com/watch?v={video_id}",
    }


def _make_config(tmpdir: Path, enable_llm: bool = False):
    """Return a minimal FakeConfig for the pipeline."""
    class FakeConfig:
        output_dir = str(tmpdir / "output")
        temp_dir = str(tmpdir / "temp")
        database_path = str(tmpdir / "db.sqlite")
        enable_llm_analysis = enable_llm
        prefer_manual_captions = True
        save_auto_captions = True
        run_whisper_if_only_auto_captions = False
        download_audio_fallback = False
        download_video_for_screenshots = False
        max_video_duration_minutes = 90
        max_screenshots_per_video = 40
        screenshot_mode = "scene"
        screenshot_interval_seconds = 60
        whisper_model = "small"
        delete_temp_media_after_success = True
        keep_failed_media = False
        failed_media_retention_days = 2
        categories = []
        ai_relevance = {}
        search_relevance = {}
        llm_provider = "ollama"
        ollama_model = "llama3.1:8b"
        ollama_base_url = "http://localhost:11434"
        lmstudio_model = ""
        lmstudio_base_url = "http://localhost:1234"
        yt_dlp_extra_args = []
        yt_dlp_cookies = ""
        yt_dlp_cookies_from_browser = ""
        embedding_model = "nomic-embed-text"
        embedding_base_url = "http://localhost:11434"

        @property
        def output_path(self):
            p = Path(self.output_dir)
            p.mkdir(parents=True, exist_ok=True)
            return p

        @property
        def temp_path(self):
            p = Path(self.temp_dir)
            p.mkdir(parents=True, exist_ok=True)
            return p

        @property
        def database_file(self):
            return Path(self.database_path)

        def resolve_path(self, rel):
            return Path(rel)

    return FakeConfig()


# ---------------------------------------------------------------------------
# claim_next_job — atomicity
# ---------------------------------------------------------------------------

class TestClaimNextJob(unittest.TestCase):

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.conn, _ = init_db(Path(self._tmp.name) / "test.sqlite")

    def tearDown(self):
        self.conn.close()
        self._tmp.cleanup()

    def test_claim_returns_none_when_queue_empty(self):
        self.assertIsNone(claim_next_job(self.conn))

    def test_claim_moves_status_to_analyzing_metadata(self):
        _upsert_video(self.conn, _make_item("vid001"), MagicMock(max_videos_per_keyword=25))
        enqueue_discovered(self.conn, limit=10)
        job = claim_next_job(self.conn)
        self.assertIsNotNone(job)
        row = self.conn.execute(
            "SELECT status, attempts FROM jobs WHERE video_id='vid001'"
        ).fetchone()
        self.assertEqual(row["status"], "ANALYZING_METADATA")
        self.assertEqual(row["attempts"], 1)

    def test_claim_increments_attempts(self):
        _upsert_video(self.conn, _make_item("vid002"), MagicMock(max_videos_per_keyword=25))
        enqueue_discovered(self.conn, limit=10)
        claim_next_job(self.conn)
        row = self.conn.execute(
            "SELECT attempts FROM jobs WHERE video_id='vid002'"
        ).fetchone()
        self.assertEqual(row["attempts"], 1)

    def test_consecutive_claims_return_different_jobs(self):
        """Each claim should return a different job since the previous one is marked in-progress."""
        for i in range(3):
            _upsert_video(self.conn, _make_item(f"vid{i:03d}"), MagicMock(max_videos_per_keyword=25))
        enqueue_discovered(self.conn, limit=10)

        job1 = claim_next_job(self.conn)
        job2 = claim_next_job(self.conn)
        job3 = claim_next_job(self.conn)
        job4 = claim_next_job(self.conn)  # queue exhausted

        claimed_ids = {job1["video_id"], job2["video_id"], job3["video_id"]}
        self.assertEqual(len(claimed_ids), 3, "Each claim should return a unique job")
        self.assertIsNone(job4, "No jobs left after claiming all three")

    def test_claim_clears_claim_token_from_last_error(self):
        _upsert_video(self.conn, _make_item("vid003"), MagicMock(max_videos_per_keyword=25))
        enqueue_discovered(self.conn, limit=10)
        claim_next_job(self.conn)
        row = self.conn.execute(
            "SELECT last_error FROM jobs WHERE video_id='vid003'"
        ).fetchone()
        self.assertIsNone(row["last_error"])


# ---------------------------------------------------------------------------
# enqueue_specific_video
# ---------------------------------------------------------------------------

class TestEnqueueSpecificVideo(unittest.TestCase):

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.conn, _ = init_db(Path(self._tmp.name) / "test.sqlite")

    def tearDown(self):
        self.conn.close()
        self._tmp.cleanup()

    def test_enqueues_only_the_target(self):
        for vid in ("target", "other1", "other2"):
            _upsert_video(self.conn, _make_item(vid), MagicMock(max_videos_per_keyword=25))

        result = enqueue_specific_video(self.conn, "target")
        self.assertTrue(result)

        statuses = {
            r["video_id"]: r["status"]
            for r in self.conn.execute("SELECT video_id, status FROM jobs").fetchall()
        }
        self.assertEqual(statuses["target"], "QUEUED")
        self.assertEqual(statuses["other1"], "DISCOVERED")
        self.assertEqual(statuses["other2"], "DISCOVERED")

    def test_returns_false_when_already_queued(self):
        _upsert_video(self.conn, _make_item("v"), MagicMock(max_videos_per_keyword=25))
        enqueue_specific_video(self.conn, "v")
        result = enqueue_specific_video(self.conn, "v")
        self.assertFalse(result)

    def test_returns_false_for_unknown_video(self):
        result = enqueue_specific_video(self.conn, "nonexistent")
        self.assertFalse(result)


# ---------------------------------------------------------------------------
# Full pipeline — mocked heavy dependencies
# ---------------------------------------------------------------------------

class TestPipelineMinimal(unittest.TestCase):
    """
    End-to-end pipeline test with all network/IO operations mocked.
    Verifies that a video with captions gets processed to DONE status
    and produces a processing_report.json.
    """

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        tmpdir = Path(self._tmp.name)
        self.db_path = tmpdir / "test.sqlite"
        self.conn, self.fts5 = init_db(self.db_path)
        self.config = _make_config(tmpdir)
        self.video_id = "testvid00001"

    def tearDown(self):
        self.conn.close()
        self._tmp.cleanup()

    def _register_and_queue(self):
        _upsert_video(self.conn, _make_item(self.video_id), MagicMock(max_videos_per_keyword=25))
        enqueue_discovered(self.conn, limit=10)

    def _fake_caption_info(self):
        info = MagicMock()
        info.has_any = True
        info.has_manual = True
        info.has_auto = False
        return info

    def _fake_download_captions(self, url, output_dir, caption_info, prefer_manual, save_auto, config=None):
        cap_dir = Path(output_dir) / "captions"
        cap_dir.mkdir(parents=True, exist_ok=True)
        vtt = cap_dir / "captions_manual.en.vtt"
        vtt.write_text("WEBVTT\n\n00:00:01.000 --> 00:00:05.000\nHello world.\n", encoding="utf-8")
        return {"manual": vtt}

    def _fake_captions_to_transcript(self, cap_path, output_dir, cap_type):
        tr_dir = Path(output_dir) / "transcripts"
        tr_dir.mkdir(parents=True, exist_ok=True)
        md = tr_dir / f"transcript_youtube_{cap_type}.md"
        md.write_text("Hello world.", encoding="utf-8")
        return md

    def _fake_generate_clean_transcript(self, output_dir, caption_paths, whisper_path=None, substitutions=None):
        tr_dir = Path(output_dir) / "transcripts"
        tr_dir.mkdir(parents=True, exist_ok=True)
        clean = tr_dir / "transcript_clean.md"
        # Long enough to clear the indexer's real-content-vs-boilerplate threshold
        # (has_real_transcript) — a short fixture would look identical to a silent
        # video's empty transcript and get correctly skipped by that check.
        clean.write_text(
            "Hello world. Clean version. This fake transcript stands in for a real "
            "one and is long enough to count as real spoken content for indexing.",
            encoding="utf-8",
        )
        return clean

    @patch("app.processor.inspect_captions")
    @patch("app.processor.download_captions")
    @patch("app.processor.captions_to_transcript")
    @patch("app.processor.generate_clean_transcript")
    @patch("app.processor.is_notegen_available", return_value=False)
    @patch("app.processor.check_ffmpeg", return_value=False)
    @patch("app.processor.check_whisper_backend", return_value=False)
    def test_pipeline_produces_done_status(
        self,
        _mock_whisper, _mock_ffmpeg, _mock_llm,
        mock_clean_tr, mock_cap_to_tr, mock_dl_cap, mock_inspect,
    ):
        mock_inspect.return_value = self._fake_caption_info()
        mock_dl_cap.side_effect = self._fake_download_captions
        mock_cap_to_tr.side_effect = self._fake_captions_to_transcript
        mock_clean_tr.side_effect = self._fake_generate_clean_transcript

        self._register_and_queue()

        from app.processor import run_processor
        run_processor(self.conn, self.config, fts5_available=self.fts5, limit=1)

        job = self.conn.execute(
            "SELECT status FROM jobs WHERE video_id=?", (self.video_id,)
        ).fetchone()
        self.assertIsNotNone(job)
        self.assertTrue(
            job["status"].startswith("DONE"),
            f"Expected DONE_* status, got {job['status']}",
        )

    @patch("app.processor.inspect_captions")
    @patch("app.processor.download_captions")
    @patch("app.processor.captions_to_transcript")
    @patch("app.processor.generate_clean_transcript")
    @patch("app.processor.is_notegen_available", return_value=False)
    @patch("app.processor.check_ffmpeg", return_value=False)
    @patch("app.processor.check_whisper_backend", return_value=False)
    def test_pipeline_writes_processing_report(
        self,
        _mock_whisper, _mock_ffmpeg, _mock_llm,
        mock_clean_tr, mock_cap_to_tr, mock_dl_cap, mock_inspect,
    ):
        mock_inspect.return_value = self._fake_caption_info()
        mock_dl_cap.side_effect = self._fake_download_captions
        mock_cap_to_tr.side_effect = self._fake_captions_to_transcript
        mock_clean_tr.side_effect = self._fake_generate_clean_transcript

        self._register_and_queue()

        from app.processor import run_processor
        run_processor(self.conn, self.config, fts5_available=self.fts5, limit=1)

        video_row = self.conn.execute(
            "SELECT output_folder FROM videos WHERE video_id=?", (self.video_id,)
        ).fetchone()
        self.assertIsNotNone(video_row["output_folder"])

        report_path = Path(video_row["output_folder"]) / "processing_report.json"
        self.assertTrue(report_path.exists(), f"processing_report.json missing at {report_path}")

        report = json.loads(report_path.read_text(encoding="utf-8"))
        self.assertEqual(report["video_id"], self.video_id)
        self.assertIn("confidence_score", report)
        self.assertIn("chosen_strategy", report)

    @patch("app.processor.inspect_captions")
    @patch("app.processor.download_captions")
    @patch("app.processor.captions_to_transcript")
    @patch("app.processor.generate_clean_transcript")
    @patch("app.processor.is_notegen_available", return_value=False)
    @patch("app.processor.check_ffmpeg", return_value=False)
    @patch("app.processor.check_whisper_backend", return_value=False)
    def test_pipeline_indexes_transcript(
        self,
        _mock_whisper, _mock_ffmpeg, _mock_llm,
        mock_clean_tr, mock_cap_to_tr, mock_dl_cap, mock_inspect,
    ):
        mock_inspect.return_value = self._fake_caption_info()
        mock_dl_cap.side_effect = self._fake_download_captions
        mock_cap_to_tr.side_effect = self._fake_captions_to_transcript
        mock_clean_tr.side_effect = self._fake_generate_clean_transcript

        self._register_and_queue()

        from app.processor import run_processor
        run_processor(self.conn, self.config, fts5_available=self.fts5, limit=1)

        idx = self.conn.execute(
            "SELECT text FROM knowledge_index WHERE video_id=?", (self.video_id,)
        ).fetchone()
        self.assertIsNotNone(idx, "Video was not indexed")
        self.assertIn("Hello world", idx["text"])


# ---------------------------------------------------------------------------
# Local file — enqueues only the target
# ---------------------------------------------------------------------------

class TestLocalFileProcessing(unittest.TestCase):

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        tmpdir = Path(self._tmp.name)
        self.conn, self.fts5 = init_db(tmpdir / "test.sqlite")
        self.config = _make_config(tmpdir)
        # A pre-existing DISCOVERED video that must NOT be processed
        _upsert_video(self.conn, _make_item("bystander"), MagicMock(max_videos_per_keyword=25))

    def tearDown(self):
        self.conn.close()
        self._tmp.cleanup()

    @patch("app.processor.inspect_captions")
    @patch("app.processor.check_whisper_backend", return_value=False)
    @patch("app.processor.check_ffmpeg", return_value=False)
    @patch("app.processor.is_notegen_available", return_value=False)
    @patch("app.processor.generate_clean_transcript", return_value=None)
    def test_local_file_does_not_process_bystander(
        self, _mock_clean, _mock_llm, _mock_ffmpeg, _mock_whisper, mock_inspect
    ):
        mock_inspect.return_value = MagicMock(has_any=False, has_manual=False, has_auto=False)

        fake_file = Path(self._tmp.name) / "video.mp4"
        fake_file.write_bytes(b"fake")

        from app.processor import run_processor_local
        run_processor_local(self.conn, self.config, self.fts5, fake_file)

        bystander_job = self.conn.execute(
            "SELECT status FROM jobs WHERE video_id='bystander'"
        ).fetchone()
        self.assertEqual(bystander_job["status"], "DISCOVERED",
                         "Bystander video should not have been processed")


if __name__ == "__main__":
    unittest.main()
