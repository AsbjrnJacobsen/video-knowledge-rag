"""Tests for AI relevance (usefulness) classification."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from app.ai_relevance import (
    AI_USEFUL,
    AI_NOT_USEFUL,
    MANUAL_USEFUL,
    MANUAL_NOT_USEFUL,
    effective_relevance,
    build_prompt,
    resolve_usefulness_prompt,
    parse_verdict,
    classify_video,
    run_classification,
    set_manual_relevance,
    get_relevance_counts,
    get_pending_classification_candidates,
    ClassificationSummary,
    MANUAL_NOT_USEFUL_SQL_EXCLUSION,
    get_manual_not_useful_count,
)
from app.categories import CategoryDef
from app.db import get_connection, init_db, transaction
from app.utils import utc_now


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _insert_video(conn, video_id, title, channel="Chan", category=None,
                  status="DISCOVERED", description="", keyword=None,
                  relevance_status=None):
    now = utc_now()
    with transaction(conn):
        conn.execute("""
            INSERT OR IGNORE INTO videos
                (video_id, source_type, url, title, channel, description,
                 category, relevance_status, status, created_at, updated_at)
            VALUES (?, 'youtube', ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (video_id, f"https://youtube.com/watch?v={video_id}",
               title, channel, description, category, relevance_status,
               status, now, now))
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


# ---------------------------------------------------------------------------
# effective_relevance
# ---------------------------------------------------------------------------

class TestEffectiveRelevance(unittest.TestCase):

    def test_none_is_unclassified(self):
        self.assertEqual(effective_relevance(None), "unclassified")

    def test_ai_useful(self):
        self.assertEqual(effective_relevance(AI_USEFUL), "useful")

    def test_ai_not_useful(self):
        self.assertEqual(effective_relevance(AI_NOT_USEFUL), "not_useful")

    def test_manual_useful(self):
        self.assertEqual(effective_relevance(MANUAL_USEFUL), "useful")

    def test_manual_not_useful(self):
        self.assertEqual(effective_relevance(MANUAL_NOT_USEFUL), "not_useful")

    def test_unknown_value_is_unclassified(self):
        self.assertEqual(effective_relevance("garbage"), "unclassified")


# ---------------------------------------------------------------------------
# parse_verdict
# ---------------------------------------------------------------------------

class TestParseVerdict(unittest.TestCase):

    def test_parse_useful(self):
        text = "VERDICT: USEFUL\nREASON: Covers full breeding setup."
        result = parse_verdict(text)
        self.assertEqual(result, ("useful", "Covers full breeding setup."))

    def test_parse_not_useful(self):
        text = "VERDICT: NOT_USEFUL\nREASON: This is about fishing bait, not breeding."
        result = parse_verdict(text)
        self.assertEqual(result[0], "not_useful")
        self.assertIn("fishing", result[1])

    def test_parse_case_insensitive(self):
        text = "verdict: useful\nreason: yes"
        result = parse_verdict(text)
        self.assertEqual(result[0], "useful")

    def test_parse_with_extra_whitespace_and_preamble(self):
        text = "Sure, here is my answer:\n\nVERDICT: USEFUL\nREASON: Good guide.\n"
        result = parse_verdict(text)
        self.assertEqual(result[0], "useful")
        self.assertEqual(result[1], "Good guide.")

    def test_parse_missing_verdict_returns_none(self):
        text = "I think this video is pretty good actually."
        self.assertIsNone(parse_verdict(text))

    def test_parse_empty_string_returns_none(self):
        self.assertIsNone(parse_verdict(""))

    def test_parse_missing_reason_defaults_empty(self):
        text = "VERDICT: NOT_USEFUL"
        result = parse_verdict(text)
        self.assertEqual(result, ("not_useful", ""))

    def test_parse_reason_truncated_to_first_line(self):
        text = "VERDICT: USEFUL\nREASON: Line one.\nThis should not appear."
        result = parse_verdict(text)
        self.assertEqual(result[1], "Line one.")

    def test_parse_reason_length_capped(self):
        long_reason = "x" * 500
        text = f"VERDICT: USEFUL\nREASON: {long_reason}"
        result = parse_verdict(text)
        self.assertLessEqual(len(result[1]), 300)


# ---------------------------------------------------------------------------
# build_prompt / resolve_usefulness_prompt
# ---------------------------------------------------------------------------

class TestPromptBuilding(unittest.TestCase):

    def test_build_prompt_includes_title_and_criteria(self):
        prompt = build_prompt(
            title="Dubia Roach Colony Setup",
            channel="RoachFarm",
            description="A guide to setting up your colony.",
            topic="dubia roaches",
            usefulness_prompt="USEFUL if about breeding dubia roaches.",
        )
        self.assertIn("Dubia Roach Colony Setup", prompt)
        self.assertIn("RoachFarm", prompt)
        self.assertIn("USEFUL if about breeding dubia roaches.", prompt)
        self.assertIn("VERDICT:", prompt)

    def test_build_prompt_handles_empty_description(self):
        prompt = build_prompt("Title", "Chan", "", "topic", "criteria")
        self.assertIn("no description available", prompt)

    def test_build_prompt_truncates_long_description(self):
        long_desc = "x" * 2000
        prompt = build_prompt("Title", "Chan", long_desc, "topic", "criteria")
        # Should be truncated to 500 chars within the prompt
        self.assertLess(prompt.count("x"), 2000)

    def test_resolve_uses_category_prompt_when_available(self):
        cat = CategoryDef(name="Dubia Roaches", usefulness_prompt="DUBIA SPECIFIC CRITERIA")
        from app.config import Config
        cfg = Config()
        result = resolve_usefulness_prompt("Dubia Roaches", "", cfg, [cat])
        self.assertEqual(result, "DUBIA SPECIFIC CRITERIA")

    def test_resolve_falls_back_to_default_with_topic_substitution(self):
        from app.config import Config
        cfg = Config()
        cfg.ai_relevance = {"default_prompt": "Topic is {topic}."}
        result = resolve_usefulness_prompt(None, "waxworm, mealworm", cfg, [])
        self.assertEqual(result, "Topic is waxworm, mealworm.")

    def test_resolve_uses_category_name_as_topic_if_no_category_prompt(self):
        cat = CategoryDef(name="Locusts", usefulness_prompt="")  # no prompt defined
        from app.config import Config
        cfg = Config()
        cfg.ai_relevance = {"default_prompt": "About {topic}"}
        result = resolve_usefulness_prompt("Locusts", "locust", cfg, [cat])
        self.assertEqual(result, "About Locusts")

    def test_resolve_built_in_default_when_no_config(self):
        from app.config import Config
        cfg = Config()
        cfg.ai_relevance = {}
        result = resolve_usefulness_prompt(None, "waxworm", cfg, [])
        self.assertIn("waxworm", result)
        self.assertIn("USEFUL", result)


# ---------------------------------------------------------------------------
# classify_video (mocked provider)
# ---------------------------------------------------------------------------

class TestClassifyVideo(unittest.TestCase):

    def test_classify_useful(self):
        provider = MagicMock()
        provider.generate.return_value = "VERDICT: USEFUL\nREASON: Great breeding guide."
        result = classify_video(provider, "Title", "Chan", "Desc", "topic", "criteria")
        self.assertEqual(result, ("useful", "Great breeding guide."))

    def test_classify_not_useful(self):
        provider = MagicMock()
        provider.generate.return_value = "VERDICT: NOT_USEFUL\nREASON: Fishing bait video."
        result = classify_video(provider, "Title", "Chan", "Desc", "topic", "criteria")
        self.assertEqual(result[0], "not_useful")

    def test_classify_none_on_empty_response(self):
        provider = MagicMock()
        provider.generate.return_value = None
        result = classify_video(provider, "Title", "Chan", "Desc", "topic", "criteria")
        self.assertIsNone(result)

    def test_classify_none_on_unparseable_response(self):
        provider = MagicMock()
        provider.generate.return_value = "I'm not sure, maybe useful?"
        result = classify_video(provider, "Title", "Chan", "Desc", "topic", "criteria")
        self.assertIsNone(result)


# ---------------------------------------------------------------------------
# run_classification (integration with DB + mocked provider)
# ---------------------------------------------------------------------------

class TestManualVerdictDuringClassification(unittest.TestCase):
    def test_verdict_given_while_the_model_is_thinking_wins(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "test.sqlite"
            conn, _ = init_db(db_path)
            user = get_connection(db_path)
            _insert_video(conn, "v1", "Mealworm bin")
            provider = MagicMock()
            provider.is_available.return_value = True

            def generate(*args, **kwargs):
                set_manual_relevance(user, "v1", useful=False)
                return "VERDICT: USEFUL\nREASON: looks fine"
            provider.generate.side_effect = generate

            with patch("app.llm.get_provider", return_value=provider):
                summary = run_classification(conn, MagicMock(ai_relevance={"enabled": True}, categories=[]))
            status = conn.execute("SELECT relevance_status FROM videos").fetchone()[0]
            user.close()
            conn.close()
        provider.generate.assert_called()
        self.assertEqual(status, MANUAL_NOT_USEFUL)
        self.assertEqual((summary.classified, summary.useful, summary.skipped), (0, 0, 1))


class TestRunClassification(TestBase):

    def _config(self, **overrides):
        from app.config import Config
        cfg = Config()
        cfg.ai_relevance = {"enabled": True, "max_per_run": 50}
        cfg.categories = []
        for k, v in overrides.items():
            setattr(cfg, k, v)
        return cfg

    def test_provider_unavailable_skips_everything(self):
        _insert_video(self.conn, "v001", "Wax Worm Breeding Colony")
        cfg = self._config()

        mock_provider = MagicMock()
        mock_provider.is_available.return_value = False

        with patch("app.llm.get_provider", return_value=mock_provider):
            summary = run_classification(self.conn, cfg)

        self.assertTrue(summary.provider_unavailable)
        self.assertEqual(summary.classified, 0)
        # Video remains unclassified
        row = self.conn.execute(
            "SELECT relevance_status FROM videos WHERE video_id='v001'"
        ).fetchone()
        self.assertIsNone(row["relevance_status"])

    def test_classifies_useful_video(self):
        _insert_video(self.conn, "v001", "Wax Worm Breeding Colony Setup Guide",
                      keyword="waxworm")
        cfg = self._config()

        mock_provider = MagicMock()
        mock_provider.is_available.return_value = True
        mock_provider.generate.return_value = "VERDICT: USEFUL\nREASON: Full breeding guide."

        with patch("app.llm.get_provider", return_value=mock_provider):
            summary = run_classification(self.conn, cfg)

        self.assertEqual(summary.classified, 1)
        self.assertEqual(summary.useful, 1)
        self.assertEqual(summary.not_useful, 0)

        row = self.conn.execute(
            "SELECT relevance_status, relevance_reason FROM videos WHERE video_id='v001'"
        ).fetchone()
        self.assertEqual(row["relevance_status"], AI_USEFUL)
        self.assertEqual(row["relevance_reason"], "Full breeding guide.")

    def test_classifies_not_useful_video(self):
        _insert_video(self.conn, "v001", "How To Fish With Wax Worms For Trout",
                      keyword="waxworm")
        cfg = self._config()

        mock_provider = MagicMock()
        mock_provider.is_available.return_value = True
        mock_provider.generate.return_value = "VERDICT: NOT_USEFUL\nREASON: Fishing bait, not breeding."

        with patch("app.llm.get_provider", return_value=mock_provider):
            summary = run_classification(self.conn, cfg)

        self.assertEqual(summary.not_useful, 1)
        row = self.conn.execute(
            "SELECT relevance_status FROM videos WHERE video_id='v001'"
        ).fetchone()
        self.assertEqual(row["relevance_status"], AI_NOT_USEFUL)

    def test_unparseable_response_leaves_unclassified(self):
        _insert_video(self.conn, "v001", "Some video", keyword="kw")
        cfg = self._config()

        mock_provider = MagicMock()
        mock_provider.is_available.return_value = True
        mock_provider.generate.return_value = "garbled non-conforming response"

        with patch("app.llm.get_provider", return_value=mock_provider):
            summary = run_classification(self.conn, cfg)

        self.assertEqual(summary.skipped, 1)
        self.assertEqual(summary.classified, 0)
        row = self.conn.execute(
            "SELECT relevance_status FROM videos WHERE video_id='v001'"
        ).fetchone()
        self.assertIsNone(row["relevance_status"])

    def test_already_classified_videos_skipped(self):
        _insert_video(self.conn, "v001", "Already done", keyword="kw",
                      relevance_status=AI_USEFUL)
        cfg = self._config()

        mock_provider = MagicMock()
        mock_provider.is_available.return_value = True
        mock_provider.generate.return_value = "VERDICT: USEFUL\nREASON: x"

        with patch("app.llm.get_provider", return_value=mock_provider):
            summary = run_classification(self.conn, cfg)

        self.assertEqual(summary.total_candidates, 0)
        mock_provider.generate.assert_not_called()

    def test_done_videos_classified_retroactively(self):
        """DONE videos with no relevance_status are candidates for retroactive classification."""
        _insert_video(self.conn, "v001", "Done video", keyword="kw",
                      status="DONE_HIGH_CONFIDENCE")
        cfg = self._config()

        mock_provider = MagicMock()
        mock_provider.is_available.return_value = True
        mock_provider.generate.return_value = "VERDICT: USEFUL\nREASON: retroactive check"

        with patch("app.llm.get_provider", return_value=mock_provider):
            summary = run_classification(self.conn, cfg)

        self.assertEqual(summary.total_candidates, 1)
        self.assertEqual(summary.useful, 1)

    def test_respects_limit(self):
        for i in range(5):
            _insert_video(self.conn, f"v{i:03d}", f"Video {i}", keyword="kw")
        cfg = self._config()

        mock_provider = MagicMock()
        mock_provider.is_available.return_value = True
        mock_provider.generate.return_value = "VERDICT: USEFUL\nREASON: ok"

        with patch("app.llm.get_provider", return_value=mock_provider):
            summary = run_classification(self.conn, cfg, limit=2)

        self.assertEqual(summary.total_candidates, 2)
        self.assertEqual(summary.classified, 2)

    def test_disabled_in_config_does_nothing(self):
        _insert_video(self.conn, "v001", "Video", keyword="kw")
        cfg = self._config()
        cfg.ai_relevance = {"enabled": False}

        mock_provider = MagicMock()
        mock_provider.is_available.return_value = True

        with patch("app.llm.get_provider", return_value=mock_provider):
            summary = run_classification(self.conn, cfg)

        self.assertEqual(summary.total_candidates, 0)
        self.assertEqual(summary.classified, 0)

    def test_category_filter(self):
        _insert_video(self.conn, "v001", "Dubia video", category="Dubia Roaches", keyword="dubia")
        _insert_video(self.conn, "v002", "Locust video", category="Locusts", keyword="locust")
        cfg = self._config()

        mock_provider = MagicMock()
        mock_provider.is_available.return_value = True
        mock_provider.generate.return_value = "VERDICT: USEFUL\nREASON: ok"

        with patch("app.llm.get_provider", return_value=mock_provider):
            summary = run_classification(self.conn, cfg, category="Dubia Roaches")

        self.assertEqual(summary.total_candidates, 1)
        row1 = self.conn.execute(
            "SELECT relevance_status FROM videos WHERE video_id='v001'"
        ).fetchone()
        row2 = self.conn.execute(
            "SELECT relevance_status FROM videos WHERE video_id='v002'"
        ).fetchone()
        self.assertEqual(row1["relevance_status"], AI_USEFUL)
        self.assertIsNone(row2["relevance_status"])

    def test_category_specific_prompt_used(self):
        """Verify the category's usefulness_prompt is actually sent to the LLM."""
        _insert_video(self.conn, "v001", "Dubia video", category="Dubia Roaches", keyword="dubia")
        cfg = self._config()
        cfg.categories = [{
            "name": "Dubia Roaches",
            "usefulness_prompt": "UNIQUE_DUBIA_MARKER_TEXT",
        }]

        captured_prompts = []
        mock_provider = MagicMock()
        mock_provider.is_available.return_value = True

        def fake_generate(prompt, max_tokens=120):
            captured_prompts.append(prompt)
            return "VERDICT: USEFUL\nREASON: ok"

        mock_provider.generate.side_effect = fake_generate

        with patch("app.llm.get_provider", return_value=mock_provider):
            run_classification(self.conn, cfg)

        self.assertEqual(len(captured_prompts), 1)
        self.assertIn("UNIQUE_DUBIA_MARKER_TEXT", captured_prompts[0])


# ---------------------------------------------------------------------------
# Manual overrides
# ---------------------------------------------------------------------------

class TestManualOverride(TestBase):

    def test_mark_useful(self):
        _insert_video(self.conn, "v001", "Some video", relevance_status=AI_NOT_USEFUL)
        ok = set_manual_relevance(self.conn, "v001", useful=True)
        self.assertTrue(ok)
        row = self.conn.execute(
            "SELECT relevance_status, relevance_reason FROM videos WHERE video_id='v001'"
        ).fetchone()
        self.assertEqual(row["relevance_status"], MANUAL_USEFUL)
        self.assertEqual(row["relevance_reason"], "Manually marked by user")

    def test_mark_not_useful_with_custom_reason(self):
        _insert_video(self.conn, "v001", "Some video", relevance_status=AI_USEFUL)
        ok = set_manual_relevance(self.conn, "v001", useful=False, reason="Too basic for my needs")
        self.assertTrue(ok)
        row = self.conn.execute(
            "SELECT relevance_status, relevance_reason FROM videos WHERE video_id='v001'"
        ).fetchone()
        self.assertEqual(row["relevance_status"], MANUAL_NOT_USEFUL)
        self.assertEqual(row["relevance_reason"], "Too basic for my needs")

    def test_mark_nonexistent_video_returns_false(self):
        ok = set_manual_relevance(self.conn, "does_not_exist", useful=True)
        self.assertFalse(ok)

    def test_manual_overrides_ai_verdict(self):
        """Manual marking always overwrites a prior AI verdict."""
        _insert_video(self.conn, "v001", "Video", relevance_status=AI_NOT_USEFUL)
        set_manual_relevance(self.conn, "v001", useful=True, reason="Actually quite good")
        row = self.conn.execute(
            "SELECT relevance_status FROM videos WHERE video_id='v001'"
        ).fetchone()
        self.assertEqual(effective_relevance(row["relevance_status"]), "useful")


# ---------------------------------------------------------------------------
# get_relevance_counts
# ---------------------------------------------------------------------------

class TestRelevanceCounts(TestBase):

    def test_counts_all_categories(self):
        _insert_video(self.conn, "v1", "A", relevance_status=AI_USEFUL)
        _insert_video(self.conn, "v2", "B", relevance_status=AI_NOT_USEFUL)
        _insert_video(self.conn, "v3", "C", relevance_status=MANUAL_USEFUL)
        _insert_video(self.conn, "v4", "D", relevance_status=MANUAL_NOT_USEFUL)
        _insert_video(self.conn, "v5", "E", relevance_status=None)

        counts = get_relevance_counts(self.conn)
        self.assertEqual(counts["useful"], 2)
        self.assertEqual(counts["not_useful"], 2)
        self.assertEqual(counts["unclassified"], 1)

    def test_empty_db(self):
        counts = get_relevance_counts(self.conn)
        self.assertEqual(counts, {"useful": 0, "not_useful": 0, "unclassified": 0})


# ---------------------------------------------------------------------------
# Queue exclusion integration
# ---------------------------------------------------------------------------

class TestQueueExclusion(TestBase):
    """Verify only manual_not_useful excludes from queue/process selection —
    ai_not_useful was retired as a gate (see app.ai_relevance's
    module docstring: grade is now the sole automated gate, classify-pending's
    verdicts are informational only)."""

    def test_enqueue_ai_not_useful_no_longer_excluded(self):
        from app.queue_manager import enqueue_discovered
        _insert_video(self.conn, "v001", "Good video", status="DISCOVERED",
                      relevance_status=AI_USEFUL)
        _insert_video(self.conn, "v002", "Ai-flagged video", status="DISCOVERED",
                      relevance_status=AI_NOT_USEFUL)
        _insert_video(self.conn, "v003", "Unclassified video", status="DISCOVERED")

        count = enqueue_discovered(self.conn, limit=10)
        self.assertEqual(count, 3)  # all three -- ai_not_useful no longer gates

        statuses = {
            r["video_id"]: r["status"]
            for r in self.conn.execute("SELECT video_id, status FROM jobs").fetchall()
        }
        self.assertEqual(statuses["v001"], "QUEUED")
        self.assertEqual(statuses["v002"], "QUEUED")
        self.assertEqual(statuses["v003"], "QUEUED")

    def test_enqueue_include_not_useful_flag_still_overrides_manual(self):
        from app.queue_manager import enqueue_discovered
        _insert_video(self.conn, "v001", "Manually rejected video", status="DISCOVERED",
                      relevance_status=MANUAL_NOT_USEFUL)

        count = enqueue_discovered(self.conn, limit=10, include_not_useful=True)
        self.assertEqual(count, 1)

    def test_manual_not_useful_excluded_too(self):
        from app.queue_manager import enqueue_discovered
        _insert_video(self.conn, "v001", "Video", status="DISCOVERED",
                      relevance_status=MANUAL_NOT_USEFUL)
        count = enqueue_discovered(self.conn, limit=10)
        self.assertEqual(count, 0)

    def test_get_next_queued_job_skips_only_manual_not_useful(self):
        """ai_not_useful is informational only and must not block claiming --
        the historical stranding bug this replaces relied on it excluding."""
        from app.queue_manager import get_next_queued_job
        _insert_video(self.conn, "v001", "Ai-flagged but still claimable", status="QUEUED",
                      relevance_status=AI_NOT_USEFUL)
        _insert_video(self.conn, "v002", "Good video", status="QUEUED",
                      relevance_status=AI_USEFUL)

        job = get_next_queued_job(self.conn)
        self.assertIsNotNone(job)
        self.assertEqual(job["video_id"], "v001")  # priority/created_at order, both claimable

    def test_get_next_queued_job_none_when_manually_excluded(self):
        from app.queue_manager import get_next_queued_job
        _insert_video(self.conn, "v001", "Video", status="QUEUED",
                      relevance_status=MANUAL_NOT_USEFUL)
        job = get_next_queued_job(self.conn)
        self.assertIsNone(job)

    def test_get_manual_not_useful_count(self):
        _insert_video(self.conn, "v001", "A", relevance_status=MANUAL_NOT_USEFUL)
        _insert_video(self.conn, "v002", "B", relevance_status=AI_NOT_USEFUL)
        _insert_video(self.conn, "v003", "C", relevance_status=MANUAL_NOT_USEFUL)
        self.assertEqual(get_manual_not_useful_count(self.conn), 2)


# ---------------------------------------------------------------------------
# list_queue relevance filter
# ---------------------------------------------------------------------------

class TestListQueueRelevanceFilter(TestBase):

    def setUp(self):
        super().setUp()
        _insert_video(self.conn, "v001", "Useful video", status="DISCOVERED",
                      relevance_status=AI_USEFUL)
        _insert_video(self.conn, "v002", "Not useful video", status="DISCOVERED",
                      relevance_status=AI_NOT_USEFUL)
        _insert_video(self.conn, "v003", "Unclassified video", status="DISCOVERED")

    def test_filter_useful(self):
        from app.queue_manager import list_queue
        rows = list_queue(self.conn, statuses=["DISCOVERED"], relevance="useful")
        ids = [r["video_id"] for r in rows]
        self.assertEqual(ids, ["v001"])

    def test_filter_not_useful(self):
        from app.queue_manager import list_queue
        rows = list_queue(self.conn, statuses=["DISCOVERED"], relevance="not_useful")
        ids = [r["video_id"] for r in rows]
        self.assertEqual(ids, ["v002"])

    def test_filter_unclassified(self):
        from app.queue_manager import list_queue
        rows = list_queue(self.conn, statuses=["DISCOVERED"], relevance="unclassified")
        ids = [r["video_id"] for r in rows]
        self.assertEqual(ids, ["v003"])

    def test_no_filter_returns_all(self):
        from app.queue_manager import list_queue
        rows = list_queue(self.conn, statuses=["DISCOVERED"])
        self.assertEqual(len(rows), 3)

    def test_filter_all_returns_all(self):
        from app.queue_manager import list_queue
        rows = list_queue(self.conn, statuses=["DISCOVERED"], relevance="all")
        self.assertEqual(len(rows), 3)


# ---------------------------------------------------------------------------
# Migration check
# ---------------------------------------------------------------------------

class TestMigration(unittest.TestCase):

    def test_relevance_columns_exist(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "test.sqlite"
            conn, _ = init_db(db_path)
            cols = [r[1] for r in conn.execute("PRAGMA table_info(videos)").fetchall()]
            self.assertIn("relevance_status", cols)
            self.assertIn("relevance_reason", cols)
            self.assertIn("relevance_checked_at", cols)
            conn.close()


if __name__ == "__main__":
    unittest.main()
