"""Tests for search_relevance module."""

import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

from app.search_relevance import (
    RelevanceConfig,
    RelevanceProfile,
    SearchRelevanceResult,
    evaluate_search_relevance,
    load_relevance_config,
    log_rejected_result,
    _exact_token_match,
    _exact_phrase_in_text,
    _tokenize,
)


# ---------------------------------------------------------------------------
# Shared dubia profile fixture
# ---------------------------------------------------------------------------

def make_dubia_config(min_score: float = 0.7) -> RelevanceConfig:
    profile = RelevanceProfile(
        aliases=["dubia", "dubias", "dubia roach", "dubia roaches",
                 "blaptica dubia", "dubia cockroach", "dubia cockroaches"],
        required_any=["dubia", "dubias", "blaptica", "roach", "roaches", "cockroach", "cockroaches"],
        negative_terms=["dubai", "uae", "emirates", "airport", "hotel",
                        "travel", "luxury", "tourism", "burj"],
        min_score=min_score,
    )
    return RelevanceConfig(
        enabled=True,
        default_min_score=0.5,
        reject_negative_terms=True,
        log_rejected_results=False,
        profiles={"dubia": profile},
    )


def make_result(title: str, description: str = "", channel: str = "", vid_id: str = "testid") -> dict:
    return {
        "id": vid_id,
        "title": title,
        "description": description,
        "channel": channel,
    }


# ---------------------------------------------------------------------------
# Token / phrase matching primitives
# ---------------------------------------------------------------------------

class TestTokenMatching(unittest.TestCase):

    def test_tokenize_basic(self):
        self.assertEqual(_tokenize("Hello World"), ["hello", "world"])

    def test_tokenize_punctuation(self):
        tokens = _tokenize("dubia guide!")
        self.assertIn("dubia", tokens)
        self.assertIn("guide", tokens)

    def test_tokenize_possessive(self):
        # "roach's" is kept as one token by the contraction-aware regex
        tokens = _tokenize("the roach's colony")
        # The possessive form is a single token; "roach" alone is not present
        self.assertIn("roach", [t.split("'")[0] for t in tokens])

    def test_exact_token_match_single(self):
        tokens = _tokenize("dubia roach breeding guide")
        self.assertTrue(_exact_token_match("dubia", tokens))
        self.assertTrue(_exact_token_match("roach", tokens))

    def test_exact_token_no_match_substring(self):
        """'dubia' must NOT match 'dubai' token."""
        tokens = _tokenize("dubai luxury travel guide")
        self.assertFalse(_exact_token_match("dubia", tokens))

    def test_exact_token_multi_word(self):
        tokens = _tokenize("blaptica dubia care guide")
        self.assertTrue(_exact_token_match("blaptica dubia", tokens))

    def test_exact_phrase_in_text(self):
        self.assertTrue(_exact_phrase_in_text("dubia roach", "dubia roach breeding guide"))

    def test_exact_phrase_no_fuzzy(self):
        """'dubia' must not match inside 'dubai'."""
        self.assertFalse(_exact_phrase_in_text("dubia", "dubai luxury guide"))

    def test_exact_phrase_case_insensitive(self):
        self.assertTrue(_exact_phrase_in_text("dubia", "Dubia Roach Colony Setup"))

    def test_exact_phrase_word_boundary(self):
        """'roach' should not match 'roaches' as a substring — but roaches has roach as root.
        However, exact token 'roach' != 'roaches'. Both are separate tokens."""
        tokens = _tokenize("dubia roaches colony")
        # "roach" exact token should NOT match "roaches"
        self.assertFalse(_exact_token_match("roach", tokens))
        # "roaches" exact token should match
        self.assertTrue(_exact_token_match("roaches", tokens))


# ---------------------------------------------------------------------------
# Core acceptance / rejection cases
# ---------------------------------------------------------------------------

class TestDubiaProfile(unittest.TestCase):

    def setUp(self):
        self.cfg = make_dubia_config()

    def _eval(self, title, description="", channel=""):
        return evaluate_search_relevance(
            make_result(title, description, channel),
            keyword="dubia",
            rel_cfg=self.cfg,
        )

    # --- Acceptance cases ---

    def test_accept_dubia_roach_breeding(self):
        r = self._eval("dubia roach breeding guide")
        self.assertTrue(r.accepted, f"Should be accepted: {r.reason}")

    def test_accept_blaptica_dubia_care(self):
        r = self._eval("Blaptica dubia care and feeding")
        self.assertTrue(r.accepted, f"Should be accepted: {r.reason}")

    def test_accept_dubia_cockroach_colony(self):
        r = self._eval("Dubia cockroach colony setup for beginners")
        self.assertTrue(r.accepted, f"Should be accepted: {r.reason}")

    def test_accept_dubia_in_description(self):
        r = self._eval(
            title="Feeder insect colony setup",
            description="This video covers setting up a dubia roach colony as a feeder insect."
        )
        # May or may not score high enough depending on title — but should not be rejected
        # by negative terms. Score depends on description match only.
        self.assertFalse(r.rejected_terms)  # no negative terms triggered

    def test_accept_dubia_roaches_plural(self):
        r = self._eval("How to breed dubia roaches at home")
        self.assertTrue(r.accepted, f"Should be accepted: {r.reason}")

    # --- Rejection cases ---

    def test_reject_dubai_luxury_travel(self):
        r = self._eval("Dubai luxury weekend, three hotels compared")
        self.assertFalse(r.accepted, f"Should be rejected: {r.reason}")

    def test_reject_dubai_airport_tour(self):
        r = self._eval("Dubai airport tour — best terminal in the world")
        self.assertFalse(r.accepted, f"Should be rejected: {r.reason}")

    def test_reject_dubai_hotel_review(self):
        r = self._eval("Dubai hotels for a luxury stay")
        self.assertFalse(r.accepted)

    def test_reject_uae_travel(self):
        r = self._eval("UAE travel tips and tricks")
        self.assertFalse(r.accepted)

    def test_reject_burj_khalifa(self):
        r = self._eval("Burj Khalifa experience — Dubai tourism")
        self.assertFalse(r.accepted)

    # --- The critical non-fuzzy check ---

    def test_dubai_does_not_match_dubia(self):
        """Core requirement: 'dubai' must NOT cause 'dubia' to match."""
        r = self._eval("Dubai travel vlog")
        # Should be rejected
        self.assertFalse(r.accepted)
        # And 'dubia' should NOT appear in matched_terms
        dubia_matches = [m for m in r.matched_terms if "dubia" in m]
        self.assertEqual(dubia_matches, [], f"'dubia' should not match in 'dubai': {r.matched_terms}")

    def test_dubia_not_in_tokens_of_dubai(self):
        """Token-level: 'dubia' token is absent from 'dubai' tokens."""
        tokens = _tokenize("Dubai luxury travel")
        self.assertFalse(_exact_token_match("dubia", tokens))

    # --- Score field ---

    def test_score_is_float(self):
        r = self._eval("Dubia roach breeding guide")
        self.assertIsInstance(r.score, float)
        self.assertGreaterEqual(r.score, 0.0)
        self.assertLessEqual(r.score, 1.0)

    def test_rejected_has_rejected_terms(self):
        r = self._eval("Dubai airport tour")
        self.assertIn("dubai", r.rejected_terms)

    def test_accepted_has_matched_terms(self):
        r = self._eval("Dubia roach breeding guide")
        self.assertTrue(len(r.matched_terms) > 0)

    def test_reason_string_present(self):
        r = self._eval("Dubia roach breeding guide")
        self.assertIsInstance(r.reason, str)
        self.assertGreater(len(r.reason), 0)


# ---------------------------------------------------------------------------
# No-profile fallback (generic keyword, no profile defined)
# ---------------------------------------------------------------------------

class TestNoProfile(unittest.TestCase):

    def setUp(self):
        self.cfg = RelevanceConfig(
            enabled=True,
            default_min_score=0.3,
            reject_negative_terms=False,
            profiles={},
        )

    def test_keyword_in_title_accepted(self):
        result = evaluate_search_relevance(
            make_result("Python decorators tutorial"),
            keyword="python decorators",
            rel_cfg=self.cfg,
        )
        self.assertTrue(result.accepted)

    def test_unrelated_title_low_score(self):
        result = evaluate_search_relevance(
            make_result("Cat videos compilation"),
            keyword="python decorators",
            rel_cfg=self.cfg,
        )
        self.assertFalse(result.accepted)


# ---------------------------------------------------------------------------
# Config loading
# ---------------------------------------------------------------------------

class TestLoadRelevanceConfig(unittest.TestCase):

    def test_load_from_dict(self):
        raw = {
            "enabled": True,
            "default_min_score": 0.6,
            "reject_negative_terms": True,
            "log_rejected_results": True,
            "rejected_results_path": "output/rejected.jsonl",
            "profiles": {
                "dubia": {
                    "aliases": ["dubia roach"],
                    "required_any": ["dubia", "roach"],
                    "negative_terms": ["dubai"],
                    "min_score": 0.7,
                }
            }
        }
        cfg = load_relevance_config(raw)
        self.assertTrue(cfg.enabled)
        self.assertAlmostEqual(cfg.default_min_score, 0.6)
        self.assertIn("dubia", cfg.profiles)
        profile = cfg.profiles["dubia"]
        self.assertIn("dubai", profile.negative_terms)
        self.assertAlmostEqual(profile.min_score, 0.7)

    def test_empty_dict_gives_defaults(self):
        cfg = load_relevance_config({})
        self.assertTrue(cfg.enabled)
        self.assertEqual(cfg.profiles, {})

    def test_aliases_lowercased(self):
        raw = {"profiles": {"MyKeyword": {"aliases": ["MY ALIAS", "Another"]}}}
        cfg = load_relevance_config(raw)
        profile = cfg.profiles["mykeyword"]
        self.assertIn("my alias", profile.aliases)
        self.assertIn("another", profile.aliases)


# ---------------------------------------------------------------------------
# DB integration: rejected results do not create videos/jobs
# ---------------------------------------------------------------------------

class TestRejectionDoesNotInsert(unittest.TestCase):

    def setUp(self):
        from app.db import init_db
        self._tmpdir = tempfile.TemporaryDirectory()
        db_path = Path(self._tmpdir.name) / "test.sqlite"
        self.conn, _ = init_db(db_path)

    def tearDown(self):
        self.conn.close()
        self._tmpdir.cleanup()

    def _video_exists(self, video_id: str) -> bool:
        row = self.conn.execute(
            "SELECT 1 FROM videos WHERE video_id=?", (video_id,)
        ).fetchone()
        return row is not None

    def _job_exists(self, video_id: str) -> bool:
        row = self.conn.execute(
            "SELECT 1 FROM jobs WHERE video_id=?", (video_id,)
        ).fetchone()
        return row is not None

    def test_rejected_result_not_inserted(self):
        """Dubai result must not end up in videos or jobs table."""
        from app.discovery import _upsert_video, _record_keyword
        from app.search_relevance import evaluate_search_relevance

        cfg = make_dubia_config()
        item = make_result("Dubai luxury travel guide", vid_id="dubai_vid_001")
        rel = evaluate_search_relevance(item, "dubia", cfg)

        self.assertFalse(rel.accepted)

        # Simulate what discover_videos does: skip insert on rejection
        if rel.accepted:
            _upsert_video(self.conn, item, None)
            _record_keyword(self.conn, "dubai_vid_001", "dubia")

        self.assertFalse(self._video_exists("dubai_vid_001"))
        self.assertFalse(self._job_exists("dubai_vid_001"))

    def test_accepted_result_inserted(self):
        """Accepted dubia result must be inserted normally."""
        from app.discovery import _upsert_video, _record_keyword
        from app.search_relevance import evaluate_search_relevance

        class FakeCfg:
            max_videos_per_keyword = 25

        cfg = make_dubia_config()
        item = make_result("Dubia roach breeding guide", vid_id="dubia_vid_001")
        rel = evaluate_search_relevance(item, "dubia", cfg)

        self.assertTrue(rel.accepted)

        if rel.accepted:
            _upsert_video(self.conn, item, FakeCfg())
            _record_keyword(self.conn, "dubia_vid_001", "dubia")

        self.assertTrue(self._video_exists("dubia_vid_001"))
        self.assertTrue(self._job_exists("dubia_vid_001"))

    def test_accepted_result_deduplicates(self):
        """Accepted results still deduplicate normally."""
        from app.discovery import _upsert_video

        class FakeCfg:
            max_videos_per_keyword = 25

        item = make_result("Dubia roach breeding guide", vid_id="dubia_vid_002")
        added1 = _upsert_video(self.conn, item, FakeCfg())
        added2 = _upsert_video(self.conn, item, FakeCfg())

        self.assertTrue(added1)
        self.assertFalse(added2)

        count = self.conn.execute(
            "SELECT COUNT(*) FROM videos WHERE video_id='dubia_vid_002'"
        ).fetchone()[0]
        self.assertEqual(count, 1)

    def test_repeated_rejections_no_db_rows(self):
        """Rejecting the same video_id multiple times must not insert anything."""
        from app.search_relevance import evaluate_search_relevance

        cfg = make_dubia_config()
        item = make_result("Dubai airport tour", vid_id="dubai_repeat_001")

        for _ in range(3):
            rel = evaluate_search_relevance(item, "dubia", cfg)
            self.assertFalse(rel.accepted)

        self.assertFalse(self._video_exists("dubai_repeat_001"))


# ---------------------------------------------------------------------------
# --no-relevance-filter bypasses filtering
# ---------------------------------------------------------------------------

class TestNoRelevanceFilterFlag(unittest.TestCase):

    def test_bypass_inserts_rejected_result(self):
        """With use_relevance_filter=False, Dubai result should be inserted."""
        from app.db import init_db
        from app.discovery import _upsert_video

        class FakeCfg:
            max_videos_per_keyword = 25

        with tempfile.TemporaryDirectory() as tmpdir:
            conn, _ = init_db(Path(tmpdir) / "test.sqlite")
            item = make_result("Dubai luxury travel guide", vid_id="bypass_test_001")

            # With filter OFF, we insert directly (simulating use_relevance_filter=False)
            added = _upsert_video(conn, item, FakeCfg())
            self.assertTrue(added)

            row = conn.execute(
                "SELECT title FROM videos WHERE video_id='bypass_test_001'"
            ).fetchone()
            self.assertIsNotNone(row)
            conn.close()


# ---------------------------------------------------------------------------
# Rejection log file
# ---------------------------------------------------------------------------

class TestRejectionLog(unittest.TestCase):

    def test_log_rejected_result_writes_jsonl(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            log_path = Path(tmpdir) / "output" / "rejected.jsonl"
            result = make_result("Dubai airport tour", vid_id="dubai_log_001")
            rel = SearchRelevanceResult(
                accepted=False,
                score=0.0,
                matched_terms=[],
                rejected_terms=["dubai"],
                reason="Rejected: negative term found",
            )
            log_rejected_result(result, "dubia", rel, log_path)

            self.assertTrue(log_path.exists())
            lines = [l for l in log_path.read_text().splitlines() if l.strip()]
            self.assertEqual(len(lines), 1)

            entry = json.loads(lines[0])
            self.assertEqual(entry["keyword"], "dubia")
            self.assertEqual(entry["video_id"], "dubai_log_001")
            self.assertEqual(entry["title"], "Dubai airport tour")
            self.assertIn("dubai", entry["rejected_terms"])

    def test_log_appends_multiple_rejections(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            log_path = Path(tmpdir) / "rejected.jsonl"
            rel = SearchRelevanceResult(False, 0.0, [], ["dubai"], "Rejected")

            for i in range(3):
                result = make_result(f"Dubai video {i}", vid_id=f"id_{i}")
                log_rejected_result(result, "dubia", rel, log_path)

            lines = [l for l in log_path.read_text().splitlines() if l.strip()]
            self.assertEqual(len(lines), 3)




# ---------------------------------------------------------------------------
# Regression tests for title shapes that an earlier version wrongly rejected
# ---------------------------------------------------------------------------

class TestRealWorldCases(unittest.TestCase):
    """
    Invented titles with the same shape (plurals, capitals, punctuation,
    missing keywords) as search results that were once wrongly rejected.
    """

    def setUp(self):
        self.dubia_cfg = make_dubia_config(min_score=0.2)
        # Feeder insect profile matching the config.yaml definition
        feeder_profile = RelevanceProfile(
            aliases=["feeder insect","feeder insects","breed feeder insect",
                     "feeder bug","feeder bugs","live food","live feeder"],
            required_any=["feeder","breed","breeding","colony","roach","cricket",
                          "mealworm","superworm","locust","hornworm","waxworm",
                          "isopod","insect","bug"],
            negative_terms=["dubai","uae","emirates"],
            min_score=0.15,
        )
        self.feeder_cfg = RelevanceConfig(
            default_min_score=0.15,
            reject_negative_terms=True,
            profiles={"feeder_insect": feeder_profile},
        )

    def _dubia(self, title, description="", channel=""):
        return evaluate_search_relevance(
            make_result(title, description, channel),
            keyword="dubia roach",
            rel_cfg=self.dubia_cfg,
        )

    def _feeder(self, title, description="", channel=""):
        return evaluate_search_relevance(
            make_result(title, description, channel),
            keyword="breed feeder insect",
            rel_cfg=self.feeder_cfg,
        )

    # --- Dubia cases that were wrongly rejected ---

    def test_dubia_colony_accepted(self):
        r = self._dubia("Keeping A Dubia Colony | A Complete Walkthrough")
        self.assertTrue(r.accepted, f"score={r.score} reason={r.reason}")

    def test_dubia_starting_colony_accepted(self):
        r = self._dubia("DUBIA FIRST COLONY HOWTO FOR STARTERS")
        self.assertTrue(r.accepted, f"score={r.score}")

    def test_newbie_dubia_breeding_accepted(self):
        r = self._dubia("Beginner Dubia Raising")
        self.assertTrue(r.accepted, f"score={r.score}")

    def test_self_cleaning_roach_bin_accepted(self):
        r = self._dubia("Low Maintenance Roach Tub")
        self.assertTrue(r.accepted, f"score={r.score}")

    def test_roaches_detect_food_accepted(self):
        r = self._dubia("How Quickly will Roaches Find Fruit ???")
        self.assertTrue(r.accepted, f"score={r.score}")

    def test_cockroaches_comeback_accepted(self):
        r = self._dubia("COCKROACHES are BACK !!! (UNPACKING with Pebble, the Example Gecko)")
        self.assertTrue(r.accepted, f"score={r.score}")

    def test_dubias_plural_in_title_accepted(self):
        # "dubias" is the plural of "dubia"
        r = self._dubia("Good snacks for dubias  |  AND Spend Less Doing It!")
        self.assertTrue(r.accepted, f"score={r.score} reason={r.reason}")

    # --- Dubai still rejected ---

    def test_dubai_travel_still_rejected(self):
        r = self._dubia("Weekend Walk through Dubai UAE in 4K")
        self.assertFalse(r.accepted)

    def test_dubai_luxury_still_rejected(self):
        r = self._dubia("Dubai - A City Tour With Luxury Stops")
        self.assertFalse(r.accepted)

    # --- Feeder insect cases that were ALL wrongly rejected ---

    def test_breed_mealworms_crickets_accepted(self):
        r = self._feeder("How I Breed Mealworms, Crickets & Isopods!")
        self.assertTrue(r.accepted, f"score={r.score}")

    def test_breeding_feeder_insects_reptiles_accepted(self):
        r = self._feeder("Breeding Feeder Insects For Geckos")
        self.assertTrue(r.accepted, f"score={r.score}")

    def test_breeding_crickets_bioactively_accepted(self):
        r = self._feeder("Breeding Crickets on Soil - Less Smell!")
        self.assertTrue(r.accepted, f"score={r.score}")

    def test_breed_cockroaches_accepted(self):
        r = self._feeder("Ways to Breed Cockroaches")
        self.assertTrue(r.accepted, f"score={r.score}")

    def test_breed_mealworms_farming_accepted(self):
        r = self._feeder("Let's Breed Mealworms! Mealworm Bin Lesson 1")
        self.assertTrue(r.accepted, f"score={r.score}")

    def test_breed_locusts_reptiles_accepted(self):
        r = self._feeder("How To Breed Locusts For Geckos, FROM EGG TO ADULT")
        self.assertTrue(r.accepted, f"score={r.score}")

    def test_feeder_insect_husbandry_accepted(self):
        r = self._feeder("FEEDER INSECT KEEPING!")
        self.assertTrue(r.accepted, f"score={r.score}")

    def test_breeding_projects_accepted(self):
        r = self._feeder("Feeder Insect Breeding Plans!")
        self.assertTrue(r.accepted, f"score={r.score}")

    def test_easiest_feeder_insects_to_breed_accepted(self):
        r = self._feeder("Which Feeder Insects are Simple to Breed!!")
        self.assertTrue(r.accepted, f"score={r.score}")

    def test_breed_dubia_roaches_feeder_accepted(self):
        r = self._feeder("How To Breed Dubia Roaches 101 *for small rooms*")
        self.assertTrue(r.accepted, f"score={r.score}")

    def test_unboxing_feeder_insect_colonies_accepted(self):
        r = self._feeder("Unpacking & Housing Feeder Insect Breeding Groups")
        self.assertTrue(r.accepted, f"score={r.score}")

    def test_breed_crickets_accepted(self):
        r = self._feeder("Time to Breed Crickets!")
        self.assertTrue(r.accepted, f"score={r.score}")

    def test_breed_superworms_accepted(self):
        r = self._feeder("How To Breed Superworms, Part 3")
        self.assertTrue(r.accepted, f"score={r.score}")

    def test_top5_insect_feeders_accepted(self):
        r = self._feeder("Four Insect Feeders for Geckos and Frogs")
        self.assertTrue(r.accepted, f"score={r.score}")

    def test_feeder_insect_care_accepted(self):
        r = self._feeder("Feeder Insects - Where To Keep Them? What To Feed? & Which First?")
        self.assertTrue(r.accepted, f"score={r.score}")

    def test_feeder_insect_business_accepted(self):
        r = self._feeder("Feeder Insect Side Project??")
        self.assertTrue(r.accepted, f"score={r.score}")

    def test_breed_isopods_accepted(self):
        r = self._feeder("A Calm Way To Breed Isopods [Starter Notes]")
        self.assertTrue(r.accepted, f"score={r.score}")

    def test_produce_thousands_of_feeder_insects_accepted(self):
        r = self._feeder("Raising HUNDREDS of Feeder Insects for our Geckos")
        self.assertTrue(r.accepted, f"score={r.score}")

    def test_breed_and_raise_crickets_accepted(self):
        r = self._feeder("How to Breed and Keep Crickets Indoors | Cheaper Feeder Insects!")
        self.assertTrue(r.accepted, f"score={r.score}")


# ---------------------------------------------------------------------------
# Compound-word matching: "waxworm" <-> "Wax Worm"
# ---------------------------------------------------------------------------

class TestCompoundWordMatching(unittest.TestCase):
    """
    Invented titles for a case that was once wrongly rejected
    because the keyword is one word but titles split it into two.
    """

    def setUp(self):
        self.cfg = RelevanceConfig(
            enabled=True,
            default_min_score=0.15,
            reject_negative_terms=True,
            profiles={},  # "waxworm" matches no profile — pure keyword scoring
        )

    def _eval(self, title):
        return evaluate_search_relevance(
            make_result(title), keyword="waxworm", rel_cfg=self.cfg,
        )

    def test_compound_keyword_matches_split_title_colony(self):
        r = self._eval("Building A Productive Wax Worm Breeding Box!")
        self.assertTrue(r.accepted, f"score={r.score}")

    def test_compound_keyword_matches_split_title_grow(self):
        r = self._eval("How I Grow Wax Worms")
        self.assertTrue(r.accepted, f"score={r.score}")

    def test_compound_keyword_matches_split_title_breed(self):
        r = self._eval("Let's breed wax worms")
        self.assertTrue(r.accepted, f"score={r.score}")

    def test_compound_keyword_matches_caps_title(self):
        r = self._eval("BREEDING Wax Worms WITHOUT FUSS")
        self.assertTrue(r.accepted, f"score={r.score}")

    def test_compound_keyword_matches_farm(self):
        r = self._eval("Planning a Wax Worm Shelf!")
        self.assertTrue(r.accepted, f"score={r.score}")

    def test_split_keyword_matches_compound_title(self):
        """The reverse direction: 'wax worm' (keyword) vs 'Waxworms' (title)."""
        cfg = self.cfg
        r = evaluate_search_relevance(
            make_result("Best Waxworms Setup Guide"), keyword="wax worm", rel_cfg=cfg,
        )
        self.assertTrue(r.accepted, f"score={r.score}")

    def test_compound_does_not_create_false_dubia_dubai_match(self):
        """Critical safety check: compound matching must never let
        'dubia' match 'dubai' via adjacent-token joins."""
        dubia_profile = RelevanceProfile(
            aliases=["dubia"],
            required_any=["dubia", "blaptica", "roach", "roaches", "cockroach"],
            negative_terms=["dubai", "uae", "travel"],
            min_score=0.2,
        )
        cfg = RelevanceConfig(profiles={"dubia": dubia_profile})
        r = evaluate_search_relevance(
            make_result("Dubai luxury travel destination guide"),
            keyword="dubia", rel_cfg=cfg,
        )
        self.assertFalse(r.accepted)
        self.assertIn("dubai", r.rejected_terms)

    def test_short_compact_keyword_below_min_len_no_compound_match(self):
        """Compound matching only applies when the joined keyword is
        at least min_len (4) chars — protects against noise matches."""
        from app.search_relevance import _prefix_token_match
        # "ab" joined is only 2 chars — should not trigger compound logic
        result = _prefix_token_match("a b", ["abxyz", "abcother"])
        # Falls through to per-token check; "a" and "b" are too short
        # to prefix-match anything, so this should be False
        self.assertFalse(result)


if __name__ == "__main__":
    unittest.main()
