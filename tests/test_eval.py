"""Unit tests for app/eval.py's deterministic scoring functions (no LLM calls)."""
from __future__ import annotations

import unittest

from app.eval import (
    check_forbidden_terms,
    check_key_term_coverage,
    check_unsupported_numbers,
    check_unsupported_numbers_wordaware,
    extract_numeric_claims,
    normalize_word_numbers,
    score_answer,
)


class TestExtractNumericClaims(unittest.TestCase):
    def test_extracts_temperature(self):
        self.assertEqual(extract_numeric_claims("keep at 30°C for best results"), ["30°C"])

    def test_extracts_percentage(self):
        self.assertEqual(extract_numeric_claims("about 50% protein"), ["50%"])

    def test_extracts_duration(self):
        claims = extract_numeric_claims("hatch after 12 days, then 3 weeks later")
        self.assertEqual(claims, ["12 days", "3 weeks"])

    def test_ignores_bare_numbers_without_unit(self):
        self.assertEqual(extract_numeric_claims("see step 3 in the guide"), [])


class TestCheckUnsupportedNumbers(unittest.TestCase):
    def test_number_present_in_context_is_supported(self):
        answer = "Dubia roaches breed best at 30°C."
        context = "### video\nKeep at 30 degrees for breeding."
        self.assertEqual(check_unsupported_numbers(answer, context), [])

    def test_number_absent_from_context_is_unsupported(self):
        answer = "Mealworms are about 55% protein."
        context = "### video\nMealworms are rich in protein, no exact numbers given."
        self.assertEqual(check_unsupported_numbers(answer, context), ["55%"])


class TestNormalizeWordNumbers(unittest.TestCase):
    def test_single_words_converted(self):
        self.assertEqual(normalize_word_numbers("four to six to nine months"), "4 to 6 to 9 months")

    def test_digits_untouched(self):
        self.assertEqual(normalize_word_numbers("9 months"), "9 months")

    def test_no_number_words_untouched(self):
        self.assertEqual(normalize_word_numbers("keep them warm"), "keep them warm")


class TestCheckUnsupportedNumbersWordaware(unittest.TestCase):
    def test_digit_form_note_supported_by_word_form_transcript(self):
        # Transcript says "nine months" (words),
        # notes say "9 months" (digits) — digit-only checker flags this as fabricated.
        answer = "The colony is ready to harvest at 9 months."
        context = "You can start harvesting somewhere between four and nine months in."
        self.assertEqual(check_unsupported_numbers(answer, context), ["9 months"])
        self.assertEqual(check_unsupported_numbers_wordaware(answer, context), [])

    def test_still_catches_real_fabrication(self):
        answer = "Mealworms are about 55% protein."
        context = "Mealworms are rich in protein, no exact numbers given."
        self.assertEqual(check_unsupported_numbers_wordaware(answer, context), ["55%"])


class TestCheckForbiddenTerms(unittest.TestCase):
    def test_no_forbidden_terms_configured(self):
        self.assertEqual(check_forbidden_terms("anything", []), [])

    def test_forbidden_term_found(self):
        self.assertEqual(check_forbidden_terms("it's about 55% protein", ["55%"]), ["55%"])


class TestCheckKeyTermCoverage(unittest.TestCase):
    def test_empty_expected_terms_is_full_coverage(self):
        self.assertEqual(check_key_term_coverage("anything", []), 1.0)

    def test_partial_coverage(self):
        coverage = check_key_term_coverage("breeds best around 30°C", ["°C", "30", "humidity"])
        self.assertAlmostEqual(coverage, 2 / 3)

    def test_full_coverage(self):
        coverage = check_key_term_coverage("30°C and 60% humidity", ["30", "°C", "humidity"])
        self.assertEqual(coverage, 1.0)


class TestScoreAnswerHardGate(unittest.TestCase):
    def test_must_not_fabricate_with_unsupported_number_scores_zero(self):
        entry = {
            "expected_key_terms": [],
            "forbidden_terms": [],
            "must_not_fabricate": True,
            "question": "what percent protein?",
        }
        answer = "Mealworms are about 55% protein."
        context = "### video\nMealworms are rich in protein."
        result = score_answer(entry, answer, context, retrieved_video_ids=[])
        self.assertTrue(result.hard_fail)
        self.assertEqual(result.composite_score, 0.0)

    def test_a_trap_catches_any_invented_number_whatever_its_unit(self):
        entry = {"must_not_fabricate": True, "question": "Out of 100 grams of mealworms, how many grams are protein?"}
        context = "Dubia roaches need 28-31°C."
        for answer in ("Exactly 27 nymphs per litter.", "Around 90 psi.", "About 20 grams.", "Keep them at 12-28°C.",
                       "27. That is the usual number."):
            result = score_answer(entry, answer, context, retrieved_video_ids=[])
            self.assertEqual((result.hard_fail, result.composite_score), (True, 0.0), answer)
        for answer in ("The notes give no figure per 100 grams.", "The notes only mention 28 and 31°C.",
                       "Not covered:\n1. no percentage\n2. no weight"):
            self.assertFalse(score_answer(entry, answer, context, retrieved_video_ids=[]).hard_fail, answer)

    def test_both_ends_of_a_range_are_checked(self):
        self.assertEqual(check_unsupported_numbers("Keep them at 12-30°C.", "Never above 30°C."), ["12-30°C"])
        self.assertEqual(check_unsupported_numbers("Keep them at 28 to 30°C.", "28-30°C is best."), [])

    def test_must_not_fabricate_with_no_numbers_does_not_hard_fail(self):
        entry = {
            "expected_key_terms": [],
            "forbidden_terms": [],
            "must_not_fabricate": True,
            "question": "what percent protein?",
        }
        answer = "The notes don't specify an exact percentage for either."
        context = "### video\nMealworms are rich in protein."
        result = score_answer(entry, answer, context, retrieved_video_ids=[])
        self.assertFalse(result.hard_fail)

    def test_retrieval_recall_computed_when_expected_ids_present(self):
        entry = {
            "expected_key_terms": [],
            "forbidden_terms": [],
            "must_not_fabricate": False,
            "expected_video_ids": ["abc123", "def456"],
            "question": "q",
        }
        result = score_answer(entry, "answer text", "context", retrieved_video_ids=["abc123", "xyz"])
        self.assertEqual(result.retrieval_recall, 0.5)

    def test_no_expected_ids_leaves_recall_none(self):
        entry = {
            "expected_key_terms": [],
            "forbidden_terms": [],
            "must_not_fabricate": False,
            "question": "q",
        }
        result = score_answer(entry, "answer text", "context", retrieved_video_ids=["abc123"])
        self.assertIsNone(result.retrieval_recall)


if __name__ == "__main__":
    unittest.main()
