"""Tests for the content-quality helpers used to keep near-empty transcripts
and LLM "no content" disclaimers out of the search/embedding index."""

import unittest

from app.utils import (
    annotate_celsius_conversions,
    annotate_fahrenheit_conversions,
    has_real_transcript,
    is_placeholder_note,
    real_content_length,
)


class TestRealContentLength(unittest.TestCase):
    def test_strips_transcript_header(self):
        text = "# Clean Transcript\n\n*Source: Whisper transcription*\n\n---\n\n"
        self.assertEqual(real_content_length(text), 0)

    def test_strips_bracketed_tags(self):
        text = "[MUSIC PLAYING] [MUSIC PLAYING] (upbeat music)"
        self.assertEqual(real_content_length(text), 0)

    def test_keeps_real_prose(self):
        text = "Dubia roaches breed best at 27-32C with high humidity."
        self.assertEqual(real_content_length(text), len(text))


class TestHasRealTranscript(unittest.TestCase):
    def test_whisper_hallucination_fragment_rejected(self):
        text = "# Clean Transcript\n\n*Source: Whisper transcription*\n\n---\n\nThank you. Thank you. Thank you.\n"
        self.assertFalse(has_real_transcript(text))

    def test_real_transcript_accepted(self):
        text = (
            "# Clean Transcript\n\n*Source: YouTube manual captions*\n\n---\n\n"
            "Today I'm going to show you how to set up a dubia roach colony bin, "
            "including substrate, temperature, and feeding schedule."
        )
        self.assertTrue(has_real_transcript(text))

    def test_repeated_foreign_tag_rejected(self):
        # Modelled on a real failure: Whisper couldn't
        # transcribe the audio at all and emitted only repeated "[FOREIGN]"
        # placeholder tags with ">>" speaker-turn markers between them. The
        # bracket tags get stripped correctly, but enough repeated ">>"
        # markers accumulate past the old char-only threshold — this is
        # exactly why a word-count gate was added alongside the char gate.
        text = (
            "# Clean Transcript\n\n*Source: Whisper transcription*\n\n---\n\n"
            + (">> [FOREIGN] " * 60)
        )
        self.assertFalse(has_real_transcript(text))

    def test_non_latin_script_short_transcript_accepted(self):
        # The word-count gate must not be Latin-script-only, or it would
        # wrongly reject genuine non-English transcripts — the exact content
        # this whole check exists to keep. \w is Unicode-aware.
        text = (
            "# Clean Transcript\n\n*Source: Whisper transcription*\n\n---\n\n"
            "这是一段关于蟋蟀养殖的视频。温度应保持在二十五到三十度之间，湿度需要适中。"
            "喂食方面建议每天提供新鲜蔬菜，并保持水源清洁。繁殖时需要单独的容器和适当的产卵基质，避免过度拥挤。"
        )
        self.assertTrue(has_real_transcript(text))


class TestIsPlaceholderNote(unittest.TestCase):
    def test_empty_is_placeholder(self):
        self.assertTrue(is_placeholder_note(""))
        self.assertTrue(is_placeholder_note("   "))

    def test_no_content_disclaimer_is_placeholder(self):
        text = "*No key points — visual-only or silent video with no spoken content.*"
        self.assertTrue(is_placeholder_note(text))

    def test_real_note_is_not_placeholder(self):
        text = (
            "1. Waxworms need a temperature of 30C to develop.\n"
            "2. Males live longer than females after emerging from pupation.\n"
            "3. Remove dead moths to prevent contamination of the culture.\n"
        )
        self.assertFalse(is_placeholder_note(text))


class TestAnnotateFahrenheitConversions(unittest.TestCase):
    def test_single_value(self):
        out = annotate_fahrenheit_conversions("keep it at 86°F for best results")
        self.assertIn("86°F [=30°C]", out)

    def test_range(self):
        out = annotate_fahrenheit_conversions("a range of 80-90°F is ideal")
        self.assertIn("80-90°F [=27-32°C]", out)

    def test_spelled_out_fahrenheit(self):
        out = annotate_fahrenheit_conversions("keep it at 90 degrees Fahrenheit")
        self.assertIn("[=32°C]", out)

    def test_celsius_untouched(self):
        text = "should be around 30°C, not too hot"
        self.assertEqual(annotate_fahrenheit_conversions(text), text)


class TestAnnotateCelsiusConversions(unittest.TestCase):
    def test_single_value(self):
        out = annotate_celsius_conversions("keep it at 25°C for best results")
        self.assertIn("25°C [=77°F]", out)

    def test_range_with_hyphen(self):
        out = annotate_celsius_conversions("a range of 27-32°C is ideal")
        self.assertIn("27-32°C [=81-90°F]", out)

    def test_range_with_to(self):
        # The case that exposed the bug this fix addresses
        # (see docstring): "20 to 25°C" using "to" as the separator, not "-".
        out = annotate_celsius_conversions("temperature should be 20 to 25°C for breeding")
        self.assertIn("20 to 25°C [=68-77°F]", out)

    def test_range_converts_both_bounds_independently(self):
        # Regression guard for the actual bug: a model once wrote "20 to
        # 25°C [77 to 77°F]" — duplicating the upper bound's converted value
        # instead of converting the lower bound separately. The pre-computed
        # annotation must give the correct, distinct value for each bound.
        out = annotate_celsius_conversions("20 to 25°C")
        self.assertIn("[=68-77°F]", out)
        self.assertNotIn("[=77-77°F]", out)

    def test_spelled_out_celsius(self):
        out = annotate_celsius_conversions("keep it at 32 degrees Celsius")
        self.assertIn("[=90°F]", out)

    def test_fahrenheit_untouched(self):
        text = "should be around 86°F, not too hot"
        self.assertEqual(annotate_celsius_conversions(text), text)

    def test_bare_degrees_no_unit_marker_untouched(self):
        # Foreign-language / unit-ambiguous transcripts ("20 a 25 grados")
        # have no explicit °C/°F marker at all — deliberately NOT annotated,
        # since guessing the unit could bake a wrong value into the prompt as
        # asserted ground truth (worse than the model's own uncertain guess).
        text = "la temperatura ideal es de 20 a 25 grados"
        self.assertEqual(annotate_celsius_conversions(text), text)


class TestTemperatureEdgeCases(unittest.TestCase):
    def test_minus_decimals_and_ranges(self):
        for text, note in {
            "-10°C": "[=14°F]",
            "−5 °C": "[=23°F]",               # typographic minus
            "27.5°C": "[=82°F]",
            "27,5°C": "[=82°F]",              # decimal comma
            "24.5-27.5°C": "[=76-82°F]",
            "20–25°C": "[=68-77°F]",          # en dash
            "-10 to -5°C": "[=14-23°F]",
            "sub-10°C": "[=50°F]",            # a hyphen, not a minus
        }.items():
            with self.subTest(text):
                self.assertEqual(annotate_celsius_conversions(f"at {text}, always"), f"at {text} {note}, always")
        for text, note in {
            "98.6°F": "[=37°C]",
            "80 to 90°F": "[=27-32°C]",
            "-20 to -10°F": "[=-29 to -23°C]",
        }.items():
            with self.subTest(text):
                self.assertEqual(annotate_fahrenheit_conversions(f"at {text}, always"), f"at {text} {note}, always")

    def test_the_tail_of_a_longer_number_is_not_a_temperature(self):
        for text in ("1000°C", "1,000°C"):
            self.assertEqual(annotate_celsius_conversions(text), text)

    def test_running_both_twice_changes_nothing(self):
        both = lambda t: annotate_celsius_conversions(annotate_fahrenheit_conversions(t))
        once = both("80-90°F by day, 25°C at night, never -5 to 0°C")
        self.assertEqual(once, "80-90°F [=27-32°C] by day, 25°C [=77°F] at night, never -5 to 0°C [=23-32°F]")
        self.assertEqual(both(once), once)


if __name__ == "__main__":
    unittest.main()
