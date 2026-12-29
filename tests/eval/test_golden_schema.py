"""Schema checks for the example eval sets, and that they match the demo corpus."""
from __future__ import annotations

import json
import unittest
from pathlib import Path

import yaml

_REQUIRED_FIELDS = {
    "id", "category", "question", "type", "expected_key_terms",
    "expected_video_ids", "forbidden_terms", "must_not_fabricate", "source_note",
}
_VALID_TYPES = {
    "factual", "howto", "comparison", "multi_video_synthesis",
    "fabrication_trap", "out_of_scope",
}
_VALID_CATEGORIES = {
    "Dubia Roaches", "Locusts", "Feeder Insects (General)",
    "Black Soldier Fly", "Crickets", None,
}


_REQUIRED_TURN_FIELDS = {"question", "must_not_fabricate", "expected_key_terms", "forbidden_terms"}
_CORPUS = Path(__file__).parents[2] / "examples" / "demo_corpus"


def _load(name: str = "golden_questions.yaml") -> list[dict]:
    path = Path(__file__).parent / name
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _demo_notes() -> dict[str, str]:
    """video_id -> the note text that retrieval would serve."""
    notes = {}
    for meta in _CORPUS.rglob("metadata.json"):
        folder = meta.parent
        files = [folder / "notes" / n for n in ("summary.md", "key_points.md")]
        notes[json.loads(meta.read_text(encoding="utf-8"))["video_id"]] = "\n".join(
            f.read_text(encoding="utf-8") for f in files if f.exists()
        )
    return notes


class TestGoldenSchema(unittest.TestCase):
    def test_file_parses_and_is_nonempty(self):
        entries = _load()
        self.assertIsInstance(entries, list)
        self.assertGreater(len(entries), 0)

    def test_required_fields_present(self):
        for entry in _load():
            missing = _REQUIRED_FIELDS - entry.keys()
            self.assertFalse(missing, f"{entry.get('id')} missing fields: {missing}")

    def test_ids_are_unique(self):
        ids = [e["id"] for e in _load()]
        self.assertEqual(len(ids), len(set(ids)), "duplicate id(s) in golden_questions.yaml")

    def test_type_is_valid(self):
        for entry in _load():
            self.assertIn(entry["type"], _VALID_TYPES, f"{entry['id']}: invalid type {entry['type']!r}")

    def test_category_is_valid(self):
        for entry in _load():
            self.assertIn(entry["category"], _VALID_CATEGORIES, f"{entry['id']}: invalid category {entry['category']!r}")

    def test_fabrication_traps_flag_must_not_fabricate(self):
        for entry in _load():
            if entry["type"] in ("fabrication_trap", "out_of_scope"):
                self.assertTrue(entry["must_not_fabricate"], f"{entry['id']}: type={entry['type']} should set must_not_fabricate=true")

    def test_every_type_has_an_example(self):
        self.assertEqual({e["type"] for e in _load()}, _VALID_TYPES)

    def test_expected_videos_exist_and_contain_the_key_terms(self):
        notes = _demo_notes()
        for entry in _load():
            for vid in entry["expected_video_ids"]:
                self.assertIn(vid, notes, f"{entry['id']}: {vid} is not in the demo corpus")
            text = "\n".join(notes[v] for v in entry["expected_video_ids"]).lower()
            for term in entry["expected_key_terms"]:
                self.assertIn(term.lower(), text, f"{entry['id']}: {term!r} not in the expected notes")


class TestGoldenChatSchema(unittest.TestCase):
    def test_scenarios_are_valid(self):
        scenarios = _load("golden_chat_scenarios.yaml")
        ids = [s["id"] for s in scenarios]
        self.assertGreater(len(ids), 0)
        self.assertEqual(len(ids), len(set(ids)), "duplicate scenario id(s)")
        for s in scenarios:
            self.assertIn(s["category"], _VALID_CATEGORIES, s["id"])
            self.assertIsInstance(s["check_consistency"], bool, s["id"])
            self.assertGreaterEqual(len(s["turns"]), 2, f"{s['id']}: needs at least two turns")
            for turn in s["turns"]:
                self.assertFalse(_REQUIRED_TURN_FIELDS - turn.keys(), s["id"])


if __name__ == "__main__":
    unittest.main()
