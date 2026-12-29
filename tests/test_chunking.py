"""Tests for chunk-level embedding support (retrieval_granularity: chunk)."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app.config import Config
from app.db import init_db
from app.embeddings import chunk_text
from app.retrieval import gather_context


class TestChunkText(unittest.TestCase):
    def test_empty_and_whitespace(self):
        self.assertEqual(chunk_text(""), [])
        self.assertEqual(chunk_text("   \n\n  "), [])

    def test_short_text_single_chunk(self):
        chunks = chunk_text("dubia roaches need 25-32C to breed")
        self.assertEqual(len(chunks), 1)
        start, end, piece = chunks[0]
        self.assertEqual(start, 0)
        self.assertEqual(piece, "dubia roaches need 25-32C to breed")

    def test_long_text_overlaps(self):
        text = ("word " * 60 + ". ") * 20  # ~6000 chars, sentence boundaries present
        chunks = chunk_text(text, chunk_size=1000, overlap=150)
        self.assertGreater(len(chunks), 3)
        for i in range(1, len(chunks)):
            prev_end = chunks[i - 1][1]
            cur_start = chunks[i][0]
            # each chunk starts before the previous one ended (overlap), never after
            self.assertLessEqual(cur_start, prev_end)
        # full coverage: last chunk reaches the end of the text
        self.assertEqual(chunks[-1][1], len(text))

    def test_prefers_sentence_boundary(self):
        # a break point exists in the back half of the window -> chunk should end there
        text = "a" * 700 + ". " + "b" * 700
        chunks = chunk_text(text, chunk_size=1000, overlap=100)
        self.assertEqual(chunks[0][2], "a" * 700 + ".")

    def test_no_boundary_hard_split(self):
        text = "a" * 2500  # no sentence/paragraph breaks at all
        chunks = chunk_text(text, chunk_size=1000, overlap=100)
        self.assertEqual(chunks[0][1], 1000)
        self.assertEqual(chunks[-1][1], 2500)

    def test_offsets_match_text(self):
        text = "Paragraph one about locusts.\n\n" + ("Locusts need heat. " * 100)
        for start, end, piece in chunk_text(text):
            self.assertEqual(piece, text[start:end].strip())


class TestChunkCollapse(unittest.TestCase):
    """The per-video collapse in gather_context's chunk branch, run through gather_context."""

    def _gather(self, hits):
        """hits: [(video_id, chunk_index, text, distance)] as vec_search_chunks returns them."""
        with tempfile.TemporaryDirectory() as tmp:
            conn, _ = init_db(Path(tmp) / "test.sqlite")
            for vid in {h[0] for h in hits}:
                conn.execute("INSERT INTO videos (video_id, title, output_folder) VALUES (?, ?, ?)",
                             (vid, vid, tmp))
            conn.commit()
            cfg = Config(retrieval_granularity="chunk", qa_chunk_content="excerpt", ask_notes_top_k=5)
            # An empty index: only the vector side can produce hits
            with patch("app.embeddings.vec_search_chunks", return_value=hits):
                ctx = gather_context(conn, True, cfg, "question")
            conn.close()
            return ctx

    def test_video_is_ranked_by_its_best_chunk(self):
        ctx = self._gather([
            ("vidA", 0, "far", 0.9), ("vidB", 1, "middle", 0.5), ("vidA", 3, "close", 0.2),
        ])
        self.assertEqual(ctx.video_ids, ["vidA", "vidB"])

    def test_excerpt_is_the_three_best_chunks_in_source_order(self):
        ctx = self._gather([
            ("vidA", 5, "middle section", 0.1), ("vidA", 7, "later section", 0.2),
            ("vidA", 2, "early section", 0.3), ("vidA", 0, "worst match", 0.6),
        ])
        self.assertEqual(ctx.parts, [
            "### vidA\nearly section\n[...]\nmiddle section\n[...]\nlater section"
        ])


if __name__ == "__main__":
    unittest.main()
