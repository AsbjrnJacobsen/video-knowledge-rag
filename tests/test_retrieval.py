"""Tests for app/retrieval.py on the invented demo corpus. No network, no LLM:
the embedding calls are replaced with fixed results."""

import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app.config import Config
from app.db import init_db
from app.embeddings import init_vec, store_chunk_embeddings, vec_search_chunks
from app.indexer import reindex_from_output
from app.retrieval import gather_context

CORPUS = Path(__file__).parents[1] / "examples" / "demo_corpus"


class TestGatherContext(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        tmp = Path(self._tmp.name)
        self.conn, self.fts5 = init_db(tmp / "test.sqlite")
        reindex_from_output(self.conn, self.fts5, CORPUS, tmp / "global_index.jsonl")
        self.cfg = Config(retrieval_granularity="chunk", qa_chunk_max_distance=0.7,
                          qa_chunk_content="notes", ask_notes_top_k=3)

    def tearDown(self):
        self.conn.close()
        self._tmp.cleanup()

    def _ids(self, question, chunk_hits=None, **cfg):
        for k, v in cfg.items():
            setattr(self.cfg, k, v)
        with patch("app.embeddings.vec_search_chunks", return_value=chunk_hits or []), \
             patch("app.embeddings.vec_search", return_value=[]):
            return gather_context(self.conn, chunk_hits is not None, self.cfg, question,
                                  fts5_available=self.fts5).video_ids

    def test_silent_clip_is_not_indexed(self):
        ids = {r[0] for r in self.conn.execute("SELECT video_id FROM knowledge_index")}
        self.assertEqual(len(ids), 8)
        self.assertNotIn("demo0000009", ids)

    def test_keyword_only_when_vector_search_is_off(self):
        self.assertEqual(self._ids("How do I stop cricket die-offs?")[0], "demo0000008")

    def test_keyword_only_when_embeddings_are_unreachable(self):
        # vec is enabled, but the embedding server returned nothing
        self.assertEqual(self._ids("How do I stop cricket die-offs?", chunk_hits=[])[0], "demo0000008")

    def test_vector_hit_outranks_keyword_hit(self):
        # Same rank in both lists: the vector side has the smaller offset, so it weighs more.
        hits = [("demo0000006", 0, "text", 0.30)]
        self.assertEqual(self._ids("How do I stop cricket die-offs?", hits)[0], "demo0000006")

    def test_far_chunks_are_dropped_by_the_distance_gate(self):
        hits = [("demo0000006", 0, "text", 0.95)]
        self.assertNotIn("demo0000006", self._ids("How do I stop cricket die-offs?", hits))
        self.assertIn("demo0000006", self._ids("How do I stop cricket die-offs?", hits,
                                               qa_chunk_max_distance=0.0))

    def test_distances_are_euclidean_on_unit_vectors(self):
        # Documents the unit of qa_chunk_max_distance. sqlite-vec's default is L2, not cosine,
        # and on the unit vectors Ollama returns, L2 = sqrt(2 * cosine distance).
        self.assertTrue(init_vec(self.conn))
        cosines = {"demo0000001": 0.95, "demo0000002": 0.755, "demo0000003": 0.5}
        for vid, cos in cosines.items():
            unit = [cos, math.sqrt(1 - cos * cos)] + [0.0] * 766
            with patch("app.embeddings._embed_batch", return_value=[unit]):
                store_chunk_embeddings(self.conn, vid, [(0, 4, "text")], "model", "http://localhost")
        with patch("app.embeddings._embed", return_value=[1.0] + [0.0] * 767):
            hits = vec_search_chunks(self.conn, "q", "model", "http://localhost")
        self.assertEqual([h[0] for h in hits], sorted(cosines, key=cosines.get, reverse=True))
        for vid, _idx, _text, distance in hits:
            self.assertAlmostEqual(distance, math.sqrt(2 * (1 - cosines[vid])), places=4)
        self.assertAlmostEqual(hits[1][3], 0.7, places=4)  # the configured limit: cosine distance 0.245

    def test_context_budget_is_respected(self):
        self.cfg.qa_context_max_chars = 200
        ctx = gather_context(self.conn, False, self.cfg, "dubia breeding temperature",
                             fts5_available=self.fts5)
        self.assertLessEqual(sum(len(p) for p in ctx.parts), 200)


if __name__ == "__main__":
    unittest.main()
