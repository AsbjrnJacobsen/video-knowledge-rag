"""Replacing embeddings: a failure must never cost the vectors that already work."""

import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app import embeddings
from app.db import init_db

GOOD = [1.0] + [0.0] * 767
WRONG_SIZE = [1.0] * 1024  # what another embedding model could return
CHUNKS = [(0, 5, "first"), (5, 11, "second")]


class TestFailedReplacement(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.conn, _ = init_db(Path(self._tmp.name) / "test.sqlite")
        self.assertTrue(embeddings.init_vec(self.conn))
        self.assertTrue(self._store_note(GOOD))
        self.assertEqual(self._store_chunks([GOOD, GOOD]), 2)
        self.before = self._rows()

    def tearDown(self):
        self.conn.close()
        self._tmp.cleanup()

    def _store_note(self, vector):
        with patch.object(embeddings, "_embed", return_value=vector):
            return embeddings.store_embedding(self.conn, "v", "text", "model", "http://localhost")

    def _store_chunks(self, vectors):
        with patch.object(embeddings, "_embed_batch", return_value=vectors):
            return embeddings.store_chunk_embeddings(self.conn, "v", CHUNKS, "model", "http://localhost")

    def _rows(self):
        self.conn.commit()  # the pipeline commits later, whatever happened here
        return {t: [r[0] for r in self.conn.execute(f"SELECT rowid FROM {t} ORDER BY rowid")]
                for t in ("note_embeddings", "vec_notes", "chunk_embeddings", "vec_chunks")}

    def test_wrong_size_vectors_are_refused(self):
        self.assertFalse(self._store_note(WRONG_SIZE))
        self.assertEqual(self._store_chunks([WRONG_SIZE, WRONG_SIZE]), 0)
        self.assertEqual(self._rows(), self.before)

    def test_an_incomplete_set_does_not_replace_a_complete_one(self):
        self.assertEqual(self._store_chunks([GOOD, None]), 0)  # server lost half way
        self.assertEqual(self._rows(), self.before)

    def test_an_incomplete_first_set_is_not_stored(self):
        # Half a set would count as done, and embed-chunks would never look at the video again.
        with patch.object(embeddings, "_embed_batch", return_value=[GOOD, None]):
            stored = embeddings.store_chunk_embeddings(self.conn, "new", CHUNKS, "model", "http://localhost")
        self.assertEqual(stored, 0)
        self.assertEqual(self._rows(), self.before)

    def test_a_failed_insert_is_rolled_back(self):
        with patch.object(embeddings, "_pack", return_value=b"not a vector"):
            for store in (lambda: self._store_note(GOOD), lambda: self._store_chunks([GOOD, GOOD])):
                with self.assertRaises(sqlite3.OperationalError):
                    store()
        self.assertEqual(self._rows(), self.before)


if __name__ == "__main__":
    unittest.main()
