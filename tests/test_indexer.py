"""Tests for app/indexer.py's index_video() embedding-mode branching.

Q&A in chunk
mode never reads whole-video embeddings, so index_video() should skip
store_embedding() and embed chunks directly instead, when
retrieval_granularity == "chunk".
"""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app.db import init_db, transaction
from app.indexer import index_video, reindex_from_output
from app.utils import utc_now


class TestIndexVideoEmbeddingMode(unittest.TestCase):
    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        db_path = Path(self._tmpdir.name) / "test.sqlite"
        self.conn, self.fts5 = init_db(db_path)
        self.global_index = Path(self._tmpdir.name) / "global_index.jsonl"

        now = utc_now()
        with transaction(self.conn):
            self.conn.execute(
                "INSERT INTO videos (video_id, source_type, url, title, channel, status, created_at, updated_at) "
                "VALUES ('vid1', 'youtube', 'https://youtube.com/watch?v=vid1', 'Title', 'Chan', "
                "'DONE_HIGH_CONFIDENCE', ?, ?)",
                (now, now),
            )

        self.output_dir = Path(self._tmpdir.name) / "video1"
        (self.output_dir / "transcripts").mkdir(parents=True)
        (self.output_dir / "notes").mkdir(parents=True)
        (self.output_dir / "transcripts" / "transcript_clean.md").write_text(
            "Dubia roaches breed best at 28-30C with high humidity around 60-70 percent. "
            "Feed them fresh vegetables and a high-protein gut-load twice a week for best results.",
            encoding="utf-8",
        )
        (self.output_dir / "notes" / "summary.md").write_text(
            "Dubia roaches thrive at 28-30C with 60-70% humidity. Regular gut-loading with "
            "fresh vegetables and high-protein feed twice weekly keeps a colony healthy.",
            encoding="utf-8",
        )
        (self.output_dir / "notes" / "key_points.md").write_text(
            "1. Keep humidity around 60-70 percent for best breeding results.\n"
            "2. Maintain enclosure temperature between 28 and 30 degrees Celsius.\n"
            "3. Gut-load with fresh vegetables and high-protein feed twice a week.",
            encoding="utf-8",
        )

    def tearDown(self):
        self.conn.close()
        self._tmpdir.cleanup()

    def test_reindex_limit_counts_only_videos_that_were_indexed(self):
        scan = Path(self._tmpdir.name) / "scan"
        speech = "Mealworms need warm dry bran and a slice of carrot for moisture. " * 5
        for name, text in {"a_silent": "Thank you.", "b_speech": speech, "c_speech": speech}.items():
            (scan / name / "transcripts").mkdir(parents=True)
            (scan / name / "metadata.json").write_text(f'{{"video_id": "{name}"}}', encoding="utf-8")
            (scan / name / "transcripts" / "transcript_clean.md").write_text(text, encoding="utf-8")
        found = reindex_from_output(self.conn, self.fts5, scan, self.global_index, limit=1)
        self.assertEqual(found, (1, 0))
        rows = self.conn.execute("SELECT video_id FROM knowledge_index").fetchall()
        self.assertEqual(len(rows), 1)
        self.assertIn(rows[0][0], ("b_speech", "c_speech"))
        reindex_from_output(self.conn, self.fts5, scan, self.global_index)
        self.assertEqual(self.conn.execute("SELECT COUNT(*) FROM knowledge_index").fetchone()[0], 2)

    def test_video_mode_calls_store_embedding_not_chunks(self):
        with patch("app.embeddings.store_embedding") as mock_store, \
             patch("app.embeddings.store_chunk_embeddings") as mock_chunks:
            index_video(
                self.conn, self.fts5, "vid1", "Title", "Chan",
                self.output_dir, self.global_index,
                vec_available=True, retrieval_granularity="video",
            )
            mock_store.assert_called_once()
            mock_chunks.assert_not_called()

    def test_chunk_mode_calls_store_chunk_embeddings_not_video(self):
        with patch("app.embeddings.store_embedding") as mock_store, \
             patch("app.embeddings.store_chunk_embeddings") as mock_chunks:
            index_video(
                self.conn, self.fts5, "vid1", "Title", "Chan",
                self.output_dir, self.global_index,
                vec_available=True, retrieval_granularity="chunk",
            )
            mock_store.assert_not_called()
            mock_chunks.assert_called_once()
            # Chunked text should come from summary.md + key_points.md, not the transcript
            call_kwargs = mock_chunks.call_args
            chunks_arg = call_kwargs.args[2] if len(call_kwargs.args) > 2 else call_kwargs.kwargs.get("chunks")
            chunked_text = " ".join(c[2] for c in chunks_arg)
            self.assertIn("thrive", chunked_text)
            self.assertIn("breeding results", chunked_text)
            self.assertNotIn("Dubia roaches breed best", chunked_text)  # transcript wording, not notes wording

    def test_chunk_mode_no_embedding_call_when_vec_unavailable(self):
        with patch("app.embeddings.store_embedding") as mock_store, \
             patch("app.embeddings.store_chunk_embeddings") as mock_chunks:
            index_video(
                self.conn, self.fts5, "vid1", "Title", "Chan",
                self.output_dir, self.global_index,
                vec_available=False, retrieval_granularity="chunk",
            )
            mock_store.assert_not_called()
            mock_chunks.assert_not_called()

    def test_default_granularity_is_video_mode(self):
        """Callers that don't pass retrieval_granularity keep the old behavior."""
        with patch("app.embeddings.store_embedding") as mock_store, \
             patch("app.embeddings.store_chunk_embeddings") as mock_chunks:
            index_video(
                self.conn, self.fts5, "vid1", "Title", "Chan",
                self.output_dir, self.global_index,
                vec_available=True,
            )
            mock_store.assert_called_once()
            mock_chunks.assert_not_called()


if __name__ == "__main__":
    unittest.main()
