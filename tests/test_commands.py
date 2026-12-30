"""Command-line behaviour: commands that must not touch, delete or call more than they say."""

import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import yaml

from app import main
from app.db import init_db
from app.embeddings import _pack, init_vec
from app.queue_manager import claim_next_job, count_all_records, update_job_status


class CommandTestBase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.cfg_file = self.tmp / "config.yaml"
        self.cfg_file.write_text("output_dir: output\ntemp_dir: temp\ndatabase_path: test.sqlite\n"
                                 "ignore_environment: true\n",
                                 encoding="utf-8")
        self.conn, self.fts5 = init_db(self.tmp / "test.sqlite")

    def tearDown(self):
        if main._state is not None:
            main._state.conn.close()
            main._state = None
        self.conn.close()
        self._tmp.cleanup()

    def _run(self, *argv, answer=None):
        """Run one command the way the shell does. Returns what it printed."""
        out = io.StringIO()
        with patch("sys.argv", ["app.main", "--config", str(self.cfg_file), *argv]), \
             patch("app.main.setup_logging"), \
             patch("builtins.input", return_value=answer) as asked, \
             contextlib.redirect_stdout(out):
            main.main()
        self.asked = asked.call_args[0][0] if asked.called else None
        return out.getvalue()

    def _add(self, video_id, status, keyword=None):
        self.conn.execute("INSERT INTO videos (video_id, title) VALUES (?, ?)", (video_id, video_id))
        self.conn.execute("INSERT INTO jobs (video_id, status) VALUES (?, ?)", (video_id, status))
        if keyword:
            self.conn.execute("INSERT INTO video_keywords (video_id, keyword) VALUES (?, ?)",
                              (video_id, keyword))
        self.conn.commit()

    def _status(self, video_id):
        row = self.conn.execute("SELECT status FROM jobs WHERE video_id = ?", (video_id,)).fetchone()
        return row and row[0]


class TestImportedVideos(CommandTestBase):
    def test_folders_from_another_machine_show_up_everywhere(self):
        """reindex-all is made for this. The search found them, but the front page and export said there were none."""
        folder = self.tmp / "output" / "Opdigtet"
        (folder / "transcripts").mkdir(parents=True)
        (folder / "metadata.json").write_text('{"video_id": "copied00001", "title": "Copied"}', encoding="utf-8")
        (folder / "transcripts" / "transcript_clean.md").write_text("Crickets need dry egg cartons. " * 20, encoding="utf-8")

        self.assertIn("1 newly indexed", self._run("reindex-all"))
        self.assertNotIn("No processed videos", self._run("export"))
        self.assertEqual(self.conn.execute("SELECT video_id, status FROM jobs").fetchall()[0][:],
                         ("copied00001", "DONE_HIGH_CONFIDENCE"))

    def test_videos_indexed_before_this_was_fixed_are_repaired(self):
        self.conn.execute("INSERT INTO videos (video_id, title) VALUES ('older000001', 'Older')")
        self.conn.execute("INSERT INTO knowledge_index (video_id, text) VALUES ('older000001', 'transcript')")
        self.conn.commit()
        self._run("reindex-all")
        self.assertNotIn("No processed videos", self._run("export"))

    def test_a_job_that_already_exists_keeps_its_status(self):
        folder = self.tmp / "output" / "Opdigtet"
        (folder / "transcripts").mkdir(parents=True)
        (folder / "metadata.json").write_text('{"video_id": "copied00001", "title": "Copied"}', encoding="utf-8")
        (folder / "transcripts" / "transcript_clean.md").write_text("Crickets need dry egg cartons. " * 20, encoding="utf-8")
        self._add("copied00001", "QUEUED")
        self.conn.commit()
        self._run("reindex-all")
        self.assertEqual(self.conn.execute("SELECT status FROM jobs").fetchone()[0], "QUEUED")


class TestVideoMarkedNotUseful(CommandTestBase):
    def test_process_by_id_says_so_and_leaves_it(self):
        self._add("unwanted001", "QUEUED")
        self.conn.commit()
        self._run("mark-not-useful", "unwanted001")
        with patch("app.processor._process_one_job") as work:
            out = self._run("process", "--video-id", "unwanted001")
        work.assert_not_called()
        self.assertIn("mark-useful unwanted001", out)
        self.assertEqual(self.conn.execute("SELECT status FROM jobs").fetchone()[0], "QUEUED")


class TestEmbedChunks(CommandTestBase):
    def test_videos_without_notes_do_not_use_up_the_limit(self):
        """The first ones had no notes, were skipped, and were picked again on every run."""
        for number in range(4):
            video_id, folder = f"video{number}", self.tmp / "output" / f"video{number}"
            self._add(video_id, "DONE_HIGH_CONFIDENCE")
            self.conn.execute("UPDATE videos SET output_folder = ? WHERE video_id = ?", (str(folder), video_id))
            self.conn.execute("INSERT INTO knowledge_index (video_id, text) VALUES (?, 'transcript')", (video_id,))
            if number >= 2:
                (folder / "notes").mkdir(parents=True)
                (folder / "notes" / "summary.md").write_text("Locusts like it warm and dry. " * 10, encoding="utf-8")
        self.conn.commit()
        with patch("app.embeddings.store_chunk_embeddings", return_value=1) as store:
            out = self._run("embed-chunks", "--source", "notes", "--limit", "1")
        self.assertEqual([call.args[1] for call in store.call_args_list], ["video2"], out)
        with patch("app.embeddings.store_chunk_embeddings", return_value=1) as store:
            self._run("embed-chunks", "--source", "notes", "--limit", "-1")  # as in SQLite: no limit
        self.assertEqual(store.call_count, 2)

    def test_a_video_that_is_deleted_during_the_run_is_passed_over(self):
        for number in range(3):
            self._add(f"video{number}", "DONE_HIGH_CONFIDENCE")
            self.conn.execute("INSERT INTO knowledge_index (video_id, text) VALUES (?, 'transcript')", (f"video{number}",))
        self.conn.commit()

        def store(conn, video_id, *args, **kwargs):
            conn.execute("DELETE FROM knowledge_index WHERE video_id = 'video1'")
            conn.commit()
            return 1

        with patch("app.embeddings.store_chunk_embeddings", side_effect=store) as stored:
            self._run("embed-chunks")
        self.assertEqual([call.args[1] for call in stored.call_args_list], ["video0", "video2"])


class TestCheckLlm(CommandTestBase):
    def test_it_reports_the_time_and_does_not_guess_about_the_gpu(self):
        provider = MagicMock()
        provider.generate.return_value = "1\n2\n3"
        with patch("app.llm.is_llm_available", return_value=True), patch("app.llm.get_provider", return_value=provider):
            out = self._run("check-llm")
        self.assertIn("Response received in", out)
        self.assertNotRegex(out, r"(?i)gpu acceleration is|tok/s|tokens/sec")


class TestIsolation(CommandTestBase):
    def test_a_real_database_in_the_environment_is_never_touched(self):
        """These tests run reset-db. With VKE_DATABASE_PATH set, it emptied that database instead."""
        real, _ = init_db(self.tmp / "real.sqlite")
        real.execute("INSERT INTO videos (video_id, title) VALUES ('mine', 'T')")
        real.commit()
        with patch.dict("os.environ", {"VKE_DATABASE_PATH": str(self.tmp / "real.sqlite")}):
            self._run("reset-db", "--yes")
        left = real.execute("SELECT COUNT(*) FROM videos").fetchone()[0]
        real.close()
        self.assertEqual(left, 1)


class TestRunningJobs(CommandTestBase):
    def setUp(self):
        super().setUp()
        self._add("v", "QUEUED")
        update_job_status(self.conn, claim_next_job(self.conn)["id"], "TRANSCRIBING")

    def test_other_commands_leave_a_running_job_alone(self):
        self._run("list-queue")
        self.assertEqual(self._status("v"), "TRANSCRIBING")

    def test_process_leaves_a_running_job_alone_and_says_so(self):
        with patch("app.processor._process_one_job") as job:
            out = self._run("process")
        job.assert_not_called()
        self.assertEqual(self._status("v"), "TRANSCRIBING")
        self.assertIn("--requeue-interrupted", out)

    def test_process_resumes_an_interrupted_job(self):
        self.conn.execute("UPDATE jobs SET updated_at = datetime('now', '-1 day')")
        self.conn.commit()
        with patch("app.processor._process_one_job", return_value=True) as job:
            self._run("process")
        self.assertEqual(job.call_args[0][3]["video_id"], "v")

    def test_process_can_resume_at_once_when_told_to(self):
        with patch("app.processor._process_one_job", return_value=True) as job:
            self._run("process", "--requeue-interrupted")
        self.assertEqual(job.call_args[0][3]["video_id"], "v")


class TestRemoveKeyword(CommandTestBase):
    def test_everything_removed_was_shown_and_running_jobs_stay(self):
        for i in range(201):
            self._add(f"q{i:03d}", "QUEUED", "kw")
        self._add("busy", "TRANSCRIBING", "kw")
        out = self._run("remove-keyword", "--keyword", "kw", answer="y")
        self.assertIn("Remove 201 video(s)?", self.asked)
        self.assertIn("q200", out)
        self.assertNotIn("busy", out)
        self.assertEqual([r[0] for r in self.conn.execute("SELECT video_id FROM videos")], ["busy"])

    def test_changes_made_while_the_user_is_deciding_are_respected(self):
        self._add("a", "QUEUED", "kw")
        self._add("b", "QUEUED", "kw")

        def answer(_prompt):
            claim_next_job(self.conn)                 # a worker starts "a"
            self._add("c", "DISCOVERED", "kw")        # a search finds "c"
            return "y"
        with patch("sys.argv", ["app.main", "--config", str(self.cfg_file), "remove-keyword", "--keyword", "kw"]), \
             patch("app.main.setup_logging"), patch("builtins.input", answer), \
             contextlib.redirect_stdout(io.StringIO()):
            main.main()
        self.assertEqual([self._status(v) for v in "abc"], ["ANALYZING_METADATA", None, "DISCOVERED"])


class TestResetDb(CommandTestBase):
    def test_articles_alone_count_as_content(self):
        self.conn.execute("INSERT INTO articles (article_id, source, title) VALUES ('a', 'wiki', 'T')")
        self.conn.commit()
        self.assertNotIn("already empty", self._run("reset-db", "--yes"))
        self.assertEqual(count_all_records(self.conn), {})

    def test_every_table_is_cleared(self):
        self.assertTrue(init_vec(self.conn))
        self._add("v", "QUEUED", "kw")
        c = self.conn
        c.execute("INSERT INTO artifacts (video_id, artifact_type, path) VALUES ('v', 't', 'p')")
        c.execute("INSERT INTO knowledge_index (video_id, title, text) VALUES ('v', 'T', 'mealworm')")
        c.execute("INSERT INTO articles (article_id, source, title) VALUES ('a', 'wiki', 'mealworm')")
        c.execute("INSERT INTO search_runs (keyword) VALUES ('kw')")
        c.execute("INSERT INTO note_embeddings (rowid, video_id) VALUES (1, 'v')")
        c.execute("INSERT INTO chunk_embeddings (rowid, video_id, chunk_index, chunk_text, char_start, char_end) "
                  "VALUES (1, 'v', 0, 'x', 0, 1)")
        for table in ("vec_notes", "vec_chunks"):
            c.execute(f"INSERT INTO {table} (rowid, embedding) VALUES (1, ?)", (_pack([1.0] + [0.0] * 767),))
        c.commit()

        self._run("reset-db", "--yes")

        # Ask SQLite for the tables, so a table added later cannot be forgotten here
        left = {}
        for (name,) in c.execute("SELECT name FROM sqlite_master WHERE type = 'table'").fetchall():
            if name.startswith("sqlite_") or "_fts" in name or name.startswith(("vec_notes_", "vec_chunks_")):
                continue  # internal tables of SQLite, FTS5 and sqlite-vec
            if n := c.execute(f"SELECT COUNT(*) FROM {name}").fetchone()[0]:
                left[name] = n
        self.assertEqual(left, {})
        if self.fts5:
            for table in ("knowledge_fts", "article_fts"):
                hits = c.execute(f"SELECT rowid FROM {table} WHERE {table} MATCH 'mealworm'").fetchall()
                self.assertEqual(hits, [], table)

    def test_nothing_is_deleted_when_the_vector_tables_cannot_be_cleared(self):
        self.assertTrue(init_vec(self.conn))
        self._add("v", "QUEUED")
        with patch("app.embeddings.init_vec", return_value=False), \
             contextlib.redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit):
            self._run("reset-db", "--yes")  # opens a connection without the sqlite-vec extension
        self.assertIn("Nothing was deleted", err.getvalue())
        self.assertEqual(self._status("v"), "QUEUED")


class TestEvalChatNoJudge(CommandTestBase):
    def test_no_judge_never_calls_the_judge(self):
        scenarios = self.tmp / "scenarios.yaml"
        scenarios.write_text(yaml.safe_dump([{
            "id": "s1", "check_consistency": True,
            "turns": [{"question": "How warm?"}, {"question": "How warm again?"}],
        }]), encoding="utf-8")
        provider = MagicMock()
        provider.name = "fake"
        provider.is_available.return_value = True
        provider.chat_stream.side_effect = lambda *a, **k: iter(["Warm."])
        provider.generate.return_value = "CONTRADICTION: YES\nREASON: made up"
        with patch("app.llm.get_provider", return_value=provider), patch("app.embeddings._embed", return_value=None):
            out = self._run("eval-chat", "--set", str(scenarios), "--no-judge")
        provider.generate.assert_not_called()
        self.assertIn("consistency not checked", out)
        self.assertNotIn("[FAIL]", out)


class TestMissingConfig(CommandTestBase):
    def test_a_wrong_config_path_stops_the_command(self):
        self.cfg_file = self.tmp / "typo.yaml"
        with patch("app.main.init_db") as opened, \
             contextlib.redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit):
            self._run("status")
        opened.assert_not_called()
        self.assertIn("Config file not found", err.getvalue())


class TestSkipRecentDays(CommandTestBase):
    def _skip_days(self, *argv):
        with patch("app.main._check_ytdlp", return_value=True), \
             patch("app.discovery.discover_videos", return_value=0) as discover:
            self._run(*argv)
        return discover.call_args.kwargs["skip_recent_days"]

    def test_config_applies_unless_the_flag_is_given(self):
        # discover_videos reads search_skip_recent_days from the config when it gets None
        words = self.tmp / "keywords.txt"
        words.write_text("mealworm\n", encoding="utf-8")
        self.assertIsNone(self._skip_days("search", "--keyword", "mealworm"))
        self.assertIsNone(self._skip_days("search-file", "--path", str(words)))
        self.assertEqual(self._skip_days("search", "--keyword", "mealworm", "--skip-recent-days", "0"), 0)


class TestServe(CommandTestBase):
    def test_queue_api_on_the_network_is_refused_with_a_message(self):
        with patch("app.server.HTTPServer") as server, \
             contextlib.redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit):
            self._run("serve", "--no-browser", "--host", "0.0.0.0", "--enable-queue-api")
        server.assert_not_called()
        self.assertIn("SSH tunnel", err.getvalue())


if __name__ == "__main__":
    unittest.main()
