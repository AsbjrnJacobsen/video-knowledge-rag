"""Several workers and commands on one database: nobody may take or undo another's job."""

import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from app import processor, queue_manager
from app.config import Config
from app.db import get_connection, init_db, reset_stale_jobs
from app.queue_manager import (
    claim_next_job,
    enqueue_discovered,
    mark_job_started,
    purge_status,
    requeue_failed,
    update_job_status,
)


class WorkerTestBase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "test.sqlite"
        self.conn, _ = init_db(self.db_path)
        self.other = get_connection(self.db_path)  # a second process

    def tearDown(self):
        self.other.close()
        self.conn.close()
        self._tmp.cleanup()

    def _add(self, video_id, status, updated="now"):
        self.conn.execute("INSERT INTO videos (video_id, title) VALUES (?, ?)", (video_id, video_id))
        self.conn.execute(
            "INSERT INTO jobs (video_id, status, updated_at) VALUES (?, ?, datetime('now', ?))",
            (video_id, status, "0 hours" if updated == "now" else updated))
        self.conn.commit()

    def _status(self, video_id):
        return self.conn.execute("SELECT status FROM jobs WHERE video_id = ?", (video_id,)).fetchone()[0]

    def _before_first_write(self, action):
        """Run `action` just before this process' first write, as another process could."""
        real, pending = queue_manager.transaction, [action]

        def transaction(conn):
            if conn is self.conn and pending:
                pending.pop()()
            return real(conn)
        return patch.object(queue_manager, "transaction", transaction)


class TestStaleJobs(WorkerTestBase):
    def test_only_jobs_without_recent_progress_are_requeued(self):
        self._add("live", "TRANSCRIBING", "-1 hours")
        self._add("dead", "TRANSCRIBING", "-7 hours")
        self._add("done", "DONE_HIGH_CONFIDENCE", "-7 hours")
        self.assertEqual(reset_stale_jobs(self.conn, older_than_hours=6), 1)
        self.assertEqual([self._status(v) for v in ("live", "dead", "done")],
                         ["TRANSCRIBING", "QUEUED", "DONE_HIGH_CONFIDENCE"])

    def test_progress_written_by_the_pipeline_counts(self):
        # The pipeline stores ISO timestamps ("...T...Z"), SQLite's datetime() does not
        self._add("v", "QUEUED", "-7 hours")
        job = claim_next_job(self.conn)
        update_job_status(self.conn, job["id"], "TRANSCRIBING")
        self.assertEqual(reset_stale_jobs(self.conn, older_than_hours=6), 0)

    def test_zero_hours_requeues_everything_in_progress(self):
        self._add("v", "QUEUED")
        claim_next_job(self.conn)
        self.assertEqual(reset_stale_jobs(self.conn, older_than_hours=0), 1)


class TestClaimsAreNotUndone(WorkerTestBase):
    def test_enqueue_leaves_a_job_another_worker_has_started(self):
        self._add("v", "DISCOVERED")

        def other_process():
            enqueue_discovered(self.other, 5)
            claim_next_job(self.other)
        with self._before_first_write(other_process):
            self.assertEqual(enqueue_discovered(self.conn, 5), 0)
        self.assertEqual(self._status("v"), "ANALYZING_METADATA")

    def test_retry_leaves_a_job_another_worker_has_started(self):
        self._add("v", "FAILED")

        def other_process():
            requeue_failed(self.other, 5)
            claim_next_job(self.other)
        with self._before_first_write(other_process):
            self.assertEqual(requeue_failed(self.conn, 5), 0)
        self.assertEqual(self._status("v"), "ANALYZING_METADATA")

    def test_purge_leaves_a_job_another_worker_has_started(self):
        self._add("a", "QUEUED", "-2 hours")
        self._add("b", "QUEUED", "-1 hours")
        with self._before_first_write(lambda: claim_next_job(self.other)):
            self.assertEqual(purge_status(self.conn, "QUEUED"), 1)
        left = [tuple(r) for r in self.conn.execute("SELECT video_id, status FROM jobs")]
        self.assertEqual(len(left), 1)
        self.assertEqual(left[0][1], "ANALYZING_METADATA")

    def test_one_specific_job_can_only_be_started_once(self):
        self._add("v", "QUEUED")
        job_id = claim_next_job(self.other)["id"]
        self.assertFalse(mark_job_started(self.conn, job_id))


class TestParallelLimit(WorkerTestBase):
    def test_limit_counts_jobs_in_flight(self):
        for i in range(8):
            self._add(f"v{i}", "QUEUED")
        processed, lock = [], threading.Lock()

        def slow_job(conn, config, fts5, job, *_):
            time.sleep(0.2)  # long enough for every worker to look for a job meanwhile
            with lock:
                processed.append(job["video_id"])
            return True

        cfg = Config(database_path=str(self.db_path))
        with patch.object(processor, "_process_one_job", slow_job):
            processor.run_processor_parallel(cfg, True, limit=3, workers=4)
        self.assertEqual(len(processed), 3)
        self.assertEqual(len(set(processed)), 3)


if __name__ == "__main__":
    unittest.main()
