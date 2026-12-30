"""Tests for the gateway queue API:
POST /api/claim-job, POST /api/complete-job, GET /api/queue-status.

Spins up a real app.server.run_server() in a background thread against a
temp DB, then exercises the endpoints over HTTP — this is the actual code
path a remote worker would hit, not a mock.
"""

import json
import sqlite3
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest.mock import patch

from app.config import Config
from app.db import init_db, transaction
from app.server import _is_loopback, run_server
from app.utils import utc_now


def _insert_job(conn, video_id, status="QUEUED", title="Test Video"):
    now = utc_now()
    with transaction(conn):
        conn.execute("""
            INSERT OR IGNORE INTO videos
                (video_id, source_type, url, title, channel, status, created_at, updated_at)
            VALUES (?, 'youtube', ?, ?, 'TestChannel', ?, ?, ?)
        """, (video_id, f"https://youtube.com/watch?v={video_id}", title, status, now, now))
        conn.execute("""
            INSERT OR IGNORE INTO jobs (video_id, status, priority, attempts, created_at, updated_at)
            VALUES (?, ?, 50, 0, ?, ?)
        """, (video_id, status, now, now))


def _request(url, method="GET", body=None, timeout=5, headers=None):
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(url, data=data, method=method,
                                  headers={**({"Content-Type": "application/json"} if data else {}),
                                           **(headers or {})})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode("utf-8"))


class TestQueueAPI(unittest.TestCase):
    PORT = 18765  # fixed high port, unlikely to collide with the real 8765 serve instance

    @classmethod
    def setUpClass(cls):
        cls._tmpdir = tempfile.TemporaryDirectory()
        db_path = Path(cls._tmpdir.name) / "test.sqlite"
        conn, _ = init_db(db_path)
        cls._seed_conn = conn
        _insert_job(conn, "vid_queued_1", status="QUEUED", title="First queued")
        _insert_job(conn, "vid_queued_2", status="QUEUED", title="Second queued")
        _insert_job(conn, "vid_done", status="DONE_HIGH_CONFIDENCE", title="Already done")
        conn.close()

        cfg = Config()
        cfg.database_path = str(db_path)
        cfg._base_dir = Path(cls._tmpdir.name)

        cls._server_holder = []
        cls._server_thread = threading.Thread(
            target=run_server,
            kwargs=dict(config=cfg, port=cls.PORT, open_browser=False,
                        host="127.0.0.1", enable_queue_api=True,
                        _server_holder=cls._server_holder),
            daemon=True,
        )
        cls._server_thread.start()
        # Poll for readiness instead of a fixed sleep — HTTPServer binds
        # synchronously but the thread needs a moment to reach serve_forever().
        deadline = time.time() + 5
        last_err = None
        while time.time() < deadline:
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{cls.PORT}/", timeout=1)
                return
            except Exception as e:
                last_err = e
                time.sleep(0.1)
        raise RuntimeError(f"Test server never became reachable: {last_err}")

    @classmethod
    def tearDownClass(cls):
        # Clean shutdown: server.shutdown() unblocks serve_forever(), the
        # thread's `finally` closes both sqlite connections, then join it
        # before touching the temp dir — on Windows an open sqlite handle
        # blocks TemporaryDirectory.cleanup() with a PermissionError.
        if cls._server_holder:
            cls._server_holder[0].shutdown()
        cls._server_thread.join(timeout=5)
        cls._tmpdir.cleanup()

    def setUp(self):
        # Every test starts with the same two claimable jobs, whatever ran before it.
        self._sql("UPDATE jobs SET status = 'QUEUED', claim_token = NULL, last_error = NULL "
                  "WHERE video_id IN ('vid_queued_1', 'vid_queued_2')")

    def _sql(self, query, params=()):
        conn = sqlite3.connect(str(Path(self._tmpdir.name) / "test.sqlite"))
        try:
            rows = conn.execute(query, params).fetchall()
            conn.commit()
            return rows
        finally:
            conn.close()

    def _status(self, job_id):
        return self._sql("SELECT status FROM jobs WHERE id = ?", (job_id,))[0][0]

    def _claim(self):
        status, body = _request(self._url("/api/claim-job"), method="POST", body={"worker": "test"})
        self.assertEqual(status, 200)
        return body["job"]

    def _complete(self, job, status, **extra):
        body = {"job_id": job["job_id"], "claim_token": job["claim_token"], "status": status, **extra}
        return _request(self._url("/api/complete-job"), method="POST", body=body)

    def _url(self, path):
        return f"http://127.0.0.1:{self.PORT}{path}"

    def test_queue_status_reports_diagnostics(self):
        status, body = _request(self._url("/api/queue-status"))
        self.assertEqual(status, 200)
        self.assertIn("diagnostics", body)
        self.assertIn("summary", body)
        self.assertEqual(body["diagnostics"]["queued"], 2)
        self.assertEqual(body["diagnostics"]["claimable"], 2)

    def test_claim_returns_a_queued_job_and_removes_it_from_the_pool(self):
        status, body = _request(self._url("/api/claim-job"), method="POST", body={"worker": "test"})
        self.assertEqual(status, 200)
        self.assertIsNotNone(body["job"])
        self.assertIn(body["job"]["video_id"], ("vid_queued_1", "vid_queued_2"))
        first_claimed = body["job"]["video_id"]

        # Second claim must not return the same job (claim_next_job already
        # transitions status away from QUEUED) — this is the exact race the
        # gateway ADR was built to prevent between two machines.
        status2, body2 = _request(self._url("/api/claim-job"), method="POST", body={"worker": "test"})
        self.assertEqual(status2, 200)
        self.assertIsNotNone(body2["job"])
        self.assertNotEqual(body2["job"]["video_id"], first_claimed)

    def test_claim_when_pool_empty_returns_null_job(self):
        claimed = {self._claim()["video_id"], self._claim()["video_id"]}
        self.assertEqual(claimed, {"vid_queued_1", "vid_queued_2"})
        self.assertIsNone(self._claim())

    def test_complete_job_updates_status(self):
        job = self._claim()
        status, body = self._complete(job, "FAILED", error="test failure")
        self.assertEqual((status, body), (200, {"ok": True}))
        self.assertEqual(self._status(job["job_id"]), "FAILED")

    def test_released_job_can_be_claimed_again(self):
        jobs = [self._claim(), self._claim()]
        self.assertEqual(self._complete(jobs[0], "QUEUED")[0], 200)
        self.assertEqual(self._claim()["job_id"], jobs[0]["job_id"])

    def test_late_worker_cannot_finish_a_job_someone_else_has_now(self):
        first = self._claim()
        # The first worker went quiet, the job was requeued, and another worker took it.
        self._sql("UPDATE jobs SET status = 'QUEUED' WHERE id = ?", (first["job_id"],))
        second = self._claim()
        self.assertEqual(second["job_id"], first["job_id"])

        status, body = self._complete(first, "FAILED", error="late")
        self.assertEqual(status, 409)
        self.assertEqual(self._status(first["job_id"]), "ANALYZING_METADATA")
        self.assertEqual(self._complete(second, "DONE_HIGH_CONFIDENCE")[0], 200)

    def test_job_cannot_be_completed_without_or_after_a_claim(self):
        job = self._claim()
        status, _ = _request(self._url("/api/complete-job"), method="POST",
                             body={"job_id": job["job_id"], "status": "DONE_HIGH_CONFIDENCE"})
        self.assertEqual(status, 400)
        self.assertEqual(self._complete(job, "DONE_HIGH_CONFIDENCE")[0], 200)
        self.assertEqual(self._complete(job, "FAILED")[0], 409)  # already finished
        self.assertEqual(self._status(job["job_id"]), "DONE_HIGH_CONFIDENCE")

    def test_job_cannot_be_completed_with_an_in_progress_status(self):
        job = self._claim()
        self.assertEqual(self._complete(job, "TRANSCRIBING")[0], 400)

    def test_another_web_page_cannot_use_the_api(self):
        own = f"127.0.0.1:{self.PORT}"
        for headers in (
            {"Origin": "https://other.example"},
            {"Origin": "null"},
            {"Origin": "http://localhost:3000"},           # another local app
            {"Host": f"other.example:{self.PORT}"},        # a hostname pointed at 127.0.0.1
            {"Host": f"other.example:{self.PORT}", "Origin": f"http://other.example:{self.PORT}"},
        ):
            with self.subTest(headers=headers):
                for path, method in (("claim-job", "POST"), ("complete-job", "POST"), ("queue-status", "GET")):
                    status, _ = _request(self._url(f"/api/{path}"), method=method, headers=headers)
                    self.assertEqual((path, status), (path, 403))
        self.assertEqual(_request(self._url("/api/queue-status"))[1]["diagnostics"]["queued"], 2)

        for headers in ({}, {"Origin": f"http://{own}"}, {"Host": f"localhost:{self.PORT}"}):
            with self.subTest(allowed=headers):
                self.assertEqual(_request(self._url("/api/queue-status"), headers=headers)[0], 200)

    def test_another_web_page_cannot_start_a_chat(self):
        for origin, expected in (("https://other.example", 403), ("null", 403), (f"http://127.0.0.1:{self.PORT}", 400)):
            status, _ = _request(self._url("/api/chat"), method="POST", body={}, headers={"Origin": origin})
            self.assertEqual((origin, status), (origin, expected))  # 400: let in, but the body has no messages

    def test_a_hostname_pointed_at_this_machine_is_refused_everywhere(self):
        # Such a page has the same Origin as Host, and could read the notes.
        other = {"Host": f"other.example:{self.PORT}", "Origin": f"http://other.example:{self.PORT}"}
        for path, method, body in (("/", "GET", None), ("/search?q=x", "GET", None), ("/api/chat", "POST", {})):
            with self.subTest(path):
                self.assertEqual(_request(self._url(path), method=method, body=body, headers=other)[0], 403)

    def test_json_that_is_not_an_object_gives_400(self):
        for path in ("/api/complete-job", "/api/chat"):
            for body in ([], "text", 5):
                status, answer = _request(self._url(path), method="POST", body=body)
                self.assertEqual((path, body, status), (path, body, 400))
                self.assertIn("error", answer)

    def test_complete_job_rejects_invalid_status(self):
        status, body = _request(self._url("/api/complete-job"), method="POST",
                                 body={"job_id": 1, "status": "NOT_A_REAL_STATUS"})
        self.assertEqual(status, 400)
        self.assertIn("error", body)

    def test_complete_job_rejects_missing_job_id(self):
        status, body = _request(self._url("/api/complete-job"), method="POST",
                                 body={"status": "QUEUED"})
        self.assertEqual(status, 400)

    def test_complete_job_404s_on_unknown_job_id(self):
        status, body = _request(self._url("/api/complete-job"), method="POST",
                                 body={"job_id": 999999, "status": "QUEUED"})
        self.assertEqual(status, 404)


class TestQueueAPIDisabledByDefault(unittest.TestCase):
    """A plain `serve` (no --enable-queue-api) must not expose the endpoints —
    this is the safety default the feature was built with."""

    PORT = 18766

    @classmethod
    def setUpClass(cls):
        cls._tmpdir = tempfile.TemporaryDirectory()
        db_path = Path(cls._tmpdir.name) / "test.sqlite"
        conn, _ = init_db(db_path)
        conn.close()

        cfg = Config()
        cfg.database_path = str(db_path)
        cfg._base_dir = Path(cls._tmpdir.name)

        cls._server_holder = []
        cls._server_thread = threading.Thread(
            target=run_server,
            kwargs=dict(config=cfg, port=cls.PORT, open_browser=False,
                        host="127.0.0.1", enable_queue_api=False,
                        _server_holder=cls._server_holder),
            daemon=True,
        )
        cls._server_thread.start()
        deadline = time.time() + 5
        while time.time() < deadline:
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{cls.PORT}/", timeout=1)
                return
            except Exception:
                time.sleep(0.1)
        raise RuntimeError("Test server never became reachable")

    @classmethod
    def tearDownClass(cls):
        if cls._server_holder:
            cls._server_holder[0].shutdown()
        cls._server_thread.join(timeout=5)
        cls._tmpdir.cleanup()

    def test_claim_job_is_forbidden_when_not_enabled(self):
        status, body = _request(f"http://127.0.0.1:{self.PORT}/api/claim-job", method="POST", body={})
        self.assertEqual(status, 403)

    def test_queue_status_is_forbidden_when_not_enabled(self):
        status, body = _request(f"http://127.0.0.1:{self.PORT}/api/queue-status")
        self.assertEqual(status, 403)


class TestQueueAPIOnlyOnLoopback(unittest.TestCase):
    """The queue API has no login, so run_server must refuse to put it on the network."""

    def test_other_addresses_are_refused_before_anything_is_opened(self):
        for host in ("0.0.0.0", "", "192.0.2.10", "::", "my-pc"):
            with self.subTest(host=host), \
                 patch("app.db.get_connection") as opened, patch("app.server.HTTPServer") as server:
                with self.assertRaises(ValueError):
                    run_server(Config(), host=host, open_browser=False, enable_queue_api=True)
                opened.assert_not_called()
                server.assert_not_called()

    def test_loopback_addresses_are_recognised(self):
        for host in ("localhost", "127.0.0.1", "127.0.0.2", "::1"):
            self.assertTrue(_is_loopback(host), host)


if __name__ == "__main__":
    unittest.main()
