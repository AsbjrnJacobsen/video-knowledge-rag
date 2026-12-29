"""Queue management for Video Knowledge Extractor."""

from __future__ import annotations

import sqlite3
import uuid
from typing import Optional

from app.db import IN_PROGRESS_STATUSES, transaction
from app.logging_setup import get_logger
from app.utils import utc_now

logger = get_logger(__name__)

DONE_STATUSES = {
    "DONE_HIGH_CONFIDENCE",
    "DONE_LOW_CONFIDENCE",
    "DONE_WITH_WARNINGS",
    "SKIPPED",
}

FAILED_STATUS = "FAILED"


def get_queue_diagnostics(conn: sqlite3.Connection) -> dict[str, int]:
    """
    Explain why `process` may find nothing to do even when QUEUED > 0.

    A job can (rarely) still sit in QUEUED yet be
    unclaimable: `claim_next_job` excludes `manual_not_useful` (the only
    relevance-based gate left — see app.ai_relevance's module docstring for
    why `ai_not_useful` no longer gates). Returns:
      - queued:             total jobs in QUEUED
      - claimable:          QUEUED jobs `claim_next_job` can actually pick up
      - blocked_not_useful: QUEUED jobs skipped because of a manual not-useful mark
    """
    from app.ai_relevance import MANUAL_NOT_USEFUL_SQL_EXCLUSION

    queued = conn.execute(
        "SELECT COUNT(*) FROM jobs WHERE status = 'QUEUED'"
    ).fetchone()[0]
    claimable = conn.execute(
        f"""
        SELECT COUNT(*) FROM jobs j
        JOIN videos v ON j.video_id = v.video_id
        WHERE j.status = 'QUEUED'
          AND {MANUAL_NOT_USEFUL_SQL_EXCLUSION}
        """
    ).fetchone()[0]
    return {
        "queued": queued,
        "claimable": claimable,
        "blocked_not_useful": queued - claimable,
    }


def enqueue_discovered(
    conn: sqlite3.Connection,
    limit: int,
    include_not_useful: bool = False,
) -> int:
    """
    Move DISCOVERED jobs into QUEUED state.

    By default, videos manually marked 'manual_not_useful' (via
    mark-not-useful) are skipped — they remain DISCOVERED and reviewable via
    `list-queue --relevance not_useful`. Pass include_not_useful=True
    to enqueue them anyway. ('ai_not_useful' from classify-pending is
    informational only and never excludes here — see app.ai_relevance's
    module docstring.)

    Returns number of jobs enqueued.
    """
    from app.ai_relevance import MANUAL_NOT_USEFUL_SQL_EXCLUSION

    relevance_clause = "" if include_not_useful else f"AND {MANUAL_NOT_USEFUL_SQL_EXCLUSION}"

    # Select and update in one statement: a job that another process has queued and
    # started in the meantime must not be moved back to QUEUED.
    with transaction(conn):
        count = conn.execute(
            f"""
            UPDATE jobs
            SET status = 'QUEUED', updated_at = ?
            WHERE status = 'DISCOVERED' AND id IN (
                SELECT j.id FROM jobs j
                JOIN videos v ON j.video_id = v.video_id
                WHERE j.status = 'DISCOVERED'
                  AND COALESCE(v.grade, 1) > 0
                {relevance_clause}
                ORDER BY j.priority ASC, j.created_at ASC
                LIMIT ?
            )
            """,
            (utc_now(), limit),
        ).rowcount

    if not count:
        logger.info("No DISCOVERED jobs to enqueue.")
        return 0

    logger.info("Enqueued %d jobs.", count)
    return count


def requeue_failed(conn: sqlite3.Connection, limit: int) -> int:
    """
    Re-queue FAILED jobs that haven't exceeded max_attempts.
    Returns number of jobs re-queued.
    """
    rows = conn.execute(
        """
        SELECT id, video_id, attempts FROM jobs
        WHERE status = 'FAILED'
        ORDER BY updated_at ASC
        LIMIT ?
        """,
        (limit,),
    ).fetchall()

    if not rows:
        return 0

    now = utc_now()
    requeued = 0
    for row in rows:
        with transaction(conn):
            updated = conn.execute(
                """
                UPDATE jobs
                SET status = 'QUEUED',
                    last_error = NULL,
                    attempts = 0,
                    updated_at = ?
                WHERE id = ? AND status = 'FAILED'
                """,
                (now, row["id"]),
            ).rowcount
        if not updated:  # another process got there first
            continue
        requeued += 1
        logger.info("Re-queued failed job for video_id=%s", row["video_id"])

    return requeued


def claim_next_job(conn: sqlite3.Connection) -> Optional[sqlite3.Row]:
    """
    Atomically claim the next QUEUED job and return it, or None if the queue is empty.

    Each claim gets a unique token, stored on the job. It makes the UPDATE → SELECT
    window safe when two processes share the same SQLite file, and it identifies the
    claim afterwards: complete_claimed_job() only accepts the token of the current claim.
    """
    from app.ai_relevance import MANUAL_NOT_USEFUL_SQL_EXCLUSION

    claim_token = uuid.uuid4().hex
    now = utc_now()

    with transaction(conn):
        conn.execute(
            f"""
            UPDATE jobs
            SET status     = 'ANALYZING_METADATA',
                started_at = ?,
                updated_at = ?,
                attempts   = attempts + 1,
                last_error = NULL,
                claim_token = ?
            WHERE id = (
                SELECT j.id FROM jobs j
                JOIN videos v ON j.video_id = v.video_id
                WHERE j.status = 'QUEUED'
                  AND {MANUAL_NOT_USEFUL_SQL_EXCLUSION}
                ORDER BY j.priority ASC, j.created_at ASC
                LIMIT 1
            )
            """,
            (now, now, claim_token),
        )

    return conn.execute(
        """
        SELECT j.id, j.video_id, j.attempts, j.claim_token, v.title,
               v.duration_seconds, v.source_type, v.url
        FROM jobs j
        JOIN videos v ON j.video_id = v.video_id
        WHERE j.claim_token = ?
        """,
        (claim_token,),
    ).fetchone()


# What a claimed job can end as: finished, failed, or given back to the queue.
COMPLETION_STATUSES = sorted(DONE_STATUSES | {FAILED_STATUS, "QUEUED"})


def complete_claimed_job(
    conn: sqlite3.Connection,
    job_id: int,
    claim_token: str,
    status: str,
    error: Optional[str] = None,
) -> bool:
    """
    Finish a job on behalf of the worker that holds `claim_token`. Returns False, and
    changes nothing, if that claim is no longer the current one (job finished, requeued
    or claimed again by another worker).
    """
    if status not in COMPLETION_STATUSES:
        raise ValueError(f"Not a completion status: {status!r}")
    now = utc_now()
    placeholders = ",".join("?" * len(IN_PROGRESS_STATUSES))
    with transaction(conn):
        cur = conn.execute(
            f"""
            UPDATE jobs
            SET status = ?, last_error = ?, updated_at = ?, claim_token = NULL,
                finished_at = CASE WHEN ? = 'QUEUED' THEN finished_at ELSE ? END
            WHERE id = ? AND claim_token = ? AND status IN ({placeholders})
            """,
            [status, error, now, status, now, job_id, claim_token, *IN_PROGRESS_STATUSES],
        )
    return cur.rowcount > 0


def get_next_queued_job(conn: sqlite3.Connection) -> Optional[sqlite3.Row]:
    """Return the next QUEUED job without claiming it. Kept for callers that
    handle the mark-started step themselves."""
    from app.ai_relevance import MANUAL_NOT_USEFUL_SQL_EXCLUSION

    return conn.execute(
        f"""
        SELECT j.id, j.video_id, j.attempts, v.title, v.duration_seconds,
               v.source_type, v.url
        FROM jobs j
        JOIN videos v ON j.video_id = v.video_id
        WHERE j.status = 'QUEUED'
          AND {MANUAL_NOT_USEFUL_SQL_EXCLUSION}
        ORDER BY j.priority ASC, j.created_at ASC
        LIMIT 1
        """
    ).fetchone()


def mark_job_started(conn: sqlite3.Connection, job_id: int) -> bool:
    """Claim one specific pending job. Returns False if another worker already has it."""
    now = utc_now()
    with transaction(conn):
        cur = conn.execute(
            """
            UPDATE jobs
            SET status = 'ANALYZING_METADATA',
                started_at = ?,
                updated_at = ?,
                claim_token = NULL,
                attempts = attempts + 1
            WHERE id = ? AND status IN ('DISCOVERED', 'QUEUED')
            """,
            (now, now, job_id),
        )
    return cur.rowcount > 0


def enqueue_specific_video(conn: sqlite3.Connection, video_id: str) -> bool:
    """Move a single DISCOVERED video directly to QUEUED. Returns True if updated."""
    with transaction(conn):
        cur = conn.execute(
            """
            UPDATE jobs SET status = 'QUEUED', updated_at = ?
            WHERE video_id = ? AND status = 'DISCOVERED'
            """,
            (utc_now(), video_id),
        )
    return cur.rowcount > 0


def update_job_status(
    conn: sqlite3.Connection,
    job_id: int,
    status: str,
    error: Optional[str] = None,
) -> None:
    now = utc_now()
    with transaction(conn):
        conn.execute(
            """
            UPDATE jobs
            SET status = ?,
                last_error = ?,
                updated_at = ?,
                finished_at = CASE WHEN ? IN (
                    'DONE_HIGH_CONFIDENCE','DONE_LOW_CONFIDENCE',
                    'DONE_WITH_WARNINGS','FAILED','SKIPPED'
                ) THEN ? ELSE finished_at END
            WHERE id = ?
            """,
            (status, error, now, status, now, job_id),
        )


def update_job_strategy(
    conn: sqlite3.Connection,
    job_id: int,
    strategy: str,
) -> None:
    with transaction(conn):
        conn.execute(
            "UPDATE jobs SET strategy = ?, updated_at = ? WHERE id = ?",
            (strategy, utc_now(), job_id),
        )


def record_artifact(
    conn: sqlite3.Connection,
    video_id: str,
    artifact_type: str,
    path: str,
) -> None:
    """Record an artifact in the DB (idempotent on path)."""
    existing = conn.execute(
        "SELECT id FROM artifacts WHERE video_id = ? AND path = ?",
        (video_id, path),
    ).fetchone()
    if existing:
        return
    with transaction(conn):
        conn.execute(
            """
            INSERT INTO artifacts (video_id, artifact_type, path, created_at)
            VALUES (?, ?, ?, ?)
            """,
            (video_id, artifact_type, path, utc_now()),
        )


def get_artifacts(
    conn: sqlite3.Connection,
    video_id: str,
) -> list[sqlite3.Row]:
    return conn.execute(
        "SELECT * FROM artifacts WHERE video_id = ? ORDER BY created_at",
        (video_id,),
    ).fetchall()


# ---------------------------------------------------------------------------
# Queue curation functions
# ---------------------------------------------------------------------------

ALL_STATUSES = [
    "DISCOVERED", "QUEUED", "ANALYZING_METADATA", "INSPECTING_CAPTIONS",
    "STRATEGY_SELECTED", "DOWNLOADING_CAPTIONS", "DOWNLOADING_AUDIO",
    "DOWNLOADING_VIDEO", "TRANSCRIBING", "SCREENSHOTTING",
    "ANALYZING_WITH_LLM", "INDEXING",
    "DONE_HIGH_CONFIDENCE", "DONE_LOW_CONFIDENCE", "DONE_WITH_WARNINGS",
    "FAILED", "SKIPPED",
]

PENDING_STATUSES = ["DISCOVERED", "QUEUED"]


def list_queue(
    conn: sqlite3.Connection,
    statuses: Optional[list[str]] = None,
    keyword: Optional[str] = None,
    category: Optional[str] = None,
    relevance: Optional[str] = None,
    limit: int = 50,
    offset: int = 0,
) -> list[dict]:
    """
    List jobs with their video metadata.
    Optionally filter by status list, keyword association, category,
    and/or effective relevance ('useful' | 'not_useful' | 'unclassified').
    Returns list of dicts.
    """
    if statuses is None:
        statuses = PENDING_STATUSES

    placeholders = ",".join("?" * len(statuses))

    extra_where = []
    extra_params = []
    if keyword:
        extra_where.append(
            "j.video_id IN (SELECT video_id FROM video_keywords WHERE keyword = ?)"
        )
        extra_params.append(keyword)
    if category:
        extra_where.append("COALESCE(v.category, 'uncategorized') = ?")
        extra_params.append(category)
    if relevance:
        if relevance == "useful":
            extra_where.append("v.relevance_status IN ('ai_useful', 'manual_useful')")
        elif relevance == "not_useful":
            extra_where.append("v.relevance_status IN ('ai_not_useful', 'manual_not_useful')")
        elif relevance == "unclassified":
            extra_where.append("v.relevance_status IS NULL")
        # any other value (e.g. "all") -> no filter

    extra_clause = ("AND " + " AND ".join(extra_where)) if extra_where else ""

    rows = conn.execute(
        f"""
        SELECT j.id, j.video_id, j.status, j.strategy, j.attempts,
               j.created_at, j.updated_at,
               v.title, v.channel, v.duration_seconds, v.url, v.category,
               v.relevance_status, v.relevance_reason,
               GROUP_CONCAT(vk.keyword, ', ') as keywords
        FROM jobs j
        JOIN videos v ON j.video_id = v.video_id
        LEFT JOIN video_keywords vk ON j.video_id = vk.video_id
        WHERE j.status IN ({placeholders})
        {extra_clause}
        GROUP BY j.id
        ORDER BY COALESCE(v.category,'uncategorized'), j.status, j.created_at ASC
        LIMIT ? OFFSET ?
        """,
        statuses + extra_params + [limit, offset],
    ).fetchall()

    return [dict(r) for r in rows]


def remove_video(
    conn: sqlite3.Connection,
    video_id: str,
    only_if_not_done: bool = True,
    skip_in_progress: bool = False,
    required_status: Optional[str] = None,
) -> bool:
    """
    Remove a video and its job, keywords, and artifacts from the DB.
    Does NOT delete output files — only removes the DB record.
    If only_if_not_done=True, refuses to remove DONE_* jobs.
    If skip_in_progress=True, refuses to remove a job a worker is processing.
    If required_status is given, refuses to remove a job that no longer has that status.
    Returns True if removed, False if skipped.
    """
    with transaction(conn):
        if not conn.in_transaction:
            # Lock before reading the status, so it cannot change before the delete.
            conn.execute("BEGIN IMMEDIATE")

        job = conn.execute(
            "SELECT status FROM jobs WHERE video_id = ?", (video_id,)
        ).fetchone()

        if not job:
            # Some videos (e.g. picked up by reindex-all from an output folder with no
            # matching job row) only exist in the videos table — fall back to its
            # status for the DONE guard instead of refusing outright.
            video = conn.execute(
                "SELECT status FROM videos WHERE video_id = ?", (video_id,)
            ).fetchone()
            if not video:
                logger.warning("remove_video: no job or video found for %s", video_id)
                return False
            status = video["status"] or ""
        else:
            status = job["status"]

        if only_if_not_done and status.startswith("DONE"):
            logger.warning(
                "remove_video: %s has status %s — skipping (use --include-done to force)",
                video_id, status,
            )
            return False

        if required_status and status != required_status:
            logger.warning("remove_video: %s is now %s, not %s — skipping", video_id, status, required_status)
            return False

        if skip_in_progress and status in IN_PROGRESS_STATUSES:
            logger.warning("remove_video: %s is being processed (%s) — skipping", video_id, status)
            return False

        conn.execute("DELETE FROM video_keywords WHERE video_id = ?", (video_id,))
        conn.execute("DELETE FROM artifacts WHERE video_id = ?", (video_id,))
        conn.execute("DELETE FROM knowledge_index WHERE video_id = ?", (video_id,))
        conn.execute("DELETE FROM jobs WHERE video_id = ?", (video_id,))
        conn.execute("DELETE FROM videos WHERE video_id = ?", (video_id,))
        _delete_embeddings(conn, video_id)

    logger.info("Removed video %s from DB", video_id)
    return True


def _delete_embeddings(conn: sqlite3.Connection, video_id: str) -> None:
    """
    Delete a video's vector rows (note_embeddings/vec_notes, chunk_embeddings/
    vec_chunks). Best-effort: these tables only exist when sqlite-vec loaded
    successfully, so a missing-table error here is not a real failure.
    """
    try:
        row = conn.execute(
            "SELECT rowid FROM note_embeddings WHERE video_id = ?", (video_id,)
        ).fetchone()
        if row:
            conn.execute("DELETE FROM vec_notes WHERE rowid = ?", (row[0],))
        conn.execute("DELETE FROM note_embeddings WHERE video_id = ?", (video_id,))
        for row in conn.execute(
            "SELECT rowid FROM chunk_embeddings WHERE video_id = ?", (video_id,)
        ).fetchall():
            conn.execute("DELETE FROM vec_chunks WHERE rowid = ?", (row[0],))
        conn.execute("DELETE FROM chunk_embeddings WHERE video_id = ?", (video_id,))
    except sqlite3.OperationalError:
        pass


def remove_by_keyword(
    conn: sqlite3.Connection,
    keyword: str,
    only_if_not_done: bool = True,
    video_ids: Optional[list[str]] = None,
) -> tuple[int, int]:
    """
    Remove all videos discovered via a specific keyword that are not yet processed.
    Jobs a worker is processing are always skipped. `video_ids` limits the removal to
    the videos the user was shown, so nothing found since then is deleted.
    Returns (removed_count, skipped_count).
    """
    rows = conn.execute(
        """
        SELECT DISTINCT vk.video_id
        FROM video_keywords vk
        WHERE vk.keyword = ?
        """,
        (keyword,),
    ).fetchall()
    ids = [r["video_id"] for r in rows]
    if video_ids is not None:
        shown = set(video_ids)
        ids = [vid for vid in ids if vid in shown]

    removed = 0
    skipped = 0
    for vid in ids:
        ok = remove_video(conn, vid, only_if_not_done=only_if_not_done, skip_in_progress=True)
        if ok:
            removed += 1
        else:
            skipped += 1

    logger.info(
        "remove_by_keyword %r: removed=%d, skipped=%d", keyword, removed, skipped
    )
    return removed, skipped


def purge_status(
    conn: sqlite3.Connection,
    status: str,
    dry_run: bool = False,
) -> int:
    """
    Remove all videos with a given job status. A job that has changed status by the time
    its turn comes (a worker claimed it) is left alone.
    Returns count of records that would be / were removed.
    """
    rows = conn.execute(
        "SELECT video_id FROM jobs WHERE status = ?", (status,)
    ).fetchall()

    count = len(rows)
    if dry_run or count == 0:
        return count

    removed = sum(
        remove_video(conn, row["video_id"], only_if_not_done=False, required_status=status)
        for row in rows
    )
    logger.info("purge_status %r: removed %d of %d records", status, removed, count)
    return removed


# Every table that holds data, children before the tables they reference. The last four
# only exist when sqlite-vec has been loaded. The full-text tables follow by trigger.
_DATA_TABLES = (
    "knowledge_index", "artifacts", "video_keywords", "jobs", "videos",
    "articles", "search_runs",
    "vec_notes", "note_embeddings", "vec_chunks", "chunk_embeddings",
)


def _existing_data_tables(conn: sqlite3.Connection) -> list[str]:
    existing = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    return [t for t in _DATA_TABLES if t in existing]


def count_all_records(conn: sqlite3.Connection) -> dict[str, int]:
    """Rows per table, for every table reset_database() clears. Empty tables are left out."""
    counts = {}
    for table in _existing_data_tables(conn):
        if table.startswith("vec_"):
            continue  # same rows as note_embeddings/chunk_embeddings, and needs sqlite-vec
        n = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
        if n:
            counts[table] = n
    return counts


def reset_database(conn: sqlite3.Connection) -> None:
    """
    Wipe all data from all tables. Schema is preserved.
    This is destructive and irreversible. All or nothing: raises sqlite3.OperationalError
    and deletes nothing if the vector tables exist but sqlite-vec is not loaded.
    """
    with transaction(conn):
        for table in _existing_data_tables(conn):
            conn.execute(f"DELETE FROM {table}")
        # Rebuild FTS if present
        try:
            conn.execute("DELETE FROM knowledge_fts")
        except Exception:
            pass

    logger.warning("Database has been fully reset — all records deleted")


def get_queue_summary(conn: sqlite3.Connection) -> dict[str, int]:
    """Return count of jobs per status."""
    rows = conn.execute(
        "SELECT status, COUNT(*) as cnt FROM jobs GROUP BY status ORDER BY status"
    ).fetchall()
    return {r["status"]: r["cnt"] for r in rows}
