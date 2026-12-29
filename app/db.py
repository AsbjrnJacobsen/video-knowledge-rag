"""Database layer for Video Knowledge Extractor."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Generator

from app.logging_setup import get_logger

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Connection helpers
# ---------------------------------------------------------------------------

def get_connection(db_path: Path) -> sqlite3.Connection:
    """Open a SQLite connection with sensible defaults."""
    conn = sqlite3.connect(str(db_path), timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    conn.execute("PRAGMA synchronous=NORMAL")
    return conn


@contextmanager
def transaction(conn: sqlite3.Connection) -> Generator[sqlite3.Connection, None, None]:
    """Context manager for explicit transactions."""
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise


# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS videos (
    video_id            TEXT PRIMARY KEY,
    source_type         TEXT NOT NULL DEFAULT 'youtube',
    url                 TEXT,
    title               TEXT,
    channel             TEXT,
    duration_seconds    INTEGER,
    published_at        TEXT,
    description         TEXT,
    video_type          TEXT,
    visual_importance_score  REAL,
    transcript_quality_score REAL,
    processing_confidence    REAL,
    status              TEXT NOT NULL DEFAULT 'DISCOVERED',
    output_folder       TEXT,
    created_at          TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at          TEXT NOT NULL DEFAULT (datetime('now')),
    processed_at        TEXT
);

CREATE TABLE IF NOT EXISTS video_keywords (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    video_id     TEXT NOT NULL,
    keyword      TEXT NOT NULL,
    discovered_at TEXT NOT NULL DEFAULT (datetime('now')),
    UNIQUE(video_id, keyword),
    FOREIGN KEY (video_id) REFERENCES videos(video_id)
);

CREATE TABLE IF NOT EXISTS jobs (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    video_id     TEXT NOT NULL UNIQUE,
    status       TEXT NOT NULL DEFAULT 'DISCOVERED',
    strategy     TEXT,
    priority     INTEGER NOT NULL DEFAULT 50,
    attempts     INTEGER NOT NULL DEFAULT 0,
    last_error   TEXT,
    created_at   TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at   TEXT NOT NULL DEFAULT (datetime('now')),
    started_at   TEXT,
    finished_at  TEXT,
    FOREIGN KEY (video_id) REFERENCES videos(video_id)
);

CREATE TABLE IF NOT EXISTS artifacts (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    video_id      TEXT NOT NULL,
    artifact_type TEXT NOT NULL,
    path          TEXT NOT NULL,
    created_at    TEXT NOT NULL DEFAULT (datetime('now')),
    FOREIGN KEY (video_id) REFERENCES videos(video_id)
);

CREATE TABLE IF NOT EXISTS knowledge_index (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    video_id   TEXT NOT NULL,
    title      TEXT,
    channel    TEXT,
    text       TEXT,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    FOREIGN KEY (video_id) REFERENCES videos(video_id)
);

CREATE TABLE IF NOT EXISTS search_runs (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    keyword      TEXT NOT NULL,
    variant      TEXT,
    sort_mode    TEXT NOT NULL DEFAULT 'relevance',
    ran_at       TEXT NOT NULL DEFAULT (datetime('now')),
    results_found INTEGER NOT NULL DEFAULT 0,
    results_new   INTEGER NOT NULL DEFAULT 0
);

CREATE INDEX IF NOT EXISTS idx_jobs_status ON jobs(status);
CREATE INDEX IF NOT EXISTS idx_artifacts_video_id ON artifacts(video_id);
CREATE INDEX IF NOT EXISTS idx_video_keywords_video_id ON video_keywords(video_id);
CREATE INDEX IF NOT EXISTS idx_video_keywords_keyword ON video_keywords(keyword);
CREATE INDEX IF NOT EXISTS idx_search_runs_keyword ON search_runs(keyword, ran_at);

CREATE TABLE IF NOT EXISTS articles (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    article_id   TEXT UNIQUE NOT NULL,
    source       TEXT NOT NULL,
    url          TEXT,
    title        TEXT,
    authors      TEXT,
    published_at TEXT,
    abstract     TEXT,
    content      TEXT,
    fetched_at   TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS idx_articles_source ON articles(source);
"""

FTS5_SQL = """
CREATE VIRTUAL TABLE IF NOT EXISTS knowledge_fts USING fts5(
    video_id UNINDEXED,
    title,
    channel,
    text,
    content='knowledge_index',
    content_rowid='id'
);

CREATE TRIGGER IF NOT EXISTS knowledge_index_ai AFTER INSERT ON knowledge_index BEGIN
    INSERT INTO knowledge_fts(rowid, video_id, title, channel, text)
    VALUES (new.id, new.video_id, new.title, new.channel, new.text);
END;

CREATE TRIGGER IF NOT EXISTS knowledge_index_ad AFTER DELETE ON knowledge_index BEGIN
    INSERT INTO knowledge_fts(knowledge_fts, rowid, video_id, title, channel, text)
    VALUES ('delete', old.id, old.video_id, old.title, old.channel, old.text);
END;

CREATE TRIGGER IF NOT EXISTS knowledge_index_au AFTER UPDATE ON knowledge_index BEGIN
    INSERT INTO knowledge_fts(knowledge_fts, rowid, video_id, title, channel, text)
    VALUES ('delete', old.id, old.video_id, old.title, old.channel, old.text);
    INSERT INTO knowledge_fts(rowid, video_id, title, channel, text)
    VALUES (new.id, new.video_id, new.title, new.channel, new.text);
END;

CREATE VIRTUAL TABLE IF NOT EXISTS article_fts USING fts5(
    article_id UNINDEXED,
    title,
    authors,
    abstract,
    content,
    content='articles',
    content_rowid='id'
);

CREATE TRIGGER IF NOT EXISTS articles_ai AFTER INSERT ON articles BEGIN
    INSERT INTO article_fts(rowid, article_id, title, authors, abstract, content)
    VALUES (new.id, new.article_id, new.title, new.authors, new.abstract, new.content);
END;

CREATE TRIGGER IF NOT EXISTS articles_ad AFTER DELETE ON articles BEGIN
    INSERT INTO article_fts(article_fts, rowid, article_id, title, authors, abstract, content)
    VALUES ('delete', old.id, old.article_id, old.title, old.authors, old.abstract, old.content);
END;

CREATE TRIGGER IF NOT EXISTS articles_au AFTER UPDATE ON articles BEGIN
    INSERT INTO article_fts(article_fts, rowid, article_id, title, authors, abstract, content)
    VALUES ('delete', old.id, old.article_id, old.title, old.authors, old.abstract, old.content);
    INSERT INTO article_fts(rowid, article_id, title, authors, abstract, content)
    VALUES (new.id, new.article_id, new.title, new.authors, new.abstract, new.content);
END;
"""


def init_db(db_path: Path) -> tuple[sqlite3.Connection, bool]:
    """
    Initialize the database, create schema.
    Returns (connection, fts5_available).
    """
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = get_connection(db_path)

    with transaction(conn):
        conn.executescript(SCHEMA_SQL)

    # Try to enable FTS5
    fts5_available = _try_enable_fts5(conn)

    # Apply incremental migrations (idempotent)
    apply_migrations(conn)

    logger.info("Database initialized at %s (FTS5: %s)", db_path, fts5_available)
    return conn, fts5_available


def _try_enable_fts5(conn: sqlite3.Connection) -> bool:
    """Attempt to create FTS5 virtual table. Return True if successful."""
    try:
        conn.executescript(FTS5_SQL)
        conn.commit()
        return True
    except sqlite3.OperationalError as e:
        logger.warning("FTS5 not available, falling back to LIKE search: %s", e)
        return False


# ---------------------------------------------------------------------------
# Stale job recovery
# ---------------------------------------------------------------------------

IN_PROGRESS_STATUSES = {
    "ANALYZING_METADATA",
    "INSPECTING_CAPTIONS",
    "STRATEGY_SELECTED",
    "DOWNLOADING_CAPTIONS",
    "DOWNLOADING_AUDIO",
    "DOWNLOADING_VIDEO",
    "TRANSCRIBING",
    "SCREENSHOTTING",
    "ANALYZING_WITH_LLM",
    "INDEXING",
}


def reset_stale_jobs(conn: sqlite3.Connection, older_than_hours: float) -> int:
    """
    Put jobs back in the queue when their worker has died.

    A job counts as dead when its status has not changed for `older_than_hours`.
    Every pipeline step updates the status and has its own timeout, so a live
    worker stays well inside the default (config: stale_job_hours). 0 resets every
    in-progress job and is only safe when no worker is running.
    Returns number of jobs reset.
    """
    placeholders = ",".join("?" * len(IN_PROGRESS_STATUSES))
    statuses = list(IN_PROGRESS_STATUSES)

    with transaction(conn):
        cur = conn.execute(
            f"""
            UPDATE jobs
            SET status = 'QUEUED',
                last_error = 'Reset: no progress, worker presumed dead',
                claim_token = NULL,
                updated_at = datetime('now')
            WHERE status IN ({placeholders})
              AND datetime(updated_at) <= datetime('now', ?)
            """,
            statuses + [f"-{older_than_hours * 3600:.0f} seconds"],
        )
    count = cur.rowcount
    if count:
        logger.warning("Reset %d stale in-progress jobs to QUEUED", count)
    return count


# ---------------------------------------------------------------------------
# Status counts helper
# ---------------------------------------------------------------------------

def get_status_counts(conn: sqlite3.Connection) -> dict[str, int]:
    """Return a dict of job status -> count."""
    rows = conn.execute(
        "SELECT status, COUNT(*) as cnt FROM jobs GROUP BY status ORDER BY status"
    ).fetchall()
    return {row["status"]: row["cnt"] for row in rows}


def get_video_count(conn: sqlite3.Connection) -> int:
    return conn.execute("SELECT COUNT(*) FROM videos").fetchone()[0]


def get_artifact_count(conn: sqlite3.Connection) -> int:
    return conn.execute("SELECT COUNT(*) FROM artifacts").fetchone()[0]


# ---------------------------------------------------------------------------
# Schema migrations
# ---------------------------------------------------------------------------

def apply_migrations(conn: sqlite3.Connection) -> None:
    """
    Apply incremental schema changes to an existing database.
    Safe to call on every startup — each migration is idempotent.
    """
    _add_column_if_missing(conn, "videos", "category", "TEXT")
    _add_column_if_missing(conn, "videos", "relevance_status", "TEXT")
    _add_column_if_missing(conn, "videos", "relevance_reason", "TEXT")
    _add_column_if_missing(conn, "videos", "relevance_checked_at", "TEXT")
    _add_column_if_missing(conn, "videos", "grade", "INTEGER")
    _add_column_if_missing(conn, "jobs", "claim_token", "TEXT")


_MIGRATION_ALLOWED_TABLES = {
    "videos", "jobs", "artifacts", "video_keywords", "knowledge_index", "search_runs", "articles"
}
_MIGRATION_ALLOWED_TYPES = {"TEXT", "INTEGER", "REAL", "BLOB", "NUMERIC"}


def _add_column_if_missing(
    conn: sqlite3.Connection,
    table: str,
    column: str,
    col_type: str,
) -> None:
    if table not in _MIGRATION_ALLOWED_TABLES:
        raise ValueError(f"Migration: unknown table {table!r}")
    if col_type.upper() not in _MIGRATION_ALLOWED_TYPES:
        raise ValueError(f"Migration: unknown column type {col_type!r}")
    cols = [row[1] for row in conn.execute(f"PRAGMA table_info({table})").fetchall()]
    if column not in cols:
        conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {col_type}")
        conn.commit()
        logger.info("Migration: added column %s.%s", table, column)
