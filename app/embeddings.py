"""Vector embeddings via Ollama + sqlite-vec storage."""
from __future__ import annotations

import json
import sqlite3
import struct
import urllib.error
import urllib.request
from typing import Optional

from app.db import transaction
from app.logging_setup import get_logger

logger = get_logger(__name__)

_DIM = 768  # nomic-embed-text


def init_vec(conn: sqlite3.Connection) -> bool:
    try:
        import sqlite_vec
        conn.enable_load_extension(True)
        sqlite_vec.load(conn)
        conn.enable_load_extension(False)
    except Exception as e:
        logger.warning("sqlite-vec unavailable: %s", e)
        return False
    try:
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS note_embeddings (
                rowid    INTEGER PRIMARY KEY,
                video_id TEXT NOT NULL UNIQUE
            );
            CREATE VIRTUAL TABLE IF NOT EXISTS vec_notes USING vec0(
                embedding float[768]
            );
            CREATE TABLE IF NOT EXISTS chunk_embeddings (
                rowid       INTEGER PRIMARY KEY,
                video_id    TEXT NOT NULL,
                chunk_index INTEGER NOT NULL,
                chunk_text  TEXT NOT NULL,
                source_file TEXT NOT NULL DEFAULT 'knowledge_index',
                char_start  INTEGER NOT NULL,
                char_end    INTEGER NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_chunk_embeddings_video
                ON chunk_embeddings(video_id);
            CREATE VIRTUAL TABLE IF NOT EXISTS vec_chunks USING vec0(
                embedding float[768]
            );
        """)
        conn.commit()
        return True
    except Exception as e:
        logger.warning("vec table init failed: %s", e)
        return False


def _embed(text: str, model: str, base_url: str) -> Optional[list[float]]:
    url = base_url.rstrip("/") + "/api/embed"
    # nomic-embed-text has a 2048-token context limit. Multilingual text (Chinese,
    # Japanese, etc.) runs ~2-4 chars/token, so 8000 chars can easily overflow.
    # Start at 4000 chars and halve on 400 until it fits.
    char_limit = 4000
    while char_limit >= 500:
        body = json.dumps({"model": model, "input": text[:char_limit]}).encode()
        try:
            req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=30) as r:
                return json.loads(r.read())["embeddings"][0]
        except urllib.error.HTTPError as e:
            if e.code == 400:
                char_limit //= 2
                continue
            logger.warning("Embedding failed: %s", e)
            return None
        except urllib.error.URLError as e:
            # Endpoint unreachable (host asleep, Ollama not running). Vector
            # search is now unavailable — callers silently fall back to FTS5,
            # so make the degradation explicit and actionable.
            logger.warning(
                "Embedding endpoint unreachable at %s (%s) — vector search "
                "disabled, falling back to keyword-only retrieval.", url, e.reason
            )
            return None
        except Exception as e:
            logger.warning("Embedding failed: %s", e)
            return None
    return None


def _storable(vec: Optional[list[float]]) -> bool:
    """False if there is no vector, or one the vector tables cannot hold."""
    if vec is not None and len(vec) != _DIM:
        logger.warning("The embedding has %d dimensions, the database needs %d — check embedding_model",
                       len(vec), _DIM)
        return False
    return vec is not None


def _pack(vec: list[float]) -> bytes:
    return struct.pack(f"{len(vec)}f", *vec)


def store_embedding(conn: sqlite3.Connection, video_id: str, text: str,
                    model: str, base_url: str) -> bool:
    vec = _embed(text, model, base_url)
    if not _storable(vec):
        return False
    with transaction(conn):  # all or nothing: a failed insert must not cost the old vector
        row = conn.execute("SELECT rowid FROM note_embeddings WHERE video_id = ?", (video_id,)).fetchone()
        if row:
            conn.execute("DELETE FROM vec_notes WHERE rowid = ?", (row[0],))
            conn.execute("DELETE FROM note_embeddings WHERE video_id = ?", (video_id,))
        cur = conn.execute("INSERT INTO note_embeddings (video_id) VALUES (?)", (video_id,))
        conn.execute("INSERT INTO vec_notes (rowid, embedding) VALUES (?, ?)", (cur.lastrowid, _pack(vec)))
    return True


def vec_search(conn: sqlite3.Connection, query: str, model: str, base_url: str,
               limit: int = 10) -> list[tuple[str, float]]:
    vec = _embed(query, model, base_url)
    if vec is None:
        return []
    try:
        rows = conn.execute(
            "SELECT ne.video_id, vn.distance FROM vec_notes vn "
            "JOIN note_embeddings ne ON vn.rowid = ne.rowid "
            "WHERE vn.embedding MATCH ? AND k = ? ORDER BY vn.distance",
            (_pack(vec), limit),
        ).fetchall()
        return [(r[0], r[1]) for r in rows]
    except Exception as e:
        logger.warning("vec_search failed: %s", e)
        return []


def count_embedded(conn: sqlite3.Connection) -> int:
    try:
        return conn.execute("SELECT COUNT(*) FROM note_embeddings").fetchone()[0]
    except Exception:
        return 0


# ---------------------------------------------------------------------------
# Chunk-level embeddings (retrieval_granularity: "chunk")
# ---------------------------------------------------------------------------

def chunk_text(text: str, chunk_size: int = 1000, overlap: int = 150) -> list[tuple[int, int, str]]:
    """
    Split text into overlapping chunks for embedding.
    Returns [(char_start, char_end, chunk)] — chunk_index is the list position.
    Prefers breaking at a paragraph or sentence boundary in the back half of the
    window so a fact isn't split mid-sentence more often than necessary.
    """
    text = text or ""
    n = len(text)
    chunks: list[tuple[int, int, str]] = []
    start = 0
    while start < n:
        end = min(start + chunk_size, n)
        if end < n:
            window = text[start:end]
            brk = max(window.rfind("\n\n"), window.rfind(". "), window.rfind(".\n"))
            if brk > chunk_size // 2:
                end = start + brk + 1
        piece = text[start:end].strip()
        if piece:
            chunks.append((start, end, piece))
        if end >= n:
            break
        # Advance to the next chunk's start, then nudge forward to a word boundary
        # so the overlap doesn't begin mid-word — bounded by `end` so this can never
        # push past the chunk we just closed (keeps the overlap invariant intact).
        next_start = max(end - overlap, start + 1)
        while next_start < end and not text[next_start - 1].isspace():
            next_start += 1
        start = next_start
    return chunks


def _embed_batch(texts: list[str], model: str, base_url: str) -> list[Optional[list[float]]]:
    """
    Embed several texts in one /api/embed call (Ollama accepts a list input).
    Falls back to per-item _embed() (which handles token-overflow halving) if
    the batch call fails, so one oversized item can't sink the whole batch.
    """
    url = base_url.rstrip("/") + "/api/embed"
    body = json.dumps({"model": model, "input": [t[:4000] for t in texts]}).encode()
    try:
        req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=120) as r:
            embs = json.loads(r.read())["embeddings"]
            if len(embs) == len(texts):
                return embs
    except Exception as e:
        logger.warning("Batch embedding failed (%s) — falling back to per-item calls.", e)
    return [_embed(t, model, base_url) for t in texts]


def store_chunk_embeddings(conn: sqlite3.Connection, video_id: str,
                           chunks: list[tuple[int, int, str]],
                           model: str, base_url: str,
                           source_file: str = "knowledge_index") -> int:
    """
    Replace all chunk embeddings for a video. Returns how many chunks were
    successfully embedded and stored (0 means nothing was changed: a video without
    embeddings will be picked up again by embed-chunks). Existing embeddings are only
    replaced by a complete new set.
    """
    if not chunks:
        return 0
    vecs: list[Optional[list[float]]] = []
    for i in range(0, len(chunks), 32):
        vecs.extend(_embed_batch([c[2] for c in chunks[i:i + 32]], model, base_url))
    usable = [_storable(v) for v in vecs]
    if not any(usable):
        return 0

    old = [r[0] for r in conn.execute(
        "SELECT rowid FROM chunk_embeddings WHERE video_id = ?", (video_id,))]
    if old and not all(usable):
        logger.warning("Only %d of %d chunks were embedded for %s — keeping the old embeddings",
                       sum(usable), len(chunks), video_id)
        return 0

    stored = 0
    with transaction(conn):  # all or nothing, as in store_embedding
        for rowid in old:
            conn.execute("DELETE FROM vec_chunks WHERE rowid = ?", (rowid,))
        conn.execute("DELETE FROM chunk_embeddings WHERE video_id = ?", (video_id,))

        for idx, ((start, end, piece), vec) in enumerate(zip(chunks, vecs)):
            if not usable[idx]:
                continue
            cur = conn.execute(
                "INSERT INTO chunk_embeddings (video_id, chunk_index, chunk_text, source_file, char_start, char_end) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (video_id, idx, piece, source_file, start, end),
            )
            conn.execute("INSERT INTO vec_chunks (rowid, embedding) VALUES (?, ?)",
                         (cur.lastrowid, _pack(vec)))
            stored += 1
    return stored


def vec_search_chunks(conn: sqlite3.Connection, query: str, model: str, base_url: str,
                      limit: int = 30) -> list[tuple[str, int, str, float]]:
    """Nearest chunks to the query: [(video_id, chunk_index, chunk_text, distance)]."""
    vec = _embed(query, model, base_url)
    if vec is None:
        return []
    try:
        rows = conn.execute(
            "SELECT ce.video_id, ce.chunk_index, ce.chunk_text, vc.distance "
            "FROM vec_chunks vc JOIN chunk_embeddings ce ON vc.rowid = ce.rowid "
            "WHERE vc.embedding MATCH ? AND k = ? ORDER BY vc.distance",
            (_pack(vec), limit),
        ).fetchall()
        return [(r[0], r[1], r[2], r[3]) for r in rows]
    except Exception as e:
        logger.warning("vec_search_chunks failed: %s", e)
        return []


def count_chunk_embedded(conn: sqlite3.Connection) -> tuple[int, int]:
    """(videos with chunk embeddings, total chunks)."""
    try:
        return (
            conn.execute("SELECT COUNT(DISTINCT video_id) FROM chunk_embeddings").fetchone()[0],
            conn.execute("SELECT COUNT(*) FROM chunk_embeddings").fetchone()[0],
        )
    except Exception:
        return (0, 0)
