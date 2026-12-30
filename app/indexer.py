"""Search index management for Video Knowledge Extractor."""

from __future__ import annotations

import json
import re
import sqlite3
from pathlib import Path
from typing import Any, Optional

from app.db import transaction
from app.logging_setup import get_logger
from app.utils import has_real_transcript, is_placeholder_note, utc_now

logger = get_logger(__name__)

_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "but", "by", "can", "could",
    "did", "do", "does", "for", "from", "get", "got", "had", "has", "have", "how",
    "i", "if", "in", "into", "is", "it", "its", "may", "me", "might", "must", "my",
    "of", "on", "or", "our", "shall", "should", "so", "some", "such", "than", "that",
    "the", "their", "them", "then", "there", "these", "they", "this", "to", "was",
    "we", "were", "what", "when", "where", "which", "who", "why", "will", "with",
    "wonder", "would", "you", "your",
}


def index_video(
    conn: sqlite3.Connection,
    fts5_available: bool,
    video_id: str,
    title: str,
    channel: str,
    output_dir: Path,
    global_index_path: Path,
    vec_available: bool = False,
    embedding_model: str = "nomic-embed-text",
    embedding_base_url: str = "http://localhost:11434",
    retrieval_granularity: str = "video",
) -> bool:
    """
    Index a processed video's content for search.
    Updates knowledge_index table and global_index.jsonl.
    Returns False if the video was left out (no real content, or marked not useful).
    """
    # A video the user has explicitly marked not useful should never enter the
    # search/embedding index, even on a bulk reindex-all — relevance_status only
    # blocks future queueing on its own, so this check is what actually keeps a
    # manual "not useful" verdict from resurrecting itself.
    relevance_row = conn.execute(
        "SELECT relevance_status FROM videos WHERE video_id = ?", (video_id,)
    ).fetchone()
    if relevance_row and relevance_row[0] == "manual_not_useful":
        logger.info("Skipping index for %s — marked manual_not_useful", video_id)
        return False

    # Collect text from transcripts and notes
    text_parts: list[str] = []
    transcript_content = ""
    note_contents: list[str] = []

    for rel_path in [
        "transcripts/transcript_clean.md",
        "notes/summary.md",
        "notes/knowledge.md",
        "notes/key_points.md",
        "notes/action_items.md",
    ]:
        f = output_dir / rel_path
        if f.exists():
            content = f.read_text(encoding="utf-8", errors="replace")
            if content.strip():
                text_parts.append(content)
                if rel_path == "transcripts/transcript_clean.md":
                    transcript_content = content
                else:
                    note_contents.append(content)

    combined_text = "\n\n---\n\n".join(text_parts)

    if not combined_text.strip():
        logger.warning("No text content to index for %s", video_id)
        return False

    # Whisper hallucinates short fabricated sentences on silent/near-silent audio,
    # and the LLM writes a "no content" disclaimer when handed such a transcript —
    # both pass the "non-empty" check above but carry zero real knowledge. Keeping
    # them out of the FTS/vector index avoids polluting search with near-duplicate
    # boilerplate that can outrank genuinely relevant videos.
    if not has_real_transcript(transcript_content) and not any(
        not is_placeholder_note(c) for c in note_contents
    ):
        logger.info("Skipping index for %s — no real transcript or note content", video_id)
        return False

    # Upsert into knowledge_index
    existing = conn.execute(
        "SELECT id FROM knowledge_index WHERE video_id = ?", (video_id,)
    ).fetchone()

    with transaction(conn):
        if existing:
            conn.execute(
                """
                UPDATE knowledge_index
                SET title = ?, channel = ?, text = ?
                WHERE video_id = ?
                """,
                (title, channel, combined_text, video_id),
            )
        else:
            conn.execute(
                """
                INSERT INTO knowledge_index (video_id, title, channel, text, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (video_id, title, channel, combined_text, utc_now()),
            )

    logger.info("Indexed %s (%d chars)", video_id, len(combined_text))

    if vec_available:
        if retrieval_granularity == "chunk":
            # Q&A in chunk mode never reads
            # whole-video embeddings -- only chunk_embeddings/vec_chunks, built from
            # summary.md+key_points.md (the same files gather_context serves in chunk
            # mode). Embed chunks directly here instead of computing a whole-video
            # embedding nothing will ever query, and instead of leaving newly-processed
            # videos needing a separate manual `embed-chunks` backfill.
            from app.embeddings import chunk_text, store_chunk_embeddings
            chunk_parts = []
            for note in ("notes/summary.md", "notes/key_points.md"):
                f = output_dir / note
                if f.exists():
                    content = f.read_text(encoding="utf-8", errors="replace").strip()
                    if content:
                        chunk_parts.append(content)
            if any(not is_placeholder_note(p) for p in chunk_parts):
                chunks = chunk_text("\n\n".join(chunk_parts))
                store_chunk_embeddings(
                    conn, video_id, chunks, embedding_model, embedding_base_url,
                    source_file="notes",
                )
        else:
            from app.embeddings import store_embedding
            store_embedding(conn, video_id, combined_text[:8000], embedding_model, embedding_base_url)

    # Append to global_index.jsonl
    _append_to_global_index(
        global_index_path,
        video_id=video_id,
        title=title,
        channel=channel,
        output_dir=str(output_dir),
        text_length=len(combined_text),
    )
    return True


def _append_to_global_index(
    index_path: Path,
    **kwargs: Any,
) -> None:
    """Append or update an entry in global_index.jsonl.

    Fast path: if the video_id is not already in the file, just append (O(n) read, O(1) write).
    Slow path: full read+rewrite only when re-indexing an existing video.
    """
    index_path.parent.mkdir(parents=True, exist_ok=True)
    entry = {**kwargs, "indexed_at": utc_now()}
    video_id = str(kwargs.get("video_id", ""))

    if not index_path.exists():
        with open(index_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        return

    raw = index_path.read_text(encoding="utf-8")

    # Fast path: video not yet indexed — just append without rewriting the whole file
    if video_id and f'"video_id": "{video_id}"' not in raw:
        with open(index_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        return

    # Slow path: re-processing an existing video — replace its entry in-place
    entries: list[dict] = []
    replaced = False
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            existing = json.loads(line)
            if existing.get("video_id") == video_id:
                entries.append(entry)
                replaced = True
            else:
                entries.append(existing)
        except json.JSONDecodeError:
            pass

    if not replaced:
        entries.append(entry)

    with open(index_path, "w", encoding="utf-8") as f:
        for e in entries:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")


def reindex_from_output(
    conn: sqlite3.Connection,
    fts5_available: bool,
    output_path: Path,
    global_index_path: Path,
    limit: Optional[int] = None,
    vec_available: bool = False,
    embedding_model: str = "nomic-embed-text",
    embedding_base_url: str = "http://localhost:11434",
    retrieval_granularity: str = "video",
) -> tuple[int, int]:
    """Scan output_path for processed video folders and index any missing from knowledge_index.

    Reads metadata.json from each folder to get video_id, title, channel.
    Upserts a minimal videos row if the video isn't in the DB at all (e.g. processed on another machine).
    Returns (indexed_count, skipped_count).
    """
    # The web page and `export` list the videos that have a finished job. An indexed video can lack one
    # if it was imported by an older version. A job that exists is left as it is.
    with transaction(conn):
        conn.execute(
            "INSERT OR IGNORE INTO jobs (video_id, status) SELECT ki.video_id, 'DONE_HIGH_CONFIDENCE' "
            "FROM knowledge_index ki JOIN videos v ON v.video_id = ki.video_id"
        )
    already_indexed: set[str] = set(
        r[0] for r in conn.execute("SELECT video_id FROM knowledge_index")
    )

    indexed = 0
    skipped = 0

    for meta_file in output_path.rglob("metadata.json"):
        if limit is not None and indexed >= limit:
            break

        vid_dir = meta_file.parent

        try:
            meta = json.loads(meta_file.read_text(encoding="utf-8", errors="replace"))
        except Exception:
            continue

        video_id = meta.get("video_id", "")
        if not video_id:
            continue

        if video_id in already_indexed:
            skipped += 1
            continue

        title = meta.get("title") or vid_dir.name
        channel = meta.get("channel") or ""
        url = meta.get("url") or ""
        source_type = meta.get("source_type") or "youtube"

        existing = conn.execute(
            "SELECT output_folder FROM videos WHERE video_id = ?", (video_id,)
        ).fetchone()

        with transaction(conn):
            if existing is None:
                conn.execute(
                    "INSERT INTO videos "
                    "(video_id, source_type, url, title, channel, status, output_folder, created_at, updated_at) "
                    "VALUES (?, ?, ?, ?, ?, 'DONE_HIGH_CONFIDENCE', ?, ?, ?)",
                    (video_id, source_type, url, title, channel, str(vid_dir), utc_now(), utc_now()),
                )
            elif not existing[0]:
                conn.execute(
                    "UPDATE videos SET output_folder = ?, updated_at = ? WHERE video_id = ?",
                    (str(vid_dir), utc_now(), video_id),
                )

        was_indexed = index_video(
            conn, fts5_available, video_id, title, channel, vid_dir,
            global_index_path, vec_available, embedding_model, embedding_base_url,
            retrieval_granularity,
        )
        already_indexed.add(video_id)
        if not was_indexed:
            continue
        with transaction(conn):
            conn.execute(
                "INSERT OR IGNORE INTO jobs (video_id, status) VALUES (?, 'DONE_HIGH_CONFIDENCE')", (video_id,)
            )
        indexed += 1

        if indexed % 100 == 0:
            logger.info("reindex-all: %d indexed so far", indexed)

    return indexed, skipped


def search_knowledge(
    conn: sqlite3.Connection,
    fts5_available: bool,
    query: str,
    limit: int = 10,
) -> list[dict[str, Any]]:
    """
    Search the knowledge index.
    Uses FTS5 if available, falls back to LIKE search.
    """
    if fts5_available:
        return _fts5_search(conn, query, limit)
    else:
        return _like_search(conn, query, limit)


def _fts5_query(query: str) -> str:
    """Strip FTS5 special characters and return a clean OR-joined word query."""
    raw = re.sub(r"[^\w\s]", " ", query, flags=re.UNICODE).split()
    seen: set[str] = set()
    words = []
    for w in raw:
        lw = w.lower()
        if len(lw) > 2 and lw not in seen and lw not in _STOPWORDS:
            seen.add(lw)
            words.append(w)
    words = words[:20]
    if not words:
        return ""
    return " OR ".join(words)


def _fts5_search(
    conn: sqlite3.Connection,
    query: str,
    limit: int,
) -> list[dict[str, Any]]:
    fts_query = _fts5_query(query)
    if not fts_query:
        return _like_search(conn, query, limit)
    try:
        rows = conn.execute(
            """
            SELECT ki.video_id, ki.title, ki.channel,
                   snippet(knowledge_fts, 3, '[', ']', '...', 30) as text
            FROM knowledge_fts
            JOIN knowledge_index ki ON knowledge_fts.rowid = ki.id
            WHERE knowledge_fts MATCH ?
            ORDER BY rank
            LIMIT ?
            """,
            (fts_query, limit),
        ).fetchall()
        return [dict(r) for r in rows]
    except Exception as e:
        logger.warning("FTS5 search failed, falling back to LIKE: %s", e)
        return _like_search(conn, query, limit)


def _like_search(
    conn: sqlite3.Connection,
    query: str,
    limit: int,
) -> list[dict[str, Any]]:
    pattern = f"%{query}%"
    rows = conn.execute(
        """
        SELECT video_id, title, channel,
               SUBSTR(text, MAX(1, INSTR(LOWER(text), LOWER(?)) - 50), 200) as text
        FROM knowledge_index
        WHERE LOWER(title) LIKE LOWER(?)
           OR LOWER(channel) LIKE LOWER(?)
           OR LOWER(text) LIKE LOWER(?)
        LIMIT ?
        """,
        (query, pattern, pattern, pattern, limit),
    ).fetchall()
    return [dict(r) for r in rows]
