"""
Shared retrieval for the Q&A path (ask-notes, chat CLI, web chat).

Previously the FTS5+vector fusion, note-file reading, and external-article
lookup were copy-pasted three times (cmd_ask_notes, cmd_chat in app/main.py,
and _gather_chat_context in app/server.py) with the same hand-rolled
reciprocal-rank-fusion formula. This module is the single source of truth so
retrieval-tuning (top_k, fusion weights, context budget) only needs editing
in one place, and so an eval harness can exercise the exact same code path
production callers use.
"""
from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass, field
from typing import Optional

from app.config import Config

_STOPWORDS = frozenset({
    "this", "that", "these", "those", "with", "from", "your", "have", "does",
    "what", "when", "where", "which", "would", "could", "should", "about",
    "into", "them", "they", "will", "just", "also", "than", "then", "their",
})


def _content_words(text: str) -> set[str]:
    """Lowercase words of length >=4, minus a small stopword list — used by the
    entity-overlap grounding check (qa_entity_overlap_filter). Deliberately not a full
    stopword list or a stemmer: this only needs to catch total lexical non-overlap
    (e.g. a Danish question against English notes, or a keyword-only FTS match with no
    real topical connection), not do precise retrieval."""
    return {
        w for w in re.findall(r"[^\W\d_]+", text.lower(), flags=re.UNICODE)
        if len(w) >= 4 and w not in _STOPWORDS
    }


@dataclass
class Source:
    type: str          # "video" or "article"
    id: str            # video_id or article_id
    title: str = ""
    label: str = ""     # e.g. external article source ("WIKIPEDIA")


@dataclass
class ContextResult:
    parts: list[str] = field(default_factory=list)
    video_ids: list[str] = field(default_factory=list)   # videos actually selected by fusion (before article lookup)
    sources: list[Source] = field(default_factory=list)  # everything actually included in the assembled context


def gather_context(
    conn: sqlite3.Connection,
    vec_enabled: bool,
    cfg: Config,
    question: str,
    k: Optional[int] = None,
    max_chars: Optional[int] = None,
    article_limit: int = 3,
    fts5_available: bool = True,
) -> ContextResult:
    """
    Retrieve and assemble Q&A context for `question`: FTS5 + vector search over
    per-video notes, fused by a weighted reciprocal-rank score (vector weighted
    higher — see fts_rank_offset/vec_rank_offset below), then supplemented with
    external articles. Truncates to max_chars.
    """
    from app.embeddings import vec_search, vec_search_chunks
    from app.indexer import search_knowledge
    from app.sources import search_articles

    k = k if k is not None else getattr(cfg, "ask_notes_top_k", 5)
    max_chars = max_chars if max_chars is not None else getattr(cfg, "qa_context_max_chars", cfg.llm_max_transcript_chars)
    fts_offset = getattr(cfg, "qa_fts_rank_offset", 80)
    vec_offset = getattr(cfg, "qa_vec_rank_offset", 40)
    granularity = getattr(cfg, "retrieval_granularity", "video")

    fts_results = search_knowledge(conn, fts5_available, question, limit=k * 2)

    # chunk mode: the vector leg searches chunk embeddings and collapses each
    # video to its best (lowest-distance) chunk, so fusion/top-k/citations keep
    # their per-video shape — only the assembled content per video changes.
    chunk_hits: dict[str, list[tuple[float, int, str]]] = {}
    if vec_enabled and granularity == "chunk":
        max_dist = getattr(cfg, "qa_chunk_max_distance", 0.0)
        for vid, idx, txt, dist in vec_search_chunks(
            conn, question, cfg.embedding_model, cfg.embedding_base_url, limit=k * 6
        ):
            # Distance gate: transcript fragments are topically adjacent to lots of
            # out-of-scope questions (insect life cycles ~ butterfly life cycle), which
            # defeats the prompt's "context doesn't address this -> decline" rule. Far
            # hits are dropped; if nothing survives, the fallback below hands the
            # question video-mode context, which declines correctly.
            if max_dist and dist > max_dist:
                continue
            chunk_hits.setdefault(vid, []).append((dist, idx, txt))
    if chunk_hits:
        vec_results = sorted(
            ((vid, min(hits)[0]) for vid, hits in chunk_hits.items()),
            key=lambda t: t[1],
        )[: k * 2]
    else:
        # video mode, or chunk mode before/without backfill (empty chunk tables
        # must not silently degrade retrieval to FTS-only).
        vec_results = (
            vec_search(conn, question, cfg.embedding_model, cfg.embedding_base_url, limit=k * 2)
            if vec_enabled else []
        )

    # Weighted reciprocal-rank fusion: full-sentence questions make bag-of-words FTS
    # overlap a much noisier signal than embedding similarity (observed: a
    # waxworm question returned 0/10 relevant FTS hits — all black soldier fly larvae
    # videos — while vector search returned 10/10 relevant hits). Vector is weighted
    # roughly 2x by default (smaller offset -> larger score contribution per rank).
    scores: dict[str, float] = {}
    for rank, r in enumerate(fts_results):
        scores[r["video_id"]] = scores.get(r["video_id"], 0) + 1 / (fts_offset + rank)
    for rank, (vid, _dist) in enumerate(vec_results):
        scores[vid] = scores.get(vid, 0) + 1 / (vec_offset + rank)

    top_ids = sorted(scores, key=lambda v: scores[v], reverse=True)[:k]

    if (
        granularity == "chunk" and chunk_hits
        and getattr(cfg, "qa_chunk_max_distance", 0.0)
        and getattr(cfg, "qa_fts_only_fallback_drop", False)
    ):
        # qa_chunk_max_distance gates the vector leg's OWN candidates (chunk_hits), but fused
        # top_ids can still admit a video purely on FTS keyword overlap even when every one of
        # its chunks failed that distance gate (or it had none at all) — such a video would
        # otherwise fall through to the ungated full-notes read below, defeating the gate.
        top_ids = [vid for vid in top_ids if vid in chunk_hits]

    entity_filter = getattr(cfg, "qa_entity_overlap_filter", False)
    entity_min_words = getattr(cfg, "qa_entity_overlap_min_words", 1)
    question_words = _content_words(question) if entity_filter else set()

    result = ContextResult()
    total_chars = 0

    for vid in top_ids:
        if total_chars >= max_chars:
            break
        row = conn.execute(
            "SELECT title, output_folder FROM videos WHERE video_id = ?", (vid,)
        ).fetchone()
        if not row or not row["output_folder"]:
            continue
        title = row["title"] or vid
        if vid in chunk_hits and getattr(cfg, "qa_chunk_content", "excerpt") == "excerpt":
            # Excerpt assembly: up to 3 best chunks for this video, re-ordered by
            # position in the source text so the excerpt reads front-to-back.
            best = sorted(chunk_hits[vid])[:3]
            body = "\n[...]\n".join(txt for _dist, _idx, txt in sorted(best, key=lambda t: t[1]))
            chunk = f"### {title}\n{body}"
        else:
            folder = cfg.resolve_path(row["output_folder"])
            parts = []
            for note in ("notes/summary.md", "notes/key_points.md"):
                f = folder / note
                if f.exists():
                    parts.append(f.read_text(encoding="utf-8", errors="replace").strip())
            if not parts:
                continue
            chunk = f"### {title}\n" + "\n\n".join(parts)
        if question_words and len(question_words & _content_words(chunk)) < entity_min_words:
            # Deterministic lexical grounding gate (qa_entity_overlap_filter): the
            # embedding distance gate alone can confidently admit a topically-adjacent
            # but substantively unrelated video — require the candidate's own assembled content to share at
            # least qa_entity_overlap_min_words real words with the question before
            # trusting it as context.
            continue
        if total_chars + len(chunk) > max_chars:
            chunk = chunk[: max_chars - total_chars]
        result.parts.append(chunk)
        result.video_ids.append(vid)
        result.sources.append(Source(type="video", id=vid, title=title))
        total_chars += len(chunk)

    for art in search_articles(conn, question, limit=article_limit):
        if total_chars >= max_chars:
            break
        body = (art.get("abstract") or art.get("content") or "")[:3000].strip()
        if not body:
            continue
        label = (art.get("source") or "external").upper()
        title = art.get("title") or art.get("article_id", "")
        chunk = f"### [{label}] {title}\n{body}"
        if total_chars + len(chunk) > max_chars:
            chunk = chunk[: max_chars - total_chars]
        result.parts.append(chunk)
        result.sources.append(Source(type="article", id=art["article_id"], title=title, label=label))
        total_chars += len(chunk)

    return result
