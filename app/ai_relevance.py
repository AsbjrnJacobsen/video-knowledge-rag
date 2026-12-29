"""
AI relevance (usefulness) classification for Video Knowledge Extractor.

**RETIRED as a queue gate.** `grader.py`'s `grade` (1-5, set once at
discovery time from the same title/description inputs) and this module's
`relevance_status` were two overlapping LLM classifiers gating the same
queue, and because `classify-pending` could reclassify an already-QUEUED
video (unlike grading, which only touches DISCOVERED jobs), a video could
get permanently stranded in QUEUED — excluded by `claim_next_job` but with
no command that would ever move it back out.

Fix: `grade` is now the sole automated gate (`grade=0` excludes). The
`ai_useful`/`ai_not_useful` verdicts this module produces are historical/
informational only — still visible via `list-queue --relevance`, no longer
consulted by `queue_manager.py`'s claim/enqueue paths. `manual_useful`/
`manual_not_useful` (set via mark-useful/mark-not-useful) remain a real,
authoritative override layer on top of grade, since those are explicit
human judgment, not a second automated opinion. `classify-pending` is
disabled by default (`ai_relevance.enabled: false` in config) going
forward — enable it again only if you want the informational classification
for browsing purposes; it will never gate anything again regardless.

This is a SECOND filtering layer:

  Layer 1 (hard_reject_terms in config.yaml): "Is this the wrong TOPIC?"
      Fast, free substring check. Runs automatically during `search`.
      Rejects e.g. Dubai videos from a "dubia" search.

  Layer 2 (this module): "Is this video USEFUL for my knowledge base?"
      Slower, LLM-based, judgment-based. Runs on demand via
      `classify-pending` (disabled by default, see above). Among on-topic
      videos, distinguishes e.g. "Wax Worm breeding colony guide" (useful)
      from "How to fish with wax worms" (not useful) — a distinction no
      keyword filter can make. No longer gates the queue (see above).

Design:
  - relevance_status on videos: NULL | 'ai_useful' | 'ai_not_useful'
                                      | 'manual_useful' | 'manual_not_useful'
  - 'manual_*' always wins over 'ai_*' (set by mark-useful/mark-not-useful).
  - Only 'manual_not_useful' is excluded from:
        - queue command (DISCOVERED -> QUEUED)
        - process command (QUEUED job selection)
    'ai_not_useful' videos remain fully claimable (grade already vetted
    them at discovery time) — reviewable via list-queue --relevance not_useful.
  - If the LLM provider is unavailable, or its response can't be parsed,
    the video is left unclassified (relevance_status stays NULL) and is
    NOT excluded — failure here must never silently hide content.
"""

from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass
from typing import Optional

from app.config import Config
from app.db import transaction
from app.logging_setup import get_logger
from app.utils import utc_now

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Status constants
# ---------------------------------------------------------------------------

AI_USEFUL = "ai_useful"
AI_NOT_USEFUL = "ai_not_useful"
MANUAL_USEFUL = "manual_useful"
MANUAL_NOT_USEFUL = "manual_not_useful"

NOT_USEFUL_STATUSES = (AI_NOT_USEFUL, MANUAL_NOT_USEFUL)
USEFUL_STATUSES = (AI_USEFUL, MANUAL_USEFUL)

# SQL fragment for the actual queue/claim gate: only a MANUAL not-useful
# mark excludes a video. ai_not_useful is informational only (see module
# docstring for why classify-pending no longer gates). Safe to embed directly — contains no user
# input.
MANUAL_NOT_USEFUL_SQL_EXCLUSION = (
    "(v.relevance_status IS NULL OR v.relevance_status != 'manual_not_useful')"
)

DEFAULT_PROMPT_TEMPLATE = """A video is USEFUL if it provides real information, guidance, \
tutorials, or in-depth content about: {topic}

A video is NOT_USEFUL if it is unrelated, off-topic, clickbait with no \
real content, or only mentions "{topic}" in passing while focusing on \
something else entirely."""


# ---------------------------------------------------------------------------
# Effective status helper
# ---------------------------------------------------------------------------

def effective_relevance(relevance_status: Optional[str]) -> str:
    """
    Collapse the 4 raw statuses (+ NULL) into 3 effective buckets:
      'useful' | 'not_useful' | 'unclassified'
    """
    if relevance_status in USEFUL_STATUSES:
        return "useful"
    if relevance_status in NOT_USEFUL_STATUSES:
        return "not_useful"
    return "unclassified"


# ---------------------------------------------------------------------------
# Prompt construction
# ---------------------------------------------------------------------------

def build_prompt(
    title: str,
    channel: str,
    description: str,
    topic: str,
    usefulness_prompt: str,
) -> str:
    """
    Build the classification prompt sent to the LLM.

    usefulness_prompt: category-specific criteria text (already resolved —
    either the category's own usefulness_prompt, or the default template
    with {topic} substituted).
    """
    desc_snippet = (description or "")[:500].strip()

    return f"""You are screening a YouTube search result for a personal knowledge base.

{usefulness_prompt}

Video title: {title}
Channel: {channel}
Description: {desc_snippet if desc_snippet else "(no description available)"}

Based ONLY on the information above, decide if this video is USEFUL or NOT_USEFUL
for this knowledge base. Respond in EXACTLY this format and nothing else:

VERDICT: USEFUL
REASON: <one short sentence>

or

VERDICT: NOT_USEFUL
REASON: <one short sentence>"""


def resolve_usefulness_prompt(
    category_name: Optional[str],
    keywords: str,
    config: Config,
    categories: list,
) -> str:
    """
    Resolve the usefulness criteria text for a video.

    Priority:
      1. category.usefulness_prompt, if the video has a category with one defined
      2. ai_relevance.default_prompt with {topic} substituted
         (topic = category name, or the video's search keywords)
    """
    from app.categories import get_category_def

    if category_name:
        cat_def = get_category_def(category_name, categories)
        if cat_def and cat_def.usefulness_prompt:
            return cat_def.usefulness_prompt

    topic = category_name or keywords or "the search topic"
    template = config.ai_relevance.get("default_prompt") or DEFAULT_PROMPT_TEMPLATE
    return template.format(topic=topic)


# ---------------------------------------------------------------------------
# LLM call + response parsing
# ---------------------------------------------------------------------------

_VERDICT_RE = re.compile(r"VERDICT:\s*(USEFUL|NOT_USEFUL)", re.IGNORECASE)
_REASON_RE = re.compile(r"REASON:\s*(.+)", re.IGNORECASE)


def parse_verdict(text: str) -> Optional[tuple[str, str]]:
    """
    Parse the LLM response. Returns (verdict, reason) where verdict is
    'useful' or 'not_useful', or None if the response couldn't be parsed.
    """
    if not text:
        return None

    verdict_match = _VERDICT_RE.search(text)
    if not verdict_match:
        return None

    verdict = "useful" if verdict_match.group(1).upper() == "USEFUL" else "not_useful"

    reason_match = _REASON_RE.search(text)
    reason = reason_match.group(1).strip() if reason_match else ""
    # Keep reason short and single-line
    reason = reason.splitlines()[0][:300] if reason else ""

    return verdict, reason


def classify_video(
    provider,
    title: str,
    channel: str,
    description: str,
    topic: str,
    usefulness_prompt: str,
) -> Optional[tuple[str, str]]:
    """
    Run one LLM classification. Returns (verdict, reason) or None on
    any failure (network error, empty response, unparseable response).
    """
    prompt = build_prompt(title, channel, description, topic, usefulness_prompt)
    text = provider.generate(prompt, max_tokens=120)
    if not text:
        return None
    return parse_verdict(text)


# ---------------------------------------------------------------------------
# Batch classification
# ---------------------------------------------------------------------------

@dataclass
class ClassificationSummary:
    total_candidates: int = 0
    classified: int = 0
    useful: int = 0
    not_useful: int = 0
    skipped: int = 0
    provider_unavailable: bool = False
    disabled: bool = False


# Job statuses eligible for AI relevance classification.
# Includes all processing states plus DONE/SKIPPED so the KB can be
# classified retroactively after a full run.
_PENDING_JOB_STATUSES = (
    "DISCOVERED", "QUEUED", "ANALYZING_METADATA", "INSPECTING_CAPTIONS",
    "STRATEGY_SELECTED", "DOWNLOADING_CAPTIONS", "DOWNLOADING_AUDIO",
    "DOWNLOADING_VIDEO", "TRANSCRIBING", "SCREENSHOTTING",
    "ANALYZING_WITH_LLM", "INDEXING",
    "DONE_HIGH_CONFIDENCE", "DONE_LOW_CONFIDENCE", "DONE_WITH_WARNINGS",
    "SKIPPED",
)


def get_pending_classification_candidates(
    conn: sqlite3.Connection,
    limit: int,
    category: Optional[str] = None,
) -> list[sqlite3.Row]:
    """
    Return videos with relevance_status IS NULL whose job is still pending
    (not yet DONE/FAILED/SKIPPED).
    """
    placeholders = ",".join("?" * len(_PENDING_JOB_STATUSES))
    params: list = list(_PENDING_JOB_STATUSES)

    category_clause = ""
    if category:
        category_clause = "AND COALESCE(v.category, 'uncategorized') = ?"
        params.append(category)

    params.append(limit)

    rows = conn.execute(
        f"""
        SELECT v.video_id, v.title, v.channel, v.description, v.category,
               GROUP_CONCAT(DISTINCT vk.keyword) as keywords
        FROM videos v
        JOIN jobs j ON v.video_id = j.video_id
        LEFT JOIN video_keywords vk ON v.video_id = vk.video_id
        WHERE v.relevance_status IS NULL
          AND j.status IN ({placeholders})
          {category_clause}
        GROUP BY v.video_id
        ORDER BY v.created_at ASC
        LIMIT ?
        """,
        params,
    ).fetchall()
    return rows


def run_classification(
    conn: sqlite3.Connection,
    config: Config,
    limit: Optional[int] = None,
    category: Optional[str] = None,
) -> ClassificationSummary:
    """
    Classify up to `limit` unclassified pending videos using the
    configured LLM provider.

    If the provider is unavailable, returns immediately with
    provider_unavailable=True and no changes made.
    """
    from app.categories import load_categories
    from app.llm import get_provider

    summary = ClassificationSummary()

    ai_cfg = config.ai_relevance or {}
    if not ai_cfg.get("enabled", True):
        logger.info("AI relevance classification disabled in config (retired as a queue gate)")
        summary.disabled = True
        return summary

    if limit is None:
        limit = int(ai_cfg.get("max_per_run", 50))

    provider = get_provider(config)
    if provider is None or not provider.is_available():
        logger.warning("LLM provider unavailable — skipping AI relevance classification")
        summary.provider_unavailable = True
        return summary

    categories = load_categories(getattr(config, "categories", []) or [])
    rows = get_pending_classification_candidates(conn, limit, category)
    summary.total_candidates = len(rows)

    for row in rows:
        title = row["title"] or ""
        channel = row["channel"] or ""
        description = row["description"] or ""
        cat_name = row["category"]
        keywords = row["keywords"] or ""

        usefulness_prompt = resolve_usefulness_prompt(cat_name, keywords, config, categories)
        topic = cat_name or keywords or "the search topic"

        result = classify_video(provider, title, channel, description, topic, usefulness_prompt)

        if result is None:
            summary.skipped += 1
            logger.warning(
                "Could not classify %s (%s) — leaving unclassified",
                row["video_id"], title[:60],
            )
            continue

        verdict, reason = result
        status = AI_USEFUL if verdict == "useful" else AI_NOT_USEFUL

        with transaction(conn):
            updated = conn.execute(
                """
                UPDATE videos
                SET relevance_status = ?,
                    relevance_reason = ?,
                    relevance_checked_at = ?,
                    updated_at = ?
                WHERE video_id = ? AND relevance_status IS NULL
                """,
                (status, reason, utc_now(), utc_now(), row["video_id"]),
            ).rowcount
        if not updated:  # marked by hand while the model was thinking: the manual verdict wins
            summary.skipped += 1
            logger.info("%s was classified in the meantime — keeping that verdict", row["video_id"])
            continue

        summary.classified += 1
        if verdict == "useful":
            summary.useful += 1
        else:
            summary.not_useful += 1

        logger.info(
            "Classified %s as %s: %s (%s)",
            row["video_id"], verdict.upper(), title[:60], reason[:80],
        )

    return summary


# ---------------------------------------------------------------------------
# Manual overrides
# ---------------------------------------------------------------------------

def set_manual_relevance(
    conn: sqlite3.Connection,
    video_id: str,
    useful: bool,
    reason: Optional[str] = None,
) -> bool:
    """
    Manually mark a video as useful or not useful. Always overrides any
    AI verdict. Returns True if the video was found and updated.
    """
    existing = conn.execute(
        "SELECT video_id FROM videos WHERE video_id = ?", (video_id,)
    ).fetchone()
    if not existing:
        return False

    status = MANUAL_USEFUL if useful else MANUAL_NOT_USEFUL
    final_reason = reason or "Manually marked by user"

    with transaction(conn):
        conn.execute(
            """
            UPDATE videos
            SET relevance_status = ?,
                relevance_reason = ?,
                relevance_checked_at = ?,
                updated_at = ?
            WHERE video_id = ?
            """,
            (status, final_reason, utc_now(), utc_now(), video_id),
        )
    return True


# ---------------------------------------------------------------------------
# Summary for `status` command
# ---------------------------------------------------------------------------

def get_relevance_counts(conn: sqlite3.Connection) -> dict[str, int]:
    """
    Return counts of videos by effective relevance status:
      {'useful': N, 'not_useful': N, 'unclassified': N}
    """
    rows = conn.execute("SELECT relevance_status FROM videos").fetchall()
    counts = {"useful": 0, "not_useful": 0, "unclassified": 0}
    for row in rows:
        counts[effective_relevance(row["relevance_status"])] += 1
    return counts


def get_manual_not_useful_count(conn: sqlite3.Connection) -> int:
    """
    Count of videos with the actual queue-gating status (manual_not_useful
    only — ai_not_useful is informational-only, see module docstring).
    """
    return conn.execute(
        "SELECT COUNT(*) FROM videos WHERE relevance_status = ?",
        (MANUAL_NOT_USEFUL,),
    ).fetchone()[0]
