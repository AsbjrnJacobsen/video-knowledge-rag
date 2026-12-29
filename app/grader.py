"""LLM-based video grader for search result prioritization."""

from __future__ import annotations

import re
import sqlite3
from typing import Optional

from app.logging_setup import get_logger

logger = get_logger(__name__)

# Grade → jobs.priority mapping (lower priority number = processed first)
GRADE_TO_PRIORITY = {5: 10, 4: 20, 3: 30, 2: 40, 1: 50, 0: 99}

_PROMPT = """You are evaluating a YouTube video for a personal knowledge base about feeder insect husbandry — breeding waxworms, dubia roaches, locusts, mealworms, superworms, crickets, isopods etc. as live food for reptiles and amphibians.

Rate how likely this video contains useful information on a scale of 1–5:

5 — Directly relevant: breeding, colony setup, care, lifecycle, feeding, gut-loading, or husbandry of feeder insects
4 — Relevant: substantially covers feeder insects, even if broader in scope
3 — Possibly useful: overlaps with the topic or may contain relevant info (e.g. entomologist, beekeeper who works with waxworms)
2 — Marginally relevant: mentions the topic briefly, unlikely to have actionable content
1 — Not relevant: unrelated content that appeared in search results by accident

{context}Title: {title}
Description: {description}

Reply with a single digit (1–5). Nothing else."""


def is_hard_reject(title: str, description: str, hard_reject_terms: list[str]) -> bool:
    """Fast static check: return True if the result is an obvious hard reject."""
    if not hard_reject_terms:
        return False
    text = (title + " " + description[:300]).lower()
    return any(term.lower() in text for term in hard_reject_terms)


def grade_video_llm(
    title: str,
    description: str,
    provider,
    usefulness_context: str = "",
) -> Optional[int]:
    """Ask the LLM to grade a video 1–5. Returns None on failure."""
    context_line = f"Additional context: {usefulness_context.strip()}\n\n" if usefulness_context else ""
    desc_snippet = (description or "")[:400].strip() or "(no description)"

    prompt = _PROMPT.format(
        context=context_line,
        title=title,
        description=desc_snippet,
    )

    try:
        result = provider.generate(prompt, max_tokens=10)
        if not result:
            return None
        m = re.search(r"[1-5]", result.strip())
        return int(m.group()) if m else None
    except Exception as e:
        logger.warning("Grade LLM call failed: %s", e)
        return None


def grade_pending_videos(
    conn: sqlite3.Connection,
    config,
    limit: int = 50,
) -> dict[str, int]:
    """
    Grade ungraded DISCOVERED videos via the hard-reject filter + LLM.
    Returns counts keyed by 'grade_1'..'grade_5', 'hard_reject', 'failed'.
    """
    from app.llm import get_provider, is_llm_available
    from app.db import transaction

    hard_reject_terms: list[str] = list(getattr(config, "hard_reject_terms", []) or [])

    rows = conn.execute(
        """
        SELECT v.video_id, v.title, v.description, v.category
        FROM videos v
        JOIN jobs j ON v.video_id = j.video_id
        WHERE v.grade IS NULL
          AND j.status = 'DISCOVERED'
        ORDER BY j.created_at ASC
        LIMIT ?
        """,
        (limit,),
    ).fetchall()

    if not rows:
        logger.info("No ungraded videos to grade.")
        return {}

    logger.info("Grading %d video(s)...", len(rows))

    provider = None
    if is_llm_available(config):
        provider = get_provider(config)
    else:
        logger.warning("LLM not available — only the hard-reject filter will run")

    categories = _load_categories(config)
    counts: dict[str, int] = {}

    for row in rows:
        video_id = row["video_id"]
        title = row["title"] or ""
        description = row["description"] or ""
        category_name = row["category"] or ""

        if hard_reject_terms and is_hard_reject(title, description, hard_reject_terms):
            grade = 0
            logger.info("HARD_REJECT  %r (id=%s)", title, video_id)
        elif provider:
            context = _get_usefulness_context(category_name, categories)
            grade = grade_video_llm(title, description, provider, context)
            if grade is None:
                logger.warning("Grade failed for %s %r", video_id, title)
                counts["failed"] = counts.get("failed", 0) + 1
                continue
            logger.info("GRADE %d  %r (id=%s)", grade, title, video_id)
        else:
            continue

        priority = GRADE_TO_PRIORITY.get(grade, 50)
        with transaction(conn):
            conn.execute("UPDATE videos SET grade = ? WHERE video_id = ?", (grade, video_id))
            conn.execute("UPDATE jobs SET priority = ? WHERE video_id = ?", (priority, video_id))

        key = "hard_reject" if grade == 0 else f"grade_{grade}"
        counts[key] = counts.get(key, 0) + 1

    return counts


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_categories(config) -> list:
    try:
        from app.categories import load_categories
        raw = getattr(config, "categories", [])
        return load_categories(raw) if raw else []
    except Exception:
        return []


def _get_usefulness_context(category_name: str, categories: list) -> str:
    if not category_name or not categories:
        return ""
    try:
        from app.categories import get_category_def
        cat = get_category_def(category_name, categories)
        if cat and hasattr(cat, "usefulness_prompt"):
            return (cat.usefulness_prompt or "")[:300].strip()
    except Exception:
        pass
    return ""
