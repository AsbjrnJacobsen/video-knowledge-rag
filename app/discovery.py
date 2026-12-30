"""YouTube video discovery using yt-dlp."""

from __future__ import annotations

import json
import subprocess
import urllib.parse
from pathlib import Path
from typing import Any, Optional

import sqlite3

from app.config import Config
from app.db import transaction
from app.logging_setup import get_logger
from app.utils import utc_now

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Main discovery entry point
# ---------------------------------------------------------------------------

def discover_videos(
    conn: sqlite3.Connection,
    config: Config,
    keyword: str,
    limit: int,
    use_relevance_filter: bool = True,
    skip_recent_days: Optional[int] = None,
    sort_modes: Optional[list[str]] = None,
) -> int:
    """
    Search YouTube for `keyword`, store results in DB.

    Also searches configured search_variants for the matched category.
    Runs multiple yt-dlp sort modes if configured. Stops when `limit` new videos have
    been added across all of these searches.
    Records search history in search_runs table for skip-recent-days deduplication.

    Returns number of NEW videos added.
    """
    effective_limit = min(limit, getattr(config, "max_search_results", limit))
    page_size = getattr(config, "search_page_size", 25)

    if skip_recent_days is None:
        skip_recent_days = getattr(config, "search_skip_recent_days", 0)
    if sort_modes is None:
        sort_modes = list(getattr(config, "search_sort_modes", ["relevance"]))
    if not sort_modes:
        sort_modes = ["relevance"]

    # Build category list once
    categories = _get_categories(config)

    hard_reject_terms: list[str] = list(getattr(config, "hard_reject_terms", []) or [])

    # Extract inline negative keywords: "waxmoth -beekeeping" → ["beekeeping"]
    # Passed to YouTube natively (ytsearch supports -term) and applied as a post-filter.
    negative_terms: list[str] = [
        p[1:].lower() for p in keyword.split() if p.startswith("-") and len(p) > 1
    ]

    # Determine category for this keyword up front (keyword-level assignment)
    from app.categories import resolve_category
    keyword_category_name = resolve_category(keyword, "", categories) if categories else None

    # Collect search_variants for this category
    search_variants = _get_search_variants(keyword, categories)

    # Build the full list of (query, variant_label) pairs
    queries: list[tuple[str, Optional[str]]] = [(keyword, None)]
    for v in search_variants:
        queries.append((v, v))

    seen_ids: set[str] = set()
    new_count = 0
    rejected_count = 0

    for query, variant_label in queries:
        for sort_mode in sort_modes:
            if new_count >= effective_limit:
                break

            # Skip if recently searched
            if skip_recent_days > 0 and _was_recently_searched(
                conn, keyword, variant_label, sort_mode, skip_recent_days
            ):
                logger.info(
                    "Skipping recent search: %r (variant=%r, mode=%s, within %d days)",
                    keyword, variant_label, sort_mode, skip_recent_days,
                )
                continue

            per_query_limit = min(effective_limit, page_size * 2)
            if sort_mode == "relevance" and query == keyword:
                raw_results = _search_paginated(keyword, effective_limit, page_size)
            else:
                raw_results = _search_with_sort(query, per_query_limit, sort_mode)

            if raw_results is None:
                continue  # not recorded, so the next search tries it again

            batch_found = 0
            batch_new = 0

            for item in raw_results:
                if new_count >= effective_limit:
                    break
                video_id = item.get("id")
                if not video_id or video_id in seen_ids:
                    continue
                seen_ids.add(video_id)
                batch_found += 1

                # Hard-reject obvious irrelevant results
                if use_relevance_filter and hard_reject_terms:
                    from app.grader import is_hard_reject
                    title_str = item.get("title") or ""
                    desc_str = (item.get("description") or "")[:300]
                    if is_hard_reject(title_str, desc_str, hard_reject_terms):
                        rejected_count += 1
                        logger.info("HARD_REJECT %r (id=%s)", title_str, video_id)
                        continue

                # Negative keyword post-filter
                if negative_terms:
                    title_str = item.get("title") or ""
                    desc_str = (item.get("description") or "")[:500]
                    combined = (title_str + " " + desc_str).lower()
                    matched = next((neg for neg in negative_terms if neg in combined), None)
                    if matched:
                        rejected_count += 1
                        logger.info("NEG_KW -%r matched in %r (id=%s)", matched, title_str, video_id)
                        continue

                # Resolve category
                title = item.get("title") or item.get("fulltitle") or ""
                category = keyword_category_name
                if not category and categories:
                    category = resolve_category(keyword, title, categories)

                added = _upsert_video(conn, item, config, category=category)
                _record_keyword(conn, video_id, keyword)

                if added:
                    new_count += 1
                    batch_new += 1
                elif category:
                    from app.categories import set_video_category, get_video_category
                    existing_cat = get_video_category(conn, video_id)
                    if not existing_cat:
                        set_video_category(conn, video_id, category)

            # Record this search run
            _record_search_run(
                conn,
                keyword=keyword,
                variant=variant_label,
                sort_mode=sort_mode,
                results_found=batch_found,
                results_new=batch_new,
            )

    if rejected_count:
        logger.info(
            "Keyword %r: %d stored (%d new), %d rejected (hard_reject/neg_kw)",
            keyword, len(seen_ids) - rejected_count, new_count, rejected_count,
        )
    else:
        logger.info(
            "Keyword %r: %d unique results, %d new videos (category=%r)",
            keyword, len(seen_ids), new_count, keyword_category_name,
        )

    return new_count


# ---------------------------------------------------------------------------
# Sort-aware search
# ---------------------------------------------------------------------------

def _search_with_sort(keyword: str, limit: int, sort_mode: str) -> Optional[list[dict[str, Any]]]:
    """Run a search with an optional sort mode. None if it failed, which is not the same as no results."""
    if sort_mode == "relevance":
        return _search_youtube(keyword, limit)

    sp_map = {
        "upload_date": "CAI%3D",  # sort by date, newest first
        "view_count":  "CAM%3D",  # sort by view count, most viewed first
    }
    sp = sp_map.get(sort_mode)
    if not sp:
        logger.warning("Unknown sort_mode %r — falling back to relevance", sort_mode)
        return _search_youtube(keyword, limit)

    encoded = urllib.parse.quote_plus(keyword)
    url = f"https://www.youtube.com/results?search_query={encoded}&sp={sp}"

    cmd = [
        "yt-dlp",
        "--dump-json",
        "--flat-playlist",
        "--no-warnings",
        "--ignore-errors",
        "--playlist-items", f"1:{limit}",
        url,
    ]

    logger.debug("Sorted search (%s): %s", sort_mode, url)

    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    except subprocess.TimeoutExpired:
        logger.error("yt-dlp sorted search timed out (mode=%s, keyword=%r)", sort_mode, keyword)
        return None
    except FileNotFoundError:
        logger.error("yt-dlp not found in PATH")
        return None

    if result.returncode != 0 and not result.stdout.strip():
        logger.warning(
            "yt-dlp sorted search failed (mode=%s), falling back to relevance: %s",
            sort_mode, result.stderr[:200],
        )
        return _search_youtube(keyword, limit)

    items = []
    for line in result.stdout.strip().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            data = json.loads(line)
            items.append(data)
        except json.JSONDecodeError:
            pass

    logger.info("Sorted search %r (mode=%s): %d results", keyword, sort_mode, len(items))
    return items


# ---------------------------------------------------------------------------
# Paginated yt-dlp search
# ---------------------------------------------------------------------------

def _search_paginated(keyword: str, total_limit: int, page_size: int) -> Optional[list[dict[str, Any]]]:
    """
    Collect up to total_limit results using multiple yt-dlp calls if needed. None if the first one failed.
    """
    if total_limit <= page_size:
        return _search_youtube(keyword, total_limit)

    seen_ids: set[str] = set()
    all_results: list[dict[str, Any]] = []

    page1 = _search_youtube(keyword, page_size)
    if page1 is None:
        return None
    for item in page1:
        vid_id = item.get("id")
        if vid_id and vid_id not in seen_ids:
            seen_ids.add(vid_id)
            all_results.append(item)

    if len(all_results) >= total_limit:
        return all_results[:total_limit]

    page_modifiers = [
        "tutorial",
        "guide",
        "how to",
        "beginners",
        "care",
        "setup",
        "complete",
        "tips",
    ]

    for modifier in page_modifiers:
        if len(all_results) >= total_limit:
            break
        variant_keyword = f"{keyword} {modifier}"
        remaining = total_limit - len(all_results)
        batch = _search_youtube(variant_keyword, min(page_size, remaining + 5))
        for item in batch or []:
            vid_id = item.get("id")
            if vid_id and vid_id not in seen_ids:
                seen_ids.add(vid_id)
                all_results.append(item)

    logger.info(
        "Paginated search %r: %d unique results (target=%d)",
        keyword, len(all_results), total_limit,
    )
    return all_results[:total_limit]


def _search_youtube(keyword: str, limit: int) -> Optional[list[dict[str, Any]]]:
    """Run a single yt-dlp ytsearchN: query. None if it failed."""
    search_query = f"ytsearch{limit}:{keyword}"
    cmd = [
        "yt-dlp",
        "--dump-json",
        "--flat-playlist",
        "--no-warnings",
        "--ignore-errors",
        search_query,
    ]

    logger.debug("Running: %s", " ".join(cmd))

    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    except subprocess.TimeoutExpired:
        logger.error("yt-dlp search timed out for keyword: %r", keyword)
        return None
    except FileNotFoundError:
        logger.error("yt-dlp not found in PATH")
        return None

    if result.returncode != 0 and not result.stdout.strip():
        logger.error("yt-dlp search failed: %s", result.stderr[:500])
        return None

    items = []
    for line in result.stdout.strip().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            data = json.loads(line)
            items.append(data)
        except json.JSONDecodeError:
            logger.debug("Could not parse yt-dlp output line: %s", line[:100])

    return items


# ---------------------------------------------------------------------------
# Search history helpers
# ---------------------------------------------------------------------------

def _record_search_run(
    conn: sqlite3.Connection,
    keyword: str,
    variant: Optional[str],
    sort_mode: str,
    results_found: int,
    results_new: int,
) -> None:
    try:
        with transaction(conn):
            conn.execute(
                """
                INSERT INTO search_runs (keyword, variant, sort_mode, ran_at, results_found, results_new)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (keyword, variant, sort_mode, utc_now(), results_found, results_new),
            )
    except Exception as e:
        logger.debug("Could not record search run: %s", e)


def _was_recently_searched(
    conn: sqlite3.Connection,
    keyword: str,
    variant: Optional[str],
    sort_mode: str,
    skip_days: int,
) -> bool:
    """Return True if this (keyword, variant, sort_mode) was searched within skip_days."""
    if skip_days <= 0:
        return False
    try:
        row = conn.execute(
            """
            SELECT ran_at FROM search_runs
            WHERE keyword = ?
              AND COALESCE(variant, '') = COALESCE(?, '')
              AND sort_mode = ?
              AND ran_at > datetime('now', ? || ' days')
            LIMIT 1
            """,
            (keyword, variant, sort_mode, f"-{skip_days}"),
        ).fetchone()
        return row is not None
    except Exception:
        return False


# ---------------------------------------------------------------------------
# DB upsert helpers
# ---------------------------------------------------------------------------

def _upsert_video(
    conn: sqlite3.Connection,
    item: dict[str, Any],
    config: Config,
    category: Optional[str] = None,
) -> bool:
    """Insert video if not already present. Returns True if new."""
    video_id = item.get("id", "")
    if not video_id:
        return False

    existing = conn.execute(
        "SELECT video_id FROM videos WHERE video_id = ?", (video_id,)
    ).fetchone()

    if existing:
        title = item.get("title") or item.get("fulltitle") or ""
        channel = item.get("channel") or item.get("uploader") or ""
        if title or channel:
            with transaction(conn):
                conn.execute(
                    """
                    UPDATE videos
                    SET title = COALESCE(NULLIF(?, ''), title),
                        channel = COALESCE(NULLIF(?, ''), channel),
                        updated_at = ?
                    WHERE video_id = ?
                    """,
                    (title, channel, utc_now(), video_id),
                )
        return False

    title = item.get("title") or item.get("fulltitle") or ""
    channel = item.get("channel") or item.get("uploader") or item.get("channel_id") or ""
    duration = _safe_int(item.get("duration"))
    published_at = item.get("upload_date") or item.get("timestamp") or ""
    description = item.get("description") or ""
    url = (item.get("url") or item.get("webpage_url")
           or f"https://www.youtube.com/watch?v={video_id}")

    now = utc_now()
    with transaction(conn):
        conn.execute(
            """
            INSERT INTO videos
                (video_id, source_type, url, title, channel,
                 duration_seconds, published_at, description,
                 category, status, created_at, updated_at)
            VALUES (?, 'youtube', ?, ?, ?, ?, ?, ?, ?, 'DISCOVERED', ?, ?)
            """,
            (video_id, url, title, channel, duration, published_at,
             description[:2000], category, now, now),
        )
        conn.execute(
            """
            INSERT OR IGNORE INTO jobs
                (video_id, status, priority, attempts, created_at, updated_at)
            VALUES (?, 'DISCOVERED', 50, 0, ?, ?)
            """,
            (video_id, now, now),
        )

    return True


def _record_keyword(conn: sqlite3.Connection, video_id: str, keyword: str) -> None:
    """Insert keyword association, ignoring duplicates."""
    try:
        with transaction(conn):
            conn.execute(
                """
                INSERT OR IGNORE INTO video_keywords (video_id, keyword, discovered_at)
                VALUES (?, ?, ?)
                """,
                (video_id, keyword, utc_now()),
            )
    except Exception as e:
        logger.debug("Could not record keyword for %s: %s", video_id, e)


def _safe_int(value: Any) -> Optional[int]:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


# ---------------------------------------------------------------------------
# Config helpers
# ---------------------------------------------------------------------------

def _get_categories(config: Config):
    raw = getattr(config, "categories", None)
    if not raw:
        return []
    try:
        from app.categories import load_categories
        return load_categories(raw)
    except Exception as e:
        logger.warning("Could not load categories config: %s", e)
        return []


def _get_search_variants(keyword: str, categories) -> list[str]:
    """Return search_variants from the category that matches keyword."""
    if not categories:
        return []
    from app.categories import resolve_category, get_category_def
    cat_name = resolve_category(keyword, "", categories)
    if not cat_name:
        return []
    cat = get_category_def(cat_name, categories)
    if not cat:
        return []
    return list(cat.search_variants)


# ---------------------------------------------------------------------------
# Local file registration
# ---------------------------------------------------------------------------

def register_local_video(
    conn: sqlite3.Connection,
    file_path: str,
    video_id: str,
    category: Optional[str] = None,
) -> bool:
    """Register a local video/audio file as a video record."""
    existing = conn.execute(
        "SELECT video_id FROM videos WHERE video_id = ?", (video_id,)
    ).fetchone()
    if existing:
        return False

    now = utc_now()
    title = file_path.rsplit("/", 1)[-1]

    with transaction(conn):
        conn.execute(
            """
            INSERT INTO videos
                (video_id, source_type, url, title, category, status, created_at, updated_at)
            VALUES (?, 'local', ?, ?, ?, 'DISCOVERED', ?, ?)
            """,
            (video_id, file_path, title, category, now, now),
        )
        conn.execute(
            """
            INSERT OR IGNORE INTO jobs
                (video_id, status, priority, attempts, created_at, updated_at)
            VALUES (?, 'DISCOVERED', 50, 0, ?, ?)
            """,
            (video_id, now, now),
        )
    return True
