"""
Category system for Video Knowledge Extractor.

Maps search keywords and video metadata to category names.
Categories control the output folder hierarchy:

  output/<category>/<video_id> - <title>/
      metadata.json
      transcripts/
      notes/
      ...

Categories are defined in config.yaml under the `categories` key.
A video is assigned a category at discovery time (based on keyword)
and stored in the `videos.category` column.

If no category matches, output goes to output/uncategorized/.
"""

from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from app.logging_setup import get_logger
from app.utils import safe_filename

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class CategoryDef:
    """A single category definition loaded from config."""
    name: str                          # display name, also used as folder name
    keywords: list[str] = field(default_factory=list)  # exact keyword matches
    aliases: list[str] = field(default_factory=list)   # additional trigger phrases
    title_patterns: list[str] = field(default_factory=list)  # regex patterns on title
    usefulness_prompt: str = ""        # AI relevance criteria for this category
    search_variants: list[str] = field(default_factory=list)  # extra search queries for this category

    @property
    def safe_name(self) -> str:
        """Filesystem-safe folder name for this category."""
        return safe_filename(self.name, max_length=60)


# ---------------------------------------------------------------------------
# Config loader
# ---------------------------------------------------------------------------

def load_categories(raw: list[dict]) -> list[CategoryDef]:
    """
    Parse the `categories` list from config.yaml.

    Expected format:
      categories:
        - name: "Dubia Roaches"
          keywords: ["dubia", "dubia roach", "blaptica dubia"]
          aliases: ["feeder roach", "blaptica"]
          title_patterns: ["dubia", "blaptica"]
          usefulness_prompt: |
            A video is USEFUL if it covers breeding, feeding, housing,
            colony management, or care of dubia roaches as feeder insects.
            NOT_USEFUL if dubia roaches are only mentioned in passing or
            the video is mainly about something unrelated.

        - name: "Locusts"
          keywords: ["locust", "grasshopper", "locust farming"]
          aliases: ["desert locust", "migratory locust"]
          title_patterns: ["locust", "grasshopper"]
    """
    categories: list[CategoryDef] = []
    for item in (raw or []):
        if not isinstance(item, dict) or not item.get("name"):
            continue
        cat = CategoryDef(
            name=item["name"],
            keywords=[k.lower().strip() for k in (item.get("keywords") or [])],
            aliases=[a.lower().strip() for a in (item.get("aliases") or [])],
            title_patterns=[p.lower().strip() for p in (item.get("title_patterns") or [])],
            usefulness_prompt=(item.get("usefulness_prompt") or "").strip(),
            search_variants=[v.strip() for v in (item.get("search_variants") or []) if v.strip()],
        )
        categories.append(cat)
    return categories


# ---------------------------------------------------------------------------
# Category resolution
# ---------------------------------------------------------------------------

def resolve_category(
    keyword: str,
    title: str,
    categories: list[CategoryDef],
) -> Optional[str]:
    """
    Determine which category a video belongs to.

    Priority:
      1. Keyword exact match against category.keywords
      2. Keyword match against category.aliases
      3. Title regex match against category.title_patterns

    Returns the category name string, or None if no match.
    """
    kw_lower = keyword.lower().strip()
    title_lower = title.lower()

    # Pass 1: exact keyword match
    for cat in categories:
        if kw_lower in cat.keywords:
            logger.debug("Category %r matched keyword %r (exact)", cat.name, keyword)
            return cat.name

    # Pass 2: keyword matches an alias
    for cat in categories:
        if kw_lower in cat.aliases:
            logger.debug("Category %r matched keyword %r (alias)", cat.name, keyword)
            return cat.name

    # Pass 3: keyword is a substring of a category keyword or vice versa
    for cat in categories:
        for ckw in cat.keywords + cat.aliases:
            if ckw in kw_lower or kw_lower in ckw:
                logger.debug("Category %r matched keyword %r (substring)", cat.name, keyword)
                return cat.name

    # Pass 4: title pattern match
    for cat in categories:
        for pattern in cat.title_patterns:
            try:
                if re.search(r"\b" + re.escape(pattern) + r"\b", title_lower):
                    logger.debug(
                        "Category %r matched title %r via pattern %r",
                        cat.name, title, pattern,
                    )
                    return cat.name
            except re.error:
                pass

    return None


def category_output_dir(
    base_output_path: Path,
    category: Optional[str],
    video_id: str,
    title: str,
) -> Path:
    """
    Build the full output path for a video, including category subfolder.

      output/<category>/<video_id> - <title>/    (if category set)
      output/uncategorized/<video_id> - <title>/ (if no category)

    """
    from app.utils import safe_folder_name

    folder_name = safe_folder_name(video_id, title)
    cat_folder = safe_filename(category, max_length=60) if category else "uncategorized"
    return base_output_path / cat_folder / folder_name


# ---------------------------------------------------------------------------
# DB helpers
# ---------------------------------------------------------------------------

def set_video_category(
    conn: sqlite3.Connection,
    video_id: str,
    category: Optional[str],
) -> None:
    """Write category to the videos table."""
    from app.db import transaction
    from app.utils import utc_now
    with transaction(conn):
        conn.execute(
            "UPDATE videos SET category = ?, updated_at = ? WHERE video_id = ?",
            (category, utc_now(), video_id),
        )


def get_video_category(conn: sqlite3.Connection, video_id: str) -> Optional[str]:
    """Read category from the videos table."""
    row = conn.execute(
        "SELECT category FROM videos WHERE video_id = ?", (video_id,)
    ).fetchone()
    return row["category"] if row else None


def list_categories_summary(conn: sqlite3.Connection) -> list[dict]:
    """Return per-category job counts for the status display."""
    rows = conn.execute(
        """
        SELECT
            COALESCE(v.category, 'uncategorized') AS category,
            j.status,
            COUNT(*) AS cnt
        FROM jobs j
        JOIN videos v ON j.video_id = v.video_id
        GROUP BY category, j.status
        ORDER BY category, j.status
        """
    ).fetchall()
    return [dict(r) for r in rows]


def get_category_def(name: Optional[str], categories: list[CategoryDef]) -> Optional[CategoryDef]:
    """Find a CategoryDef by name (case-insensitive)."""
    if not name:
        return None
    name_lower = name.lower().strip()
    for cat in categories:
        if cat.name.lower().strip() == name_lower:
            return cat
    return None
