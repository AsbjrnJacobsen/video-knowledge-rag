"""Cache and temporary media cleanup."""

from __future__ import annotations

import time
from pathlib import Path

from app.config import Config
from app.logging_setup import get_logger

logger = get_logger(__name__)


def clean_temp_cache(config: Config) -> int:
    """
    Remove old temporary media files from temp_dir.
    - Removes failed media older than failed_media_retention_days.
    - Removes orphaned partial files.
    - Never touches the output directory.
    Returns number of files removed.
    """
    temp_path = config.temp_path
    if not temp_path.exists():
        return 0

    max_age_seconds = config.failed_media_retention_days * 86400
    now = time.time()
    removed = 0

    for f in temp_path.iterdir():
        if not f.is_file():
            continue

        try:
            age = now - f.stat().st_mtime
        except OSError:
            continue

        # Remove files older than retention period
        if age > max_age_seconds:
            try:
                f.unlink()
                removed += 1
                logger.info("Deleted old temp file: %s (age=%.1f days)", f.name, age / 86400)
            except OSError as e:
                logger.warning("Could not delete %s: %s", f, e)

    logger.info("Cache cleanup: removed %d file(s)", removed)
    return removed
