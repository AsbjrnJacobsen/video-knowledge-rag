"""Cache and temporary media cleanup."""

from __future__ import annotations

import re
import time
from pathlib import Path

from app.config import Config
from app.logging_setup import get_logger

logger = get_logger(__name__)

# The names app/media.py gives its downloads: the 11 characters of a YouTube ID, then _audio or
# _video, and a media type or what yt-dlp calls a half-finished file. temp_dir can hold other
# files too, so nothing with another name is deleted, however old it is.
_OWN_FILE = re.compile(
    r"[\w-]{11}_(audio|video)\.(.+\.)?(mp3|m4a|webm|ogg|opus|mp4|mkv|avi|ytdl|part(-Frag\d+)?)"
)


def clean_temp_cache(config: Config) -> int:
    """
    Delete the program's own downloads, also half-finished ones, from temp_dir when they
    are older than failed_media_retention_days. Returns the number of files deleted.
    """
    temp_path = config.temp_path
    if not temp_path.exists():
        return 0

    max_age_seconds = config.failed_media_retention_days * 86400
    now = time.time()
    removed = 0

    for f in temp_path.iterdir():
        if not _OWN_FILE.fullmatch(f.name) or not f.is_file():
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
