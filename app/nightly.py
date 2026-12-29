"""Nightly processing mode for Video Knowledge Extractor."""

from __future__ import annotations

import sqlite3
import time
from datetime import datetime

from app.config import Config
from app.logging_setup import get_logger
from app.processor import _process_one_job
from app.queue_manager import claim_next_job
from app.utils import check_disk_space

logger = get_logger(__name__)


def run_nightly(conn: sqlite3.Connection, config: Config, fts5_available: bool = True) -> None:
    """
    Process jobs during the configured night window.
    Handles windows that cross midnight correctly.
    """
    if not _in_night_window(config):
        logger.info(
            "Not in nightly window (%s–%s, local time). Exiting.",
            config.night_window_start,
            config.night_window_end,
        )
        return

    logger.info(
        "Nightly mode started. Window: %s–%s, max_jobs=%d",
        config.night_window_start,
        config.night_window_end,
        config.max_jobs_per_night,
    )

    jobs_done = 0
    consecutive_failures = 0

    while True:
        if not _in_night_window(config):
            logger.info("Left nightly window. Stopping.")
            break

        if jobs_done >= config.max_jobs_per_night:
            logger.info("Reached max_jobs_per_night (%d). Stopping.", config.max_jobs_per_night)
            break

        if consecutive_failures >= config.stop_on_repeated_failures:
            logger.warning(
                "Stopping nightly: %d consecutive failures reached limit of %d.",
                consecutive_failures,
                config.stop_on_repeated_failures,
            )
            break

        ok, reason = check_disk_space(
            config.temp_path,
            config.min_free_disk_gb,
            config.max_cache_gb,
        )
        if not ok:
            logger.warning("Disk space check failed: %s. Stopping nightly.", reason)
            break

        job = claim_next_job(conn)
        if not job:
            logger.info("No more queued jobs. Nightly complete.")
            break

        logger.info(
            "Nightly: processing job %s (%d/%d)",
            job["video_id"], jobs_done + 1, config.max_jobs_per_night,
        )

        success = _process_one_job(conn, config, fts5_available, job)
        jobs_done += 1

        if success:
            consecutive_failures = 0
        else:
            consecutive_failures += 1
            logger.warning("Job failed (consecutive failures: %d)", consecutive_failures)

        if config.cooldown_seconds_between_jobs > 0:
            logger.info("Cooling down for %ds...", config.cooldown_seconds_between_jobs)
            time.sleep(config.cooldown_seconds_between_jobs)

    logger.info("Nightly mode finished. Jobs processed: %d", jobs_done)


def _in_night_window(config: Config) -> bool:
    """
    Check if current local time is within the configured nightly window.
    Handles windows crossing midnight (e.g., 23:00–06:00).
    """
    now = datetime.now()
    current_minutes = now.hour * 60 + now.minute

    start_h, start_m = _parse_time(config.night_window_start)
    end_h, end_m = _parse_time(config.night_window_end)

    start_minutes = start_h * 60 + start_m
    end_minutes = end_h * 60 + end_m

    if start_minutes <= end_minutes:
        return start_minutes <= current_minutes < end_minutes
    else:
        return current_minutes >= start_minutes or current_minutes < end_minutes


def _parse_time(time_str: str) -> tuple[int, int]:
    try:
        parts = time_str.strip().split(":")
        return int(parts[0]), int(parts[1])
    except (ValueError, IndexError):
        logger.warning("Invalid time format %r, defaulting to 00:00", time_str)
        return 0, 0
