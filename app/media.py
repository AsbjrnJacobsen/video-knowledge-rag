"""Media download helpers using yt-dlp."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Optional

from app.config import Config
from app.logging_setup import get_logger
from app.utils import check_disk_space

logger = get_logger(__name__)


def download_audio(
    url: str,
    video_id: str,
    config: Config,
) -> Optional[Path]:
    """
    Download audio-only using yt-dlp.
    Returns path to downloaded audio file, or None on failure.
    """
    ok, reason = check_disk_space(config.temp_path, config.min_free_disk_gb, config.max_cache_gb)
    if not ok:
        logger.error("Disk space check failed: %s", reason)
        return None

    output_template = str(config.temp_path / f"{video_id}_audio.%(ext)s")

    cmd = [
        "yt-dlp",
        "--extract-audio",
        "--audio-format", "mp3",
        "--audio-quality", "5",
        "--postprocessor-args", "ffmpeg:-ar 16000 -ac 1",
        "--no-warnings",
        "--ignore-errors",
        "--output", output_template,
        *config.yt_dlp_extra_args,
    ]
    if config.yt_dlp_cookies:
        cmd += ["--cookies", config.yt_dlp_cookies]
    elif config.yt_dlp_cookies_from_browser:
        cmd += ["--cookies-from-browser", config.yt_dlp_cookies_from_browser]
    cmd.append(url)

    logger.info("Downloading audio for %s", video_id)

    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    except subprocess.TimeoutExpired:
        logger.error("Audio download timed out for %s", video_id)
        return None
    except FileNotFoundError:
        logger.error("yt-dlp not found")
        return None

    # Find the output file
    for ext in ["mp3", "m4a", "webm", "ogg", "opus"]:
        candidate = config.temp_path / f"{video_id}_audio.{ext}"
        if candidate.exists():
            logger.info("Audio downloaded: %s (%.1f MB)", candidate, candidate.stat().st_size / 1e6)
            return candidate

    # Glob fallback
    matches = list(config.temp_path.glob(f"{video_id}_audio.*"))
    if matches:
        logger.info("Audio downloaded: %s", matches[0])
        return matches[0]

    logger.error("Audio download produced no output for %s. stderr: %s", video_id, result.stderr[:300])
    return None


def download_video(
    url: str,
    video_id: str,
    config: Config,
) -> Optional[Path]:
    """
    Download video (worst quality sufficient for screenshots).
    Returns path to downloaded video file, or None on failure.
    """
    ok, reason = check_disk_space(config.temp_path, config.min_free_disk_gb, config.max_cache_gb)
    if not ok:
        logger.error("Disk space check failed: %s", reason)
        return None

    output_template = str(config.temp_path / f"{video_id}_video.%(ext)s")

    cmd = [
        "yt-dlp",
        "--format", "bestvideo[height<=360]/bestvideo/best",
        "--no-warnings",
        "--ignore-errors",
        "--output", output_template,
        *config.yt_dlp_extra_args,
    ]
    if config.yt_dlp_cookies:
        cmd += ["--cookies", config.yt_dlp_cookies]
    elif config.yt_dlp_cookies_from_browser:
        cmd += ["--cookies-from-browser", config.yt_dlp_cookies_from_browser]
    cmd.append(url)

    logger.info("Downloading video for %s (360p video-only for screenshots)", video_id)

    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
    except subprocess.TimeoutExpired:
        logger.error("Video download timed out for %s", video_id)
        return None
    except FileNotFoundError:
        logger.error("yt-dlp not found")
        return None

    for ext in ["mp4", "mkv", "webm", "avi"]:
        candidate = config.temp_path / f"{video_id}_video.{ext}"
        if candidate.exists():
            logger.info("Video downloaded: %s (%.1f MB)", candidate, candidate.stat().st_size / 1e6)
            return candidate

    matches = list(config.temp_path.glob(f"{video_id}_video.*"))
    if matches:
        return matches[0]

    logger.error("Video download produced no output for %s", video_id)
    return None


def delete_temp_media(video_id: str, config: Config, keep_failed: bool = False) -> list[str]:
    """
    Delete temporary media files for a video.
    Returns list of deleted file paths.
    """
    deleted = []
    patterns = [
        f"{video_id}_audio.*",
        f"{video_id}_video.*",
    ]
    for pattern in patterns:
        for f in config.temp_path.glob(pattern):
            try:
                f.unlink()
                deleted.append(str(f))
                logger.debug("Deleted temp file: %s", f)
            except OSError as e:
                logger.warning("Could not delete %s: %s", f, e)
    return deleted
