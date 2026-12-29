"""Screenshot/keyframe extraction using ffmpeg."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Optional

from app.config import Config
from app.logging_setup import get_logger
from app.utils import check_ffmpeg, seconds_to_timestamp

logger = get_logger(__name__)


def extract_screenshots(
    video_path: Path,
    output_dir: Path,
    config: Config,
) -> list[Path]:
    """
    Extract screenshots from a video file.
    Uses scene-change detection if config.screenshot_mode == 'scene',
    otherwise uses interval mode.
    Returns list of screenshot paths.
    """
    if not check_ffmpeg():
        logger.warning("ffmpeg not found — skipping screenshots")
        return []

    screenshots_dir = output_dir / "screenshots"
    screenshots_dir.mkdir(parents=True, exist_ok=True)

    if config.screenshot_mode == "scene":
        paths = _extract_scene_screenshots(video_path, screenshots_dir, config)
        if not paths:
            logger.info("Scene detection found no screenshots, falling back to interval mode")
            paths = _extract_interval_screenshots(video_path, screenshots_dir, config)
    else:
        paths = _extract_interval_screenshots(video_path, screenshots_dir, config)

    logger.info("Extracted %d screenshots", len(paths))
    return paths


def _extract_scene_screenshots(
    video_path: Path,
    screenshots_dir: Path,
    config: Config,
) -> list[Path]:
    """
    Use ffmpeg scene change detection to extract keyframes.
    """
    # First pass: detect scene change timestamps
    cmd_detect = [
        "ffmpeg",
        "-i", str(video_path),
        "-vf", "select='gt(scene,0.3)',showinfo",
        "-vsync", "vfr",
        "-f", "null",
        "-",
    ]

    try:
        result = subprocess.run(
            cmd_detect, capture_output=True, text=True, timeout=300
        )
    except (subprocess.TimeoutExpired, FileNotFoundError) as e:
        logger.error("ffmpeg scene detection failed: %s", e)
        return []

    # Parse timestamps from stderr (showinfo outputs to stderr)
    import re
    timestamps: list[float] = []
    for match in re.finditer(r"pts_time:([\d.]+)", result.stderr):
        try:
            timestamps.append(float(match.group(1)))
        except ValueError:
            pass

    if not timestamps:
        return []

    # Limit screenshots
    max_ss = config.max_screenshots_per_video
    if len(timestamps) > max_ss:
        # Sample evenly
        step = len(timestamps) / max_ss
        timestamps = [timestamps[int(i * step)] for i in range(max_ss)]

    return _extract_frames_at_timestamps(video_path, screenshots_dir, timestamps)


def _extract_interval_screenshots(
    video_path: Path,
    screenshots_dir: Path,
    config: Config,
) -> list[Path]:
    """
    Extract screenshots at fixed intervals.
    """
    # Get video duration
    duration = _get_video_duration(video_path)
    if not duration:
        logger.warning("Could not determine video duration for interval screenshots")
        return []

    interval = config.screenshot_interval_seconds
    max_ss = config.max_screenshots_per_video

    timestamps = []
    t = interval
    while t < duration and len(timestamps) < max_ss:
        timestamps.append(t)
        t += interval

    if not timestamps:
        return []

    return _extract_frames_at_timestamps(video_path, screenshots_dir, timestamps)


def _extract_frames_at_timestamps(
    video_path: Path,
    screenshots_dir: Path,
    timestamps: list[float],
) -> list[Path]:
    """Extract individual frames at given timestamps using ffmpeg."""
    paths: list[Path] = []

    for i, ts in enumerate(timestamps, 1):
        ts_str = seconds_to_timestamp(ts)
        out_path = screenshots_dir / f"{i:04d}_{ts_str}.jpg"

        cmd = [
            "ffmpeg",
            "-ss", str(ts),
            "-i", str(video_path),
            "-frames:v", "1",
            "-q:v", "2",
            "-y",
            str(out_path),
        ]

        try:
            result = subprocess.run(cmd, capture_output=True, timeout=30)
            if result.returncode == 0 and out_path.exists() and out_path.stat().st_size > 1000:
                paths.append(out_path)
            else:
                logger.debug("Screenshot failed at %s", ts_str)
        except (subprocess.TimeoutExpired, FileNotFoundError) as e:
            logger.debug("ffmpeg error at %s: %s", ts_str, e)

    return paths


def _get_video_duration(video_path: Path) -> Optional[float]:
    """Get video duration in seconds using ffprobe."""
    import shutil
    if not shutil.which("ffprobe"):
        return None

    cmd = [
        "ffprobe",
        "-v", "quiet",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        str(video_path),
    ]

    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        return float(result.stdout.strip())
    except (ValueError, subprocess.TimeoutExpired, FileNotFoundError):
        return None
