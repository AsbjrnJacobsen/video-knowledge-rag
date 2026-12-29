"""Notes generation and output assembly."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from app.logging_setup import get_logger
from app.utils import utc_now

logger = get_logger(__name__)


def write_metadata(
    output_dir: Path,
    video_id: str,
    title: str,
    channel: str,
    url: str,
    duration_seconds: Optional[int],
    published_at: Optional[str],
    description: Optional[str],
    video_type: Optional[str],
    source_type: str = "youtube",
) -> Path:
    """Write metadata.json to the output directory."""
    metadata = {
        "video_id": video_id,
        "source_type": source_type,
        "url": url,
        "title": title,
        "channel": channel,
        "duration_seconds": duration_seconds,
        "published_at": published_at,
        "description": description,
        "video_type": video_type,
        "extracted_at": utc_now(),
    }

    path = output_dir / "metadata.json"
    path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("Saved metadata.json: %s", path)
    return path


def write_processing_report(
    output_dir: Path,
    video_id: str,
    title: str,
    url: str,
    strategy: str,
    caption_info_dict: dict,
    whisper_used: bool,
    screenshot_paths: list[Path],
    llm_used: bool,
    temp_media_deleted: bool,
    errors_or_warnings: list[str],
    confidence_score: float,
    started_at: str,
    finished_at: str,
) -> Path:
    """Write processing_report.json."""
    report = {
        "video_id": video_id,
        "title": title,
        "url": url,
        "chosen_strategy": strategy,
        "captions_found": caption_info_dict.get("has_any", False),
        "manual_captions_found": caption_info_dict.get("has_manual", False),
        "auto_captions_found": caption_info_dict.get("has_auto", False),
        "whisper_used": whisper_used,
        "screenshots_taken": len(screenshot_paths),
        "screenshot_files": [str(p.name) for p in screenshot_paths],
        "llm_used": llm_used,
        "temp_media_deleted": temp_media_deleted,
        "errors_or_warnings": errors_or_warnings,
        "confidence_score": confidence_score,
        "started_at": started_at,
        "finished_at": finished_at,
    }

    path = output_dir / "processing_report.json"
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("Saved processing_report.json")
    return path


def compute_confidence_score(
    has_manual_captions: bool,
    has_auto_captions: bool,
    has_whisper: bool,
    has_llm_notes: bool,
    has_screenshots: bool,
    transcript_length: int,
) -> float:
    """
    Heuristic confidence score 0.0–1.0.
    """
    score = 0.0

    # Transcript quality
    if has_manual_captions:
        score += 0.40
    elif has_whisper:
        score += 0.30
    elif has_auto_captions:
        score += 0.20

    # Content length
    if transcript_length > 5000:
        score += 0.20
    elif transcript_length > 1000:
        score += 0.10

    # LLM notes
    if has_llm_notes:
        score += 0.25

    # Screenshots
    if has_screenshots:
        score += 0.15

    return min(round(score, 2), 1.0)


def determine_done_status(
    confidence_score: float,
    has_transcript: bool,
    has_llm: bool,
    has_screenshots_required: bool,
    has_screenshots: bool,
    warnings: list[str],
) -> str:
    """
    Determine terminal job status based on artifacts available.
    """
    if not has_transcript:
        return "FAILED"

    if has_screenshots_required and not has_screenshots:
        warnings.append("Screenshots were required by strategy but could not be extracted")
        return "DONE_WITH_WARNINGS"

    if warnings:
        if confidence_score >= 0.5:
            return "DONE_WITH_WARNINGS"
        return "DONE_LOW_CONFIDENCE"

    if confidence_score >= 0.6:
        return "DONE_HIGH_CONFIDENCE"
    elif confidence_score >= 0.3:
        return "DONE_LOW_CONFIDENCE"
    else:
        return "DONE_WITH_WARNINGS"
