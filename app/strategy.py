"""Video type classifier and processing strategy selector."""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum
from typing import Optional

from app.captions import CaptionInfo
from app.config import Config
from app.logging_setup import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Video types
# ---------------------------------------------------------------------------

class VideoType(str, Enum):
    TALKING_HEAD = "talking_head"
    LECTURE = "lecture"
    SCREEN_RECORDING = "screen_recording"
    CODING_TUTORIAL = "coding_tutorial"
    REPAIR_TUTORIAL = "repair_tutorial"
    PRODUCT_REVIEW = "product_review"
    PRESENTATION_SLIDES = "presentation_slides"
    DOCUMENTARY = "documentary"
    INTERVIEW = "interview"
    UNKNOWN = "unknown"


# Patterns: (regex, VideoType)
_CLASSIFICATION_RULES: list[tuple[re.Pattern, VideoType]] = [
    (re.compile(r"\b(coding|programming|python|javascript|typescript|c\+\+|c#|java|rust|golang|"
                r"react|angular|vue|django|flask|fastapi|node|npm|git|github|"
                r"algorithm|data.?structure|leetcode|tutorial|build|develop)\b", re.I),
     VideoType.CODING_TUTORIAL),
    (re.compile(r"\b(repair|fix|restore|replace|broken|disassemble|teardown|solder|"
                r"diagnose|troubleshoot|how.?to.?fix)\b", re.I),
     VideoType.REPAIR_TUTORIAL),
    (re.compile(r"\b(lecture|course|class|university|professor|semester|syllabus|"
                r"module|lesson|chapter|study|academia)\b", re.I),
     VideoType.LECTURE),
    (re.compile(r"\b(review|unbox|unboxing|comparison|versus|vs\.?|pros.?cons|"
                r"worth.?(buying|it)|buying.?guide|best|top.?\d+)\b", re.I),
     VideoType.PRODUCT_REVIEW),
    (re.compile(r"\b(interview|podcast|conversation|chat.?with|talking.?with|"
                r"episode|guest|host)\b", re.I),
     VideoType.INTERVIEW),
    (re.compile(r"\b(documentary|history|explained|origin|story.?of|evolution.?of|"
                r"how.*(world|internet|science|technology|society))\b", re.I),
     VideoType.DOCUMENTARY),
    (re.compile(r"\b(presentation|slides|keynote|talk|conference|summit|meetup|"
                r"ted.?talk|demo.?day)\b", re.I),
     VideoType.PRESENTATION_SLIDES),
    (re.compile(r"\b(screen.?record|walkthrough|demo|showcase|screencast)\b", re.I),
     VideoType.SCREEN_RECORDING),
    (re.compile(r"\b(vlog|day.?in.?my.?life|talking|rant|opinion|thoughts.?on|"
                r"react(ion)?|commentary)\b", re.I),
     VideoType.TALKING_HEAD),
]


def classify_video_type(title: str, description: str) -> VideoType:
    """
    Simple rule-based video type classifier.
    Returns the first matching VideoType, or UNKNOWN.
    """
    text = f"{title} {description}"

    for pattern, video_type in _CLASSIFICATION_RULES:
        if pattern.search(text):
            logger.debug("Video classified as %s (matched pattern)", video_type)
            return video_type

    return VideoType.UNKNOWN


# ---------------------------------------------------------------------------
# Processing strategy
# ---------------------------------------------------------------------------

class ProcessingStrategy(str, Enum):
    CAPTIONS_FIRST = "captions_first"
    AUTO_CAPTIONS_ONLY = "auto_captions_only"
    AUTO_CAPTIONS_PLUS_WHISPER = "auto_captions_plus_optional_whisper"
    AUDIO_FIRST = "audio_first"
    SKIP_TOO_LONG = "skip_too_long"
    SKIP_NO_CONTENT = "skip_no_content"


@dataclass
class StrategyDecision:
    strategy: ProcessingStrategy
    use_screenshots: bool
    skip_reason: Optional[str] = None
    notes: str = ""

    @property
    def should_skip(self) -> bool:
        return self.strategy in (
            ProcessingStrategy.SKIP_TOO_LONG,
            ProcessingStrategy.SKIP_NO_CONTENT,
        )


def select_strategy(
    duration_seconds: Optional[int],
    caption_info: CaptionInfo,
    video_type: VideoType,
    config: Config,
) -> StrategyDecision:
    """
    Select a processing strategy based on video metadata and caption availability.
    """
    max_seconds = config.max_video_duration_minutes * 60

    # Duration check
    if duration_seconds and duration_seconds > max_seconds:
        return StrategyDecision(
            strategy=ProcessingStrategy.SKIP_TOO_LONG,
            use_screenshots=False,
            skip_reason=(
                f"Duration {duration_seconds}s exceeds limit "
                f"{max_seconds}s ({config.max_video_duration_minutes} min)"
            ),
        )

    # Caption strategy
    if caption_info.has_manual:
        strategy = ProcessingStrategy.CAPTIONS_FIRST
        notes = "Manual captions available"
    elif caption_info.has_auto:
        if config.run_whisper_if_only_auto_captions:
            strategy = ProcessingStrategy.AUTO_CAPTIONS_PLUS_WHISPER
            notes = "Auto captions + optional Whisper"
        else:
            strategy = ProcessingStrategy.AUTO_CAPTIONS_ONLY
            notes = "Auto captions only"
    elif config.download_audio_fallback:
        strategy = ProcessingStrategy.AUDIO_FIRST
        notes = "No captions — audio download + Whisper"
    else:
        return StrategyDecision(
            strategy=ProcessingStrategy.SKIP_NO_CONTENT,
            use_screenshots=False,
            skip_reason="No captions and audio fallback disabled",
        )

    # Screenshot decision
    screenshot_types = {
        VideoType.CODING_TUTORIAL,
        VideoType.SCREEN_RECORDING,
        VideoType.REPAIR_TUTORIAL,
        VideoType.PRODUCT_REVIEW,
        VideoType.LECTURE,
        VideoType.PRESENTATION_SLIDES,
        VideoType.DOCUMENTARY,
    }
    low_screenshot_types = {VideoType.TALKING_HEAD, VideoType.INTERVIEW}

    use_screenshots = False
    if video_type in screenshot_types and config.download_video_for_screenshots:
        use_screenshots = True
    elif video_type in low_screenshot_types:
        use_screenshots = False  # Skip screenshots for talking head / interview
    elif config.download_video_for_screenshots:
        use_screenshots = True  # Default on for unknown types

    return StrategyDecision(
        strategy=strategy,
        use_screenshots=use_screenshots,
        notes=notes,
    )
