"""Caption inspection and download using yt-dlp."""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Optional

from app.logging_setup import get_logger
from app.utils import vtt_to_markdown

if TYPE_CHECKING:
    from app.config import Config

logger = get_logger(__name__)


def _cookie_args(config: "Config | None") -> list[str]:
    if config is None:
        return []
    if config.yt_dlp_cookies:
        return ["--cookies", config.yt_dlp_cookies]
    if config.yt_dlp_cookies_from_browser:
        return ["--cookies-from-browser", config.yt_dlp_cookies_from_browser]
    return []


@dataclass
class CaptionInfo:
    has_manual: bool = False
    has_auto: bool = False
    manual_langs: list[str] = field(default_factory=list)
    auto_langs: list[str] = field(default_factory=list)
    preferred_lang: str = "en"

    @property
    def has_any(self) -> bool:
        return self.has_manual or self.has_auto


def _pick_lang(langs: list[str]) -> Optional[str]:
    """English if the track exists in English, otherwise the first language listed."""
    return next((lang for lang in ("en", "en-US", "en-GB") if lang in langs), langs[0] if langs else None)


def inspect_captions(url: str, prefer_manual: bool = True, config: "Config | None" = None) -> CaptionInfo:
    """
    Use yt-dlp --list-subs to discover available captions without downloading.
    """
    info = CaptionInfo()

    cmd = [
        "yt-dlp",
        "--dump-json",
        "--no-warnings",
        "--skip-download",
        "--ignore-errors",
        *_cookie_args(config),
        url,
    ]

    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    except subprocess.TimeoutExpired:
        logger.error("Caption inspection timed out for %s", url)
        return info
    except FileNotFoundError:
        logger.error("yt-dlp not found")
        return info

    if not result.stdout.strip():
        logger.warning("No output from yt-dlp for %s", url)
        return info

    try:
        data = json.loads(result.stdout.strip().splitlines()[0])
    except (json.JSONDecodeError, IndexError):
        logger.warning("Could not parse yt-dlp JSON for %s", url)
        return info

    subtitles = data.get("subtitles") or {}
    auto_captions = data.get("automatic_captions") or {}

    # yt-dlp lists the chat replay of a live stream as a subtitle track
    info.manual_langs = [lang for lang in subtitles if lang != "live_chat"]
    info.auto_langs = list(auto_captions.keys())
    info.has_manual = len(info.manual_langs) > 0
    info.has_auto = len(info.auto_langs) > 0

    # Pick preferred language
    for lang in ["en", "en-US", "en-GB"]:
        if lang in info.manual_langs:
            info.preferred_lang = lang
            break
        if lang in info.auto_langs:
            info.preferred_lang = lang
            break
    else:
        if info.manual_langs:
            info.preferred_lang = info.manual_langs[0]
        elif info.auto_langs:
            info.preferred_lang = info.auto_langs[0]

    logger.info(
        "Captions for %s: manual=%s, auto=%s",
        url,
        info.manual_langs[:5],
        info.auto_langs[:5],
    )
    return info


def download_captions(
    url: str,
    output_dir: Path,
    caption_info: CaptionInfo,
    prefer_manual: bool = True,
    save_auto: bool = True,
    config: "Config | None" = None,
) -> dict[str, Path]:
    """
    Download available captions to output_dir/captions/.
    Returns dict of {caption_type: path}.
    """
    captions_dir = output_dir / "captions"
    captions_dir.mkdir(parents=True, exist_ok=True)

    downloaded: dict[str, Path] = {}
    # Manual and automatic captions often exist in different languages
    fallback = caption_info.preferred_lang or "en"
    manual_lang = _pick_lang(caption_info.manual_langs) or fallback
    auto_lang = _pick_lang(caption_info.auto_langs) or fallback

    # Download manual captions
    if caption_info.has_manual and (prefer_manual or not caption_info.has_auto):
        path = _download_sub(url, captions_dir, manual_lang, auto=False, suffix="manual", config=config)
        if path:
            downloaded["manual"] = path

    # Download auto captions
    if caption_info.has_auto and save_auto:
        path = _download_sub(url, captions_dir, auto_lang, auto=True, suffix="auto", config=config)
        if path:
            downloaded["auto"] = path

    return downloaded


def _download_sub(
    url: str,
    output_dir: Path,
    lang: str,
    auto: bool,
    suffix: str,
    config: "Config | None" = None,
) -> Optional[Path]:
    """
    Download one subtitle track. Returns path to .vtt file or None.
    """
    output_template = str(output_dir / f"captions_{suffix}.%(ext)s")

    cmd = [
        "yt-dlp",
        "--skip-download",
        "--no-warnings",
        "--ignore-errors",
        "--write-subs" if not auto else "--write-auto-subs",
        "--sub-lang", lang,
        "--sub-format", "vtt",
        "--output", output_template,
        *_cookie_args(config),
        url,
    ]

    logger.debug("Downloading %s captions for lang=%s", suffix, lang)

    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    except subprocess.TimeoutExpired:
        logger.error("Caption download timed out")
        return None
    except FileNotFoundError:
        logger.error("yt-dlp not found")
        return None

    # yt-dlp may produce files like captions_manual.en.vtt
    for f in output_dir.glob(f"captions_{suffix}*.vtt"):
        logger.info("Downloaded caption: %s", f)
        return f

    if result.returncode != 0:
        logger.debug("Caption download stderr: %s", result.stderr[:300])

    return None


def captions_to_transcript(
    caption_path: Path,
    output_dir: Path,
    suffix: str,
) -> Optional[Path]:
    """
    Convert a VTT caption file to a markdown transcript.
    Returns path to the .md file.
    """
    try:
        vtt_content = caption_path.read_text(encoding="utf-8", errors="replace")
    except OSError as e:
        logger.error("Could not read caption file %s: %s", caption_path, e)
        return None

    markdown = vtt_to_markdown(vtt_content)
    if not markdown.strip():
        logger.warning("VTT converted to empty markdown for %s", caption_path)
        return None

    transcripts_dir = output_dir / "transcripts"
    transcripts_dir.mkdir(parents=True, exist_ok=True)
    out_path = transcripts_dir / f"transcript_youtube_{suffix}.md"

    out_path.write_text(markdown, encoding="utf-8")
    logger.info("Saved transcript: %s (%d chars)", out_path, len(markdown))
    return out_path
