"""Shared utilities for Video Knowledge Extractor."""

from __future__ import annotations

import re
import shutil
import socket
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional


# ---------------------------------------------------------------------------
# Per-machine global index filename
# ---------------------------------------------------------------------------
#
# The output folder can be a network share used by several machines.
# _append_to_global_index() (app/indexer.py) has a slow path that reads the
# whole file and rewrites it when re-indexing an existing video, with no
# locking -- unsafe for concurrent writers on a network filesystem. Giving
# each machine its own file removes the race entirely; nothing in the
# codebase reads global_index.jsonl back, so there's no merge step needed.

def global_index_filename() -> str:
    """Per-machine global-index filename, e.g. 'global_index_<hostname>.jsonl'."""
    return f"global_index_{socket.gethostname()}.jsonl"


# ---------------------------------------------------------------------------
# Filename sanitization
# ---------------------------------------------------------------------------

_UNSAFE_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
_MULTI_SPACE = re.compile(r'\s+')
_TRAILING_DOTS_SPACES = re.compile(r'[\s.]+$')


def safe_filename(name: str, max_length: int = 80) -> str:
    """
    Convert an arbitrary string into a safe filesystem filename component.
    - Removes/replaces unsafe characters.
    - Truncates to max_length.
    - Never returns empty string.
    """
    # Replace unsafe chars with underscore
    cleaned = _UNSAFE_CHARS.sub("_", name)
    # Collapse whitespace
    cleaned = _MULTI_SPACE.sub(" ", cleaned).strip()
    # Remove trailing dots/spaces (Windows compat)
    cleaned = _TRAILING_DOTS_SPACES.sub("", cleaned)
    # Truncate, then re-strip trailing dots/spaces exposed by the cut
    cleaned = cleaned[:max_length].strip()
    cleaned = _TRAILING_DOTS_SPACES.sub("", cleaned)
    # Fallback
    if not cleaned:
        cleaned = "untitled"
    return cleaned


def safe_folder_name(video_id: str, title: str) -> str:
    """Build an output folder name from video_id and title."""
    safe_title = safe_filename(title, max_length=60)
    return f"{video_id} - {safe_title}"


# ---------------------------------------------------------------------------
# Time utilities
# ---------------------------------------------------------------------------

def utc_now() -> str:
    """Return current UTC time as ISO 8601 string."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def seconds_to_timestamp(seconds: float) -> str:
    """Convert float seconds to HH-MM-SS string (for filenames)."""
    s = int(seconds)
    h = s // 3600
    m = (s % 3600) // 60
    sec = s % 60
    return f"{h:02d}-{m:02d}-{sec:02d}"


def seconds_to_vtt_timestamp(seconds: float) -> str:
    """Convert float seconds to VTT timestamp HH:MM:SS.mmm."""
    s, ms = divmod(round(seconds * 1000), 1000)  # round first: 3.76 % 1 is 0.7599...
    h = s // 3600
    m = (s % 3600) // 60
    sec = s % 60
    return f"{h:02d}:{m:02d}:{sec:02d}.{ms:03d}"


# ---------------------------------------------------------------------------
# Dependency checks
# ---------------------------------------------------------------------------

def check_ytdlp() -> bool:
    """Return True if yt-dlp is available."""
    return shutil.which("yt-dlp") is not None


def check_ffmpeg() -> bool:
    """Return True if ffmpeg is available."""
    return shutil.which("ffmpeg") is not None


def check_ffprobe() -> bool:
    """Return True if ffprobe is available."""
    return shutil.which("ffprobe") is not None


def check_faster_whisper() -> bool:
    """Return True if faster-whisper Python package is importable."""
    try:
        import faster_whisper  # noqa: F401
        return True
    except ImportError:
        return False


def check_ollama(base_url: str = "http://localhost:11434") -> bool:
    """Return True if Ollama server is reachable."""
    try:
        import urllib.request
        req = urllib.request.urlopen(f"{base_url}/api/tags", timeout=3)
        return req.status == 200
    except Exception:
        return False


def check_lmstudio(base_url: str = "http://localhost:1234") -> bool:
    """Return True if LM Studio server is reachable."""
    try:
        import urllib.request
        req = urllib.request.urlopen(f"{base_url}/v1/models", timeout=3)
        return req.status == 200
    except Exception:
        return False


def get_dependency_status(ollama_base_url: str = "http://localhost:11434",
                          lmstudio_base_url: str = "http://localhost:1234") -> dict[str, bool]:
    return {
        "yt-dlp": check_ytdlp(),
        "ffmpeg": check_ffmpeg(),
        "ffprobe": check_ffprobe(),
        "faster-whisper": check_faster_whisper(),
        "ollama": check_ollama(ollama_base_url),
        "lmstudio": check_lmstudio(lmstudio_base_url),
    }


# ---------------------------------------------------------------------------
# Disk space utilities
# ---------------------------------------------------------------------------

def get_free_disk_gb(path: Path) -> float:
    """Return free disk space in GB for the given path."""
    stat = shutil.disk_usage(str(path))
    return stat.free / (1024 ** 3)


def get_dir_size_gb(path: Path) -> float:
    """Return total size of a directory in GB."""
    if not path.exists():
        return 0.0
    total = sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
    return total / (1024 ** 3)


def check_disk_space(temp_path: Path, min_free_gb: float, max_cache_gb: float) -> tuple[bool, str]:
    """
    Check if there is enough disk space to proceed.
    Returns (ok, reason).
    """
    free_gb = get_free_disk_gb(temp_path)
    cache_gb = get_dir_size_gb(temp_path)

    if free_gb < min_free_gb:
        return False, f"Only {free_gb:.1f} GB free, need {min_free_gb} GB minimum"
    if cache_gb >= max_cache_gb:
        return False, f"Cache is {cache_gb:.1f} GB, limit is {max_cache_gb} GB"
    return True, "OK"


# ---------------------------------------------------------------------------
# Content-quality checks (RAG index hygiene)
# ---------------------------------------------------------------------------
#
# Whisper hallucinates short fabricated sentences on silent/near-silent audio,
# and the LLM writes a "no spoken content" disclaimer when handed such a
# transcript. Both look like real text (non-empty, sometimes even a few
# hundred chars) but carry zero extractable knowledge, so a plain length
# check on raw text isn't enough to keep them out of the search/embedding
# index — this strips the known boilerplate/noise first and checks for the
# recurring disclaimer phrasing before measuring what's left.

_TRANSCRIPT_HEADER_RE = re.compile(
    r'^#\s*Clean Transcript\s*\n+\*Source:[^\n]*\n+---\s*', re.IGNORECASE
)
_BRACKETED_TAG_RE = re.compile(r'[\(\[][^)\]]{0,60}[\)\]]')
_NO_CONTENT_MARKERS = (
    "no spoken content",
    "visual-only",
    "no audio transcript available",
    "silent video",
    "silent clip",
    "no transcript available",
    "notes generated from video metadata",
)
# Counts individual word CHARACTERS, not word-shaped runs (\w{2,} etc.) — a
# run-count approach conflates "word count" for space-delimited scripts with
# "clause count" for scripts with no whitespace (CJK), which would unfairly
# reject genuine short CJK content (a real Chinese paragraph can match as few
# as 5-6 "runs" total, one per punctuation-delimited clause, while conveying
# as much content as a 40-word English sentence). Counting characters instead
# of runs is script-agnostic: \w is Unicode-aware (matches Latin, Cyrillic,
# CJK, etc.), and real prose in any script is overwhelmingly \w characters,
# while pure symbol/punctuation noise (">>>><<<<") contains none at all.
_WORD_CHAR_RE = re.compile(r'\w', re.UNICODE)


def _strip_noise(text: str) -> str:
    stripped = _TRANSCRIPT_HEADER_RE.sub("", text or "", count=1)
    return _BRACKETED_TAG_RE.sub(" ", stripped)


def real_content_length(text: str) -> int:
    """
    Length of `text` after stripping the transcript-header boilerplate and
    bracketed non-speech tags ("[MUSIC PLAYING]", "(water splashing)").
    A near-silent video's transcript collapses to near-zero under this; a
    real transcript or note, even a short one, does not.
    """
    return len(_strip_noise(text).strip())


def has_real_transcript(text: str, min_chars: int = 80, min_word_chars: int = 20) -> bool:
    """
    True if a transcript is more than boilerplate/bracket-tags/hallucination
    noise. Two independent gates: enough raw characters AND enough actual
    word characters once bracket tags are stripped.

    Found in use: a Whisper transcript that's ENTIRELY repeated
    "[FOREIGN]" placeholder tags (meaning Whisper detected speech but
    couldn't transcribe it) passed the char-length gate alone — the tags
    themselves get stripped correctly, but the surrounding ">>" speaker-turn
    markers survive, and enough repetitions of ">>" accumulate past
    min_chars even though zero real words remain. Confirmed downstream
    impact: every LLM tested still generated a "summary" from this content-
    free input, and at least one model hallucinated an entire fabricated
    scenario (wrong language, wrong location, invented host) rather than
    declining. The word-char gate catches this: ">>>> >>" has zero \\w
    characters, so it fails regardless of accumulated punctuation.

    NOT caught by this gate (a real, separate, harder problem, deliberately
    not addressed here): Whisper hallucinating a short REAL phrase repeated
    many times on music-only audio (the same two words over and over) has
    plenty of real word characters, just degenerate repetition. A reliable
    fix needs a lexical-diversity/repetition check, which risks false
    rejections on genuinely short, naturally repetitive real content if the
    threshold isn't carefully validated — left as a known open gap rather
    than rushing an untuned heuristic in.
    """
    stripped = _strip_noise(text)
    if len(stripped.strip()) < min_chars:
        return False
    return len(_WORD_CHAR_RE.findall(stripped)) >= min_word_chars


def is_placeholder_note(text: str, min_chars: int = 100) -> bool:
    """
    True if a single note file (summary/knowledge/key_points/action_items) is
    an LLM "no content" disclaimer rather than real extracted knowledge.
    """
    if not text or not text.strip():
        return True
    if any(m in text.lower() for m in _NO_CONTENT_MARKERS):
        return True
    return real_content_length(text) < min_chars


# ---------------------------------------------------------------------------
# Deterministic Fahrenheit->Celsius annotation
# ---------------------------------------------------------------------------
#
# The note-generation prompt asks the LLM to convert F to C itself
# (°C = (°F-32)*5/9). Small local models do this arithmetic unreliably —
# some generated notes ended up with a physically impossible temperature
# (e.g. "27-90°C" as a housing range), most likely a half-converted range
# where one bound got relabelled °C without being computed. Pre-computing the conversion in code and inlining it next
# to the source value means the model only has to copy a number, not do math.

# A signed number with an optional decimal part ("-10", "98.6", "27,5"). Never the tail of
# a longer number: "27.5°C" is not "5°C", and "1000°C" is not "0°C". A "-" right after a
# word or number is a hyphen or a range, not a minus.
_TEMP_NUMBER = r'(?<![\d.,])(?:(?<![\w°])[-−])?\d{1,3}(?:\.\d+|,\d)?(?![\d])'


def _temperature_re(unit: str) -> re.Pattern:
    """Match a temperature or a range ("20-25", "20 to 25") in one unit, or an annotation
    from an earlier run ("[=32°C]"), which the callers leave alone."""
    return re.compile(
        r'\[=[^\]]*\]'
        rf'|(?P<lo>{_TEMP_NUMBER})\s*°?\s*(?:(?:-|–|to)\s*(?P<hi>[-−]?\d{{1,3}}(?:\.\d+|,\d)?)\s*)?'
        rf'(?:°\s*{unit[0]}\b|degrees?\s+{unit[0]}(?:{unit[1:]})?\b)(?!\s*\[=)',
        re.IGNORECASE,
    )


_FAHRENHEIT_RE = _temperature_re("Fahrenheit")
_CELSIUS_RE = _temperature_re("Celsius")


def _annotate(text: str, pattern: re.Pattern, convert, unit: str) -> str:
    def _replace(match: re.Match) -> str:
        if match["lo"] is None:  # an existing annotation
            return match[0]
        values = [
            round(convert(float(v.replace("−", "-").replace(",", "."))))
            for v in (match["lo"], match["hi"]) if v
        ]
        separator = " to " if min(values) < 0 else "-"
        return f"{match[0]} [={separator.join(map(str, values))}{unit}]"

    return pattern.sub(_replace, text)


def annotate_fahrenheit_conversions(text: str) -> str:
    """
    Inline a pre-computed Celsius equivalent next to every Fahrenheit mention
    in `text`, e.g. "90°F" -> "90°F [=32°C]". Leaves already-Celsius values
    untouched. Idempotent: a value that already has an annotation is skipped.
    """
    return _annotate(text, _FAHRENHEIT_RE, lambda f: (f - 32) * 5 / 9, "°C")


def annotate_celsius_conversions(text: str) -> str:
    """
    Inline a pre-computed Fahrenheit equivalent next to every Celsius mention
    in `text`, e.g. "25°C" -> "25°C [=77°F]" and "20 to 25°C" ->
    "20 to 25°C [=68-77°F]". Mirrors annotate_fahrenheit_conversions() for
    the opposite direction, for the same reason: found in use that
    a model asked to state a bare Celsius value "as-is" (no conversion
    requested) sometimes adds one unprompted anyway and gets range
    arithmetic wrong — confirmed case: `mistral-7b` wrote "20 to 25°C [77 to
    77°F]" (duplicated the upper bound's F value instead of separately
    converting the lower bound; correct is 68-77°F). Pre-computing removes
    the arithmetic from the model's job entirely, same fix pattern as the
    F->C direction. Idempotent like the Fahrenheit version.
    """
    return _annotate(text, _CELSIUS_RE, lambda c: c * 9 / 5 + 32, "°F")


# ---------------------------------------------------------------------------
# VTT parsing
# ---------------------------------------------------------------------------

_VTT_TIME_RE = re.compile(r"(?:\d+:)?\d{1,2}:\d{2}[.,]\d{3}")


def _vtt_seconds(timestamp: str) -> float:
    """"01:02:03.500" or "02:03.500" -> seconds."""
    seconds = 0.0
    for part in timestamp.replace(",", ".").split(":"):
        seconds = seconds * 60 + float(part)
    return seconds


def vtt_to_markdown(vtt_content: str) -> str:
    """
    Convert WebVTT caption content to clean markdown text.
    Strips cue headers. Automatic captions roll: each cue repeats lines from the one
    before, so a line is dropped if the same line was on screen up to a second ago.
    The same sentence later in the video is kept.
    """
    lines = vtt_content.splitlines()
    text_lines: list[str] = []
    last_shown: dict[str, float] = {}  # line -> when it was last on screen (seconds)
    cue_start = cue_end = 0.0

    in_cue = False
    for line in lines:
        line = line.strip()

        # Skip header
        if line.startswith("WEBVTT"):
            continue
        # Skip NOTE blocks
        if line.startswith("NOTE"):
            in_cue = False
            continue
        # Timestamp line
        if "-->" in line:
            in_cue = True
            times = [_vtt_seconds(t) for t in _VTT_TIME_RE.findall(line)]
            if len(times) >= 2:  # keep the previous times if this line is malformed
                cue_start, cue_end = times[:2]
            continue
        # Empty line = end of cue
        if not line:
            in_cue = False
            continue
        # Skip numeric cue IDs
        if in_cue is False and line.isdigit():
            continue

        if in_cue and line:
            # Strip HTML tags from auto-captions
            clean = re.sub(r"<[^>]+>", "", line).strip()
            clean = re.sub(r"&amp;", "&", clean)
            clean = re.sub(r"&lt;", "<", clean)
            clean = re.sub(r"&gt;", ">", clean)
            clean = re.sub(r"&nbsp;", " ", clean)
            if not clean:
                continue
            if clean not in last_shown or cue_start > last_shown[clean] + 1.0:
                text_lines.append(clean)
            last_shown[clean] = cue_end

    return "\n".join(text_lines)
