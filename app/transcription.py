"""Audio transcription — pluggable backend (faster-whisper or whisper.cpp)."""

from __future__ import annotations

import os
import re
import threading
from abc import ABC, abstractmethod
from contextlib import contextmanager
from pathlib import Path
from typing import Optional

from app.logging_setup import get_logger
from app.utils import seconds_to_vtt_timestamp

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Backend abstraction
# ---------------------------------------------------------------------------

class WhisperBackend(ABC):
    @abstractmethod
    def is_available(self) -> bool: ...

    @abstractmethod
    def transcribe(
        self,
        audio_path: Path,
        output_dir: Path,
        model_name: str,
    ) -> Optional[Path]: ...


# ---------------------------------------------------------------------------
# faster-whisper backend (CPU only on Windows/AMD, but fast on NVIDIA/CPU)
# ---------------------------------------------------------------------------

class FasterWhisperBackend(WhisperBackend):
    def __init__(
        self,
        n_threads: Optional[int] = None,
        device: str = "cpu",
        beam_size: int = 5,
    ) -> None:
        self.n_threads = n_threads
        self.device = device
        self.beam_size = beam_size

    def is_available(self) -> bool:
        try:
            import faster_whisper  # noqa: F401
            return True
        except ImportError:
            return False

    def transcribe(self, audio_path: Path, output_dir: Path, model_name: str) -> Optional[Path]:
        if not self.is_available():
            logger.info("faster-whisper not installed — skipping")
            return None
        try:
            from faster_whisper import WhisperModel  # type: ignore
        except ImportError:
            logger.warning("faster-whisper import failed")
            return None

        compute_type = "float16" if self.device == "cuda" else "int8"
        logger.info("faster-whisper: loading model %s (device=%s, compute=%s)", model_name, self.device, compute_type)
        kwargs = {"device": self.device, "compute_type": compute_type}
        if self.n_threads and self.device == "cpu":
            kwargs["cpu_threads"] = self.n_threads
        try:
            model = WhisperModel(model_name, **kwargs)
        except Exception as e:
            logger.error("Failed to load faster-whisper model %s: %s", model_name, e)
            return None

        logger.info("faster-whisper: transcribing %s (beam_size=%d)", audio_path, self.beam_size)
        try:
            segments, info = model.transcribe(
                str(audio_path),
                beam_size=self.beam_size,
                word_timestamps=False,
                vad_filter=True,
            )
            return _write_whisper_output(output_dir, segments, info.language, info.language_probability)
        except Exception as e:
            logger.error("faster-whisper transcription failed: %s", e)
            return None


# ---------------------------------------------------------------------------
# whisper.cpp backend via pywhispercpp
# ---------------------------------------------------------------------------

class WhisperCppBackend(WhisperBackend):
    """
    Uses pywhispercpp (Python bindings for whisper.cpp).
    The standard pip wheel is CPU-only; GPU offload needs whisper.cpp built from source.

    Install:  pip install pywhispercpp
    Models:   download GGML model files from
              https://huggingface.co/ggerganov/whisper.cpp/tree/main
              and set whispercpp_model_path in config.yaml.

    If whispercpp_model_path is empty or a bare model name (e.g. "small"),
    pywhispercpp will try to auto-download the model on first use.
    """

    def __init__(self, model_path: str = "small", n_threads: int = 4, n_gpu_layers: int = 0) -> None:
        self.model_path = model_path or "small"
        self.n_threads = max(1, n_threads)
        self.n_gpu_layers = n_gpu_layers

    def is_available(self) -> bool:
        try:
            import pywhispercpp  # noqa: F401
            return True
        except ImportError:
            return False

    def transcribe(self, audio_path: Path, output_dir: Path, model_name: str) -> Optional[Path]:
        if not self.is_available():
            logger.warning("pywhispercpp not installed — cannot use whisper.cpp backend. "
                           "Install with: pip install pywhispercpp")
            return None

        # Use configured model_path if set; else fall back to model_name from config
        effective_model = self.model_path if self.model_path != "small" else model_name

        use_gpu = self.n_gpu_layers > 0
        logger.info("whisper.cpp: loading model %s (threads=%d, gpu=%s)",
                    effective_model, self.n_threads, use_gpu)
        try:
            from pywhispercpp.model import Model  # type: ignore
            context_params = {"use_gpu": True, "gpu_device": 0} if use_gpu else None
            model = Model(effective_model, context_params=context_params, n_threads=self.n_threads)
        except Exception as e:
            logger.error("whisper.cpp model load failed: %s", e)
            return None

        logger.info("whisper.cpp: transcribing %s", audio_path)
        try:
            segments = model.transcribe(str(audio_path))
            return _write_whisper_output_cpp(output_dir, segments)
        except Exception as e:
            logger.error("whisper.cpp transcription failed: %s", e)
            return None


# ---------------------------------------------------------------------------
# Shared output writer
# ---------------------------------------------------------------------------

@contextmanager
def _complete_file(path: Path):
    """
    Open a text file that only gets its final name when the block succeeds. A later run
    reuses a transcript it finds on disk, so half of one must never look finished.
    """
    part = path.with_name(f"{path.name}.{threading.get_ident()}.part")
    try:
        with open(part, "w", encoding="utf-8") as f:
            yield f
        os.replace(part, path)
    finally:
        part.unlink(missing_ok=True)


def _write_whisper_output(
    output_dir: Path,
    segments,
    language: str,
    language_probability: float,
) -> Optional[Path]:
    transcripts_dir = output_dir / "transcripts"
    transcripts_dir.mkdir(parents=True, exist_ok=True)
    out_path = transcripts_dir / "transcript_whisper.md"
    try:
        with _complete_file(out_path) as f:
            f.write("# Whisper Transcript\n\n")
            f.write(f"*Language detected: {language} (probability: {language_probability:.2f})*\n\n")
            f.write("---\n\n")
            for segment in segments:
                ts = seconds_to_vtt_timestamp(segment.start)
                f.write(f"**[{ts}]** {segment.text.strip()}\n\n")
        logger.info("Whisper transcript saved: %s", out_path)
        return out_path
    except Exception as e:
        logger.error("Failed to write whisper output: %s", e)
        return None


def _write_whisper_output_cpp(output_dir: Path, segments) -> Optional[Path]:
    """Write pywhispercpp segments (slightly different API)."""
    transcripts_dir = output_dir / "transcripts"
    transcripts_dir.mkdir(parents=True, exist_ok=True)
    out_path = transcripts_dir / "transcript_whisper.md"
    try:
        with _complete_file(out_path) as f:
            f.write("# Whisper Transcript\n\n*Source: whisper.cpp*\n\n---\n\n")
            for seg in segments:
                # pywhispercpp segments have .t0 (start, in units of 10 ms) and .text
                try:
                    start_s = getattr(seg, 't0', 0) / 100.0
                    text = getattr(seg, 'text', str(seg)).strip()
                    ts = seconds_to_vtt_timestamp(start_s)
                    f.write(f"**[{ts}]** {text}\n\n")
                except Exception:
                    f.write(f"{seg}\n\n")
        logger.info("whisper.cpp transcript saved: %s", out_path)
        return out_path
    except Exception as e:
        logger.error("Failed to write whisper.cpp output: %s", e)
        return None


# ---------------------------------------------------------------------------
# Backend factory
# ---------------------------------------------------------------------------

def get_whisper_backend(config) -> WhisperBackend:
    """Return the configured Whisper backend instance."""
    backend_name = getattr(config, "whisper_backend", "faster_whisper").lower().strip()
    n_threads = getattr(config, "whisper_n_threads", 4)

    if backend_name == "whispercpp":
        return WhisperCppBackend(
            model_path=getattr(config, "whispercpp_model_path", "small"),
            n_threads=n_threads,
            n_gpu_layers=getattr(config, "whisper_n_gpu_layers", 0),
        )
    return FasterWhisperBackend(
        n_threads=n_threads,
        device=getattr(config, "whisper_device", "cpu"),
        beam_size=getattr(config, "whisper_beam_size", 5),
    )


def check_whisper_backend(config) -> bool:
    """Return True if the configured Whisper backend is available."""
    return get_whisper_backend(config).is_available()


# ---------------------------------------------------------------------------
# Public API — used by processor.py
# ---------------------------------------------------------------------------

def transcribe_audio(
    audio_path: Path,
    output_dir: Path,
    config_or_model: object,
) -> Optional[Path]:
    """
    Transcribe audio using the configured backend.

    config_or_model can be a Config object (new API) or a model name string
    (legacy, for backward compat — uses FasterWhisperBackend).
    """
    if isinstance(config_or_model, str):
        backend = FasterWhisperBackend()
        model_name = config_or_model
    else:
        backend = get_whisper_backend(config_or_model)
        model_name = getattr(config_or_model, "whisper_model", "small")

    return backend.transcribe(audio_path, output_dir, model_name)


def generate_clean_transcript(
    output_dir: Path,
    caption_paths: dict,
    whisper_path: Optional[Path] = None,
    substitutions: Optional[dict] = None,
) -> Optional[Path]:
    """
    Generate transcript_clean.md from the best available source.
    Priority: manual captions > Whisper > auto captions.
    Applies word-boundary substitutions if provided.
    """
    transcripts_dir = output_dir / "transcripts"
    transcripts_dir.mkdir(parents=True, exist_ok=True)
    out_path = transcripts_dir / "transcript_clean.md"

    source_path: Optional[Path] = None
    source_label = ""

    manual_tr = transcripts_dir / "transcript_youtube_manual.md"
    auto_tr = transcripts_dir / "transcript_youtube_auto.md"

    if manual_tr.exists() and manual_tr.stat().st_size > 100:
        source_path = manual_tr
        source_label = "YouTube manual captions"
    elif whisper_path and whisper_path.exists() and whisper_path.stat().st_size > 100:
        source_path = whisper_path
        source_label = "Whisper transcription"
    elif auto_tr.exists() and auto_tr.stat().st_size > 100:
        source_path = auto_tr
        source_label = "YouTube auto-captions"

    if not source_path:
        logger.warning("No transcript source found for %s", output_dir)
        return None

    content = source_path.read_text(encoding="utf-8", errors="replace")
    cleaned = _clean_transcript_text(content)

    if substitutions:
        cleaned = _apply_substitutions(cleaned, substitutions)

    with open(out_path, "w", encoding="utf-8") as f:
        f.write("# Clean Transcript\n\n")
        f.write(f"*Source: {source_label}*\n\n")
        f.write("---\n\n")
        f.write(cleaned)

    logger.info("Clean transcript saved: %s (%d chars)", out_path, len(cleaned))
    return out_path


# ---------------------------------------------------------------------------
# Text processing helpers
# ---------------------------------------------------------------------------

def _apply_substitutions(text: str, substitutions: dict) -> str:
    """Apply word-boundary-aware substitutions (case-insensitive)."""
    for wrong, correct in substitutions.items():
        try:
            pattern = re.compile(r'\b' + re.escape(wrong) + r'\b', re.IGNORECASE)
            text = pattern.sub(correct, text)
        except re.error:
            text = text.replace(wrong, correct)
    return text


def _clean_transcript_text(text: str) -> str:
    """Basic transcript cleanup: strip headers, merge lines, remove filler."""
    text = re.sub(r"^#.*\n+", "", text, flags=re.MULTILINE)
    text = re.sub(r"^\*.*\*\n+", "", text, flags=re.MULTILINE)
    text = re.sub(r"^---\n+", "", text, flags=re.MULTILINE)
    text = re.sub(r"\*\*\[\d{2}:\d{2}:\d{2}[.,]\d{3}\]\*\*\s*", "", text)

    lines = text.splitlines()
    cleaned_lines: list[str] = []
    paragraph: list[str] = []

    for line in lines:
        line = line.strip()
        if not line:
            if paragraph:
                cleaned_lines.append(" ".join(paragraph))
                paragraph = []
            continue
        paragraph.append(line)

    if paragraph:
        cleaned_lines.append(" ".join(paragraph))

    result_paragraphs: list[str] = []
    buffer: list[str] = []

    for chunk in cleaned_lines:
        buffer.append(chunk)
        if len(buffer) >= 5:
            result_paragraphs.append(" ".join(buffer))
            buffer = []

    if buffer:
        result_paragraphs.append(" ".join(buffer))

    return "\n\n".join(result_paragraphs) + "\n"
