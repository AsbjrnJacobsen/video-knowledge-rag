"""
LLM integration for Video Knowledge Extractor.

Supports multiple local LLM providers:
  - ollama      : Ollama  (http://localhost:11434)
  - lmstudio    : LM Studio OpenAI-compatible API (http://localhost:1234)

Provider is selected via config.yaml:

  llm_provider: ollama          # or: lmstudio
  ollama_model: llama3.1:8b
  ollama_base_url: http://localhost:11434
  lmstudio_model: ""            # leave blank to use whatever is loaded
  lmstudio_base_url: http://localhost:1234
  llm_combined_max_tokens: 4096 # max output tokens for the combined 4-in-1 call

The app falls back gracefully if the active provider is unavailable.
"""

from __future__ import annotations

import json
import re
import urllib.request
import urllib.error
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Optional

from app.config import Config
from app.utils import annotate_celsius_conversions, annotate_fahrenheit_conversions, has_real_transcript, real_content_length
from app.logging_setup import get_logger

logger = get_logger(__name__)


class _ContextOverflowError(Exception):
    """Raised when the LLM provider returns HTTP 400 (prompt exceeds context window)."""


# ---------------------------------------------------------------------------
# Provider base class
# ---------------------------------------------------------------------------

class LLMProvider(ABC):
    """Abstract base for LLM provider backends."""

    @property
    @abstractmethod
    def name(self) -> str: ...

    @abstractmethod
    def is_available(self) -> bool: ...

    @abstractmethod
    def generate(
        self,
        prompt: str,
        max_tokens: int = 2048,
        system_prompt: Optional[str] = None,
        temperature: float = 0.3,
    ) -> Optional[str]: ...

    def chat_stream(
        self,
        messages: list[dict],
        system_prompt: Optional[str] = None,
        max_tokens: int = 512,
        temperature: float = 0.7,
        num_ctx: int = 0,
        top_p: float = 0.0,
        top_k: int = 0,
        repeat_penalty: float = 0.0,
    ):
        """Yield response tokens for a multi-turn chat. Default: single generate call."""
        prompt = "\n".join(
            f"{m['role'].upper()}: {m['content']}" for m in messages
        )
        result = self.generate(prompt, max_tokens=max_tokens, system_prompt=system_prompt)
        if result:
            yield result


# ---------------------------------------------------------------------------
# Ollama provider  (/api/generate)
# ---------------------------------------------------------------------------

class OllamaProvider(LLMProvider):
    """Ollama local LLM server (http://localhost:11434)."""

    def __init__(self, base_url: str, model: str) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model

    @property
    def name(self) -> str:
        return f"ollama ({self.model} @ {self.base_url})"

    def is_available(self) -> bool:
        try:
            req = urllib.request.urlopen(f"{self.base_url}/api/tags", timeout=3)
            return req.status == 200
        except Exception:
            return False

    def generate(
        self,
        prompt: str,
        max_tokens: int = 2048,
        system_prompt: Optional[str] = None,
        temperature: float = 0.3,
        timeout: int = 300,
        num_ctx: int = 0,
        top_p: float = 0.0,
        top_k: int = 0,
        repeat_penalty: float = 0.0,
    ) -> Optional[str]:
        options: dict = {
            "temperature": temperature,
            "num_predict": max_tokens,
        }
        if num_ctx:
            options["num_ctx"] = num_ctx
        if top_p:
            options["top_p"] = top_p
        if top_k:
            options["top_k"] = top_k
        if repeat_penalty:
            options["repeat_penalty"] = repeat_penalty
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": options,
        }
        if system_prompt:
            payload["system"] = system_prompt
        try:
            data = json.dumps(payload).encode("utf-8")
            req = urllib.request.Request(
                f"{self.base_url}/api/generate",
                data=data,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                response_data = json.loads(resp.read().decode("utf-8"))
            text = response_data.get("response", "").strip()
            if not text:
                logger.warning("Ollama returned empty response")
                return None
            return text
        except urllib.error.HTTPError as e:
            if e.code == 400:
                logger.error("Ollama HTTP 400 — prompt likely exceeds context window")
                raise _ContextOverflowError() from e
            logger.error("Ollama request failed: %s", e)
            return None
        except urllib.error.URLError as e:
            logger.error("Ollama request failed: %s", e)
            return None
        except _ContextOverflowError:
            raise
        except Exception as e:
            logger.error("Ollama unexpected error: %s", e)
            return None

    def chat_stream(
        self,
        messages: list[dict],
        system_prompt: Optional[str] = None,
        max_tokens: int = 512,
        temperature: float = 0.7,
        num_ctx: int = 0,
        top_p: float = 0.0,
        top_k: int = 0,
        repeat_penalty: float = 0.0,
    ):
        """Yield response tokens using Ollama /api/chat with streaming."""
        options: dict = {"temperature": temperature, "num_predict": max_tokens}
        if num_ctx:
            options["num_ctx"] = num_ctx
        if top_p:
            options["top_p"] = top_p
        if top_k:
            options["top_k"] = top_k
        if repeat_penalty:
            options["repeat_penalty"] = repeat_penalty
        # Unlike /api/generate, /api/chat has no "system" field. It ignores one without an error.
        system = [{"role": "system", "content": system_prompt}] if system_prompt else []
        payload: dict = {
            "model": self.model,
            "messages": system + messages,
            "stream": True,
            "options": options,
        }
        try:
            data = json.dumps(payload).encode("utf-8")
            req = urllib.request.Request(
                f"{self.base_url}/api/chat",
                data=data,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=300) as resp:
                for raw_line in resp:
                    line = raw_line.decode("utf-8").strip()
                    if not line:
                        continue
                    chunk = json.loads(line)
                    token = chunk.get("message", {}).get("content", "")
                    if token:
                        yield token
                    if chunk.get("done"):
                        break
        except Exception as e:
            logger.error("Ollama chat_stream error: %s", e)
            raise


# ---------------------------------------------------------------------------
# LM Studio provider  (/v1/chat/completions — OpenAI-compatible)
# ---------------------------------------------------------------------------

class LMStudioProvider(LLMProvider):
    """
    LM Studio local inference server.
    Uses the OpenAI-compatible /v1/chat/completions endpoint.
    Default port: 1234.

    If model is empty string or None, LM Studio uses whatever model
    is currently loaded in the UI.
    """

    def __init__(self, base_url: str, model: str = "") -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model or ""

    @property
    def name(self) -> str:
        model_label = self.model if self.model else "(active model)"
        return f"lmstudio ({model_label} @ {self.base_url})"

    def is_available(self) -> bool:
        try:
            req = urllib.request.urlopen(f"{self.base_url}/v1/models", timeout=3)
            return req.status == 200
        except Exception:
            return False

    def generate(
        self,
        prompt: str,
        max_tokens: int = 2048,
        system_prompt: Optional[str] = None,
        temperature: float = 0.3,
    ) -> Optional[str]:
        system_content = system_prompt or (
            "You are a knowledge extraction assistant. "
            "Follow the user's instructions precisely."
        )
        payload: dict = {
            "messages": [
                {"role": "system", "content": system_content},
                {"role": "user", "content": prompt},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
        }
        if self.model:
            payload["model"] = self.model

        try:
            data = json.dumps(payload).encode("utf-8")
            req = urllib.request.Request(
                f"{self.base_url}/v1/chat/completions",
                data=data,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=900) as resp:
                response_data = json.loads(resp.read().decode("utf-8"))

            choices = response_data.get("choices", [])
            if not choices:
                logger.warning("LM Studio returned no choices")
                return None

            text = choices[0].get("message", {}).get("content", "").strip()
            if not text:
                logger.warning("LM Studio returned empty content")
                return None

            return text

        except urllib.error.HTTPError as e:
            if e.code == 400:
                logger.error("LM Studio HTTP 400 — prompt likely exceeds context window")
                raise _ContextOverflowError() from e
            logger.error("LM Studio request failed: %s", e)
            return None
        except urllib.error.URLError as e:
            logger.error("LM Studio request failed: %s", e)
            return None
        except _ContextOverflowError:
            raise
        except Exception as e:
            logger.error("LM Studio unexpected error: %s", e)
            return None

    def chat_stream(
        self,
        messages: list[dict],
        system_prompt: Optional[str] = None,
        max_tokens: int = 512,
        temperature: float = 0.7,
    ):
        """Yield response tokens using LM Studio /v1/chat/completions SSE stream."""
        system_content = system_prompt or "You are a helpful assistant."
        all_messages = [{"role": "system", "content": system_content}] + list(messages)
        payload: dict = {
            "messages": all_messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True,
        }
        if self.model:
            payload["model"] = self.model
        try:
            data = json.dumps(payload).encode("utf-8")
            req = urllib.request.Request(
                f"{self.base_url}/v1/chat/completions",
                data=data,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=300) as resp:
                for raw_line in resp:
                    line = raw_line.decode("utf-8").strip()
                    if not line or line == "data: [DONE]":
                        continue
                    if line.startswith("data: "):
                        line = line[6:]
                    try:
                        chunk = json.loads(line)
                        token = chunk.get("choices", [{}])[0].get("delta", {}).get("content", "")
                        if token:
                            yield token
                    except json.JSONDecodeError:
                        continue
        except Exception as e:
            logger.error("LM Studio chat_stream error: %s", e)
            raise


# ---------------------------------------------------------------------------
# Provider factory
# ---------------------------------------------------------------------------

def get_provider(config: Config) -> Optional[LLMProvider]:
    """
    Return the configured LLM provider instance, or None if LLM is disabled.
    Reads config.llm_provider to decide which backend to instantiate.
    """
    if not config.enable_llm_analysis:
        return None

    provider_name = getattr(config, "llm_provider", "ollama").lower().strip()

    if provider_name == "lmstudio":
        return LMStudioProvider(
            base_url=getattr(config, "lmstudio_base_url", "http://localhost:1234"),
            model=getattr(config, "lmstudio_model", ""),
        )
    elif provider_name == "ollama":
        return OllamaProvider(
            base_url=getattr(config, "ollama_base_url", "http://localhost:11434"),
            model=getattr(config, "ollama_model", "llama3.1:8b"),
        )
    else:
        logger.warning("Unknown llm_provider %r — falling back to ollama", provider_name)
        return OllamaProvider(
            base_url=getattr(config, "ollama_base_url", "http://localhost:11434"),
            model=getattr(config, "ollama_model", "llama3.1:8b"),
        )


def get_notegen_provider(config: Config) -> Optional[LLMProvider]:
    """
    Return the LLM provider instance for note-generation (generate_notes()),
    honoring the notegen_provider/notegen_model/notegen_base_url overrides
    when set, and falling back to the shared llm_provider/ollama_model/
    lmstudio_model/*_base_url keys used by Q&A (ask-notes/chat) otherwise.
    Kept as a separate function (not a get_provider() parameter) so the two
    config paths can never accidentally cross.
    """
    if not config.enable_llm_analysis:
        return None

    provider_name = (getattr(config, "notegen_provider", "") or getattr(config, "llm_provider", "ollama")).lower().strip()

    if provider_name == "lmstudio":
        return LMStudioProvider(
            base_url=getattr(config, "notegen_base_url", "") or getattr(config, "lmstudio_base_url", "http://localhost:1234"),
            model=getattr(config, "notegen_model", "") or getattr(config, "lmstudio_model", ""),
        )
    elif provider_name == "ollama":
        return OllamaProvider(
            base_url=getattr(config, "notegen_base_url", "") or getattr(config, "ollama_base_url", "http://localhost:11434"),
            model=getattr(config, "notegen_model", "") or getattr(config, "ollama_model", "llama3.1:8b"),
        )
    else:
        logger.warning("Unknown notegen_provider %r — falling back to ollama", provider_name)
        return OllamaProvider(
            base_url=getattr(config, "ollama_base_url", "http://localhost:11434"),
            model=getattr(config, "ollama_model", "llama3.1:8b"),
        )


def qa_ollama_kwargs(provider: LLMProvider, config: Config) -> dict:
    """
    Build the num_ctx/top_p/top_k/repeat_penalty kwargs for a Q&A generate()
    call, from the qa_* config knobs — but only when the active provider is
    Ollama, since LMStudioProvider.generate() doesn't accept these params
    (passing them there would raise TypeError, which safe_generate() would
    swallow into a silent empty answer). Only includes keys whose config
    value is actually set (non-zero) — matches OllamaProvider.generate()'s
    own "0 means unset" convention.
    """
    if not isinstance(provider, OllamaProvider):
        return {}
    kwargs: dict = {}
    if config.qa_num_ctx:
        kwargs["num_ctx"] = config.qa_num_ctx
    if config.qa_top_p:
        kwargs["top_p"] = config.qa_top_p
    if config.qa_top_k:
        kwargs["top_k"] = config.qa_top_k
    if config.qa_repeat_penalty:
        kwargs["repeat_penalty"] = config.qa_repeat_penalty
    return kwargs


def safe_generate(provider: LLMProvider, prompt: str, **kwargs) -> Optional[str]:
    """
    Call provider.generate(), catching _ContextOverflowError (and any other
    exception) and returning None instead of propagating. Unlike
    generate_notes() (which retries with a halved transcript), Q&A call
    sites (ask-notes/eval-qa) don't have a natural "halve and retry" story —
    the context is already an assembled top-k selection, not one long
    transcript — so a clean "no answer" is the right degradation.
    """
    try:
        return provider.generate(prompt, **kwargs)
    except _ContextOverflowError:
        logger.warning("Context overflow in Q&A generate() — prompt too long for model")
        return None
    except Exception as e:
        logger.warning("Q&A generate() call failed: %s", e)
        return None


# ---------------------------------------------------------------------------
# Backward-compat shims used by processor.py
# ---------------------------------------------------------------------------

def is_llm_available(config: Config) -> bool:
    """Return True if the configured LLM provider is reachable."""
    provider = get_provider(config)
    if provider is None:
        return False
    return provider.is_available()


def is_notegen_available(config: Config) -> bool:
    """Return True if the provider that writes notes is reachable. It can be a different
    server from the one that answers questions, see get_notegen_provider()."""
    provider = get_notegen_provider(config)
    return provider is not None and provider.is_available()


def is_ollama_available(config: Config) -> bool:
    return is_llm_available(config)


# ---------------------------------------------------------------------------
# Main notes generation entry point
# ---------------------------------------------------------------------------

def generate_notes(
    video_id: str,
    title: str,
    channel: str,
    transcript_path: Path,
    output_dir: Path,
    config: Config,
    screenshot_paths: Optional[list[Path]] = None,
) -> dict[str, Optional[Path]]:
    """
    Generate structured notes using the configured LLM provider.

    Makes a single combined LLM call requesting all four note types
    (summary, knowledge, key_points, action_items) in one prompt.
    Skips individual note types that already exist on disk (partial resume).

    Returns dict of {note_type: path_or_None}.
    """
    result: dict[str, Optional[Path]] = {
        "summary": None,
        "knowledge": None,
        "key_points": None,
        "action_items": None,
    }

    if not config.enable_llm_analysis:
        logger.info("LLM analysis disabled in config")
        return result

    provider = get_notegen_provider(config)
    if provider is None:
        logger.info("No LLM provider configured")
        return result

    if not provider.is_available():
        logger.warning("LLM provider not available: %s", provider.name)
        return result

    logger.info("Using LLM provider: %s", provider.name)

    if not transcript_path.exists():
        logger.warning("Transcript not found for LLM: %s", transcript_path)
        return result

    transcript = transcript_path.read_text(encoding="utf-8", errors="replace")
    if len(transcript) < 100:
        logger.warning("Transcript too short for LLM analysis (%d chars)", len(transcript))
        return result
    if not has_real_transcript(transcript):
        # Longer than 100 chars but still no real speech once bracketed audio-event
        # tags ("[MUSIC PLAYING]") and Whisper's silence-hallucination fragments are
        # stripped out — calling the LLM here only produces a "no content" disclaimer
        # note, which is worse than no note at all for search/embedding quality.
        logger.warning(
            "Transcript has no real speech content for %s (%d chars, %d after stripping "
            "tags/hallucination noise) — skipping LLM analysis",
            video_id, len(transcript), real_content_length(transcript),
        )
        return result

    # Pre-compute F->C and C->F conversions rather than asking the model to do
    # the arithmetic — see annotate_fahrenheit_conversions()/
    # annotate_celsius_conversions() docstrings. Both skip the "[=...]" that the
    # other one adds, so applying both is safe.
    transcript = annotate_fahrenheit_conversions(transcript)
    transcript = annotate_celsius_conversions(transcript)

    max_chars = getattr(config, "llm_max_transcript_chars", 12000)
    if len(transcript) > max_chars:
        logger.info("Truncating transcript from %d to %d chars for LLM", len(transcript), max_chars)
        transcript = transcript[:max_chars] + "\n\n[... transcript truncated ...]"

    notes_dir = output_dir / "notes"
    notes_dir.mkdir(parents=True, exist_ok=True)

    # Per-note file map
    note_files: dict[str, Path] = {
        "summary":      notes_dir / "summary.md",
        "knowledge":    notes_dir / "knowledge.md",
        "key_points":   notes_dir / "key_points.md",
        "action_items": notes_dir / "action_items.md",
    }

    # Resume: detect which notes already exist
    for note_type, path in note_files.items():
        if path.exists() and path.stat().st_size > 50:
            result[note_type] = path

    missing = [k for k, v in result.items() if v is None]
    if not missing:
        logger.info("All LLM notes already exist for %s — skipping", video_id)
        return result

    logger.info("Generating missing notes for %s: %s", video_id, missing)

    ss_note = ""
    if screenshot_paths:
        ss_note = f"\n\nNote: {len(screenshot_paths)} screenshots were captured from this video."

    combined_max_tokens = getattr(config, "llm_combined_max_tokens", 4096)

    def _build_context(tr: str) -> str:
        return (
            f"Video title: {title}\n"
            f"Channel: {channel}\n"
            f"Video ID: {video_id}\n"
            f"{ss_note}\n\n"
            f"TRANSCRIPT:\n{tr}"
        )

    context = _build_context(transcript)
    prompt = _COMBINED_PROMPT.format(context=context)

    raw: Optional[str] = None
    context_overflowed = False

    for attempt in range(2):
        try:
            raw = provider.generate(
                prompt,
                max_tokens=combined_max_tokens,
                system_prompt=_SYSTEM_INSTRUCTIONS,
            )
            if raw:
                break
            # Empty response — retry once
            logger.warning("Empty LLM response for %s (attempt %d) — retrying", video_id, attempt + 1)
        except _ContextOverflowError:
            if context_overflowed:
                logger.error("Context overflow even after halving transcript — aborting notes for %s", video_id)
                return result
            context_overflowed = True
            halved = max_chars // 2
            logger.warning("Context overflow — retrying with transcript halved to %d chars", halved)
            short_tr = transcript[:halved] + "\n\n[... transcript truncated due to context limit ...]"
            context = _build_context(short_tr)
            prompt = _COMBINED_PROMPT.format(context=context)

    if not raw:
        logger.warning("No output from LLM for %s — notes not generated", video_id)
        return result

    # Parse the four sections from the combined response
    sections = _parse_combined_response(raw)
    if not sections:
        logger.warning(
            "Could not parse sections from LLM response for %s — saving raw output as summary",
            video_id,
        )
        sections = {"summary": raw}

    # A truncated or mis-parsed combined response can lose whichever section
    # was generated last, dropping it silently rather than retrying it. Retry just the missing
    # section(s) individually, once, before giving up on them.
    still_missing = [k for k in missing if not sections.get(k, "").strip()]
    if still_missing:
        logger.info(
            "Retrying %d section(s) individually for %s: %s",
            len(still_missing), video_id, still_missing,
        )
        retry_prompt = _build_retry_prompt(context, still_missing)
        try:
            retry_raw = provider.generate(
                retry_prompt,
                max_tokens=combined_max_tokens,
                system_prompt=_SYSTEM_INSTRUCTIONS,
            )
        except _ContextOverflowError:
            retry_raw = None
        if retry_raw:
            retry_sections = _parse_combined_response(retry_raw)
            for k in still_missing:
                if retry_sections.get(k, "").strip():
                    sections[k] = retry_sections[k]
                    logger.info("Recovered section %r for %s on retry", k, video_id)

    for note_type, path in note_files.items():
        if note_type not in missing:
            continue  # already existed, skip
        content = sections.get(note_type, "").strip()
        if content:
            path.write_text(content, encoding="utf-8")
            result[note_type] = path
            logger.info("Saved %s: %s (%d chars)", note_type, path, len(content))
        else:
            logger.warning("No content for section %r in combined LLM response", note_type)

    return result


def _parse_combined_response(text: str) -> dict[str, str]:
    """Split combined LLM response into individual note sections by ## header."""
    pattern = re.compile(
        r'^## ?(SUMMARY|KNOWLEDGE|KEY_POINTS|ACTION_ITEMS)\s*$',
        re.MULTILINE | re.IGNORECASE,
    )
    parts = pattern.split(text)
    result: dict[str, str] = {}
    # parts[0] = preamble; then alternating [header, content, header, content, ...]
    for i in range(1, len(parts) - 1, 2):
        key = parts[i].lower().strip()
        content = parts[i + 1].strip() if i + 1 < len(parts) else ""
        if content:
            result[key] = content
    return result


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

_SYSTEM_INSTRUCTIONS = """You are a knowledge extraction assistant specialising in feeder insect husbandry for reptile keepers.
Domain includes: dubia roaches (Blaptica dubia), mealworms, superworms, waxworms, hornworms, crickets,
locusts/grasshoppers, isopods, and related care topics (gut-loading, breeding colonies, housing, temperature,
humidity, substrate, lifespan, sexing, moulting).

Your job is to extract actual, useful knowledge from video transcripts.
Rules:
- Always write your response in English, regardless of the language of the transcript.
- Every temperature in the transcript — whether given in Fahrenheit or Celsius — has already been annotated with its correct equivalent in the OTHER unit right after it in [=X] brackets, e.g. "90°F [=32°C]" or "25°C [=77°F]" or a range like "20 to 25°C [=68-77°F]". Rewrite these as natural prose: "32°C (90°F)" or "20-25°C (68-77°F)". Do NOT compute your own conversion in either direction — do not do the arithmetic yourself, only ever use a Fahrenheit or Celsius value that either already appeared in the transcript or came from a [=...] bracket. NEVER write the literal characters "[=" or "]" in your output — that bracket syntax is a note to you, not text to reproduce. You may state a temperature in Celsius alone without adding the Fahrenheit equivalent (metric-primary per the units rule above) — but if you DO include a converted value, it must be the pre-computed one, never your own arithmetic (confirmed failure mode: a model wrongly reused one bound's converted value for both ends of a range, writing "77 to 77°F" instead of "68 to 77°F").
- Use metric units throughout (cm, g, L). If imperial units appear in the transcript, add the metric equivalent in parentheses.
- Do not invent or assume details not present in the transcript.
- Mark uncertainty clearly with [uncertain] when the transcript is unclear.
- NEVER fabricate timestamps. Only include a timestamp if it literally appears in the transcript text (e.g. the speaker says "at 3:45"). If no timestamps appear, omit that section.
- Extract actual knowledge, practical information, and insights — not just a generic summary.
- Be specific and concrete — include temperatures, ratios, durations, product names where mentioned.
- Preserve negations accurately: if the video says NOT to do something, record that as a warning or prohibition.
- Write in clear, well-structured markdown."""

# Per-section instruction blocks, duplicated verbatim from _COMBINED_PROMPT below so a
# missing section (truncation, mis-parse) can be retried on its own without touching the
# main combined prompt at all.
_SECTION_INSTRUCTIONS = {
    "summary": """## SUMMARY

Write a two-part summary of this video:

### Short Summary (2-3 sentences)
A brief overview of what this video covers and its main value.

### Detailed Summary (1-3 paragraphs)
A thorough summary covering the main topics, arguments, and conclusions.""",
    "knowledge": """## KNOWLEDGE

Extract structured knowledge from this video transcript. Include:

### Key Concepts
List the most important concepts, terms, or ideas explained in this video.

### Practical Takeaways
Concrete things a viewer could apply, implement, or do based on this video.

### Important Timestamps
Only include this section if timestamps actually appear in the transcript text. Do not invent timestamps.

### Possible Follow-up Questions
What questions does this video raise that a learner might want to investigate further?

### Confidence / Quality Notes
Note any parts of the transcript that seemed unclear, garbled, or incomplete.""",
    "key_points": """## KEY_POINTS

Extract the key points from this video as a numbered list.
Each point should be a single clear, actionable or factual statement.
Only include a timestamp if it literally appears in the transcript text — do not invent timestamps.
Aim for 5-15 key points.
Output ONLY the numbered list. Do not add an introductory sentence (e.g. "Here are the key
points:") or a closing remark (e.g. "Note: I've excluded...") — start directly with "1." and
end after the last point.""",
    "action_items": """## ACTION_ITEMS

Extract any action items, recommendations, steps, or things-to-try from this video.
Format as a checklist using markdown checkboxes: - [ ] Action item
Only include genuine recommendations or steps from the video content.
If there are no clear action items, write: "No specific action items identified in this video."
Output ONLY the checklist (or that one fallback line). Do not add an introductory sentence or a
closing remark — start directly with "- [ ]" and end after the last item.""",
}


def _build_retry_prompt(context: str, section_keys: list[str]) -> str:
    """
    Build a prompt asking for only `section_keys` -- used to retry sections
    the combined call left out (truncation, mis-parse) without redoing
    sections that already came through fine on the first call.
    """
    n = len(section_keys)
    header_word = "this EXACT header" if n == 1 else "these EXACT headers"
    count_word = "exactly one section" if n == 1 else f"exactly {n} sections"
    blocks = "\n\n".join(_SECTION_INSTRUCTIONS[k] for k in section_keys)
    return (
        f"{context}\n\n---\n\n"
        f"For this video, write {count_word} using {header_word} "
        f"(each on its own line starting with ##):\n\n{blocks}\n"
    )


_COMBINED_PROMPT = """{context}

---

For this video, write exactly four sections using these EXACT headers (each on its own line starting with ##):

## SUMMARY

Write a two-part summary of this video:

### Short Summary (2-3 sentences)
A brief overview of what this video covers and its main value.

### Detailed Summary (1-3 paragraphs)
A thorough summary covering the main topics, arguments, and conclusions.

## KNOWLEDGE

Extract structured knowledge from this video transcript. Include:

### Key Concepts
List the most important concepts, terms, or ideas explained in this video.

### Practical Takeaways
Concrete things a viewer could apply, implement, or do based on this video.

### Important Timestamps
Only include this section if timestamps actually appear in the transcript text. Do not invent timestamps.

### Possible Follow-up Questions
What questions does this video raise that a learner might want to investigate further?

### Confidence / Quality Notes
Note any parts of the transcript that seemed unclear, garbled, or incomplete.

## KEY_POINTS

Extract the key points from this video as a numbered list.
Each point should be a single clear, actionable or factual statement.
Only include a timestamp if it literally appears in the transcript text — do not invent timestamps.
Aim for 5-15 key points.
Output ONLY the numbered list. Do not add an introductory sentence (e.g. "Here are the key
points:") or a closing remark (e.g. "Note: I've excluded...") — start directly with "1." and
end after the last point.

## ACTION_ITEMS

Extract any action items, recommendations, steps, or things-to-try from this video.
Format as a checklist using markdown checkboxes: - [ ] Action item
Only include genuine recommendations or steps from the video content.
If there are no clear action items, write: "No specific action items identified in this video."
Output ONLY the checklist (or that one fallback line). Do not add an introductory sentence or a
closing remark — start directly with "- [ ]" and end after the last item.
"""
