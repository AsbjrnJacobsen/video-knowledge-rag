"""Configuration loader for Video Knowledge Extractor."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Mapping, Optional

import yaml

logger = logging.getLogger(__name__)

# Machine-specific settings (addresses, paths) come from environment variables or a
# git-ignored .env file, so config.yaml can stay free of them. See .env.example.
ENV_OVERRIDES = {
    "VKE_OUTPUT_DIR": "output_dir",
    "VKE_DATABASE_PATH": "database_path",
    "VKE_LLM_PROVIDER": "llm_provider",
    "VKE_OLLAMA_BASE_URL": "ollama_base_url",
    "VKE_OLLAMA_MODEL": "ollama_model",
    "VKE_LMSTUDIO_BASE_URL": "lmstudio_base_url",
    "VKE_LMSTUDIO_MODEL": "lmstudio_model",
    "VKE_EMBEDDING_BASE_URL": "embedding_base_url",
    "VKE_YT_DLP_COOKIES": "yt_dlp_cookies",
    "VKE_CHAT_LOG_DIR": "chat_log_dir",
}
HOST_ALIAS_PREFIX = "VKE_HOST_"
ENV_FILE = Path(__file__).resolve().parent.parent / ".env"


@dataclass
class Config:
    output_dir: str = "output"
    temp_dir: str = "temp_media"
    database_path: str = "data/knowledge_extractor.sqlite"
    # Folder for questions and answers from the web chat, in plain text. Blank = not saved.
    # Must be outside output_dir, which may be a network share.
    chat_log_dir: str = ""
    # Use this YAML file only, without .env and VKE_* variables. The demo sets it, so its
    # commands cannot reach the real notes and database.
    ignore_environment: bool = False

    max_cache_gb: float = 100.0
    min_free_disk_gb: float = 50.0
    max_videos_per_keyword: int = 25
    max_search_results: int = 100        # total cap across paginated searches
    search_page_size: int = 25           # results per yt-dlp call (YouTube caps ~20-25)
    max_video_duration_minutes: int = 90
    max_parallel_jobs: int = 1

    night_window_start: str = "00:00"
    night_window_end: str = "06:00"
    max_jobs_per_night: int = 20
    cooldown_seconds_between_jobs: int = 10
    stop_on_repeated_failures: int = 5
    max_attempts_per_job: int = 3
    # `process` and `process-nightly` requeue a job whose status has not changed for this long,
    # because its worker must have died. Must be longer than the slowest single step.
    stale_job_hours: float = 6.0

    prefer_manual_captions: bool = True
    save_auto_captions: bool = True
    run_whisper_if_only_auto_captions: bool = True
    download_audio_fallback: bool = True
    download_video_for_screenshots: bool = True

    screenshot_mode: str = "scene"
    screenshot_interval_seconds: int = 60
    max_screenshots_per_video: int = 40

    whisper_model: str = "small"
    # "faster_whisper" (CPU or CUDA) or "whispercpp" (whisper.cpp bindings)
    whisper_backend: str = "faster_whisper"
    whispercpp_model_path: str = "small"  # path to GGML .bin model or bare model name
    whisper_n_threads: int = 4
    whisper_n_gpu_layers: int = 0         # >0 requests GPU offload; only works if pywhispercpp was built with GPU support
    whisper_device: str = "cpu"           # faster_whisper only: "cpu" or "cuda"
    whisper_beam_size: int = 5            # faster_whisper only

    # Word-boundary substitutions applied after transcription cleanup.
    # Correct common ASR errors specific to your content domain.
    # Keys are wrong words, values are corrections (case-insensitive match, case-preserving replace).
    transcript_substitutions: dict = field(default_factory=dict)

    enable_llm_analysis: bool = True
    llm_provider: str = "ollama"          # "ollama" or "lmstudio"
    ollama_model: str = "llama3.1:8b"
    ollama_base_url: str = "http://localhost:11434"
    lmstudio_model: str = ""              # leave blank to use active LM Studio model
    lmstudio_base_url: str = "http://localhost:1234"
    # Max transcript chars sent to the LLM. Keep below your model's context window.
    # ~12 000 chars ≈ 3 000 tokens — safe for 4k context models (Mistral 7B, Llama 3).
    # Raise to 40 000+ for large-context models (Llama 3.1, Qwen 2.5 with 32k+).
    llm_max_transcript_chars: int = 12000
    llm_combined_max_tokens: int = 4096   # output budget for the combined four-section note call

    # Note-generation (generate_notes(): transcript -> summary/knowledge/key_points/
    # action_items) provider override — separate from llm_provider/ollama_model/
    # lmstudio_model above, which stay dedicated to Q&A (ask-notes/chat) so that
    # changing the note model cannot move a tuned Q&A setup. Leave blank to fall
    # back to the shared llm_provider/ollama_model/lmstudio_model/*_base_url keys.
    notegen_provider: str = ""       # "ollama" or "lmstudio"; blank = use llm_provider
    notegen_model: str = ""          # blank = use ollama_model/lmstudio_model per provider
    notegen_base_url: str = ""       # blank = use ollama_base_url/lmstudio_base_url per provider

    # Whisper transcription wall-clock timeout in seconds.
    # If a transcription exceeds this, the job continues without Whisper (warning added).
    # 600s = 10 min — handles any video up to ~60 min at "small" model speed.
    whisper_timeout_seconds: int = 600

    delete_temp_media_after_success: bool = True
    keep_failed_media: bool = False
    failed_media_retention_days: int = 2

    # Extra arguments appended to every yt-dlp download call (audio, video, captions).
    # Use for JS runtime flags, cookies, or other global yt-dlp options:
    #   yt_dlp_extra_args: ["--cookies", "path/to/cookies.txt"]
    #   yt_dlp_extra_args: ["--no-js-runtimes", "--js-runtimes", "node"]
    yt_dlp_extra_args: list = field(default_factory=list)

    # Simple cookie shortcuts (alternative to putting them in yt_dlp_extra_args).
    # Option A — cookies.txt file (most reliable on Windows):
    yt_dlp_cookies: str = ""              # path to a Netscape cookies.txt file
    yt_dlp_cookies_from_browser: str = "" # browser name; leave blank to disable

    embedding_model: str = "nomic-embed-text"
    embedding_base_url: str = "http://localhost:11434"  # always Ollama
    ask_notes_top_k: int = 5

    # Q&A (ask-notes/chat) generation + retrieval tunables — separate from the
    # note-generation knobs above so tuning one path doesn't silently move the other.
    # 0/0.0 means "unset — fall back to provider/Modelfile default" for the Ollama-only knobs.
    qa_context_max_chars: int = 12000     # context budget for retrieved notes+articles (was: shared with llm_max_transcript_chars)
    qa_temperature: float = 0.3
    qa_num_ctx: int = 0                   # Ollama only
    qa_top_p: float = 0.0                 # Ollama only
    qa_top_k: int = 0                     # Ollama only
    qa_repeat_penalty: float = 0.0        # Ollama only
    qa_fts_rank_offset: int = 80          # fusion score = 1/(offset+rank); smaller offset = more weight
    qa_vec_rank_offset: int = 40
    retrieval_granularity: str = "video"  # "video" (whole note files) or "chunk" (paragraph-level embeddings)
    qa_chunk_max_distance: float = 0.0    # chunk mode only; 0 = disabled. Chunk hits further away than this
                                          # are ignored so out-of-scope questions get no pseudo-relevant
                                          # transcript fragments. The unit is Euclidean (L2) distance,
                                          # sqlite-vec's default, not cosine distance. Ollama returns
                                          # unit-length vectors, so the ranking is the same as with
                                          # cosine, and 0.7 here equals a cosine distance of 0.245.
                                          # Calibrated on these L2 distances: in-domain best hits
                                          # <=0.58, out-of-scope >=0.76
    qa_chunk_content: str = "excerpt"     # chunk mode only: "excerpt" serves the best chunks as context;
                                          # "notes" uses chunk hits only to pick/rank videos and serves
                                          # curated summary/key_points (raw transcript excerpts measurably
                                          # increase fabrication on trap questions vs curated notes)
    qa_entity_overlap_filter: bool = False  # default off: did not raise the chat score on its own.
                                          # When true, a candidate video is
                                          # only admitted to context if at least qa_entity_overlap_min_words
                                          # question content-words (len>=4, not a stopword) literally appear
                                          # in its title/content — a deterministic lexical grounding check on
                                          # top of the embedding distance gate, for cases where embedding
                                          # similarity alone is confidently wrong.
    qa_entity_overlap_min_words: int = 1    # only used when qa_entity_overlap_filter is true. 1 = any single
                                          # shared word passes (too permissive when an off-topic question
                                          # shares one common word); 2 = requires 2 distinct shared words.
    qa_fts_only_fallback_drop: bool = False  # default off: did not raise the chat score on its own.
                                          # Chunk mode only: when true, drop
                                          # fusion candidates that never had a real chunk hit within
                                          # qa_chunk_max_distance (i.e. reached top_ids purely via FTS
                                          # keyword overlap) instead of letting them fall back to an
                                          # ungated full-notes read.

    # Additional yt-dlp sort modes to run per keyword: "relevance", "upload_date", "view_count"
    search_sort_modes: list = field(default_factory=lambda: ["relevance"])

    # Skip re-searching a (keyword, sort_mode) combo if it was run within this many days.
    # 0 = always search (default). Set to 7 to skip if searched within the last week.
    search_skip_recent_days: int = 0

    # Hard-reject terms: a search result whose title or description contains one of
    # these is never stored, and an already stored one gets grade 0.
    hard_reject_terms: list = field(default_factory=list)

    # Raw search_relevance dict — loaded by search_relevance.load_relevance_config()
    search_relevance: dict = field(default_factory=dict)

    # Category definitions list — loaded by categories.load_categories()
    categories: list = field(default_factory=list)

    # AI relevance classification config — loaded by ai_relevance module
    ai_relevance: dict = field(default_factory=dict)

    # Resolved at load time
    _base_dir: Path = field(default_factory=Path.cwd, repr=False)

    def resolve_path(self, relative: str) -> Path:
        """Resolve a config-relative path against the project base dir."""
        p = Path(relative)
        if p.is_absolute():
            return p
        return self._base_dir / p

    def hosts(self) -> dict[str, str]:
        """The host aliases, unless this config ignores the environment they come from."""
        return load_hosts({} if self.ignore_environment else None)

    @property
    def output_path(self) -> Path:
        return self.resolve_path(self.output_dir)

    @property
    def temp_path(self) -> Path:
        return self.resolve_path(self.temp_dir)

    @property
    def database_file(self) -> Path:
        return self.resolve_path(self.database_path)


def read_env(env_file: Optional[Path] = None) -> dict[str, str]:
    """KEY=VALUE pairs from .env, overlaid by the real environment (which wins)."""
    env_file = env_file or ENV_FILE
    values: dict[str, str] = {}
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, val = line.partition("=")
            values[key.strip().upper()] = val.strip().strip("\"'")
    values.update({k.upper(): v for k, v in os.environ.items()})
    return values


def load_hosts(env: Optional[Mapping[str, str]] = None) -> dict[str, str]:
    """Named Ollama hosts for `chat --host NAME`, from VKE_HOST_<NAME>=<url>.

    Only that prefix is read, so nothing else in .env (cookies path, other
    settings) ever shows up in the web UI's host picker.
    """
    env = read_env() if env is None else env
    return {
        key[len(HOST_ALIAS_PREFIX):]: url
        for key, url in env.items()
        if key.startswith(HOST_ALIAS_PREFIX) and url
    }


def load_config(
    config_path: Optional[str] = None,
    env: Optional[Mapping[str, str]] = None,
) -> Config:
    """Load config: defaults < YAML file < environment (.env or real variables).

    Pass env={} to ignore the environment, e.g. in the smoke test. Raises FileNotFoundError
    for a config_path that does not exist, instead of falling back to the real database.
    """
    if config_path:
        cfg_file = Path(config_path).resolve()
        if not cfg_file.is_file():
            raise FileNotFoundError(f"Config file not found: {cfg_file}")
    else:
        cfg_file = _find_config_file()

    cfg = Config()

    if cfg_file and cfg_file.exists():
        with open(cfg_file, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}

        known = {f.name for f in fields(Config) if not f.name.startswith("_")}
        for key, value in data.items():
            if key in known:
                setattr(cfg, key, value)
            else:
                # Warn instead of dropping it silently: a misspelled or undeclared key
                # otherwise looks active in the YAML while doing nothing.
                logger.warning("Ignoring unknown key %r in %s", key, cfg_file)

        cfg._base_dir = cfg_file.parent
    else:
        cfg._base_dir = Path.cwd()

    if cfg.ignore_environment:
        env = {}
    env = read_env() if env is None else env
    for env_key, field_name in ENV_OVERRIDES.items():
        if env.get(env_key):
            setattr(cfg, field_name, env[env_key])

    # Ensure required directories exist
    cfg.output_path.mkdir(parents=True, exist_ok=True)
    cfg.temp_path.mkdir(parents=True, exist_ok=True)
    cfg.database_file.parent.mkdir(parents=True, exist_ok=True)

    return cfg


def _find_config_file() -> Optional[Path]:
    """Search for config.yaml starting from cwd upward."""
    current = Path.cwd()
    for _ in range(5):
        candidate = current / "config.yaml"
        if candidate.exists():
            return candidate
        parent = current.parent
        if parent == current:
            break
        current = parent
    return None
