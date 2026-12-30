"""Main processing pipeline for Video Knowledge Extractor."""

from __future__ import annotations

import sqlite3
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from app.captions import CaptionInfo, inspect_captions, download_captions, captions_to_transcript
from app.config import Config
from app.db import transaction
from app.discovery import register_local_video
from app.indexer import index_video
from app.llm import generate_notes, is_notegen_available
from app.logging_setup import get_logger
from app.media import download_audio, download_video, delete_temp_media
from app.notes import (
    write_metadata,
    write_processing_report,
    compute_confidence_score,
    determine_done_status,
)
from app.queue_manager import (
    claim_next_job,
    mark_job_started,
    update_job_status,
    update_job_strategy,
    record_artifact,
    enqueue_specific_video,
)
from app.screenshots import extract_screenshots
from app.strategy import classify_video_type, select_strategy, ProcessingStrategy
from app.transcription import transcribe_audio, generate_clean_transcript, check_whisper_backend
import concurrent.futures
from app.utils import has_real_transcript, utc_now, check_ffmpeg, check_faster_whisper, global_index_filename

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Pipeline context — shared state accumulated across steps
# ---------------------------------------------------------------------------

@dataclass
class _Ctx:
    conn: sqlite3.Connection
    config: Config
    fts5_available: bool
    vec_available: bool
    job_id: int
    video_id: str
    started_at: str
    warnings: list = field(default_factory=list)
    succeeded: bool = False

    # Populated by _step_load_metadata
    title: str = ""
    channel: str = ""
    url: str = ""
    duration_seconds: Optional[int] = None
    description: str = ""
    source_type: str = "youtube"
    published_at: Optional[str] = None
    category: Optional[str] = None

    # Populated by subsequent steps
    output_dir: Optional[Path] = None
    video_type: Optional[object] = None
    caption_info: Optional[CaptionInfo] = None
    strategy_decision: Optional[object] = None
    caption_paths: dict = field(default_factory=dict)
    transcript_paths: dict = field(default_factory=dict)
    whisper_path: Optional[Path] = None
    whisper_used: bool = False
    clean_transcript_path: Optional[Path] = None
    has_transcript: bool = False
    screenshot_paths: list = field(default_factory=list)
    llm_used: bool = False
    confidence: float = 0.0
    final_status: str = ""
    temp_deleted: bool = False


# ---------------------------------------------------------------------------
# Batch processor
# ---------------------------------------------------------------------------

def run_processor(
    conn: sqlite3.Connection,
    config: Config,
    fts5_available: bool = True,
    limit: int = 1,
    specific_video_id: Optional[str] = None,
    workers: int = 1,
    vec_available: bool = False,
) -> None:
    """Process up to `limit` queued jobs. Use workers > 1 for parallel processing."""
    if workers > 1 and not specific_video_id:
        run_processor_parallel(config, fts5_available, limit, workers)
        return

    processed = 0
    failed = 0

    for _ in range(limit):
        if specific_video_id:
            raw_job = _get_job_by_video_id(conn, specific_video_id)
            if not raw_job:
                logger.info("No QUEUED/DISCOVERED job found for video_id=%s", specific_video_id)
                break
            if not mark_job_started(conn, raw_job["id"]):
                logger.info("Another worker already has video_id=%s", specific_video_id)
                break
            job = raw_job
        else:
            job = claim_next_job(conn)
            if not job:
                logger.info("No more QUEUED jobs to process.")
                break

        video_id = job["video_id"]
        logger.info("Processing job for video_id=%s", video_id)

        success = _process_one_job(conn, config, fts5_available, job, vec_available)
        if success:
            processed += 1
        else:
            failed += 1

        if specific_video_id:
            break

    logger.info("Processing complete: %d succeeded, %d failed", processed, failed)


def _get_job_by_video_id(conn: sqlite3.Connection, video_id: str):
    return conn.execute(
        """
        SELECT j.id, j.video_id, j.attempts, v.title, v.duration_seconds,
               v.source_type, v.url
        FROM jobs j
        JOIN videos v ON j.video_id = v.video_id
        WHERE j.video_id = ? AND j.status IN ('QUEUED', 'DISCOVERED')
        LIMIT 1
        """,
        (video_id,),
    ).fetchone()


# ---------------------------------------------------------------------------
# Parallel processor
# ---------------------------------------------------------------------------

def run_processor_parallel(
    config: Config,
    fts5_available: bool,
    limit: int,
    workers: int,
) -> None:
    """
    Process up to `limit` jobs using `workers` threads.
    Each thread gets its own SQLite connection (WAL mode is safe for this).
    claim_next_job is atomic, so there are no race conditions between workers.
    """
    from app.db import init_db

    total_lock = threading.Lock()
    total_started = [0]  # counts jobs in flight too, so `limit` holds with several workers
    total_processed = [0]
    total_failed = [0]
    stop_event = threading.Event()

    def worker_fn(worker_id: int) -> None:
        try:
            wconn, _ = init_db(config.database_file)
        except Exception as e:
            logger.error("Worker %d: could not open DB: %s", worker_id, e)
            return

        logger.info("Worker %d started", worker_id)
        try:
            while not stop_event.is_set():
                with total_lock:
                    if total_started[0] >= limit:
                        return
                    total_started[0] += 1

                job = claim_next_job(wconn)
                if not job:
                    stop_event.set()
                    return

                print(f"\n[Worker {worker_id}] Processing: {job['video_id']}", flush=True)
                success = _process_one_job(wconn, config, fts5_available, job)

                with total_lock:
                    if success:
                        total_processed[0] += 1
                    else:
                        total_failed[0] += 1
        finally:
            try:
                wconn.close()
            except Exception:
                pass
            logger.info("Worker %d finished", worker_id)

    threads = [
        threading.Thread(target=worker_fn, args=(i + 1,), daemon=True)
        for i in range(workers)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    logger.info(
        "Parallel processing complete: %d succeeded, %d failed",
        total_processed[0], total_failed[0],
    )


# ---------------------------------------------------------------------------
# Single job processor
# ---------------------------------------------------------------------------

def _process_one_job(
    conn: sqlite3.Connection,
    config: Config,
    fts5_available: bool,
    job: sqlite3.Row,
    vec_available: bool = False,
) -> bool:
    """Process one job. Caller is responsible for marking the job started."""
    job_id = job["id"]
    video_id = job["video_id"]
    started_at = utc_now()
    warnings: list[str] = []

    try:
        return _pipeline(conn, config, fts5_available, job_id, video_id, started_at, warnings, vec_available)
    except Exception as e:
        logger.exception("Unhandled error processing %s: %s", video_id, e)
        update_job_status(conn, job_id, "FAILED", str(e))
        _cleanup_temp(video_id, config, success=False)
        return False


# ---------------------------------------------------------------------------
# Pipeline orchestrator
# ---------------------------------------------------------------------------

def _pipeline(
    conn: sqlite3.Connection,
    config: Config,
    fts5_available: bool,
    job_id: int,
    video_id: str,
    started_at: str,
    warnings: list[str],
    vec_available: bool = False,
) -> bool:
    ctx = _Ctx(
        conn=conn,
        config=config,
        fts5_available=fts5_available,
        vec_available=vec_available,
        job_id=job_id,
        video_id=video_id,
        started_at=started_at,
        warnings=warnings,
    )

    steps = [
        ("Loading metadata",          _step_load_metadata),
        ("Setting up output folder",  _step_create_output_dir),
        ("Saving metadata",           _step_save_metadata),
        ("Inspecting captions",       _step_inspect_captions),
        ("Selecting strategy",        _step_select_strategy),
        ("Downloading captions",      _step_download_captions),
        ("Transcribing audio",        _step_transcribe_audio),
        ("Building clean transcript", _step_clean_transcript),
        ("Extracting screenshots",    _step_screenshots),
        ("Generating LLM notes",      _step_llm_notes),
        ("Indexing content",          _step_index),
        ("Finalizing",                _step_finalize),
    ]
    n = len(steps)

    for i, (label, fn) in enumerate(steps, 1):
        print(f"  [{i}/{n}] {label}...", flush=True)
        if not fn(ctx):
            return ctx.succeeded

    return ctx.succeeded


# ---------------------------------------------------------------------------
# Step functions
# ---------------------------------------------------------------------------

def _step_load_metadata(ctx: _Ctx) -> bool:
    update_job_status(ctx.conn, ctx.job_id, "ANALYZING_METADATA")
    video = ctx.conn.execute(
        "SELECT * FROM videos WHERE video_id = ?", (ctx.video_id,)
    ).fetchone()
    if not video:
        update_job_status(ctx.conn, ctx.job_id, "FAILED", "Video record not found in DB")
        return False

    ctx.title = video["title"] or ctx.video_id
    ctx.channel = video["channel"] or "unknown"
    ctx.url = video["url"] or f"https://www.youtube.com/watch?v={ctx.video_id}"
    ctx.duration_seconds = video["duration_seconds"]
    ctx.description = video["description"] or ""
    ctx.source_type = video["source_type"] or "youtube"
    ctx.published_at = video["published_at"]
    keys = video.keys()
    ctx.category = video["category"] if "category" in keys else None
    return True


def _step_create_output_dir(ctx: _Ctx) -> bool:
    from app.categories import category_output_dir
    # The folder from an earlier run wins, so a new title or category does not hide what is already made.
    row = ctx.conn.execute("SELECT output_folder FROM videos WHERE video_id = ?", (ctx.video_id,)).fetchone()
    earlier = ctx.config.resolve_path(row["output_folder"]) if row and row["output_folder"] else None
    ctx.output_dir = earlier if earlier and earlier.is_dir() else category_output_dir(
        ctx.config.output_path, ctx.category, ctx.video_id, ctx.title
    )
    ctx.output_dir.mkdir(parents=True, exist_ok=True)
    with transaction(ctx.conn):
        ctx.conn.execute(
            "UPDATE videos SET output_folder = ?, updated_at = ? WHERE video_id = ?",
            (str(ctx.output_dir), utc_now(), ctx.video_id),
        )
    # Restore any work that was done in a previous (interrupted) run
    _restore_existing_outputs(ctx)
    return True


def _step_save_metadata(ctx: _Ctx) -> bool:
    ctx.video_type = classify_video_type(ctx.title, ctx.description)
    with transaction(ctx.conn):
        ctx.conn.execute(
            "UPDATE videos SET video_type = ?, updated_at = ? WHERE video_id = ?",
            (ctx.video_type.value, utc_now(), ctx.video_id),
        )
    metadata_path = write_metadata(
        output_dir=ctx.output_dir,
        video_id=ctx.video_id,
        title=ctx.title,
        channel=ctx.channel,
        url=ctx.url,
        duration_seconds=ctx.duration_seconds,
        published_at=ctx.published_at,
        description=ctx.description,
        video_type=ctx.video_type.value,
        source_type=ctx.source_type,
    )
    record_artifact(ctx.conn, ctx.video_id, "metadata", str(metadata_path))
    return True


def _step_inspect_captions(ctx: _Ctx) -> bool:
    update_job_status(ctx.conn, ctx.job_id, "INSPECTING_CAPTIONS")
    if ctx.source_type == "local":
        ctx.caption_info = CaptionInfo()
    else:
        ctx.caption_info = inspect_captions(ctx.url, prefer_manual=ctx.config.prefer_manual_captions, config=ctx.config)
    return True


def _step_select_strategy(ctx: _Ctx) -> bool:
    update_job_status(ctx.conn, ctx.job_id, "STRATEGY_SELECTED")
    ctx.strategy_decision = select_strategy(
        duration_seconds=ctx.duration_seconds,
        caption_info=ctx.caption_info,
        video_type=ctx.video_type,
        config=ctx.config,
    )
    update_job_strategy(ctx.conn, ctx.job_id, ctx.strategy_decision.strategy.value)

    if ctx.strategy_decision.should_skip:
        reason = ctx.strategy_decision.skip_reason or "Skipped"
        logger.info("Skipping %s: %s", ctx.video_id, reason)
        _write_minimal_report(
            ctx.output_dir, ctx.video_id, ctx.title, ctx.url,
            ctx.strategy_decision.strategy.value, ctx.caption_info,
            ctx.started_at, [reason],
        )
        update_job_status(ctx.conn, ctx.job_id, "SKIPPED", reason)
        ctx.succeeded = True
        return False

    logger.info(
        "Strategy: %s | Screenshots: %s",
        ctx.strategy_decision.strategy.value,
        ctx.strategy_decision.use_screenshots,
    )
    return True


def _step_download_captions(ctx: _Ctx) -> bool:
    # Resume: skip the download if captions are on disk from a previous run
    if ctx.caption_paths:
        logger.info("Captions already on disk — resuming past the download")
    elif ctx.caption_info.has_any and ctx.source_type != "local":
        update_job_status(ctx.conn, ctx.job_id, "DOWNLOADING_CAPTIONS")
        ctx.caption_paths = download_captions(
            url=ctx.url,
            output_dir=ctx.output_dir,
            caption_info=ctx.caption_info,
            prefer_manual=ctx.config.prefer_manual_captions,
            save_auto=ctx.config.save_auto_captions,
            config=ctx.config,
        )

    # The previous run may have stopped before converting, so do that for restored files too
    for cap_type, cap_path in ctx.caption_paths.items():
        record_artifact(ctx.conn, ctx.video_id, f"captions_{cap_type}", str(cap_path))
        if cap_type in ctx.transcript_paths:
            continue
        md_path = captions_to_transcript(cap_path, ctx.output_dir, cap_type)
        if md_path:
            ctx.transcript_paths[cap_type] = md_path
            record_artifact(ctx.conn, ctx.video_id, f"transcript_{cap_type}", str(md_path))
    return True


def _transcribe_with_timeout(audio_path: Path, output_dir: Path, config) -> Optional[Path]:
    """Run transcribe_audio in a thread with a wall-clock timeout.

    Returns the transcript path on success, None on timeout or failure.
    The background thread is released without blocking so a hung whisper.cpp
    call does not stall the rest of the pipeline. It is not stopped: Python cannot
    end a thread, so it runs on, and the process waits for it before it exits.
    """
    timeout_s = getattr(config, "whisper_timeout_seconds", 600)
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    future = executor.submit(transcribe_audio, audio_path, output_dir, config)
    try:
        return future.result(timeout=timeout_s)
    except concurrent.futures.TimeoutError:
        logger.error(
            "Whisper transcription timed out after %ds for %s — skipping",
            timeout_s, audio_path.name,
        )
        return None
    except Exception as e:
        logger.error("Whisper transcription error: %s", e)
        return None
    finally:
        executor.shutdown(wait=False)


def _step_transcribe_audio(ctx: _Ctx) -> bool:
    # Resume: skip if whisper transcript already exists
    if ctx.whisper_path and ctx.whisper_path.exists():
        logger.info("Whisper transcript exists — resuming past transcription step")
        return True

    whisper_ok = check_whisper_backend(ctx.config)
    # The strategy only knows which captions YouTube lists. If none could be downloaded
    # and read, the audio is needed all the same.
    has_transcript = ctx.clean_transcript_path is not None or any(
        path.exists() and path.stat().st_size > 100 for path in ctx.transcript_paths.values()
    )
    wants_audio = not has_transcript or ctx.strategy_decision.strategy in (
        ProcessingStrategy.AUDIO_FIRST,
        ProcessingStrategy.AUTO_CAPTIONS_PLUS_WHISPER,
    )
    needs_audio = wants_audio and ctx.config.download_audio_fallback and whisper_ok

    if not needs_audio:
        if wants_audio and not whisper_ok:
            backend = getattr(ctx.config, "whisper_backend", "faster_whisper")
            ctx.warnings.append(
                f"Whisper backend '{backend}' not available — transcription skipped"
            )
        return True

    if ctx.source_type != "local":
        update_job_status(ctx.conn, ctx.job_id, "DOWNLOADING_AUDIO")
        audio_path = download_audio(ctx.url, ctx.video_id, ctx.config)
        if audio_path:
            update_job_status(ctx.conn, ctx.job_id, "TRANSCRIBING")
            ctx.whisper_path = _transcribe_with_timeout(audio_path, ctx.output_dir, ctx.config)
            if ctx.whisper_path:
                ctx.whisper_used = True
                record_artifact(ctx.conn, ctx.video_id, "transcript_whisper", str(ctx.whisper_path))
            else:
                ctx.warnings.append("Whisper transcription failed or timed out")
        else:
            ctx.warnings.append("Audio download failed")
            if ctx.strategy_decision.strategy == ProcessingStrategy.AUDIO_FIRST:
                ctx.warnings.append("No captions and no audio — cannot produce transcript")
    else:
        local_file = Path(ctx.url) if ctx.url else None
        if local_file and local_file.exists():
            update_job_status(ctx.conn, ctx.job_id, "TRANSCRIBING")
            ctx.whisper_path = _transcribe_with_timeout(local_file, ctx.output_dir, ctx.config)
            if ctx.whisper_path:
                ctx.whisper_used = True
                record_artifact(ctx.conn, ctx.video_id, "transcript_whisper", str(ctx.whisper_path))

    return True


def _step_clean_transcript(ctx: _Ctx) -> bool:
    # Resume: skip if clean transcript already exists
    if ctx.clean_transcript_path and ctx.clean_transcript_path.exists():
        logger.info("Clean transcript exists — resuming past this step")
        ctx.has_transcript = True
        return True

    substitutions = getattr(ctx.config, "transcript_substitutions", {}) or {}

    ctx.clean_transcript_path = generate_clean_transcript(
        output_dir=ctx.output_dir,
        caption_paths=ctx.caption_paths,
        whisper_path=ctx.whisper_path,
        substitutions=substitutions,
    )
    if ctx.clean_transcript_path:
        record_artifact(ctx.conn, ctx.video_id, "transcript_clean", str(ctx.clean_transcript_path))

    ctx.has_transcript = (
        bool(ctx.transcript_paths)
        or ctx.whisper_used
        or bool(ctx.clean_transcript_path)
    )
    if not ctx.has_transcript and ctx.strategy_decision.strategy != ProcessingStrategy.SKIP_NO_CONTENT:
        ctx.warnings.append("No transcript or captions could be produced")
    return True


def _step_screenshots(ctx: _Ctx) -> bool:
    if not ctx.strategy_decision.use_screenshots:
        return True

    # Resume: skip if screenshots already extracted
    if ctx.screenshot_paths:
        logger.info("Screenshots already on disk — resuming past this step")
        return True

    if not check_ffmpeg():
        ctx.warnings.append("ffmpeg not available — screenshots skipped")
        return True

    if ctx.source_type != "local":
        update_job_status(ctx.conn, ctx.job_id, "DOWNLOADING_VIDEO")
        video_file = download_video(ctx.url, ctx.video_id, ctx.config)
        if video_file:
            update_job_status(ctx.conn, ctx.job_id, "SCREENSHOTTING")
            ctx.screenshot_paths = extract_screenshots(video_file, ctx.output_dir, ctx.config)
            for ss in ctx.screenshot_paths:
                record_artifact(ctx.conn, ctx.video_id, "screenshot", str(ss))
        else:
            ctx.warnings.append("Video download for screenshots failed")
    else:
        local_file = Path(ctx.url) if ctx.url else None
        if local_file and local_file.exists():
            update_job_status(ctx.conn, ctx.job_id, "SCREENSHOTTING")
            ctx.screenshot_paths = extract_screenshots(local_file, ctx.output_dir, ctx.config)
            for ss in ctx.screenshot_paths:
                record_artifact(ctx.conn, ctx.video_id, "screenshot", str(ss))

    return True


def _step_llm_notes(ctx: _Ctx) -> bool:
    # Resume: skip if LLM notes already generated
    if ctx.llm_used:
        logger.info("LLM notes already exist — resuming past this step")
        return True

    update_job_status(ctx.conn, ctx.job_id, "ANALYZING_WITH_LLM")
    if not ctx.config.enable_llm_analysis:
        return True

    source_transcript = ctx.clean_transcript_path
    if not source_transcript:
        for tp in list(ctx.transcript_paths.values()) + (
            [ctx.whisper_path] if ctx.whisper_path else []
        ):
            if tp and tp.exists():
                source_transcript = tp
                break

    if source_transcript:
        if is_notegen_available(ctx.config):
            llm_results = generate_notes(
                video_id=ctx.video_id,
                title=ctx.title,
                channel=ctx.channel,
                transcript_path=source_transcript,
                output_dir=ctx.output_dir,
                config=ctx.config,
                screenshot_paths=ctx.screenshot_paths,
            )
            ctx.llm_used = any(p is not None for p in llm_results.values())
            for note_type, note_path in llm_results.items():
                if note_path:
                    record_artifact(ctx.conn, ctx.video_id, f"notes_{note_type}", str(note_path))
            if not ctx.llm_used and has_real_transcript(source_transcript.read_text(encoding="utf-8", errors="replace")):
                ctx.warnings.append("The model returned no notes")
        else:
            ctx.warnings.append("LLM provider not available — notes skipped")
    else:
        ctx.warnings.append("No transcript available for LLM analysis")

    return True


def _step_index(ctx: _Ctx) -> bool:
    update_job_status(ctx.conn, ctx.job_id, "INDEXING")
    if ctx.has_transcript or ctx.llm_used:
        try:
            index_video(
                conn=ctx.conn,
                fts5_available=ctx.fts5_available,
                video_id=ctx.video_id,
                title=ctx.title,
                channel=ctx.channel,
                output_dir=ctx.output_dir,
                global_index_path=ctx.config.output_path / global_index_filename(),
                vec_available=ctx.vec_available,
                embedding_model=ctx.config.embedding_model,
                embedding_base_url=ctx.config.embedding_base_url,
                retrieval_granularity=getattr(ctx.config, "retrieval_granularity", "video"),
            )
        except Exception as e:
            logger.warning("Indexing failed for %s: %s", ctx.video_id, e)
            ctx.warnings.append(f"Indexing failed: {e}")
    return True


def _step_finalize(ctx: _Ctx) -> bool:
    """Compute confidence, delete temp media, write report, update job status."""
    transcript_length = 0
    if ctx.clean_transcript_path and ctx.clean_transcript_path.exists():
        transcript_length = len(
            ctx.clean_transcript_path.read_text(encoding="utf-8", errors="replace")
        )
    ctx.confidence = compute_confidence_score(
        has_manual_captions=bool(ctx.caption_paths.get("manual")),
        has_auto_captions=bool(ctx.caption_paths.get("auto")),
        has_whisper=ctx.whisper_used,
        has_llm_notes=ctx.llm_used,
        has_screenshots=bool(ctx.screenshot_paths),
        transcript_length=transcript_length,
    )
    with transaction(ctx.conn):
        ctx.conn.execute(
            """
            UPDATE videos
            SET processing_confidence = ?,
                transcript_quality_score = ?,
                processed_at = ?,
                updated_at = ?
            WHERE video_id = ?
            """,
            (ctx.confidence, ctx.confidence, utc_now(), utc_now(), ctx.video_id),
        )

    ctx.final_status = determine_done_status(
        confidence_score=ctx.confidence,
        has_transcript=ctx.has_transcript,
        has_llm=ctx.llm_used,
        has_screenshots_required=(
            ctx.strategy_decision.use_screenshots and ctx.source_type != "local"
        ),
        has_screenshots=bool(ctx.screenshot_paths),
        warnings=ctx.warnings,
    )
    ctx.succeeded = ctx.final_status != "FAILED"

    if ctx.succeeded and ctx.config.delete_temp_media_after_success:
        ctx.temp_deleted = bool(delete_temp_media(ctx.video_id, ctx.config))
    elif not ctx.succeeded and not ctx.config.keep_failed_media:
        delete_temp_media(ctx.video_id, ctx.config)

    report_path = write_processing_report(
        output_dir=ctx.output_dir,
        video_id=ctx.video_id,
        title=ctx.title,
        url=ctx.url,
        strategy=ctx.strategy_decision.strategy.value,
        caption_info_dict={
            "has_any": ctx.caption_info.has_any,
            "has_manual": ctx.caption_info.has_manual,
            "has_auto": ctx.caption_info.has_auto,
        },
        whisper_used=ctx.whisper_used,
        screenshot_paths=ctx.screenshot_paths,
        llm_used=ctx.llm_used,
        temp_media_deleted=ctx.temp_deleted,
        errors_or_warnings=ctx.warnings,
        confidence_score=ctx.confidence,
        started_at=ctx.started_at,
        finished_at=utc_now(),
    )
    record_artifact(ctx.conn, ctx.video_id, "processing_report", str(report_path))

    error_summary = "; ".join(ctx.warnings) if ctx.warnings else None
    update_job_status(ctx.conn, ctx.job_id, ctx.final_status, error_summary)
    with transaction(ctx.conn):
        ctx.conn.execute(
            "UPDATE videos SET status = ?, updated_at = ? WHERE video_id = ?",
            (ctx.final_status, utc_now(), ctx.video_id),
        )

    logger.info(
        "Job %s finished: status=%s confidence=%.2f warnings=%d",
        ctx.video_id, ctx.final_status, ctx.confidence, len(ctx.warnings),
    )
    return True


# ---------------------------------------------------------------------------
# Resume from disk
# ---------------------------------------------------------------------------

def _restore_existing_outputs(ctx: _Ctx) -> None:
    """
    Pre-populate ctx from files already on disk.
    Called after output_dir is created, before expensive network/compute steps.
    Enables safe retry: re-running a previously interrupted job resumes from
    where it left off rather than re-downloading captions or re-transcribing.
    """
    if not ctx.output_dir or not ctx.output_dir.exists():
        return

    restored: list[str] = []

    # Captions
    cap_dir = ctx.output_dir / "captions"
    if cap_dir.exists():
        for vtt in sorted(cap_dir.glob("*.vtt")):
            if "manual" in vtt.name and "manual" not in ctx.caption_paths:
                ctx.caption_paths["manual"] = vtt
                restored.append(f"caption/manual")
            elif "auto" in vtt.name and "auto" not in ctx.caption_paths:
                ctx.caption_paths["auto"] = vtt
                restored.append(f"caption/auto")

    # YouTube transcript markdown files
    tr_dir = ctx.output_dir / "transcripts"
    if tr_dir.exists():
        for cap_type in ("manual", "auto"):
            tr_md = tr_dir / f"transcript_youtube_{cap_type}.md"
            if tr_md.exists() and tr_md.stat().st_size > 50 and cap_type not in ctx.transcript_paths:
                ctx.transcript_paths[cap_type] = tr_md
                restored.append(f"transcript/{cap_type}")

        whisper_tr = tr_dir / "transcript_whisper.md"
        if whisper_tr.exists() and whisper_tr.stat().st_size > 50 and not ctx.whisper_path:
            ctx.whisper_path = whisper_tr
            ctx.whisper_used = True
            restored.append("transcript/whisper")

        clean_tr = tr_dir / "transcript_clean.md"
        if clean_tr.exists() and clean_tr.stat().st_size > 50 and not ctx.clean_transcript_path:
            ctx.clean_transcript_path = clean_tr
            restored.append("transcript/clean")

    ctx.has_transcript = (
        bool(ctx.transcript_paths) or ctx.whisper_used or bool(ctx.clean_transcript_path)
    )

    # Screenshots
    ss_dir = ctx.output_dir / "screenshots"
    if ss_dir.exists() and not ctx.screenshot_paths:
        found = sorted(ss_dir.glob("*.jpg")) + sorted(ss_dir.glob("*.png"))
        if found:
            ctx.screenshot_paths = found
            restored.append(f"screenshots/{len(found)}")

    # LLM notes — only skip if ALL 4 files exist; otherwise let generate_notes handle partial resume
    notes_dir = ctx.output_dir / "notes"
    if notes_dir.exists() and not ctx.llm_used:
        _note_files = ["summary.md", "knowledge.md", "key_points.md", "action_items.md"]
        if all((notes_dir / f).exists() for f in _note_files):
            ctx.llm_used = True
            restored.append("llm_notes")

    if restored:
        logger.info(
            "Restored prior progress for %s: %s",
            ctx.video_id, ", ".join(restored),
        )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _write_minimal_report(
    output_dir: Path,
    video_id: str,
    title: str,
    url: str,
    strategy: str,
    caption_info: CaptionInfo,
    started_at: str,
    warnings: list[str],
) -> None:
    write_processing_report(
        output_dir=output_dir,
        video_id=video_id,
        title=title,
        url=url,
        strategy=strategy,
        caption_info_dict={
            "has_any": caption_info.has_any,
            "has_manual": caption_info.has_manual,
            "has_auto": caption_info.has_auto,
        },
        whisper_used=False,
        screenshot_paths=[],
        llm_used=False,
        temp_media_deleted=False,
        errors_or_warnings=warnings,
        confidence_score=0.0,
        started_at=started_at,
        finished_at=utc_now(),
    )


def _cleanup_temp(video_id: str, config: Config, success: bool) -> None:
    if success and config.delete_temp_media_after_success:
        delete_temp_media(video_id, config)
    elif not success and not config.keep_failed_media:
        delete_temp_media(video_id, config)


# ---------------------------------------------------------------------------
# Local file processor
# ---------------------------------------------------------------------------

def run_processor_local(
    conn: sqlite3.Connection,
    config: Config,
    fts5_available: bool,
    file_path: Path,
) -> None:
    """Process a local video/audio file."""
    import hashlib

    video_id = "local_" + hashlib.sha1(str(file_path.resolve()).encode()).hexdigest()[:12]
    logger.info("Processing local file: %s (id=%s)", file_path, video_id)

    is_new = register_local_video(conn, str(file_path.resolve()), video_id)

    if not is_new:
        existing_job = conn.execute(
            "SELECT status FROM jobs WHERE video_id = ?", (video_id,)
        ).fetchone()
        if existing_job and existing_job["status"].startswith("DONE"):
            logger.info("Local file already processed: %s", video_id)
            return

    # Enqueue only this specific video (not the whole DISCOVERED queue)
    enqueue_specific_video(conn, video_id)

    raw_job = _get_job_by_video_id(conn, video_id)
    if raw_job and mark_job_started(conn, raw_job["id"]):
        _process_one_job(conn, config, fts5_available, raw_job)
    else:
        logger.error("Could not find job for local file %s", video_id)
