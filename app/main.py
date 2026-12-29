"""Video Knowledge Extractor — CLI entry point (argparse, no external CLI deps)."""

from __future__ import annotations

import argparse
import io
import re
import sqlite3
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional

# Windows cp1252 stdout can't encode Unicode characters in non-English search terms.
if sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf-8-sig"):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

from app.config import load_config, load_hosts
from app.db import (
    IN_PROGRESS_STATUSES, init_db, reset_stale_jobs, get_status_counts, get_video_count,
    get_artifact_count,
)
from app.logging_setup import setup_logging, get_logger
from app.utils import get_dependency_status, global_index_filename

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Host alias resolution (VKE_HOST_<NAME> in .env or the environment)
# ---------------------------------------------------------------------------

def _resolve_host(host_arg: Optional[str], default_url: str) -> str:
    if not host_arg:
        return default_url
    hosts = load_hosts()
    url = hosts.get(host_arg.upper())
    if url:
        return url
    known = ", ".join(hosts.keys()) or "(none)"
    print(f"[WARNING] Unknown host '{host_arg}'. Known: {known}. Set VKE_HOST_{host_arg.upper()} "
          f"in .env to add it. Using config default.")
    return default_url


# ---------------------------------------------------------------------------
# Shared app state
# ---------------------------------------------------------------------------

class AppState:
    def __init__(self, config_path=None) -> None:
        self.config = load_config(config_path)
        log_dir = self.config.output_path / "logs"
        log_file = log_dir / f"{datetime.now().strftime('%Y-%m-%d')}.log"
        setup_logging(log_level="INFO", log_file=log_file)
        self.conn, self.fts5 = init_db(self.config.database_file)
        from app.embeddings import init_vec
        self.vec = init_vec(self.conn)


_state: Optional[AppState] = None


def get_state(config_path=None) -> AppState:
    global _state
    if _state is None:
        _state = AppState(config_path)
    return _state


# ---------------------------------------------------------------------------
# status
# ---------------------------------------------------------------------------

def cmd_status(args) -> None:
    from app.categories import list_categories_summary
    state = get_state()
    conn = state.conn
    cfg = state.config

    video_count = get_video_count(conn)
    artifact_count = get_artifact_count(conn)
    status_counts = get_status_counts(conn)
    deps = get_dependency_status(cfg.ollama_base_url, getattr(cfg, 'lmstudio_base_url', 'http://localhost:1234'))

    print("\nVideo Knowledge Extractor — Status")
    print(f"  Database   : {cfg.database_file}")
    print(f"  Output dir : {cfg.output_path}")
    print(f"  FTS5       : {'yes' if state.fts5 else 'no (LIKE fallback)'}")
    print(f"  Videos     : {video_count}")
    print(f"  Artifacts  : {artifact_count}")

    if status_counts:
        print("\n  Job Queue (by status):")
        for s, c in sorted(status_counts.items()):
            print(f"    {s:<35} {c}")
        # Surface the dangerous intersection: QUEUED jobs that `process` can
        # never claim because they're excluded as not-useful.
        from app.queue_manager import get_queue_diagnostics
        diag = get_queue_diagnostics(conn)
        if diag["queued"]:
            note = ""
            if diag["blocked_not_useful"]:
                note = (f"  ({diag['blocked_not_useful']} blocked by not-useful "
                        f"— will NOT be processed)")
            print(f"    {'QUEUED claimable':<35} {diag['claimable']}{note}")
    else:
        print("\n  No jobs in queue yet.")

    cat_rows = list_categories_summary(conn)
    if cat_rows:
        print("\n  Categories:")
        current_cat = None
        for row in cat_rows:
            if row["category"] != current_cat:
                current_cat = row["category"]
                print(f"    [{current_cat}]")
            print(f"      {row['status']:<30} {row['cnt']}")

    # AI relevance breakdown
    from app.ai_relevance import get_relevance_counts, get_manual_not_useful_count
    rel_counts = get_relevance_counts(conn)
    manual_not_useful = get_manual_not_useful_count(conn)
    if video_count:
        print("\n  AI Relevance (informational — classify-pending retired, does not gate queue):")
        print(f"    useful          {rel_counts['useful']}")
        print(f"    not useful      {rel_counts['not_useful']}  "
              f"({manual_not_useful} manually marked & actually excluded — "
              f"review with 'list-queue --relevance not_useful')")
        print(f"    unclassified    {rel_counts['unclassified']}")

    # Show active LLM provider
    active_provider = getattr(cfg, "llm_provider", "ollama")
    print(f"\n  Active LLM provider : {active_provider}")

    print("\n  Dependencies:")
    for dep, available in deps.items():
        mark = "ok" if available else "MISSING"
        # Highlight active provider
        label = dep
        if dep == active_provider:
            label = dep + " [active]"
        print(f"    {label:<26} {mark}")
    print()


# ---------------------------------------------------------------------------
# search
# ---------------------------------------------------------------------------

def cmd_search(args) -> None:
    from app.discovery import discover_videos
    state = get_state()

    if not _check_ytdlp():
        return

    use_filter = not getattr(args, "no_relevance_filter", False)
    skip_days = getattr(args, "skip_recent_days", None)
    sort_modes = _parse_sort_modes(getattr(args, "sort_modes", None))

    print(f"\nSearching YouTube for: {args.keyword!r} (limit={args.limit}"
          f"{', relevance filter OFF' if not use_filter else ''})")
    count = discover_videos(
        state.conn, state.config, args.keyword, args.limit,
        use_relevance_filter=use_filter,
        skip_recent_days=skip_days,
        sort_modes=sort_modes,
    )
    print(f"Discovered {count} new video(s). Run 'queue' to add them to processing.")


# ---------------------------------------------------------------------------
# search-file
# ---------------------------------------------------------------------------

def cmd_search_file(args) -> None:
    from app.discovery import discover_videos
    state = get_state()

    if not _check_ytdlp():
        return

    path = Path(args.path)
    if not path.exists():
        print(f"File not found: {path}", file=sys.stderr)
        sys.exit(1)

    keywords = [
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]

    if not keywords:
        print("No keywords found in file.")
        return

    use_filter = not getattr(args, "no_relevance_filter", False)
    skip_days = getattr(args, "skip_recent_days", None)
    sort_modes = _parse_sort_modes(getattr(args, "sort_modes", None))

    total = 0
    for kw in keywords:
        print(f"\nSearching: {kw!r}")
        count = discover_videos(
            state.conn, state.config, kw, args.limit_per_keyword,
            use_relevance_filter=use_filter,
            skip_recent_days=skip_days,
            sort_modes=sort_modes,
        )
        print(f"  -> {count} new video(s)")
        total += count

    print(f"\nTotal new videos discovered: {total}")


# ---------------------------------------------------------------------------
# queue
# ---------------------------------------------------------------------------

def cmd_queue(args) -> None:
    from app.queue_manager import enqueue_discovered
    state = get_state()

    include_not_useful = getattr(args, "include_not_useful", False)
    count = enqueue_discovered(state.conn, args.limit, include_not_useful=include_not_useful)
    print(f"Enqueued {count} job(s).")
    if not include_not_useful:
        from app.ai_relevance import get_manual_not_useful_count
        manual_not_useful = get_manual_not_useful_count(state.conn)
        if manual_not_useful > 0:
            print(
                f"({manual_not_useful} video(s) manually marked not-useful were skipped — "
                f"review with: list-queue --relevance not_useful)"
            )


# ---------------------------------------------------------------------------
# process
# ---------------------------------------------------------------------------

def _recover_stale_jobs(state: AppState, now: bool = False) -> None:
    """Requeue jobs whose worker died. Only the commands that process jobs do this, and only
    after stale_job_hours without progress, so a job another worker is on is left alone."""
    count = reset_stale_jobs(state.conn, 0 if now else state.config.stale_job_hours)
    if count:
        print(f"Requeued {count} interrupted job(s).")
    counts = get_status_counts(state.conn)
    active = sum(counts.get(s, 0) for s in IN_PROGRESS_STATUSES)
    if active:
        print(f"[i] {active} job(s) are marked as in progress. If no other worker is running, "
              f"they were interrupted: run 'process --requeue-interrupted'.")


def cmd_process(args) -> None:
    from app.processor import run_processor
    state = get_state()

    video_id = getattr(args, "video_id", None)
    workers = getattr(args, "workers", 1)

    _recover_stale_jobs(state, now=getattr(args, "requeue_interrupted", False))

    # Warn if the queue is non-empty but every job is blocked as not-useful —
    # otherwise `process` looks like a silent no-op ("No more QUEUED jobs").
    if not video_id:
        from app.queue_manager import get_queue_diagnostics
        diag = get_queue_diagnostics(state.conn)
        if diag["queued"] and diag["claimable"] == 0:
            print(
                f"[!] {diag['queued']} job(s) are QUEUED but all are blocked by a "
                f"not-useful classification, so none can be processed."
            )
            print(
                "    Resolve with: review via 'list-queue --relevance not_useful', "
                "keep any with 'mark-useful <video_id>', then re-run process."
            )
            return

    run_processor(
        state.conn, state.config, state.fts5,
        limit=args.limit, specific_video_id=video_id, workers=workers,
        vec_available=state.vec,
    )


# ---------------------------------------------------------------------------
# process-nightly
# ---------------------------------------------------------------------------

def cmd_process_nightly(args) -> None:
    from app.nightly import run_nightly
    state = get_state()
    _recover_stale_jobs(state)
    run_nightly(state.conn, state.config, fts5_available=state.fts5)


# ---------------------------------------------------------------------------
# retry-failed
# ---------------------------------------------------------------------------

def cmd_retry_failed(args) -> None:
    from app.queue_manager import requeue_failed
    state = get_state()

    count = requeue_failed(state.conn, args.limit)
    print(f"Re-queued {count} failed job(s).")


# ---------------------------------------------------------------------------
# clean-cache
# ---------------------------------------------------------------------------

def cmd_clean_cache(args) -> None:
    from app.cache import clean_temp_cache
    state = get_state()

    removed = clean_temp_cache(state.config)
    print(f"Removed {removed} temporary file(s).")


# ---------------------------------------------------------------------------
# search-notes
# ---------------------------------------------------------------------------

def cmd_search_notes(args) -> None:
    from app.indexer import search_knowledge
    state = get_state()

    results = search_knowledge(state.conn, state.fts5, args.query, args.limit)
    if not results:
        print("No results found.")
        return

    print(f"\nSearch results for: {args.query!r}\n")
    for i, r in enumerate(results, 1):
        print(f"{i}. {r.get('title', 'Unknown')}")
        print(f"   Channel  : {r.get('channel', 'unknown')}")
        print(f"   Video ID : {r['video_id']}")
        snippet = (r.get("text") or "")[:200].replace("\n", " ")
        if snippet:
            print(f"   Snippet  : {snippet}...")
        print()


# ---------------------------------------------------------------------------
# ask-notes
# ---------------------------------------------------------------------------

def cmd_ask_notes(args) -> None:
    from app.llm import get_provider, qa_ollama_kwargs, safe_generate
    from app.prompts import ASK_NOTES_SYSTEM_PROMPT, looks_like_no_info
    from app.retrieval import gather_context

    state = get_state()
    cfg = state.config
    question = args.question

    ctx = gather_context(state.conn, state.vec, cfg, question, fts5_available=state.fts5)
    if not ctx.parts:
        print("No relevant notes or articles found.")
        return

    prompt = (
        "NOTES:\n" + "\n\n---\n\n".join(ctx.parts) +
        f"\n\nQUESTION: {question}\n\nANSWER:"
    )

    provider = get_provider(cfg)
    if not provider:
        print("LLM not configured.")
        return

    answer = safe_generate(
        provider,
        prompt,
        max_tokens=512,
        system_prompt=ASK_NOTES_SYSTEM_PROMPT,
        temperature=cfg.qa_temperature,
        **qa_ollama_kwargs(provider, cfg),
    )
    if answer:
        print(f"\n{answer}\n")
        if ctx.sources and not looks_like_no_info(answer):
            print(f"Sources: {', '.join(s.id for s in ctx.sources)}")
    else:
        print("LLM returned no response.")


# ---------------------------------------------------------------------------
# chat  (interactive multi-turn chat with knowledge base context)
# ---------------------------------------------------------------------------

def _strip_markdown(text: str) -> str:
    import re
    text = re.sub(r'^#{1,6}\s+', '', text, flags=re.MULTILINE)  # headings
    text = re.sub(r'\*{1,3}(.+?)\*{1,3}', r'\1', text, flags=re.DOTALL)  # bold/italic
    text = re.sub(r'`{3}.*?`{3}', lambda m: m.group(0).strip('`'), text, flags=re.DOTALL)  # code blocks
    text = re.sub(r'`([^`]+)`', r'\1', text)  # inline code
    return text


def cmd_chat(args) -> None:
    import sys
    from app.llm import get_provider, qa_ollama_kwargs
    from app.prompts import CHAT_SYSTEM_PROMPT
    from app.retrieval import gather_context

    from app.llm import OllamaProvider as _OllamaProvider

    state = get_state()
    cfg = state.config
    k = cfg.ask_notes_top_k

    host_arg = getattr(args, "host", None)
    if host_arg:
        base_url = _resolve_host(host_arg, getattr(cfg, "ollama_base_url", "http://localhost:11434"))
        provider = _OllamaProvider(base_url=base_url, model=getattr(cfg, "ollama_model", "llama3.1:8b"))
    else:
        provider = get_provider(cfg)

    if not provider:
        print("LLM not configured.")
        return
    if not provider.is_available():
        print(f"LLM provider not available: {provider.name}")
        return

    ollama_kwargs = qa_ollama_kwargs(provider, cfg)

    print(f"Chat [{provider.name}]  — knowledge base searched per message")
    print("Type 'quit' or Ctrl-C to exit.")
    print("-" * 60)

    history: list[dict] = []

    while True:
        try:
            user_input = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user_input:
            continue
        if user_input.lower() in ("quit", "exit", "/quit", "/exit"):
            break

        # Search knowledge base for relevant context
        ctx = gather_context(state.conn, state.vec, cfg, user_input, k=k, fts5_available=state.fts5, article_limit=2)

        history.append({"role": "user", "content": user_input})

        # Context goes into an explicit per-turn "NOTES:\n...\n\nQUESTION:" frame on the
        # message actually sent to the model — the same structure ask-notes uses — rather than
        # only the system prompt, which an 8B model appears to weight less reliably (the chat
        # eval showed turn-1 fabrication against genuinely relevant context before this). The
        # persisted `history` list keeps the bare question only, so context doesn't bloat/
        # duplicate across turns — only the message actually sent for THIS turn carries it.
        call_messages = history
        if ctx.parts:
            context_text = "\n\n---\n\n".join(ctx.parts)
            turn_content = f"NOTES:\n{context_text}\n\nQUESTION: {user_input}"
            call_messages = history[:-1] + [{"role": "user", "content": turn_content}]

        print("\n" + "_" * 60)
        print("LLM: ", end="", flush=True)
        reply = ""
        try:
            for token in provider.chat_stream(call_messages, system_prompt=CHAT_SYSTEM_PROMPT, max_tokens=1024, temperature=cfg.qa_temperature, **ollama_kwargs):
                reply += token
        except Exception as e:
            print(f"\n[error: {e}]")
            history.pop()
            continue

        if reply:
            print(_strip_markdown(reply.strip()))
            print("_" * 60)
            history.append({"role": "assistant", "content": reply})
        else:
            print("[No response from LLM]")
            history.pop()


# ---------------------------------------------------------------------------
# eval-qa  (run the golden Q&A set through the real ask-notes path, score it)
# ---------------------------------------------------------------------------

def cmd_eval_qa(args) -> None:
    import json
    import time
    import yaml
    from datetime import datetime

    from app.eval import score_answer
    from app.llm import get_provider, qa_ollama_kwargs, safe_generate
    from app.prompts import ASK_NOTES_SYSTEM_PROMPT
    from app.retrieval import gather_context

    state = get_state()
    cfg = state.config

    set_path = Path(args.set)
    entries = yaml.safe_load(set_path.read_text(encoding="utf-8"))
    if args.limit:
        entries = entries[: args.limit]

    provider = get_provider(cfg)
    if not provider:
        print("LLM not configured.")
        return
    if not provider.is_available():
        print(f"LLM provider not available: {provider.name}")
        return

    ollama_kwargs = qa_ollama_kwargs(provider, cfg)

    judge_samples = 0 if args.no_judge else args.judge_samples

    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    out_dir = cfg.resolve_path("output/eval_runs") / timestamp
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = args.tag or "untagged"

    print(f"eval-qa: {len(entries)} question(s), tag={tag!r}, provider={provider.name}")
    print(f"Output: {out_dir}")
    print()

    rows: list[dict] = []
    for entry in entries:
        t0 = time.time()
        question = entry["question"]
        ctx = gather_context(state.conn, state.vec, cfg, question, fts5_available=state.fts5)
        context_text = "\n\n---\n\n".join(ctx.parts)

        if not ctx.parts:
            answer = None
        else:
            prompt = f"NOTES:\n{context_text}\n\nQUESTION: {question}\n\nANSWER:"
            answer = safe_generate(
                provider,
                prompt,
                max_tokens=512,
                system_prompt=ASK_NOTES_SYSTEM_PROMPT,
                temperature=cfg.qa_temperature,
                **ollama_kwargs,
            )

        elapsed = time.time() - t0
        answer = answer or ""
        result = score_answer(
            entry, answer, context_text, ctx.video_ids,
            provider=provider if judge_samples else None,
            judge_samples=judge_samples,
        )

        row = {
            "id": entry["id"],
            "category": entry.get("category"),
            "type": entry.get("type"),
            "question": question,
            "answer": answer,
            "retrieved_video_ids": ctx.video_ids,
            "expected_video_ids": entry.get("expected_video_ids") or [],
            "key_term_coverage": result.key_term_coverage,
            "unsupported_numbers": result.unsupported_numbers,
            "forbidden_hits": result.forbidden_hits,
            "judge_score": result.judge_score,
            "judge_reason": result.judge_reason,
            "retrieval_recall": result.retrieval_recall,
            "hard_fail": result.hard_fail,
            "composite_score": result.composite_score,
            "elapsed_s": round(elapsed, 1),
        }
        rows.append(row)
        flag = "FAIL" if result.hard_fail else " OK "
        print(f"  [{flag}] {entry['id']:<35} score={result.composite_score:.2f}  {elapsed:.1f}s")

    results_path = out_dir / "results.jsonl"
    with results_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    n = len(rows) or 1
    mean_score = sum(r["composite_score"] for r in rows) / n
    hard_fails = sum(1 for r in rows if r["hard_fail"])
    recalls = [r["retrieval_recall"] for r in rows if r["retrieval_recall"] is not None]
    mean_recall = sum(recalls) / len(recalls) if recalls else None
    mean_latency = sum(r["elapsed_s"] for r in rows) / n

    by_category: dict[str, list[float]] = {}
    for r in rows:
        by_category.setdefault(r["category"] or "(none)", []).append(r["composite_score"])

    summary_lines = [
        f"# eval-qa run — {timestamp}",
        "",
        f"tag: {tag}",
        f"provider: {provider.name}",
        f"question set: {set_path}",
        "",
        "## Params snapshot",
        "",
        f"- llm_provider: {cfg.llm_provider}",
        f"- qa_temperature: {cfg.qa_temperature}",
        f"- qa_num_ctx: {cfg.qa_num_ctx}",
        f"- qa_top_p: {cfg.qa_top_p}",
        f"- qa_top_k: {cfg.qa_top_k}",
        f"- qa_repeat_penalty: {cfg.qa_repeat_penalty}",
        f"- ask_notes_top_k: {cfg.ask_notes_top_k}",
        f"- qa_context_max_chars: {cfg.qa_context_max_chars}",
        f"- qa_fts_rank_offset: {cfg.qa_fts_rank_offset}",
        f"- qa_vec_rank_offset: {cfg.qa_vec_rank_offset}",
        f"- retrieval_granularity: {cfg.retrieval_granularity}",
        f"- qa_chunk_max_distance: {cfg.qa_chunk_max_distance}",
        f"- qa_chunk_content: {cfg.qa_chunk_content}",
        f"- judge_samples: {judge_samples}",
        "",
        "## Results",
        "",
        f"- questions: {len(rows)}",
        f"- mean composite score: {mean_score:.3f}",
        f"- hard fails (fabrication/forbidden): {hard_fails}",
        f"- mean retrieval recall: {mean_recall:.3f}" if mean_recall is not None else "- mean retrieval recall: n/a",
        f"- mean latency: {mean_latency:.1f}s",
        "",
        "### By category",
        "",
    ]
    for cat, scores in sorted(by_category.items()):
        summary_lines.append(f"- {cat}: {sum(scores)/len(scores):.3f} (n={len(scores)})")

    summary_path = out_dir / "summary.md"
    summary_path.write_text("\n".join(summary_lines) + "\n", encoding="utf-8")

    print()
    print(f"Mean score: {mean_score:.3f}  |  Hard fails: {hard_fails}  |  Mean latency: {mean_latency:.1f}s")
    print(f"Results: {results_path}")
    print(f"Summary: {summary_path}")


# ---------------------------------------------------------------------------
# eval-chat  (run multi-turn chat scenarios through the real chat path, score them)
# ---------------------------------------------------------------------------

def cmd_eval_chat(args) -> None:
    import json
    import time
    import yaml
    from datetime import datetime

    from app.eval import score_chat_turn, check_contradiction
    from app.llm import get_provider, qa_ollama_kwargs
    from app.prompts import CHAT_SYSTEM_PROMPT
    from app.retrieval import gather_context

    state = get_state()
    cfg = state.config
    k = cfg.ask_notes_top_k

    set_path = Path(args.set)
    scenarios = yaml.safe_load(set_path.read_text(encoding="utf-8"))
    if args.limit:
        scenarios = scenarios[: args.limit]

    provider = get_provider(cfg)
    if not provider:
        print("LLM not configured.")
        return
    if not provider.is_available():
        print(f"LLM provider not available: {provider.name}")
        return

    ollama_kwargs = qa_ollama_kwargs(provider, cfg)
    judge_samples = 0 if args.no_judge else args.judge_samples

    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    out_dir = cfg.resolve_path("output/eval_runs") / f"{timestamp}_chat"
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = args.tag or "untagged"

    print(f"eval-chat: {len(scenarios)} scenario(s), tag={tag!r}, provider={provider.name}")
    print(f"Output: {out_dir}")
    print()

    scenario_rows: list[dict] = []
    for scenario in scenarios:
        t0 = time.time()
        history: list[dict] = []
        turn_rows: list[dict] = []
        answers: list[str] = []

        for turn_idx, turn in enumerate(scenario["turns"], start=1):
            question = turn["question"]
            ctx = gather_context(
                state.conn, state.vec, cfg, question, k=k,
                fts5_available=state.fts5, article_limit=2,
            )
            context_text = "\n\n---\n\n".join(ctx.parts)

            history.append({"role": "user", "content": question})

            # Mirrors cmd_chat exactly (see its comment) — context goes into an explicit
            # per-turn "NOTES:\n...\n\nQUESTION:" frame on the sent message, not the system
            # prompt; `history` itself keeps the bare question so it doesn't bloat across turns.
            call_messages = history
            if ctx.parts:
                turn_content = f"NOTES:\n{context_text}\n\nQUESTION: {question}"
                call_messages = history[:-1] + [{"role": "user", "content": turn_content}]

            # chat_stream is the real production code path (cmd_chat uses it, not generate())
            # — collect its tokens the same way cmd_chat does, so this eval exercises the
            # exact behavior a live chat session would produce.
            reply = ""
            try:
                for token in provider.chat_stream(
                    call_messages, system_prompt=CHAT_SYSTEM_PROMPT, max_tokens=1024,
                    temperature=cfg.qa_temperature, **ollama_kwargs,
                ):
                    reply += token
            except Exception as e:
                print(f"    [error on turn {turn_idx}: {e}]")

            answer = reply
            history.append({"role": "assistant", "content": answer})
            answers.append(answer)

            result = score_chat_turn(
                turn, answer, context_text, ctx.video_ids,
                provider=provider if judge_samples else None,
                judge_samples=judge_samples,
            )
            turn_rows.append({
                "turn": turn_idx,
                "question": question,
                "answer": answer,
                "retrieved_video_ids": ctx.video_ids,
                "key_term_coverage": result.key_term_coverage,
                "unsupported_numbers": result.unsupported_numbers,
                "forbidden_hits": result.forbidden_hits,
                "missing_bailout": result.missing_bailout,
                "judge_score": result.judge_score,
                "judge_reason": result.judge_reason,
                "hard_fail": result.hard_fail,
                "composite_score": result.composite_score,
            })

        contradiction = None
        contradiction_reason = ""
        if judge_samples and scenario.get("check_consistency") and len(answers) >= 2:
            contradiction, contradiction_reason = check_contradiction(
                answers[0], answers[-1], provider, turn_a=1, turn_b=len(answers),
            )

        elapsed = time.time() - t0
        scenario_hard_fail = any(r["hard_fail"] for r in turn_rows) or bool(contradiction)
        mean_turn_score = sum(r["composite_score"] for r in turn_rows) / len(turn_rows)
        scenario_score = 0.0 if scenario_hard_fail else mean_turn_score

        row = {
            "id": scenario["id"],
            "category": scenario.get("category"),
            "type": scenario.get("type"),
            "check_consistency": bool(scenario.get("check_consistency")),
            "contradiction": contradiction,
            "contradiction_reason": contradiction_reason,
            "turns": turn_rows,
            "hard_fail": scenario_hard_fail,
            "composite_score": scenario_score,
            "elapsed_s": round(elapsed, 1),
        }
        scenario_rows.append(row)
        flag = "FAIL" if scenario_hard_fail else " OK "
        contra_note = ""
        if scenario.get("check_consistency"):
            contra_note = f" contradiction={contradiction}" if judge_samples else " consistency not checked (no judge)"
        print(f"  [{flag}] {scenario['id']:<32} score={scenario_score:.2f}  {elapsed:.1f}s{contra_note}")

    results_path = out_dir / "results.jsonl"
    with results_path.open("w", encoding="utf-8") as f:
        for row in scenario_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    n = len(scenario_rows) or 1
    mean_score = sum(r["composite_score"] for r in scenario_rows) / n
    hard_fails = sum(1 for r in scenario_rows if r["hard_fail"])
    contradictions = sum(1 for r in scenario_rows if r["contradiction"])
    mean_latency = sum(r["elapsed_s"] for r in scenario_rows) / n

    by_category: dict[str, list[float]] = {}
    for r in scenario_rows:
        by_category.setdefault(r["category"] or "(none)", []).append(r["composite_score"])

    summary_lines = [
        f"# eval-chat run — {timestamp}",
        "",
        f"tag: {tag}",
        f"provider: {provider.name}",
        f"scenario set: {set_path}",
        "",
        "## Params snapshot",
        "",
        f"- llm_provider: {cfg.llm_provider}",
        f"- qa_temperature: {cfg.qa_temperature}",
        f"- ask_notes_top_k: {cfg.ask_notes_top_k}",
        f"- qa_context_max_chars: {cfg.qa_context_max_chars}",
        f"- retrieval_granularity: {cfg.retrieval_granularity}",
        f"- qa_chunk_max_distance: {cfg.qa_chunk_max_distance}",
        f"- judge_samples: {judge_samples}",
        "",
        "## Results",
        "",
        f"- scenarios: {len(scenario_rows)}",
        f"- mean composite score: {mean_score:.3f}",
        f"- hard fails (fabrication/missing-bailout/contradiction): {hard_fails}",
        f"- contradictions detected: {contradictions}",
        f"- mean latency: {mean_latency:.1f}s",
        "",
        "### By category",
        "",
    ]
    for cat, scores in sorted(by_category.items()):
        summary_lines.append(f"- {cat}: {sum(scores)/len(scores):.3f} (n={len(scores)})")

    summary_path = out_dir / "summary.md"
    summary_path.write_text("\n".join(summary_lines) + "\n", encoding="utf-8")

    print()
    print(f"Mean score: {mean_score:.3f}  |  Hard fails: {hard_fails}  |  Contradictions: {contradictions}  |  Mean latency: {mean_latency:.1f}s")
    print(f"Results: {results_path}")
    print(f"Summary: {summary_path}")


# ---------------------------------------------------------------------------
# benchmark  (run a prompt against multiple models, save responses as files)
# ---------------------------------------------------------------------------

def _ollama_pull(base_url: str, model: str) -> bool:
    import urllib.request, json
    print(f"  Pulling {model} ", end="", flush=True)
    payload = json.dumps({"model": model, "stream": True}).encode()
    req = urllib.request.Request(
        f"{base_url}/api/pull",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=1800) as resp:
            for raw in resp:
                chunk = json.loads(raw.decode("utf-8").strip())
                if chunk.get("status") in ("pulling manifest", "downloading", "verifying sha256 digest"):
                    print(".", end="", flush=True)
                if chunk.get("status") == "success":
                    print(" done")
                    return True
        print(" done")
        return True
    except Exception as e:
        print(f" FAILED: {e}")
        return False


def cmd_benchmark(args) -> None:
    import time
    from datetime import datetime
    from app.llm import OllamaProvider

    state = get_state()
    cfg = state.config
    base_url = _resolve_host(getattr(args, "host", None), getattr(cfg, "ollama_base_url", "http://localhost:11434"))

    if args.prompt_file:
        from pathlib import Path as _Path
        prompt = _Path(args.prompt_file).read_text(encoding="utf-8").strip()
    elif args.prompt:
        prompt = args.prompt
    else:
        print("Provide a prompt via positional arg or --prompt-file.")
        return

    models = args.models
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    out_dir = cfg.resolve_path("output/benchmarks") / timestamp
    out_dir.mkdir(parents=True, exist_ok=True)

    preview = prompt[:120] + ("..." if len(prompt) > 120 else "")
    print(f"Benchmark: {len(models)} model(s)")
    print(f"Prompt   : {preview}")
    print(f"Output   : {out_dir}")
    print()

    for model in models:
        if args.pull:
            _ollama_pull(base_url, model)

        provider = OllamaProvider(base_url=base_url, model=model)
        if not provider.is_available():
            print(f"[SKIP] {model} — Ollama not reachable at {base_url}")
            continue

        print(f"  {model} ... ", end="", flush=True)
        t0 = time.time()
        response = provider.generate(prompt, max_tokens=args.max_tokens, timeout=360, num_ctx=8192)
        elapsed = time.time() - t0

        safe_name = model.replace(":", "_").replace("/", "_")
        out_file = out_dir / f"{safe_name}.md"
        out_file.write_text(
            f"# {model}\n\n"
            f"**Time:** {elapsed:.1f}s  |  **Max tokens:** {args.max_tokens}\n\n"
            f"## Prompt\n\n{prompt}\n\n"
            f"## Response\n\n{response or '(no response)'}\n",
            encoding="utf-8",
        )
        print(f"{elapsed:.1f}s → {out_file.name}")

    print(f"\nDone. Results in: {out_dir}")


# ---------------------------------------------------------------------------
# embed-notes  (backfill embeddings for already-processed videos)
# ---------------------------------------------------------------------------

def cmd_embed_notes(args) -> None:
    from app.embeddings import store_embedding, count_embedded

    state = get_state()
    cfg = state.config

    if not state.vec:
        print("sqlite-vec not available. Install: pip install sqlite-vec")
        return

    rows = state.conn.execute(
        """
        SELECT ki.video_id, ki.text, v.title
        FROM knowledge_index ki
        JOIN videos v ON ki.video_id = v.video_id
        WHERE ki.video_id NOT IN (SELECT video_id FROM note_embeddings)
        LIMIT ?
        """,
        (args.limit,),
    ).fetchall()

    if not rows:
        print(f"All {count_embedded(state.conn)} videos already embedded.")
        return

    print(f"Embedding {len(rows)} videos (model: {cfg.embedding_model})...")
    done = 0
    for row in rows:
        if store_embedding(state.conn, row["video_id"], row["text"][:8000],
                           cfg.embedding_model, cfg.embedding_base_url):
            done += 1
            print(f"  [{done}/{len(rows)}] {row['title'] or row['video_id']}")

    print(f"\nDone: {done}/{len(rows)} embedded. Total: {count_embedded(state.conn)}")


# ---------------------------------------------------------------------------
# embed-chunks  (backfill chunk-level embeddings for retrieval_granularity: chunk)
# ---------------------------------------------------------------------------

def cmd_embed_chunks(args) -> None:
    from app.embeddings import chunk_text, store_chunk_embeddings, count_chunk_embedded
    from app.utils import is_placeholder_note

    state = get_state()
    cfg = state.config

    if not state.vec:
        print("sqlite-vec not available. Install: pip install sqlite-vec")
        return

    source = getattr(args, "source", "index")
    rows = state.conn.execute(
        """
        SELECT ki.video_id, ki.text, v.title, v.output_folder
        FROM knowledge_index ki
        JOIN videos v ON ki.video_id = v.video_id
        WHERE ki.video_id NOT IN (SELECT DISTINCT video_id FROM chunk_embeddings)
        LIMIT ?
        """,
        (args.limit,),
    ).fetchall()

    if not rows:
        vids, chunks = count_chunk_embedded(state.conn)
        print(f"All videos already chunk-embedded ({vids} videos, {chunks} chunks).")
        return

    print(f"Chunk-embedding {len(rows)} videos (model: {cfg.embedding_model}, source: {source})...")
    done = 0
    total_chunks = 0
    skipped_no_content = 0
    for row in rows:
        if source == "notes":
            # Curated notes only — same files gather_context serves in video mode.
            parts = []
            if row["output_folder"]:
                folder = cfg.resolve_path(row["output_folder"])
                for note in ("notes/summary.md", "notes/key_points.md"):
                    f = folder / note
                    if f.exists():
                        parts.append(f.read_text(encoding="utf-8", errors="replace").strip())
            if not any(not is_placeholder_note(p) for p in parts):
                # Every note is an LLM "no content" disclaimer (silent/near-silent
                # video) — embedding it would add a near-duplicate boilerplate vector
                # that can outrank genuinely relevant hits. Leave this video chunkless;
                # it stays reachable via FTS and the empty-chunk-hits fallback.
                skipped_no_content += 1
                continue
            text = "\n\n".join(parts)
        else:
            text = row["text"] or ""
        chunks = chunk_text(text)
        stored = store_chunk_embeddings(state.conn, row["video_id"], chunks,
                                        cfg.embedding_model, cfg.embedding_base_url,
                                        source_file=source)
        if stored:
            done += 1
            total_chunks += stored
            print(f"  [{done}/{len(rows)}] {row['title'] or row['video_id']} ({stored} chunks)")
        else:
            print(f"  FAILED (no chunks embedded): {row['title'] or row['video_id']}")

    vids, chunks = count_chunk_embedded(state.conn)
    print(f"\nDone: {done}/{len(rows)} videos, {total_chunks} chunks this run"
          f"{f', {skipped_no_content} skipped (no real content)' if skipped_no_content else ''}. "
          f"Total: {vids} videos / {chunks} chunks.")


# ---------------------------------------------------------------------------
# reindex-all  (scan output folder, index videos missing from knowledge_index)
# ---------------------------------------------------------------------------

def cmd_reindex_all(args) -> None:
    from app.indexer import reindex_from_output

    state = get_state()
    cfg = state.config

    output_path = cfg.output_path
    global_index_path = output_path / global_index_filename()

    limit = getattr(args, "limit", None)
    print(f"Scanning {output_path} for unindexed video folders...")
    if limit:
        print(f"  (limit: {limit} videos)")

    granularity = getattr(cfg, "retrieval_granularity", "video")
    indexed, skipped = reindex_from_output(
        state.conn,
        state.fts5,
        output_path,
        global_index_path,
        limit=limit,
        vec_available=False,
        retrieval_granularity=granularity,
    )

    print(f"Done: {indexed} newly indexed, {skipped} already indexed (skipped).")
    if indexed > 0:
        if granularity == "chunk":
            print("Run 'embed-chunks --source notes' to generate chunk embeddings for the new entries.")
        else:
            print("Run 'embed-notes' to generate vector embeddings for the new entries.")


# ---------------------------------------------------------------------------
# fetch-wiki
# ---------------------------------------------------------------------------

def cmd_fetch_wiki(args) -> None:
    from app.sources import fetch_wikipedia
    state = get_state()
    topic = args.topic
    limit = args.limit
    lang = getattr(args, "lang", "en")
    print(f"Fetching Wikipedia [{lang}] articles for: {topic!r} (limit={limit})")
    try:
        stored = fetch_wikipedia(state.conn, topic, limit, lang=lang)
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        return
    print(f"Stored {stored} new article(s).")


# ---------------------------------------------------------------------------
# fetch-papers
# ---------------------------------------------------------------------------

def cmd_fetch_papers(args) -> None:
    from app.sources import fetch_pubmed, fetch_semantic_scholar
    state = get_state()
    topic = args.topic
    limit = args.limit
    source = getattr(args, "source", "all")

    total = 0
    if source in ("pubmed", "all"):
        print(f"Fetching PubMed abstracts for: {topic!r}")
        try:
            n = fetch_pubmed(state.conn, topic, limit)
            print(f"  PubMed: {n} new paper(s)")
            total += n
        except Exception as e:
            print(f"  PubMed error: {e}", file=sys.stderr)

    if source in ("semantic_scholar", "all"):
        print(f"Fetching Semantic Scholar papers for: {topic!r}")
        try:
            n = fetch_semantic_scholar(state.conn, topic, limit)
            print(f"  Semantic Scholar: {n} new paper(s)")
            total += n
        except Exception as e:
            print(f"  Semantic Scholar error: {e}", file=sys.stderr)

    print(f"Total: {total} new paper(s) stored.")


# ---------------------------------------------------------------------------
# list-sources
# ---------------------------------------------------------------------------

def cmd_list_sources(args) -> None:
    from app.sources import count_articles
    state = get_state()
    counts = count_articles(state.conn)
    total = sum(counts.values())
    if not counts:
        print("No external sources stored yet. Run fetch-wiki or fetch-papers.")
        return
    print(f"\nExternal sources ({total} total):")
    for source, cnt in sorted(counts.items()):
        print(f"  {source:<22} {cnt}")
    limit = getattr(args, "limit", 10)
    rows = state.conn.execute(
        "SELECT source, title, published_at FROM articles ORDER BY fetched_at DESC LIMIT ?",
        (limit,),
    ).fetchall()
    if rows:
        print(f"\nMost recently fetched (last {limit}):")
        for r in rows:
            pub = f" ({r['published_at']})" if r["published_at"] else ""
            print(f"  [{r['source']:<18}] {(r['title'] or '')[:60]}{pub}")


# ---------------------------------------------------------------------------
# process-local
# ---------------------------------------------------------------------------

def cmd_process_local(args) -> None:
    from app.processor import run_processor_local
    state = get_state()

    file_path = Path(args.file)
    if not file_path.exists():
        print(f"File not found: {file_path}", file=sys.stderr)
        sys.exit(1)

    _recover_stale_jobs(state)
    run_processor_local(state.conn, state.config, state.fts5, file_path)


# ---------------------------------------------------------------------------
# classify-pending
# ---------------------------------------------------------------------------

def cmd_classify_pending(args) -> None:
    """Run LLM usefulness classification on unclassified pending videos."""
    from app.ai_relevance import run_classification
    state = get_state()

    limit = getattr(args, "limit", None)
    category = getattr(args, "category", None)

    summary = run_classification(state.conn, state.config, limit=limit, category=category)

    if summary.disabled:
        print("classify-pending is retired (ai_relevance.enabled: false in config) — "
              "grade now solely gates the queue, with manual-useful/not-useful marks as "
              "an override. See app/ai_relevance.py's module docstring for the full story.")
        return

    if summary.provider_unavailable:
        print("LLM provider is not available — no videos were classified.")
        print("Check 'status' to see which provider is configured and whether it's running.")
        return

    if summary.total_candidates == 0:
        print("No unclassified pending videos found.")
        return

    print(f"\nClassified {summary.classified}/{summary.total_candidates} video(s):")
    print(f"  useful      : {summary.useful}")
    print(f"  not useful  : {summary.not_useful}")
    if summary.skipped:
        print(f"  skipped     : {summary.skipped}  (LLM response unparseable — left unclassified)")

    if summary.not_useful:
        print(
            f"\n{summary.not_useful} video(s) marked not-useful will be skipped by "
            f"'queue'. Review with: list-queue --relevance not_useful"
        )


# ---------------------------------------------------------------------------
# mark-useful / mark-not-useful
# ---------------------------------------------------------------------------

def cmd_mark_useful(args) -> None:
    """Manually mark video(s) as useful — overrides any AI verdict."""
    from app.ai_relevance import set_manual_relevance
    state = get_state()

    reason = getattr(args, "reason", None)
    updated = 0
    for vid in args.video_id:
        vid = vid.strip()
        if set_manual_relevance(state.conn, vid, useful=True, reason=reason):
            print(f"  Marked useful: {vid}")
            updated += 1
        else:
            print(f"  Not found: {vid}")
    print(f"\nUpdated {updated} video(s).")


def cmd_mark_not_useful(args) -> None:
    """Manually mark video(s) as not useful — overrides any AI verdict.
    These videos will be skipped by 'queue' and 'process'. If already processed
    and indexed, also purges them from the search/embedding index immediately —
    relevance_status alone only blocks future queueing, it doesn't retroactively
    hide already-DONE videos from ask-notes/chat."""
    from app.ai_relevance import set_manual_relevance
    from app.queue_manager import _delete_embeddings
    state = get_state()

    reason = getattr(args, "reason", None)
    updated = 0
    purged = 0
    for vid in args.video_id:
        vid = vid.strip()
        if set_manual_relevance(state.conn, vid, useful=False, reason=reason):
            print(f"  Marked not useful: {vid}")
            updated += 1
            if state.conn.execute(
                "SELECT 1 FROM knowledge_index WHERE video_id = ?", (vid,)
            ).fetchone():
                with state.conn:
                    state.conn.execute("DELETE FROM knowledge_index WHERE video_id = ?", (vid,))
                    _delete_embeddings(state.conn, vid)
                purged += 1
        else:
            print(f"  Not found: {vid}")
    print(f"\nUpdated {updated} video(s)."
          + (f" Purged {purged} from the search/embedding index." if purged else ""))


# ---------------------------------------------------------------------------
# list-queue
# ---------------------------------------------------------------------------

def cmd_list_queue(args) -> None:
    """List videos in the queue, with optional status/keyword/category/relevance filters."""
    from app.queue_manager import list_queue, ALL_STATUSES
    from app.ai_relevance import effective_relevance

    state = get_state()

    # Parse status filter
    if args.status:
        statuses = [s.strip().upper() for s in args.status.split(",")]
        invalid = [s for s in statuses if s not in ALL_STATUSES]
        if invalid:
            print(f"Unknown status(es): {invalid}", file=sys.stderr)
            print(f"Valid statuses: {', '.join(ALL_STATUSES)}", file=sys.stderr)
            sys.exit(1)
    else:
        statuses = ["DISCOVERED", "QUEUED"]

    relevance_filter = getattr(args, "relevance", None)
    if relevance_filter and relevance_filter not in ("useful", "not_useful", "unclassified", "all"):
        print(f"Unknown --relevance value: {relevance_filter!r}", file=sys.stderr)
        print("Valid: useful, not_useful, unclassified, all", file=sys.stderr)
        sys.exit(1)

    rows = list_queue(
        state.conn,
        statuses=statuses,
        keyword=getattr(args, "keyword", None),
        category=getattr(args, "category", None),
        relevance=relevance_filter,
        limit=args.limit,
        offset=getattr(args, "offset", 0),
    )

    if not rows:
        print(f"No jobs found with status: {', '.join(statuses)}")
        return

    print(f"\n{'ID':<6} {'STATUS':<12} {'REL':<11} {'CATEGORY':<18} {'VIDEO ID':<20} {'CHANNEL':<18} TITLE")
    print("-" * 116)
    for r in rows:
        title = (r.get("title") or "")[:45]
        channel = (r.get("channel") or "")[:16]
        vid_id = r["video_id"][:19]
        cat = (r.get("category") or "uncategorized")[:16]
        rel = effective_relevance(r.get("relevance_status"))
        rel_short = {"useful": "useful", "not_useful": "NOT useful", "unclassified": "-"}[rel]
        print(f"{r['id']:<6} {r['status']:<12} {rel_short:<11} {cat:<18} {vid_id:<14} {channel:<18} {title}")
        if r.get("relevance_reason"):
            print(f"{'':>6}   reason: {r['relevance_reason'][:90]}")
        if r.get("keywords"):
            print(f"{'':>6}   keywords: {r['keywords']}")

    print(f"\n{len(rows)} result(s). Use --limit / --offset to page.")


# ---------------------------------------------------------------------------
# list-categories
# ---------------------------------------------------------------------------

def cmd_list_categories(args) -> None:
    """Show all configured categories and how many videos are in each."""
    from app.categories import load_categories, list_categories_summary
    state = get_state()

    # Show what's in DB
    cat_rows = list_categories_summary(state.conn)

    # Show what's in config
    raw_cats = getattr(state.config, "categories", [])
    defined = load_categories(raw_cats) if raw_cats else []

    print("\nDefined categories (from config.yaml):")
    if defined:
        for cat in defined:
            print(f"  {cat.name}")
            if cat.keywords:
                print(f"    keywords   : {', '.join(cat.keywords[:6])}")
            if cat.aliases:
                print(f"    aliases    : {', '.join(cat.aliases[:4])}")
    else:
        print("  (none — add a categories: block to config.yaml)")

    print("\nCategory counts in database:")
    if cat_rows:
        from itertools import groupby
        rows_by_cat = {}
        for row in cat_rows:
            rows_by_cat.setdefault(row["category"], []).append(row)
        for cat_name, rows in sorted(rows_by_cat.items()):
            total = sum(r["cnt"] for r in rows)
            done = sum(r["cnt"] for r in rows if r["status"].startswith("DONE"))
            print(f"  {cat_name:<30} {total:>4} videos  ({done} done)")
    else:
        print("  (no videos in database yet)")
    print()


# ---------------------------------------------------------------------------
# set-category
# ---------------------------------------------------------------------------

def cmd_set_category(args) -> None:
    """Manually assign a category to one or more video_ids."""
    from app.categories import set_video_category
    state = get_state()

    category = args.category.strip() if args.category else None
    video_ids = args.video_id

    updated = 0
    for vid in video_ids:
        vid = vid.strip()
        row = state.conn.execute("SELECT title FROM videos WHERE video_id=?", (vid,)).fetchone()
        if not row:
            print(f"  Not found: {vid}")
            continue
        set_video_category(state.conn, vid, category)
        label = category or "(uncategorized)"
        print(f"  Set {vid}  ->  {label}  ({(row['title'] or '')[:50]})")
        updated += 1

    print(f"\nUpdated {updated} video(s).")


# ---------------------------------------------------------------------------
# remove
# ---------------------------------------------------------------------------

def cmd_remove(args) -> None:
    """Remove specific video(s) from the queue and database by video_id."""
    from app.queue_manager import remove_video
    state = get_state()

    video_ids = args.video_id  # list
    include_done = getattr(args, "include_done", False)

    removed = 0
    skipped = 0
    for vid in video_ids:
        vid = vid.strip()
        ok = remove_video(state.conn, vid, only_if_not_done=not include_done)
        if ok:
            print(f"  Removed: {vid}")
            removed += 1
        else:
            row = state.conn.execute(
                "SELECT status FROM jobs WHERE video_id=?", (vid,)
            ).fetchone()
            if row:
                print(f"  Skipped: {vid}  (status={row['status']} — use --include-done to force)")
            else:
                print(f"  Not found: {vid}")
            skipped += 1

    print(f"\nRemoved {removed}, skipped {skipped}.")


# ---------------------------------------------------------------------------
# remove-keyword
# ---------------------------------------------------------------------------

def cmd_remove_keyword(args) -> None:
    """Remove all queued videos that were discovered via a specific keyword."""
    from app.queue_manager import remove_by_keyword, list_queue
    state = get_state()

    keyword = args.keyword
    include_done = getattr(args, "include_done", False)

    # Show what will be removed first
    preview = list_queue(
        state.conn,
        statuses=["DISCOVERED", "QUEUED", "FAILED", "SKIPPED",
                  "DONE_HIGH_CONFIDENCE", "DONE_LOW_CONFIDENCE",
                  "DONE_WITH_WARNINGS"] if include_done else ["DISCOVERED", "QUEUED", "FAILED", "SKIPPED"],
        keyword=keyword,
        limit=-1,  # no limit: everything that will be removed must be shown
    )

    if not preview:
        print(f"No videos found for keyword: {keyword!r}")
        return

    print(f"\nVideos to remove for keyword {keyword!r}:")
    for r in preview:
        print(f"  [{r['status']:<12}] {r['video_id']}  {(r.get('title') or '')[:60]}")

    if not args.yes:
        answer = input(f"\nRemove {len(preview)} video(s)? [y/N] ").strip().lower()
        if answer != "y":
            print("Cancelled.")
            return

    removed, skipped = remove_by_keyword(
        state.conn, keyword, only_if_not_done=not include_done,
        video_ids=[r["video_id"] for r in preview],
    )
    print(f"Done: removed {removed}, skipped {skipped} (started or finished since the list was made).")


# ---------------------------------------------------------------------------
# purge-status
# ---------------------------------------------------------------------------

def cmd_purge_status(args) -> None:
    """Bulk-remove all videos with a given job status."""
    from app.queue_manager import purge_status, ALL_STATUSES
    state = get_state()

    status = args.status.upper()
    if status not in ALL_STATUSES:
        print(f"Unknown status: {status!r}", file=sys.stderr)
        print(f"Valid: {', '.join(ALL_STATUSES)}", file=sys.stderr)
        sys.exit(1)

    # Dry run first
    count = purge_status(state.conn, status, dry_run=True)
    if count == 0:
        print(f"No jobs with status {status!r}.")
        return

    print(f"\nThis will permanently remove {count} video(s) with status {status!r} from the database.")
    print("Output files on disk are NOT deleted.")

    if not args.yes:
        answer = input("Proceed? [y/N] ").strip().lower()
        if answer != "y":
            print("Cancelled.")
            return

    removed = purge_status(state.conn, status, dry_run=False)
    print(f"Removed {removed} record(s).")


# ---------------------------------------------------------------------------
# export
# ---------------------------------------------------------------------------

def cmd_export(args) -> None:
    """Export processed video notes to Markdown files."""
    from app.utils import safe_filename
    state = get_state()
    conn = state.conn

    single_file = getattr(args, "single_file", None)
    output_dir = Path(getattr(args, "output_dir", None) or state.config.output_path / "export")

    rows = conn.execute(
        """
        SELECT v.video_id, v.title, v.channel, v.url, v.published_at,
               v.processed_at, v.processing_confidence, v.output_folder,
               v.category
        FROM videos v
        JOIN jobs j ON v.video_id = j.video_id
        WHERE j.status LIKE 'DONE_%'
        ORDER BY COALESCE(v.category, ''), v.title
        """
    ).fetchall()

    if not rows:
        print("No processed videos found. Run 'process' first.")
        return

    if single_file:
        _export_single_file(rows, Path(single_file))
    else:
        output_dir.mkdir(parents=True, exist_ok=True)
        exported = 0
        skipped = 0
        for row in rows:
            folder = Path(row["output_folder"]) if row["output_folder"] else None
            if not folder or not folder.exists():
                skipped += 1
                continue
            content = _build_export_md(row, folder)
            safe_title = safe_filename(row["title"] or row["video_id"], max_length=60)
            filename = f"{row['video_id']} - {safe_title}.md"
            (output_dir / filename).write_text(content, encoding="utf-8")
            exported += 1
        print(f"\nExported {exported} video(s) to: {output_dir}")
        if skipped:
            print(f"Skipped {skipped} (output folder missing on disk).")


def _export_single_file(rows, out_path: Path) -> None:
    from app.utils import safe_filename
    out_path.parent.mkdir(parents=True, exist_ok=True)
    parts = ["# Video Knowledge Export\n\n"]
    exported = 0
    skipped = 0
    for row in rows:
        folder = Path(row["output_folder"]) if row["output_folder"] else None
        if not folder or not folder.exists():
            skipped += 1
            continue
        parts.append(_build_export_md(row, folder))
        parts.append("\n\n---\n\n")
        exported += 1
    out_path.write_text("".join(parts), encoding="utf-8")
    print(f"\nExported {exported} video(s) to: {out_path}")
    if skipped:
        print(f"Skipped {skipped} (output folder missing on disk).")


def _build_export_md(row, folder: Path) -> str:
    title = row["title"] or row["video_id"]
    lines = [f"# {title}\n"]
    if row["channel"]:
        lines.append(f"**Channel**: {row['channel']}  ")
    if row["url"]:
        lines.append(f"**URL**: {row['url']}  ")
    if row["published_at"]:
        lines.append(f"**Published**: {row['published_at']}  ")
    if row["processed_at"]:
        lines.append(f"**Processed**: {row['processed_at']}  ")
    if row["processing_confidence"] is not None:
        lines.append(f"**Confidence**: {row['processing_confidence']:.2f}  ")
    if row["category"]:
        lines.append(f"**Category**: {row['category']}  ")

    sections = [
        ("Summary",      "notes/summary.md"),
        ("Key Points",   "notes/key_points.md"),
        ("Knowledge",    "notes/knowledge.md"),
        ("Action Items", "notes/action_items.md"),
        ("Transcript",   "transcripts/transcript_clean.md"),
    ]
    for heading, rel_path in sections:
        f = folder / rel_path
        if f.exists():
            content = f.read_text(encoding="utf-8", errors="replace").strip()
            if content:
                lines.append(f"\n---\n\n## {heading}\n\n{content}\n")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# reset-db
# ---------------------------------------------------------------------------

def cmd_reset_db(args) -> None:
    """Wipe the entire database. Output files on disk are NOT deleted."""
    from app.queue_manager import count_all_records, reset_database, get_queue_summary
    state = get_state()

    summary = get_queue_summary(state.conn)
    tables = count_all_records(state.conn)

    if not tables:
        print("Database is already empty.")
        return

    print("\nCurrent database contents (rows per table):")
    for table, count in tables.items():
        print(f"  {table:<35} {count}")
    if summary:
        print("\nJobs by status:")
        for status, count in sorted(summary.items()):
            print(f"  {status:<35} {count}")
    print("\nThis will DELETE ALL records from the database.")
    print("Your processed output files in the output/ folder will NOT be touched.")

    if not args.yes:
        answer = input("\nType 'yes' to confirm full database reset: ").strip().lower()
        if answer != "yes":
            print("Cancelled.")
            return

    try:
        reset_database(state.conn)
    except sqlite3.OperationalError as e:
        print(f"\nNothing was deleted: {e}. The vector tables need sqlite-vec (pip install sqlite-vec).",
              file=sys.stderr)
        sys.exit(1)
    print("\nDatabase has been reset. Videos, jobs, keywords, artifacts, articles, "
          "search history and embeddings removed.")
    print("Run 'search' to start fresh.")


# ---------------------------------------------------------------------------
# check-llm
# ---------------------------------------------------------------------------

def cmd_check_llm(args) -> None:
    """Test LLM provider speed and GPU acceleration status."""
    import time
    from app.llm import get_provider, is_llm_available
    state = get_state()

    if not state.config.enable_llm_analysis:
        print("LLM analysis is disabled in config (enable_llm_analysis: false).")
        return

    provider_name = getattr(state.config, "llm_provider", "ollama")
    print(f"\nLLM provider: {provider_name}")

    if not is_llm_available(state.config):
        print(f"ERROR: Provider is not reachable. Is {provider_name} running?")
        if provider_name == "ollama":
            print("  Start with: ollama serve")
        elif provider_name == "lmstudio":
            print("  Start LM Studio and enable the local server.")
        return

    print("Provider is reachable. Running speed benchmark...")
    test_prompt = (
        "Count slowly from 1 to 30, one number per line. "
        "Output only the numbers, nothing else."
    )

    try:
        provider = get_provider(state.config)
        start = time.perf_counter()
        result = provider.generate(test_prompt, max_tokens=200)
        elapsed = time.perf_counter() - start
    except Exception as e:
        print(f"ERROR: Benchmark failed: {e}")
        return

    if not result:
        print("ERROR: Provider returned empty response.")
        return

    words = len(result.split())
    tps = words / elapsed if elapsed > 0 else 0

    print(f"\nResponse received in {elapsed:.1f}s  (~{tps:.0f} tokens/sec estimated)")
    print(f"Response length: {len(result)} chars")

    if tps >= 20:
        print("\nGPU acceleration is likely ACTIVE (>= 20 tok/s)")
    elif tps >= 8:
        print("\nModerate speed — GPU may be partially offloaded or you have a fast CPU.")
        print("In LM Studio: check GPU layers in Model Settings.")
    else:
        print("\nSlow speed — GPU offload may not be active.")
        print("In LM Studio: set GPU Layers to a high value (e.g. 40) in Model Settings,")
        print("then reload the model.")

    print(f"\nFirst 200 chars of response:\n{result[:200]}")


# ---------------------------------------------------------------------------
# grade-pending
# ---------------------------------------------------------------------------

def cmd_grade_pending(args) -> None:
    """Grade ungraded DISCOVERED videos via LLM (1–5) or hard-reject filter (0)."""
    from app.grader import grade_pending_videos
    state = get_state()
    limit = getattr(args, "limit", 50)

    if not state.config.enable_llm_analysis:
        print("LLM analysis is disabled (enable_llm_analysis: false).")
        return

    print(f"\nGrading up to {limit} ungraded video(s)...")
    counts = grade_pending_videos(state.conn, state.config, limit=limit)

    if not counts:
        print("No ungraded videos found.")
        return

    print("\nResults:")
    for grade in [5, 4, 3, 2, 1]:
        n = counts.get(f"grade_{grade}", 0)
        if n:
            print(f"  Grade {grade}: {n}")
    hard_rejects = counts.get("hard_reject", 0)
    failed = counts.get("failed", 0)
    if hard_rejects:
        print(f"  Rejected:  {hard_rejects}")
    if failed:
        print(f"  Failed:    {failed}")
    total = sum(counts.values())
    print(f"\nTotal graded: {total}")
    print("Run 'queue' to enqueue — high-grade videos will be processed first.")


# ---------------------------------------------------------------------------
# schedule-nightly / schedule-remove
# ---------------------------------------------------------------------------

def cmd_schedule_nightly(args) -> None:
    """Add a Windows Task Scheduler task for nightly processing."""
    import subprocess
    state = get_state()
    config_dir = state.config._base_dir
    start_time = getattr(args, "time", "00:30")

    # Validate HH:MM format
    parts = start_time.split(":")
    if len(parts) != 2 or not all(p.isdigit() for p in parts):
        print(f"Invalid time format: {start_time!r} — expected HH:MM", file=sys.stderr)
        sys.exit(1)

    # Create a .bat launcher so schtasks runs with the correct working directory
    bat_path = config_dir / "run_nightly.bat"
    bat_content = (
        "@echo off\n"
        f'cd /d "{config_dir}"\n'
        f'"{sys.executable}" -m app.main process-nightly >> "{config_dir / "nightly.log"}" 2>&1\n'
    )
    bat_path.write_text(bat_content, encoding="utf-8")
    print(f"Launcher created: {bat_path}")

    cmd = [
        "schtasks", "/create",
        "/tn", "VideoKnowledgeExtractorNightly",
        "/tr", f'"{bat_path}"',
        "/sc", "DAILY",
        "/st", start_time,
        "/f",  # overwrite if exists
    ]

    try:
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode == 0:
            print(f"\nScheduled: daily nightly processing at {start_time}")
            print(f"Log file: {config_dir / 'nightly.log'}")
            print("\nView in Task Scheduler > Task Scheduler Library > VideoKnowledgeExtractorNightly")
        else:
            err = result.stderr.strip() or result.stdout.strip()
            print(f"\nFailed to create scheduled task:\n{err}", file=sys.stderr)
            print("\nTry running this command as Administrator.", file=sys.stderr)
    except FileNotFoundError:
        print("schtasks.exe not found. This command requires Windows.", file=sys.stderr)
        sys.exit(1)


def cmd_schedule_remove(args) -> None:
    """Remove the VideoKnowledgeExtractorNightly scheduled task."""
    import subprocess
    cmd = [
        "schtasks", "/delete",
        "/tn", "VideoKnowledgeExtractorNightly",
        "/f",
    ]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode == 0:
            print("Scheduled task removed: VideoKnowledgeExtractorNightly")
        else:
            err = result.stderr.strip() or result.stdout.strip()
            print(f"Failed to remove task:\n{err}", file=sys.stderr)
            print("The task may not exist. Check Task Scheduler.", file=sys.stderr)
    except FileNotFoundError:
        print("schtasks.exe not found. This command requires Windows.", file=sys.stderr)
        sys.exit(1)


# ---------------------------------------------------------------------------
# serve
# ---------------------------------------------------------------------------

def cmd_serve(args) -> None:
    """Start the local web UI for browsing processed notes."""
    from app.server import run_server
    state = get_state()

    port = getattr(args, "port", 8765)
    no_browser = getattr(args, "no_browser", False)
    host = getattr(args, "host", "localhost")
    enable_queue_api = getattr(args, "enable_queue_api", False)
    try:
        run_server(state.config, port=port, open_browser=not no_browser,
                   host=host, enable_queue_api=enable_queue_api)
    except ValueError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(2)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _check_ytdlp() -> bool:
    from app.utils import check_ytdlp
    if not check_ytdlp():
        print(
            "yt-dlp is not installed or not in PATH.\n"
            "Install it with:  pip install yt-dlp\n"
            "Or:               winget install yt-dlp",
            file=sys.stderr,
        )
        return False
    return True


def _parse_sort_modes(raw: Optional[str]) -> Optional[list[str]]:
    """Parse --sort-modes 'relevance,upload_date' into a list, or None to use config default."""
    if not raw:
        return None
    valid = {"relevance", "upload_date", "view_count"}
    modes = [m.strip() for m in raw.split(",") if m.strip()]
    invalid = [m for m in modes if m not in valid]
    if invalid:
        print(f"Unknown sort mode(s): {invalid}. Valid: relevance, upload_date, view_count",
              file=sys.stderr)
        sys.exit(1)
    return modes or None


# ---------------------------------------------------------------------------
# Argument parser
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m app.main",
        description="Video Knowledge Extractor — extract structured knowledge from YouTube videos.",
    )
    parser.add_argument("--config", default=None, metavar="PATH", help="Path to config YAML (default: config.yaml)")
    sub = parser.add_subparsers(dest="command", required=True)

    # status
    sub.add_parser("status", help="Show queue status and dependency info")

    # search
    p_search = sub.add_parser("search", help="Search YouTube for a keyword")
    p_search.add_argument("--keyword", required=True, help="Keyword to search")
    p_search.add_argument("--limit", type=int, default=10,
                          help="Max new videos to add, across all search variants and sort modes")
    p_search.add_argument("--no-relevance-filter", dest="no_relevance_filter",
                          action="store_true", help="Bypass search relevance filtering")
    p_search.add_argument("--sort-modes", dest="sort_modes", default=None,
                          help="Comma-separated sort modes: relevance,upload_date,view_count")
    p_search.add_argument("--skip-recent-days", dest="skip_recent_days", type=int, default=None,
                          help="Skip if this keyword was searched within N days (0=always search, "
                               "default: search_skip_recent_days in the config)")

    # search-file
    p_sf = sub.add_parser("search-file", help="Search from a keywords file")
    p_sf.add_argument("--path", required=True, help="Path to keywords file (one per line)")
    p_sf.add_argument("--limit-per-keyword", type=int, default=10, dest="limit_per_keyword")
    p_sf.add_argument("--no-relevance-filter", dest="no_relevance_filter",
                      action="store_true", help="Bypass search relevance filtering")
    p_sf.add_argument("--sort-modes", dest="sort_modes", default=None,
                      help="Comma-separated sort modes: relevance,upload_date,view_count")
    p_sf.add_argument("--skip-recent-days", dest="skip_recent_days", type=int, default=None,
                      help="Skip if this keyword was searched within N days (0=always search, "
                           "default: search_skip_recent_days in the config)")

    # queue
    p_queue = sub.add_parser("queue", help="Enqueue discovered videos for processing")
    p_queue.add_argument("--limit", type=int, default=50)
    p_queue.add_argument("--include-not-useful", dest="include_not_useful",
                         action="store_true",
                         help="Also enqueue videos marked not-useful by AI/manual review")

    # process
    p_proc = sub.add_parser("process", help="Process queued jobs")
    p_proc.add_argument("--limit", type=int, default=1)
    p_proc.add_argument("--video-id", dest="video_id", default=None)
    p_proc.add_argument("--workers", type=int, default=1,
                        help="Number of parallel workers (default: 1)")
    p_proc.add_argument("--requeue-interrupted", dest="requeue_interrupted", action="store_true",
                        help="First requeue every job marked as in progress. Only use this when "
                             "no other worker is running")

    # process-nightly
    sub.add_parser("process-nightly", help="Run in nightly mode (respects time window)")

    # retry-failed
    p_retry = sub.add_parser("retry-failed", help="Re-queue failed jobs")
    p_retry.add_argument("--limit", type=int, default=10)

    # clean-cache
    sub.add_parser("clean-cache", help="Remove old temporary media files")

    # search-notes
    p_sn = sub.add_parser("search-notes", help="Search processed notes")
    p_sn.add_argument("query", help="Search query")
    p_sn.add_argument("--limit", type=int, default=10)

    # ask-notes
    p_ask = sub.add_parser("ask-notes", help="Ask a question answered from your notes + external sources (RAG)")
    p_ask.add_argument("question", help="Question to answer")

    # chat
    p_chat = sub.add_parser("chat", help="Interactive multi-turn chat with LLM + knowledge base context")
    p_chat.add_argument("--host", metavar="HOST", help="Host alias, from VKE_HOST_<NAME> in .env")

    # eval-qa
    p_eval = sub.add_parser("eval-qa", help="Run the golden Q&A set through the real ask-notes path and score answers")
    p_eval.add_argument("--set", default="tests/eval/golden_questions.yaml", help="Path to golden question set YAML")
    p_eval.add_argument("--tag", default="", help="Run label (e.g. the lever being tested), stored in the report")
    p_eval.add_argument("--limit", type=int, default=None, help="Only run the first N questions (smoke test)")
    p_eval.add_argument("--judge-samples", type=int, default=3, dest="judge_samples", help="LLM-judge samples per question (median taken)")
    p_eval.add_argument("--no-judge", action="store_true", dest="no_judge", help="Skip the LLM judge (deterministic checks only, faster)")

    # eval-chat
    p_evalc = sub.add_parser("eval-chat", help="Run multi-turn golden chat scenarios through the real chat path and score answers")
    p_evalc.add_argument("--set", default="tests/eval/golden_chat_scenarios.yaml", help="Path to golden chat scenario set YAML")
    p_evalc.add_argument("--tag", default="", help="Run label (e.g. the lever being tested), stored in the report")
    p_evalc.add_argument("--limit", type=int, default=None, help="Only run the first N scenarios (smoke test)")
    p_evalc.add_argument("--judge-samples", type=int, default=3, dest="judge_samples", help="LLM-judge samples per turn (median taken)")
    p_evalc.add_argument("--no-judge", action="store_true", dest="no_judge", help="Skip the LLM judge (deterministic checks only, faster)")

    # benchmark
    p_bench = sub.add_parser("benchmark", help="Run a prompt against multiple Ollama models and save responses as files")
    p_bench.add_argument("prompt", nargs="?", help="Prompt text (or use --prompt-file)")
    p_bench.add_argument("--prompt-file", help="Read prompt from this file instead")
    p_bench.add_argument("--models", nargs="+", required=True, metavar="MODEL", help="Model names e.g. llama3.1:8b gemma3:12b")
    p_bench.add_argument("--pull", action="store_true", help="Pull models not yet downloaded before running")
    p_bench.add_argument("--max-tokens", type=int, default=1024, dest="max_tokens")
    p_bench.add_argument("--host", metavar="HOST", help="Host alias, from VKE_HOST_<NAME> in .env")

    # embed-notes
    p_emb = sub.add_parser("embed-notes", help="Generate/backfill vector embeddings for processed notes")
    p_emb.add_argument("--limit", type=int, default=100)

    # embed-chunks
    p_embc = sub.add_parser("embed-chunks",
                            help="Generate/backfill chunk-level embeddings (for retrieval_granularity: chunk)")
    p_embc.add_argument("--limit", type=int, default=100)
    p_embc.add_argument("--source", choices=["index", "notes"], default="index",
                        help="Text to chunk: 'index' = knowledge_index full text (transcript+notes), "
                             "'notes' = curated summary/key_points files only")

    # reindex-all
    p_ri = sub.add_parser("reindex-all",
                          help="Scan output folder and index any videos missing from the search index (e.g. copied from another machine)")
    p_ri.add_argument("--limit", type=int, default=None,
                      help="Max videos to index in this run (default: all missing)")

    # fetch-wiki
    p_fw = sub.add_parser("fetch-wiki", help="Fetch Wikipedia articles into the knowledge base")
    p_fw.add_argument("--topic", required=True, help="Topic to search on Wikipedia")
    p_fw.add_argument("--limit", type=int, default=5, help="Max articles to fetch (default: 5)")
    p_fw.add_argument("--lang", default="en", help="Wikipedia language code (default: en)")

    # fetch-papers
    p_fp = sub.add_parser("fetch-papers", help="Fetch scientific papers from PubMed / Semantic Scholar")
    p_fp.add_argument("--topic", required=True, help="Topic to search")
    p_fp.add_argument("--limit", type=int, default=10, help="Max papers per source (default: 10)")
    p_fp.add_argument("--source", default="all",
                      choices=["all", "pubmed", "semantic_scholar"],
                      help="Which source to query (default: all)")

    # list-sources
    p_ls = sub.add_parser("list-sources", help="List external articles/papers stored in the DB")
    p_ls.add_argument("--limit", type=int, default=10, help="Max recent entries to show (default: 10)")

    # process-local
    p_local = sub.add_parser("process-local", help="Process a local video/audio file")
    p_local.add_argument("--file", required=True, help="Path to local file")

    # classify-pending
    p_cls = sub.add_parser("classify-pending",
                           help="Run LLM usefulness classification on unclassified videos")
    p_cls.add_argument("--limit", type=int, default=None,
                       help="Max videos to classify (default: ai_relevance.max_per_run, 50)")
    p_cls.add_argument("--category", default=None, help="Only classify videos in this category")

    # mark-useful
    p_mu = sub.add_parser("mark-useful",
                          help="Manually mark video(s) as useful (overrides AI verdict)")
    p_mu.add_argument("video_id", nargs="+", help="Video ID(s) to mark")
    p_mu.add_argument("--reason", default=None, help="Optional note explaining the override")

    # mark-not-useful
    p_mnu = sub.add_parser("mark-not-useful",
                           help="Manually mark video(s) as not useful (overrides AI verdict, "
                                "excludes from queue/process)")
    p_mnu.add_argument("video_id", nargs="+", help="Video ID(s) to mark")
    p_mnu.add_argument("--reason", default=None, help="Optional note explaining the override")

    # list-queue
    p_lq = sub.add_parser("list-queue", help="List videos in the queue")
    p_lq.add_argument("--status", default=None,
                      help="Comma-separated status filter (default: DISCOVERED,QUEUED)")
    p_lq.add_argument("--keyword", default=None, help="Filter by discovery keyword")
    p_lq.add_argument("--category", default=None, help="Filter by category name")
    p_lq.add_argument("--relevance", default=None,
                      help="Filter by relevance: useful, not_useful, unclassified, all")
    p_lq.add_argument("--limit", type=int, default=50)
    p_lq.add_argument("--offset", type=int, default=0)

    # list-categories
    sub.add_parser("list-categories", help="Show configured categories and their video counts")

    # set-category
    p_sc = sub.add_parser("set-category", help="Manually assign a category to video(s)")
    p_sc.add_argument("--category", default=None,
                      help="Category name (omit to clear/uncategorize)")
    p_sc.add_argument("video_id", nargs="+", help="Video ID(s) to update")

    # remove
    p_remove = sub.add_parser("remove", help="Remove specific video(s) from the DB by video_id")
    p_remove.add_argument("video_id", nargs="+", help="One or more video IDs to remove")
    p_remove.add_argument("--include-done", dest="include_done", action="store_true",
                          help="Also remove DONE_* jobs (normally protected)")

    # remove-keyword
    p_rk = sub.add_parser("remove-keyword",
                           help="Remove all queued videos discovered via a keyword")
    p_rk.add_argument("--keyword", required=True, help="The search keyword to purge")
    p_rk.add_argument("--include-done", dest="include_done", action="store_true",
                      help="Also remove DONE_* jobs")
    p_rk.add_argument("--yes", "-y", action="store_true", help="Skip confirmation prompt")

    # purge-status
    p_ps = sub.add_parser("purge-status", help="Bulk-remove all videos with a given job status")
    p_ps.add_argument("status", help="Status to purge (e.g. DISCOVERED, FAILED)")
    p_ps.add_argument("--yes", "-y", action="store_true", help="Skip confirmation prompt")

    # reset-db
    p_reset = sub.add_parser("reset-db", help="Wipe entire database (output files kept)")
    p_reset.add_argument("--yes", "-y", action="store_true", help="Skip confirmation prompt")

    # export
    p_exp = sub.add_parser("export", help="Export processed notes to Markdown files")
    p_exp_group = p_exp.add_mutually_exclusive_group()
    p_exp_group.add_argument(
        "--output-dir", dest="output_dir", default=None,
        help="Directory to write one .md file per video (default: output/export/)",
    )
    p_exp_group.add_argument(
        "--single-file", dest="single_file", default=None,
        help="Write all notes into one combined Markdown file at this path",
    )

    # check-llm
    sub.add_parser("check-llm", help="Test LLM provider speed and GPU acceleration status")

    # grade-pending
    p_grade = sub.add_parser("grade-pending", help="Grade ungraded videos 1-5 via LLM (sets processing priority)")
    p_grade.add_argument("--limit", type=int, default=50, help="Max videos to grade (default: 50)")

    # schedule-nightly
    p_sn = sub.add_parser(
        "schedule-nightly",
        help="Add a Windows Task Scheduler task for nightly processing",
    )
    p_sn.add_argument(
        "--time", default="00:30",
        help="Daily start time in HH:MM format (default: 00:30)",
    )

    # schedule-remove
    sub.add_parser(
        "schedule-remove",
        help="Remove the VideoKnowledgeExtractorNightly scheduled task",
    )

    # serve
    p_serve = sub.add_parser("serve", help="Start the web UI for browsing notes")
    p_serve.add_argument("--port", type=int, default=8765, help="Port to listen on (default: 8765)")
    p_serve.add_argument("--no-browser", dest="no_browser", action="store_true",
                         help="Do not open a browser tab automatically")
    p_serve.add_argument("--host", default="localhost",
                         help="Bind address (default: localhost, local-only). 0.0.0.0 shows the "
                              "notes to everyone on the network; there is no login.")
    p_serve.add_argument("--enable-queue-api", dest="enable_queue_api", action="store_true",
                         help="Expose POST /api/claim-job, POST /api/complete-job, GET "
                              "/api/queue-status, so a worker can pull jobs over HTTP. Off by "
                              "default and only allowed on localhost, because it has no login; "
                              "use an SSH tunnel to reach it from another machine.")

    return parser


COMMAND_MAP = {
    "status": cmd_status,
    "search": cmd_search,
    "search-file": cmd_search_file,
    "queue": cmd_queue,
    "process": cmd_process,
    "process-nightly": cmd_process_nightly,
    "retry-failed": cmd_retry_failed,
    "clean-cache": cmd_clean_cache,
    "search-notes": cmd_search_notes,
    "ask-notes": cmd_ask_notes,
    "chat": cmd_chat,
    "eval-qa": cmd_eval_qa,
    "eval-chat": cmd_eval_chat,
    "benchmark": cmd_benchmark,
    "embed-notes": cmd_embed_notes,
    "embed-chunks": cmd_embed_chunks,
    "reindex-all": cmd_reindex_all,
    "fetch-wiki": cmd_fetch_wiki,
    "fetch-papers": cmd_fetch_papers,
    "list-sources": cmd_list_sources,
    "process-local": cmd_process_local,
    "classify-pending": cmd_classify_pending,
    "mark-useful": cmd_mark_useful,
    "mark-not-useful": cmd_mark_not_useful,
    "list-queue": cmd_list_queue,
    "list-categories": cmd_list_categories,
    "set-category": cmd_set_category,
    "remove": cmd_remove,
    "remove-keyword": cmd_remove_keyword,
    "purge-status": cmd_purge_status,
    "reset-db": cmd_reset_db,
    "export": cmd_export,
    "check-llm": cmd_check_llm,
    "grade-pending": cmd_grade_pending,
    "schedule-nightly": cmd_schedule_nightly,
    "schedule-remove": cmd_schedule_remove,
    "serve": cmd_serve,
}


def main():
    parser = build_parser()
    args = parser.parse_args()
    try:
        get_state(args.config)
    except FileNotFoundError as e:
        parser.error(str(e))
    fn = COMMAND_MAP.get(args.command)
    if fn:
        fn(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
