#!/usr/bin/env python3
"""
Offline demo: no YouTube, no GPU, no LLM, no network.

Copies the invented corpus in examples/demo_corpus/ to demo_run/ (git-ignored),
indexes it with the real indexer, and then uses the real search, retrieval and
scoring code on it.

    python scripts/demo.py
    python scripts/demo.py --reset    # delete demo_run/ and build it again

Without an embedding model only the keyword half (SQLite FTS5) of the hybrid
search can run. The script says how to add the vector half with Ollama.
"""
from __future__ import annotations

import argparse
import logging
import shutil
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from app.config import load_config
from app.db import init_db, transaction
from app.eval import score_answer
from app.indexer import reindex_from_output, search_knowledge
from app.retrieval import gather_context
from app.utils import global_index_filename

CORPUS = ROOT / "examples" / "demo_corpus"
RUN_DIR = ROOT / "demo_run"
QUESTIONS = ROOT / "tests" / "eval" / "golden_questions.yaml"
MARKER = ".created-by-demo"  # only a folder with this file is ever deleted

DEMO_CONFIG = """\
# Written by scripts/demo.py. Paths are relative to this folder.
output_dir: output
temp_dir: temp
database_path: demo.sqlite
retrieval_granularity: chunk
qa_chunk_max_distance: 0.7
qa_chunk_content: notes
ask_notes_top_k: 3
ignore_environment: true   # not .env or VKE_* variables, so these commands never reach real data
"""


def prepare_run_dir(run_dir: Path, reset: bool) -> None:
    """Create run_dir. Never deletes a folder without being asked, or one this script did not make."""
    if run_dir.exists():
        if not (run_dir / MARKER).is_file():
            sys.exit(f"{run_dir} exists, but this script did not create it. Move or rename it first.")
        if not reset:
            sys.exit(f"{run_dir} already exists. Use --reset to delete it, including anything you "
                     f"saved there, and build it again.")
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True)
    (run_dir / MARKER).write_text("scripts/demo.py --reset deletes this folder.\n", encoding="utf-8")


def build(run_dir: Path, reset: bool = False):
    """Create a fresh demo_run/ and index the corpus. Returns (config, conn, fts5)."""
    prepare_run_dir(run_dir, reset)
    shutil.copytree(CORPUS, run_dir / "output", ignore=shutil.ignore_patterns("README.md"))
    cfg_path = run_dir / "config.yaml"
    cfg_path.write_text(DEMO_CONFIG, encoding="utf-8")

    cfg = load_config(str(cfg_path))
    conn, fts5 = init_db(cfg.database_file)
    reindex_from_output(
        conn, fts5, cfg.output_path, cfg.output_path / global_index_filename(),
        retrieval_granularity=cfg.retrieval_granularity,
    )
    # Real runs get a job row from `search`/`queue`. Add them here so that `status`,
    # `export` and the web UI's front page also have something to show.
    with transaction(conn):
        conn.execute(
            "INSERT OR IGNORE INTO jobs (video_id, status) "
            "SELECT video_id, 'DONE_HIGH_CONFIDENCE' FROM knowledge_index"
        )
    return cfg, conn, fts5


def main() -> int:
    parser = argparse.ArgumentParser(description="Offline demo on an invented corpus.")
    parser.add_argument("--reset", action="store_true",
                        help="delete the demo_run/ folder from an earlier run first")
    args = parser.parse_args()

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    cfg, conn, fts5 = build(RUN_DIR, reset=args.reset)

    folders = len(list(CORPUS.rglob("metadata.json")))
    indexed = conn.execute("SELECT COUNT(*) FROM knowledge_index").fetchone()[0]
    print("1. Index")
    print(f"   {folders} video folders, {indexed} indexed, {folders - indexed} skipped (music only, no speech)")

    print("\n2. Keyword search in the notes (what `search-notes` does)")
    for query in ("waxworm storage temperature", "cricket ventilation"):
        print(f"   {query!r}")
        for r in search_knowledge(conn, fts5, query, limit=2):
            snippet = " ".join(r["text"].split())[:90]
            print(f"     {r['video_id']}  {r['title']}: {snippet}...")

    print("\n3. Retrieval check on the example questions (keyword half only, top 3)")
    entries = yaml.safe_load(QUESTIONS.read_text(encoding="utf-8"))
    recalls = []
    for e in entries:
        if not e["expected_video_ids"]:
            continue
        ctx = gather_context(conn, False, cfg, e["question"], fts5_available=fts5)
        result = score_answer(e, "", "\n".join(ctx.parts), ctx.video_ids)
        recalls.append(result.retrieval_recall)
        print(f"   recall {result.retrieval_recall:.2f}  {e['id']}")
    print(f"   mean {sum(recalls) / len(recalls):.2f} over {len(recalls)} questions. "
          f"This corpus is tiny, so the number shows the format, not quality.")

    print("\n4. Fabrication check (hand-written answers, no LLM)")
    trap = next(e for e in entries if e["id"] == "mealworm-protein-trap-08")
    ctx = gather_context(conn, False, cfg, trap["question"], fts5_available=fts5)
    print(f"   Q: {trap['question']}  (the notes give no figure)")
    for answer, comment in (
        ("The notes call mealworms rich in protein but do not give a percentage.", ""),
        ("Mealworms are about 55% protein.", ""),
        ("Mealworms are about 50% protein.",
         "  <- a miss: 50 is in a cricket note about humidity, and the check only compares numbers"),
    ):
        r = score_answer(trap, answer, "\n".join(ctx.parts), ctx.video_ids)
        verdict = f"rejected, not in the notes: {r.unsupported_numbers}" if r.hard_fail else "accepted"
        print(f"   A: {answer}\n      {verdict}{comment}")
    conn.close()

    print("""
Next, on the same data:
   python -m app.main --config demo_run/config.yaml search-notes "locust egg pods"
   python -m app.main --config demo_run/config.yaml serve
With Ollama running (ollama pull nomic-embed-text, ollama pull llama3.1:8b):
   python -m app.main --config demo_run/config.yaml embed-chunks --source notes
   python -m app.main --config demo_run/config.yaml ask-notes "How long do locust egg pods take to hatch?"
   python -m app.main --config demo_run/config.yaml eval-qa""")
    return 0


if __name__ == "__main__":
    sys.exit(main())
