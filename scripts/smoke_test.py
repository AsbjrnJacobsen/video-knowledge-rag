#!/usr/bin/env python3
"""
Smoke test for Video Knowledge Extractor.
Verifies that core components initialize and function correctly
without requiring external tools (yt-dlp, ffmpeg, Ollama).
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

# Make sure we can import from project root
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

PASS = "✓"
FAIL = "✗"
WARN = "⚠"

results: list[tuple[str, bool, str]] = []


def check(name: str, fn) -> bool:
    try:
        fn()
        results.append((name, True, ""))
        print(f"  {PASS} {name}")
        return True
    except Exception as e:
        results.append((name, False, str(e)))
        print(f"  {FAIL} {name}: {e}")
        return False


def main():
    print("\n=== Video Knowledge Extractor Smoke Test ===\n")

    with tempfile.TemporaryDirectory() as tmpdir:
        tmppath = Path(tmpdir)

        # 1. Config loads
        print("[1] Config loading")

        def test_config():
            # Write a temp config
            cfg_file = tmppath / "config.yaml"
            cfg_file.write_text(
                f"output_dir: {tmppath}/output\n"
                f"temp_dir: {tmppath}/temp\n"
                f"database_path: {tmppath}/data/test.sqlite\n",
                encoding="utf-8",
            )
            from app.config import load_config
            cfg = load_config(str(cfg_file), env={})
            assert cfg.output_dir
            assert cfg.max_video_duration_minutes == 90
            assert cfg.output_path.exists()

        check("Config loads from YAML", test_config)

        # 2. Database initializes
        print("\n[2] Database initialization")

        def test_db():
            from app.config import load_config
            from app.db import init_db, get_video_count, get_status_counts

            cfg_file = tmppath / "config.yaml"
            cfg = load_config(str(cfg_file), env={})
            conn, fts5 = init_db(cfg.database_file)
            assert conn is not None
            count = get_video_count(conn)
            assert count == 0
            counts = get_status_counts(conn)
            assert isinstance(counts, dict)
            conn.close()

        check("Database initializes", test_db)

        def test_search():
            from app.db import init_db
            from app.indexer import search_knowledge

            conn, fts5 = init_db(tmppath / "data" / "search_test.sqlite")
            conn.execute("INSERT INTO videos (video_id, title) VALUES ('v1', 'Mealworm bin')")
            conn.execute("INSERT INTO knowledge_index (video_id, title, channel, text) "
                         "VALUES ('v1', 'Mealworm bin', 'Demo', 'Add carrot slices for moisture.')")
            conn.commit()
            # LIKE always works; FTS5 only if this Python's SQLite was built with it
            for use_fts5 in ([True, False] if fts5 else [False]):
                hits = [r["video_id"] for r in search_knowledge(conn, use_fts5, "carrot")]
                assert hits == ["v1"], f"fts5={use_fts5}: expected v1, got {hits}"
                assert not search_knowledge(conn, use_fts5, "locust"), f"fts5={use_fts5}: false hit"
            conn.close()

        check("Search finds an indexed note (FTS5 and LIKE)", test_search)

        # 3. Safe filename works
        print("\n[3] Filename utilities")

        def test_safe_filename():
            from app.utils import safe_filename, safe_folder_name
            assert safe_filename("Hello World") == "Hello World"
            assert safe_filename("") == "untitled"
            result = safe_filename('test<>:"/\\|?*name')
            for c in '<>:"/\\|?*':
                assert c not in result
            folder = safe_folder_name("abc123", "Python Tutorial")
            assert "abc123" in folder

        check("safe_filename basic cases", test_safe_filename)

        # 4. Queue/dedup logic with fake data
        print("\n[4] Queue and deduplication")

        def test_dedup():
            from app.db import init_db
            from app.discovery import _upsert_video, _record_keyword
            from app.queue_manager import enqueue_discovered

            db_path = tmppath / "data" / "dedup_test.sqlite"
            db_path.parent.mkdir(parents=True, exist_ok=True)
            conn, _ = init_db(db_path)

            class FakeCfg:
                max_videos_per_keyword = 25

            item = {
                "id": "testvid001",
                "title": "Test Video",
                "channel": "Test Channel",
                "duration": 300,
                "url": "https://youtube.com/watch?v=testvid001",
            }

            added1 = _upsert_video(conn, item, FakeCfg())
            added2 = _upsert_video(conn, item, FakeCfg())
            assert added1 is True
            assert added2 is False

            _record_keyword(conn, "testvid001", "python")
            _record_keyword(conn, "testvid001", "python")  # duplicate
            kw_count = conn.execute(
                "SELECT COUNT(*) FROM video_keywords WHERE video_id='testvid001'"
            ).fetchone()[0]
            assert kw_count == 1  # deduplicated

            enqueued = enqueue_discovered(conn, limit=10)
            assert enqueued == 1

            conn.close()

        check("Deduplication works correctly", test_dedup)

        # 5. Strategy selector
        print("\n[5] Strategy selection")

        def test_strategy():
            from app.captions import CaptionInfo
            from app.strategy import (
                classify_video_type, select_strategy,
                VideoType, ProcessingStrategy,
            )

            class FakeCfg:
                max_video_duration_minutes = 90
                run_whisper_if_only_auto_captions = True
                download_audio_fallback = True
                download_video_for_screenshots = True

            vt = classify_video_type("Python Tutorial", "Learn Python programming")
            assert vt == VideoType.CODING_TUTORIAL

            info = CaptionInfo(has_manual=True)
            decision = select_strategy(300, info, VideoType.LECTURE, FakeCfg())
            assert decision.strategy == ProcessingStrategy.CAPTIONS_FIRST
            assert not decision.should_skip

            # Too long
            decision2 = select_strategy(99999, info, VideoType.LECTURE, FakeCfg())
            assert decision2.should_skip

        check("Strategy selector works", test_strategy)

        # 6. Optional dependency checks don't crash
        print("\n[6] Optional dependency checks")

        def test_dep_checks():
            from app.utils import (
                check_ytdlp, check_ffmpeg, check_faster_whisper,
                check_ollama, get_dependency_status,
            )
            # These should return bool, not raise
            assert isinstance(check_ytdlp(), bool)
            assert isinstance(check_ffmpeg(), bool)
            assert isinstance(check_faster_whisper(), bool)
            assert isinstance(check_ollama(), bool)
            deps = get_dependency_status()
            assert isinstance(deps, dict)
            assert "yt-dlp" in deps

        check("Optional dependency checks return bool (no crash)", test_dep_checks)

        # 7. VTT parsing
        print("\n[7] VTT parsing")

        def test_vtt_parsing():
            from app.utils import vtt_to_markdown

            sample_vtt = """WEBVTT

00:00:01.000 --> 00:00:04.000
Hello and welcome to this tutorial.

00:00:04.500 --> 00:00:08.000
Today we're going to learn about Python decorators.

00:00:04.500 --> 00:00:08.000
Today we're going to learn about Python decorators.
"""
            result = vtt_to_markdown(sample_vtt)
            assert "Hello and welcome" in result
            assert "Python decorators" in result
            # Should deduplicate repeated lines
            assert result.count("Python decorators") == 1

        check("VTT to markdown conversion", test_vtt_parsing)

        # 8. Notes / confidence scoring
        print("\n[8] Notes and confidence scoring")

        def test_confidence():
            from app.notes import compute_confidence_score, determine_done_status
            score = compute_confidence_score(
                has_manual_captions=True,
                has_auto_captions=False,
                has_whisper=False,
                has_llm_notes=True,
                has_screenshots=False,
                transcript_length=6000,
            )
            assert 0.0 <= score <= 1.0

            status = determine_done_status(
                confidence_score=0.0,
                has_transcript=False,
                has_llm=False,
                has_screenshots_required=False,
                has_screenshots=False,
                warnings=[],
            )
            assert status == "FAILED"

        check("Confidence scoring and status determination", test_confidence)

        # 9. Nightly window logic
        print("\n[9] Nightly window logic")

        def test_nightly_window():
            from app.nightly import _in_night_window, _parse_time

            class NightCfg:
                night_window_start = "00:00"
                night_window_end = "06:00"

            # Parse time
            h, m = _parse_time("23:30")
            assert h == 23 and m == 30

            # Just test that the function runs without error
            result = _in_night_window(NightCfg())
            assert isinstance(result, bool)

        check("Nightly window function runs correctly", test_nightly_window)

    # Summary
    print("\n=== Results ===")
    passed = sum(1 for _, ok, _ in results if ok)
    failed = sum(1 for _, ok, _ in results if not ok)
    print(f"  Passed: {passed}")
    print(f"  Failed: {failed}")

    if failed:
        print("\nFailed checks:")
        for name, ok, err in results:
            if not ok:
                print(f"  {FAIL} {name}: {err}")
        sys.exit(1)
    else:
        print(f"\n{PASS} All smoke tests passed!\n")
        sys.exit(0)


if __name__ == "__main__":
    main()
