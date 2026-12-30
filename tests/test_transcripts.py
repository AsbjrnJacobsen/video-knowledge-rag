"""Captions, resume and transcript formats. yt-dlp, Whisper and the models are replaced."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from app import captions, processor
from app.config import Config
from app.db import init_db
from app.strategy import ProcessingStrategy
from app.transcription import _write_whisper_output, _write_whisper_output_cpp, generate_clean_transcript
from app.utils import vtt_to_markdown


class TestCaptionLanguage(unittest.TestCase):
    def _requested(self, subtitles, automatic):
        """{track type: language} that download_captions asks yt-dlp for."""
        requested = {}

        def run(cmd, **_):
            if "--dump-json" in cmd:
                data = {"subtitles": dict.fromkeys(subtitles, []), "automatic_captions": dict.fromkeys(automatic, [])}
                return SimpleNamespace(stdout=json.dumps(data), stderr="", returncode=0)
            kind = "auto" if "--write-auto-subs" in cmd else "manual"
            requested[kind] = cmd[cmd.index("--sub-lang") + 1]
            return SimpleNamespace(stdout="", stderr="", returncode=0)

        with tempfile.TemporaryDirectory() as tmp, patch.object(captions.subprocess, "run", run):
            info = captions.inspect_captions("https://example.com/v")
            captions.download_captions("https://example.com/v", Path(tmp), info)
        return requested

    def test_each_track_type_gets_a_language_it_has(self):
        self.assertEqual(self._requested(["es"], ["en", "es"]), {"manual": "es", "auto": "en"})

    def test_english_is_preferred_when_available(self):
        self.assertEqual(self._requested(["es", "en-GB"], ["de", "en"]), {"manual": "en-GB", "auto": "en"})

    def test_live_chat_is_not_a_subtitle(self):
        self.assertEqual(self._requested(["live_chat"], ["en"]), {"auto": "en"})


class TestResumeCaptions(unittest.TestCase):
    def test_restored_captions_are_still_converted_and_registered(self):
        with tempfile.TemporaryDirectory() as tmp:
            conn, _ = init_db(Path(tmp) / "test.sqlite")
            conn.execute("INSERT INTO videos (video_id, title) VALUES ('v', 'T')")
            conn.commit()
            vtt = Path(tmp) / "captions" / "captions_manual.en.vtt"
            vtt.parent.mkdir()
            vtt.write_text("WEBVTT\n\n00:00:01.000 --> 00:00:03.000\nHello there\n", encoding="utf-8")
            ctx = processor._Ctx(conn=conn, config=Config(), fts5_available=True, vec_available=False, job_id=1,
                                 video_id="v", started_at="", output_dir=Path(tmp),
                                 caption_info=captions.CaptionInfo(has_manual=True))
            processor._restore_existing_outputs(ctx)
            with patch.object(processor, "download_captions") as download:
                processor._step_download_captions(ctx)
            types = {r[0] for r in conn.execute("SELECT artifact_type FROM artifacts")}
            text = ctx.transcript_paths["manual"].read_text(encoding="utf-8")
            conn.close()
        download.assert_not_called()
        self.assertIn("Hello there", text)
        self.assertEqual(types, {"captions_manual", "transcript_manual"})


class TestAudioWhenCaptionsFail(unittest.TestCase):
    def _audio_is_used(self, caption_text):
        """Whether audio is downloaded for a video that lists manual captions."""
        with tempfile.TemporaryDirectory() as tmp:
            ctx = processor._Ctx(conn=None, config=Config(), fts5_available=True, vec_available=False, job_id=1,
                                 video_id="v", started_at="", output_dir=Path(tmp), source_type="youtube",
                                 strategy_decision=SimpleNamespace(strategy=ProcessingStrategy.CAPTIONS_FIRST))
            if caption_text:
                path = Path(tmp) / "transcript_youtube_manual.md"
                path.write_text(caption_text, encoding="utf-8")
                ctx.transcript_paths["manual"] = path
            with patch.object(processor, "check_whisper_backend", return_value=True), \
                 patch.object(processor, "update_job_status"), \
                 patch.object(processor, "download_audio", return_value=None) as download:
                processor._step_transcribe_audio(ctx)
        return download.called

    def test_audio_is_only_used_when_no_caption_could_be_read(self):
        self.assertTrue(self._audio_is_used(None))     # listed, but the download failed
        self.assertTrue(self._audio_is_used("# T\n"))  # downloaded, but empty
        self.assertFalse(self._audio_is_used("words that were spoken " * 10))


class TestNotesProvider(unittest.TestCase):
    def test_notes_do_not_depend_on_the_question_server(self):
        cfg = Config(llm_provider="ollama", notegen_provider="lmstudio")
        with tempfile.TemporaryDirectory() as tmp:
            transcript = Path(tmp) / "t.md"
            transcript.write_text("text", encoding="utf-8")
            ctx = processor._Ctx(conn=None, config=cfg, fts5_available=True, vec_available=False, job_id=1,
                                 video_id="v", started_at="", output_dir=Path(tmp), clean_transcript_path=transcript)
            with patch.object(processor, "update_job_status"), \
                 patch("app.llm.OllamaProvider.is_available", return_value=False), \
                 patch("app.llm.LMStudioProvider.is_available", return_value=True), \
                 patch.object(processor, "generate_notes", return_value={}) as generate:
                processor._step_llm_notes(ctx)
        generate.assert_called_once()
        self.assertEqual(ctx.warnings, [])


class TestNoNotes(unittest.TestCase):
    def _warnings(self, transcript):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "t.md"
            path.write_text(transcript, encoding="utf-8")
            ctx = processor._Ctx(conn=None, config=Config(), fts5_available=True, vec_available=False, job_id=1,
                                 video_id="v", started_at="", output_dir=Path(tmp), clean_transcript_path=path)
            with patch.object(processor, "update_job_status"), \
                 patch.object(processor, "is_notegen_available", return_value=True), \
                 patch.object(processor, "generate_notes", return_value={"summary": None}):
                processor._step_llm_notes(ctx)
        return ctx.warnings

    def test_a_model_that_gives_no_notes_is_reported(self):
        """The job used to end as DONE_HIGH_CONFIDENCE without notes and without a warning."""
        self.assertEqual(len(self._warnings("words that were spoken " * 300)), 1)
        self.assertEqual(self._warnings("[MUSIC PLAYING] " * 20), [])  # nothing was said, so no notes are right


class TestResumeFolder(unittest.TestCase):
    def test_a_job_goes_on_in_the_folder_it_started_in(self):
        """A new title or category gave a new folder, so everything was made again."""
        with tempfile.TemporaryDirectory() as tmp:
            conn, _ = init_db(Path(tmp) / "test.sqlite")
            conn.execute("INSERT INTO videos (video_id, title) VALUES ('v', 'T')")
            conn.commit()
            cfg = Config(output_dir="output", _base_dir=Path(tmp))
            folders = []
            for title, category in (("T", None), ("New title", "Mealworms")):
                ctx = processor._Ctx(conn=conn, config=cfg, fts5_available=True, vec_available=False, job_id=1,
                                     video_id="v", started_at="", title=title, category=category)
                processor._step_create_output_dir(ctx)
                folders.append(ctx.output_dir)
            conn.close()
        self.assertEqual(folders[0], folders[1])


class TestInterruptedTranscription(unittest.TestCase):
    def _segments(self, fail):
        for i in range(5):
            yield SimpleNamespace(start=i, t0=i * 100, text="words that were heard")
        if fail:
            raise RuntimeError("cut off")

    def test_half_a_transcript_is_not_mistaken_for_a_finished_one(self):
        writers = {
            "faster-whisper": lambda out, segments: _write_whisper_output(out, segments, "en", 1.0),
            "whisper.cpp": _write_whisper_output_cpp,
        }
        for name, write in writers.items():
            with self.subTest(name), tempfile.TemporaryDirectory() as tmp:
                out = Path(tmp)
                self.assertIsNone(write(out, self._segments(fail=True)))
                self.assertEqual([p for p in out.rglob("*") if p.is_file()], [])

                done = write(out, self._segments(fail=False))
                complete = done.read_text(encoding="utf-8")
                self.assertEqual([p for p in out.rglob("*") if p.is_file()], [done])
                write(out, self._segments(fail=True))  # a failed second run keeps the good one
                self.assertEqual(done.read_text(encoding="utf-8"), complete)


class TestInterruptedCleaning(unittest.TestCase):
    def test_half_a_clean_transcript_is_not_left_behind(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "transcripts" / "transcript_youtube_manual.md"
            source.parent.mkdir()
            source.write_text("words that were spoken\n" * 20, encoding="utf-8")
            # Not text, so the last write fails after the heading has been written.
            with patch("app.transcription._clean_transcript_text", return_value=b"x"), self.assertRaises(TypeError):
                generate_clean_transcript(Path(tmp), {})
            self.assertEqual([p.name for p in source.parent.iterdir()], [source.name])

            done = generate_clean_transcript(Path(tmp), {})
            self.assertIn("words that were spoken", done.read_text(encoding="utf-8"))


class TestWhisperCppTimestamps(unittest.TestCase):
    def test_segment_times_are_in_units_of_10_ms(self):
        # pywhispercpp.utils.to_timestamp documents 376 -> 00:00:03,760
        with tempfile.TemporaryDirectory() as tmp:
            path = _write_whisper_output_cpp(Path(tmp), [SimpleNamespace(t0=376, t1=500, text="hi")])
            self.assertIn("**[00:00:03.760]** hi", path.read_text(encoding="utf-8"))


class TestVttRepetition(unittest.TestCase):
    def test_a_sentence_repeated_later_is_kept(self):
        vtt = ("WEBVTT\n\n00:05.000 --> 00:07.000\nCheck the lid\n\n"
               "00:18:00.000 --> 00:18:02.000\nCheck the lid\n")
        self.assertEqual(vtt_to_markdown(vtt), "Check the lid\nCheck the lid")

    def test_rolling_captions_are_not_doubled(self):
        vtt = ("WEBVTT\n\n00:00:01.000 --> 00:00:03.000\nFill the bin\n\n"
               "00:00:03.000 --> 00:00:03.010\nFill the bin\n\n"
               "00:00:03.010 --> 00:00:05.000\nFill the bin\nwith dry bran\n\n"
               "00:00:05.000 --> 00:00:07.000\nwith dry bran\nand add carrot\n")
        self.assertEqual(vtt_to_markdown(vtt), "Fill the bin\nwith dry bran\nand add carrot")


if __name__ == "__main__":
    unittest.main()
