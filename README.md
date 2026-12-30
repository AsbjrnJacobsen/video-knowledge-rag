# Video Knowledge Extractor

A local pipeline that turns long how-to videos into notes I can search and ask questions about. Transcription, note writing, embeddings and answers all run on my own hardware.

## The problem

I wanted to learn a niche topic (keeping feeder insects for reptiles) where most of the knowledge sits in hours of YouTube video in many languages. Watching it all is not realistic, and a chatbot without sources makes up temperatures and hatching times.

## The solution

1. Search YouTube for keywords, drop off-topic hits and let a local model grade the rest.
2. Put videos in a job queue in SQLite. Several workers can claim jobs without taking the same one. A job whose worker died goes back in the queue after six hours, or at once with `process --requeue-interrupted`, and resumes from the files already on disk.
3. Use the captions, or transcribe the audio with Whisper when they are auto-generated, missing or cannot be downloaded.
4. Let a local model (Ollama or LM Studio) write a summary, key points and a checklist. Temperature conversions are calculated in code first, because small models got the arithmetic wrong.
5. Index the notes twice: full text (SQLite FTS5) and embeddings (sqlite-vec). A question or a chat searches both and merges the two rankings with weighted reciprocal rank fusion. `search-notes` and the search box on the web page only use the full text.
6. Answer questions from the retrieved notes, on the command line or in a small web page. `ask-notes` is told to use only the notes, and stops without asking the model when nothing is found. The chats still ask the model then. Their prompt says to answer that the notes do not cover it, but also allows a number from general knowledge if the model is sure of it.
7. Score the answers against a fixed question set, so a change can be kept or reverted on evidence.

```mermaid
flowchart LR
    A[YouTube search] --> B[Filter and grade]
    B --> C[(Job queue<br/>SQLite)]
    C --> D[Captions or<br/>Whisper]
    D --> E[Notes from<br/>local LLM]
    E --> F[(Full text: FTS5)]
    E --> G[(Embeddings: sqlite-vec)]
    F --> H[Merge rankings<br/>RRF]
    G --> H
    H --> I[Ask / chat]
    I --> J[Evaluation]
```

## Try it without YouTube, a GPU or a model

Needs Python 3.10 or newer. Windows (PowerShell):

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python scripts/demo.py
```

Linux or macOS (the tests and the demo pass on Linux, macOS has not been tried):

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/demo.py
```

The demo loads nine invented "videos" from `examples/demo_corpus/`, indexes eight of them (the ninth is a silent clip, which should be skipped), searches them, checks retrieval on the example questions and shows how an invented number is caught (and one that slips through). Only the full-text half of the search runs, because the other half needs an embedding model. To run it again, add `--reset`; that deletes `demo_run/` first. After the demo you can browse the same data:

```bash
python -m app.main --config demo_run/config.yaml search-notes "locust egg pods"
python -m app.main --config demo_run/config.yaml serve
```

That config file ignores `.env` and `VKE_*` environment variables, so these commands stay inside `demo_run/`.

## Run it for real

You also need [ffmpeg](https://ffmpeg.org) and [Ollama](https://ollama.com). `faster-whisper` is optional (`pip install faster-whisper`).

```bash
ollama pull llama3.1:8b
ollama pull nomic-embed-text

python -m app.main status                                  # what is installed and reachable
python -m app.main search --keyword "mealworm" --limit 5
python -m app.main grade-pending
python -m app.main queue --limit 5
python -m app.main process --limit 1
python -m app.main ask-notes "How warm should a mealworm bin be?"
python -m app.main eval-qa --set my_questions.yaml         # your own questions; without --set it uses the invented ones
```

Shared settings are in `config.yaml`. Addresses and private paths go in `.env`; copy `.env.example`. `python -m app.main --help` lists all 37 commands.

**You are responsible for how you use it.** Downloading from YouTube can break its terms of service, and transcripts and notes made from a video can be covered by the creator's copyright. No video data is included here: no transcripts, notes, embeddings or test questions from real videos. The videos, notes, questions and titles in `examples/` and `tests/` are invented. Some tests mention real places and products.

## How well it works

**Questions and answers: the score went from 0.81 to 0.87. It was measured on the same 45 questions I tuned the system against. There was no untouched test set, so expect a lower score on new questions.**

- The score is 50% expected key terms, 30% no invented numbers and 20% a grade from a local model. It is not "87% correct", because saying nothing also scores. A blank answer gets the 30%, and on 13 of the 45 questions (traps and off-topic questions, which have no expected key terms) it gets 80% before the grade. Blank answers to all 45 would average 0.44 before the grade.
- Those runs used a check for invented numbers that only knew percent, degrees, time and length. An invented "27 nymphs" was not caught. On trap questions, the check here counts every number that is not in the notes or in the question. The 45 questions have not been scored again with it.
- The exact figures are 0.8105 and 0.872, each the average of two runs. The knowledge base held 5,677 processed videos at the time.
- Most of the gain came from switching model setup and retrieving 10 videos instead of 5.
- The last change, searching note chunks instead of whole videos, did not raise the score. The setup before it scored 0.863, and 0.873 when I ran it again unchanged. I kept the change because retrieval recall rose from 0.21 to 0.37. That also means most of the expected videos are still not retrieved.

**Multi-turn chat is not solved, and a bug made my early measurements misleading.** The chat sent its instructions to Ollama in a `system` field, which `/api/chat` does not have. Ollama ignores unknown fields without an error, so the model never saw the instructions in any of the 16 chat evaluations. I had missed it. A review of this copy found it. It is fixed here, and `tests/test_chat_requests.py` checks the request itself.

With the bug, the score went from 0.05 to 0.10 with 5 of 6 test conversations failing, mostly because the model invented an answer when it should have said that the notes do not cover it. I tried stricter instructions twice, and neither helped. The one change that did was to move the notes out of the instructions and into the question. The web chat still had the notes in the ignored field: it answered without them, but listed them as sources.

I then ran the four invented conversations in `tests/eval/` three times with the old and the new code, on the same local model (Llama 3.1 8B). The average score rose from 0.23 to 0.53. With the old code, 12 of 24 answers had invented numbers. With the new code, none did. The five answers that still fail are all correct refusals, in words the check does not know. This is a small test with keyword search only and without the grade from a model. It shows that the fix works, not how good the chat is. The real questions have not been scored again.

The question sets behind these numbers were written from other people's videos, so they are not published. `tests/eval/` has invented examples in the same format.

## How it is tested

```bash
python -m pytest tests -q
```

Result on 2026-12-30 (Python 3.12 on Windows 11, 3.10 and 3.12 on Linux): **488 passed**. GitHub Actions runs the tests and the demo on both systems for every change. The tests cover the queue, filters, indexing, retrieval, prompt handling, scoring, commands and the HTTP endpoints. None of them call a real model, YouTube or ffmpeg. `python scripts/smoke_test.py` is a quick check that the parts start. It runs no model either, but it does ask whether Ollama and LM Studio answer on localhost.

For this copy I also ran the demo, the web pages and the question commands against a fake model server. The chat has been run with a real model (see above). I have not re-run downloads, transcription or note writing from this copy.

## Known limitations

- `app/main.py` is over 2,000 lines. It holds every command and both evaluation loops, and should be split up.
- The notes are written from the first 12,000 characters of a transcript (`llm_max_transcript_chars`). What comes later in a long video is not in the notes. It can only be found with a full-text search.
- The [model card](https://huggingface.co/nomic-ai/nomic-embed-text-v1.5) for the embedding model says that questions and documents must each start with their own prefix. The code sends them without. That may be part of the reason for the low recall, but I have not measured it.
- Embeddings do not record which model made them. If you change the embedding model, the old ones must be made again.
- The check for invented numbers only compares digits. If the notes mention 50% humidity, an invented "50% protein" passes.
- `app/search_relevance.py`, a scoring filter with its own tests, is no longer called by the search. A plain reject list replaced it.
- The web page has no login. It listens on localhost unless you change it. It only answers to localhost, an IP address or the name of the machine, and the chat refuses requests from other web pages.
- The optional job API has no login either, so it only runs on localhost and refuses requests from other web pages. Any program on the machine can still use it. A worker on another machine needs an SSH tunnel, and the client for it is not included.
- A worker that hangs for more than six hours and then wakes up can still write to a job another worker has taken over.
- If a transcription passes the time limit (10 minutes), the job goes on without it, but Whisper is not stopped. It keeps running, the program cannot exit until it is done, and a late transcript still ends up in the video's folder.
- If a job stops when only one of two caption tracks has been downloaded, the other one is not fetched when the job resumes.
- `purge-status` deletes every job with the chosen status when you confirm, including any that got that status while the question was on screen.
- The database must be on a local disk. Only the notes can be on a network share.
- `process --workers N`, `process-nightly` and `process-local` index full text but skip embeddings. Run `embed-chunks --source notes` afterwards.
- The prompts are written for one topic. Another topic means editing them.
- Downloads depend on yt-dlp and break when YouTube changes.
- Used on Windows only. The tests and the demo also pass on Linux, but nothing else has been tried there. `schedule-nightly` uses the Windows Task Scheduler.

## How it was made

AI coding agents wrote most of the code. I set the requirements, chose between solutions, tested and approved.

This is a cleaned copy of a private project, without its history, work logs and data. Preparing it, including reviews by a second AI model, turned up bugs that are now fixed and covered by tests. The worst: the chat instructions never reached the model (see above), any command could put a running job back in the queue, `reset-db` left articles and embeddings behind, temperatures with decimals or a minus were converted wrongly, and the reject list was never applied. The scores above were measured before these fixes.

## License

MIT, see [LICENSE](LICENSE).
