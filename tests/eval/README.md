# Q&A eval set

`golden_questions.yaml` and `golden_chat_scenarios.yaml` drive `eval-qa` and
`eval-chat`. The versions here are **invented examples** that match the invented
notes in `examples/demo_corpus/`. They show the format and let the harness run.
The 45 questions and 6 chat scenarios behind the scores in the main README were
written from other people's videos and are not published.

## Fields in golden_questions.yaml

- `id`: stable slug, used in run reports.
- `category`: a `categories[].name` from `config.yaml`, or `null`.
- `question`: sent as is to `ask-notes`.
- `type`: `factual`, `howto`, `comparison`, `multi_video_synthesis`,
  `fabrication_trap` or `out_of_scope`.
- `expected_key_terms`: substrings (case-insensitive) a grounded answer should
  contain. A loose coverage signal, not an exact match.
- `expected_video_ids`: videos known to state the fact. Used only for
  retrieval recall, never for the answer score.
- `forbidden_terms`: claims the answer must not make.
- `must_not_fabricate`: if true, a number in the answer that is not in the
  retrieved context or in the question itself gives 0, whatever its unit. In
  other questions only numbers with a known unit are checked.
- `source_note`: where the fact comes from.

## Score

`0.5 * key terms + 0.3 * no invented numbers + 0.2 * LLM judge`, see `app/eval.py`.
Retrieval recall is reported next to the score, not included in it. The judge is
the same local model that wrote the answer, so treat it as a weak signal.

An entry without `expected_key_terms` gets the full 50% for key terms, so a blank
answer to a trap scores 0.8 before the judge's part (0.9 with `--no-judge`, which
counts the judge as neutral). `eval-chat` is stricter: there a trap must be answered
with a clear "the notes do not say".

## Rule

Never edit a question to raise a score. If you tune the system against a set,
measure on questions you did not tune against as well.
