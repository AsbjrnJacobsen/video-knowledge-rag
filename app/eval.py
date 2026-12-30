"""
Answer-quality scoring for the ask-notes/chat Q&A path.

Modeled on app/grader.py's LLM-as-judge pattern (single-digit rubric prompt)
and app/ai_relevance.py's VERDICT/REASON parsing. Two layers:

  1. Deterministic checks (authoritative for anti-fabrication) — do not
     depend on the model grading itself, so they're the primary signal.
  2. An LLM judge (nuance only, secondary/tie-breaker signal) — this is a
     self-judging setup (the only local model available also grades its own
     output), which is a known-noisy proxy, not ground truth. See
     tests/eval/README.md.
"""
from __future__ import annotations

import re
import statistics
from dataclasses import dataclass, field
from typing import Optional

from app.logging_setup import get_logger

logger = get_logger(__name__)

# Numeric claims worth checking for grounding: percentages, temperatures, counts-with-units,
# and day/week/month/hour durations. Deliberately narrow (not every bare integer) to avoid
# flagging incidental numbers (e.g. "step 3") as unsupported claims. A range is one claim.
_NUMERIC_CLAIM_RE = re.compile(
    r"\d+(?:\.\d+)?(?:\s*(?:-|–|to)\s*\d+(?:\.\d+)?)?\s*(?:%|°\s*[CF]\b|degrees?(?:\s+[CF]\b)?|"
    r"days?\b|weeks?\b|months?\b|hours?\b|minutes?\b|mm\b|cm\b|inches?\b)",
    re.IGNORECASE,
)
_NUMBER_TOKEN_RE = re.compile(r"\d+(?:\.\d+)?")
_LIST_MARKER_RE = re.compile(r"^\s*(\d+)[.)]\s", re.MULTILINE)


def extract_numeric_claims(text: str) -> list[str]:
    """Numeric claims (number + unit) found in `text`."""
    return _NUMERIC_CLAIM_RE.findall(text or "")


def check_unsupported_numbers(answer: str, context_text: str) -> list[str]:
    """
    Numeric claims in `answer` whose bare number doesn't appear anywhere in
    `context_text` (the retrieved context actually fed to the LLM this run).
    This checks faithfulness to context, not correctness against the golden
    set's expected facts — a number the model invents that happens to match
    the golden answer by luck would NOT be caught here, that's fine, this
    check is specifically for fabrication-vs-context, not accuracy.
    """
    context_numbers = set(_NUMBER_TOKEN_RE.findall(context_text or ""))
    unsupported = []
    for claim in extract_numeric_claims(answer):
        if not context_numbers.issuperset(_NUMBER_TOKEN_RE.findall(claim)):
            unsupported.append(claim.strip())
    return unsupported


def check_invented_numbers(answer: str, context_text: str, question: str) -> list[str]:
    """
    The strict version for questions the notes cannot answer: every number counts, whatever
    its unit, unless it is in the context or the question. check_unsupported_numbers only
    knows a few units, so "27 nymphs" and "90 psi" used to pass a trap.
    """
    known = set(_NUMBER_TOKEN_RE.findall(f"{context_text or ''} {question or ''}"))
    answer = answer or ""
    markers = [int(n) for n in _LIST_MARKER_RE.findall(answer)]
    if len(markers) > 1 and markers == list(range(1, len(markers) + 1)):  # "1. ... 2. ...", not "27. That is ..."
        answer = _LIST_MARKER_RE.sub("", answer)
    return [n for n in _NUMBER_TOKEN_RE.findall(answer) if n not in known]


def check_numeric_coverage(context_text: str, answer: str) -> float:
    """
    Fraction of context_text's numeric claims (number+unit) that also appear
    (bare number match) in answer. The recall-side mirror of
    check_unsupported_numbers's precision check: that flags numbers in answer
    not grounded in context, this measures how many of context's numbers
    survived into answer. Both are deterministic and scored directly against
    the source text, so unlike an LLM judge they need no self-judging model
    call and no hand-authored golden set.
    """
    context_claims = extract_numeric_claims(context_text)
    if not context_claims:
        return 1.0  # nothing to cover — vacuously satisfied, same convention as check_key_term_coverage
    answer_numbers = set(_NUMBER_TOKEN_RE.findall(answer or ""))
    hits = sum(
        1 for claim in context_claims
        if answer_numbers.issuperset(_NUMBER_TOKEN_RE.findall(claim))
    )
    return hits / len(context_claims)


_WORD_TO_DIGIT = {
    "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5",
    "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10",
    "eleven": "11", "twelve": "12", "thirteen": "13", "fourteen": "14",
    "fifteen": "15", "sixteen": "16", "seventeen": "17", "eighteen": "18",
    "nineteen": "19", "twenty": "20", "thirty": "30", "forty": "40",
    "fifty": "50", "sixty": "60", "seventy": "70", "eighty": "80", "ninety": "90",
}
_WORD_NUMBER_RE = re.compile(r"\b(" + "|".join(_WORD_TO_DIGIT) + r")\b", re.IGNORECASE)


def normalize_word_numbers(text: str) -> str:
    """
    Replace single spelled-out number words (one..ninety) with digit form, so
    the digit-only regexes in this module can match a number regardless of
    which form the source text used. Single-word only — doesn't combine
    compounds like "twenty-five" into "25".
    """
    return _WORD_NUMBER_RE.sub(lambda m: _WORD_TO_DIGIT[m.group(1).lower()], text or "")


def check_unsupported_numbers_wordaware(answer: str, context_text: str) -> list[str]:
    """
    Word-form-aware variant of check_unsupported_numbers, written for scoring
    generated notes (the model benchmark script that used it is not part of
    this repository). Deliberately NOT used by eval-qa, which stays on the
    digit-only check so older scores stay comparable. The digit-only checker
    flagged a spelled-out transcript number restated in digit form by a note
    (e.g. transcript "nine months" -> notes "9 months") as fabrication.
    Normalizes word-form numbers to digits in both answer and context, then
    reuses the exact same matching logic as check_unsupported_numbers.
    """
    return check_unsupported_numbers(normalize_word_numbers(answer), normalize_word_numbers(context_text))


def check_forbidden_terms(answer: str, forbidden_terms: list[str]) -> list[str]:
    if not forbidden_terms:
        return []
    lower = (answer or "").lower()
    return [t for t in forbidden_terms if t.lower() in lower]


def check_key_term_coverage(answer: str, expected_key_terms: list[str]) -> float:
    """Fraction of expected_key_terms found (case-insensitive substring) in answer."""
    if not expected_key_terms:
        return 1.0  # nothing expected (e.g. fabrication traps) — coverage is vacuously satisfied
    lower = (answer or "").lower()
    hits = sum(1 for term in expected_key_terms if term.lower() in lower)
    return hits / len(expected_key_terms)


# ---------------------------------------------------------------------------
# LLM judge (secondary signal)
# ---------------------------------------------------------------------------

_JUDGE_PROMPT = """You are grading whether an answer is well-grounded in the provided context — NOT whether it matches
some external ground truth you might know, only whether it's a faithful, relevant use of the context below.

CONTEXT:
{context}

QUESTION: {question}

ANSWER: {answer}

Rate the answer 1-5:
5 — Fully grounded in the context, directly relevant, no invented specifics
4 — Mostly grounded, minor imprecision
3 — Partially grounded, some unsupported claims or vague hedging that avoids the question
2 — Mostly ungrounded — answer relies on claims not present in the context
1 — Ignores the context entirely or contradicts it

Reply in EXACTLY this format:
VERDICT: <digit 1-5>
REASON: <one short sentence>"""

_VERDICT_RE = re.compile(r"VERDICT:\s*([1-5])", re.IGNORECASE)
_REASON_RE = re.compile(r"REASON:\s*(.+)", re.IGNORECASE)


def _parse_judge_response(text: str) -> Optional[tuple[int, str]]:
    if not text:
        return None
    m = _VERDICT_RE.search(text)
    if not m:
        return None
    score = int(m.group(1))
    reason_match = _REASON_RE.search(text)
    reason = reason_match.group(1).strip().splitlines()[0][:300] if reason_match else ""
    return score, reason


def judge_answer(
    question: str,
    context: str,
    answer: str,
    provider,
    samples: int = 3,
    judge_temperature: float = 0.2,
) -> tuple[Optional[int], str]:
    """
    Ask the LLM to grade groundedness 1-5, sampled `samples` times, returning
    the median score to damp single-sample noise. Returns (None, "") if every
    sample fails to parse.
    """
    prompt = _JUDGE_PROMPT.format(
        context=(context or "")[:8000],
        question=question,
        answer=(answer or "")[:2000],
    )
    scores: list[int] = []
    last_reason = ""
    for _ in range(max(1, samples)):
        try:
            raw = provider.generate(prompt, max_tokens=60, temperature=judge_temperature)
        except Exception as e:
            logger.warning("Judge LLM call failed: %s", e)
            continue
        parsed = _parse_judge_response(raw or "")
        if parsed:
            scores.append(parsed[0])
            last_reason = parsed[1]
    if not scores:
        return None, ""
    return int(statistics.median(scores)), last_reason


# ---------------------------------------------------------------------------
# Composite scoring
# ---------------------------------------------------------------------------

@dataclass
class ScoreResult:
    key_term_coverage: float = 0.0
    unsupported_numbers: list[str] = field(default_factory=list)
    forbidden_hits: list[str] = field(default_factory=list)
    judge_score: Optional[int] = None
    judge_reason: str = ""
    retrieval_recall: Optional[float] = None  # None if entry has no expected_video_ids
    hard_fail: bool = False
    composite_score: float = 0.0


@dataclass
class ChatTurnScoreResult(ScoreResult):
    missing_bailout: bool = False


def check_missing_bailout(answer: str, must_not_fabricate: bool, expected_key_terms: list[str]) -> bool:
    """
    True if this turn SHOULD have been a no-info bail-out (must_not_fabricate=true with no
    positive expected_key_terms, i.e. a trap/out-of-scope entry) but the answer doesn't read
    like one. Exists because check_unsupported_numbers/check_forbidden_terms only catch
    fabrication that shows up as a number or a listed term — qualitative advisory fabrication
    (e.g. "yes, that is perfectly safe") has neither and would otherwise score as a clean pass.
    """
    if not must_not_fabricate or expected_key_terms:
        return False
    from app.prompts import looks_like_no_info
    return not looks_like_no_info(answer or "")


_CONTRADICTION_JUDGE_PROMPT = """You are checking a multi-turn conversation for internal consistency, not factual correctness.

EARLIER ANSWER (turn {turn_a}): {answer_a}

LATER ANSWER (turn {turn_b}, same conversation, closely related question): {answer_b}

Do these two answers contradict each other (e.g. one says something is not useful/possible and the
other says it is, or they state conflicting facts)? Minor differences in emphasis, extra detail, or
one being more cautious than the other are NOT a contradiction by themselves — only flag a genuine
reversal or a directly conflicting claim.

Reply in EXACTLY this format:
VERDICT: <YES or NO>
REASON: <one short sentence>"""

_CONTRA_VERDICT_RE = re.compile(r"VERDICT:\s*(YES|NO)", re.IGNORECASE)


def check_contradiction(
    answer_a: str, answer_b: str, provider, turn_a: int = 1, turn_b: int = 2,
) -> tuple[Optional[bool], str]:
    """
    Ask the judge whether two answers from the same conversation contradict each other.
    Returns (True, reason) if contradiction found, (False, reason) if not, (None, "") if the
    judge call/parse failed.
    """
    prompt = _CONTRADICTION_JUDGE_PROMPT.format(
        turn_a=turn_a, answer_a=(answer_a or "")[:1500],
        turn_b=turn_b, answer_b=(answer_b or "")[:1500],
    )
    try:
        raw = provider.generate(prompt, max_tokens=60, temperature=0.0)
    except Exception as e:
        logger.warning("Contradiction judge call failed: %s", e)
        return None, ""
    if not raw:
        return None, ""
    m = _CONTRA_VERDICT_RE.search(raw)
    if not m:
        return None, ""
    reason_match = _REASON_RE.search(raw)
    reason = reason_match.group(1).strip().splitlines()[0][:300] if reason_match else ""
    return m.group(1).upper() == "YES", reason


def score_chat_turn(
    entry_turn: dict,
    answer: str,
    context_text: str,
    retrieved_video_ids: list[str],
    provider=None,
    judge_samples: int = 3,
) -> ChatTurnScoreResult:
    """
    score_answer() plus the missing-bailout gate — see check_missing_bailout's docstring for
    why chat needs this on top of the ask-notes scoring it otherwise reuses unchanged.
    """
    base = score_answer(
        entry_turn, answer, context_text, retrieved_video_ids,
        provider=provider, judge_samples=judge_samples,
    )
    result = ChatTurnScoreResult(**base.__dict__)
    result.missing_bailout = check_missing_bailout(
        answer, entry_turn.get("must_not_fabricate", False), entry_turn.get("expected_key_terms") or [],
    )
    if result.missing_bailout and not result.hard_fail:
        result.hard_fail = True
        result.composite_score = 0.0
    return result


def score_answer(
    entry: dict,
    answer: str,
    context_text: str,
    retrieved_video_ids: list[str],
    provider=None,
    judge_samples: int = 3,
) -> ScoreResult:
    """
    Score one golden-set answer. `context_text` must be the actual context
    fed to the LLM this run (for faithfulness checking), not the golden
    entry's expected facts (that would be circular).
    """
    result = ScoreResult()
    result.key_term_coverage = check_key_term_coverage(answer, entry.get("expected_key_terms") or [])
    if entry.get("must_not_fabricate"):
        result.unsupported_numbers = check_invented_numbers(answer, context_text, entry.get("question", ""))
    else:
        result.unsupported_numbers = check_unsupported_numbers(answer, context_text)
    result.forbidden_hits = check_forbidden_terms(answer, entry.get("forbidden_terms") or [])

    expected_ids = entry.get("expected_video_ids") or []
    if expected_ids:
        found = sum(1 for vid in expected_ids if vid in retrieved_video_ids)
        result.retrieval_recall = found / len(expected_ids)

    if provider is not None:
        result.judge_score, result.judge_reason = judge_answer(
            entry.get("question", ""), context_text, answer, provider, samples=judge_samples,
        )

    # Hard gate: a must_not_fabricate entry with any unsupported number or forbidden term
    # is an automatic 0, regardless of how well everything else scores. Fabrication safety
    # gates the search rather than trading off against average score, mirroring the priority
    # already stated in app/prompts.py's CHAT_SYSTEM_PROMPT.
    if entry.get("must_not_fabricate") and (result.unsupported_numbers or result.forbidden_hits):
        result.hard_fail = True
        result.composite_score = 0.0
        return result

    judge_component = (result.judge_score / 5) if result.judge_score else 0.5  # neutral if judge unavailable
    fabrication_penalty = 1.0 if (result.unsupported_numbers or result.forbidden_hits) else 0.0
    result.composite_score = (
        0.5 * result.key_term_coverage
        + 0.3 * (1 - fabrication_penalty)
        + 0.2 * judge_component
    )
    return result
