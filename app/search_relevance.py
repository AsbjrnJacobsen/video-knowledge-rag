"""
Search relevance filter for Video Knowledge Extractor.

Evaluates whether a yt-dlp search result is genuinely relevant to the
original search keyword, using exact token/phrase matching with word
boundaries. No fuzzy matching — "dubia" must never match "dubai".

Design principles
-----------------
1. Negative-term rejection (e.g. "dubai") is the primary safety net for
   topic confusion. It must stay strict and exact.

2. Positive scoring uses two tiers:
   - Profile terms (required_any, aliases): EXACT token matching only.
     "dubia" must never match "dubai".
   - Keyword tokens (the words the user typed): PREFIX / ROOT matching
     so that searching "breed feeder insect" matches titles containing
     "breeding", "feeder insects", "breeders" etc.

3. The min_score threshold is intentionally LOW (default 0.2 for
   profile-matched keywords, 0.15 for unmatched). The threshold exists
   only to reject total non-matches — negative-term rejection handles
   the Dubai problem; the score gate is not the right tool for it.

4. required_any is a hard gate (must appear in title/desc/channel),
   but ONLY for keywords that have a profile. Unmatched keywords get
   keyword-presence scoring only.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from app.logging_setup import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class SearchRelevanceResult:
    accepted: bool
    score: float
    matched_terms: list[str]
    rejected_terms: list[str]
    reason: str


@dataclass
class RelevanceProfile:
    """A keyword-specific relevance profile loaded from config."""
    aliases: list[str] = field(default_factory=list)
    required_any: list[str] = field(default_factory=list)
    negative_terms: list[str] = field(default_factory=list)
    min_score: float = 0.2   # low — negative-term gate does the real work


@dataclass
class RelevanceConfig:
    enabled: bool = True
    default_min_score: float = 0.15   # for keywords with no profile
    reject_negative_terms: bool = True
    log_rejected_results: bool = True
    rejected_results_path: str = "output/rejected_search_results.jsonl"
    profiles: dict[str, RelevanceProfile] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Config loader
# ---------------------------------------------------------------------------

def load_relevance_config(raw: dict) -> RelevanceConfig:
    """Parse the search_relevance section of config.yaml."""
    cfg = RelevanceConfig(
        enabled=raw.get("enabled", True),
        default_min_score=float(raw.get("default_min_score", 0.15)),
        reject_negative_terms=bool(raw.get("reject_negative_terms", True)),
        log_rejected_results=bool(raw.get("log_rejected_results", True)),
        rejected_results_path=raw.get(
            "rejected_results_path", "output/rejected_search_results.jsonl"
        ),
    )

    for name, pdata in (raw.get("profiles") or {}).items():
        profile = RelevanceProfile(
            aliases=[str(a).lower() for a in (pdata.get("aliases") or [])],
            required_any=[str(t).lower() for t in (pdata.get("required_any") or [])],
            negative_terms=[str(t).lower() for t in (pdata.get("negative_terms") or [])],
            min_score=float(pdata.get("min_score", cfg.default_min_score)),
        )
        cfg.profiles[name.lower()] = profile

    return cfg


# ---------------------------------------------------------------------------
# Token matching — two modes
# ---------------------------------------------------------------------------

def _tokenize(text: str) -> list[str]:
    """Split text into lowercase word tokens."""
    return re.findall(r"[a-z0-9]+(?:'[a-z]+)?", text.lower())


def _exact_token_match(term: str, tokens: list[str]) -> bool:
    """
    Exact whole-word match — used for profile terms (required_any, negative_terms,
    aliases). "dubia" will NOT match "dubai" or "dubias".
    """
    term_tokens = _tokenize(term)
    if not term_tokens:
        return False
    n = len(term_tokens)
    for i in range(len(tokens) - n + 1):
        if tokens[i:i + n] == term_tokens:
            return True
    return False


def _prefix_token_match(term: str, tokens: list[str], min_len: int = 4) -> bool:
    """
    Prefix / word-root match — used only for keyword tokens the user typed.

    A keyword token K matches a title token T if:
      - K == T (exact), OR
      - len(K) >= min_len AND (T.startswith(K) OR K.startswith(T))

    Examples:
      "breed" matches "breeding", "breeder", "breeders"
      "insect" matches "insects"
      "feeder" matches "feeders"
      "dubia"  does NOT match "dubai" (different root — confirmed by the
               fact that neither starts with the other beyond 4 chars
               without being the same first 5 chars, but "dubai" starts
               with "dub" not "dubi")

    Compound-word handling:
      Search terms and titles often split compound words differently —
      "waxworm" (keyword, one word) vs "Wax Worm" (title, two words).
      To catch this, we also join the keyword's tokens into one string
      and compare it (prefix match, min_len applies) against:
        - each individual title token  ("waxworm" vs "waxworms")
        - each pair of ADJACENT title tokens joined together
          ("waxworm" vs "wax"+"worms" = "waxworms")
      This is intentionally one-directional in scope (keyword side only)
      and gated by min_len, so it cannot turn "dubia" into a match for
      "dubai": "dubai" (5 chars) is not a prefix of "dubia" and vice versa,
      and no adjacent-pair join of "dubai ..." tokens collapses to "dubia".

    Note: we don't use this for profile terms (required_any, negative_terms,
    aliases) — only for the raw keyword the user typed — to avoid loosening
    exact-match guarantees on safety-critical terms like "dubia" vs "dubai".
    """
    term_toks = _tokenize(term)
    if not term_toks:
        return False

    # --- Compound-word check (keyword side only) ---
    compact_kw = "".join(term_toks)
    if len(compact_kw) >= min_len:
        candidates = list(tokens)
        candidates.extend(tokens[i] + tokens[i + 1] for i in range(len(tokens) - 1))
        for cand in candidates:
            if len(cand) >= min_len and (cand.startswith(compact_kw) or compact_kw.startswith(cand)):
                return True

    # --- Per-token check (existing behavior) ---
    for kw_tok in term_toks:
        # Each keyword token must find at least one matching title token
        found = False
        for title_tok in tokens:
            if kw_tok == title_tok:
                found = True
                break
            if len(kw_tok) >= min_len and len(title_tok) >= min_len:
                # Only allow prefix match if one starts with the other
                # AND the shared prefix length >= min_len
                if title_tok.startswith(kw_tok) or kw_tok.startswith(title_tok):
                    found = True
                    break
        if not found:
            return False
    return True


def _exact_phrase_in_text(term: str, text: str) -> bool:
    """
    Exact whole-word phrase match using word boundaries.
    Case-insensitive. "dubia" will NOT match "dubai".
    """
    pattern = r"\b" + r"\s+".join(re.escape(t) for t in _tokenize(term)) + r"\b"
    return bool(re.search(pattern, text, re.IGNORECASE))


def _prefix_phrase_in_text(term: str, text: str, min_len: int = 4) -> bool:
    """
    Prefix match for a multi-token term against free text.
    Used for keyword tokens only.
    """
    return _prefix_token_match(term, _tokenize(text), min_len=min_len)


# ---------------------------------------------------------------------------
# Main evaluation function
# ---------------------------------------------------------------------------

def evaluate_search_relevance(
    result: dict[str, Any],
    keyword: str,
    rel_cfg: RelevanceConfig,
    base_dir: Optional[Path] = None,
) -> SearchRelevanceResult:
    """
    Evaluate whether a yt-dlp search result is relevant to the keyword.

    Scoring weights:
      Keyword phrase (prefix) in title:        +0.45
      Each keyword token (prefix) in title:    +0.20 per token (max 0.40)
      Alias (exact) in title:                  +0.35
      Required_any (exact) in title:           +0.25 per match
      Keyword / alias (prefix) in description: +0.10 per match (max 0.20)
      Required_any in description:             +0.08 per match
      Keyword / alias in channel:              +0.10

    Negative-term hit:  immediate rejection (when reject_negative_terms=True)
    Required_any gate:  at least one must appear in title+desc+channel (profile only)
    min_score:          0.2 for profiled keywords, 0.15 for unmatched
    """
    title = (result.get("title") or "").strip()
    description = (result.get("description") or "")[:2000].strip()
    channel = (result.get("channel") or result.get("uploader") or "").strip()

    title_tokens = _tokenize(title)
    desc_tokens = _tokenize(description)
    channel_tokens = _tokenize(channel)

    profile = _find_profile(keyword, rel_cfg)
    min_score = profile.min_score if profile else rel_cfg.default_min_score
    kw_lower = keyword.lower().strip()
    kw_tokens = _tokenize(keyword)

    score = 0.0
    matched_terms: list[str] = []
    rejected_terms: list[str] = []

    # -----------------------------------------------------------------------
    # Step 1: Negative-term hard reject (EXACT matching — never softened)
    # -----------------------------------------------------------------------
    if profile and rel_cfg.reject_negative_terms:
        for neg in profile.negative_terms:
            if (_exact_token_match(neg, title_tokens) or
                    _exact_token_match(neg, desc_tokens) or
                    _exact_token_match(neg, channel_tokens)):
                rejected_terms.append(neg)

        if rejected_terms:
            # Override only if 2+ required_any terms appear in title
            # (handles "Dubia Roach vs Dubai Roach Comparison" type edge cases)
            strong_positive = _count_required_in_title(profile, title_tokens)
            if strong_positive < 2:
                reason = f"Rejected: negative term(s) {rejected_terms} found in result"
                return SearchRelevanceResult(
                    accepted=False, score=0.0,
                    matched_terms=matched_terms,
                    rejected_terms=rejected_terms,
                    reason=reason,
                )

    # -----------------------------------------------------------------------
    # Step 2: Positive scoring
    # -----------------------------------------------------------------------

    # --- Keyword phrase in title (prefix match) ---
    if _prefix_phrase_in_text(kw_lower, title):
        score += 0.45
        matched_terms.append(f"title:kw_phrase:{kw_lower}")
    else:
        # --- Individual keyword tokens in title (prefix match, partial credit) ---
        tok_hits = 0
        for tok in kw_tokens:
            if len(tok) < 3:
                continue   # skip very short tokens ("a", "to", etc.)
            if _prefix_token_match(tok, title_tokens):
                score += 0.20
                tok_hits += 1
                matched_terms.append(f"title:kw_tok:{tok}")
                if tok_hits >= 2:
                    break   # cap at 0.40 from individual tokens

    # --- Alias in title (EXACT — aliases are profile-curated terms) ---
    if profile:
        for alias in profile.aliases:
            if alias != kw_lower and _exact_phrase_in_text(alias, title):
                score += 0.35
                matched_terms.append(f"title:alias:{alias}")
                break

    # --- Required_any in title (EXACT) ---
    if profile:
        req_title_hits = 0
        for req in profile.required_any:
            if _exact_token_match(req, title_tokens):
                score += 0.25
                matched_terms.append(f"title:required:{req}")
                req_title_hits += 1

    # --- Keyword / aliases in description (prefix for keyword, exact for aliases) ---
    desc_hits = 0
    if _prefix_phrase_in_text(kw_lower, description) and desc_hits < 2:
        score += 0.10
        matched_terms.append(f"desc:kw:{kw_lower}")
        desc_hits += 1

    if profile:
        for alias in profile.aliases:
            if desc_hits >= 2:
                break
            if _exact_phrase_in_text(alias, description):
                score += 0.10
                matched_terms.append(f"desc:alias:{alias}")
                desc_hits += 1

    # --- Required_any in description (EXACT) ---
    if profile:
        req_desc_hits = 0
        for req in profile.required_any:
            if req_desc_hits >= 2:
                break
            if _exact_token_match(req, desc_tokens):
                score += 0.08
                matched_terms.append(f"desc:required:{req}")
                req_desc_hits += 1

    # --- Keyword / alias in channel name ---
    if _prefix_phrase_in_text(kw_lower, channel):
        score += 0.10
        matched_terms.append(f"channel:kw:{kw_lower}")
    elif profile:
        for alias in profile.aliases:
            if _exact_phrase_in_text(alias, channel):
                score += 0.10
                matched_terms.append(f"channel:alias:{alias}")
                break

    score = min(round(score, 3), 1.0)

    # -----------------------------------------------------------------------
    # Step 3: Required_any hard gate (profile keywords only)
    # Must appear somewhere in title+desc+channel — EXACT match only.
    # -----------------------------------------------------------------------
    if profile and profile.required_any:
        all_tokens = title_tokens + desc_tokens + channel_tokens
        found_required = any(
            _exact_token_match(req, all_tokens)
            for req in profile.required_any
        )
        if not found_required:
            reason = (
                f"Rejected: none of required_any terms "
                f"{profile.required_any[:5]} found in title/description/channel"
            )
            return SearchRelevanceResult(
                accepted=False, score=score,
                matched_terms=matched_terms,
                rejected_terms=rejected_terms,
                reason=reason,
            )

    # -----------------------------------------------------------------------
    # Step 4: Min-score threshold
    # -----------------------------------------------------------------------
    if score >= min_score:
        reason = f"Accepted: score={score:.3f} >= threshold={min_score}"
        return SearchRelevanceResult(
            accepted=True, score=score,
            matched_terms=matched_terms,
            rejected_terms=rejected_terms,
            reason=reason,
        )
    else:
        reason = f"Rejected: score={score:.3f} < threshold={min_score} (no strong match found)"
        return SearchRelevanceResult(
            accepted=False, score=score,
            matched_terms=matched_terms,
            rejected_terms=rejected_terms,
            reason=reason,
        )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _find_profile(keyword: str, rel_cfg: RelevanceConfig) -> Optional[RelevanceProfile]:
    """
    Find a relevance profile for this keyword.
    Priority: exact name → alias → substring containment.
    """
    kw_lower = keyword.lower().strip()

    if kw_lower in rel_cfg.profiles:
        return rel_cfg.profiles[kw_lower]

    for profile in rel_cfg.profiles.values():
        if kw_lower in profile.aliases:
            return profile

    for name, profile in rel_cfg.profiles.items():
        if name in kw_lower or kw_lower in name:
            return profile

    return None


def _count_required_in_title(profile: RelevanceProfile, title_tokens: list[str]) -> int:
    return sum(
        1 for req in profile.required_any
        if _exact_token_match(req, title_tokens)
    )


# ---------------------------------------------------------------------------
# Rejection logger
# ---------------------------------------------------------------------------

def log_rejected_result(
    result: dict[str, Any],
    keyword: str,
    rel_result: SearchRelevanceResult,
    rejected_path: Path,
) -> None:
    """Append a rejected result to the JSONL log file."""
    try:
        rejected_path.parent.mkdir(parents=True, exist_ok=True)
        entry = {
            "keyword": keyword,
            "video_id": result.get("id", "unknown"),
            "title": result.get("title", ""),
            "channel": result.get("channel") or result.get("uploader") or "",
            "score": rel_result.score,
            "reason": rel_result.reason,
            "matched_terms": rel_result.matched_terms,
            "rejected_terms": rel_result.rejected_terms,
        }
        with open(rejected_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except OSError as e:
        logger.warning("Could not write rejected result log: %s", e)
