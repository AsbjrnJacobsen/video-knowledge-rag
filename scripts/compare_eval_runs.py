"""
Paired per-question comparison of two eval-qa runs.

Usage:
    python scripts/compare_eval_runs.py <run_dir_A> <run_dir_B> [--noise 0.05]

Compares results.jsonl question-by-question (aligned by id). Question difficulty
is a fixed effect, so paired deltas have far lower variance than the difference
of two means over the whole question set — this is the recommended readout for retrieval-shaped
levers, where the composite mean is nearly blind to recall improvements.

Reports: mean composite delta, improved/regressed/unchanged counts with a
two-sided sign-test p-value, recall deltas, hard-fail transitions, and the
biggest per-question movers in both directions.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path


def load_results(run_dir: Path) -> dict[str, dict]:
    f = run_dir / "results.jsonl"
    if not f.exists():
        sys.exit(f"No results.jsonl in {run_dir}")
    out: dict[str, dict] = {}
    for line in f.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            out[r["id"]] = r
    return out


def sign_test_p(wins: int, losses: int) -> float:
    """Two-sided exact binomial sign test, p under H0: P(win)=0.5."""
    n = wins + losses
    if n == 0:
        return 1.0
    k = max(wins, losses)
    tail = sum(math.comb(n, i) for i in range(k, n + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_a", type=Path, help="baseline run dir (e.g. the current-best config's run)")
    ap.add_argument("run_b", type=Path, help="candidate run dir")
    ap.add_argument("--noise", type=float, default=0.05,
                    help="per-question |delta| below this counts as unchanged (default 0.05)")
    args = ap.parse_args()

    a, b = load_results(args.run_a), load_results(args.run_b)
    common = sorted(set(a) & set(b))
    only_a, only_b = sorted(set(a) - set(b)), sorted(set(b) - set(a))
    if only_a or only_b:
        print(f"WARNING: unmatched questions ignored — only in A: {only_a}, only in B: {only_b}")
    if not common:
        sys.exit("No overlapping question ids.")

    deltas = []
    recall_deltas = []
    hard_fail_transitions = []
    for qid in common:
        ra, rb = a[qid], b[qid]
        deltas.append((rb["composite_score"] - ra["composite_score"], qid))
        if ra.get("retrieval_recall") is not None and rb.get("retrieval_recall") is not None:
            recall_deltas.append(rb["retrieval_recall"] - ra["retrieval_recall"])
        if ra.get("hard_fail") != rb.get("hard_fail"):
            hard_fail_transitions.append(
                f"{qid}: {'FIXED' if ra.get('hard_fail') else 'NEW HARD FAIL'}"
            )

    improved = [d for d in deltas if d[0] > args.noise]
    regressed = [d for d in deltas if d[0] < -args.noise]
    unchanged = len(deltas) - len(improved) - len(regressed)
    p = sign_test_p(len(improved), len(regressed))

    print(f"A: {args.run_a.name}   B: {args.run_b.name}   ({len(common)} paired questions)")
    print(f"mean composite delta (B-A): {sum(d for d, _ in deltas) / len(deltas):+.4f}")
    print(f"improved: {len(improved)}  regressed: {len(regressed)}  unchanged(|d|<={args.noise}): {unchanged}")
    print(f"sign test p (two-sided, improved vs regressed): {p:.4f}")
    if recall_deltas:
        print(f"mean retrieval-recall delta (B-A): {sum(recall_deltas) / len(recall_deltas):+.4f} "
              f"(n={len(recall_deltas)} questions with expected_video_ids)")
    if hard_fail_transitions:
        print("hard-fail transitions: " + "; ".join(hard_fail_transitions))
    else:
        print("hard-fail transitions: none")

    movers = sorted(deltas)
    print("\nbiggest regressions:")
    for d, qid in movers[:5]:
        if d < 0:
            print(f"  {d:+.3f}  {qid}")
    print("biggest improvements:")
    for d, qid in movers[-5:][::-1]:
        if d > 0:
            print(f"  {d:+.3f}  {qid}")


if __name__ == "__main__":
    main()
