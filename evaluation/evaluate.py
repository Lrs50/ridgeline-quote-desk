"""Evaluate the full pipeline (ingest -> extract -> match) against data/answer_key.

Only this script reads the answer key; the pipeline (ridgeline/) never does.

Run:  uv run python -m evaluation.evaluate [rfq]     e.g. rfq_03, 03, rfq_03_tricounty
      (no argument: every RFQ that has an answer key, and writes evaluation/results.json)
"""

import json
import sys
from collections import Counter
from pathlib import Path

from ridgeline.ingestion import RFQ_DIR
from ridgeline.matching import REVIEW_REASONS, THRESHOLD, Catalog, run_file, show
from ridgeline.objects import MatchedRFQ

ANSWER_KEY_DIR = Path("data/answer_key")
RESULTS_JSON = Path("evaluation/results.json")

KEY_FLAGS = ("needs_human_review", "not_carried", "discontinued_replaced")  # flags the key uses
PR_THRESHOLDS = (0.5, 0.8, 0.9)


def find_rfq(name: str) -> Path:
    """Resolve 'rfq_03', '03' or 'rfq_03_tricounty' to the file in data/rfqs."""
    name = name if name.startswith("rfq_") else f"rfq_{name}"
    matches = [p for p in sorted(RFQ_DIR.iterdir()) if p.stem.startswith(name)]
    if len(matches) != 1:
        options = ", ".join(p.stem for p in sorted(RFQ_DIR.iterdir()))
        raise ValueError(f"'{name}' matches {len(matches)} RFQs. Options: {options}")
    return matches[0]


def load_answer_key(rfq_id: str) -> dict | None:
    path = ANSWER_KEY_DIR / f"{rfq_id}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def outcome(part: str | None, conf: float | None, expected: str | None, t: float) -> str:
    """ok / FP (wrong part predicted) / review (right part, below threshold) / missed /
    null (correct abstention) / -- (low-confidence part where none was expected)."""
    predicted = part is not None and conf is not None and conf >= t
    if predicted:
        return "ok" if part == expected else "FP"
    if expected is not None:
        return "review" if part == expected else "missed"
    return "null" if part is None else "--"


def compare(m: MatchedRFQ, key: dict) -> dict:
    """Compare matched lines with the answer key, paired in order. Pure: no I/O."""
    expected = key["lines"]
    rows = []
    for i in range(max(len(m.lines), len(expected))):
        ours = m.lines[i] if i < len(m.lines) else None
        exp = expected[i] if i < len(expected) else None
        row = {"line": i + 1, "ours": ours, "expected": exp}
        if ours and exp:
            row["quantity_ok"] = ours.quantity == exp["quantity"]
            row["unit_ok"] = ours.unit == exp["unit"]
            row["flags_ok"] = all((f in ours.flags) == (f in exp["flags"]) for f in KEY_FLAGS)
            row["part_ok"] = ours.ridgeline_part_number == exp["expected_part_number"]
            row["method_ok"] = ours.match_method == exp["match_method"]
            row["outcome"] = outcome(
                ours.ridgeline_part_number, ours.confidence, exp["expected_part_number"], THRESHOLD
            )
        rows.append(row)

    paired = [r for r in rows if r["ours"] and r["expected"]]
    n = len(expected)
    scores = {
        "customer_correct": m.customer_id == key["customer_id"],
        "line_count_correct": len(m.lines) == n,
        "extraction": (sum(r["quantity_ok"] and r["unit_ok"] for r in paired), n),
        "part": (sum(r["part_ok"] for r in paired), n),
        "method": (sum(r["method_ok"] for r in paired), n),
        "flags": (sum(r["flags_ok"] for r in paired), n),
        "reviewed": (sum(ln.needs_review for ln in m.lines), len(m.lines)),
        "review_reasons": [reason for ln in m.lines for reason in review_reasons(ln)],
        # (ours, confidence, expected) per expected line, for precision/recall at any threshold
        "matches": [
            (
                r["ours"].ridgeline_part_number if r["ours"] else None,
                r["ours"].confidence if r["ours"] else None,
                r["expected"]["expected_part_number"],
            )
            for r in rows
            if r["expected"]
        ],
    }
    return {"rows": rows, "scores": scores}


def review_reasons(ln) -> list[str]:
    """Why a line was sent to review (same reasons the pipeline writes in the note)."""
    reasons = ["part chosen by LLM"] if ln.match_method == "llm" else []
    if ln.ridgeline_part_number and ln.confidence is not None and ln.confidence < THRESHOLD:
        reasons += [] if reasons else ["low match confidence"]
    return reasons + [REVIEW_REASONS[f] for f in ln.flags if f in REVIEW_REASONS]


def precision_recall(matches: list[tuple], t: float) -> tuple[float, float, dict]:
    outcomes = [outcome(p, c, e, t) for p, c, e in matches]
    tp, fp = outcomes.count("ok"), outcomes.count("FP")
    positives = sum(e is not None for _, _, e in matches)
    precision = tp / (tp + fp) if tp + fp else 1.0
    recall = tp / positives if positives else 1.0
    counts = {k: outcomes.count(k) for k in ("ok", "FP", "review", "missed", "null", "--")}
    return round(precision, 3), round(recall, 3), counts


def _pct(pair: tuple[int, int]) -> str:
    hit, total = pair
    return f"{hit}/{total} ({hit / total:.0%})" if total else "0/0"


def _q(q) -> str:
    if q is None:
        return "-"
    return str(int(q)) if float(q).is_integer() else str(q)


def _ok(flag: bool) -> str:
    return "ok" if flag else "XX"


def show_comparison(m: MatchedRFQ, key: dict, result: dict) -> str:
    s = result["scores"]
    p, r, _ = precision_recall(s["matches"], THRESHOLD)
    out = [
        "=" * 140,
        f"{m.rfq_id}   customer: {m.customer_id} (expected {key['customer_id']}) "
        f"{_ok(s['customer_correct'])}   lines: {len(m.lines)}/{len(key['lines'])} "
        f"{_ok(s['line_count_correct'])}",
        f"{'#':>2}  {'as_written':<34} {'qty':>4}/{'exp':<4}    {'unit':<4}/{'exp':<5}   "
        f"{'part':<9}/{'expected':<10} {'method':<21} {'conf':>4} {'result':<7} flags",
    ]
    for row in result["rows"]:
        ours, exp = row["ours"], row["expected"]
        if ours is None:
            out.append(f"{row['line']:>2}  MISSING: expected {exp['as_written']!r}")
            continue
        if exp is None:
            out.append(f"{row['line']:>2}  EXTRA:   {ours.as_written!r}")
            continue
        conf = "-" if ours.confidence is None else f"{ours.confidence:.2f}"
        flag_note = "" if row["flags_ok"] else f"  <- key flags {exp['flags']}"
        out.append(
            f"{row['line']:>2}  {' '.join(ours.as_written.split())[:34]:<34} "
            f"{_q(ours.quantity):>4}/{_q(exp['quantity']):<4} {_ok(row['quantity_ok'])} "
            f"{ours.unit or '-':<4}/{exp['unit'] or '-':<5} {_ok(row['unit_ok'])} "
            f"{ours.ridgeline_part_number or '-':<9}/{exp['expected_part_number'] or '-':<10} "
            f"{ours.match_method or '-':<21} {conf:>4} {row['outcome']:<7} "
            f"{','.join(ours.flags)}{flag_note}"
        )
    out.append(
        f"Scores: extraction {_pct(s['extraction'])}  part {_pct(s['part'])}  "
        f"method {_pct(s['method'])}  key flags {_pct(s['flags'])}  "
        f"match P {p:.0%} R {r:.0%} @{THRESHOLD}"
    )
    out.append(
        "result: ok = right part, FP = wrong part, review = right part but sent to review, "
        "missed = wrong or no part, null = correctly no part"
    )
    return "\n".join(out)


def show_unscored(m: MatchedRFQ) -> str:
    review = sum(ln.needs_review for ln in m.lines)
    matched = sum(ln.ridgeline_part_number is not None for ln in m.lines)
    traced = sum("source_not_found" not in ln.flags for ln in m.lines)
    return (
        f"{show(m)}\nNo answer key. Automatic checks: matched {matched}/{len(m.lines)}  "
        f"needs review {review}/{len(m.lines)}  provenance {traced}/{len(m.lines)}  "
        f"customer {'found' if m.customer_id else 'NOT found'}"
    )


def totals(all_scores: list[dict]) -> dict:
    """Aggregate per-RFQ scores into the evaluation/results.json format."""

    def ratio(key: str) -> float:
        hit = sum(s[key][0] for s in all_scores)
        total = sum(s[key][1] for s in all_scores)
        return round(hit / total, 3) if total else 0.0

    matches = [x for s in all_scores for x in s["matches"]]
    reviewed = (
        sum(s["reviewed"][0] for s in all_scores),
        sum(s["reviewed"][1] for s in all_scores),
    )
    precision, recall, counts = precision_recall(matches, THRESHOLD)
    return {
        "threshold": THRESHOLD,
        "extraction_accuracy": ratio("extraction"),
        "match_precision": precision,
        "match_recall": recall,
        "additional_metrics": {
            "n_rfqs": len(all_scores),
            "n_lines": len(matches),
            "customer_accuracy": round(
                sum(s["customer_correct"] for s in all_scores) / len(all_scores), 3
            ),
            "line_count_accuracy": round(
                sum(s["line_count_correct"] for s in all_scores) / len(all_scores), 3
            ),
            "part_accuracy": ratio("part"),
            "match_method_accuracy": ratio("method"),
            "key_flag_accuracy": ratio("flags"),
            "review_policy": (
                "needs_review = confidence < threshold OR any blocking flag "
                "(see REVIEW_REASONS in ridgeline/matching.py). Motto: sending a client an "
                "uncertain quote hurts more than asking a human to verify it."
            ),
            "review_rate": round(reviewed[0] / reviewed[1], 3) if reviewed[1] else 0.0,
            "review_reasons": dict(
                Counter(r for s in all_scores for r in s["review_reasons"]).most_common()
            ),
            "outcomes_at_threshold": counts,
            "precision_recall_at": {
                str(t): dict(zip(("precision", "recall"), precision_recall(matches, t)[:2]))
                for t in PR_THRESHOLDS
            },
        },
    }


def main(args: list[str]) -> int:
    paths = [find_rfq(a) for a in args] or [
        find_rfq(p.stem) for p in sorted(ANSWER_KEY_DIR.glob("*.json"))
    ]
    cat = Catalog()
    all_scores = []
    for path in paths:
        m = run_file(path, cat, fresh=True)
        key = load_answer_key(m.rfq_id)
        if key is None:
            print(show_unscored(m) + "\n")
            continue
        result = compare(m, key)
        print(show_comparison(m, key, result) + "\n")
        all_scores.append(result["scores"])

    if all_scores and not args:
        results = totals(all_scores)
        RESULTS_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(
            f"TOTAL over {len(all_scores)} RFQs: extraction {results['extraction_accuracy']:.0%}  "
            f"match precision {results['match_precision']:.0%}  "
            f"recall {results['match_recall']:.0%} @{THRESHOLD}  -> {RESULTS_JSON.as_posix()}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
