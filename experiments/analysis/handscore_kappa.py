"""κ + disagreement analysis: Rupali's 100-item hand-score vs the rule-based scorer.

Checklist A2 / RUNDOWN §5.8. Analytic rows: rule verdict from hand_score_key.csv.
Probe rows (perceive/restate): rule verdict re-derived with score_suite_c_v2._match
(the same lenient token match the pipeline uses).

  python analysis/handscore_kappa.py
"""
import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

EXP = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EXP / "gpu"))
from score_suite_c_v2 import _match, _PROBE_MATCHERS  # noqa: E402


def probe_rule_verdict(phenomenon, probe_kind, expected, response):
    m = _PROBE_MATCHERS.get((phenomenon, probe_kind), _match)
    return "correct" if m(expected, response) else "incorrect"

SHEET = EXP / "paper/hand_score_sheet.csv"
KEY = EXP / "paper/hand_score_key.csv"


def cohen_kappa(pairs):
    """pairs = list of (rater_a, rater_b) categorical labels."""
    n = len(pairs)
    if n == 0:
        return float("nan")
    cats = sorted({c for p in pairs for c in p})
    po = sum(1 for a, b in pairs if a == b) / n
    ca = Counter(a for a, _ in pairs)
    cb = Counter(b for _, b in pairs)
    pe = sum((ca[c] / n) * (cb[c] / n) for c in cats)
    return (po - pe) / (1 - pe) if pe != 1 else 1.0, po


def main():
    sheet = {r["id"]: r for r in csv.DictReader(open(SHEET))}
    key = {r["id"]: r for r in csv.DictReader(open(KEY))}
    vc = next(c for c in next(iter(sheet.values())) if "verdict" in c.lower())

    rows = []
    for i, s in sheet.items():
        k = key[i]
        human = (s[vc] or "").strip().lower()
        rule = (k["rule_verdict"] or "").strip().lower()
        kind = "analytic" if rule else "probe"
        if kind == "probe":
            rule = probe_rule_verdict(s["phenomenon"], s["probe_kind"],
                                      s["expected_answer"], s["model_response"])
        rows.append({
            "id": i, "phenomenon": s["phenomenon"], "probe_kind": s["probe_kind"],
            "row_type": kind, "model": k["model"], "condition": k["condition"],
            "heads_up": bool(s["heads_up"].strip()),
            "human": human, "rule": rule,
            "expected": s["expected_answer"], "response": s["model_response"],
            "note": s.get("notes", "").strip(),
        })

    def block(title, subset):
        pairs = [(r["rule"], r["human"]) for r in subset]
        if not pairs:
            return
        k, po = cohen_kappa(pairs)
        # binary collapse: ambiguous -> incorrect
        bpairs = [tuple("incorrect" if x == "ambiguous" else x for x in p) for p in pairs]
        kb, pob = cohen_kappa(bpairs)
        # exclude any ambiguous
        epairs = [p for p in pairs if "ambiguous" not in p]
        ke, poe = (cohen_kappa(epairs) if epairs else (float("nan"), float("nan")))
        print(f"\n## {title}  (n={len(subset)})")
        print(f"   raw agreement {po:.0%}   κ (3-way) {k:.3f}")
        print(f"   ambiguous→incorrect: agreement {pob:.0%}   κ {kb:.3f}")
        print(f"   drop ambiguous (n={len(epairs)}): agreement {poe:.0%}   κ {ke:.3f}")
        print(f"   rule dist:  {dict(Counter(r['rule'] for r in subset))}")
        print(f"   human dist: {dict(Counter(r['human'] for r in subset))}")

    print("=" * 70)
    print(f"HAND-SCORE vs RULE SCORER — {len(rows)} items")
    print("=" * 70)
    block("ALL", rows)
    block("Analytic rows only", [r for r in rows if r["row_type"] == "analytic"])
    block("Probe rows only (perceive/restate)", [r for r in rows if r["row_type"] == "probe"])

    print("\n" + "=" * 70)
    print("BY PHENOMENON")
    for ph in sorted({r["phenomenon"] for r in rows}):
        block(ph, [r for r in rows if r["phenomenon"] == ph])
    print("\n" + "=" * 70)
    print("BY PROBE_KIND")
    for pk in sorted({r["probe_kind"] for r in rows}):
        block(pk, [r for r in rows if r["probe_kind"] == pk])

    hu = [r for r in rows if r["heads_up"]]
    block("heads_up rows (deliberately-wrong evidence)", hu)

    print("\n" + "=" * 70)
    print(f"DISAGREEMENTS  ({sum(1 for r in rows if r['human'] != r['rule'])} of {len(rows)})")
    print("=" * 70)
    for r in rows:
        if r["human"] == r["rule"]:
            continue
        print(f"\n[id {r['id']}] {r['phenomenon']}/{r['probe_kind']}  {r['model']}  {r['condition']}"
              f"{'  [HEADS_UP]' if r['heads_up'] else ''}")
        print(f"   rule={r['rule'].upper()}   human={r['human'].upper()}")
        print(f"   expected: {r['expected'][:160]}")
        print(f"   response: {r['response'][:220]}")
        if r["note"]:
            print(f"   Rupali's note: {r['note']}")


if __name__ == "__main__":
    main()
