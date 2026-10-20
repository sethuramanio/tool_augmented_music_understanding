"""Score Rupali's human baseline (checklist E2) against the rule scorer's own
per-phenomenon checkers (same CHECKERS `score_suite_c.py` uses on the models) --
apples-to-apples with the model 2AFC numbers in NUMBERS.md.

  python analysis/human_baseline_score.py
"""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

EXP = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EXP / "gpu"))
from score_suite_c import CHECKERS  # noqa: E402

SHEET = EXP / "paper/human_baseline_sheet.csv"
KEY = EXP / "paper/human_baseline_key.csv"


# cadence/scale/structure's baseline QUESTION (build_human_baseline.py) asks
# for the same thing the analytic CHECKERS expect (cadence TYPE, the exact
# scale/mode name, same/new material) -- those checkers are used as-is and
# score her answers at 100%. modulation/motif's baseline question is the
# SIMPLER perceive-probe framing (major/minor only; same/altered intervals
# only, no specific pitch), not the compound analytic claim -- scoring those
# against the analytic CHECKERS (which want a *specific* key name, or the
# literal word "same" combined with "transpos"/"shift") produced false
# negatives on clearly-correct answers ("Exact transposition." / "modulates
# ... to a minor key"). These two custom checks match what was actually asked.

def _modulation_ok(version, ans):
    a = ans.lower()
    if not any(w in a for w in ("modulat", "new key", "moves to", "change", "shift")):
        return False
    maj, minr = "major" in a, "minor" in a
    return (maj and not minr) if version == "a" else (minr and not maj)


def _motif_ok(version, ans):
    a = ans.lower()
    negated = "not" in a or "isn't" in a or "isnt" in a
    says_transposition = "exact" in a or "same interval" in a or ("same" in a and not negated)
    if version == "a":
        return says_transposition and not negated
    return negated and ("exact" in a or "transpos" in a or "differ" in a or "alter" in a)


CUSTOM_CHECKS = {"modulation": _modulation_ok, "motif": _motif_ok}


def load_item(phenomenon, item_id):
    f = EXP / "results/suite_c" / f"{phenomenon}_{item_id}_base_model.json"
    if not f.exists():
        return None
    return json.load(open(f))["item"]


def main():
    sheet = {r["clip"]: r for r in csv.DictReader(open(SHEET))}
    key = list(csv.DictReader(open(KEY)))

    rows = []
    for k in key:
        s = sheet.get(k["clip"])
        if not s:
            continue
        ans = s["your_answer"]
        if k["phenomenon"] in CUSTOM_CHECKS:
            correct = CUSTOM_CHECKS[k["phenomenon"]](k["version"], ans)
        else:
            item = load_item(k["phenomenon"], k["item"])
            if not item or k["phenomenon"] not in CHECKERS:
                continue
            is_a, is_b = CHECKERS[k["phenomenon"]](item)
            correct = bool(is_a(ans)) if k["version"] == "a" else bool(is_b(ans))
        rows.append({
            "clip": k["clip"], "phenomenon": k["phenomenon"], "item": k["item"],
            "version": k["version"], "answer": ans, "gt": k["ground_truth"],
            "confidence": int(s["confidence_1to5"] or 0), "correct": correct,
            "notes": s.get("notes", ""),
        })

    n = len(rows)
    acc = sum(r["correct"] for r in rows) / n
    print(f"HUMAN BASELINE (Rupali, audio-only, blind) -- {n} clips scored "
          f"(of {len(key)} in the key)\n")
    print(f"Overall per-clip accuracy: {sum(r['correct'] for r in rows)}/{n} = {acc:.0%}\n")

    # 2AFC: both versions of the same item correct
    by_item = defaultdict(dict)
    for r in rows:
        by_item[(r["phenomenon"], r["item"])][r["version"]] = r["correct"]
    pairs = [v for v in by_item.values() if "a" in v and "b" in v]
    twoafc = sum(1 for v in pairs if v["a"] and v["b"])
    print(f"2AFC paired accuracy (both A and B right): {twoafc}/{len(pairs)} = "
          f"{twoafc/len(pairs):.0%}  <- compare to model 2AFC in NUMBERS.md\n")

    print("By phenomenon:")
    byph = defaultdict(list)
    for r in rows:
        byph[r["phenomenon"]].append(r)
    for ph, rs in sorted(byph.items()):
        a = sum(r["correct"] for r in rs)
        pp = [v for (p, i), v in by_item.items() if p == ph and "a" in v and "b" in v]
        tw = sum(1 for v in pp if v["a"] and v["b"])
        print(f"  {ph:12} per-clip {a}/{len(rs)} = {a/len(rs):.0%}   "
              f"2AFC {tw}/{len(pp)} = {tw/len(pp):.0%}" if pp else
              f"  {ph:12} per-clip {a}/{len(rs)} = {a/len(rs):.0%}")

    # calibration: does confidence track correctness?
    print("\nCalibration (confidence 1-5 vs correctness):")
    byconf = defaultdict(list)
    for r in rows:
        byconf[r["confidence"]].append(r["correct"])
    for c in sorted(byconf):
        v = byconf[c]
        print(f"  confidence {c}: {sum(v)}/{len(v)} = {sum(v)/len(v):.0%}  (n={len(v)})")

    print(f"\nMISSES ({sum(1 for r in rows if not r['correct'])}):")
    for r in rows:
        if r["correct"]:
            continue
        print(f"\n[{r['clip']}] {r['phenomenon']} ({r['item']}, v{r['version']}) conf={r['confidence']}")
        print(f"   your answer: {r['answer']}")
        print(f"   ground truth: {r['gt']}")
        if r["notes"]:
            print(f"   note: {r['notes']}")


if __name__ == "__main__":
    main()
