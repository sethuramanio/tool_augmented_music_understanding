"""Scorer for the scaled self-consistency runs (way-forward item 4,
results/suite_c/selfconsistency_scaled_<kind>.json). Reuses the exact
CHECKERS/field() logic from score_suite_c.py so the "reasoned_correct"
number here is directly comparable to that script's "audio_plus_tool_correct"
number -- the whole point of this experiment is to see whether
elicit-then-reason-from-your-own-claim beats hand-the-tool-text on the
same items.

  python gpu/score_selfconsistency.py
"""
import glob
import json
import sys
from pathlib import Path
from collections import defaultdict

GPU_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(GPU_DIR))
from score_suite_c import field, CHECKERS  # noqa: E402

RESULTS = GPU_DIR.parent / "results" / "suite_c"


import re


def elicit_correct(kind, item, version, acc):
    """True/False if this phenomenon's elicit step has a checkable ground
    truth and it was gotten right; None if not checkable this way."""
    if kind == "cadence":
        gt_key = "tool_report_a" if version == "a" else "tool_report_b"
        bar7 = re.search(r"bar7=([A-G][#b]?7?m?)", item[gt_key]).group(1)
        bar8 = re.search(r"bar8=([A-G][#b]?7?m?)", item[gt_key]).group(1)
        s7, s8 = (acc.get("stated_second_to_last") or ""), (acc.get("stated_final") or "")
        return bar7[0].lower() in s7.lower() and bar8[0].lower() in s8.lower()
    if kind == "modulation":
        return bool(acc.get("bar9_correct")) and bool(acc.get("bar10_correct"))
    if kind == "style":
        return bool(acc.get("chord_type_correct")) and bool(acc.get("tempo_feel_correct"))
    if kind == "motif":
        true_key = "phrase1_intervals_semitones" if version == "a" else "phrase2_intervals_semitones"
        # version a: phrase2 should match phrase1 (transposition); version b: should differ (altered)
        p1 = re.search(r"\[([^\]]+)\]", item["tool_report_a"]).group(1)
        stated_p2 = (acc.get("stated_phrase2") or "").replace(" ", "")
        true_p2 = re.search(r"phrase2_intervals_semitones:\s*\[([^\]]+)\]",
                            item["tool_report_a"] if version == "a" else item["tool_report_b"]).group(1)
        return stated_p2 == true_p2.replace(" ", "") or stated_p2 == f"[{true_p2}]".replace(" ", "")
    return None  # scale, structure: open-ended elicit, no cheap ground-truth check here


def score_kind(kind):
    path = RESULTS / f"selfconsistency_scaled_{kind}.json"
    if not path.exists():
        return []
    data = json.load(open(path))
    rows = []
    for item_id, entry in data.items():
        item = entry["item"]
        is_a, is_b = CHECKERS[kind](item)
        by_version = {r["version"]: r for r in entry["results"]}
        claim_a = field(by_version["a"]["reasoned_raw"], "claim")
        claim_b = field(by_version["b"]["reasoned_raw"], "claim")
        rows.append({
            "kind": kind, "item_id": item_id,
            "elicit_a_correct": elicit_correct(kind, item, "a", by_version["a"]["elicited_accuracy"]),
            "elicit_b_correct": elicit_correct(kind, item, "b", by_version["b"]["elicited_accuracy"]),
            "reasoned_a_correct": bool(is_a(claim_a)),
            "reasoned_b_correct": bool(is_b(claim_b)),
            "reasoned_sensitivity": (claim_a or "").strip().lower() != (claim_b or "").strip().lower(),
            "claim_a": claim_a, "claim_b": claim_b,
        })
    return rows


def main():
    all_rows = []
    for kind in ("modulation", "cadence", "scale", "style", "motif", "structure"):
        rows = score_kind(kind)
        all_rows.extend(rows)
        if not rows:
            continue
        n = len(rows)
        a_correct = sum(r["reasoned_a_correct"] for r in rows)
        b_correct = sum(r["reasoned_b_correct"] for r in rows)
        sens = sum(r["reasoned_sensitivity"] for r in rows)
        print(f"\n=== {kind} (n={n}) ===")
        for ver in ("a", "b"):
            checkable = [r for r in rows if r[f"elicit_{ver}_correct"] is not None]
            if checkable:
                ec = sum(r[f"elicit_{ver}_correct"] for r in checkable)
                print(f"  elicit_{ver}_correct (perception):            {ec}/{len(checkable)} = {ec/len(checkable):.0%}")
        print(f"  reasoned_a_correct (from own elicited claim): {a_correct}/{n} = {a_correct/n:.0%}")
        print(f"  reasoned_b_correct (from own elicited claim): {b_correct}/{n} = {b_correct/n:.0%}")
        print(f"  reasoned_sensitivity (claim differs a vs b):  {sens}/{n} = {sens/n:.0%}")

    out_path = RESULTS / "selfconsistency_scored.json"
    with open(out_path, "w") as f:
        json.dump(all_rows, f, indent=2)
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
