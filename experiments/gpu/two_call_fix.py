"""Two-call elicit-then-answer mitigation, crossed with derivation depth.

RECONSTRUCTION NOTICE. The original mitigation script was not preserved; Rupali
asked us to rebuild it. This is therefore NOT her code, and its absolute numbers
are NOT comparable to the 13% -> 68% (or the matched-subset 20% -> 60%) reported
in the draft. Only the baseline-vs-fix contrast computed WITHIN this script is
valid, because both arms here run on the same items, same scorer, same decoding.
Say so wherever these numbers appear.

WHAT IT RECONSTRUCTS. Two calls, with the report removed in the second -- the
"bottleneck" framing from the runbook's E8. Information can only reach the
answer through the model's own words:

  call 1 (elicit)  <report> + "state what it says, then say what it indicates"
  call 2 (answer)  <the model's own sentence, NOT the report> + the task question

The elicit wording is modelled on the battery's own `restate` probe, which is
the closest surviving artefact of the original:

    "The tool report above gives a similarity score between section 1 and
     section 3. State that number, then say whether it indicates the two
     sections are the same or different. One sentence."

WHY CROSS IT WITH DEPTH. The fix is currently a single number at one depth.
Crossing it with the ladder answers the question that makes it a contribution:
how far from the answer can the evidence sit before eliciting it stops helping?

  python gpu/two_call_fix.py --model qwen --phenom modulation_depth --items-from suite_gen
  python gpu/two_call_fix.py --model qwen --phenom structure --items-from format_sweep --all-transpose

Writes results/mechanism/two_call_<phenom>_<tag>.csv
"""
import argparse
import csv
import glob
import json
import sys
from collections import defaultdict
from pathlib import Path

GPU = Path(__file__).resolve().parent
EXP = GPU.parent
sys.path.insert(0, str(GPU))
sys.path.insert(0, str(EXP))
from musicprobe.config import RESULTS_ROOT  # noqa: E402
from eval_format_sweep import FMT, QUESTION, build_prompt, load_gen  # noqa: E402
from score_format_sweep import is_correct  # noqa: E402

# generic across phenomena, same shape as the battery's restate probe
ELICIT = ("The analysis result above is evidence about this piece. State what it "
          "says, then say what it indicates. One sentence.")

DEFAULT_FORMATS = {
    "modulation_depth": ["d0_verdict", "d1_target_key", "d2_pivot_chord",
                         "d3_pivot_pitches"],
    "cadence_depth": ["d0_verdict", "d1_target_key", "d2_pivot_chord",
                      "d3_pivot_pitches"],
    "structure": ["F1_verbatim_answer", "F2_atomic_measure",
                  "F4_multifact_report"],
    "modulation": ["F1_verbatim_answer", "F2_atomic_measure",
                   "F4_multifact_report"],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--phenom", default="modulation_depth")
    ap.add_argument("--items-from", default="suite_gen")
    ap.add_argument("--all-transpose", action="store_true")
    ap.add_argument("--formats", default=None, help="comma-separated override")
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    phenom = a.phenom
    formats = (a.formats.split(",") if a.formats
               else DEFAULT_FORMATS.get(phenom, ["F4_multifact_report"]))

    pat = ("scaled*_base_model.json" if a.all_transpose
           else "scaled*_t+0_base_model.json")
    if a.items_from not in ("suite_c", "format_sweep"):
        pat = "*.json"
    files = sorted(glob.glob(str(RESULTS_ROOT / a.items_from / f"{phenom}_*{pat}")))
    items = [json.load(open(f))["item"] for f in files]
    if a.limit:
        items = items[:a.limit]
    tag = {"qwen": "base_model"}.get(a.model, a.model)
    print(f"{len(items)} items x {len(formats)} formats x 2 versions x 2 arms, "
          f"model={a.model}", flush=True)

    gen = load_gen(a.model)
    rows = []
    for n, it in enumerate(items):
        for version in ("a", "b"):
            gt = it.get(f"ground_truth_{version}")
            fmts = FMT[phenom](it[f"tool_report_{version}"], version, gt)
            for fmt in formats:
                if fmt not in fmts:
                    continue
                # --- arm 1: single call, exactly the sweep's own prompt ---
                single = gen(build_prompt(phenom, fmts[fmt], False), None)
                # --- arm 2: elicit, then answer with the report REMOVED ---
                step1 = gen(f"{fmts[fmt]}\n\n{ELICIT}", None)
                step2 = gen(f"{' '.join(step1.split())}\n\n{QUESTION[phenom]}", None)
                rows.append({
                    "item_id": it["item_id"], "version": version, "format": fmt,
                    "single_correct": int(is_correct(phenom, version, single)),
                    "twocall_correct": int(is_correct(phenom, version, step2)),
                    "single": " ".join(single.split())[:200],
                    "elicited": " ".join(step1.split())[:300],
                    "twocall": " ".join(step2.split())[:200]})
        if (n + 1) % 10 == 0:
            print(f"  {n+1}/{len(items)}", flush=True)

    out = RESULTS_ROOT / "mechanism" / f"two_call_{phenom}_{tag}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nwrote {out}")

    byfmt = defaultdict(lambda: defaultdict(dict))
    for r in rows:
        byfmt[r["format"]][r["item_id"]][r["version"]] = (
            r["single_correct"], r["twocall_correct"])
    print(f"\nTWO-CALL FIX x DEPTH -- {tag} / {phenom} (pair-level, no-audio)")
    print(f"{'format':24s} {'single':>8s} {'two-call':>9s} {'delta':>7s}")
    for fmt in formats:
        d = byfmt.get(fmt)
        if not d:
            continue
        full = [v for v in d.values() if len(v) == 2]
        if not full:
            continue
        s = 100 * sum(all(x[0] for x in v.values()) for v in full) / len(full)
        t = 100 * sum(all(x[1] for x in v.values()) for v in full) / len(full)
        print(f"{fmt:24s} {s:7.0f}% {t:8.0f}% {t - s:+6.0f}pp")


if __name__ == "__main__":
    main()
