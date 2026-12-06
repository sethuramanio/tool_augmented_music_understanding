"""Standard chain-of-thought baseline, crossed with derivation depth (2026-12-05).

WHY, AND WHY SEPARATE FROM two_call_fix.py. Reviewer 7111-M8: the two-call
mitigation (gpu/two_call_fix.py) REMOVES the report in its second call by
design -- that inevitably loses information (structure d1: 100%->62%), so a
null/negative result there doesn't tell you whether externalising reasoning
in general fails, only that THIS specific withhold-the-report procedure does.
Standard CoT keeps the report visible throughout and just asks the model to
reason before answering -- the natural, uncontaminated comparison the
reviewer asked for.

  single call            <report> + question, answer directly
  standard CoT            <report> + question + "think step by step first"

Same items/formats as two_call_fix.py's DEFAULT_FORMATS, same scorer, same
decoding otherwise, so the three numbers (single / two-call / standard-CoT)
are directly comparable per the reviewer's own request.

  python gpu/eval_cot_baseline.py --model qwen --phenom modulation_depth
  python gpu/eval_cot_baseline.py --model af3 --phenom modulation_depth

Writes results/mechanism/cot_baseline_<phenom>_<tag>.csv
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
# CoT preambles eat the token budget before reaching the answer (same issue
# already documented for the knowledge-probe cot framing) -- generous headroom.
COT_MAX_NEW_TOKENS = 500


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--phenom", default="modulation_depth")
    ap.add_argument("--items-from", default="suite_gen")
    ap.add_argument("--all-transpose", action="store_true")
    ap.add_argument("--formats", default=None)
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
    print(f"{len(items)} items x {len(formats)} formats x 2 versions, "
          f"model={a.model}", flush=True)

    # standard single-call generation uses the shared load_gen at its default
    # max_new_tokens; the CoT call needs its own generous-token generator.
    gen = load_gen(a.model)
    gen_cot = load_gen(a.model, max_new_tokens=COT_MAX_NEW_TOKENS) if a.model == "qwen" else gen

    rows = []
    for n, it in enumerate(items):
        for version in ("a", "b"):
            gt = it.get(f"ground_truth_{version}")
            fmts = FMT[phenom](it[f"tool_report_{version}"], version, gt)
            for fmt in formats:
                if fmt not in fmts:
                    continue
                base_prompt = build_prompt(phenom, fmts[fmt], False)
                single = gen(base_prompt, None)
                cot_prompt = (f"{base_prompt}\n\nThink step by step, then give "
                              f"your final answer on the last line.")
                cot = gen_cot(cot_prompt, None)
                rows.append({
                    "item_id": it["item_id"], "version": version, "format": fmt,
                    "single_correct": int(is_correct(phenom, version, single)),
                    "cot_correct": int(is_correct(phenom, version, cot)),
                    "single": " ".join(single.split())[:200],
                    "cot": " ".join(cot.split())})
        if (n + 1) % 10 == 0:
            print(f"  {n+1}/{len(items)}", flush=True)

    out = RESULTS_ROOT / "mechanism" / f"cot_baseline_{phenom}_{tag}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nwrote {out}")

    byfmt = defaultdict(lambda: defaultdict(dict))
    for r in rows:
        byfmt[r["format"]][r["item_id"]][r["version"]] = (r["single_correct"], r["cot_correct"])
    print(f"\nSTANDARD CoT x DEPTH -- {tag} / {phenom} (pair-level, no-audio)")
    print(f"{'format':24s} {'single':>8s} {'cot':>7s} {'delta':>7s}")
    for fmt in formats:
        d = byfmt.get(fmt)
        if not d:
            continue
        full = [v for v in d.values() if len(v) == 2]
        if not full:
            continue
        s = 100 * sum(all(x[0] for x in v.values()) for v in full) / len(full)
        c = 100 * sum(all(x[1] for x in v.values()) for v in full) / len(full)
        print(f"{fmt:24s} {s:7.0f}% {c:6.0f}% {c - s:+6.0f}pp")


if __name__ == "__main__":
    main()
