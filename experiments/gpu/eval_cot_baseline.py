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
# 2026-12-08: 500 was only ever handed to Qwen (the other two silently fell
# back to load_gen's 200-token default), and 500 is thin for a real trace.
COT_MAX_NEW_TOKENS = 1024
# 2026-12-08: the instruction alone was not enough for AF3 -- it wrote one
# "[1] ..." step and stopped (median 74 chars). Prefill the assistant turn so
# every model must continue a numbered trace; applied to ALL models so the
# condition is identical across them.
COT_PREFILL = "Let's think step by step.\n1."


def final_answer(text):
    """Return only the model's final answer line.

    Prefers the last 'ANSWER:' marker; otherwise the last non-empty line. The
    whole point of the CoT condition is that the trace precedes the answer, so
    scoring the full string lets a mode word anywhere in the reasoning decide
    the item."""
    if not text:
        return ""
    lines = [x.strip() for x in text.splitlines() if x.strip()]
    if not lines:
        return ""
    for ln in reversed(lines):
        if "answer:" in ln.lower():
            return ln.split(":", 1)[1].strip() or ln
    return lines[-1]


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
    gen_cot = load_gen(a.model, max_new_tokens=COT_MAX_NEW_TOKENS, prefill=COT_PREFILL)   # every model, not just qwen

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
                # The earlier wording ("think step by step, then give your final
                # answer on the last line") produced one-sentence replies with no
                # trace at all -- median ~90 characters -- so the condition was not
                # testing chain-of-thought. Demand numbered steps, then a final line
                # in a fixed form, and score ONLY that line.
                # 2026-12-08: QUESTION itself ends "Answer in one sentence.", which
                # directly contradicts a request for a trace -- drop it for the CoT
                # call only (the ANSWER line below keeps the one-sentence form).
                cot_base = base_prompt.replace(" Answer in one sentence.", "")
                assert cot_base != base_prompt or "one sentence" not in base_prompt
                cot_prompt = (f"{cot_base}\n\nLet's think step by step. Write your "
                              f"reasoning as numbered steps, one per line. Then write "
                              f"the final line as exactly:\nANSWER: <one sentence>")
                cot_full = gen_cot(cot_prompt, None)
                cot = final_answer(cot_full)
                rows.append({
                    "item_id": it["item_id"], "version": version, "format": fmt,
                    "single_correct": int(is_correct(phenom, version, single)),
                    "cot_correct": int(is_correct(phenom, version, cot)),
                    "single": " ".join(single.split())[:200],
                    "cot": " ".join(cot.split()),
                    "cot_full": " ".join(cot_full.split()),
                    "cot_full_len": len(cot_full.strip()),
                    "cot_n_lines": len([x for x in cot_full.splitlines() if x.strip()])})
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
    import statistics
    lens = [r["cot_full_len"] for r in rows]
    nlin = [r["cot_n_lines"] for r in rows]
    print(f"\nTRACE CHECK -- did the model actually reason?")
    print(f"  median cot length: {statistics.median(lens):.0f} chars "
          f"(a one-sentence reply is ~90)")
    print(f"  median cot lines : {statistics.median(nlin):.0f}")
    print(f"  replies under 150 chars: {sum(1 for x in lens if x < 150)}/{len(lens)}")
    if statistics.median(lens) < 150:
        print("  WARNING: still one-liners -- the trace is not being produced, "
              "do not report this as a chain-of-thought condition")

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
