"""Full confidence-interval audit of every new number from this session
(2026-12-06), Reviewer 7111-M6 ("confidence intervals appear only for Delta
in Table 2").

METHODOLOGY, matched to what the paper already does for each data source,
not a single one-size-fits-all method:
  - suite_gen/modulation_depth ladder (Qwen3-Omni, text-only baseline, CoT,
    two-call): item-level bootstrap over the 72 (or 40) PAIRS. This matches
    PINNED_NUMBERS.md's own stated convention for this exact battery
    ("item-bootstrap 95% CIs") -- these items are NOT transpositions of a
    shared base realization the way the older suite_c/format_sweep battery
    is, so no clustering is needed or appropriate here.
  - GuitarSet / verification follow-rates: Wilson score interval, not
    bootstrap. Several of these are small-n all-success samples (Gemini
    2.5 Flash 5/5, Gemini 3.6 Flash 9/9, Qwen 60/60 synthetic) where a
    naive bootstrap of an all-1s sample degenerates to [100,100] -- that
    is overconfident and wrong. Wilson correctly reflects real uncertainty
    at small n.
  - tempo_bpm (continuous MAE): bootstrap directly on the per-item absolute
    errors, not a proportion.
  - Deltas (single vs. cot, single vs. two-call): PAIRED bootstrap -- the
    delta is computed WITHIN each resample from the same resampled set of
    items, not from two independently-bootstrapped arms, since single and
    cot/two-call are the same items under two conditions.

  python analysis/full_ci_audit.py

Writes results/mechanism/full_ci_audit.json (every number + CI) and
prints a report.
"""
import glob
import json
import math
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

random.seed(20261206)
EXP = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EXP / "gpu"))
from score_format_sweep import is_correct  # noqa: E402


def item_bootstrap_ci(pair_bools, n=10000):
    """pair_bools = [0/1, ...] one per PAIR (already AND-ed across a/b).
    Plain item-level bootstrap (no clustering) -- matches PINNED_NUMBERS.md's
    convention for the suite_gen ladder battery.

    FIX (2026-12-06): at the 0%/100% boundary (all-0 or all-1 data), a
    bootstrap resample of an all-identical vector can ONLY ever reproduce
    that same vector -- it has literally zero resampling variance, so it
    returns a degenerate [0,0] or [100,100] CI. That UNDERSTATES the real
    finite-n uncertainty (0/40 doesn't rule out a true rate up to ~8-9%).
    Use the Wilson interval at that boundary instead; bootstrap everywhere
    else, where it's the established convention for this battery."""
    if not pair_bools:
        return (float("nan"), float("nan"))
    k = sum(pair_bools)
    total = len(pair_bools)
    if k == 0 or k == total:
        return wilson_ci(k, total)
    means = []
    for _ in range(n):
        s = sum(pair_bools[random.randrange(total)] for _ in range(total))
        means.append(s / total)
    means.sort()
    return (100 * means[int(0.025 * n)], 100 * means[int(0.975 * n)])


def paired_delta_ci(pair_bools_a, pair_bools_b, n=10000):
    """Paired bootstrap on (mean(b) - mean(a)), resampling PAIR INDICES
    jointly so the same resample is used for both arms -- correct for a
    within-item comparison (single-call vs. cot/two-call on the same items)."""
    k = len(pair_bools_a)
    assert k == len(pair_bools_b)
    deltas = []
    for _ in range(n):
        idx = [random.randrange(k) for _ in range(k)]
        a = sum(pair_bools_a[i] for i in idx) / k
        b = sum(pair_bools_b[i] for i in idx) / k
        deltas.append(100 * (b - a))
    deltas.sort()
    return (deltas[int(0.025 * n)], deltas[int(0.975 * n)])


def wilson_ci(k, n, z=1.96):
    """95% Wilson score interval for a binomial proportion -- correct at
    small n and at the k=n / k=0 boundary, unlike a naive bootstrap."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    half = (z / denom) * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2))
    return (100 * max(0, center - half), 100 * min(1, center + half))


def boot_continuous_ci(values, stat=lambda v: sum(v) / len(v), n=10000):
    """Bootstrap CI on a continuous statistic (e.g. MAE), not a proportion."""
    if not values:
        return (float("nan"), float("nan"))
    k = len(values)
    stats = []
    for _ in range(n):
        sample = [values[random.randrange(k)] for _ in range(k)]
        stats.append(stat(sample))
    stats.sort()
    return (stats[int(0.025 * n)], stats[int(0.975 * n)])


def load_ladder_pairs(tag_glob, phenom="modulation_depth"):
    """-> {rung: [1/0 per pair]} for a suite_gen-battery model tag."""
    cells = defaultdict(lambda: defaultdict(dict))
    for f in glob.glob(str(EXP / f"results/format_sweep/{phenom}_*_{tag_glob}.json")):
        d = json.load(open(f))
        iid = d["item"]["item_id"]
        for r in d["results"]:
            if r.get("with_audio"):
                continue
            cells[r["format"]][iid][r["version"]] = is_correct(phenom, r["version"], r["raw_response"])
    out = {}
    for fmt, items in cells.items():
        out[fmt] = [int(ab["a"] and ab["b"]) for ab in items.values() if "a" in ab and "b" in ab]
    return out


def main():
    report = {}

    # --- A. Qwen3-Omni Instruct ---
    print("=== Qwen3-Omni Instruct (item-level bootstrap, n=72) ===")
    pairs = load_ladder_pairs("qwen3omni_instruct")
    for rung in ("d0_verdict", "d1_target_key", "d2_pivot_chord", "d3_pivot_pitches"):
        v = pairs.get(rung, [])
        pct = 100 * sum(v) / len(v) if v else float("nan")
        lo, hi = item_bootstrap_ci(v)
        print(f"  {rung:20} {pct:5.1f}% [{lo:.1f},{hi:.1f}]  n={len(v)}")
        report[f"qwen3_instruct_{rung}"] = {"pct": pct, "ci": [lo, hi], "n": len(v)}

    # --- B. Qwen3-Omni Thinking, AUDITED (via </think> rule) ---
    print("\n=== Qwen3-Omni Thinking, AUDITED (item-level bootstrap, n=40) ===")
    cells = defaultdict(lambda: defaultdict(dict))
    resolved = defaultdict(lambda: [0, 0])
    for f in glob.glob(str(EXP / "results/format_sweep/modulation_depth_*_qwen3omni_thinking.json")):
        d = json.load(open(f))
        iid = d["item"]["item_id"]
        for r in d["results"]:
            resp = r["raw_response"]
            closed = "</think>" in resp
            resolved[r["format"]][1] += 1
            resolved[r["format"]][0] += int(closed)
            final = resp.split("</think>", 1)[1] if closed else ""
            ok = is_correct(d["phenom"], r["version"], final) if closed else False
            cells[r["format"]][iid][r["version"]] = ok
    for rung in ("d0_verdict", "d1_target_key", "d2_pivot_chord", "d3_pivot_pitches"):
        v = [int(ab["a"] and ab["b"]) for ab in cells[rung].values() if "a" in ab and "b" in ab]
        pct = 100 * sum(v) / len(v) if v else float("nan")
        lo, hi = item_bootstrap_ci(v)
        res_k, res_n = resolved[rung]
        res_lo, res_hi = wilson_ci(res_k, res_n)
        print(f"  {rung:20} audited={pct:5.1f}% [{lo:.1f},{hi:.1f}]  n={len(v)} pairs"
              f"   | resolution={100*res_k/res_n:.1f}% [{res_lo:.1f},{res_hi:.1f}] (n={res_n} responses)")
        report[f"qwen3_thinking_audited_{rung}"] = {
            "pct": pct, "ci": [lo, hi], "n": len(v),
            "resolution_pct": 100 * res_k / res_n, "resolution_ci": [res_lo, res_hi]}

    # --- C. Text-only LLM baseline ---
    print("\n=== Text-only LLM baseline, Qwen2.5-7B-Instruct (item-level bootstrap, n=72) ===")
    cells = defaultdict(lambda: defaultdict(dict))
    for f in glob.glob(str(EXP / "results/text_llm_baseline/*.json")):
        d = json.load(open(f))
        iid = d["item"]["item_id"]
        for r in d["results"]:
            cells[r["format"]][iid][r["version"]] = is_correct(d["phenom"], r["version"], r["raw_response"])
    for rung in ("d0_verdict", "d1_target_key", "d2_pivot_chord", "d3_pivot_pitches", "d_full_report"):
        v = [int(ab["a"] and ab["b"]) for ab in cells[rung].values() if "a" in ab and "b" in ab]
        pct = 100 * sum(v) / len(v) if v else float("nan")
        lo, hi = item_bootstrap_ci(v)
        print(f"  {rung:20} {pct:5.1f}% [{lo:.1f},{hi:.1f}]  n={len(v)}")
        report[f"textllm_{rung}"] = {"pct": pct, "ci": [lo, hi], "n": len(v)}

    # --- D. tempo_bpm (continuous MAE) ---
    print("\n=== tempo_bpm MAE, bootstrap on the continuous error (n=60) ===")
    for tag in ("qwen", "af3", "music_flamingo"):
        rows = json.load(open(EXP / f"results/tempo_bpm/tempo_bpm_{tag}.json"))
        for cond in ("with_audio", "no_audio"):
            errs = [r["abs_error"] for r in rows if r["condition"] == cond and r["abs_error"] is not None]
            if not errs:
                continue
            mae = sum(errs) / len(errs)
            lo, hi = boot_continuous_ci(errs)
            print(f"  {tag:15} {cond:11} MAE={mae:5.1f} [{lo:.1f},{hi:.1f}]  n={len(errs)}")
            report[f"tempo_{tag}_{cond}"] = {"mae": mae, "ci": [lo, hi], "n": len(errs)}

    # --- E/F. CoT and two-call deltas (paired bootstrap) ---
    print("\n=== CoT baseline: single vs. cot, PAIRED delta CI (item-level, n=72) ===")
    for tag in ("base_model", "af3", "music_flamingo"):
        import csv
        path = EXP / f"results/mechanism/cot_baseline_modulation_depth_{tag}.csv"
        if not path.exists():
            continue
        rows = list(csv.DictReader(open(path)))
        by_fmt = defaultdict(lambda: defaultdict(dict))
        for r in rows:
            by_fmt[r["format"]][r["item_id"]][r["version"]] = (int(r["single_correct"]), int(r["cot_correct"]))
        for fmt, items in by_fmt.items():
            full = [v for v in items.values() if len(v) == 2]
            single = [int(all(x[0] for x in v.values())) for v in full]
            cot = [int(all(x[1] for x in v.values())) for v in full]
            if not single:
                continue
            s_pct, c_pct = 100 * sum(single) / len(single), 100 * sum(cot) / len(cot)
            lo, hi = paired_delta_ci(single, cot)
            print(f"  {tag:15} {fmt:20} single={s_pct:5.1f}% cot={c_pct:5.1f}%  delta_CI=[{lo:+.1f},{hi:+.1f}]  n={len(single)}")
            report[f"cot_{tag}_{fmt}"] = {"single_pct": s_pct, "cot_pct": c_pct, "delta_ci": [lo, hi], "n": len(single)}

    print("\n=== Two-call: single vs. two-call, PAIRED delta CI (item-level, n=72) ===")
    for tag in ("af3", "music_flamingo"):
        import csv
        path = EXP / f"results/mechanism/two_call_modulation_depth_{tag}.csv"
        if not path.exists():
            continue
        rows = list(csv.DictReader(open(path)))
        by_fmt = defaultdict(lambda: defaultdict(dict))
        for r in rows:
            by_fmt[r["format"]][r["item_id"]][r["version"]] = (int(r["single_correct"]), int(r["twocall_correct"]))
        for fmt, items in by_fmt.items():
            full = [v for v in items.values() if len(v) == 2]
            single = [int(all(x[0] for x in v.values())) for v in full]
            two = [int(all(x[1] for x in v.values())) for v in full]
            if not single:
                continue
            s_pct, t_pct = 100 * sum(single) / len(single), 100 * sum(two) / len(two)
            lo, hi = paired_delta_ci(single, two)
            print(f"  {tag:15} {fmt:20} single={s_pct:5.1f}% two-call={t_pct:5.1f}%  delta_CI=[{lo:+.1f},{hi:+.1f}]  n={len(single)}")
            report[f"twocall_{tag}_{fmt}"] = {"single_pct": s_pct, "twocall_pct": t_pct, "delta_ci": [lo, hi], "n": len(single)}

    # --- G. Verification follow-rates (Wilson, small n) ---
    print("\n=== Verification follow-rates, Wilson 95% CI (small-n safe) ===")
    guitarset = {"Music Flamingo": (37, 37), "Qwen2.5-Omni": (17, 33), "Audio Flamingo 3": (6, 30),
                 "Gemini 2.5 Flash": (5, 5), "Gemini 3.6 Flash": (9, 9)}
    for name, (k, n) in guitarset.items():
        lo, hi = wilson_ci(k, n)
        print(f"  GuitarSet  {name:18} {k}/{n} = {100*k/n:5.1f}% [{lo:.1f},{hi:.1f}]")
        report[f"guitarset_follow_{name}"] = {"k": k, "n": n, "pct": 100 * k / n, "ci": [lo, hi]}
    synth_librosa = {"synthetic (Qwen)": (60, 60), "librosa (Qwen)": (56, 60)}
    for name, (k, n) in synth_librosa.items():
        lo, hi = wilson_ci(k, n)
        print(f"  {name:18}    {k}/{n} = {100*k/n:5.1f}% [{lo:.1f},{hi:.1f}]")
        report[f"verif_follow_{name}"] = {"k": k, "n": n, "pct": 100 * k / n, "ci": [lo, hi]}

    out = EXP / "results/mechanism/full_ci_audit.json"
    json.dump(report, open(out, "w"), indent=1)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
