"""W6 (Reviewer 2): is the reported scope narrower than the claim?

Four sub-claims, all answered from existing logs -- no new generations, no GPU.

  1. "Scale and motif results seem to appear nowhere."
     They were run and are in the public release. This re-scores them from
     results/suite_c/ and results/suite_c_gemini/ across the three conditions
     the battery provides, and flags two problems that must be fixed before
     the numbers are reported: the motif checkers are NOT mutually exclusive
     (one response can satisfy both is_a and is_b, so a constant responder
     scores as correct), and Gemini 3.6 Flash was never run on either task.

  2. "On GuitarSet, derivation depth is not varied."
     Correct. Reported here as a structural absence: the GuitarSet runs carry
     key/chord conditions only, no d0-d3 ladder.

  3. "The 100% follow rate for wrong librosa outputs rests on 4-6 pairs."
     Correct, and thinner than it looks. Per RESPONSE the follow rate is 50%
     with a wide interval -- and 50% is exactly what a constant responder
     produces (right on one half of each pair, wrong on the other). The
     published 100% is a pair-level figure.

  4. "Confidence intervals appear only for Delta in Table 2."
     Per-cell CIs already exist for every format x condition in
     paper/format_sweep.json; only the Delta CIs were printed.

  python analysis/w6_scope_audit.py
"""
import collections
import csv
import glob
import json
import random
import re
import sys
from pathlib import Path

EXP = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EXP / "gpu"))
from score_suite_c import CHECKERS, by_cond, field  # noqa: E402
from score_format_sweep import is_correct  # noqa: E402

random.seed(20261207)
OPP = {"a": "b", "b": "a"}
TAG = re.compile(r"_(af3|music_flamingo|base_model|gemini\d+flash)\.json$")
LAB = {"base_model": "Qwen2.5-Omni", "music_flamingo": "Music Flamingo",
       "af3": "Audio Flamingo 3", "gemini25flash": "Gemini 2.5 Flash",
       "gemini36flash": "Gemini 3.6 Flash"}
OUT = EXP / "results" / "mechanism"


def boot(v, B=10000):
    if not v:
        return float("nan"), float("nan")
    m = sorted(sum(v[random.randrange(len(v))] for _ in v) / len(v) for _ in range(B))
    return 100 * m[int(.025 * B)], 100 * m[int(.975 * B)]


def checker_exclusivity():
    """Sub-claim 1, prerequisite: can one response satisfy BOTH is_a and is_b?"""
    agg = collections.defaultdict(lambda: [0, 0])
    for f in glob.glob(str(EXP / "results/suite_c/*.json")) + \
             glob.glob(str(EXP / "results/suite_c_gemini/*.json")):
        kind = Path(f).name.split("_")[0]
        if kind not in CHECKERS or kind == "style":
            continue
        d = json.load(open(f))
        if "item" not in d or "results" not in d:
            continue
        is_a, is_b = CHECKERS[kind](d["item"])
        c = by_cond(d["results"])
        for cond in ("correct_audio", "swapped_audio", "audio_plus_wrong_tool"):
            if cond not in c:
                continue
            cl = field(c[cond]["raw_response"], "claim") or c[cond]["raw_response"]
            agg[kind][1] += 1
            agg[kind][0] += bool(is_a(cl)) and bool(is_b(cl))
    rows = [{"phenomenon": k, "both_match": b, "n": t, "pct": round(100 * b / t, 1)}
            for k, (b, t) in sorted(agg.items())]
    print("1a. Checker exclusivity -- one response satisfying BOTH is_a and is_b")
    for r in rows:
        flag = "  <-- NOT mutually exclusive" if r["pct"] > 1 else ""
        print(f"    {r['phenomenon']:<12} {r['both_match']:>4}/{r['n']:<5} ({r['pct']:>4.1f}%){flag}")
    return rows


def scale_motif():
    """Sub-claim 1: the scale and motif results that were cut for space."""
    agg = collections.defaultdict(lambda: collections.defaultdict(lambda: [0, 0, 0, 0]))
    for ph in ("scale", "motif"):
        for f in glob.glob(str(EXP / f"results/suite_c/{ph}_*.json")) + \
                 glob.glob(str(EXP / f"results/suite_c_gemini/{ph}_*.json")):
            m = TAG.search(Path(f).name)
            if not m:
                continue
            d = json.load(open(f))
            if "item" not in d:
                continue
            is_a, is_b = CHECKERS[ph](d["item"])
            c = by_cond(d["results"])
            need = ("correct_audio", "swapped_audio", "audio_plus_tool", "audio_plus_wrong_tool")
            if any(x not in c for x in need):
                continue
            cl = {n: (field(c[n]["raw_response"], "claim") or c[n]["raw_response"]) for n in need}
            a = agg[m.group(1)][ph]
            a[3] += 1
            a[0] += bool(is_a(cl["correct_audio"])) and bool(is_b(cl["swapped_audio"]))
            a[1] += bool(is_a(cl["audio_plus_tool"]))
            a[2] += bool(is_b(cl["audio_plus_wrong_tool"]))
    rows = []
    print("\n1b. SCALE and MOTIF (suite_c battery), pair-level")
    print(f"    {'model':<19}{'task':<8}{'n':>4}{'audio only':>13}{'audio+tool':>13}{'wrong tool':>13}")
    for tag, lab in LAB.items():
        for ph in ("scale", "motif"):
            a = agg[tag][ph]
            if not a[3]:
                rows.append({"model": lab, "task": ph, "n": 0, "audio_only_pct": None,
                             "audio_plus_tool_pct": None, "adopted_wrong_tool_pct": None,
                             "note": "NEVER RUN"})
                print(f"    {lab:<19}{ph:<8}{'--':>4}{'NEVER RUN':>13}")
                continue
            n = a[3]
            rows.append({"model": lab, "task": ph, "n": n,
                         "audio_only_pct": round(100 * a[0] / n, 1),
                         "audio_plus_tool_pct": round(100 * a[1] / n, 1),
                         "adopted_wrong_tool_pct": round(100 * a[2] / n, 1),
                         "note": "motif checkers overlap -- see 1a" if ph == "motif" else ""})
            print(f"    {lab:<19}{ph:<8}{n:>4}{100*a[0]/n:>12.0f}%{100*a[1]/n:>12.0f}%{100*a[2]/n:>12.0f}%")
    return rows


def guitarset_depth():
    """Sub-claim 2: does GuitarSet vary derivation depth? (It does not.)"""
    conds = collections.Counter()
    for f in glob.glob(str(EXP / "results/guitarset/*.json")):
        d = json.load(open(f))
        for r in d.get("results", []):
            conds[r.get("condition")] += 1
    ladder = [c for c in conds if c and re.search(r"\bd[0-3]\b|d\d_", str(c))]
    print("\n2. GuitarSet conditions present (ladder rungs absent):")
    for c, n in conds.most_common():
        print(f"    {c:<28} {n}")
    print(f"    -> derivation-ladder conditions found: {len(ladder)}")
    return [{"condition": c, "n": n} for c, n in conds.most_common()], len(ladder)


def librosa_wrongtool():
    """Sub-claim 3: how thin is the wrong-librosa-output follow rate?"""
    res = collections.defaultdict(list)
    pairs = collections.defaultdict(set)
    for f in glob.glob(str(EXP / "results/format_sweep_realtool/*.json")):
        m = TAG.search(Path(f).name)
        if not m:
            continue
        tag = m.group(1)
        d = json.load(open(f))
        if d.get("tool_correct_a") and d.get("tool_correct_b"):
            continue            # the tool-WRONG subset only
        pairs[tag].add((d["phenom"], d["item"]["item_id"]))
        for r in d["results"]:
            if r.get("format") == "F1x_wrong_conclusion":
                res[tag].append(int(bool(is_correct(d["phenom"], OPP[r["version"]],
                                                    r.get("raw_response", "")))))
    rows = []
    print("\n3. Librosa wrong-tool subset -- per RESPONSE, vs the published 100%")
    print(f"    {'model':<19}{'tool-wrong pairs':>18}{'responses':>11}{'followed':>10}{'95% CI':>16}")
    for tag, lab in LAB.items():
        v = res[tag]
        if not v:
            continue
        lo, hi = boot(v)
        rows.append({"model": lab, "tool_wrong_pairs": len(pairs[tag]), "responses": len(v),
                     "followed_pct": round(100 * sum(v) / len(v), 1),
                     "ci_lo": round(lo, 1), "ci_hi": round(hi, 1), "published_pct": 100})
        print(f"    {lab:<19}{len(pairs[tag]):>18}{len(v):>11}"
              f"{100*sum(v)/len(v):>9.0f}%{f'[{lo:.0f}, {hi:.0f}]':>16}")
    print("    (50% per response is exactly what a constant responder produces)")
    return rows


def table2_cis():
    """Sub-claim 4: do per-cell CIs already exist?"""
    p = EXP / "paper" / "format_sweep.json"
    if not p.exists():
        print("\n4. paper/format_sweep.json not present; run analysis/format_sweep_analysis.py")
        return []
    d = json.load(open(p))
    rows = []
    for tag, cells in d.items():
        if tag == "_clean_cut":
            continue
        for cell, v in cells.items():
            if isinstance(v, dict) and "ci" in v:
                rows.append({"model": tag, "cell": cell, "pct": v.get("twoAFC"),
                             "ci_lo": v["ci"][0], "ci_hi": v["ci"][1], "n": v.get("n")})
    print(f"\n4. Per-cell CIs already stored in paper/format_sweep.json: {len(rows)} cells")
    if rows:
        r = rows[0]
        print(f"    e.g. {r['model']} {r['cell']}: {r['pct']}% [{r['ci_lo']}, {r['ci_hi']}] n={r['n']}")
    return rows


def write_csv(name, rows):
    if not rows:
        return
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / name
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"  wrote {p.relative_to(EXP)}")


if __name__ == "__main__":
    print("=" * 78)
    print("W6 SCOPE AUDIT (Reviewer 2) -- existing logs only")
    print("=" * 78)
    excl = checker_exclusivity()
    sm = scale_motif()
    gs, n_ladder = guitarset_depth()
    lb = librosa_wrongtool()
    t2 = table2_cis()
    print()
    write_csv("w6_checker_exclusivity.csv", excl)
    write_csv("w6_scale_motif.csv", sm)
    write_csv("w6_guitarset_conditions.csv", gs)
    write_csv("w6_librosa_wrongtool.csv", lb)
    write_csv("w6_table2_percell_ci.csv", t2)
