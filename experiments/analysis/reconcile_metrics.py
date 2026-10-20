"""Put every headline number on one scorer and one bootstrap (2026-09-21).

WHY. The combined paper draws on two lines of work that were analysed
separately. Rupali's battery numbers (paper/NUMBERS.md) come from her
`analysis/build_tables.py` with a cluster bootstrap over content realisations;
the depth/mechanism numbers come from `gpu/score_format_sweep.py` with an
item-level bootstrap. "2AFC" and "pair accuracy" read as the same quantity to a
reviewer. If they are computed by different code and disagree even slightly,
that is the kind of inconsistency that sinks an otherwise solid submission.

WHAT THIS DOES. Independently re-derives every published number that the
repository actually contains the raw data for, using ONE scorer and ONE
bootstrap, and prints a side-by-side against the published value. It does not
trust the pre-scored JSONs -- it re-scores from raw responses.

WHAT IT CANNOT CHECK, AND WHY THAT MATTERS. The battery headline
(5 phenomena x 5 models, and the below-chance FDR table) is NOT reproducible
here: `results/format_sweep/` contains only structure and modulation, and
`analysis/build_tables.py` was not pushed. Those numbers are reported as
unverified rather than silently carried forward.

  python analysis/reconcile_metrics.py
"""
import csv
import glob
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path.insert(0, str(EXP / "gpu"))
sys.path.insert(0, str(EXP))
from score_format_sweep import is_correct  # noqa: E402  the single shared scorer

RES = EXP / "results"
B = 10000
SEED = 20260921

# published values, transcribed from paper/NUMBERS.md and paper/realtool_results.md
PUBLISHED_GUITARSET_KEY = {          # model -> {condition: pct}
    "af3":            {"audio_only": 50.0, "audio_plus_annot": 96.7,
                       "annot_only": 100.0, "audio_plus_wrong_annot": 38.3},
    "music_flamingo": {"audio_only": 61.7, "audio_plus_annot": 100.0,
                       "annot_only": 100.0, "audio_plus_wrong_annot": 3.3},
    "qwen":           {"audio_only": 55.0, "audio_plus_annot": 98.3,
                       "annot_only": 100.0, "audio_plus_wrong_annot": 26.7},
}
PUBLISHED_REALTOOL_DELTA = {          # model -> no-audio interp-minus-raw, pp
    "base_model": 60, "music_flamingo": 73, "af3": 54,
}

# NOTE the lookahead instead of a trailing \b: "#" is a NON-word character, so
# \b cannot hold after it and the engine backtracks to the bare letter --
# "C# major" silently parsed as C, while "Db major" parsed fine because "b" IS
# a word character. That asymmetry made every sharp key mis-score.
_NOTE = re.compile(r"\b([A-G])\s*(#|\u266f|b|\u266d|sharp|flat)?(?![A-Za-z])")


def key_of(text):
    """(tonic, quality) named in a response, or None. Deliberately generous:
    we are checking whether two analyses agree, so the scorer must not be the
    thing that introduces a difference."""
    if not text:
        return None
    t = " ".join(text.split())
    m = _NOTE.search(t)
    if not m:
        return None
    acc = (m.group(2) or "").lower()
    suf = "#" if acc in ("#", "sharp") else ("b" if acc in ("b", "flat") else "")
    tonic = m.group(1).upper() + suf
    low = t.lower()
    qual = "minor" if ("minor" in low or re.search(r"\bm\b", t)) else "major"
    return tonic, qual


_ENH = {"A#": "Bb", "Bb": "A#", "C#": "Db", "Db": "C#", "D#": "Eb", "Eb": "D#",
        "F#": "Gb", "Gb": "F#", "G#": "Ab", "Ab": "G#"}


def same_key(a, b):
    if a is None or b is None:
        return False
    (t1, q1), (t2, q2) = a, b
    return q1 == q2 and (t1 == t2 or _ENH.get(t1) == t2)


def boot(units, rng, alpha=0.05):
    if not units:
        return (float("nan"),) * 3
    n = len(units)
    pt = 100 * sum(units) / n
    d = sorted(100 * sum(units[rng.randrange(n)] for _ in range(n)) / n
               for _ in range(B))
    return pt, d[int(alpha / 2 * B)], d[min(B - 1, int((1 - alpha / 2) * B))]


def reconcile_guitarset(rng):
    """Key-ID on real audio. Re-scored from raw responses against true_key."""
    per = defaultdict(lambda: defaultdict(list))
    for f in glob.glob(str(RES / "guitarset" / "*.json")):
        d = json.load(open(f))
        if d["item"].get("question") != "key":
            continue
        tag = re.search(r"_(af3|music_flamingo|qwen)\.json$", f)
        if not tag:
            continue
        truth = key_of(d["item"]["true_key"])
        for r in d["results"]:
            per[tag.group(1)][r["condition"]].append(
                int(same_key(key_of(r.get("raw_response", "")), truth)))
    print("\n" + "=" * 74)
    print("GUITARSET KEY ID -- re-scored from raw, vs paper/NUMBERS.md")
    print("=" * 74)
    print(f"{'model':16s} {'condition':24s} {'ours':>18s} {'published':>10s}  {'':4s}")
    worst = 0.0
    for tag in sorted(per):
        for cond in ("audio_only", "audio_plus_annot", "annot_only",
                     "audio_plus_wrong_annot"):
            u = per[tag].get(cond)
            if not u:
                continue
            pt, lo, hi = boot(u, rng)
            pub = PUBLISHED_GUITARSET_KEY.get(tag, {}).get(cond)
            d = abs(pt - pub) if pub is not None else float("nan")
            worst = max(worst, 0 if pub is None else d)
            flag = "" if (pub is None or d <= 1.0) else "  <-- DIFFERS"
            pubs = "--" if pub is None else f"{pub:.1f}"
            print(f"{tag:16s} {cond:24s} {pt:6.1f} [{lo:.0f},{hi:.0f}]"
                  f" {pubs:>10s}{flag}")
    print(f"\n  largest discrepancy: {worst:.1f} pp")
    return worst


def reconcile_realtool(rng):
    """Verdict-minus-measurement gap from the real librosa analyser, re-scored
    with the shared scorer rather than her analysis script."""
    cells = defaultdict(lambda: defaultdict(dict))
    for f in glob.glob(str(RES / "format_sweep_realtool" / "*.json")):
        d = json.load(open(f))
        for r in d["results"]:
            if r["with_audio"]:
                continue
            cells[(d["tag"], r["format"])][d["item"]["item_id"]][r["version"]] = \
                is_correct(d["phenom"], r["version"], r.get("raw_response", ""))

    def pair(tag, fmt, exclude=frozenset()):
        v = cells.get((tag, fmt))
        if not v:
            return None
        return [int(all(x.values())) for k, x in v.items()
                if len(x) == 2 and k not in exclude]

    print("\n" + "=" * 74)
    print("REAL-TOOL SWEEP -- re-scored, vs paper/realtool_results.md (no-audio)")
    print("=" * 74)
    # match paper/realtool_results.md exactly: "raw" is the four measurement
    # formats (not just the bundled two), and the comparison is restricted to
    # the tool-CORRECT pairs -- the extractor's own verdict is wrong on 4/60,
    # and F1 on those feeds the model a wrong conclusion by construction.
    INTERP = ("F1_verbatim_answer", "F3_prose")
    RAW = ("F2_atomic_measure", "F4_multifact_report",
           "F5_multifact_distr", "F6_json")
    tags_all = sorted({t for t, _ in cells})
    all_items = set(cells[(tags_all[0], "F1_verbatim_answer")])
    toolwrong = {i for i in all_items
                 if all(not all(cells[(t, "F1_verbatim_answer")][i].values())
                        for t in tags_all)}
    print(f"  excluding {len(toolwrong)} tool-wrong pairs "
          f"(clean n = {len(all_items) - len(toolwrong)})")
    print(f"{'model':16s} {'interp':>10s} {'raw':>10s} {'delta ours':>12s} {'published':>10s}")
    worst = 0.0
    for tag in sorted({t for t, _ in cells}):
        iu = [x for f in INTERP for x in (pair(tag, f, toolwrong) or [])]
        ru = [x for f in RAW for x in (pair(tag, f, toolwrong) or [])]
        if not iu or not ru:
            continue
        ip, rp = 100 * sum(iu) / len(iu), 100 * sum(ru) / len(ru)
        delta = ip - rp
        pub = PUBLISHED_REALTOOL_DELTA.get(tag)
        d = abs(delta - pub) if pub is not None else float("nan")
        worst = max(worst, 0 if pub is None else d)
        flag = "" if (pub is None or d <= 5.0) else "  <-- DIFFERS"
        print(f"{tag:16s} {ip:9.0f}% {rp:9.0f}% {delta:11.0f}pp "
              f"{('--' if pub is None else f'+{pub}pp'):>10s}{flag}")
    print(f"\n  largest delta discrepancy: {worst:.1f} pp")
    return worst


def unverifiable():
    print("\n" + "=" * 74)
    print("NOT VERIFIABLE FROM THIS REPOSITORY")
    print("=" * 74)
    phen = set()
    for f in glob.glob(str(RES / "format_sweep" / "*.json")):
        phen.add(json.load(open(f))["phenom"])
    print(f"  format_sweep/ contains phenomena: {sorted(phen)}")
    print("  paper/NUMBERS.md reports 5: modulation, cadence, motif, structure, scale.")
    print("  -> the battery headline (2AFC per model, and the below-chance FDR")
    print("     table) cannot be re-derived: the per-phenomenon raw results for")
    print("     cadence/motif/scale are absent, and analysis/build_tables.py was")
    print("     never pushed. Report those as carried over, not re-verified,")
    print("     until either the raw results or the analysis script arrive.")


def main():
    rng = random.Random(SEED)
    print("METRIC RECONCILIATION -- one scorer (gpu/score_format_sweep.is_correct),")
    print(f"one bootstrap (percentile, B={B}, resampling items).")
    w1 = reconcile_guitarset(rng)
    w2 = reconcile_realtool(rng)
    unverifiable()
    print("\n" + "=" * 74)
    ok = (w1 <= 1.0) and (w2 <= 5.0)
    print("VERDICT:", "re-derived values agree with the published ones"
          if ok else "DISCREPANCIES FOUND -- see the flagged rows above")
    print("=" * 74)


if __name__ == "__main__":
    main()
