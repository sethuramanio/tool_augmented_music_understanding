"""Parametric cadence items with a derivation-depth ladder (2026-09-21).

WHY. The battery shows the verdict/measurement gap on five phenomena; the depth
ladder so far explains one (modulation). For a single combined paper that is the
weak joint -- a reviewer will ask whether the explanation covers the other
phenomena the battery reports failing. Cadence is the natural second case: it is
already in the battery, `is_correct` already scores it, and its derivation chain
is a genuine two-to-three steps rather than a relabelling.

THE CHAIN. Version a is an authentic cadence (V->I), version b deceptive
(V->vi), from the same opening, so the pair differs only in the final chord.

  d0  "cadence: authentic"                      0 steps -- stated
  d1  "bar8_function: tonic (I)"                1 step  -- I => authentic,
                                                           vi => deceptive
  d2  "key: C major, bar7=G, bar8=C"            2 steps -- C is I in C major,
                                                           G is V => V-I
  d3  "key: C major, bar8_pitches: C,E,G"       3 steps -- spell the chord,
                                                           locate the degree,
                                                           name the cadence

No audio is rendered: only the no-audio conditions are needed to extend the
ladder, and audio rendering would require a soundfont that is not in this repo.
The item files therefore carry no `audio_*` keys and must be run with the
default (no-audio) conditions.

  python gpu/gen_cadence_items.py --n-items 72
"""
import argparse
import json
import random
import sys
from pathlib import Path

GPU = Path(__file__).resolve().parent
EXP = GPU.parent
sys.path.insert(0, str(GPU))
sys.path.insert(0, str(EXP))
from musicprobe.config import RESULTS_ROOT  # noqa: E402
from gen_modulation_items import (_MAJOR_KEY, _MINOR_KEY, chord_pitches,  # noqa: E402
                                  key_label)

PHENOM = "cadence_depth"


def chord_name(pc, quality):
    r = (_MINOR_KEY if quality == "minor" else _MAJOR_KEY)[pc % 12]
    return r + ("m" if quality == "minor" else "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-items", type=int, default=72)
    ap.add_argument("--out", default="suite_gen")
    ap.add_argument("--seed", type=int, default=20260921)
    a = ap.parse_args()
    rng = random.Random(a.seed)

    outdir = RESULTS_ROOT / a.out
    outdir.mkdir(parents=True, exist_ok=True)

    # vary the home key and the pre-dominant, so bar-by-bar text differs per item
    PRE = [("ii", 2, "minor"), ("IV", 5, "major"), ("vi", 9, "minor")]
    combos = [(pc, p) for pc in range(12) for p in PRE]
    rng.shuffle(combos)
    combos = (combos * ((a.n_items // len(combos)) + 1))[:a.n_items]

    written = 0
    for idx, (home_pc, (pre_name, pre_off, pre_q)) in enumerate(combos):
        item_id = f"cadgen_{_MAJOR_KEY[home_pc].replace('#','s')}_{pre_name}_{idx:03d}"
        rec = {"item_id": item_id, "home_key": key_label(home_pc, "major")}
        V = (home_pc + 7) % 12
        pre_pc = (home_pc + pre_off) % 12
        for version, (fin_pc, fin_q, fin_deg) in (
                ("a", (home_pc, "major", "tonic (I)")),
                ("b", ((home_pc + 9) % 12, "minor", "submediant (vi)"))):
            bars = [(home_pc, "major"), (pre_pc, pre_q), (V, "major"), (fin_pc, fin_q)]
            chords = ", ".join(f"bar{i+5}={chord_name(p, q)}"
                               for i, (p, q) in enumerate(bars))
            rec[f"tool_report_{version}"] = (
                f"chord_report: {chords} | "
                f"home_key={key_label(home_pc,'major')} | "
                f"bar7={chord_name(V,'major')} | bar8={chord_name(fin_pc, fin_q)} | "
                f"bar8_function={fin_deg} | "
                f"bar8_pitches={','.join(chord_pitches((_MINOR_KEY if fin_q=='minor' else _MAJOR_KEY)[fin_pc % 12], fin_q))}")
            rec[f"ground_truth_{version}"] = (
                "authentic cadence (V-I)" if version == "a"
                else "deceptive cadence (V-vi)")
        json.dump({"item": rec, "phenom": PHENOM, "model": "generator",
                   "tag": "base_model", "results": []},
                  open(outdir / f"{PHENOM}_{item_id}_base_model.json", "w"), indent=1)
        written += 1

    trs = set()
    for f in outdir.glob(f"{PHENOM}_*.json"):
        d = json.load(open(f))["item"]
        trs.update(d[f"tool_report_{v}"] for v in ("a", "b"))
    print(f"wrote {written} cadence items -> {outdir}")
    print(f"distinct tool reports: {len(trs)} of {written*2} item-versions")


if __name__ == "__main__":
    main()
