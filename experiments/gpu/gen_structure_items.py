"""Parametric structure items with a derivation-depth ladder (2026-09-21).

WHY. Structure is the phenomenon the original draft is built on, and it is the
one with the fewest independent stimuli: the shipped battery has 30 structure
items but only SIX content variants (the rest are transpositions, which are not
independent -- the battery's own bootstrap clusters on them). Every cluster
interval on structure therefore comes out degenerate. This generates 72 items
that are independent by construction, so the ladder's structure column has
honest confidence intervals.

IMPORTANT SCOPE NOTE. This does NOT raise n for the shipped battery's structure
cells, which is what Fig. 1 and the format profile are computed from. Those stay
at six content variants. This is a parallel, higher-n result for the ladder, not
a replacement for the battery.

THE CHAIN. Version a is ABA (section 3 returns), version b through-composed.

  d0  "form: ABA / ternary"                          0 steps -- stated
  d1  "section1_vs_section3: identical material"     1 step  -- identical => ABA
  d2  "section1_vs_section3_similarity: 0.97"        2 steps -- threshold, then
                                                                classify
  d3  "section1_pitches: ... section3_pitches: ..."  3 steps -- compare the two
                                                                lists, then the
                                                                above

No audio: the no-audio conditions are where the ladder lives, and rendering
would need a soundfont this repo does not have. Items carry no audio_* keys;
eval_format_sweep skips the audio half for them.

  python gpu/gen_structure_items.py --n-items 72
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
from musicprobe.theory import CHORDS  # noqa: E402
from gen_modulation_items import _MAJOR_KEY, chord_pitches  # noqa: E402

PHENOM = "structure_depth"
# section-B material is drawn from a different scale degree so the contrast is
# musical rather than arbitrary
B_DEGREES = [2, 4, 5, 7, 9]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-items", type=int, default=72)
    ap.add_argument("--out", default="suite_gen")
    ap.add_argument("--seed", type=int, default=20260921)
    a = ap.parse_args()
    rng = random.Random(a.seed)

    outdir = RESULTS_ROOT / a.out
    outdir.mkdir(parents=True, exist_ok=True)

    combos = [(pc, d, q) for pc in range(12) for d in B_DEGREES
              for q in ("major", "minor")]
    rng.shuffle(combos)
    combos = (combos * ((a.n_items // len(combos)) + 1))[:a.n_items]

    written = 0
    for idx, (home_pc, bdeg, bq) in enumerate(combos):
        home = _MAJOR_KEY[home_pc]
        item_id = f"strgen_{home.replace('#','s')}_d{bdeg}_{bq[:3]}_{idx:03d}"
        rec = {"item_id": item_id, "home_key": f"{home} major"}
        a_pitches = chord_pitches(home, "major")
        b_root = _MAJOR_KEY[(home_pc + bdeg) % 12]
        b_pitches = chord_pitches(b_root, bq)

        for version in ("a", "b"):
            returns = version == "a"
            # per-item similarity values, so no two items share a report string
            s13 = round(rng.uniform(0.93, 1.0), 2) if returns else round(rng.uniform(0.02, 0.22), 2)
            s12 = round(rng.uniform(0.30, 0.62), 2)
            s23 = round(rng.uniform(0.28, 0.60), 2) if returns else round(rng.uniform(0.45, 0.80), 2)
            sec3 = a_pitches if returns else b_pitches
            rec[f"tool_report_{version}"] = (
                f"structure_report: section1_vs_section2={s12:g}, "
                f"section1_vs_section3={s13:g}, section2_vs_section3={s23:g} | "
                f"home_key={home} major | "
                f"s13_label={'identical material' if returns else 'unrelated material'} | "
                f"s13={s13:g} | "
                f"section1_pitches={','.join(a_pitches)} | "
                f"section3_pitches={','.join(sec3)}")
            rec[f"ground_truth_{version}"] = (
                "ABA / ternary -- the third section returns to the opening material"
                if returns else
                "through-composed -- the third section is new material")
        json.dump({"item": rec, "phenom": PHENOM, "model": "generator",
                   "tag": "base_model", "results": []},
                  open(outdir / f"{PHENOM}_{item_id}_base_model.json", "w"), indent=1)
        written += 1

    trs = set()
    for f in outdir.glob(f"{PHENOM}_*.json"):
        d = json.load(open(f))["item"]
        trs.update(d[f"tool_report_{v}"] for v in ("a", "b"))
    print(f"wrote {written} structure items -> {outdir}")
    print(f"distinct tool reports: {len(trs)} of {written*2} item-versions")


if __name__ == "__main__":
    main()
