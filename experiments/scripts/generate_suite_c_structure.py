"""Suite C, phenomenon 4 (song structure/form) -- scaled up for genuine
content diversity, not just transposition (2026-08-26), mirroring the
other phenomena's scale-ups. Needs a new tool (section_similarity, added
to suite_c_tools.py) -- pairwise chroma correlation between named
sections, standard MIR self-similarity technique.

Base item: three 4-bar sections, A-B-? :
  - version A ("ABA", ternary form): third section repeats section A's
    exact material -- a real "return of the opening" structure.
  - version B ("ABC", through-composed): third section is new, different
    material -- no return.
Sections 1-2 (A, B) are identical audio across both versions; only section
3 differs. Ground truth by construction: does the piece return to the
opening material, or keep introducing new material?

Content diversity: 3 different (section_a, section_b, section_c) chord
sets (SECTION_VARIANTS) -- section A always plain major triads, section B
always minor triads, section C always different major triads (new
material) -- same chord-quality vocabulary the tool is already validated
against, just different roots/order per variant. Crossed with `transpose`
(tonic, -8..+8 semitones, same convention as the other phenomena).

  python scripts/generate_suite_c_structure.py --selftest
  python scripts/generate_suite_c_structure.py --selftest --variant 1 --transpose 5
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import soundfile as sf

from musicprobe.config import EXP_ROOT, STIMULI_DIR, available_soundfonts
from musicprobe.generators.chords import _voice
from musicprobe.synth import midi_notes, render_midi
from musicprobe.suite_c_tools import section_similarity, format_section_report

CHORD_DUR = 1.0
OUT_DIR = STIMULI_DIR / "suite_c" / "structure"

# each section = 4 bars, (root offset from tonic, quality). 3 variants,
# same vocabulary (major/minor triads only) as the original, different
# roots/order -- section A always major, B always minor, C always
# different major roots (new material relative to A/B).
SECTION_VARIANTS = [
    {  # variant 0 (original)
        "A": [(0, "major"), (5, "major"), (0, "major"), (7, "major")],
        "B": [(9, "minor"), (2, "minor"), (4, "minor"), (9, "minor")],
        "C": [(10, "major"), (3, "major"), (5, "major"), (10, "major")],
    },
    {  # variant 1
        "A": [(0, "major"), (7, "major"), (5, "major"), (0, "major")],
        "B": [(2, "minor"), (9, "minor"), (4, "minor"), (2, "minor")],
        "C": [(3, "major"), (8, "major"), (1, "major"), (3, "major")],
    },
    {  # variant 2
        "A": [(0, "major"), (5, "major"), (7, "major"), (0, "major")],
        "B": [(4, "minor"), (9, "minor"), (2, "minor"), (4, "minor")],
        "C": [(8, "major"), (1, "major"), (6, "major"), (8, "major")],
    },
    # content-N 3 -> 6 (2026-09-02): same vocabulary (A major triads,
    # B minor triads, C different major triads), new roots/orderings.
    {  # variant 3
        "A": [(0, "major"), (2, "major"), (7, "major"), (0, "major")],
        "B": [(9, "minor"), (5, "minor"), (0, "minor"), (9, "minor")],
        "C": [(6, "major"), (11, "major"), (4, "major"), (6, "major")],
    },
    {  # variant 4
        "A": [(0, "major"), (9, "major"), (5, "major"), (7, "major")],
        "B": [(2, "minor"), (7, "minor"), (11, "minor"), (2, "minor")],
        "C": [(1, "major"), (8, "major"), (3, "major"), (10, "major")],
    },
    {  # variant 5
        "A": [(0, "major"), (7, "major"), (0, "major"), (5, "major")],
        "B": [(5, "minor"), (10, "minor"), (3, "minor"), (5, "minor")],
        "C": [(11, "major"), (4, "major"), (9, "major"), (2, "major")],
    },
]


def _render(sections, out_path: Path, tonic: int = 60, program: int = 0):
    notes = []
    t = 0.25
    bounds = []
    for section in sections:
        sec_start = t
        for root, quality in section:
            for p in _voice(tonic + root, quality, 0):
                notes.append((p, t, t + CHORD_DUR - 0.05))
            t += CHORD_DUR
        bounds.append((sec_start, t))
    sf_name, sf_path = list(available_soundfonts().items())[0]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    render_midi(midi_notes(notes, program=program), sf_path, out_path)
    return bounds, t + 0.25


def build_item(item_id: str = "struct_001", transpose: int = 0, variant: int = 0) -> dict:
    tonic = 60 + transpose
    sec = SECTION_VARIANTS[variant]

    bounds_a, dur_a = _render([sec["A"], sec["B"], sec["A"]],
                              OUT_DIR / f"{item_id}_aba.wav", tonic=tonic)
    bounds_b, dur_b = _render([sec["A"], sec["B"], sec["C"]],
                              OUT_DIR / f"{item_id}_abc.wav", tonic=tonic)

    y_a, sr_a = sf.read(OUT_DIR / f"{item_id}_aba.wav")
    y_b, sr_b = sf.read(OUT_DIR / f"{item_id}_abc.wav")
    report_a = section_similarity(y_a, sr_a, bounds_a)
    report_b = section_similarity(y_b, sr_b, bounds_b)

    return {
        "item_id": item_id,
        "transpose": transpose,
        "variant": variant,
        "audio_a": str((OUT_DIR / f"{item_id}_aba.wav").relative_to(EXP_ROOT)),
        "audio_b": str((OUT_DIR / f"{item_id}_abc.wav").relative_to(EXP_ROOT)),
        "ground_truth_a": "yes, ternary/ABA form -- the third section returns to the exact opening material of section 1",
        "ground_truth_b": "no, through-composed -- the third section introduces new material, it does not return to section 1",
        "tool_report_a": format_section_report(report_a),
        "tool_report_b": format_section_report(report_b),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--item-id", default="struct_001")
    ap.add_argument("--transpose", type=int, default=0)
    ap.add_argument("--variant", type=int, default=0, choices=list(range(len(SECTION_VARIANTS))))
    a = ap.parse_args()
    item = build_item(item_id=a.item_id, transpose=a.transpose, variant=a.variant)
    for k, v in item.items():
        print(f"{k}: {v}")
    if a.selftest:
        import re
        sims_a = {m[0] + m[1]: float(m[2]) for m in
                  re.findall(r"section(\d)_vs_section(\d)=(-?[\d.]+)", item["tool_report_a"])}
        sims_b = {m[0] + m[1]: float(m[2]) for m in
                  re.findall(r"section(\d)_vs_section(\d)=(-?[\d.]+)", item["tool_report_b"])}
        sim_13_a = sims_a["13"]
        sim_13_b = sims_b["13"]
        assert sim_13_a > 0.9, f"version A: section1 vs section3 should be near-identical (true repeat), got {sim_13_a}"
        assert sim_13_b < sim_13_a - 0.3, f"version B: section1 vs section3 should be clearly less similar than version A, got {sim_13_b} vs {sim_13_a}"
        if a.transpose == 0 and a.variant == 0:
            print("[selftest] transpose=0, variant=0 matches the original struct_001 design")
        print(f"\n[selftest] PASSED -- version A section1~section3 similarity={sim_13_a} (repeat), "
              f"version B section1~section3 similarity={sim_13_b} (new material)")
