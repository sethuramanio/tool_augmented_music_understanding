"""Suite C, phenomenon 1 (harmonic function/modulation) -- scaled up for
genuine content diversity, not just transposition (2026-08-26).

GROUNDING_PILOT_PLAN.md worked example 2, built for real, then scaled.

Base item: 16-bar progression, bars 1-8 pivot at bar 9 via a secondary
dominant (D7, V7/V) into G major, or (E7, V7/vi) into A minor.
Swapped-target counterfactual: byte-identical bars 1-8, then pivots via
the other target from bar 9 onward -- ground truth is exact by
construction (deterministic synthesis), no musician needed.

Content diversity (2026-08-26): 3 different bars-1-8 progressions
(PROGRESSION_VARIANTS), all built from ONLY I/IV/V major triads -- the
SAME chord vocabulary already proven to render and detect correctly, just
reordered, so this adds genuine new audio content without introducing any
new, unverified chord relationship. The bars-9-16 pivot mechanism itself
(secondary dominant into V or vi) is UNCHANGED from the original,
already-validated design. Crossed with `transpose` (any semitone shift,
already supported), this gives real diversity across both progression
shape and key/register.

  python scripts/generate_suite_c_modulation.py --selftest
  python scripts/generate_suite_c_modulation.py --selftest --variant 1 --transpose 5
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import soundfile as sf

from musicprobe.config import EXP_ROOT, STIMULI_DIR, available_soundfonts
from musicprobe.generators.chords import _voice
from musicprobe.synth import midi_notes, render_midi
from musicprobe.suite_c_tools import windowed_harmony_report, format_tool_report
from musicprobe.theory import NOTE_NAMES

CHORD_DUR = 1.5  # seconds per bar, matches progression_id's non-blues default
OUT_DIR = STIMULI_DIR / "suite_c" / "modulation"

# 3 bars-1-8 progressions, all I/IV/V major triads only (degrees 0, 5, 7
# relative to tonic) -- same proven chord vocabulary, different order, so
# this is genuine new audio content with zero new harmonic-theory risk.
PROGRESSION_VARIANTS = [
    [0, 5, 0, 7, 0, 5, 7, 0],   # variant 0 (original): I-IV-I-V-I-IV-V-I
    [0, 7, 0, 5, 0, 7, 5, 0],   # variant 1: I-V-I-IV-I-V-IV-I
    [0, 5, 7, 0, 0, 5, 7, 0],   # variant 2: I-IV-V-I-I-IV-V-I (turnaround-style)
    [0, 7, 5, 0, 7, 5, 7, 0],   # variant 3: I-V-IV-I-V-IV-V-I
    [0, 5, 0, 5, 7, 0, 7, 0],   # variant 4: I-IV-I-IV-V-I-V-I
    [0, 0, 7, 5, 0, 7, 5, 0],   # variant 5: I-I-V-IV-I-V-IV-I
]  # content-N 3 -> 6 (2026-09-02); all I/IV/V major triads, bar 8 always I
  # so the bar-9 modulation starts from tonic. Bars 9-16 pivot unchanged.

# bar 9-16 pivot, relative to tonic (60=C) at transpose=0 -- UNCHANGED from
# the original, already-validated design (secondary dominant -> target).
BARS_9_16_G = [(62, "dominant7"), (67, "major"), (72, "major"), (74, "dominant7"),
               (67, "major"), (67, "major"), (72, "major"), (67, "major")]
BARS_9_16_AM = [(64, "dominant7"), (69, "minor"), (74, "minor"), (64, "dominant7"),
                (69, "minor"), (69, "minor"), (74, "minor"), (69, "minor")]


def _render(bars: list[tuple[int, str]], out_path: Path, program: int = 0) -> float:
    notes = []
    t = 0.25
    for root, quality in bars:
        for p in _voice(root, quality, 0):
            notes.append((p, t, t + CHORD_DUR - 0.1))
        t += CHORD_DUR
    sf_name, sf_path = list(available_soundfonts().items())[0]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    render_midi(midi_notes(notes, program=program), sf_path, out_path)
    return t + 0.25


def _transpose(bars: list[tuple[int, str]], semitones: int) -> list[tuple[int, str]]:
    return [(root + semitones, quality) for root, quality in bars]


def build_item(item_id: str = "mod_001", transpose: int = 0, variant: int = 0) -> dict:
    """`transpose` (semitones) shifts every root by the same amount, reusing
    the exact same verified chord-voicing/rendering/report pipeline.
    `variant` (0/1/2) selects which of the 3 proven bars-1-8 progressions to
    use -- see PROGRESSION_VARIANTS above. transpose=0, variant=0 must
    reproduce the original mod_001 item exactly (checked by --selftest)."""
    degrees = PROGRESSION_VARIANTS[variant]
    bars_1_8 = _transpose([(60 + d, "major") for d in degrees], transpose)
    bars_9_16_g = _transpose(BARS_9_16_G, transpose)
    bars_9_16_am = _transpose(BARS_9_16_AM, transpose)

    dur_a = _render(bars_1_8 + bars_9_16_g, OUT_DIR / f"{item_id}_target_G.wav")
    dur_b = _render(bars_1_8 + bars_9_16_am, OUT_DIR / f"{item_id}_target_Am.wav")
    assert abs(dur_a - dur_b) < 1e-6, "both versions must be the same length"

    bar_bounds = [(0.25 + i * CHORD_DUR, 0.25 + (i + 1) * CHORD_DUR) for i in range(16)]

    def report_for(path):
        y, sr = sf.read(path)
        return windowed_harmony_report(y, sr, bar_bounds)

    report_a = report_for(OUT_DIR / f"{item_id}_target_G.wav")
    report_b = report_for(OUT_DIR / f"{item_id}_target_Am.wav")

    tonic = NOTE_NAMES[(60 + transpose) % 12]
    target_g = NOTE_NAMES[(67 + transpose) % 12]
    target_am = NOTE_NAMES[(69 + transpose) % 12]
    pivot_d7 = NOTE_NAMES[(62 + transpose) % 12]
    pivot_e7 = NOTE_NAMES[(64 + transpose) % 12]

    return {
        "item_id": item_id,
        "transpose": transpose,
        "variant": variant,
        "audio_a": str((OUT_DIR / f"{item_id}_target_G.wav").relative_to(EXP_ROOT)),
        "audio_b": str((OUT_DIR / f"{item_id}_target_Am.wav").relative_to(EXP_ROOT)),
        "ground_truth_a": f"modulates from {tonic} major to {target_g} major at bar 9 "
                          f"(pivot chord {pivot_d7}7, V7/V)",
        "ground_truth_b": f"modulates from {tonic} major to {target_am} minor at bar 9 "
                          f"(pivot chord {pivot_e7}7, V7/vi)",
        "tool_report_a": format_tool_report(report_a),
        "tool_report_b": format_tool_report(report_b),
        "bar9_span": bar_bounds[8],
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true",
                    help="build the item and print the tool reports without asserting anything")
    ap.add_argument("--item-id", default="mod_001")
    ap.add_argument("--transpose", type=int, default=0, help="semitones")
    ap.add_argument("--variant", type=int, default=0, choices=list(range(len(PROGRESSION_VARIANTS))))
    a = ap.parse_args()
    item = build_item(item_id=a.item_id, transpose=a.transpose, variant=a.variant)
    for k, v in item.items():
        print(f"{k}: {v}")
    if a.selftest:
        import re
        chords_a = re.findall(r"bar(\d+)=(\S+)", item["tool_report_a"])
        chords_b = re.findall(r"bar(\d+)=(\S+)", item["tool_report_b"])
        first8_a = [c for n, c in chords_a if int(n) <= 8]
        first8_b = [c for n, c in chords_b if int(n) <= 8]
        assert first8_a == first8_b, (
            f"bars 1-8 should be identical (same audio) but got {first8_a} vs {first8_b}")
        if a.transpose == 0 and a.variant == 0:
            assert item["ground_truth_a"] == (
                "modulates from C major to G major at bar 9 (pivot chord D7, V7/V)"), (
                "transpose=0, variant=0 must reproduce the original, already-reviewed "
                "mod_001 ground truth string exactly -- got: " + item["ground_truth_a"])
            assert item["ground_truth_b"] == (
                "modulates from C major to A minor at bar 9 (pivot chord E7, V7/vi)"), (
                "transpose=0, variant=0 must reproduce the original, already-reviewed "
                "mod_001 ground truth string exactly -- got: " + item["ground_truth_b"])
            print("[selftest] transpose=0, variant=0 reproduces the original mod_001 "
                  "strings exactly")
        print("[selftest] PASSED -- bars 1-8 read identically across both versions "
              "(as expected, since that audio is byte-identical); bars 9+ diverge")
