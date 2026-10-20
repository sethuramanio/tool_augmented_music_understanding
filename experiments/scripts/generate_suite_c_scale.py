"""Suite C, phenomenon 3 (scale/mode identification) -- scaled up for
genuine content diversity, not just transposition (2026-08-26), mirroring
the modulation/cadence scale-ups.

Needs a new but small tool (pitch_classes_present, added to
suite_c_tools.py) alongside the existing tonal_center -- neither alone
says "Lydian"; composing them is the tested step.

Base item: a monophonic melodic run over a tonic, in two versions
differing by exactly one note (scale degree 4):
  - version A: raised 4th (Lydian)
  - version B: natural 4th (major/Ionian)
Ground truth is a SET of acceptable labels per version, not one string --
many valid framings can describe the same seven notes (e.g. "Lydian" vs
"major scale with a raised 4th" are both correct for version A), so
scoring must accept any pre-registered valid label, not do a single
string match.

Content diversity: 3 different melodic CONTOURS (MELODY_VARIANTS) over the
same 7 scale degrees -- the actual note-presence content the tools check
is identical in kind across variants (all 7 degrees present, differing
only at degree 4), just traversed in a different order/shape, so this adds
genuine new audio content with zero new tool-detection risk. Crossed with
`transpose` (tonic = 60 + transpose, same -8..+8 convention as the other
phenomena), this gives real diversity across both melodic shape and key.

  python scripts/generate_suite_c_scale.py --selftest
  python scripts/generate_suite_c_scale.py --selftest --variant 1 --transpose 5
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import soundfile as sf

from musicprobe.config import EXP_ROOT, STIMULI_DIR, available_soundfonts
from musicprobe.synth import midi_notes, render_midi
from musicprobe.l1_baselines import chroma
from musicprobe.suite_c_tools import pitch_classes_present, tonal_center
from musicprobe.theory import NOTE_NAMES

NOTE_DUR = 0.4
OUT_DIR = STIMULI_DIR / "suite_c" / "scale"

# degree sequences use "D4" as a placeholder for the mode-distinguishing
# scale degree 4 (raised=6 semitones for Lydian, natural=5 for major),
# substituted in _degrees_for(). All three variants use exactly the same 7
# unique scale degrees {0,2,4,D4,7,9,11} (+ octave 12) -- same
# tool-detectable content, different melodic shape/order.
MELODY_VARIANTS = [
    # variant 0 (original): up, then down, twice
    [0, 2, 4, "D4", 7, 9, 11, 12, 11, 9, 7, "D4", 4, 2, 0],
    # variant 1: mirror image -- down from the octave, then up
    [12, 11, 9, 7, "D4", 4, 2, 0, 2, 4, "D4", 7, 9, 11, 12],
    # variant 2: ascending only, each note held twice as long (2x duration
    # via a doubled entry, not a note-count change) -- genuinely different
    # phrase shape (no descent) while giving the chroma tool the same total
    # per-pitch-class signal as variant 0/1's up-down-twice shape. A first
    # attempt at a single un-doubled ascending pass (half the signal per
    # class) caused real chroma-detection contamination (missed/extra
    # notes) on 7/17 transpositions in a preflight DSP check -- this fixes
    # that, not a cosmetic change.
    [0, 0, 2, 2, 4, 4, "D4", "D4", 7, 7, 9, 9, 11, 11, 12, 12],
    # content-N 3 -> 6 (2026-09-02): same 7 unique degrees {0,2,4,D4,7,9,11}
    # (+ octave), new phrase shapes. Each keeps the doubled/balanced
    # per-pitch-class weighting that variant 2 needed for clean chroma
    # detection -- preflight (preflight_suite_c_scaled.py) confirms per
    # (variant, transpose) cell before any model run.
    # variant 3: descending arch then ascending arch (mirror of variant 0)
    [12, 11, 9, 7, "D4", 4, 2, 0, 0, 2, 4, "D4", 7, 9, 11, 12],
    # variant 4: zig-zag up (neighbor pairs), then straight down
    [0, 4, 2, "D4", 7, 11, 9, 12, 11, 9, 7, "D4", 4, 2, 0, 0],
    # variant 5: doubled descending (mirror of variant 2)
    [12, 12, 11, 11, 9, 9, 7, 7, "D4", "D4", 4, 4, 2, 2, 0, 0],
]
TONIC_HOLD_DUR = 1.2  # final held tonic -- real bug fix 2026-08-22: an equal-
# duration scale run doesn't give the tonic enough relative weight for the
# Krumhansl correlation to lock onto it (first attempt mis-detected G, not
# C, as the tonal center) -- a real tonal passage naturally resolves/lingers
# on the tonic, so this restores that cue rather than papering over a
# detector limitation. Appended after the melody regardless of variant, so
# every variant keeps this anchor.


def _degrees_for(variant: int, d4: int) -> list[int]:
    return [d4 if d == "D4" else d for d in MELODY_VARIANTS[variant]]


def _render(degrees: list[int], out_path: Path, tonic: int = 60, program: int = 0) -> float:
    notes = []
    t = 0.25
    for d in degrees:
        pitch = tonic + d
        notes.append((pitch, t, t + NOTE_DUR - 0.05))
        t += NOTE_DUR
    notes.append((tonic, t, t + TONIC_HOLD_DUR - 0.05))  # resolve and hold on the tonic
    t += TONIC_HOLD_DUR
    sf_name, sf_path = list(available_soundfonts().items())[0]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    render_midi(midi_notes(notes, program=program), sf_path, out_path)
    return t + 0.25


def build_item(item_id: str = "scale_001", transpose: int = 0, variant: int = 0) -> dict:
    tonic = 60 + transpose
    degrees_lydian = _degrees_for(variant, d4=6)
    degrees_major = _degrees_for(variant, d4=5)

    dur_a = _render(degrees_lydian, OUT_DIR / f"{item_id}_lydian.wav", tonic=tonic)
    dur_b = _render(degrees_major, OUT_DIR / f"{item_id}_major.wav", tonic=tonic)
    assert abs(dur_a - dur_b) < 1e-6, "both versions must be the same length"

    def tools_for(path):
        y, sr = sf.read(path)
        c = chroma(y, sr)
        return tonal_center(c), pitch_classes_present(c)

    center_a, notes_a = tools_for(OUT_DIR / f"{item_id}_lydian.wav")
    center_b, notes_b = tools_for(OUT_DIR / f"{item_id}_major.wav")

    def fmt_tool(center, notes):
        return f"tonal_center: {center} | notes_used: {', '.join(notes)}"

    t = NOTE_NAMES[tonic % 12]
    return {
        "item_id": item_id,
        "transpose": transpose,
        "variant": variant,
        "tonic": t,
        "audio_a": str((OUT_DIR / f"{item_id}_lydian.wav").relative_to(EXP_ROOT)),
        "audio_b": str((OUT_DIR / f"{item_id}_major.wav").relative_to(EXP_ROOT)),
        # sets, not single strings -- any one of these counts as correct
        "acceptable_a": [f"{t} Lydian", "Lydian", f"{t} major with a raised 4th",
                         f"{t} major with a sharp 4th"],
        "acceptable_b": [f"{t} major", f"{t} Ionian", "Ionian", "major"],
        "tool_report_a": fmt_tool(center_a, notes_a),
        "tool_report_b": fmt_tool(center_b, notes_b),
        "options": [f"{t} Lydian (raised 4th)", f"{t} major / Ionian (natural 4th)",
                    f"{t} Mixolydian (flat 7th)", f"{t} minor"],
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--item-id", default="scale_001")
    ap.add_argument("--transpose", type=int, default=0)
    ap.add_argument("--variant", type=int, default=0, choices=list(range(len(MELODY_VARIANTS))))
    a = ap.parse_args()
    item = build_item(item_id=a.item_id, transpose=a.transpose, variant=a.variant)
    for k, v in item.items():
        print(f"{k}: {v}")
    if a.selftest:
        # both versions should share the same tonal center -- that tool
        # alone can't distinguish them; only notes_used should differ, and
        # specifically only in whether the natural or raised 4th is present.
        assert item["tool_report_a"].split(" | ")[0] == item["tool_report_b"].split(" | ")[0], (
            "tonal center should be identical between versions (both anchor on the tonic)")
        notes_a = item["tool_report_a"].split("notes_used: ")[1].split(", ")
        notes_b = item["tool_report_b"].split("notes_used: ")[1].split(", ")
        raised4 = NOTE_NAMES[(60 + a.transpose + 6) % 12]
        natural4 = NOTE_NAMES[(60 + a.transpose + 5) % 12]
        assert raised4 in notes_a and natural4 not in notes_a, (
            f"version A should contain the raised 4th ({raised4}) not the natural 4th ({natural4}): {notes_a}")
        assert natural4 in notes_b and raised4 not in notes_b, (
            f"version B should contain the natural 4th ({natural4}) not the raised 4th ({raised4}): {notes_b}")
        if a.transpose == 0 and a.variant == 0:
            assert item["acceptable_a"] == ["C Lydian", "Lydian", "C major with a raised 4th",
                                            "C major with a sharp 4th"], (
                "transpose=0, variant=0 must reproduce the original scale_001 labels exactly")
            print("[selftest] transpose=0, variant=0 reproduces the original scale_001 "
                  "labels exactly")
        print(f"\n[selftest] PASSED -- shared tonal center, notes differ exactly at "
              f"degree 4 (A={notes_a}, B={notes_b})")
