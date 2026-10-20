"""B2 -- shortcut check for modulation's elicit-then-reason "fix" (2026-09-04).

The elicit prompt only asks "what chord is bar 9 (the pivot), and what
chord does it resolve to in bar 10?" In the normal battery, bar 10 IS the
new tonic by construction (BARS_9_16_G / BARS_9_16_AM in
generate_suite_c_modulation.py both put the tonic at bar 10) -- so the
reasoning step could be winning by parroting "bar 10's chord = the new
key" rather than genuinely applying V7->I logic. This builds a variant
where bar 9 AND bar 10 are BOTH the pivot dominant (the tonic doesn't
appear until bar 11) -- so there is no tonic chord anywhere in what the
elicit step reports, and a correct reasoning-step answer can only come
from real V7->I inference, not from repeating a mentioned chord.

  python scripts/generate_shortcut_check.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import soundfile as sf

from musicprobe.config import EXP_ROOT, STIMULI_DIR, available_soundfonts
from musicprobe.generators.chords import _voice
from musicprobe.synth import midi_notes, render_midi
from musicprobe.suite_c_tools import windowed_harmony_report, format_tool_report
from musicprobe.theory import NOTE_NAMES

CHORD_DUR = 1.5
OUT_DIR = STIMULI_DIR / "suite_c" / "shortcut_check"
MANIFEST = Path(__file__).resolve().parent.parent / "manifests" / "shortcut_check.json"

# bars 1-8: same proven I-IV-I-V-I-IV-V-I vocabulary, bar 8 = I (unchanged).
BARS_1_8_DEGREES = [0, 5, 0, 7, 0, 5, 7, 0]

# SHORTCUT-BROKEN bars 9-16: bar9 AND bar10 are BOTH the pivot dominant --
# no tonic chord until bar 11. The elicit prompt only sees bar9/bar10, so
# it never hears the tonic; a correct reasoning-step answer can't be won by
# repeating a mentioned chord.
#   major target (was: D7, G, C, D7, G, G, C, G)
BARS_9_16_G_SHORTCUT = [(62, "dominant7"), (62, "dominant7"), (67, "major"), (72, "major"),
                        (67, "major"), (74, "dominant7"), (67, "major"), (67, "major")]
#   minor target (was: E7, Am, Dm, E7, Am, Am, Dm, Am)
BARS_9_16_AM_SHORTCUT = [(64, "dominant7"), (64, "dominant7"), (69, "minor"), (74, "minor"),
                         (69, "minor"), (64, "dominant7"), (69, "minor"), (69, "minor")]


def _render(bars, out_path: Path) -> float:
    notes, t = [], 0.25
    for root, quality in bars:
        for p in _voice(root, quality, 0):
            notes.append((p, t, t + CHORD_DUR - 0.1))
        t += CHORD_DUR
    sf_name, sf_path = list(available_soundfonts().items())[0]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    render_midi(midi_notes(notes, program=0), sf_path, out_path)
    return t + 0.25


def build_item(item_id: str, transpose: int) -> dict:
    bars_1_8 = [(60 + d + transpose, "major") for d in BARS_1_8_DEGREES]
    bars_g = [(r + transpose, q) for r, q in BARS_9_16_G_SHORTCUT]
    bars_am = [(r + transpose, q) for r, q in BARS_9_16_AM_SHORTCUT]

    dur_a = _render(bars_1_8 + bars_g, OUT_DIR / f"{item_id}_target_G.wav")
    dur_b = _render(bars_1_8 + bars_am, OUT_DIR / f"{item_id}_target_Am.wav")
    assert abs(dur_a - dur_b) < 1e-6

    bounds = [(0.25 + i * CHORD_DUR, 0.25 + (i + 1) * CHORD_DUR) for i in range(16)]
    y_a, sr = sf.read(OUT_DIR / f"{item_id}_target_G.wav")
    y_b, _ = sf.read(OUT_DIR / f"{item_id}_target_Am.wav")
    report_a = format_tool_report(windowed_harmony_report(y_a, sr, bounds))
    report_b = format_tool_report(windowed_harmony_report(y_b, sr, bounds))

    pivot = NOTE_NAMES[(62 + transpose) % 12]
    target_g = NOTE_NAMES[(67 + transpose) % 12]
    target_am = NOTE_NAMES[(69 + transpose) % 12]

    return {
        "item_id": item_id, "transpose": transpose,
        "audio_a": str((OUT_DIR / f"{item_id}_target_G.wav").relative_to(EXP_ROOT)),
        "audio_b": str((OUT_DIR / f"{item_id}_target_Am.wav").relative_to(EXP_ROOT)),
        "ground_truth_a": f"modulates to {target_g} major at bar 9 (pivot chord {pivot}7, V7/V) "
                          f"-- the tonic does not appear until bar 11, bars 9-10 are both the pivot",
        "ground_truth_b": f"modulates to {target_am} minor at bar 9 (pivot chord {pivot}7, V7/vi) "
                          f"-- the tonic does not appear until bar 11, bars 9-10 are both the pivot",
        "tool_report_a": report_a, "tool_report_b": report_b,
    }


def main():
    items = [build_item(f"shortcut_t{t:+d}", t) for t in (0, 3, -4)]
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps(items, indent=2))
    print(f"wrote {len(items)} items -> {MANIFEST}")
    for it in items:
        print(f"  {it['item_id']}: {it['ground_truth_a']}")
        print(f"  {it['item_id']}: {it['ground_truth_b']}")


if __name__ == "__main__":
    main()
