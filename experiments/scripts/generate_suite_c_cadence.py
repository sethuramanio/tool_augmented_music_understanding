"""Suite C, phenomenon 2 (cadence type) -- scaled up for genuine content
diversity, not just transposition (2026-08-26), mirroring the modulation
scale-up (see generate_suite_c_modulation.py's docstring for the full
rationale).

Base item: 8-bar progression, bars 1-7 identical across both versions
(setting up a dominant), bar 8 diverges by cadence type:
  - version A: G7 -> C  (authentic cadence, V7-I)
  - version B: G7 -> Am (deceptive cadence, V7-vi)

Content diversity: 3 different bars-1-7 progressions (PROGRESSION_VARIANTS),
all built from ONLY I/IV/V degrees (0/5/7) -- the same proven chord
vocabulary as modulation's variants -- with bar 7 ALWAYS the cadential V7
(degree 7, dominant7 quality), since that's the mechanism the cadence
divergence at bar 8 depends on. Crossed with `transpose`, this gives real
diversity across both progression shape and key/register with zero new
harmonic-theory risk.

  python scripts/generate_suite_c_cadence.py --selftest
  python scripts/generate_suite_c_cadence.py --selftest --variant 1 --transpose 5
"""
import argparse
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
OUT_DIR = STIMULI_DIR / "suite_c" / "cadence"

# 3 bars-1-7 progressions, all I/IV/V degrees (0/5/7) with bar 7 always the
# cadential V7 (degree 7) -- same proven vocabulary as modulation's variants,
# reordered for genuine new content with zero new harmonic-theory risk.
PROGRESSION_VARIANTS = [
    [0, 5, 0, 7, 0, 5, 7],   # variant 0 (original): I-IV-I-V7-I-IV-V7
    [0, 5, 7, 0, 5, 0, 7],   # variant 1: I-IV-V7-I-IV-I-V7
    [0, 7, 5, 0, 7, 0, 7],   # variant 2: I-V7-IV-I-V7-I-V7
    [0, 7, 0, 5, 7, 0, 7],   # variant 3: I-V7-I-IV-V7-I-V7
    [0, 0, 5, 7, 0, 5, 7],   # variant 4: I-I-IV-V7-I-IV-V7
    [0, 5, 0, 5, 7, 0, 7],   # variant 5: I-IV-I-IV-V7-I-V7
]  # content-N 3 -> 6 (2026-09-02); bar 7 always the cadential V7, bars 1-6
  # free among I/IV/V -- same proven vocabulary, new orderings only.


def _render(bars, out_path: Path, program: int = 0) -> float:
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


def _transpose(bars, semitones: int):
    return [(root + semitones, quality) for root, quality in bars]


def build_item(item_id: str = "cad_001", transpose: int = 0, variant: int = 0) -> dict:
    degrees = PROGRESSION_VARIANTS[variant]
    bars_1_7 = _transpose(
        [(60 + d, "dominant7" if d == 7 else "major") for d in degrees], transpose)
    bar_8_authentic = _transpose([(60, "major")], transpose)
    bar_8_deceptive = _transpose([(69, "minor")], transpose)

    bars_a = bars_1_7 + bar_8_authentic
    bars_b = bars_1_7 + bar_8_deceptive

    dur_a = _render(bars_a, OUT_DIR / f"{item_id}_authentic.wav")
    dur_b = _render(bars_b, OUT_DIR / f"{item_id}_deceptive.wav")
    assert abs(dur_a - dur_b) < 1e-6, "both versions must be the same length"

    bar_bounds = [(0.25 + i * CHORD_DUR, 0.25 + (i + 1) * CHORD_DUR) for i in range(8)]

    def report_for(path):
        y, sr = sf.read(path)
        return windowed_harmony_report(y, sr, bar_bounds)

    report_a = report_for(OUT_DIR / f"{item_id}_authentic.wav")
    report_b = report_for(OUT_DIR / f"{item_id}_deceptive.wav")

    tonic = NOTE_NAMES[(60 + transpose) % 12]
    dominant = NOTE_NAMES[(67 + transpose) % 12]
    vi_target = NOTE_NAMES[(69 + transpose) % 12]

    return {
        "item_id": item_id,
        "transpose": transpose,
        "variant": variant,
        "audio_a": str((OUT_DIR / f"{item_id}_authentic.wav").relative_to(EXP_ROOT)),
        "audio_b": str((OUT_DIR / f"{item_id}_deceptive.wav").relative_to(EXP_ROOT)),
        "ground_truth_a": f"authentic cadence (V7-I): the dominant {dominant}7 resolves "
                          f"to the tonic {tonic} at bar 8",
        "ground_truth_b": f"deceptive cadence (V7-vi): the dominant {dominant}7 resolves "
                          f"to {vi_target} minor (vi) instead of the tonic at bar 8",
        "tool_report_a": format_tool_report(report_a),
        "tool_report_b": format_tool_report(report_b),
        "bar8_span": bar_bounds[7],
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--item-id", default="cad_001")
    ap.add_argument("--transpose", type=int, default=0)
    ap.add_argument("--variant", type=int, default=0, choices=list(range(len(PROGRESSION_VARIANTS))))
    a = ap.parse_args()
    item = build_item(item_id=a.item_id, transpose=a.transpose, variant=a.variant)
    for k, v in item.items():
        print(f"{k}: {v}")
    if a.selftest:
        import re
        chords_a = re.findall(r"bar(\d+)=(\S+)", item["tool_report_a"])
        chords_b = re.findall(r"bar(\d+)=(\S+)", item["tool_report_b"])
        first7_a = [c for n, c in chords_a if int(n) <= 7]
        first7_b = [c for n, c in chords_b if int(n) <= 7]
        assert first7_a == first7_b, (
            f"bars 1-7 should be identical (same audio) but got {first7_a} vs {first7_b}")
        bar8_a = [c for n, c in chords_a if int(n) == 8][0]
        bar8_b = [c for n, c in chords_b if int(n) == 8][0]
        assert bar8_a != bar8_b, f"bar 8 should differ between versions, got {bar8_a} == {bar8_b}"
        if a.transpose == 0 and a.variant == 0:
            assert item["ground_truth_a"] == (
                "authentic cadence (V7-I): the dominant G7 resolves to the tonic C at bar 8"), (
                "transpose=0, variant=0 must reproduce the original cad_001 ground truth "
                "exactly -- got: " + item["ground_truth_a"])
            assert item["ground_truth_b"] == (
                "deceptive cadence (V7-vi): the dominant G7 resolves to A minor (vi) "
                "instead of the tonic at bar 8"), (
                "transpose=0, variant=0 must reproduce the original cad_001 ground truth "
                "exactly -- got: " + item["ground_truth_b"])
            print("[selftest] transpose=0, variant=0 reproduces the original cad_001 "
                  "strings exactly")
        print(f"\n[selftest] PASSED -- bars 1-7 identical ({first7_a}), "
              f"bar 8 diverges: authentic={bar8_a}, deceptive={bar8_b}")
