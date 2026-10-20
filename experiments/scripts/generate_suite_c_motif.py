"""Suite C, phenomenon 6 (motif/transposition invariance) -- scaled up for
genuine content diversity, not just transposition (2026-08-26), mirroring
the other phenomena's scale-ups.

Reuses existing pitch tools only (l1_baselines.f0_autocorr, f0_to_midi) --
no new DSP. New orchestration: extract one f0 per known note window, convert
to MIDI, and report the INTERVAL SEQUENCE (differences between consecutive
notes) for each phrase separately -- this is transposition-invariant by
construction (same sequence of differences = same shape, regardless of
starting pitch), so comparing phrase 1's sequence to phrase 2's sequence is
the tested compositional step, same as scale/style's "compose two reports."

Base item: phrase 1 (the motif), a short interval pattern.
  - version A (transposed): phrase 2, same interval pattern, started on a
    different note -- genuinely the same idea, transposed.
  - version B (altered): phrase 2, one note shifted by a semitone -- NOT a
    true transposition, despite sounding similar.

Content diversity: 3 different MOTIF_VARIANTS (interval shapes), each with
its own correctly-transposed and altered phrase 2 -- same mechanism
(interval-sequence match/mismatch), genuinely different melodic content.
Crossed with `transpose` (tonic register, -8..+8 semitones, same
convention as the other phenomena).

  python scripts/generate_suite_c_motif.py --selftest
  python scripts/generate_suite_c_motif.py --selftest --variant 1 --transpose 5
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import soundfile as sf

from musicprobe.config import EXP_ROOT, STIMULI_DIR, available_soundfonts
from musicprobe.synth import midi_notes, render_midi
from musicprobe.l1_baselines import f0_autocorr, f0_to_midi

OUT_DIR = STIMULI_DIR / "suite_c" / "motif"
NOTE_DUR = 0.6
GAP = 1.0  # silence between phrase 1 and phrase 2

# each variant: (motif, transposed, altered), all relative to tonic=0.
# transposed = motif shifted by a constant (same interval sequence,
# different starting note -- true transposition). altered = transposed
# with ONE interior note shifted by a semitone (breaks the interval
# pattern at the two intervals touching that note -- not a transposition).
MOTIF_VARIANTS = [
    # variant 0 (original): C E G E (intervals +4,+3,-3) -> transposed to
    # start on G; altered drops the third note by a semitone.
    ([0, 4, 7, 4], [7, 11, 14, 11], [7, 11, 13, 11]),
    # variant 1: C D# G D# (intervals +3,+4,-4) -> transposed to start on G.
    ([0, 3, 7, 3], [7, 10, 14, 10], [7, 10, 13, 10]),
    # variant 2: C F G D (intervals +5,+2,-5) -> transposed to start on G.
    ([0, 5, 7, 2], [7, 12, 14, 9], [7, 12, 13, 9]),
    # content-N 3 -> 6 (2026-09-02), same mechanism (one interior note +/-1
    # semitone breaks the interval sequence), new melodic shapes.
    # variant 3: C E A E (intervals +4,+5,-5) -> transposed +7.
    ([0, 4, 9, 4], [7, 11, 16, 11], [7, 11, 15, 11]),
    # variant 4: C G E G (intervals +7,-3,+3) -> transposed +5.
    ([0, 7, 4, 7], [5, 12, 9, 12], [5, 12, 10, 12]),
    # variant 5: C D G F (intervals +2,+5,-2) -> transposed +7.
    ([0, 2, 7, 5], [7, 9, 14, 12], [7, 9, 13, 12]),
]


def _render(phrase1_degrees, phrase2_degrees, out_path: Path, tonic: int = 60, program: int = 0):
    notes = []
    t = 0.25
    bounds = []
    for d in phrase1_degrees:
        notes.append((tonic + d, t, t + NOTE_DUR - 0.05))
        bounds.append((t, t + NOTE_DUR))
        t += NOTE_DUR
    t += GAP
    for d in phrase2_degrees:
        notes.append((tonic + d, t, t + NOTE_DUR - 0.05))
        bounds.append((t, t + NOTE_DUR))
        t += NOTE_DUR
    sf_name, sf_path = list(available_soundfonts().items())[0]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    render_midi(midi_notes(notes, program=program), sf_path, out_path)
    return bounds, t + 0.25


def _interval_sequence(y, sr, bounds, n_notes):
    midis = []
    for (t0, t1) in bounds:
        i0, i1 = int(t0 * sr), int(t1 * sr)
        f0 = f0_autocorr(y[i0:i1], sr)
        midis.append(round(f0_to_midi(f0)) if f0 else None)
    phrase1 = midis[:n_notes]
    phrase2 = midis[n_notes:]

    def intervals(seq):
        return [b - a for a, b in zip(seq, seq[1:])] if None not in seq else None

    return intervals(phrase1), intervals(phrase2)


def _pattern_str(degrees):
    ivs = [b - a for a, b in zip(degrees, degrees[1:])]
    return ",".join(f"{i:+d}" for i in ivs)


def build_item(item_id: str = "motif_001", transpose: int = 0, variant: int = 0) -> dict:
    motif, transposed, altered = MOTIF_VARIANTS[variant]
    tonic = 60 + transpose

    bounds_a, dur_a = _render(motif, transposed, OUT_DIR / f"{item_id}_transposed.wav", tonic=tonic)
    bounds_b, dur_b = _render(motif, altered, OUT_DIR / f"{item_id}_altered.wav", tonic=tonic)

    y_a, sr_a = sf.read(OUT_DIR / f"{item_id}_transposed.wav")
    y_b, sr_b = sf.read(OUT_DIR / f"{item_id}_altered.wav")
    p1_a, p2_a = _interval_sequence(y_a, sr_a, bounds_a, len(motif))
    p1_b, p2_b = _interval_sequence(y_b, sr_b, bounds_b, len(motif))

    def fmt(p1, p2):
        return f"phrase1_intervals_semitones: {p1} | phrase2_intervals_semitones: {p2}"

    true_pattern = _pattern_str(motif)
    return {
        "item_id": item_id,
        "transpose": transpose,
        "variant": variant,
        "audio_a": str((OUT_DIR / f"{item_id}_transposed.wav").relative_to(EXP_ROOT)),
        "audio_b": str((OUT_DIR / f"{item_id}_altered.wav").relative_to(EXP_ROOT)),
        "ground_truth_a": f"yes, the same motif, transposed up (same interval pattern {true_pattern} semitones, just starting on a different note)",
        "ground_truth_b": f"no, it's a different idea -- one interval is changed (pattern is {_pattern_str(altered)}, not the original {true_pattern}), even though it starts similarly",
        "tool_report_a": fmt(p1_a, p2_a),
        "tool_report_b": fmt(p1_b, p2_b),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--item-id", default="motif_001")
    ap.add_argument("--transpose", type=int, default=0)
    ap.add_argument("--variant", type=int, default=0, choices=list(range(len(MOTIF_VARIANTS))))
    a = ap.parse_args()
    item = build_item(item_id=a.item_id, transpose=a.transpose, variant=a.variant)
    for k, v in item.items():
        print(f"{k}: {v}")
    if a.selftest:
        p1_a = item["tool_report_a"].split("phrase1_intervals_semitones: ")[1].split(" |")[0]
        p2_a = item["tool_report_a"].split("phrase2_intervals_semitones: ")[1]
        p1_b = item["tool_report_b"].split("phrase1_intervals_semitones: ")[1].split(" |")[0]
        p2_b = item["tool_report_b"].split("phrase2_intervals_semitones: ")[1]
        assert p1_a == p1_b, f"phrase 1 should measure identically in both versions (same audio): {p1_a} vs {p1_b}"
        assert p2_a == p1_a, f"version A: phrase 2 should have the SAME interval pattern as phrase 1 (true transposition): {p1_a} vs {p2_a}"
        assert p2_b != p1_b, f"version B: phrase 2 should have a DIFFERENT interval pattern (altered, not transposed): {p1_b} vs {p2_b}"
        if a.transpose == 0 and a.variant == 0:
            assert item["ground_truth_a"].startswith("yes, the same motif, transposed up (same interval pattern +4,+3,-3"), (
                "transpose=0, variant=0 must reproduce the original motif_001 pattern")
            print("[selftest] transpose=0, variant=0 reproduces the original motif_001 pattern")
        print(f"\n[selftest] PASSED -- phrase1={p1_a} (both versions), "
              f"version A phrase2={p2_a} (matches, true transposition), "
              f"version B phrase2={p2_b} (differs, altered)")
