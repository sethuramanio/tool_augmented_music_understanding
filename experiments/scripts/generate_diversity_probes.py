"""Quick diversity-gap probes (2026-09-04, agreed with Rupali).

NOT a battery scale-up (no content-N x 5-transposition x full-condition
matrix) -- a handful of standalone items testing whether the fixed-default
story survives on the cadence/modulation/structure types the main battery
never included:

  - cadence: plagal (IV-I) and half (ends hanging on V, unresolved) --
    the battery only has authentic vs deceptive. "half cadence" is also
    the models' own recurring spontaneous WRONG default elsewhere in this
    project, so a genuine half-cadence item is a direct check on that.
  - modulation: a "stays in one key" control -- the battery's perceive
    probe asks "stay in one key, or modulate?" but ground truth is
    "modulates" on every existing item; that half of the probe has never
    been genuinely tested.
  - structure: 6-bar sections instead of the fixed 4-bar template (same
    ABA/ABC logic, different section length).

3-6 items each, run through a light condition subset (see the eval
script), Qwen only first.

  python scripts/generate_diversity_probes.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import soundfile as sf

from musicprobe.config import EXP_ROOT, STIMULI_DIR, available_soundfonts
from musicprobe.generators.chords import _voice
from musicprobe.synth import midi_notes, render_midi
from musicprobe.suite_c_tools import (windowed_harmony_report, format_tool_report,
                                       section_similarity, format_section_report)
from musicprobe.theory import NOTE_NAMES

OUT_DIR = STIMULI_DIR / "suite_c" / "diversity_probes"
MANIFEST = Path(__file__).resolve().parent.parent / "manifests" / "diversity_probes.json"

TRANSPOSES = [0, 3, -4]  # 3 realisations per new type, cheap


def _render(bars, dur, out_path: Path) -> float:
    notes, t = [], 0.25
    for root, quality in bars:
        for p in _voice(root, quality, 0):
            notes.append((p, t, t + dur - 0.1))
        t += dur
    sf_name, sf_path = list(available_soundfonts().items())[0]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    render_midi(midi_notes(notes, program=0), sf_path, out_path)
    return t + 0.25


# --- cadence: plagal + half ------------------------------------------------

def build_cadence_plagal(item_id, transpose):
    # bars 1-6 free I/IV/V filler, bar7=IV, bar8=I -- plagal (IV-I, "Amen")
    degrees = [0, 5, 0, 7, 0, 5]
    bars = [(60 + d + transpose, "major") for d in degrees]
    bars += [(65 + transpose, "major"), (60 + transpose, "major")]  # IV, I
    dur = _render(bars, 1.5, OUT_DIR / f"{item_id}.wav")
    bounds = [(0.25 + i * 1.5, 0.25 + (i + 1) * 1.5) for i in range(8)]
    y, sr = sf.read(OUT_DIR / f"{item_id}.wav")
    report = format_tool_report(windowed_harmony_report(y, sr, bounds))
    tonic = NOTE_NAMES[(60 + transpose) % 12]
    sub = NOTE_NAMES[(65 + transpose) % 12]
    return {"item_id": item_id, "phenomenon": "cadence", "subtype": "plagal",
            "transpose": transpose, "audio": str((OUT_DIR / f"{item_id}.wav").relative_to(EXP_ROOT)),
            "ground_truth": f"plagal cadence (IV-I, the 'Amen' cadence): {sub} major resolves to "
                            f"the tonic {tonic} at bar 8",
            "tool_report": report, "duration": dur}


def build_cadence_half(item_id, transpose):
    # bars 1-6 free I/IV filler, bar7=IV, bar8=V -- HALF cadence: ends
    # hanging on the dominant, no resolution to I or vi at all.
    degrees = [0, 5, 0, 5, 0, 5]
    bars = [(60 + d + transpose, "major") for d in degrees]
    bars += [(65 + transpose, "major"), (67 + transpose, "major")]  # IV, V (unresolved)
    dur = _render(bars, 1.5, OUT_DIR / f"{item_id}.wav")
    bounds = [(0.25 + i * 1.5, 0.25 + (i + 1) * 1.5) for i in range(8)]
    y, sr = sf.read(OUT_DIR / f"{item_id}.wav")
    report = format_tool_report(windowed_harmony_report(y, sr, bounds))
    dom = NOTE_NAMES[(67 + transpose) % 12]
    return {"item_id": item_id, "phenomenon": "cadence", "subtype": "half",
            "transpose": transpose, "audio": str((OUT_DIR / f"{item_id}.wav").relative_to(EXP_ROOT)),
            "ground_truth": f"half cadence: the progression ends UNRESOLVED on the dominant "
                            f"({dom} major) at bar 8, no return to the tonic",
            "tool_report": report, "duration": dur}


# --- modulation: stays in one key (no-change control) ----------------------

def build_modulation_nochange(item_id, transpose):
    # bars 1-8: I-V-IV-I-V-IV-V-I (proven vocabulary). bars 9-16: SAME
    # shape, SAME key -- no secondary-dominant pivot, no new tonic.
    degrees = [0, 7, 5, 0, 7, 5, 7, 0] * 2
    bars = [(60 + d + transpose, "major") for d in degrees]
    dur = _render(bars, 1.5, OUT_DIR / f"{item_id}.wav")
    bounds = [(0.25 + i * 1.5, 0.25 + (i + 1) * 1.5) for i in range(16)]
    y, sr = sf.read(OUT_DIR / f"{item_id}.wav")
    report = format_tool_report(windowed_harmony_report(y, sr, bounds))
    tonic = NOTE_NAMES[(60 + transpose) % 12]
    return {"item_id": item_id, "phenomenon": "modulation", "subtype": "no_change",
            "transpose": transpose, "audio": str((OUT_DIR / f"{item_id}.wav").relative_to(EXP_ROOT)),
            "ground_truth": f"NO modulation -- stays in {tonic} major throughout all 16 bars",
            "tool_report": report, "duration": dur}


# --- structure: 6-bar sections instead of 4 ---------------------------------

def build_structure_altlen(item_id, transpose, aba: bool):
    # 6-bar sections (vs the battery's fixed 4-bar template). A = major
    # triads, B = minor triads, C = different major triads (new material).
    sec_a = [(0, "major"), (5, "major"), (7, "major"), (0, "major"), (5, "major"), (7, "major")]
    sec_b = [(9, "minor"), (2, "minor"), (4, "minor"), (9, "minor"), (2, "minor"), (4, "minor")]
    sec_c = [(10, "major"), (3, "major"), (10, "major"), (3, "major"), (10, "major"), (3, "major")]
    third = sec_a if aba else sec_c
    degrees = sec_a + sec_b + third
    bars = [(60 + d + transpose, q) for d, q in degrees]
    dur = _render(bars, 1.0, OUT_DIR / f"{item_id}.wav")
    n = 18  # 3 sections x 6 bars
    bounds = [(0.25 + i * 1.0, 0.25 + (i + 1) * 1.0) for i in range(n)]
    sec_bounds = [(bounds[0][0], bounds[5][1]),
                  (bounds[6][0], bounds[11][1]),
                  (bounds[12][0], bounds[17][1])]
    y, sr = sf.read(OUT_DIR / f"{item_id}.wav")
    sims = section_similarity(y, sr, sec_bounds)
    report = format_section_report(sims)
    gt = ("yes, ABA (6-bar sections) -- the third section returns to the exact opening material"
          if aba else
          "no, ABC (6-bar sections) -- the third section is new material, no return")
    return {"item_id": item_id, "phenomenon": "structure", "subtype": "6bar_" + ("aba" if aba else "abc"),
            "transpose": transpose, "audio": str((OUT_DIR / f"{item_id}.wav").relative_to(EXP_ROOT)),
            "ground_truth": gt, "tool_report": report, "duration": dur}


def main():
    items = []
    for i, t in enumerate(TRANSPOSES):
        items.append(build_cadence_plagal(f"div_cad_plagal_{i}", t))
        items.append(build_cadence_half(f"div_cad_half_{i}", t))
        items.append(build_modulation_nochange(f"div_mod_nochange_{i}", t))
        items.append(build_structure_altlen(f"div_struct6_aba_{i}", t, aba=True))
        items.append(build_structure_altlen(f"div_struct6_abc_{i}", t, aba=False))
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps(items, indent=2))
    print(f"wrote {len(items)} items -> {MANIFEST}")
    for it in items:
        print(f"  {it['item_id']:24s} {it['phenomenon']:11s} {it['subtype']:14s} t={it['transpose']:+d}")


if __name__ == "__main__":
    main()
