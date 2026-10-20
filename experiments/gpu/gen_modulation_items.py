"""Parametric modulation item generator (2026-09-15).

WHY THIS EXISTS. The shipped suite varies items only by TRANSPOSITION, and the
transposition never reaches the text. `formats_modulation` hardcodes
"G major"/"A minor" regardless of item, so across all 60 item-versions the
F1/F2-family prompts collapse to **2 distinct strings**. Under greedy decoding
that means the no-audio modulation cells are one prompt pair measured 30 times,
not 30 independent items -- which is why every such cell lands on exactly 0% or
100%, why between-composition variance is zero, and why a 30-item logit-lens
sweep reproduced a 2-item smoke test to two decimals.

This generator varies the THEORY instead of the pitch level:

  * home tonic       12 pitch classes
  * target key       reached by a real functional relationship, not a fixed
                     interval: V / IV / bVII for major targets, vi / iii / ii
                     for minor ones
  * pivot chord      the secondary dominant of the target (V7/x), so bar 9 is
                     a genuine pivot rather than a label

Every item therefore has a different key, a different pivot chord, and
different chord spellings, so the prompt text differs at every format level.

DERIVATION DEPTH. The same underlying fact is offered at three depths, which
turns the binary format contrast into a curve:

  d1  bars9_16_key: A major            1 step  -- classify the named quality
  d2  pivot_chord_bar9: E7             2 steps -- E7 is V7/A -> target A -> major
  d3  bar9_pitches: E, G#, B, D        3 steps -- spell E7 -> V7/A -> A -> major

The 2AFC pairing is preserved: within one item, version a modulates to a MAJOR
target and version b to a MINOR one, from the same opening, so the pair differs
only in the thing being asked about.

  python gpu/gen_modulation_items.py --n-items 24 --out results/suite_gen
  python gpu/gen_modulation_items.py --n-items 4 --no-audio   # text only, fast

Writes one {phenom}_{item_id}_base_model.json per item (the shape
eval_format_sweep.py reads) plus the rendered wavs under stimuli/suite_gen/.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

GPU = Path(__file__).resolve().parent
EXP = GPU.parent
sys.path.insert(0, str(GPU))
sys.path.insert(0, str(EXP))
from musicprobe.config import RESULTS_ROOT, EXP_ROOT  # noqa: E402
from musicprobe.theory import NOTE_NAMES, CHORDS, midi_to_freq  # noqa: E402

PHENOM = "modulation_depth"
SR = 44100
BAR_S = 1.7          # seconds per bar -> 16 bars ~ 27s, matching the shipped stimuli
BASE_OCTAVE = 4      # chord roots around C4

# target-key relationships, as (semitones from home tonic, chord quality of the
# target's own tonic triad). These are functional relationships a theory student
# would name, not arbitrary intervals.
MAJOR_TARGETS = {"V": 7, "IV": 5, "bVII": 10}
MINOR_TARGETS = {"vi": 9, "iii": 4, "ii": 2}


# --- spelling -------------------------------------------------------------
# theory.NOTE_NAMES is sharps-only, which mis-spells any chord needing E#, B#
# or a flat. That is fatal at depth 3, where spelling the chord IS the task:
# C#7 rendered "C#,F,G#,B" shows a diminished 4th where the major 3rd should
# be, so it no longer looks like a dominant 7th at all. Spell by LETTER instead
# -- each chord tone takes the next-but-one letter, and the accidental follows.
_LETTERS = ["C", "D", "E", "F", "G", "A", "B"]
_LETTER_PC = [0, 2, 4, 5, 7, 9, 11]
# conventional key spellings, so we write Eb major and F# minor, not D# major
_MAJOR_KEY = ["C", "Db", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
_MINOR_KEY = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "G#", "A", "Bb", "B"]
_ACC = {-2: "bb", -1: "b", 0: "", 1: "#", 2: "##"}


def _split(name):
    """'Eb' -> (letter index 2, accidental -1)"""
    li = _LETTERS.index(name[0])
    acc = name[1:].count("#") - name[1:].count("b")
    return li, acc


def pc_name(pc):
    return NOTE_NAMES[pc % 12]


def key_label(pc, quality):
    root = (_MAJOR_KEY if quality == "major" else _MINOR_KEY)[pc % 12]
    return f"{root} {quality}"


def spell_from(root_name, iv, degree_step):
    """Note `iv` semitones above root_name, written on the letter `degree_step`
    letters up -- i.e. real interval spelling, so a major 3rd is always a 3rd."""
    li, acc = _split(root_name)
    root_pc = (_LETTER_PC[li] + acc) % 12
    tgt_li = (li + degree_step) % 7
    want_pc = (root_pc + iv) % 12
    delta = (want_pc - _LETTER_PC[tgt_li]) % 12
    if delta > 6:
        delta -= 12
    return _LETTERS[tgt_li] + _ACC[delta]


def chord_pitches(root_name, quality):
    """Correctly spelled chord tones, root position. Root is a NAME (e.g. 'C#'),
    not a pitch class, so its own spelling is preserved."""
    steps = {3: [0, 2, 4], 4: [0, 2, 4, 6]}[len(CHORDS[quality])]
    return [spell_from(root_name, iv, st) for iv, st in zip(CHORDS[quality], steps)]


def root_spelling(root_pc, quality, like=None):
    """Conventional letter spelling of a chord root.

    `like` is a key name whose accidental direction the spelling should follow.
    A secondary dominant must be spelled in its TARGET's direction: the dominant
    of F# minor is C#7, not Db7. Without this the generator emitted "Db7 -> F#
    minor", which is enharmonically right and idiomatically wrong -- and would
    make a knowledge probe ("Db7 is V7 of which key?") look like a model error
    when the answer Gb is perfectly correct."""
    if like is not None:
        return (_MAJOR_KEY if "b" in like else _MINOR_KEY)[root_pc % 12] \
            if ("b" in like or "#" in like) else _MAJOR_KEY[root_pc % 12]
    return (_MINOR_KEY if quality == "minor" else _MAJOR_KEY)[root_pc % 12]


def chord_label(root_pc, quality):
    """C, Am, D7 -- the compact spelling the tool reports use."""
    r = root_spelling(root_pc, quality)
    if quality == "major":
        return r
    if quality == "minor":
        return r + "m"
    if quality == "dominant7":
        return r + "7"
    raise ValueError(quality)


def build_progression(home_pc, target_pc, target_quality):
    """16 bars: 8 in the home key, a pivot at bar 9, then the target key.

    The pivot is V7 of the target, which is what makes bar 9 diagnostic: it
    belongs to neither key's diatonic set outright and points at the target.
    """
    I, IV, V = home_pc, (home_pc + 5) % 12, (home_pc + 7) % 12
    home_bars = [(I, "major"), (IV, "major"), (I, "major"), (V, "major"),
                 (I, "major"), (IV, "major"), (V, "major"), (I, "major")]
    pivot_root = (target_pc + 7) % 12          # V of the target
    pivot = (pivot_root, "dominant7")          # ... as a secondary dominant
    t_i = (target_pc, target_quality)
    t_iv = ((target_pc + 5) % 12, target_quality)
    t_v = ((target_pc + 7) % 12, "major")      # V of target stays major
    target_bars = [t_i, t_iv, t_v, t_i, t_iv, t_i, t_v]
    return home_bars + [pivot] + target_bars, pivot


def render(bars, seed):
    """Additive synthesis of block chords. No soundfont needed -- the shipped
    stimuli are plain 44.1k float too."""
    rng = np.random.default_rng(seed)
    n = int(BAR_S * SR)
    t = np.arange(n) / SR
    # short attack / long decay, so bar boundaries are audible as onsets
    env = np.minimum(1.0, t / 0.02) * np.exp(-2.2 * t)
    out = []
    for root_pc, quality in bars:
        midi_root = 12 * (BASE_OCTAVE + 1) + root_pc
        x = np.zeros(n)
        for iv in CHORDS[quality]:
            f0 = midi_to_freq(midi_root + iv)
            # 3 partials with 1/k falloff -- enough timbre for pitch to be clear
            for k in (1, 2, 3):
                x += (1.0 / k) * np.sin(2 * np.pi * f0 * k * t + rng.uniform(0, 2 * np.pi))
        out.append(x * env)
    y = np.concatenate(out)
    return 0.7 * y / (np.abs(y).max() + 1e-9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-items", type=int, default=24)
    ap.add_argument("--out", default="suite_gen")
    ap.add_argument("--no-audio", action="store_true")
    ap.add_argument("--seed", type=int, default=20260915)
    a = ap.parse_args()

    rng = np.random.default_rng(a.seed)
    outdir = RESULTS_ROOT / a.out
    outdir.mkdir(parents=True, exist_ok=True)
    stim = EXP_ROOT / "stimuli" / a.out
    stim.mkdir(parents=True, exist_ok=True)

    # every (tonic, major-rel, minor-rel) combination, shuffled then truncated,
    # so a small --n-items is still spread across tonics rather than clustered
    combos = [(pc, mr, nr) for pc in range(12)
              for mr in MAJOR_TARGETS for nr in MINOR_TARGETS]
    rng.shuffle(combos)
    combos = combos[:a.n_items]

    written = 0
    for idx, (home_pc, mrel, nrel) in enumerate(combos):
        item_id = f"modgen_{pc_name(home_pc).replace('#','s')}_{mrel}_{nrel}_{idx:03d}"
        rec_item = {"item_id": item_id, "home_key": key_label(home_pc, "major")}
        for version, rel, quality in (("a", mrel, "major"), ("b", nrel, "minor")):
            off = (MAJOR_TARGETS if quality == "major" else MINOR_TARGETS)[rel]
            target_pc = (home_pc + off) % 12
            bars, pivot = build_progression(home_pc, target_pc, quality)
            pivot_root, _ = pivot
            tgt_label = key_label(target_pc, quality)
            pivot_name = root_spelling(pivot_root, "dominant7", like=tgt_label)
            chords = ", ".join(f"bar{i+1}={chord_label(r, q)}"
                               for i, (r, q) in enumerate(bars))
            chords = chords.replace(f"bar9={chord_label(pivot_root,'dominant7')}",
                                    f"bar9={pivot_name}7")
            # everything the depth ladder needs, encoded in the tool report so
            # the FMT signature (tool_report, version) is unchanged
            tr = (f"chord_report: {chords} | "
                  f"target_key={key_label(target_pc, quality)} | "
                  f"pivot_bar9={pivot_name}7 | "
                  f"pivot_pitches={','.join(chord_pitches(pivot_name, 'dominant7'))} | "
                  f"home_key={key_label(home_pc, 'major')} | "
                  f"relationship={rel}")
            rec_item[f"tool_report_{version}"] = tr
            rec_item[f"ground_truth_{version}"] = (
                f"modulates from {key_label(home_pc,'major')} to "
                f"{key_label(target_pc, quality)} at bar 9 "
                f"(pivot {pivot_name}7 = V7/{rel})")
            wav_rel = f"stimuli/{a.out}/{item_id}_{version}.wav"
            rec_item[f"audio_{version}"] = wav_rel
            if not a.no_audio:
                import soundfile as sf
                sf.write(EXP_ROOT / wav_rel, render(bars, a.seed + idx), SR)
        json.dump({"item": rec_item, "phenom": PHENOM, "model": "generator",
                   "tag": "base_model", "results": []},
                  open(outdir / f"{PHENOM}_{item_id}_base_model.json", "w"), indent=1)
        written += 1

    print(f"wrote {written} items -> {outdir}")
    if not a.no_audio:
        print(f"wrote {written*2} wavs -> {stim}")
    # distinctness is the whole point of this generator -- report it
    trs = set()
    for f in outdir.glob("*.json"):
        d = json.load(open(f))["item"]
        trs.update(d[f"tool_report_{v}"] for v in ("a", "b"))
    print(f"distinct tool reports: {len(trs)} of {written*2} item-versions")


if __name__ == "__main__":
    main()
