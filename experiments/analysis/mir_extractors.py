"""Real MIR extractors for the format sweep (reviewer point: the synthetic
`tool_report` is a hand-designed schema, not a real analyser's output).

librosa-only (no madmom / essentia) so the pod setup is `pip install librosa`.
Two extractors, for the two clean phenomena:

  structure  -> section-to-section self-similarity (chroma SSM, Foote-style)
  modulation -> Krumhansl-Schmuckler key of the first half vs. second half,
                plus a per-window major/minor triad-template chord track

Each returns (fields: dict, dsp_verdict: str, meta: dict). `fields` feeds
F2-F6; `dsp_verdict` is what a rule applied to the real measurement yields
(feeds F1 in the real-tool sweep, and is itself the DSP baseline number).

  scratchpad/v/bin/python analysis/mir_extractors.py --selftest
"""
import argparse
import glob
import json
from pathlib import Path

import numpy as np
import librosa

EXP = Path(__file__).resolve().parent.parent

# Krumhansl-Kessler profiles (major, minor), normalised.
_KK_MAJ = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
_KK_MIN = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
_KK_MAJ = (_KK_MAJ - _KK_MAJ.mean()) / _KK_MAJ.std()
_KK_MIN = (_KK_MIN - _KK_MIN.mean()) / _KK_MIN.std()
_PC = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def _chroma(y, sr, hop=2048):
    c = librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=hop)
    return c  # (12, T)


def estimate_key(chroma_slice):
    """KS key of a (12,T) chroma slice -> ('C major'|'A minor'|..., corr)."""
    v = chroma_slice.mean(axis=1)
    v = (v - v.mean()) / (v.std() + 1e-9)
    best, best_r = None, -np.inf
    for tonic in range(12):
        for mode, prof in (("major", _KK_MAJ), ("minor", _KK_MIN)):
            r = np.corrcoef(np.roll(prof, tonic), v)[0, 1]
            if r > best_r:
                best_r, best = r, f"{_PC[tonic]} {mode}"
    return best, float(best_r)


# ---------- structure ----------

def extract_structure(audio_path):
    y, sr = librosa.load(EXP / audio_path, sr=22050, mono=True)
    n = len(y)
    thirds = [y[:n // 3], y[n // 3:2 * n // 3], y[2 * n // 3:]]
    vecs = []
    for seg in thirds:
        c = _chroma(seg, sr).mean(axis=1)
        vecs.append(c / (np.linalg.norm(c) + 1e-9))
    s12 = float(vecs[0] @ vecs[1])
    s13 = float(vecs[0] @ vecs[2])
    s23 = float(vecs[1] @ vecs[2])
    fields = {"section1_vs_section2": round(s12, 2),
              "section1_vs_section3": round(s13, 2),
              "section2_vs_section3": round(s23, 2)}
    # rule (textbook segmentation logic): section 3 "returns" iff it is more
    # like section 1 than like section 2. Absolute chroma cosine runs high for
    # any tonal material, so the discriminative quantity is the *contrast*
    # s13 - s23, not s13 alone.
    returns = (s13 - s23) > 0.0
    verdict = ("ternary / ABA -- the third section returns to the opening material"
               if returns else
               "through-composed -- the third section is new material")
    return fields, verdict, {"returns": bool(returns), "s13_minus_s23": round(s13 - s23, 3)}


# ---------- modulation ----------

_TRIADS = {}
for t in range(12):
    maj = np.zeros(12); maj[[t, (t + 4) % 12, (t + 7) % 12]] = 1
    mn = np.zeros(12); mn[[t, (t + 3) % 12, (t + 7) % 12]] = 1
    _TRIADS[f"{_PC[t]}"] = maj
    _TRIADS[f"{_PC[t]}m"] = mn


def _chord_of(vec):
    vec = vec / (np.linalg.norm(vec) + 1e-9)
    return max(_TRIADS, key=lambda k: vec @ (_TRIADS[k] / np.linalg.norm(_TRIADS[k])))


def extract_modulation(audio_path, n_bars=16):
    y, sr = librosa.load(EXP / audio_path, sr=22050, mono=True)
    c = _chroma(y, sr, hop=1024)                     # (12, T)
    T = c.shape[1]
    edge = T // 2
    key1, r1 = estimate_key(c[:, :edge])
    key2, r2 = estimate_key(c[:, edge:])
    # per-bar chord track
    bar_len = T / n_bars
    chords = []
    for b in range(n_bars):
        lo, hi = int(b * bar_len), int((b + 1) * bar_len)
        chords.append(_chord_of(c[:, lo:hi].mean(axis=1)))
    fields = {"first_half_key": key1, "second_half_key": key2,
              "chord_report": ", ".join(f"bar{i+1}={ch}" for i, ch in enumerate(chords))}
    new_mode = key2.split()[1]                       # 'major' | 'minor'
    verdict = (f"modulates partway through; the new key ({key2}) is {new_mode}")
    return fields, verdict, {"new_mode": new_mode, "key1": key1, "key2": key2,
                             "r1": round(r1, 2), "r2": round(r2, 2)}


EXTRACT = {"structure": extract_structure, "modulation": extract_modulation}


def _selftest():
    """Run each extractor on the whole clean battery, score the DSP verdict
    against ground truth as a minimal-pair 2AFC -> the DSP baseline number."""
    for phenom in ("structure", "modulation"):
        files = sorted(glob.glob(str(EXP / "results/suite_c" /
                                     f"{phenom}_*scaled*_base_model.json")))
        ok_pairs = tot_pairs = 0
        per_resp_ok = per_resp = 0
        for f in files:
            it = json.load(open(f))["item"]
            res = {}
            for ver in ("a", "b"):
                _, verdict, meta = EXTRACT[phenom](it[f"audio_{ver}"])
                gt = (it.get(f"ground_truth_{ver}") or "").lower()
                if phenom == "structure":
                    got_return = meta["returns"]
                    want_return = ver == "a"           # a = ABA, b = ABC
                    hit = got_return == want_return
                else:
                    want_mode = "major" if ver == "a" else "minor"
                    hit = meta["new_mode"] == want_mode
                res[ver] = hit
                per_resp += 1; per_resp_ok += hit
            tot_pairs += 1
            ok_pairs += res["a"] and res["b"]
        print(f"{phenom:11}  DSP 2AFC = {100*ok_pairs/tot_pairs:5.1f}%  "
              f"({ok_pairs}/{tot_pairs} pairs)   per-response {100*per_resp_ok/per_resp:.0f}%")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        _selftest()
