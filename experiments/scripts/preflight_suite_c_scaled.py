"""GPU-free preflight for the content-N-6 Suite C scale-up (2026-09-02).

Builds every (phenomenon, variant, transpose) item -- which also RENDERS
its audio, so this doubles as the regeneration step -- and checks the
phenomenon's A-vs-B contrast is actually detectable by its DSP tool, with
no model in the loop. Prints a pass/fail matrix per phenomenon and the
`_EXCLUDED` set to paste into the eval scripts for any contaminated cells
(same discipline as the original n=51 preflight; see GROUNDING_PILOT_PLAN.md).

  python scripts/preflight_suite_c_scaled.py
  python scripts/preflight_suite_c_scaled.py --phenomenon scale --variants 3 4 5
"""
import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import soundfile as sf  # noqa: E402
from musicprobe.config import EXP_ROOT  # noqa: E402

TRANSPOSES = list(range(-8, 9))
NVAR = 6


def _bars(report, upto=None):
    bars = re.findall(r"bar(\d+)=([^,\s|]+)", report)
    return [(int(n), c) for n, c in bars if upto is None or int(n) <= upto]


def check_cadence(item):
    a, b = item["tool_report_a"], item["tool_report_b"]
    a17 = [c for n, c in _bars(a) if n <= 7]
    b17 = [c for n, c in _bars(b) if n <= 7]
    if a17 != b17:
        return False, f"bars1-7 differ: {a17} vs {b17}"
    a8 = [c for n, c in _bars(a) if n == 8]
    b8 = [c for n, c in _bars(b) if n == 8]
    if not a8 or not b8 or a8 == b8:
        return False, f"bar8 not distinct: {a8} vs {b8}"
    return True, ""


def check_modulation(item):
    a, b = item["tool_report_a"], item["tool_report_b"]
    a18 = [c for n, c in _bars(a) if n <= 8]
    b18 = [c for n, c in _bars(b) if n <= 8]
    if a18 != b18:
        return False, f"bars1-8 differ: {a18} vs {b18}"
    # second-half harmony must differ between targets
    a916 = [c for n, c in _bars(a) if n >= 9]
    b916 = [c for n, c in _bars(b) if n >= 9]
    if a916 == b916:
        return False, "bars9-16 identical across targets"
    return True, ""


def check_motif(item):
    def seqs(r):
        p1 = re.search(r"phrase1_intervals_semitones:\s*(\[[^\]]*\]|None)", r)
        p2 = re.search(r"phrase2_intervals_semitones:\s*(\[[^\]]*\]|None)", r)
        return (p1.group(1) if p1 else "?"), (p2.group(1) if p2 else "?")
    p1a, p2a = seqs(item["tool_report_a"])
    p1b, p2b = seqs(item["tool_report_b"])
    if "None" in (p1a, p2a, p1b, p2b) or "?" in (p1a, p2a, p1b, p2b):
        return False, f"pitch tracker returned None ({p1a},{p2a},{p1b},{p2b})"
    if p1a != p1b:
        return False, f"phrase1 differs across versions: {p1a} vs {p1b}"
    if p2a != p1a:
        return False, f"version A phrase2 != phrase1 (should be true transposition): {p1a} vs {p2a}"
    if p2b == p1b:
        return False, f"version B phrase2 == phrase1 (should be altered): {p1b} vs {p2b}"
    return True, ""


def check_scale(item):
    # tool_report_a should show a raised 4th, tool_report_b a natural 4th,
    # both with the correct tonal center.
    def notes(r):
        m = re.search(r"notes_used:\s*([^|]+)", r)
        return [x.strip() for x in m.group(1).split(",")] if m else []
    def center(r):
        m = re.search(r"tonal_center:\s*(\S+)", r)
        return m.group(1) if m else "?"
    tonic = item["tonic"]
    from musicprobe.theory import NOTE_NAMES
    ti = NOTE_NAMES.index(tonic)
    nat4 = NOTE_NAMES[(ti + 5) % 12]
    raised4 = NOTE_NAMES[(ti + 6) % 12]
    na, nb = notes(item["tool_report_a"]), notes(item["tool_report_b"])
    ca, cb = center(item["tool_report_a"]), center(item["tool_report_b"])
    if ca != tonic or cb != tonic:
        return False, f"tonal center wrong: a={ca} b={cb} (want {tonic})"
    if raised4 not in na or nat4 in na:
        return False, f"version A (Lydian) 4th wrong: notes={na} want {raised4} not {nat4}"
    if nat4 not in nb or raised4 in nb:
        return False, f"version B (major) 4th wrong: notes={nb} want {nat4} not {raised4}"
    return True, ""


def check_structure(item):
    def sim13(r):
        m = re.search(r"section1_vs_section3=(-?[\d.]+)", r)
        return float(m.group(1)) if m else float("nan")
    a, b = sim13(item["tool_report_a"]), sim13(item["tool_report_b"])
    if not (a > 0.9):
        return False, f"version A section1~section3 sim={a:.2f} (want >0.9 -- true repeat)"
    if not (b < a - 0.3):
        return False, f"version B section1~section3 sim={b:.2f} not clearly < A's {a:.2f}"
    return True, ""


def check_style(item):
    # aggregate: version A should show more 7th chords, version B more plain triads.
    a7 = len(re.findall(r"bar\d+=[A-G][#b]?7", item["tool_report_a"]))
    b7 = len(re.findall(r"bar\d+=[A-G][#b]?7", item["tool_report_b"]))
    if not (a7 > b7):
        return False, f"7th-chord count not A>B: a={a7} b={b7}"
    ta = re.search(r"estimated_tempo_bpm:\s*([\d.]+)", item["tool_report_a"])
    tb = re.search(r"estimated_tempo_bpm:\s*([\d.]+)", item["tool_report_b"])
    if ta and tb and float(ta.group(1)) >= float(tb.group(1)):
        return False, f"tempo not A<B (blues slower): a={ta.group(1)} b={tb.group(1)}"
    return True, ""


PHENOMENA = {
    "cadence": ("generate_suite_c_cadence", check_cadence),
    "modulation": ("generate_suite_c_modulation", check_modulation),
    "motif": ("generate_suite_c_motif", check_motif),
    "scale": ("generate_suite_c_scale", check_scale),
    "structure": ("generate_suite_c_structure", check_structure),
    "style": ("generate_suite_c_style", check_style),
}


def run(phenomenon, variants):
    mod_name, check = PHENOMENA[phenomenon]
    build_item = __import__(mod_name).build_item
    print(f"\n{'='*66}\n{phenomenon}\n{'='*66}")
    header = "var\\t  " + " ".join(f"{t:+d}" for t in TRANSPOSES)
    print(header)
    excluded = []
    total_pass = 0
    for v in variants:
        row = [f" v{v}  "]
        for t in TRANSPOSES:
            try:
                item = build_item(item_id=f"{phenomenon[:4]}_scaled_v{v}_t{t:+d}",
                                  transpose=t, variant=v)
                ok, msg = check(item)
            except Exception as e:  # noqa: BLE001
                ok, msg = False, f"EXC {type(e).__name__}: {e}"
            if ok:
                row.append(" ok")
                total_pass += 1
            else:
                row.append(" XX")
                excluded.append((v, t, msg))
        print(" ".join(row))
    print(f"\n{phenomenon}: {total_pass}/{len(variants)*len(TRANSPOSES)} cells pass")
    if excluded:
        print(f"  _EXCLUDED additions for eval_suite_c_{phenomenon}.py:")
        print("   " + ", ".join(f"({v}, {t})" for v, t, _ in excluded))
        for v, t, msg in excluded[:12]:
            print(f"     (v{v}, t{t:+d}): {msg}")
    return excluded


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--phenomenon", default=None, choices=list(PHENOMENA))
    ap.add_argument("--variants", type=int, nargs="+", default=list(range(NVAR)))
    a = ap.parse_args()
    targets = [a.phenomenon] if a.phenomenon else list(PHENOMENA)
    allbad = {}
    for p in targets:
        allbad[p] = run(p, a.variants)
    print(f"\n{'='*66}\nSUMMARY\n{'='*66}")
    for p, bad in allbad.items():
        print(f"  {p}: {len(bad)} contaminated cells")
