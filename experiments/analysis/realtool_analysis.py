"""Analyse the real-tool format sweep (results/format_sweep_realtool/).

Splits by whether the librosa extractor's verdict was correct:
  - TOOL-CORRECT items: the clean format comparison, now with a real MIR
    analyser's output instead of the hand-designed tool_report. Expect the
    synthetic pattern (F1/F3 high, F4/F5 low).
  - TOOL-WRONG items: does the model follow the tool's (wrong) F1 verdict,
    while reverting to its prior on F2-F6?

  scratchpad/v/bin/python analysis/realtool_analysis.py
"""
import glob
import json
import sys
from collections import defaultdict
from pathlib import Path

EXP = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EXP / "gpu"))
from score_format_sweep import is_correct, FORMATS  # noqa: E402

LAB = {"base_model": "Qwen2.5-Omni", "music_flamingo": "Music Flamingo", "af3": "Audio Flamingo 3",
       "gemini25flash": "Gemini 2.5 Flash", "gemini36flash": "Gemini 3.6 Flash"}
INTERP = {"F1_verbatim_answer", "F3_prose"}
RAW = {"F2_atomic_measure", "F4_multifact_report", "F5_multifact_distr", "F6_json"}


def main():
    # tag -> subset -> (format, audio) -> [2AFC bool]
    D = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    n_files = defaultdict(lambda: [0, 0])   # tag -> [tool_correct_pairs, total]
    for f in glob.glob(str(EXP / "results/format_sweep_realtool/*.json")):
        d = json.load(open(f))
        ph, tag = d["phenom"], d["tag"]
        tc = bool(d.get("tool_correct_a")) and bool(d.get("tool_correct_b"))
        subset = "tool_correct" if tc else "tool_wrong"
        n_files[tag][0] += tc
        n_files[tag][1] += 1
        cells = defaultdict(dict)
        for r in d["results"]:
            cells[(r["format"], "audio" if r["with_audio"] else "noaudio")][r["version"]] = \
                is_correct(ph, r["version"], r["raw_response"])
        for k, ab in cells.items():
            if "a" in ab and "b" in ab:
                D[tag][subset][k].append(ab["a"] and ab["b"])

    for tag in ("base_model", "music_flamingo", "af3", "gemini25flash", "gemini36flash"):
        if tag not in D:
            continue
        tcp, tot = n_files[tag]
        print(f"\n{'='*72}\n{LAB.get(tag, tag)}   tool-correct pairs: {tcp}/{tot}\n{'='*72}")
        for subset in ("tool_correct", "tool_wrong"):
            cells = D[tag][subset]
            if not any(cells.values()):
                continue
            print(f"  --- {subset} ---")
            for aud in ("noaudio", "audio"):
                row = []
                for fmt in FORMATS:
                    v = cells.get((fmt, aud), [])
                    row.append(f"{fmt.split('_')[0]}={100*sum(v)//len(v) if v else 0:>3}({len(v)})")
                if any(cells.get((fmt, aud)) for fmt in FORMATS):
                    ip = [x for fmt in INTERP for x in cells.get((fmt, aud), [])]
                    rp = [x for fmt in RAW for x in cells.get((fmt, aud), [])]
                    d = (100 * sum(ip) / len(ip) if ip else 0) - (100 * sum(rp) / len(rp) if rp else 0)
                    print(f"    {aud:8} " + "  ".join(row) + f"   | interp-raw Δ={d:+.0f}pp")


if __name__ == "__main__":
    main()
