"""Rebuttal fix (2026-12-05), Reviewer 9167 point 3.

Gemini 3.6 Flash has 60 no-audio pairs but only the 12 pairs that also have
an audio run. Table 2 currently compares 60-pair no-audio against 12-pair
audio -- not an apples-to-apples contrast. Restrict the no-audio side to
the SAME 12 item_ids and report both deltas on that matched subset.

  python analysis/gemini36_matched_subset.py
"""
import glob
import json
import sys
from collections import defaultdict
from pathlib import Path

EXP = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EXP / "gpu"))
from score_format_sweep import is_correct  # noqa: E402

INTERPRETED = {"F1_verbatim_answer", "F3_prose"}
RAW = {"F2_atomic_measure", "F4_multifact_report", "F5_multifact_distr", "F6_json"}
CLEAN = {"structure", "modulation"}


def main():
    # (fmt, aud, item_id) -> {a: ok, b: ok}
    cells = defaultdict(dict)
    audio_items = set()
    for f in glob.glob(str(EXP / "results/format_sweep/*gemini36flash.json")):
        d = json.load(open(f))
        ph, iid = d["phenom"], d["item"]["item_id"]
        if ph not in CLEAN:
            continue
        for r in d["results"]:
            aud = "audio" if r["with_audio"] else "noaudio"
            if aud == "audio":
                audio_items.add(iid)
            cells[(r["format"], aud, iid)][r["version"]] = is_correct(ph, r["version"], r["raw_response"])

    print(f"items with an audio run: {len(audio_items)}")

    def pooled(group, aud, restrict):
        ok = n = 0
        for fmt in group:
            for iid in restrict:
                ab = cells.get((fmt, aud, iid))
                if ab and "a" in ab and "b" in ab:
                    ok += ab["a"] and ab["b"]
                    n += 1
        return ok, n

    all_items = {iid for (_, _, iid) in cells}
    for label, restrict in [("ALL no-audio items (n=60)", all_items),
                             ("MATCHED subset only (n=12, same pairs as audio)", audio_items)]:
        i_ok, i_n = pooled(INTERPRETED, "noaudio", restrict)
        r_ok, r_n = pooled(RAW, "noaudio", restrict)
        print(f"\n{label}")
        if i_n and r_n:
            print(f"  no-audio: interp {100*i_ok/i_n:.1f}% ({i_ok}/{i_n})  raw {100*r_ok/r_n:.1f}% ({r_ok}/{r_n})  "
                  f"delta {100*i_ok/i_n - 100*r_ok/r_n:.1f}pp")

    i_ok, i_n = pooled(INTERPRETED, "audio", audio_items)
    r_ok, r_n = pooled(RAW, "audio", audio_items)
    print(f"\nWITH AUDIO (n=12, the only pairs that exist)")
    print(f"  interp {100*i_ok/i_n:.1f}% ({i_ok}/{i_n})  raw {100*r_ok/r_n:.1f}% ({r_ok}/{r_n})  "
          f"delta {100*i_ok/i_n - 100*r_ok/r_n:.1f}pp")


if __name__ == "__main__":
    main()
