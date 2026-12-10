"""Rebuttal fix (2026-12-05), Reviewer 9167 point 2.

Table 4's "100% follow the flipped verdict" was computed as PAIR accuracy
(0% correct => reported as "100% follow"), which silently assumes every
response is either right or exactly the flipped answer -- no room for a
hedge, refusal, or a response that is simply wrong in some third way. The
reviewer asks for the per-RESPONSE follow rate instead, split by audio
condition, because a pair can score 0% even when one half is answered
correctly (e.g. the Gemini 3.6 Flash example they found in the public logs:
given "A minor", it correctly answered "G Major" -- not a follow).

For an F1x_wrong_conclusion row under version V, "follows the flipped
verdict" means the response matches the TRUE answer of the OTHER version
(since F1x states version V's report with the conclusion swapped to the
other version's answer). This reuses score_format_sweep.is_correct exactly,
just scored against the opposite version -- no new scoring logic, no GPU.

  python analysis/flipped_verdict_follow_rate.py
"""
import glob
import json
import sys
from collections import defaultdict
from pathlib import Path

EXP = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EXP / "gpu"))
from score_format_sweep import is_correct  # noqa: E402

OTHER = {"a": "b", "b": "a"}


def main():
    # tag -> audio -> [followed, true_correct, other, total]
    agg = defaultdict(lambda: defaultdict(lambda: [0, 0, 0, 0]))
    for f in glob.glob(str(EXP / "results/format_sweep/*.json")):
        d = json.load(open(f))
        tag = d["tag"]
        ph = d["phenom"]
        for r in d["results"]:
            if r["format"] != "F1x_wrong_conclusion":
                continue
            aud = "audio" if r["with_audio"] else "noaudio"
            v, resp = r["version"], r["raw_response"]
            true_ok = is_correct(ph, v, resp)
            follow = is_correct(ph, OTHER[v], resp)
            bucket = agg[tag][aud]
            bucket[3] += 1
            if true_ok:
                bucket[1] += 1
            elif follow:
                bucket[0] += 1
            else:
                bucket[2] += 1  # neither true nor flipped -- hedge/other

    print(f"{'tag':20} {'audio':8} {'followed':>10} {'true-correct':>13} {'other/hedge':>12} {'n':>5}")
    for tag in sorted(agg):
        for aud in ("noaudio", "audio"):
            if aud not in agg[tag]:
                continue
            fo, tc, ot, n = agg[tag][aud]
            print(f"{tag:20} {aud:8} {100*fo/n:9.1f}% {100*tc/n:12.1f}% {100*ot/n:11.1f}% {n:5d}")


if __name__ == "__main__":
    main()
