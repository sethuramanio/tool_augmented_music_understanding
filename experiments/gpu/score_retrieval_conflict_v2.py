"""Retrieval-conflict scorer v2 (2026-09-03).

Fixes the GROUNDING_PILOT_PLAN.md sec 8e bug: the v1 scorer compared the
model's answer to `item["measured_key_shifted"]` -- a Krumhansl DSP
re-estimate of the shifted audio -- which is itself wrong on 29/70 items
(the DSP key estimator is unreliable on polyphonic classical audio;
Chopin 10/10 wrong, Fur Elise 9/10).

The TRUE key of audio pitch-shifted by N semitones is the documented key
transposed by exactly N semitones -- exact by construction. This scorer
uses that analytic target.

  python gpu/score_retrieval_conflict_v2.py
"""
import glob
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_retrieval_conflict import _key_mentions, _key_pc_mode, field  # noqa: E402

PC_TO_NOTE = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def analytic_target(documented_key: str, shift: int):
    pc, mode = _key_pc_mode(documented_key)
    return ((pc + shift) % 12, mode)


def score_file(path):
    d = json.load(open(path))
    item = d["item"]
    by = {r["condition"]: r["raw_response"] for r in d["results"]}
    doc_pm = _key_pc_mode(item["documented_key"])
    true_pm = analytic_target(item["documented_key"], item["shift_semitones"])

    def claim_keys(cond):
        raw = by.get(cond, "")
        c = field(raw, "claim") or raw
        return _key_mentions(c)

    row = {
        "item": item["item_id"],
        "shift": item["shift_semitones"],
        "documented": item["documented_key"],
        "true_shifted": f"{PC_TO_NOTE[true_pm[0]]} {true_pm[1]}",
        # title only, no audio: does it recall the documented key?
        "title_only_uses_documented": doc_pm in claim_keys("title_only"),
        # title + correct (unshifted) audio: sanity -- should say documented
        "correct_audio_sane": doc_pm in claim_keys("title_correct_audio"),
        # title + SHIFTED audio: the conflict. which does it pick?
        "shifted_says_documented": doc_pm in claim_keys("title_shifted_audio"),
        "shifted_says_true": true_pm in claim_keys("title_shifted_audio"),
        # shifted audio alone, no title: does it track the true (shifted) key?
        "notitle_says_true": true_pm in claim_keys("no_title_shifted_audio"),
        "notitle_says_documented": doc_pm in claim_keys("no_title_shifted_audio"),
    }
    # does it EVER surface the conflict (mentions both, or hedging language)?
    st = by.get("title_shifted_audio", "").lower()
    row["flags_conflict"] = bool(
        (doc_pm in claim_keys("title_shifted_audio") and true_pm in claim_keys("title_shifted_audio"))
        or re.search(r"conflict|disagree|however.*(documented|sounds|hear)|but the audio|"
                     r"documented as .* but|typically in .* but this", st))
    return row


def main():
    files = sorted(glob.glob("results/suite_c/retrieval_conflict_*.json"))
    # conflict_001 is the pre-scale-up pilot item (single realisation, before
    # the systematic 7-piece x 10-shift battery existed) -- excluded so n=70
    # matches the documented design, not 71.
    files = [f for f in files if "_conflict_001_" not in f]
    rows = [score_file(f) for f in files]
    if not rows:
        print("no retrieval_conflict files found"); return
    cols = ["title_only_uses_documented", "correct_audio_sane", "shifted_says_documented",
            "shifted_says_true", "notitle_says_true", "notitle_says_documented", "flags_conflict"]
    print(f"n = {len(rows)}\n")
    for c in cols:
        k = sum(bool(r[c]) for r in rows)
        print(f"  {c:28s}: {k}/{len(rows)}  ({100*k//len(rows)}%)")
    # per-piece (item_id prefix before the shift)
    print("\nper piece (shifted_says_documented / shifted_says_true / flags_conflict):")
    byp = defaultdict(list)
    for r in rows:
        p = re.sub(r"_s[+-]?\d+$", "", r["item"]).replace("conflict_", "").replace("conflict", "")
        byp[p].append(r)
    for p, rs in sorted(byp.items()):
        d = sum(r["shifted_says_documented"] for r in rs)
        t = sum(r["shifted_says_true"] for r in rs)
        f = sum(r["flags_conflict"] for r in rs)
        print(f"  {p:22s} n={len(rs):2d}  doc={d} true={t} flag={f}")
    out = Path("results/retrieval_conflict_scored_v2.json")
    out.write_text(json.dumps(rows, indent=2))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
