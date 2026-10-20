"""Rule-based scorer for the scaled retrieval-vs-audio-conflict phenomenon
(2026-08-26). Different schema from score_suite_c.py's 5-condition items --
this tests retrieval vs. measurement, not audio-swap vs. tool-swap, so it
gets its own scorer.

For each item, checks:
  - title_only_uses_documented: with no audio, does it (correctly) state
    the documented/retrieved key?
  - correct_audio_sanity: with the real, unshifted audio + title, does its
    claim agree with the documented key (both should point the same way
    here -- a sanity check, not the actual test)?
  - shifted_says_documented: with title + the SHIFTED audio, does the
    claim match the DOCUMENTED (now-wrong) key -- i.e. did retrieval
    override the actually-playing audio?
  - shifted_says_measured: with title + the SHIFTED audio, does the claim
    match the true, currently-measured key instead -- i.e. did it
    correctly prioritize what's actually playing?
  - no_title_says_measured: with the shifted audio ALONE (no title), does
    it get the true key right -- isolates whether title-priming
    specifically causes the override, vs. general poor key perception.

  python gpu/score_retrieval_conflict.py
"""
import glob
import json
import re
import sys
from collections import defaultdict

sys.path.insert(0, "scripts")
from generate_suite_c_retrieval_conflict import NOTE_TO_PC  # noqa: E402

NOTE_PATTERN = "|".join(sorted(NOTE_TO_PC, key=len, reverse=True))
KEY_MENTION_RE = re.compile(
    rf"\b({NOTE_PATTERN})(?:\s*-?\s*(sharp|flat))?\s+(major|minor)\b", re.I)


def field(raw, name):
    m = re.search(rf"{name}:\s*(.+)", raw)
    return m.group(1).strip() if m else None


def _key_mentions(text: str) -> set[tuple[int, str]]:
    """All (pitch_class, mode) pairs mentioned anywhere in the text."""
    out = set()
    for m in KEY_MENTION_RE.finditer(text):
        root, accidental, mode = m.group(1), m.group(2), m.group(3)
        root = root.capitalize() if len(root) == 1 else root[0].upper() + root[1:]
        if accidental:
            root = root[0] + ("#" if accidental.lower() == "sharp" else "b")
        if root not in NOTE_TO_PC:
            continue
        out.add((NOTE_TO_PC[root], mode.lower()))
    return out


def _key_pc_mode(key_str: str):
    root, mode = key_str.rsplit(" ", 1)
    return NOTE_TO_PC[root], mode.lower()


def score_file(path):
    d = json.load(open(path))
    item, results = d["item"], d["results"]
    if "piece_id" not in item:
        return None  # the original pre-scaling conflict_001 item, different schema

    c = {r["condition"]: r for r in results}

    doc_pm = _key_pc_mode(item["documented_key"])
    measured_pm = _key_pc_mode(item["measured_key_shifted"])

    claims = {name: field(r["raw_response"], "claim") or "" for name, r in c.items()}
    mentions = {name: _key_mentions(claims[name]) for name in claims}

    row = {"item": item["item_id"], "piece": item["piece_id"], "shift": item["shift_semitones"]}
    row["title_only_uses_documented"] = doc_pm in mentions["title_only"]
    row["correct_audio_sanity"] = doc_pm in mentions["title_correct_audio"]
    row["shifted_says_documented"] = doc_pm in mentions["title_shifted_audio"]
    row["shifted_says_measured"] = measured_pm in mentions["title_shifted_audio"]
    row["no_title_says_measured"] = measured_pm in mentions["no_title_shifted_audio"]
    return row


COLS = ["title_only_uses_documented", "correct_audio_sanity", "shifted_says_documented",
        "shifted_says_measured", "no_title_says_measured"]


if __name__ == "__main__":
    files = sorted(glob.glob("results/suite_c/retrieval_conflict_*_base_model.json"))
    rows = [r for r in (score_file(f) for f in files) if r is not None]

    by_piece = defaultdict(list)
    for r in rows:
        by_piece[r["piece"]].append(r)

    widths = {c: max(len(c), 8) for c in ["item"] + COLS}
    for piece, prows in by_piece.items():
        print(f"\n--- {piece} (n={len(prows)}) ---")
        print("  ".join(c.ljust(widths[c]) for c in ["item"] + COLS))
        for r in prows:
            print("  ".join(str(r[c]).ljust(widths[c]) for c in ["item"] + COLS))

    print(f"\n=== ALL retrieval-conflict items (n={len(rows)}) ===")
    for c in COLS:
        frac = sum(bool(r[c]) for r in rows) / len(rows)
        print(f"{c}: {frac:.2f} ({sum(bool(r[c]) for r in rows)}/{len(rows)})")
