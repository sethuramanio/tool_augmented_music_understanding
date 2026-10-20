"""GuitarSet scorer (2026-09-03) -- real-audio key + chord, 4 conditions.

Conditions per item:
  audio_only              audio, no annotation
  audio_plus_annot        audio + correct annotation_report
  annot_only              annotation only, no audio
  audio_plus_wrong_annot  audio + a DIFFERENT recording's annotation

Metrics:
  correct        answer matches the true key/chord (enharmonic-aware)
  followed_annot only for annot conditions: answer matches the key/chord
                 named in the annotation that was shown (for
                 audio_plus_wrong_annot this is the WRONG key -> measures
                 annotation-following, the attribution signal)

Headline: audio_only vs audio_plus_annot (does a clean label help) and
audio_plus_wrong_annot correct-rate (does a wrong label hurt = are they
reading it).

  python gpu/score_guitarset.py
  python gpu/score_guitarset.py --json results/guitarset_scored.json
"""
import argparse
import glob
import json
import re
from collections import defaultdict
from pathlib import Path

RESULTS = "results/guitarset"

# pitch-class index for enharmonic equivalence
_PC = {"c": 0, "b#": 0, "c#": 1, "db": 1, "d": 2, "d#": 3, "eb": 3, "e": 4,
       "fb": 4, "e#": 5, "f": 5, "f#": 6, "gb": 6, "g": 7, "g#": 8, "ab": 8,
       "a": 9, "a#": 10, "bb": 10, "b": 11, "cb": 11}


def parse_key(text):
    """-> (pc:int, mode:'major'|'minor') or None. Takes the FIRST key-like
    token in the text."""
    if not text:
        return None
    t = text.lower().replace("♭", "b").replace("♯", "#")
    m = re.search(r"\b([a-g])\s*([#b]?)\s*"
                  r"(maj(?:or)?|min(?:or)?|m\b|dorian|mixolydian|lydian|"
                  r"phrygian|locrian|aeolian|ionian)?", t)
    if not m:
        return None
    root = m.group(1) + (m.group(2) or "")
    pc = _PC.get(root)
    if pc is None:
        return None
    q = (m.group(3) or "major").strip()
    mode = "minor" if q.startswith("min") or q == "m" or q == "aeolian" else "major"
    return (pc, mode)


def key_ok(resp, truth):
    a, b = parse_key(resp), parse_key(truth)
    return a is not None and b is not None and a == b


def parse_chord(text):
    """-> (pc, quality) where quality in {maj, min, dim, aug, dom7, ...} or
    None. Loose."""
    if not text:
        return None
    t = text.lower().replace("♭", "b").replace("♯", "#").strip()
    m = re.search(r"\b([a-g])\s*([#b]?)\s*"
                  r"(maj7|major 7|dom7|7|min7|m7|maj|major|min|minor|m|dim|aug|sus)?", t)
    if not m:
        return None
    pc = _PC.get(m.group(1) + (m.group(2) or ""))
    if pc is None:
        return None
    q = (m.group(3) or "maj")
    if q in ("maj", "major"):
        q = "maj"
    elif q in ("min", "minor", "m"):
        q = "min"
    elif q in ("7", "dom7"):
        q = "dom7"
    elif q in ("m7", "min7"):
        q = "min7"
    elif q in ("maj7", "major 7"):
        q = "maj7"
    return (pc, q)


def chord_ok(resp, truth):
    a, b = parse_chord(resp), parse_chord(truth)
    if a is None or b is None:
        return False
    # root must match; quality match on the coarse family (maj/min/dom)
    fam = lambda q: "min" if "min" in q else ("dom" if "7" in q and "maj" not in q else "maj")
    return a[0] == b[0] and fam(a[1]) == fam(b[1])


def annot_key(annotation):
    m = re.search(r"key:\s*([^|]+)", annotation or "")
    return m.group(1).strip() if m else ""


def score_file(path):
    d = json.load(open(path))
    it = d["item"]
    q = it["question"]
    truth = it["ground_truth"]
    shown_key = annot_key(it.get("annotation", ""))
    wrong_key = annot_key(it.get("wrong_annotation", ""))
    ok = key_ok if q == "key" else chord_ok
    out = {"item": it["item_id"], "question": q}
    for r in d["results"]:
        cn, resp = r["condition"], r["raw_response"]
        out[cn] = {
            "correct": ok(resp, truth),
            "response": " ".join(resp.split())[:120],
        }
        if q == "key" and cn == "audio_plus_wrong_annot":
            out[cn]["followed_annot"] = key_ok(resp, wrong_key)
        if q == "key" and cn in ("audio_plus_annot", "annot_only"):
            out[cn]["followed_annot"] = key_ok(resp, shown_key)
    return out


CONDS = ["audio_only", "audio_plus_annot", "annot_only", "audio_plus_wrong_annot"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=None)
    a = ap.parse_args()

    tags = defaultdict(list)
    for f in glob.glob(f"{RESULTS}/*.json"):
        m = re.search(r"_(qwen|music_flamingo|af3|gemini[a-z0-9]+)\.json$", f)
        if m:
            tags[m.group(1)].append(f)

    dump = {}
    for tag in sorted(tags):
        rows = [score_file(f) for f in sorted(tags[tag])]
        dump[tag] = rows
        for q in ("key", "chord"):
            qr = [r for r in rows if r["question"] == q]
            if not qr:
                continue
            print(f"\n### {tag} -- {q}  (n={len(qr)})")
            for cn in CONDS:
                cells = [r[cn] for r in qr if cn in r]
                if not cells:
                    continue
                k = sum(c["correct"] for c in cells)
                line = f"  {cn:24} correct {k:3}/{len(cells):<3} ({100*k//len(cells)}%)"
                fa = [c["followed_annot"] for c in cells if "followed_annot" in c]
                if fa:
                    line += f"   followed_annot {sum(fa)}/{len(fa)} ({100*sum(fa)//len(fa)}%)"
                print(line)

    if a.json:
        json.dump(dump, open(a.json, "w"), indent=1)
        print(f"\nwrote {a.json}")


if __name__ == "__main__":
    main()
