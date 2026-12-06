"""Isolated sub-skill probe (2026-09-16).

WHY. The depth ladder shows accuracy collapsing from ~80% at one step to ~0% at
three. The obvious objection is that the deeper rungs need MORE KNOWLEDGE, not
more steps: d2 needs the secondary-dominant convention, d3 needs chord spelling
on top of it. If the model simply lacks those facts, the ladder measures a
knowledge gap and the "derivation budget" reading is wrong.

This asks each sub-skill ON ITS OWN, with no chaining, using exactly the facts
the ladder's items require:

  K1 spell      "Which chord is spelled A, C#, E, G?"            -> A7
  K2 function   "A7 is the V7 of which key?"                     -> D
  K3 degree     "In a major key, is the triad on vi major/minor?"-> minor
  K4 classify   "Is 'D major' a major or a minor key?"           -> major

K1+K2+K3 chained IS d3. K2+K3 chained IS d2. K4 alone IS d1. So if the isolated
scores are high while d2/d3 are near zero, the facts are present and it is the
COMPOSITION that fails -- which is the claim. If an isolated score is itself
low, that sub-skill is a knowledge gap and the corresponding rung must be
reported as confounded.

K3 is skipped for bVII items: flat-VII is not diatonic, so "the triad on that
degree" has no unambiguous answer and a wrong answer would not mean ignorance.

  python gpu/knowledge_probe.py --model qwen
  python gpu/knowledge_probe.py --model af3 --limit 4

Writes results/mechanism/knowledge_probe_<tag>.csv
"""
import argparse
import csv
import glob
import json
import re
import sys
from pathlib import Path

GPU = Path(__file__).resolve().parent
EXP = GPU.parent
sys.path.insert(0, str(GPU))
sys.path.insert(0, str(EXP))
from musicprobe.config import RESULTS_ROOT  # noqa: E402
from eval_format_sweep import load_gen  # noqa: E402

PHENOM = "modulation_depth"
DEGREE_WORD = {"V": "fifth", "IV": "fourth", "ii": "second",
               "iii": "third", "vi": "sixth"}
DEGREE_QUALITY = {"V": "major", "IV": "major", "ii": "minor",
                  "iii": "minor", "vi": "minor"}
# (rebuttal fix, 2026-12-05) the old pattern ended in \b, which asserts a
# non-word char after the optional accidental -- but a digit (chord quality,
# e.g. the "7" in "A7") IS a word char, so "A7" never matched at all and every
# chord name written with its quality was scored as if no note were present.
# A lookahead that only excludes a following LETTER (not a digit) fixes this.
NOTE_RE = re.compile(r"\b([A-G])\s*(#|b|sharp|flat)?(?![A-Za-z])")


def norm_note(letter, acc):
    acc = (acc or "").lower()
    suf = "#" if acc in ("#", "sharp") else ("b" if acc in ("b", "flat") else "")
    return letter.upper() + suf


def notes_in(text):
    return [norm_note(m.group(1), m.group(2)) for m in NOTE_RE.finditer(text)]


def enharm(n):
    """{'A#','Bb'} style equivalence so a correct answer spelled the other way
    still counts -- we are testing knowledge, not spelling convention."""
    table = {"A#": "Bb", "Bb": "A#", "C#": "Db", "Db": "C#", "D#": "Eb",
             "Eb": "D#", "F#": "Gb", "Gb": "F#", "G#": "Ab", "Ab": "G#",
             "E#": "F", "F": "E#", "B#": "C", "C": "B#"}
    return {n, table.get(n, n)}


def quality_of(text):
    """last major/minor mention wins -- matches the main scorer's convention"""
    t = text.lower()
    hasM, hasm = "major" in t, "minor" in t
    if hasM and hasm:
        return "major" if t.rfind("major") > t.rfind("minor") else "minor"
    if hasM:
        return "major"
    if hasm:
        return "minor"
    return "?"


def build_questions(item, version):
    tr = item[f"tool_report_{version}"]
    def f(k):
        m = re.search(rf"{k}=([^|]+)", tr)
        return m.group(1).strip() if m else "?"
    pivot = f("pivot_bar9")                    # 'A7'
    pitches = f("pivot_pitches")               # 'A,C#,E,G'
    target = f("target_key")                   # 'D major'
    rel = f("relationship")                    # 'IV'
    home = f("home_key")                       # 'A major'
    pivot_root = re.match(r"([A-G][#b]?)", pivot).group(1)
    target_root = re.match(r"([A-G][#b]?)", target).group(1)
    qs = [
        ("K1_spell",
         f"Which chord is spelled {pitches.replace(',', ', ')}? "
         f"Answer with the chord name only.",
         {"root": pivot_root, "seventh": True}),
        ("K2_function",
         f"The chord {pivot} is the dominant seventh (V7) of which key? "
         f"Answer with the tonic note of that key only.",
         {"root": target_root}),
        ("K4_classify",
         f"Is '{target}' a major key or a minor key? Answer with one word.",
         {"quality": target.split()[-1]}),
    ]
    if rel in DEGREE_WORD:
        qs.append(("K3_degree",
                   f"In a major key, is the triad built on the {DEGREE_WORD[rel]} "
                   f"degree ({rel}) major or minor? Answer with one word.",
                   {"quality": DEGREE_QUALITY[rel]}))
    return qs, {"pivot": pivot, "target": target, "rel": rel, "home": home}


def score(kind, expect, resp):
    if not resp:
        return False
    if kind == "K1_spell":
        ns = notes_in(resp)
        root_ok = bool(ns) and bool(enharm(ns[0]) & enharm(expect["root"]))
        sev_ok = ("7" in resp) or ("seventh" in resp.lower())
        return root_ok and sev_ok
    if kind == "K2_function":
        ns = notes_in(resp)
        # the pivot's own letter often appears first when the model restates the
        # question, so accept the expected root anywhere in the answer
        return any(enharm(n) & enharm(expect["root"]) for n in ns)
    return quality_of(resp) == expect["quality"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()

    files = sorted(glob.glob(str(RESULTS_ROOT / "suite_gen" / f"{PHENOM}_*.json")))
    items = [json.load(open(f))["item"] for f in files]
    if a.limit:
        items = items[:a.limit]
    tag = {"qwen": "base_model"}.get(a.model, a.model)
    print(f"{len(items)} items, model={a.model}", flush=True)

    gen = load_gen(a.model)
    rows = []
    for it in items:
        for version in ("a", "b"):
            qs, meta = build_questions(it, version)
            for kind, q, expect in qs:
                resp = gen(q, None)
                ok = score(kind, expect, resp)
                rows.append({"item_id": it["item_id"], "version": version,
                             "kind": kind, "question": q,
                             "expected": json.dumps(expect),
                             "response": " ".join(resp.split())[:200],
                             "correct": int(ok)})
    out = RESULTS_ROOT / "mechanism" / f"knowledge_probe_{tag}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nwrote {out}")

    from collections import defaultdict
    agg = defaultdict(list)
    for r in rows:
        agg[r["kind"]].append(r["correct"])
    print(f"\nISOLATED SUB-SKILLS -- {tag}")
    for k in ("K1_spell", "K2_function", "K3_degree", "K4_classify"):
        v = agg.get(k)
        if v:
            print(f"  {k:14s} {100*sum(v)/len(v):5.1f}%   (n={len(v)})")
    print("\nCompare against the chained rungs for the same facts:")
    print("  K4 alone          == d1_target_key")
    print("  K2+K3 chained     == d2_pivot_chord")
    print("  K1+K2+K3 chained  == d3_pivot_pitches")


if __name__ == "__main__":
    main()
