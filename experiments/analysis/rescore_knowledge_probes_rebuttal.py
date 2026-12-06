"""Rebuttal fix (2026-12-05): rescore the already-collected knowledge-probe
and knowledge-framing logs with the corrected NOTE_RE (see knowledge_probe.py),
using only the saved `response` text -- no model calls, no GPU.

Reviewer 7111-M3 flagged that low open-model K1/K2 scores might be a probe-
scorer artifact rather than genuine ignorance, after noticing Gemini 3.6 Flash
scores 23% on the d3 knowledge probe but 82% on the d3 ladder rung that needs
the same fact. The bug: NOTE_RE required a non-word boundary after the note
letter, so "A7" (a correct answer) never matched as containing note "A".

  python analysis/rescore_knowledge_probes_rebuttal.py
"""
import csv
import glob
import json
import sys
from collections import defaultdict
from pathlib import Path

GPU = Path(__file__).resolve().parent.parent / "gpu"
sys.path.insert(0, str(GPU))
from knowledge_probe import notes_in, enharm, quality_of  # noqa: E402

MECH = Path(__file__).resolve().parent.parent / "results" / "mechanism"


def rescore_probe_row(row):
    kind = row["kind"]
    expect = json.loads(row["expected"])
    resp = row["response"]
    if not resp:
        return False
    if kind == "K1_spell":
        ns = notes_in(resp)
        root_ok = bool(ns) and bool(enharm(ns[0]) & enharm(expect["root"]))
        sev_ok = ("7" in resp) or ("seventh" in resp.lower())
        return root_ok and sev_ok
    if kind == "K2_function":
        ns = notes_in(resp)
        return any(enharm(n) & enharm(expect["root"]) for n in ns)
    return quality_of(resp) == expect["quality"]


def rescore_framing_row(row):
    framing = row["framing"]
    target_root = row["expected"]
    resp = row["response"]
    if not resp:
        return False
    if framing == "mcq":
        return row["correct"] == "1" or row["correct"] == 1  # mcq unaffected by NOTE_RE
    ns = notes_in(resp)
    if framing == "cot":
        ns = ns[::-1][:3]
    return any(enharm(n) & enharm(target_root) for n in ns)


def summarize(path_glob, kind_field, kinds, rescorer, label):
    print(f"\n{'=' * 72}\n{label}\n{'=' * 72}")
    print(f"{'tag':22} {kind_field:12} {'old%':>7} {'new%':>7} {'n':>5}  flips")
    overall_flips = 0
    for f in sorted(glob.glob(path_glob)):
        tag = Path(f).stem.split("_", 2)[-1]
        rows = list(csv.DictReader(open(f)))
        by_kind = defaultdict(list)
        for r in rows:
            by_kind[r[kind_field]].append(r)
        for k in kinds:
            rs = by_kind.get(k)
            if not rs:
                continue
            old = [int(r["correct"]) for r in rs]
            new = [int(rescorer(r)) for r in rs]
            flips = sum(1 for o, n in zip(old, new) if o != n)
            overall_flips += flips
            old_pct = 100 * sum(old) / len(old)
            new_pct = 100 * sum(new) / len(new)
            marker = "  <-- changed" if flips else ""
            print(f"{tag:22} {k:12} {old_pct:6.1f}% {new_pct:6.1f}% {len(rs):5d}  {flips:4d}{marker}")
    print(f"\ntotal rows flipped: {overall_flips}")
    return overall_flips


if __name__ == "__main__":
    f1 = summarize(str(MECH / "knowledge_probe_*.csv"), "kind",
                    ("K1_spell", "K2_function", "K3_degree", "K4_classify"),
                    rescore_probe_row, "KNOWLEDGE PROBE (K1-K4) -- before vs after NOTE_RE fix")
    f2 = summarize(str(MECH / "knowledge_framing_*.csv"), "framing",
                    ("cold", "mcq", "cued", "cot"),
                    rescore_framing_row, "KNOWLEDGE FRAMING (cold/mcq/cued/cot) -- before vs after NOTE_RE fix")
    print(f"\n\nGRAND TOTAL rows flipped across both probes: {f1 + f2}")
