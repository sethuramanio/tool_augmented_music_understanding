"""Rebuttal fix (2026-12-05), Reviewer 9167's target-mode question.

A7 resolving to D doesn't by itself fix the target's MODE (A7 could resolve
to D major or D minor) -- ground truth comes from the generated score, which
reaches the target as IV/V/ii/iii/vi of the home key (diatonic, mode is
forced) or as bVII (non-diatonic, the "rule" is genuinely ambiguous). This
checks how much the d2 (pivot-chord) ladder rung depends on the 21 bVII
item-versions by comparing accuracy with vs. without them.

  python analysis/modulation_bVII_subset.py
"""
import glob
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

EXP = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EXP / "gpu"))
from score_format_sweep import is_correct  # noqa: E402

FMT = "d2_pivot_chord"


def relationship_of(item, version):
    m = re.search(r"relationship=(\S+)", item[f"tool_report_{version}"])
    return m.group(1)


def main():
    # item_id -> item (for relationship lookup)
    items = {}
    for f in glob.glob(str(EXP / "results/suite_gen/modulation_depth_*.json")):
        d = json.load(open(f))["item"]
        items[d["item_id"]] = d

    bvii_items = {iid for iid, it in items.items()
                  if relationship_of(it, "a") == "bVII" or relationship_of(it, "b") == "bVII"}
    print(f"items with a bVII side: {len(bvii_items)} / {len(items)}")

    for f in sorted(glob.glob(str(EXP / "results/format_sweep/modulation_depth_*.json"))):
        pass

    tag_cells = defaultdict(lambda: defaultdict(dict))  # tag -> iid -> {a,b}
    for f in glob.glob(str(EXP / "results/format_sweep/modulation_depth_*.json")):
        d = json.load(open(f))
        tag, iid = d["tag"], d["item"]["item_id"]
        for r in d["results"]:
            if r["format"] == FMT and not r["with_audio"]:
                tag_cells[tag][iid][r["version"]] = is_correct("modulation_depth", r["version"], r["raw_response"])

    print(f"\n{'tag':20} {'all-72 d2':>12} {'excl-bVII':>12} {'n_excl':>8} {'diff':>6}")
    for tag in sorted(tag_cells):
        all_ok = all_n = 0
        ex_ok = ex_n = 0
        for iid, ab in tag_cells[tag].items():
            if "a" not in ab or "b" not in ab:
                continue
            ok = ab["a"] and ab["b"]
            all_ok += ok
            all_n += 1
            if iid not in bvii_items:
                ex_ok += ok
                ex_n += 1
        all_pct = 100 * all_ok / all_n if all_n else float("nan")
        ex_pct = 100 * ex_ok / ex_n if ex_n else float("nan")
        print(f"{tag:20} {all_pct:10.1f}% {ex_pct:10.1f}% {ex_n:8d} {ex_pct - all_pct:+5.1f}pp")


if __name__ == "__main__":
    main()
