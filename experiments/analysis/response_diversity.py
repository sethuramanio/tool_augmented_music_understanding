"""Response-diversity statistic for every evaluation cell (2026-09-21).

WHY THIS EXISTS. In a paired (2AFC) design a model that emits one fixed answer
is correct on exactly one half of every pair, so per-response scoring reports it
as 50% -- indistinguishable from genuine partial competence -- while it has in
fact answered no item correctly. The draft recommends reporting a diversity
statistic alongside accuracy; this computes it, so the recommendation is backed
by a number rather than only asserted.

TWO STATISTICS, both per cell:

  discrimination   fraction of complete pairs where the model gave a DIFFERENT
                   ANSWER to version a than to version b. Measured on the
                   scored answer, not the raw text: the two versions have
                   opposite ground truths, so "same answer to both" is exactly
                   "precisely one of the pair scored correct", while a pair that
                   is both-correct or both-wrong means the model discriminated.
                   Comparing raw strings instead undercounts badly -- a model
                   that rewords the same verdict looks like it discriminated.

  distinct_frac    unique responses / responses. A coarser view -- it can look
                   healthy while discrimination is 0, because a model may vary
                   its wording without varying its answer.

A cell is flagged `constant_responder` when discrimination == 0.

SCOPE NOTE. The headline count is over the ORIGINAL battery's six report
formats on its two phenomena (144 cells, excluding the F1x copying control).
Counting our added ladder rungs inflates it -- it was reported as 34/180 at one
point and drifts as formats are added, which is why it is scoped explicitly
here. The stable figure is 21/144.

  python analysis/response_diversity.py
"""
import csv
import glob
import json
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path.insert(0, str(EXP / "gpu"))
sys.path.insert(0, str(EXP))
from score_format_sweep import is_correct  # noqa: E402

RES = EXP / "results"
SHIPPED = ("F1_verbatim_answer", "F2_atomic_measure", "F3_prose",
           "F4_multifact_report", "F5_multifact_distr", "F6_json")
SHIPPED_PHENOM = ("structure", "modulation")


def norm(t):
    return " ".join((t or "").lower().split())


def main():
    cells = defaultdict(lambda: defaultdict(dict))
    for f in glob.glob(str(RES / "format_sweep" / "*.json")):
        if "__smoke" in f:
            continue
        d = json.load(open(f))
        for r in d["results"]:
            cells[(d["tag"], d["phenom"], r["format"], bool(r["with_audio"]))][
                d["item"]["item_id"]][r["version"]] = (
                    norm(r.get("raw_response", "")),
                    is_correct(d["phenom"], r["version"], r.get("raw_response", "")))

    rows = []
    for (tag, phenom, fmt, audio), items in sorted(cells.items()):
        full = [v for v in items.values() if len(v) == 2]
        if not full:
            continue
        # different ANSWER, not different wording: with opposite ground truths,
        # sum(correct)==1 means the same answer was given to both halves
        diff = sum(1 for v in full if (int(v["a"][1]) + int(v["b"][1])) != 1)
        allr = [x[0] for v in items.values() for x in v.values()]
        pair_acc = 100 * sum(all(x[1] for x in v.values()) for v in full) / len(full)
        resp_acc = 100 * sum(x[1] for v in items.values() for x in v.values()) / len(allr)
        disc = diff / len(full)
        rows.append({
            "tag": tag, "phenom": phenom, "format": fmt, "audio": int(audio),
            "n_pairs": len(full), "n_responses": len(allr),
            "resp_acc": round(resp_acc, 1), "pair_acc": round(pair_acc, 1),
            "discrimination": round(disc, 3),
            "distinct_frac": round(len(set(allr)) / len(allr), 3),
            "constant_responder": int(disc == 0.0),
        })

    out = RES / "reanalysis" / "response_diversity.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {out}  ({len(rows)} cells)")

    shipped = [r for r in rows if r["format"] in SHIPPED
               and r["phenom"] in SHIPPED_PHENOM]
    const = [r for r in shipped if r["constant_responder"]]
    print(f"\nHEADLINE (original battery only: {len(SHIPPED)} formats x "
          f"{len(SHIPPED_PHENOM)} phenomena x 2 audio x models)")
    print(f"  constant responders: {len(const)} / {len(shipped)} cells "
          f"({100*len(const)/len(shipped):.0f}%)")
    by = defaultdict(int)
    for r in const:
        by[r["tag"]] += 1
    for t, n in sorted(by.items(), key=lambda x: -x[1]):
        print(f"    {t:18s} {n}")

    allconst = [r for r in rows if r["constant_responder"]]
    print(f"\n  (across ALL {len(rows)} cells incl. our added rungs: "
          f"{len(allconst)} -- this figure drifts as formats are added and "
          f"should NOT be quoted)")

    mis = [r for r in shipped if r["constant_responder"] and 45 <= r["resp_acc"] <= 55]
    print(f"\n  constant cells whose per-response score sits near 50% "
          f"(the misleading case): {len(mis)} of {len(const)}")


if __name__ == "__main__":
    main()
