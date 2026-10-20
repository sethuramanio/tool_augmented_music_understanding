"""E0.3 -- build the stratified hand-scoring sample for scorer agreement.

The reviewer asks for Cohen's kappa between the rule-based scorer and a human,
overall AND split by verdict formats (F1/F1x/F3) vs measurement formats
(F2/F4/F5/F6). The point is to show the format gap is not manufactured by the
scorer, so the sample must be balanced ACROSS formats -- a uniform random draw
would over-sample whatever format has the most rows and could hide a
format-specific scoring failure, which is exactly the failure mode in question.

This script only emits the sheet. It deliberately does NOT fill in
`human_label`: that column has to be completed by a person, blind to
`auto_label`, or the kappa is meaningless. Scoring it with another model would
measure model-model agreement, not scorer validity.

  python gpu/e0_kappa_sample.py --n 120 --seed 11
  # ... a human fills in human_label ('correct' / 'incorrect') ...
  python gpu/e0_kappa_sample.py --score results/reanalysis/e0_kappa_sample.csv

Writes results/reanalysis/e0_kappa_sample.csv
"""
import argparse
import csv
import random
import sys
from collections import defaultdict
from pathlib import Path

GPU = Path(__file__).resolve().parent
EXP = GPU.parent
sys.path.insert(0, str(GPU))
sys.path.insert(0, str(EXP))
from musicprobe.config import RESULTS_ROOT  # noqa: E402
from e0_reanalysis import load_rows  # noqa: E402

VERDICT_FORMATS = {"F1_verbatim_answer", "F1x_wrong_conclusion", "F3_prose"}


def fmt_family(fmt):
    return "verdict" if fmt in VERDICT_FORMATS else "measurement"


def build(n, seed):
    rng = random.Random(seed)
    rows = [r for r in load_rows() if r["raw_response"].strip()]
    by_fmt = defaultdict(list)
    for r in rows:
        by_fmt[r["format"]].append(r)

    # equal quota per format, so no format can dominate the kappa
    per = max(1, n // len(by_fmt))
    sample = []
    for fmt, rs in sorted(by_fmt.items()):
        rng.shuffle(rs)
        sample.extend(rs[:per])
    rng.shuffle(sample)

    out = RESULTS_ROOT / "reanalysis" / "e0_kappa_sample.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["row_id", "tag", "phenom", "item_id", "version", "format",
                    "fmt_family", "audio", "ground_truth_side",
                    "response", "auto_label", "human_label"])
        for i, r in enumerate(sample):
            w.writerow([
                i, r["tag"], r["phenom"], r["item_id"], r["version"], r["format"],
                fmt_family(r["format"]), int(r["audio"]),
                # which side of the 2AFC this item's truth is on, so the rater
                # can judge without digging up the stimulus
                r["version"],
                " ".join(r["raw_response"].split()),
                "correct" if r["correct"] else "incorrect",
                "",  # human_label -- fill in by hand, blind to auto_label
            ])
    print(f"wrote {out}  ({len(sample)} rows, {per} per format across "
          f"{len(by_fmt)} formats)")
    print("Fill in `human_label` by hand (correct/incorrect), blind to "
          "`auto_label`, then re-run with --score.")
    return out


def kappa(pairs):
    """Cohen's kappa for two binary raters."""
    n = len(pairs)
    if not n:
        return float("nan")
    po = sum(1 for a, b in pairs if a == b) / n
    pa1 = sum(1 for a, _ in pairs if a == "correct") / n
    pb1 = sum(1 for _, b in pairs if b == "correct") / n
    pe = pa1 * pb1 + (1 - pa1) * (1 - pb1)
    return (po - pe) / (1 - pe) if pe != 1 else float("nan")


def score(path):
    rows = list(csv.DictReader(open(path)))
    done = [r for r in rows if r["human_label"].strip()]
    if not done:
        print(f"no `human_label` values filled in yet in {path} -- nothing to score.")
        return
    print(f"{len(done)}/{len(rows)} rows hand-scored")
    allp = [(r["auto_label"], r["human_label"].strip()) for r in done]
    print(f"  overall      kappa={kappa(allp):.3f}  n={len(allp)}")
    for fam in ("verdict", "measurement"):
        p = [(r["auto_label"], r["human_label"].strip())
             for r in done if r["fmt_family"] == fam]
        if p:
            agree = sum(1 for a, b in p if a == b) / len(p)
            print(f"  {fam:12s} kappa={kappa(p):.3f}  n={len(p)}  raw agreement={agree:.1%}")
    print("\nA materially lower kappa on `measurement` than on `verdict` would mean "
          "the scorer\nitself is part of the format gap. Similar kappas rule that out.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=120)
    ap.add_argument("--seed", type=int, default=20260915)
    ap.add_argument("--score", default=None, help="score a filled-in sheet")
    a = ap.parse_args()
    if a.score:
        score(a.score)
    else:
        build(a.n, a.seed)


if __name__ == "__main__":
    main()
