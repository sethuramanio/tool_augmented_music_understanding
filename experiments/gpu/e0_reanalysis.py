"""E0 reanalysis -- no model calls, no GPU, no API key. Pure re-reading of the
result files already under results/format_sweep/.

Addresses the E0 block of the 2026-09-15 review notes:

  E0.1  Re-bootstrap every CI with the BASE COMPOSITION as the cluster unit.
        item_id is <prefix>_scaled_v<N>_t<T>: v<N> is the base composition and
        t<T> is a transposition of that same composition. All transpositions of
        one composition therefore form a single cluster, and the effective n is
        the number of base compositions (6 per phenomenon), not the number of
        rows (up to 60). Resampling rows independently overstates precision.

  E0.2  Mark chance. Each item is a 2AFC pair (version a vs version b), so a
        single response is correct at chance 50%, and a PAIR (both a and b
        right) is correct at chance 25%. Cells at or below chance are flagged;
        a cell significantly BELOW chance is not "at floor", it is
        anti-correlated with truth and means something different.

  E0.5  Never pool F2..F6 into one "measurement" number -- every cell is
        reported per-format, since the F2-vs-F4 dissociation is itself evidence.

Writes results/reanalysis/:
  e0_cells.csv          one row per (tag, phenom, format, audio) with both
                        response-level and pair-level accuracy, cluster
                        bootstrap CI, naive (row) bootstrap CI, and chance flags
  e0_below_chance.csv   just the cells at or below chance, worst first

Usage:
  python gpu/e0_reanalysis.py
  python gpu/e0_reanalysis.py --boot 20000 --seed 17
"""
import argparse
import csv
import glob
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

GPU = Path(__file__).resolve().parent
EXP = GPU.parent
sys.path.insert(0, str(GPU))
sys.path.insert(0, str(EXP))
from musicprobe.config import RESULTS_ROOT  # noqa: E402
from score_format_sweep import is_correct, FORMATS  # noqa: E402

# item_id looks like "struct_scaled_v0_t+0" / "mod_scaled_v3_t-6".
# The base composition is everything up to and including v<N>; the transposition
# suffix is what we deliberately collapse over.
_ITEM_RE = re.compile(r"^(?P<base>.*_v\d+)_t(?P<transpose>[+-]\d+)$")

CHANCE_RESPONSE = 0.50  # one 2AFC response
CHANCE_PAIR = 0.25      # both halves of a pair, independent


def base_composition(item_id: str) -> str:
    """Cluster key: all transpositions of one composition share this."""
    m = _ITEM_RE.match(item_id)
    return m.group("base") if m else item_id


def load_rows():
    """One row per scored generation."""
    rows = []
    for f in sorted(glob.glob(str(RESULTS_ROOT / "format_sweep" / "*.json"))):
        d = json.load(open(f))
        phenom, tag = d["phenom"], d["tag"]
        item_id = d["item"]["item_id"]
        for r in d["results"]:
            fmt, version = r["format"], r["version"]
            rows.append({
                "tag": tag, "phenom": phenom, "item_id": item_id,
                "cluster": base_composition(item_id),
                "format": fmt, "version": version,
                "audio": bool(r["with_audio"]),
                "correct": bool(is_correct(phenom, version, r.get("raw_response", ""))),
                "raw_response": r.get("raw_response", ""),
                "prompt": r.get("prompt", ""),
            })
    return rows


def _acc(flags):
    return sum(flags) / len(flags) if flags else float("nan")


def bootstrap_ci(units, stat, n_boot, rng, alpha=0.05):
    """Percentile CI resampling whole UNITS with replacement. `units` is a list
    of lists: each inner list is the correctness flags contributed by one unit
    (one cluster for the clustered CI, one row for the naive CI)."""
    if not units:
        return (float("nan"), float("nan"))
    n = len(units)
    draws = []
    for _ in range(n_boot):
        flat = []
        for _ in range(n):
            flat.extend(units[rng.randrange(n)])
        if flat:
            draws.append(stat(flat))
    if not draws:
        return (float("nan"), float("nan"))
    draws.sort()
    lo = draws[int((alpha / 2) * len(draws))]
    hi = draws[min(len(draws) - 1, int((1 - alpha / 2) * len(draws)))]
    return (lo, hi)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=20260915)
    a = ap.parse_args()
    rng = random.Random(a.seed)

    rows = load_rows()
    print(f"loaded {len(rows)} scored generations "
          f"across {len({r['tag'] for r in rows})} model tags", flush=True)

    # (tag, phenom, format, audio) -> cluster -> item_id -> {version: correct}
    cells = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
    for r in rows:
        cells[(r["tag"], r["phenom"], r["format"], r["audio"])][r["cluster"]][r["item_id"]][r["version"]] = r["correct"]

    out_dir = RESULTS_ROOT / "reanalysis"
    out_dir.mkdir(parents=True, exist_ok=True)

    recs = []
    for (tag, phenom, fmt, audio), by_cluster in sorted(cells.items()):
        # response level: every generation is its own observation
        resp_by_cluster = [[c for item in items.values() for c in item.values()]
                           for items in by_cluster.values()]
        resp_flat = [c for u in resp_by_cluster for c in u]

        # pair level: an item counts correct only if BOTH versions are right.
        # Items missing one half are excluded rather than counted as wrong.
        pair_by_cluster = []
        for items in by_cluster.values():
            u = [all(v.values()) for v in items.values() if len(v) == 2]
            if u:
                pair_by_cluster.append(u)
        pair_flat = [c for u in pair_by_cluster for c in u]

        # Between-composition variance. If this is 0 every base composition
        # behaved identically, and a percentile cluster bootstrap collapses to a
        # zero-width interval -- that is a degeneracy of the method at 6
        # clusters, NOT evidence of precision. Flagged so it is never read as a
        # tight CI.
        cluster_accs = [_acc(u) for u in resp_by_cluster if u]
        if len(cluster_accs) > 1:
            mu = sum(cluster_accs) / len(cluster_accs)
            between_var = sum((x - mu) ** 2 for x in cluster_accs) / (len(cluster_accs) - 1)
        else:
            between_var = float("nan")

        resp_lo, resp_hi = bootstrap_ci(resp_by_cluster, _acc, a.boot, rng)
        # naive CI: each ROW is its own resampling unit -- the (wrong) default
        naive_lo, naive_hi = bootstrap_ci([[c] for c in resp_flat], _acc, a.boot, rng)
        pair_lo, pair_hi = bootstrap_ci(pair_by_cluster, _acc, a.boot, rng)

        # Constant-responder detector, phenomenon-agnostic. Within a 2AFC pair
        # the two versions have OPPOSITE ground truths, so a model emitting one
        # fixed answer scores exactly one of the two correct -- every time. If
        # this fraction is 1.0 the cell's 50% response-level accuracy reflects a
        # constant answer, not partial competence, and pair-level accuracy is 0.
        split = [v for items in by_cluster.values() for v in items.values() if len(v) == 2]
        exactly_one = sum(1 for v in split if sum(v.values()) == 1)
        frac_one = exactly_one / len(split) if split else float("nan")

        recs.append({
            "tag": tag, "phenom": phenom, "format": fmt,
            "audio": int(audio),
            "n_clusters": len(by_cluster),
            "n_responses": len(resp_flat),
            "n_pairs": len(pair_flat),
            "resp_acc": round(_acc(resp_flat), 4) if resp_flat else "",
            "resp_ci_lo_clustered": round(resp_lo, 4),
            "resp_ci_hi_clustered": round(resp_hi, 4),
            "resp_ci_lo_naive": round(naive_lo, 4),
            "resp_ci_hi_naive": round(naive_hi, 4),
            "ci_width_clustered": round(resp_hi - resp_lo, 4),
            "ci_width_naive": round(naive_hi - naive_lo, 4),
            "between_composition_var": (round(between_var, 6)
                                        if between_var == between_var else ""),
            "degenerate_cluster_ci": int(between_var == 0) if between_var == between_var else "",
            "pair_acc": round(_acc(pair_flat), 4) if pair_flat else "",
            "pair_ci_lo_clustered": round(pair_lo, 4),
            "pair_ci_hi_clustered": round(pair_hi, 4),
            "frac_pairs_exactly_one_correct": (round(frac_one, 4)
                                               if frac_one == frac_one else ""),
            "constant_responder": (int(frac_one == 1.0) if frac_one == frac_one else ""),
            "chance_resp": CHANCE_RESPONSE,
            "chance_pair": CHANCE_PAIR,
            # "below chance" = the whole clustered CI sits under chance
            "resp_below_chance": int(resp_hi < CHANCE_RESPONSE) if resp_flat else "",
            "pair_below_chance": int(pair_hi < CHANCE_PAIR) if pair_flat else "",
        })

    cells_path = out_dir / "e0_cells.csv"
    with open(cells_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(recs[0].keys()))
        w.writeheader()
        w.writerows(recs)

    below = [r for r in recs if r["resp_below_chance"] == 1 or r["pair_below_chance"] == 1]
    below.sort(key=lambda r: (r["resp_acc"] if r["resp_acc"] != "" else 1))
    below_path = out_dir / "e0_below_chance.csv"
    with open(below_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(recs[0].keys()))
        w.writeheader()
        w.writerows(below)

    print(f"\nwrote {cells_path}  ({len(recs)} cells)")
    print(f"wrote {below_path}  ({len(below)} cells with CI entirely below chance)")

    # ---- E0.1: how much did clustering widen the intervals? ----
    # Only cells where the cluster bootstrap is non-degenerate are comparable;
    # degenerate ones are counted separately rather than averaged in (averaging
    # them in drags the mean below 1.0 and hides the real widening).
    usable = [r for r in recs
              if r["ci_width_naive"] > 0 and r["degenerate_cluster_ci"] == 0]
    degen = [r for r in recs if r["degenerate_cluster_ci"] == 1]
    if usable:
        ratios = sorted(r["ci_width_clustered"] / r["ci_width_naive"] for r in usable)
        med = ratios[len(ratios) // 2]
        print(f"\nE0.1  clustering by base composition widens the CI by "
              f"{med:.2f}x (median over {len(usable)} non-degenerate cells; "
              f"range {ratios[0]:.2f}-{ratios[-1]:.2f}x)")
    print(f"      effective n is the number of BASE COMPOSITIONS (6 per phenomenon), "
          f"not the row count (up to 60).")
    print(f"      {len(degen)} cells have zero between-composition variance -- their "
          f"cluster CI collapses to zero width.\n      That is a degeneracy of the "
          f"bootstrap at 6 clusters, NOT precision; report them as 'all 6 "
          f"compositions identical'.")

    # ---- E0.2: below chance, separating the by-design control ----
    # F1x hands the model the WRONG conclusion, so ~0% is the intended outcome
    # (it means copying, not anti-correlation with truth). Reporting it beside
    # substantive formats would bury the one cell that actually matters.
    subst = [r for r in below if r["format"] != "F1x_wrong_conclusion"]
    ctrl = [r for r in below if r["format"] == "F1x_wrong_conclusion"]
    print(f"\nE0.2  chance is {CHANCE_RESPONSE:.0%} per response, {CHANCE_PAIR:.0%} per pair.")
    print(f"      SUBSTANTIVE formats whose clustered CI lies entirely below chance "
          f"({len(subst)}) -- these are\n      anti-correlated with truth, NOT at floor:")
    if not subst:
        print("        none")
    for r in subst:
        print(f"        {r['tag']:20s} {r['phenom']:11s} {r['format']:22s} "
              f"audio={r['audio']}  resp={r['resp_acc']:<7} "
              f"CI=[{r['resp_ci_lo_clustered']:.2f},{r['resp_ci_hi_clustered']:.2f}]")
    print(f"      ({len(ctrl)} further below-chance cells are the F1x copying control, "
          f"where ~0% is by design.)")

    # ---- constant responders: the reason pair-level scoring matters ----
    const = [r for r in recs
             if r["constant_responder"] == 1 and r["format"] != "F1x_wrong_conclusion"]
    print(f"\nCONSTANT RESPONDERS: {len(const)} substantive cells where the model gave one "
          f"fixed answer for\n      every item -- exactly one half of each 2AFC pair "
          f"correct, every pair. These read as 50%\n      at response level and 0% at "
          f"pair level. Reporting them as 50% overstates them badly:")
    by_tag = defaultdict(list)
    for r in const:
        by_tag[r["tag"]].append(f"{r['phenom'][:4]}/{r['format'].split('_')[0]}/a{r['audio']}")
    for tag, lst in sorted(by_tag.items()):
        print(f"        {tag:20s} {len(lst):2d} cells: {' '.join(sorted(lst))}")

    const_pct = 100 * len(const) / max(1, len([r for r in recs
                                               if r["format"] != "F1x_wrong_conclusion"]))
    print(f"      -> {const_pct:.0f}% of substantive cells are constant responders.")


if __name__ == "__main__":
    main()
