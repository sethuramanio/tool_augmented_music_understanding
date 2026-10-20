"""Format-sweep analysis -- the decision-gate numbers.

Reads results/format_sweep/*.json directly (re-scores with
score_format_sweep.is_correct), then per model x {audio, noaudio}:
  - per format: 2AFC paired accuracy + **cluster-bootstrap** 95% CI
    (cluster = content realisation `phenom:vN`; transpositions of one
    realisation are NOT independent, so item-level bootstrap overstates
    precision -- rewritten 2026-09-09 after reviewer flag)
  - the load-bearing contrast: INTERPRETED (F1 stated conclusion, F3
    prose conclusion) vs RAW (F2 lone number, F4 bundled report, F5
    +distractors, F6 JSON). F2 patterns with F4-F6, not F1 -> the axis
    is "verdict handed over" vs "measurement the model must convert to a
    verdict", not field-count / burial.
  - one-sided cluster-bootstrap p for interpreted-raw > 0, per model,
    then Benjamini-Hochberg across models.

  python analysis/format_sweep_analysis.py    -> paper/format_sweep.json + tables
"""
import glob
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

random.seed(20260909)
EXP = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EXP / "gpu"))
from score_format_sweep import is_correct, FORMATS  # noqa: E402

LABEL = {"base_model": "Qwen2.5-Omni", "music_flamingo": "Music Flamingo",
         "af3": "Audio Flamingo 3", "gemini25flash": "Gemini 2.5 Flash",
         "gemini36flash": "Gemini 3.6 Flash", "gemini31propreview": "Gemini 3.1 Pro"}
FORD = {f: i + 1 for i, f in enumerate(FORMATS)}
INTERPRETED = {"F1_verbatim_answer", "F3_prose"}
RAW = {"F2_atomic_measure", "F4_multifact_report", "F5_multifact_distr", "F6_json"}


def cluster_of(row_key):
    """`phenom:struct_scaled_v3_t-3` -> `phenom:struct_scaled_v3` (drop transpose)."""
    return re.sub(r"_t[+-]?\d+$", "", row_key)


def cboot(rows, stat, n=10000):
    """Cluster bootstrap. rows = [(cluster, value)]. Resample clusters with
    replacement, pool their rows, apply stat. Returns (lo, hi, p_gt0) where
    p_gt0 = one-sided bootstrap p that the true stat is <= 0."""
    if not rows:
        return (float("nan"), float("nan"), float("nan"))
    by_c = defaultdict(list)
    for c, v in rows:
        by_c[c].append(v)
    clusters = list(by_c)
    obs = []
    for _ in range(n):
        pool = []
        for _ in range(len(clusters)):
            pool += by_c[clusters[random.randrange(len(clusters))]]
        obs.append(stat(pool))
    obs.sort()
    lo, hi = obs[int(0.025 * n)], obs[int(0.975 * n)]
    p = sum(1 for x in obs if x <= 0) / n
    return (lo, hi, p)


def mean(v):
    return sum(v) / len(v) if v else 0.0


def delta_stat(pool):
    """pool = [('i'|'r', 0/1)] -> mean(interpreted) - mean(raw)."""
    i = [x for t, x in pool if t == "i"]
    r = [x for t, x in pool if t == "r"]
    return mean(i) - mean(r)


def spearman(xs, ys):
    def rank(a):
        order = sorted(range(len(a)), key=lambda i: a[i])
        r = [0.0] * len(a)
        i = 0
        while i < len(a):
            j = i
            while j + 1 < len(a) and a[order[j + 1]] == a[order[i]]:
                j += 1
            for k in range(i, j + 1):
                r[order[k]] = (i + j) / 2 + 1
            i = j + 1
        return r
    rx, ry = rank(xs), rank(ys)
    n = len(xs)
    mx, my = sum(rx) / n, sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5
    return num / den if den else 0.0


def bh(pvals):
    """Benjamini-Hochberg. {name: p} -> {name: q}."""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    q = {}
    prev = 1.0
    for rank, (name, p) in enumerate(reversed(items), start=1):
        i = m - rank + 1
        prev = min(prev, p * m / i)
        q[name] = prev
    return q


# structure + modulation are the two phenomena where BOTH verdict formats
# (F1, F3) work cleanly. cadence's F3 prose is unreliable and scale had a
# hard-coded-"C" question bug (n=23) -> they confound the interpreted group.
# PRIMARY analysis = clean phenomena; pooled-4 reported as "survives even
# with the confounded phenomena included".
CLEAN = {"structure", "modulation"}


def load(phenom_filter=None):
    """-> {tag: {(format, audio): [ (cluster, 2AFC_bool) ]}}"""
    out = defaultdict(lambda: defaultdict(list))
    for f in glob.glob(str(EXP / "results/format_sweep/*.json")):
        d = json.load(open(f))
        ph, iid = d["phenom"], d["item"]["item_id"]
        if phenom_filter and ph not in phenom_filter:
            continue
        key = f"{ph}:{iid}"
        clus = cluster_of(key)
        cells = defaultdict(dict)
        for r in d["results"]:
            cells[(r["format"], "audio" if r["with_audio"] else "noaudio")][r["version"]] = \
                is_correct(ph, r["version"], r["raw_response"])
        for k, ab in cells.items():
            if "a" in ab and "b" in ab:
                out[d["tag"]][k].append((clus, ab["a"] and ab["b"]))
    return out


def run_cut(data, label):
    """print + return the interpreted-raw delta table for one phenomenon cut."""
    rows = {}
    print(f"\n{'#'*70}\n#  CUT: {label}\n{'#'*70}")
    for tag, cells in sorted(data.items()):
        name = LABEL.get(tag, tag)
        for audio in ("noaudio", "audio"):
            ip = [(c, int(b)) for f in INTERPRETED for c, b in cells.get((f, audio), [])]
            rp = [(c, int(b)) for f in RAW for c, b in cells.get((f, audio), [])]
            if not ip or not rp:
                continue
            combined = [(c, ("i", v)) for c, v in ip] + [(c, ("r", v)) for c, v in rp]
            d_obs = mean([v for _, v in ip]) - mean([v for _, v in rp])
            lo, hi, p = cboot(combined, delta_stat)
            nclus = len({c for c, _ in combined})
            print(f"  {name:20} {audio:8}  interp={100*mean([v for _,v in ip]):3.0f}%  "
                  f"raw={100*mean([v for _,v in rp]):3.0f}%  Δ={100*d_obs:+.0f}pp "
                  f"[{100*lo:+.0f},{100*hi:+.0f}]  p={p:.4f}  (n_clusters={nclus})")
            rows[(tag, audio)] = {"interpreted_pct": round(100 * mean([v for _, v in ip]), 1),
                                  "raw_pct": round(100 * mean([v for _, v in rp]), 1),
                                  "delta_pp": round(100 * d_obs, 1),
                                  "ci": [round(100 * lo, 1), round(100 * hi, 1)],
                                  "p_one_sided": round(p, 5), "n_clusters": nclus}
    return rows


def main():
    clean_rows = run_cut(load(phenom_filter=CLEAN), "structure + modulation (PRIMARY)")

    data = load()
    report = {"_clean_cut": {f"{t}__{a}": v for (t, a), v in clean_rows.items()}}
    delta_p = {}   # {tag: one-sided p for interpreted-raw > 0, noaudio}
    print(f"\n{'#'*70}\n#  CUT: all 4 phenomena pooled (SECONDARY — includes confounded cadence/scale)\n{'#'*70}")
    for tag, cells in sorted(data.items()):
        name = LABEL.get(tag, tag)
        print(f"\n{'='*70}\n### {name}\n{'='*70}")
        pf = {}
        for audio in ("noaudio", "audio"):
            present = [(f, cells[(f, audio)]) for f in FORMATS if (f, audio) in cells]
            if not present:
                continue
            n_clusters = len({c for _, rows in present for c, _ in rows})
            print(f"  -- {audio} --   ({n_clusters} content clusters)")
            xs, ys = [], []
            for fmt, rows in present:
                vals = [(c, int(b)) for c, b in rows]
                acc = mean([v for _, v in vals])
                lo, hi, _ = cboot(vals, mean)
                pf[f"{fmt}__{audio}"] = {"twoAFC": round(100 * acc, 1),
                                        "ci": [round(100 * lo, 1), round(100 * hi, 1)],
                                        "n": len(vals), "n_clusters": n_clusters}
                print(f"     {fmt:22} {100*acc:5.1f}%  [{100*lo:.0f}-{100*hi:.0f}]  n={len(vals)}")
                for c, b in rows:
                    xs.append(FORD[fmt]); ys.append(int(b))
            rho = spearman(xs, ys)
            print(f"     Spearman rho(format ordinal, 2AFC) = {rho:+.2f}")
            pf[f"spearman__{audio}"] = {"rho": round(rho, 3)}

            # INTERPRETED (F1,F3) vs RAW (F2,F4-6) -- the load-bearing contrast
            ipool = [(c, int(b)) for f in INTERPRETED for c, b in cells.get((f, audio), [])]
            rpool = [(c, int(b)) for f in RAW for c, b in cells.get((f, audio), [])]
            if ipool and rpool:
                combined = [(c, ("i", v)) for c, v in ipool] + [(c, ("r", v)) for c, v in rpool]
                d_obs = mean([v for _, v in ipool]) - mean([v for _, v in rpool])
                lo, hi, p = cboot(combined, lambda pool: delta_stat(pool))
                q_i = mean([v for _, v in ipool]); q_r = mean([v for _, v in rpool])
                print(f"     interpreted(F1,F3)={100*q_i:.0f}%  raw(F2,F4-6)={100*q_r:.0f}%  "
                      f"Δ={100*d_obs:+.1f}pp  [{100*lo:+.0f},{100*hi:+.0f}]  p(Δ≤0)={p:.4f}")
                pf[f"interpreted_minus_raw__{audio}"] = {
                    "interpreted_pct": round(100 * q_i, 1), "raw_pct": round(100 * q_r, 1),
                    "delta_pp": round(100 * d_obs, 1),
                    "ci": [round(100 * lo, 1), round(100 * hi, 1)], "p_one_sided": round(p, 5)}
                if audio == "noaudio":
                    delta_p[tag] = p
        report[tag] = pf

    # BH across the noaudio interpreted-raw deltas
    q = bh(delta_p)
    print(f"\n{'='*70}\nGATE — interpreted(F1,F3) vs raw(F2,F4-6), no-audio, "
          f"cluster-bootstrap + BH\n{'='*70}")
    for tag in sorted(delta_p, key=lambda t: delta_p[t]):
        d = report[tag]["interpreted_minus_raw__noaudio"]
        rej = "**yes**" if q[tag] < 0.05 else "no"
        print(f"  {LABEL.get(tag, tag):20} Δ={d['delta_pp']:+.0f}pp "
              f"[{d['ci'][0]:.0f},{d['ci'][1]:.0f}]  p={delta_p[tag]:.4f}  q(BH)={q[tag]:.4f}  reject@.05={rej}")
        report[tag]["interpreted_minus_raw__noaudio"]["q_bh"] = round(q[tag], 5)

    out = EXP / "paper/format_sweep.json"
    json.dump(report, open(out, "w"), indent=1)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
