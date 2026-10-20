"""Consolidated results + stats for the paper (2026-09-03).

Pulls together every scored number the paper needs, with:
  - bootstrap 95% CIs (10k resamples, item-level)
  - Benjamini-Hochberg FDR correction on the family of "below chance" tests
  - the GuitarSet attribution table

Emits:
  paper/numbers.json   -- machine-readable, every cell + CI
  paper/NUMBERS.md     -- the tables, drop straight into the draft

  python analysis/build_tables.py
"""
import glob
import json
import math
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

random.seed(20260903)
EXP = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EXP / "gpu"))
from score_suite_c_v2 import score_file as battery_score_file  # noqa: E402

TAGS = ["base_model", "music_flamingo", "af3", "gemini25flash", "gemini36flash", "gemini31pro"]

# style/idiom dropped from the battery 2026-09-04: on musician review the
# synthetic block-chord renders did not carry genre identity (the "not-blues"
# version is harmonically still a 12-bar blues), so the A/B contrast reduced
# to "dom7 + slow vs triad + fast" and could not be attributed to idiom
# recognition. See paper/METHOD.md §1, RUNDOWN §5.10.
EXCLUDE_KINDS = {"style"}
LABEL = {"base_model": "Qwen2.5-Omni", "music_flamingo": "Music Flamingo",
         "af3": "Audio Flamingo 3", "gemini25flash": "Gemini 2.5 Flash",
         "gemini36flash": "Gemini 3.6 Flash", "gemini31pro": "Gemini 3.1 Pro"}


def boot_ci(bools, n=10000):
    """95% bootstrap CI on a proportion. Returns (lo, hi) in percent."""
    v = [1 if b else 0 for b in bools]
    if not v:
        return (float("nan"), float("nan"))
    k = len(v)
    means = []
    for _ in range(n):
        s = sum(v[random.randrange(k)] for _ in range(k))
        means.append(s / k)
    means.sort()
    return (100 * means[int(0.025 * n)], 100 * means[int(0.975 * n)])


def _cluster(item_id):
    """`struct_scaled_v3_t-3` -> `struct_scaled_v3` (drop transpose). The 5
    transpositions of one content realisation are not independent."""
    return re.sub(r"_t[+-]?\d+$", "", str(item_id))


def cboot_ci(pairs, n=10000):
    """Cluster bootstrap. pairs = [(cluster_id, 0/1)]. Resample clusters with
    replacement, pool their values, take the mean. -> (lo, hi) in %."""
    if not pairs:
        return (float("nan"), float("nan"))
    by_c = defaultdict(list)
    for c, v in pairs:
        by_c[c].append(1 if v else 0)
    cs = list(by_c)
    means = []
    for _ in range(n):
        pool = []
        for _ in range(len(cs)):
            pool += by_c[cs[random.randrange(len(cs))]]
        means.append(sum(pool) / len(pool))
    means.sort()
    return (100 * means[int(0.025 * n)], 100 * means[int(0.975 * n)])


def binom_p_below(k, n, p0=0.5):
    """One-sided p that the true rate is below p0 given k/n (exact binomial)."""
    if n == 0:
        return float("nan")
    return sum(math.comb(n, i) * p0**i * (1 - p0)**(n - i) for i in range(k + 1))


def bh(pvals):
    """Benjamini-Hochberg: return list of (name, p, q, reject@0.05)."""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    out = []
    qprev = 1.0
    for rank, (name, p) in enumerate(reversed(items), start=1):
        i = m - rank + 1
        q = min(qprev, p * m / i)
        qprev = q
        out.append((name, p, q, q < 0.05))
    return list(reversed(out))


def load_probe_lookup():
    pl = {}
    for f in glob.glob(str(EXP / "results/suite_c/*_base_model.json")):
        try:
            pl[Path(f).name] = json.load(open(f)).get("probe_meta")
        except Exception:
            pass
    return pl


def battery_rows(tag, pl):
    files = []
    for dd in ("results/suite_c", "results/suite_c_gemini"):
        files += glob.glob(str(EXP / dd / f"*_{tag}.json"))
    rows = [r for r in (battery_score_file(f, pl) for f in sorted(files)) if r]
    rows = [r for r in rows if r.get("kind") not in EXCLUDE_KINDS]
    return rows


def guitarset_table():
    p = EXP / "results/guitarset_scored.json"
    if not p.exists():
        return None
    d = json.load(open(p))
    tbl = {}
    for tag, rows in d.items():
        tbl[tag] = {}
        for q in ("key", "chord"):
            qr = [r for r in rows if r["question"] == q]
            if not qr:
                continue
            e = {}
            for cn in ("audio_only", "audio_plus_annot", "annot_only", "audio_plus_wrong_annot"):
                cells = [r[cn] for r in qr if cn in r]
                if not cells:
                    continue
                corr = [c["correct"] for c in cells]
                e[cn] = {"n": len(cells), "correct_pct": round(100 * sum(corr) / len(cells), 1),
                         "ci": [round(x, 1) for x in boot_ci(corr)]}
                fa = [c["followed_annot"] for c in cells if "followed_annot" in c]
                if fa:
                    e[cn]["followed_annot_pct"] = round(100 * sum(fa) / len(fa), 1)
            tbl[tag][q] = e
    return tbl


def main():
    pl = load_probe_lookup()
    numbers = {"battery": {}, "guitarset": guitarset_table(), "bh": {}}
    below_chance_tests = {}

    md = ["# NUMBERS — auto-generated by analysis/build_tables.py",
          "", "_95% CIs: cluster-bootstrap over content realisations for the battery (transpositions of one realisation are not independent); GuitarSet is per-recording so item-level. 10k resamples. Do not hand-edit._", ""]

    md.append("## Battery — 2AFC and probes, per model\n")
    md.append("| model | n | 2AFC | perceive_ok | parse_ok | prior-override | tool-swap |")
    md.append("|---|---|---|---|---|---|---|")
    for tag in TAGS:
        rows = battery_rows(tag, pl)
        if not rows:
            continue
        numbers["battery"][tag] = {"n": len(rows), "by_phenomenon": {}}
        def cell(key):
            pv = [(_cluster(r["item"]), r[key]) for r in rows if r.get(key) is not None]
            if not pv:
                return "--", None
            v = [x for _, x in pv]
            lo, hi = cboot_ci(pv)  # cluster-bootstrap by content realisation
            return f"{100*sum(bool(x) for x in v)//len(v)}% [{lo:.0f}–{hi:.0f}] (n={len(v)})", \
                   {"pct": round(100*sum(bool(x) for x in v)/len(v), 1),
                    "ci": [round(lo,1), round(hi,1)], "n": len(v),
                    "n_clusters": len({c for c, _ in pv})}
        cells = {}
        for k in ("twoAFC", "perceived_ok", "parsed_ok", "prior_override", "tool_swap_semantic"):
            s, obj = cell(k)
            cells[k] = s
            if obj:
                numbers["battery"][tag][k] = obj
        md.append(f"| {LABEL[tag]} | {len(rows)} | {cells['twoAFC']} | {cells['perceived_ok']} "
                  f"| {cells['parsed_ok']} | {cells['prior_override']} | {cells['tool_swap_semantic']} |")

        # per-phenomenon 2AFC + the below-chance family
        bk = defaultdict(list)
        for r in rows:
            bk[r["kind"]].append(r)
        for kind, rs in bk.items():
            pv = [(_cluster(r["item"]), r["twoAFC"]) for r in rs if r.get("twoAFC") is not None]
            v = [x for _, x in pv]
            if not v:
                continue
            k, n = sum(v), len(v)
            lo, hi = cboot_ci(pv)
            numbers["battery"][tag]["by_phenomenon"][kind] = {
                "twoAFC_pct": round(100*k/n, 1), "ci": [round(lo,1), round(hi,1)], "n": n}
            below_chance_tests[f"{tag}:{kind}"] = binom_p_below(k, n, 0.5)

    # BH correction over the below-chance family
    md.append("\n## Below-chance 2AFC — Benjamini-Hochberg FDR (family = model×phenomenon)\n")
    md.append("| model:phenomenon | p (one-sided binom, H1: <50%) | q (BH) | reject@0.05 |")
    md.append("|---|---|---|---|")
    for name, p, q, rej in bh(below_chance_tests):
        numbers["bh"][name] = {"p": p, "q": q, "reject": rej}
        md.append(f"| {name} | {p:.4f} | {q:.4f} | {'**yes**' if rej else 'no'} |")

    # GuitarSet
    gt = numbers["guitarset"]
    if gt:
        md.append("\n## GuitarSet (real audio) — key ID\n")
        md.append("| model | audio only | +correct annot | annot only | +wrong annot (correct) | +wrong annot (followed the label) |")
        md.append("|---|---|---|---|---|---|")
        for tag, e in gt.items():
            k = e.get("key")
            if not k:
                continue
            def g(cn, f="correct_pct"):
                c = k.get(cn, {})
                if f not in c:
                    return "--"
                ci = c.get("ci")
                return f"{c[f]}%" + (f" [{ci[0]:.0f}–{ci[1]:.0f}]" if ci and f == 'correct_pct' else "")
            md.append(f"| {LABEL.get(tag, tag)} | {g('audio_only')} | {g('audio_plus_annot')} "
                      f"| {g('annot_only')} | {g('audio_plus_wrong_annot')} "
                      f"| {g('audio_plus_wrong_annot','followed_annot_pct')} |")
        md.append("\n## GuitarSet — chord at timestamp\n")
        md.append("| model | audio only | +correct annot | annot only | +wrong annot |")
        md.append("|---|---|---|---|---|")
        for tag, e in gt.items():
            c = e.get("chord")
            if not c:
                continue
            g = lambda cn: f"{c[cn]['correct_pct']}%" if cn in c else "--"
            md.append(f"| {LABEL.get(tag, tag)} | {g('audio_only')} | {g('audio_plus_annot')} "
                      f"| {g('annot_only')} | {g('audio_plus_wrong_annot')} |")

    out_json = EXP / "paper/numbers.json"
    out_md = EXP / "paper/NUMBERS.md"
    out_json.parent.mkdir(exist_ok=True)
    json.dump(numbers, open(out_json, "w"), indent=1)
    open(out_md, "w").write("\n".join(md) + "\n")
    print("\n".join(md))
    print(f"\nwrote {out_json}\nwrote {out_md}")


if __name__ == "__main__":
    main()
