"""Rebuttal check (2026-12-05): is the linear probe's 85-96% d2 decodability a
genuine derived signal, or a lexical shortcut in the stimulus set?

The d2_pivot_chord report is `home_key: <H>, pivot_chord_bar9: <P>7`. The true
mode is a deterministic function of the INTERVAL between H and P (the
"relationship": V/IV -> major, ii/iii/vi -> minor, bVII -> ambiguous) -- that's
the actual secondary-dominant rule. A probe over token embeddings mostly sees
token IDENTITIES, not computed intervals between two tokens, UNLESS the
stimulus set happens to have a MARGINAL correlation -- e.g. certain pivot root
letters disproportionately landing on major-reaching items -- which a linear
classifier over one-hot letter identity (no interaction term, so it can't
compute "the difference between home and pivot") could still exploit.

This is pure feature engineering over item metadata -- no model, no GPU.
Three feature sets, run through the IDENTICAL GroupKFold + permutation-null
procedure as the neural probe, for a directly comparable number:

  pivot-only   one-hot(pivot root letter+accidental)       -- marginal shortcut?
  home-only    one-hot(home root letter+accidental)         -- marginal shortcut?
  both-no-interaction   pivot-only concatenated with home-only, same, no cross term
  interval (calibration) the actual (pivot_root - home_root) mod 12 -- this
                         SHOULD hit ~100% (minus bVII noise), since it's
                         reconstructing the real rule; it's the ceiling, not
                         a contaminant check.

If pivot-only / home-only / both-no-interaction stay near the null, the
stimulus set has no marginal lexical shortcut, and the neural probe's 85-96%
is NOT explained by this mechanism -- i.e. the probe really is doing something
beyond "noticing which specific letter was shown."

  python analysis/lexical_shortcut_check.py
"""
import glob
import json
import re
import warnings
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

EXP = Path(__file__).resolve().parent.parent
LETTERS = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
PC = {l: i for i, l in enumerate(LETTERS)}
ENHARM = {"Db": "C#", "Eb": "D#", "Gb": "F#", "Ab": "G#", "Bb": "A#"}


def norm_root(s):
    s = s.strip()
    m = re.match(r"([A-G][#b]?)", s)
    r = m.group(1)
    return ENHARM.get(r, r)


def onehot(roots):
    X = np.zeros((len(roots), 12))
    for i, r in enumerate(roots):
        X[i, PC[r]] = 1
    return X


def main():
    files = sorted(glob.glob(str(EXP / "results/suite_gen/modulation_depth_*.json")))
    seen = {}
    for f in files:
        d = json.load(open(f))["item"]
        seen[d["item_id"]] = d
    items = list(seen.values())
    print(f"{len(items)} unique items", flush=True)

    pivot_root, home_root, y, groups, relationship = [], [], [], [], []
    for it in items:
        for version in ("a", "b"):
            tr = it[f"tool_report_{version}"]

            def f(k):
                m = re.search(rf"{k}=([^|]+)", tr)
                return m.group(1).strip()
            pivot = f("pivot_bar9")
            home = f("home_key")
            target = f("target_key")
            rel = f("relationship")
            pivot_root.append(norm_root(pivot))
            home_root.append(norm_root(home))
            relationship.append(rel)
            y.append(0 if target.split()[-1] == "major" else 1)
            groups.append(it["item_id"])

    y = np.array(y)
    groups = np.array(groups)
    n_groups = len(set(groups))
    print(f"n={len(y)} examples, {n_groups} item groups, "
          f"class balance: {sum(y==0)} major / {sum(y==1)} minor", flush=True)
    print(f"relationship counts: "
          f"{ {r: relationship.count(r) for r in set(relationship)} }", flush=True)

    X_pivot = onehot(pivot_root)
    X_home = onehot(home_root)
    X_both = np.concatenate([X_pivot, X_home], axis=1)
    interval = np.array([(PC[p] - PC[h]) % 12 for p, h in zip(pivot_root, home_root)])
    X_interval = np.eye(12)[interval]  # one-hot the interval -- the actual rule input

    gkf = GroupKFold(n_splits=min(10, n_groups))
    rng = np.random.RandomState(20261205)
    n_perm = 50  # cheap (no GPU, no forward pass), so run more than the neural probe did

    def cv_accuracy(X, y_):
        accs = []
        for tr, te in gkf.split(X, y_, groups):
            sc = StandardScaler().fit(X[tr])
            Xtr, Xte = sc.transform(X[tr]), sc.transform(X[te])
            clf = LogisticRegression(C=1.0, max_iter=2000)
            clf.fit(Xtr, y_[tr])
            accs.append(clf.score(Xte, y_[te]))
        return float(np.mean(accs))

    for name, X in [("pivot-only", X_pivot), ("home-only", X_home),
                    ("both-no-interaction", X_both),
                    ("interval (calibration -- SHOULD be near 100%)", X_interval)]:
        real = cv_accuracy(X, y)
        nulls = [cv_accuracy(X, rng.permutation(y)) for _ in range(n_perm)]
        nm, ns = float(np.mean(nulls)), float(np.std(nulls))
        flag = "  <-- above null" if (real - nm) > 2 * ns else "  (at null -- no shortcut)"
        print(f"{name:45s} real {100*real:5.1f}%   null {100*nm:5.1f}% (std {100*ns:4.1f}){flag}")


if __name__ == "__main__":
    main()
