"""Linear probe per layer, as a check on the logit lens (2026-12-05).

WHY. Reviewer 7111-M5: the logit lens only reads out through the model's OWN
unembedding (lm_head + final norm), at the model's OWN answer position. It can
read near-chance even when the correct answer IS linearly present somewhere in
the residual stream, if the model's output circuitry just doesn't route that
direction to the vocabulary the way the lens assumes. A probe TRAINED on the
hidden states, evaluated out-of-sample, is a strictly weaker claim to make
"absence" from: if even a trained, regularized linear probe can't separate the
two classes above chance, the lens's null result is not an artifact of reading
through the wrong unembedding.

Same failing rung as the logit lens / steering work (d2_pivot_chord, no audio,
modulation_depth): all 3 open models are near-chance there despite getting the
underlying facts right in isolation (knowledge probes). d0_verdict is run too,
as a positive control -- the probe should separate classes near-perfectly
there, since the model's own behavior does.

METHOD. Residual stream at the LAST PROMPT TOKEN (pre-generation), every layer,
same position the logit lens reads. Label = the item's correct answer (major=0
/ minor=1, i.e. the two pair-versions). GroupKFold by item_id (both versions of
one item stay in the same fold) so a fold is never trained on one half of a
pair it's tested on the other half of. L2-regularized logistic regression,
10-fold CV (72 items / 10 ~ 7 items held out per fold), report mean held-out
accuracy per layer with a std-dev across folds.

  python gpu/linear_probe_ladder.py --phenom modulation_depth --rungs d2_pivot_chord,d0_verdict

Writes results/mechanism/linear_probe_<phenom>.csv (one row per rung x layer)
and a printed per-layer summary.
"""
import argparse
import csv
import glob
import json
import sys
from pathlib import Path

GPU = Path(__file__).resolve().parent
EXP = GPU.parent
sys.path.insert(0, str(GPU))
sys.path.insert(0, str(EXP))
from musicprobe.config import RESULTS_ROOT  # noqa: E402
from eval_format_sweep import FMT, build_prompt  # noqa: E402
# (rebuttal fix, 2026-12-05) R2-M5, second model: reuse the already-verified
# Qwen/AF3 loader from the logit lens script rather than duplicating it.
from logit_lens_ladder import load_model, MODEL_NAMES  # noqa: E402

PHENOM = "modulation_depth"


def main():
    import torch
    import numpy as np
    import warnings
    warnings.filterwarnings("ignore")
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.preprocessing import StandardScaler

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen", choices=list(MODEL_NAMES))
    ap.add_argument("--phenom", default=PHENOM)
    ap.add_argument("--rungs", default="d2_pivot_chord,d0_verdict")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--folds", type=int, default=10)
    ap.add_argument("--C", type=float, default=0.01,
                     help="inverse L2 strength -- small on purpose: n=144, dim=3584")
    # (2026-12-05) dim (3584) >> n (144 even at full scale), so grouped CV alone
    # is not enough to trust a held-out accuracy number -- a smoke test at
    # n=32 showed a suspicious flat 87.5% from layer 1 through layer 19+,
    # which looks like the CV procedure itself overfitting at this n/dim
    # ratio, not real per-layer signal (real signal should vary by layer).
    # The fix: run the IDENTICAL fit+score procedure on label-shuffled data,
    # same groups, same folds, same number of times -- this measures the
    # empirical null for THIS n/dim/CV setup, which plain chance (50%) does
    # not capture when dim >> n. Report both; only a gap between them (not
    # mean held-out accuracy alone) means the layer actually carries the
    # mode. This is nearly free: hidden states are extracted once per rung
    # and reused across every permutation, so only the cheap sklearn fit
    # is repeated.
    ap.add_argument("--n-perm", type=int, default=20)
    a = ap.parse_args()
    phenom = a.phenom
    rungs = a.rungs.split(",")

    files = sorted(glob.glob(str(RESULTS_ROOT / "suite_gen" / f"{phenom}_*.json")))
    items = [json.load(open(f))["item"] for f in files]
    if a.limit:
        items = items[:a.limit]
    print(f"{len(items)} items x {len(rungs)} rungs x 2 versions", flush=True)

    model, proc, thinker, _lm_head, _norm = load_model(a.model)
    tok = proc.tokenizer

    rows = []
    for rung in rungs:
        # X[layer] -> (n_examples, hidden_dim); y, groups shared across layers
        X_by_layer = None
        y, groups, item_ids = [], [], []
        for it in items:
            for version in ("a", "b"):
                fmts = FMT[phenom](it[f"tool_report_{version}"], version)
                prompt = build_prompt(phenom, fmts[rung], False)
                conv = [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
                text = proc.apply_chat_template(conv, add_generation_prompt=True, tokenize=False)
                inp = tok(text, return_tensors="pt").to(model.device)
                with torch.no_grad():
                    out = thinker(**inp, output_hidden_states=True)
                hs = out.hidden_states  # embeddings + one per layer
                if X_by_layer is None:
                    X_by_layer = [[] for _ in hs]
                for L, h in enumerate(hs):
                    X_by_layer[L].append(h[0, -1, :].float().cpu().numpy())
                y.append(0 if version == "a" else 1)
                groups.append(it["item_id"])
                item_ids.append(it["item_id"])
        y = np.array(y)
        groups = np.array(groups)
        n_layers = len(X_by_layer)
        print(f"\n--- rung={rung}: {n_layers} layers, n={len(y)} examples, "
              f"{len(set(groups))} item groups ---", flush=True)

        n_splits = min(a.folds, len(set(groups)))
        gkf = GroupKFold(n_splits=n_splits)

        def cv_accuracy(X, y_):
            accs = []
            for tr, te in gkf.split(X, y_, groups):
                sc = StandardScaler().fit(X[tr])
                Xtr, Xte = sc.transform(X[tr]), sc.transform(X[te])
                clf = LogisticRegression(C=a.C, max_iter=2000, penalty="l2")
                clf.fit(Xtr, y_[tr])
                accs.append(clf.score(Xte, y_[te]))
            return float(np.mean(accs))

        rng = np.random.RandomState(20261205)
        for L in range(n_layers):
            X = np.stack(X_by_layer[L])
            real_acc = cv_accuracy(X, y)
            null_accs = [cv_accuracy(X, rng.permutation(y)) for _ in range(a.n_perm)]
            null_mean, null_std = float(np.mean(null_accs)), float(np.std(null_accs))
            gap = real_acc - null_mean
            rows.append({"model": a.model, "phenom": phenom, "rung": rung, "layer": L,
                         "held_out_acc": round(real_acc, 4),
                         "null_acc_mean": round(null_mean, 4),
                         "null_acc_std": round(null_std, 4),
                         "gap_over_null": round(gap, 4),
                         "n_folds": n_splits, "n_perm": a.n_perm, "n": len(y)})
            flag = "  <-- above null" if gap > 2 * null_std else ""
            print(f"  layer {L:2d}: real {100*real_acc:5.1f}%   null {100*null_mean:5.1f}% "
                  f"(std {100*null_std:4.1f})   gap {100*gap:+5.1f}pp{flag}", flush=True)

    out_dir = RESULTS_ROOT / "mechanism"
    out_dir.mkdir(parents=True, exist_ok=True)
    model_tag = "" if a.model == "qwen" else f"_{a.model}"
    p = out_dir / f"linear_probe_{phenom}{model_tag}.csv"
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nwrote {p}")


if __name__ == "__main__":
    main()
