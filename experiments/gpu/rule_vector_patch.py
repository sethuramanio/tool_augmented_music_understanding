"""Rule-vector patching (2026-09-15).

THE CLAIM BEING TESTED. Two prompts differ by one parenthetical sentence: the
decision rule. One version the model answers well, the other it does not. If the
mean residual-stream difference between them, added back into the failing
version's forward pass WITHOUT any rule text present, restores accuracy, then
the rule is a linearly injectable direction in activation space and the failure
is one of retrieval, not absence. If it does not, the rule is not a single
direction here -- also worth knowing, and it is the result that kills the
cheap-fix story.

WHY THIS PAIR AND NOT THE SHIPPED ONE. The shipped ladder's B/C pair on
modulation collapses to 2 distinct prompt strings across the whole item set (see
gen_modulation_items.py), so a "mean difference vector" over it would be one
vector measured 30 times. This uses the generated suite instead, where every
item has a different key and pivot chord:

    d2_pivot_chord        home_key + pivot chord            -- fails
    d2r_pivot_chord_rule  the same, plus the rule sentence  -- the donor

METHOD. For each item and version, run both prompts, take the residual stream at
the LAST prompt token at every layer, and average (d2r - d2) over items to get
one vector per layer. Then re-run d2 alone with that vector added to the layer's
output at every generated position, and score. Sweep layers.

Held-out by construction: the vector is computed from the OTHER items, never
from the item it is applied to (leave-one-out), so a recovery cannot be the
vector memorising its own item's answer.

  python gpu/rule_vector_patch.py --layers 12,16,20,24 --scale 1.0
  python gpu/rule_vector_patch.py --limit 4 --layers 20     # quick check

Writes results/mechanism/rule_vector_patch.csv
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
from eval_format_sweep import FMT, build_prompt, QUESTION  # noqa: E402
from score_format_sweep import is_correct  # noqa: E402
# (rebuttal fix, 2026-12-05) R2-M5, second model: reuse the verified loader.
from logit_lens_ladder import load_model as _load_model, MODEL_NAMES  # noqa: E402

PHENOM = "modulation_depth"
FAIL_FMT = "d2_pivot_chord"
DONOR_FMT = "d0_verdict"   # see --donor; d2r was measured and has NO gap to give
MAX_NEW = 60


def load(which="qwen"):
    model, proc, thinker, _lm_head, _norm = _load_model(which)
    inner = getattr(thinker, "model", thinker)
    if not hasattr(inner, "layers") and hasattr(inner, "language_model"):
        inner = inner.language_model
    layers = inner.layers
    return model, proc, thinker, layers


def prompt_text(proc, phenom, fmt_string):
    conv = [{"role": "user", "content": [
        {"type": "text", "text": build_prompt(phenom, fmt_string, False)}]}]
    return proc.apply_chat_template(conv, add_generation_prompt=True, tokenize=False)


def main():
    import torch
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen", choices=list(MODEL_NAMES))
    ap.add_argument("--layers", default="8,12,16,20,24,27")
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--limit", type=int, default=None)
    # 2026-09-15: the rule-sentence donor (d2r_pivot_chord_rule) was measured
    # behaviourally first and gives 42% pair vs d2's 38% -- no gap, so there is
    # nothing for a difference vector to carry and a sweep over it would be
    # noise. d0_verdict (100% pair) is the donor with a real 62-point gap, so
    # the default patches the VERDICT direction, not a rule direction. Pass
    # --donor d2r_pivot_chord_rule to run the original (expected null) version.
    ap.add_argument("--donor", default=DONOR_FMT)
    # rebuttal fix (2026-12-05), Reviewer 7111-M5: the original leave-one-out
    # mean pooled over BOTH versions (major-target and minor-target items).
    # For modulation those are opposite answers, so the component of the
    # diff vector that encodes WHICH mode is correct has opposite sign
    # between the two classes and cancels in the pooled average -- the
    # patched vector could only ever carry whatever is common to both
    # classes (e.g. "a verdict was given"), never the mode itself. Default
    # is now per-class (leave-one-out within the SAME version only);
    # --pooled reproduces the original (expected-null) behaviour for
    # comparison.
    ap.add_argument("--pooled", action="store_true",
                     help="old behaviour: average the diff vector over both classes")
    # rebuttal control (2026-12-09): Qwen's d2 baseline is mostly constant
    # responding, so ANY perturbation that breaks the habit can lift pair
    # accuracy. --controls runs, at each --layers entry, the per-class vector,
    # N norm-matched random Gaussian vectors (per item, same L2 norm as that
    # item's per-class vector) and the sign-flipped per-class vector.
    ap.add_argument("--controls", action="store_true")
    ap.add_argument("--n_random", type=int, default=5)
    a = ap.parse_args()
    want_layers = [int(x) for x in a.layers.split(",")]
    donor_fmt = a.donor      # local: DONOR_FMT is only the argparse default
    print(f"donor={donor_fmt}  failing={FAIL_FMT}", flush=True)

    files = sorted(glob.glob(str(RESULTS_ROOT / "suite_gen" / f"{PHENOM}_*.json")))
    items = [json.load(open(f))["item"] for f in files]
    if a.limit:
        items = items[:a.limit]
    print(f"{len(items)} items", flush=True)

    model, proc, thinker, layers = load(a.model)
    tok = proc.tokenizer
    n_layers = len(layers)
    print(f"{n_layers} decoder layers", flush=True)

    # ---- pass 1: collect residual streams at the last prompt token ----
    cache = {}

    def mk_hook(idx):
        def hook(mod, inp, out):
            h = out[0] if isinstance(out, tuple) else out
            cache[idx] = h[0, -1, :].detach().float().cpu()
        return hook

    recs = []   # (item_id, version, correct_answer, {layer: diff_vec})
    for it in items:
        for version in ("a", "b"):
            fmts = FMT[PHENOM](it[f"tool_report_{version}"], version)
            vecs = {}
            for tag, fmt in (("fail", FAIL_FMT), ("donor", donor_fmt)):
                text = prompt_text(proc, PHENOM, fmts[fmt])
                inp = tok(text, return_tensors="pt").to(model.device)
                hs = [l.register_forward_hook(mk_hook(i)) for i, l in enumerate(layers)]
                with torch.no_grad():
                    thinker(**inp)
                for h in hs:
                    h.remove()
                vecs[tag] = dict(cache)
                cache.clear()
            diff = {L: vecs["donor"][L] - vecs["fail"][L] for L in range(n_layers)}
            recs.append({"item_id": it["item_id"], "version": version, "diff": diff,
                         "fmts": fmts})
    print(f"collected {len(recs)} activation pairs", flush=True)

    # ---- pass 2: patch d2 with the leave-one-out mean vector, generate ----
    out_rows = []

    def gen(text, layer=None, vec=None, scale=1.0):
        handle = None
        if layer is not None:
            v = vec.to(model.device)

            def hook(mod, inp, out):
                if isinstance(out, tuple):
                    h = out[0]
                    return (h + scale * v.to(h.dtype),) + out[1:]
                return out + scale * v.to(out.dtype)
            handle = layers[layer].register_forward_hook(hook)
        inp = tok(text, return_tensors="pt").to(model.device)
        gen_kwargs = {"max_new_tokens": MAX_NEW, "do_sample": False}
        if a.model == "qwen":
            gen_kwargs["return_audio"] = False  # AF3 doesn't accept this kwarg
        with torch.no_grad():
            o = model.generate(**inp, **gen_kwargs)
        if isinstance(o, tuple):
            o = o[0]
        if handle is not None:
            handle.remove()
        return tok.decode(o[0, inp["input_ids"].shape[1]:], skip_special_tokens=True)

    if a.controls:
        conds = [("baseline_d2", None)]
        for L in want_layers:
            conds += [(f"perclass_L{L}", L)] + \
                     [(f"random{k}_L{L}", L) for k in range(a.n_random)] + \
                     [(f"negated_L{L}", L)]
    else:
        conds = [("baseline_d2", None), ("donor", None)] + \
                [(f"patched_L{L}", L) for L in want_layers]

    for ci, (cname, layer) in enumerate(conds):
        n_ok = 0
        for ri, r in enumerate(recs):
            fmts, version = r["fmts"], r["version"]
            if cname == "donor":
                text = prompt_text(proc, PHENOM, fmts[donor_fmt])
                resp = gen(text)
            elif layer is None:
                text = prompt_text(proc, PHENOM, fmts[FAIL_FMT])
                resp = gen(text)
            else:
                # leave-one-out mean: never use this item's own difference.
                # Per-class (default): only average over items of the SAME
                # version, so the vector carries the direction specific to
                # THIS item's correct answer rather than cancelling across
                # major/minor. --pooled restores the original behaviour.
                others = [o["diff"][layer] for o in recs
                          if o["item_id"] != r["item_id"]
                          and (a.pooled or o["version"] == version)]
                v = torch.stack(others).mean(0)
                if cname.startswith("negated"):
                    v = -v
                elif cname.startswith("random"):
                    k = int(cname[len("random"):cname.index("_")])
                    g = torch.Generator().manual_seed(1000 * k + ri)
                    rnd = torch.randn(v.shape, generator=g)
                    v = rnd * (v.norm() / rnd.norm())
                text = prompt_text(proc, PHENOM, fmts[FAIL_FMT])
                resp = gen(text, layer=layer, vec=v, scale=a.scale)
            ok = is_correct(PHENOM, version, resp)
            n_ok += ok
            out_rows.append({"condition": cname, "layer": ("" if layer is None else layer),
                             "item_id": r["item_id"], "version": version,
                             "correct": int(ok), "response": " ".join(resp.split())[:200]})
        print(f"  {cname:16s} {100*n_ok/len(recs):5.1f}%  ({n_ok}/{len(recs)})", flush=True)

    out_dir = RESULTS_ROOT / "mechanism"
    out_dir.mkdir(parents=True, exist_ok=True)
    # 2026-09-16: every run used to write the same filename, so a later sweep
    # silently replaced an earlier one's data -- the verdict-donor result was
    # overwritten by the null-donor run and a figure built from the CSV then
    # mislabelled the null as the verdict. Key the file by donor and scale.
    tagp = "_pooled" if a.pooled else "_perclass"
    if a.controls:
        tagp += "_controls_L" + "-".join(str(L) for L in want_layers)
    model_tag = "" if a.model == "qwen" else f"_{a.model}"
    p = out_dir / f"rule_vector_patch_{donor_fmt}_s{a.scale:g}{tagp}{model_tag}.csv"
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        w.writerows(out_rows)
    print(f"\nwrote {p}")

    # pair-level too: a constant answer scores 50% here as everywhere else
    from collections import defaultdict
    byc = defaultdict(lambda: defaultdict(dict))
    for r in out_rows:
        byc[r["condition"]][r["item_id"]][r["version"]] = r["correct"]
    print(f"\n{'condition':16s} {'resp':>7s} {'pair':>7s}")
    for cname, _ in conds:
        d = byc[cname]
        full = [v for v in d.values() if len(v) == 2]
        resp = 100 * sum(sum(v.values()) for v in d.values()) / (2 * len(d))
        pair = 100 * sum(all(v.values()) for v in full) / len(full)
        print(f"{cname:16s} {resp:6.1f}% {pair:6.1f}%")


if __name__ == "__main__":
    main()
