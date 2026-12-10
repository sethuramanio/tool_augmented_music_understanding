"""Logit lens across layers, ladder rung A vs rung C (2026-09-15).

WHY THIS PAIR. On Qwen/modulation the ladder gives 0% at rung A (bare
measurement) and 100% at rung C (same measurement + the decision rule), no-audio
both times. The prompts differ by two parenthetical sentences. If the correct
answer is decodable from intermediate layers under A -- where the model's OUTPUT
is wrong -- then the information is represented and discarded, not absent, and
"supplying the rule" is fixing a retrieval failure rather than supplying missing
knowledge.

HOW THE ANSWER POSITION IS FIXED. Free-form, rung A mostly fails by asserting
"does not modulate" -- the answer word never appears, so there is no position at
which to read a major/minor decision. So each prompt is continued with a fixed
prefix

    "The progression modulates at bar 9 to a new "

and the lens reads the next-token distribution over " major" vs " minor" at that
position, for every layer.

This deliberately bypasses the "does not modulate" default, and that is the
point of the probe rather than a flaw in it: it asks whether, once the default
response is stepped past, the correct answer is present underneath. It does mean
this measures something DIFFERENT from the behavioural accuracy -- it is not a
reproduction of the 0%/100% split and must not be reported as one.

Reads the same items the sweep uses, so prompts are identical to the scored
runs up to the forced continuation.

  python gpu/logit_lens_ladder.py --phenom modulation --all-transpose
  python gpu/logit_lens_ladder.py --phenom modulation --limit 4   # quick check

Writes results/mechanism/logit_lens_<phenom>.csv (one row per item x version x
rung x layer) and a printed per-layer summary.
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

MODEL_NAME = "Qwen/Qwen2.5-Omni-7B"
# (rebuttal fix, 2026-12-05) R2-M5: "only one model is analyzed". AF3's text
# backbone is Qwen2 itself (confirmed via introspection: model.model.language_model
# is a Qwen2Model with the same 28-layer/3584-dim shape), so the same lens logic
# applies -- only the module path and the "thinker"-equivalent (the whole
# AF3ForConditionalGeneration, since it has no separate thinker/talker split)
# differ.
MODEL_NAMES = {"qwen": "Qwen/Qwen2.5-Omni-7B", "af3": "nvidia/audio-flamingo-3-hf"}
# default is the shipped ladder; --rungs overrides. NOTE the shipped modulation
# rungs collapse to 2 distinct prompt strings across the whole item set, which is
# why the first run of this script reproduced its own 2-item smoke test exactly.
# For a meaningful sweep use the generated suite:
#   --phenom modulation_depth --items-from suite_gen \
#   --rungs fail=d2_pivot_chord,ref=d0_verdict
RUNGS = {"A_measure": "F2_atomic_measure",
         "C_measure_rule": "F2c_measure_meaning_rule"}
# forced continuation -> the next token is the decision itself
CONT = {"modulation": "The progression modulates at bar 9 to a new ",
        "modulation_depth": "The progression modulates at bar 9 to a new ",
        # "The third section is " would put the lens on the token after "is",
        # where the two answers begin " a return" / " new" -- the first is a bare
        # article and carries no signal. The models' own wording is
        # "The third section returns ..." / "... introduces something new", so
        # read the verb instead: contrastive, and one token each.
        "structure": "The third section "}
# (correct_word_for_version_a, correct_word_for_version_b)
ANSWER_WORDS = {"modulation": ("major", "minor"),
                "modulation_depth": ("major", "minor"),
                "structure": ("returns", "introduces")}


def load_model(which="qwen"):
    import torch
    from transformers import AutoProcessor
    model_name = MODEL_NAMES[which]
    proc = AutoProcessor.from_pretrained(model_name)
    if which == "qwen":
        from transformers import Qwen2_5OmniForConditionalGeneration
        model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
            model_name, torch_dtype="auto", device_map="auto").eval()
        thinker = getattr(model, "thinker", model)  # "thinker" = the whole text/reasoning path
    else:
        from transformers import AudioFlamingo3ForConditionalGeneration
        model = AudioFlamingo3ForConditionalGeneration.from_pretrained(
            model_name, torch_dtype=torch.bfloat16, device_map="auto").eval()
        thinker = model  # no thinker/talker split -- the whole model IS the LM here
    lm_head = thinker.lm_head
    # final norm lives on the inner decoder; hidden_states are pre-final-norm,
    # so the lens must apply it before unembedding or early layers read as noise.
    # Walk down (.model -> .language_model) until .norm is found rather than
    # hardcoding the depth -- Qwen's thinker and AF3's text backbone nest it
    # one level apart from each other.
    inner = getattr(thinker, "model", thinker)
    if not hasattr(inner, "norm") and hasattr(inner, "language_model"):
        inner = inner.language_model
    norm = getattr(inner, "norm", None)
    assert norm is not None, "could not find the final norm"
    assert lm_head is not None, "could not find the lm_head"
    return model, proc, thinker, lm_head, norm


def first_token_id(tok, word):
    """id of the first token of ' word' -- the lens reads a single position."""
    ids = tok.encode(" " + word, add_special_tokens=False)
    return ids[0]


def main():
    import torch
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen", choices=list(MODEL_NAMES))
    ap.add_argument("--phenom", default="modulation")
    ap.add_argument("--all-transpose", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--items-from", default="format_sweep",
                    help="results/ subdirectory holding the item files")
    ap.add_argument("--rungs", default=None,
                    help="name=FORMAT,name=FORMAT -- overrides the default pair")
    a = ap.parse_args()
    phenom = a.phenom
    rungs = dict(RUNGS)
    if a.rungs:
        rungs = dict(kv.split("=", 1) for kv in a.rungs.split(","))

    pat = "scaled*_base_model.json" if a.all_transpose else "scaled*_t+0_base_model.json"
    if a.items_from != "format_sweep":
        pat = "*.json"          # generated suites aren't transposition-named
    files = sorted(glob.glob(str(RESULTS_ROOT / a.items_from / f"{phenom}_*{pat}")))
    items = [json.load(open(f))["item"] for f in files]
    if a.limit:
        items = items[:a.limit]
    print(f"{len(items)} items x {len(rungs)} rungs x 2 versions: {rungs}", flush=True)

    model, proc, thinker, lm_head, norm = load_model(a.model)
    tok = proc.tokenizer
    wa, wb = ANSWER_WORDS[phenom]
    id_a, id_b = first_token_id(tok, wa), first_token_id(tok, wb)
    print(f"answer tokens: {wa!r}->{id_a}  {wb!r}->{id_b}", flush=True)
    assert id_a != id_b, "answer words share a first token -- lens can't separate them"

    rows = []
    for n, it in enumerate(items):
        for version in ("a", "b"):
            fmts = FMT[phenom](it[f"tool_report_{version}"], version)
            correct_id = id_a if version == "a" else id_b
            wrong_id = id_b if version == "a" else id_a
            for rung, fmt_key in rungs.items():
                prompt = build_prompt(phenom, fmts[fmt_key], False) + "\n" + CONT[phenom]
                conv = [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
                text = proc.apply_chat_template(conv, add_generation_prompt=True,
                                                tokenize=False)
                # the forced continuation must be OUTSIDE the user turn -- it is
                # the assistant's own prefix, so append after the generation tag
                text = text + CONT[phenom]
                inp = tok(text, return_tensors="pt").to(model.device)
                with torch.no_grad():
                    out = thinker(**inp, output_hidden_states=True)
                hs = out.hidden_states  # tuple: embeddings + one per layer
                for layer, h in enumerate(hs):
                    v = h[0, -1, :]
                    logits = lm_head(norm(v.to(lm_head.weight.dtype)))
                    lp = torch.log_softmax(logits.float(), dim=-1)
                    rows.append({
                        "model": a.model, "phenom": phenom, "item_id": it["item_id"],
                        "version": version, "rung": rung, "layer": layer,
                        "logprob_correct": round(lp[correct_id].item(), 5),
                        "logprob_wrong": round(lp[wrong_id].item(), 5),
                        "margin": round((lp[correct_id] - lp[wrong_id]).item(), 5),
                        "argmax_is_correct": int(lp[correct_id] > lp[wrong_id]),
                    })
        if (n + 1) % 5 == 0:
            print(f"  {n+1}/{len(items)}", flush=True)

    out_dir = RESULTS_ROOT / "mechanism"
    out_dir.mkdir(parents=True, exist_ok=True)
    model_tag = "" if a.model == "qwen" else f"_{a.model}"  # keep Qwen's existing filename unchanged
    p = out_dir / f"logit_lens_{phenom}{model_tag}.csv"
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nwrote {p}  ({len(rows)} rows)")

    # per-layer summary: how often is the correct answer the more likely of the
    # two, and by how much, at each depth -- separately per rung
    from collections import defaultdict
    agg = defaultdict(list)
    for r in rows:
        agg[(r["rung"], r["layer"])].append((r["argmax_is_correct"], r["margin"]))
    layers = sorted({r["layer"] for r in rows})
    names = list(rungs)
    print(f"\n{'layer':>5} | " + " | ".join(f"{n+': %corr':>14} {n+': margin':>14}"
                                            for n in names))
    for L in layers:
        cells = []
        for rung in rungs:
            v = agg[(rung, L)]
            acc = 100 * sum(x for x, _ in v) / len(v)
            mar = sum(m for _, m in v) / len(v)
            cells.append((acc, mar))
        print(f"{L:>5} | " + " | ".join(f"{c[0]:13.0f}% {c[1]:14.2f}" for c in cells))


if __name__ == "__main__":
    main()
