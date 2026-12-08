"""Qwen3-Omni, Instruct and Thinking variants (2026-12-05), Reviewer 7111-M7.

WHY. Qwen2.5-Omni/AF3/Music Flamingo are all one generation behind Gemini
3.6 Flash, so the open-vs-frontier gap the paper reports might partly be a
model-generation artifact rather than evidence about derivation depth
specifically. Qwen3-Omni-30B-A3B is the current generation open model in
the same family, with an explicit Thinking variant -- directly tests
whether (a) a newer open model narrows the gap at all, and (b) explicit
reasoning (the one difference between Instruct and Thinking) does for an
open model what it appears to do for Gemini 3.6 Flash.

Reuses eval_format_sweep.FMT / build_prompt / QUESTION verbatim, so every
prompt is byte-identical to what the other 5 models were asked -- this
script only swaps which model answers. Text-only (no-audio) ladder, same as
the primary modulation_depth table, for direct comparability.

MODEL CHOICE NOTE. 30B-A3B is a MoE (30B total / 3B active) -- fits on a
single A100 at bf16. Already supported by the pinned transformers==5.17.0
(verified: Qwen3OmniMoeForConditionalGeneration imports cleanly), no
separate environment needed.

  python gpu/eval_qwen3_omni.py --variant instruct --phenom modulation_depth
  python gpu/eval_qwen3_omni.py --variant thinking --phenom modulation_depth --limit 4

Writes results/format_sweep/<phenom>_<item_id>_qwen3omni_<variant>.json (same
shape as the other models' files, so score_format_sweep.py can pick it up --
add the tag to its regex when ready to fold into the main table) and prints
a per-rung pair-accuracy table.
"""
import argparse
import glob
import json
import sys
from collections import defaultdict
from pathlib import Path

GPU = Path(__file__).resolve().parent
EXP = GPU.parent
sys.path.insert(0, str(GPU))
sys.path.insert(0, str(EXP))
from musicprobe.config import RESULTS_ROOT  # noqa: E402
from eval_format_sweep import FMT, build_prompt  # noqa: E402
from score_format_sweep import is_correct  # noqa: E402

MODEL_IDS = {"instruct": "Qwen/Qwen3-Omni-30B-A3B-Instruct",
             "thinking": "Qwen/Qwen3-Omni-30B-A3B-Thinking"}
# Thinking needs headroom for its reasoning preamble before the final answer --
# same issue already documented for the cot knowledge-probe framing.
# 2026-12-08: 800 was far too small. A truncation audit over the 40-item run
# found only 45% of d0 and 5% of d3 responses ever closed </think>, and the
# unclosed ones clustered in a ~2-character band at the ceiling -- the hallmark
# of a hard cap, not of a model declining to answer. Reporting those as 0%
# accuracy would attribute a configuration choice to the model.
MAX_NEW_TOKENS = {"instruct": 200, "thinking": 4096}


def load_model(variant):
    import torch
    from transformers import Qwen3OmniMoeForConditionalGeneration, AutoProcessor
    mid = MODEL_IDS[variant]
    proc = AutoProcessor.from_pretrained(mid)
    model = Qwen3OmniMoeForConditionalGeneration.from_pretrained(
        mid, torch_dtype=torch.bfloat16, device_map="auto").eval()
    return model, proc


def gen(model, proc, prompt, variant):
    import torch
    conv = [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
    text = proc.apply_chat_template(conv, add_generation_prompt=True, tokenize=False)
    inp = proc.tokenizer(text, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**inp, max_new_tokens=MAX_NEW_TOKENS[variant], do_sample=False)
    if isinstance(out, tuple):
        out = out[0]
    return proc.tokenizer.decode(out[0, inp["input_ids"].shape[1]:], skip_special_tokens=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True, choices=list(MODEL_IDS))
    ap.add_argument("--phenom", default="modulation_depth")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--rungs", default=None,
                     help="comma-separated subset of rungs (default: all present in FMT)")
    a = ap.parse_args()
    want_rungs = set(a.rungs.split(",")) if a.rungs else None
    phenom = a.phenom
    tag = f"qwen3omni_{a.variant}"

    files = sorted(glob.glob(str(RESULTS_ROOT / "suite_gen" / f"{phenom}_*.json")))
    items = [json.load(open(f))["item"] for f in files]
    if a.limit:
        items = items[:a.limit]
    print(f"{len(items)} items, model={MODEL_IDS[a.variant]}", flush=True)

    model, proc = load_model(a.variant)
    out_dir = RESULTS_ROOT / "format_sweep"
    out_dir.mkdir(parents=True, exist_ok=True)

    agg = defaultdict(lambda: defaultdict(dict))
    for n, it in enumerate(items):
        for version in ("a", "b"):
            fmts = FMT[phenom](it[f"tool_report_{version}"], version)
            results = []
            for fmt_key, fmt_string in fmts.items():
                if want_rungs and fmt_key not in want_rungs:
                    continue
                prompt = build_prompt(phenom, fmt_string, False)
                resp = gen(model, proc, prompt, a.variant)
                ok = is_correct(phenom, version, resp)
                agg[fmt_key][it["item_id"]][version] = ok
                results.append({"format": fmt_key, "with_audio": 0, "version": version,
                                 "raw_response": resp})
            p = out_dir / f"{phenom}_{it['item_id']}_{version}_{tag}.json"
            json.dump({"item": it, "phenom": phenom, "tag": tag, "results": results},
                      open(p, "w"), indent=1)
        if (n + 1) % 10 == 0:
            print(f"  {n+1}/{len(items)}", flush=True)

    print(f"\n{'rung':25} {'pair acc':>10} {'n':>5}")
    for fmt_key, cells in agg.items():
        full = [v for v in cells.values() if len(v) == 2]
        pair = 100 * sum(all(v.values()) for v in full) / len(full) if full else float("nan")
        print(f"{fmt_key:25} {pair:9.1f}% {len(full):5d}")


if __name__ == "__main__":
    main()
