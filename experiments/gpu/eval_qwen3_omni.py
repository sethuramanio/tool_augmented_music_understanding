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
# 2026-12-08 (second pass): at 4096, 15% of d2 and 38% of d3 replies were still
# mid-derivation at the cap (12-28k chars of live interval arithmetic, not loops).
# 32768 is the checkpoint's own generation_config default.
MAX_NEW_TOKENS = {"instruct": 200, "thinking": 32768}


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
        # Qwen3OmniMoe.generate() routes a bare max_new_tokens into shared kwargs and
        # its own thinker_max_new_tokens=1024 default wins, so the budget silently
        # capped at 1024 (2026-12-08). Pass it under the thinker_ prefix.
        out = model.generate(**inp, thinker_max_new_tokens=MAX_NEW_TOKENS[variant],
                             do_sample=False, return_audio=False)
    if isinstance(out, tuple):
        out = out[0]
    return proc.tokenizer.decode(out[0, inp["input_ids"].shape[1]:], skip_special_tokens=True)


def run_vllm(prompts, variant):
    """Batched greedy decoding with vLLM (2026-12-08, rebuttal deadline).

    Same chat-template text as gen() (built by the HF processor), same greedy
    decoding and the same max_new_tokens, so only the inference engine changes.
    Returns responses in prompt order."""
    import os
    from transformers import AutoProcessor
    from vllm import LLM, SamplingParams
    mid = MODEL_IDS[variant]
    proc = AutoProcessor.from_pretrained(mid)
    texts = [proc.apply_chat_template(
        [{"role": "user", "content": [{"type": "text", "text": p}]}],
        add_generation_prompt=True, tokenize=False) for p in prompts]
    llm = LLM(model=mid, tensor_parallel_size=int(os.environ.get("TP", "2")),
              dtype="bfloat16", max_model_len=MAX_NEW_TOKENS[variant] + 2048, trust_remote_code=True,
              limit_mm_per_prompt={"audio": 0, "image": 0, "video": 0})
    sp = SamplingParams(temperature=0.0, max_tokens=MAX_NEW_TOKENS[variant])
    outs = llm.generate(texts, sp)
    return [o.outputs[0].text for o in outs]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True, choices=list(MODEL_IDS))
    ap.add_argument("--phenom", default="modulation_depth")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--backend", default="hf", choices=["hf", "vllm"])
    ap.add_argument("--start", type=int, default=0,
                     help="shard: first item index (inclusive); outputs are per item, so shards never collide")
    ap.add_argument("--end", type=int, default=None, help="shard: last item index (exclusive)")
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
    items = items[a.start:a.end]
    print(f"{len(items)} items, model={MODEL_IDS[a.variant]}", flush=True)

    if a.backend == "vllm":
        # build every prompt first, generate them in one batch, then write the
        # same per-item files the HF path writes.
        jobs = []
        for it in items:
            for version in ("a", "b"):
                fmts = FMT[phenom](it[f"tool_report_{version}"], version)
                for fmt_key, fmt_string in fmts.items():
                    if want_rungs and fmt_key not in want_rungs:
                        continue
                    jobs.append((it, version, fmt_key, build_prompt(phenom, fmt_string, False)))
        resps = run_vllm([j[3] for j in jobs], a.variant)
        out_dir = RESULTS_ROOT / "format_sweep"
        out_dir.mkdir(parents=True, exist_ok=True)
        per_file = defaultdict(list)
        for (it, version, fmt_key, _), resp in zip(jobs, resps):
            per_file[(it["item_id"], version)].append(
                (it, {"format": fmt_key, "with_audio": 0, "version": version, "raw_response": resp}))
        for (iid, version), rs in per_file.items():
            p = out_dir / f"{phenom}_{iid}_{version}_{tag}.json"
            json.dump({"item": rs[0][0], "phenom": phenom, "tag": tag, "backend": "vllm",
                       "results": [r for _, r in rs]}, open(p, "w"), indent=1)
        closed = sum("</think>" in r for r in resps)
        print(f"wrote {len(per_file)} files; </think> closed in {closed}/{len(resps)}")
        return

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
