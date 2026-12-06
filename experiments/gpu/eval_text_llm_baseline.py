"""Text-only LLM baseline on identical reports (2026-12-05), Reviewer 7111-M1.

WHY. The reviewer's concern: is the derivation-depth collapse specific to
audio-language-model pipelines, or just general LLM reasoning over tool
output -- in which case the no-audio condition we already run on Qwen/AF3/MF
is secretly a text-only-LLM experiment already, just using an audio-trained
backbone. The natural control is a model that was NEVER trained on audio at
all, given the EXACT SAME no-audio prompts.

MODEL CHOICE. Qwen2.5-7B-Instruct, not a generic pick: it is the plain-text
sibling Qwen2.5-Omni-7B's own "thinker" is built from (same base LM, same
tokenizer family, same scale). Using it isolates the one variable the
reviewer is asking about -- audio pretraining -- while holding model family
and parameter count constant, which a Llama/Mistral baseline would not do as
cleanly.

METHOD. Reuses eval_format_sweep.FMT / build_prompt verbatim, so every prompt
is byte-identical to the no-audio condition already run on the other models
-- this script only swaps which model answers. Scored with the same
score_format_sweep.is_correct for direct comparability. No audio content is
ever constructed (the model has no audio input capability), so this IS the
no-audio condition, not an approximation of it.

  python gpu/eval_text_llm_baseline.py --phenom modulation_depth
  python gpu/eval_text_llm_baseline.py --phenom modulation_depth --limit 4

Writes results/text_llm_baseline/<phenom>_<item_id>.json (one per item, same
shape as the format_sweep files) and prints a per-rung pair-accuracy table.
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

MODEL_NAME = "Qwen/Qwen2.5-7B-Instruct"
RUNGS = {"modulation_depth": ["d0_verdict", "d1_target_key", "d2_pivot_chord",
                               "d2r_pivot_chord_rule", "d3_pivot_pitches", "d_full_report"],
         "cadence_depth": ["d0_verdict", "d1_target_key", "d2_pivot_chord",
                            "d2r_pivot_chord_rule", "d3_pivot_pitches", "d_full_report"],
         "structure_depth": ["d0_verdict", "d1_target_key", "d2_pivot_chord",
                              "d2r_pivot_chord_rule", "d3_pivot_pitches", "d_full_report"]}


def load_model():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME, torch_dtype="auto", device_map="auto").eval()
    return model, tok


def gen(model, tok, prompt, max_new_tokens=200):
    import torch
    conv = [{"role": "user", "content": prompt}]
    text = tok.apply_chat_template(conv, add_generation_prompt=True, tokenize=False)
    inp = tok(text, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**inp, max_new_tokens=max_new_tokens, do_sample=False)
    return tok.decode(out[0, inp["input_ids"].shape[1]:], skip_special_tokens=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phenom", default="modulation_depth")
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    phenom = a.phenom
    rungs = [r for r in RUNGS.get(phenom, []) if r]

    files = sorted(glob.glob(str(RESULTS_ROOT / "suite_gen" / f"{phenom}_*.json")))
    items = [json.load(open(f))["item"] for f in files]
    if a.limit:
        items = items[:a.limit]
    print(f"{len(items)} items x {len(rungs)} rungs x 2 versions, model={MODEL_NAME}", flush=True)

    model, tok = load_model()
    available_rungs = None

    out_dir = RESULTS_ROOT / "text_llm_baseline"
    out_dir.mkdir(parents=True, exist_ok=True)

    agg = defaultdict(lambda: defaultdict(dict))  # rung -> item_id -> {version: correct}
    for n, it in enumerate(items):
        item_out = {"item": it, "phenom": phenom, "tag": "qwen25_7b_instruct_textonly",
                    "results": []}
        for version in ("a", "b"):
            fmts = FMT[phenom](it[f"tool_report_{version}"], version)
            if available_rungs is None:
                available_rungs = [r for r in rungs if r in fmts]
                print(f"rungs present in this phenom's FMT: {available_rungs}", flush=True)
            for rung in available_rungs:
                prompt = build_prompt(phenom, fmts[rung], False)
                resp = gen(model, tok, prompt)
                ok = is_correct(phenom, version, resp)
                agg[rung][it["item_id"]][version] = ok
                item_out["results"].append({"format": rung, "with_audio": 0,
                                             "version": version, "raw_response": resp})
        out_path = out_dir / f"{phenom}_{it['item_id']}_qwen25_7b_instruct_textonly.json"
        json.dump(item_out, open(out_path, "w"), indent=1)
        if (n + 1) % 10 == 0:
            print(f"  {n+1}/{len(items)}", flush=True)

    print(f"\n{'rung':25} {'pair acc':>10} {'n':>5}")
    for rung in available_rungs:
        cells = agg[rung]
        full = [v for v in cells.values() if len(v) == 2]
        pair = 100 * sum(all(v.values()) for v in full) / len(full) if full else float("nan")
        print(f"{rung:25} {pair:9.1f}% {len(full):5d}")


if __name__ == "__main__":
    main()
