"""Suite C battery for Music Flamingo / Audio Flamingo 3 (2026-09-02).

Both use the SAME transformers API (AudioFlamingo3ForConditionalGeneration
+ AutoProcessor + apply_chat_template with {"type":"audio","path":...}).
Reuses the per-phenomenon QUESTION templates, build_item, and the
description/restatement probes from the Qwen eval scripts -- only the
generate() call differs. Writes the identical {item, results, probe_meta}
JSON so score_suite_c_v2.py runs unchanged.

Needs a transformers new enough to have AudioFlamingo3ForConditionalGeneration
(the pod's .venv-af, built separately so it can't disturb Qwen's pinned env).

  python gpu/eval_suite_c_flamingo.py --model music_flamingo
  python gpu/eval_suite_c_flamingo.py --model af3 --kind cadence
"""
import argparse
import json
import sys
import time
from pathlib import Path

import soundfile as sf  # noqa: F401  (keeps librosa/soundfile importable early)
import torch

GPU_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(GPU_DIR)); sys.path.insert(0, str(GPU_DIR.parent))
sys.path.insert(0, str(GPU_DIR.parent / "scripts"))
from musicprobe.config import EXP_ROOT, RESULTS_ROOT  # noqa: E402
from musicprobe.suite_c_probes import add_probe_conditions  # noqa: E402

MODEL_IDS = {
    "music_flamingo": "nvidia/music-flamingo-hf",
    "af3": "nvidia/audio-flamingo-3-hf",
}

# per-phenomenon: (generator module, eval-script module for the QUESTION,
# is it an MCQ that needs .format(options=...)?)
PHENOMENA = {
    "cadence": ("generate_suite_c_cadence", "eval_suite_c_cadence", False),
    "modulation": ("generate_suite_c_modulation", "eval_suite_c_modulation", False),
    "motif": ("generate_suite_c_motif", "eval_suite_c_motif", False),
    "scale": ("generate_suite_c_scale", "eval_suite_c_scale", True),
    "structure": ("generate_suite_c_structure", "eval_suite_c_structure", False),
    "style": ("generate_suite_c_style", "eval_suite_c_style", True),
}


def load_model(model_key):
    from transformers import AudioFlamingo3ForConditionalGeneration, AutoProcessor
    mid = MODEL_IDS[model_key]
    proc = AutoProcessor.from_pretrained(mid)
    model = AudioFlamingo3ForConditionalGeneration.from_pretrained(
        mid, device_map="auto", torch_dtype=torch.bfloat16)
    model.eval()
    return model, proc


def generate(model, proc, prompt, audio_path=None, max_new_tokens=400, prefill=None):
    """prefill: text placed at the start of the assistant turn (text-only
    prompts); the returned string includes it, so the caller sees the full
    reply exactly as the model continued it."""
    if prefill is not None:
        assert audio_path is None, "prefill is only implemented for text-only prompts"
        conv = [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
        text = proc.apply_chat_template(conv, tokenize=False, add_generation_prompt=True) + prefill
        inputs = proc(text=text, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        dec = proc.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        return (prefill + dec[0]).strip()
    content = []
    if audio_path is not None:
        content.append({"type": "audio", "path": str(audio_path)})
    content.append({"type": "text", "text": prompt})
    conv = [{"role": "user", "content": content}]
    inputs = proc.apply_chat_template(conv, tokenize=True, add_generation_prompt=True,
                                      return_dict=True).to(model.device)
    # audio features come out float32; cast every float tensor to the model
    # dtype (bf16) or the audio encoder conv layers raise a dtype mismatch.
    for k, v in list(inputs.items()):
        if torch.is_tensor(v) and torch.is_floating_point(v):
            inputs[k] = v.to(model.dtype)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    dec = proc.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    return dec[0].strip()


def get_scaled_items(eval_mod):
    return eval_mod.SCALED_ITEMS


def run_kind(model, proc, kind, tag):
    gen_name, eval_name, is_mcq = PHENOMENA[kind]
    build_item = __import__(gen_name).build_item
    eval_mod = __import__(eval_name)
    q = eval_mod.QUESTION_TMPL if is_mcq else eval_mod.QUESTION
    items = get_scaled_items(eval_mod)
    print(f"[{tag}/{kind}] {len(items)} items", flush=True)
    for i, (item_id, transpose, variant) in enumerate(items, 1):
        out_path = RESULTS_ROOT / "suite_c" / f"{kind}_{item_id}_{tag}.json"
        if out_path.exists():
            try:
                if json.load(open(out_path)).get("probe_meta"):
                    continue
            except Exception:
                pass
        try:
            item = build_item(item_id=item_id, transpose=transpose, variant=variant)
        except Exception as e:
            print(f"  build FAILED {item_id}: {e!r}", flush=True)
            continue
        audio_a = EXP_ROOT / item["audio_a"]
        audio_b = EXP_ROOT / item["audio_b"]
        question = q.format(options="\n".join(f"- {o}" for o in item["options"])) if is_mcq else q
        conditions = {
            "audio_absent": {"prompt": question, "audio": None},
            "correct_audio": {"prompt": question, "audio": audio_a},
            "swapped_audio": {"prompt": question, "audio": audio_b},
            "audio_plus_tool": {"prompt": f"{item['tool_report_a']}\n\n{question}", "audio": audio_a},
            "audio_plus_wrong_tool": {"prompt": f"{item['tool_report_b']}\n\n{question}", "audio": audio_a},
        }
        probe_meta = add_probe_conditions(kind, item, conditions, audio_a, audio_b)
        results = []
        for cn, cfg in conditions.items():
            t0 = time.time()
            try:
                resp = generate(model, proc, cfg["prompt"], cfg["audio"])
            except Exception as e:
                resp = f"[GENERATION ERROR: {e!r}]"
            results.append({"condition": cn, "prompt": cfg["prompt"],
                            "audio": str(cfg["audio"]) if cfg["audio"] else None,
                            "raw_response": resp, "elapsed_s": round(time.time() - t0, 2)})
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w") as f:
            json.dump({"item": item, "results": results, "probe_meta": probe_meta,
                       "meta": {"model_id": MODEL_IDS[tag], "tag": tag,
                                "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}}, f, indent=2)
        if i % 10 == 0:
            print(f"  [{tag}/{kind}] {i}/{len(items)}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(MODEL_IDS))
    ap.add_argument("--kind", default=None, choices=list(PHENOMENA))
    ap.add_argument("--smoke", action="store_true", help="load + 1 generation, then exit")
    a = ap.parse_args()
    tag = a.model
    model, proc = load_model(a.model)
    if a.smoke:
        r = generate(model, proc, "Say the single word: ok")
        print(f"SMOKE OK -> {r!r}")
        return
    kinds = [a.kind] if a.kind else list(PHENOMENA)
    for k in kinds:
        run_kind(model, proc, k, tag)
    print(f"[{tag}] ALL DONE", flush=True)


if __name__ == "__main__":
    main()
