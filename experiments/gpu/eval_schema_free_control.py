"""Schema-free control (2026-09-02).

Question: is the fixed-default / no-swap-sensitivity finding an artifact of
the rigid evidence-schema output format? Re-run modulation + style (both
versions, all 5 analytical conditions) with ONLY the natural-language
question -- no "claim: / evidence_span_seconds: / ..." scaffold.

If the fixed default persists -> the schema is just a measurement
instrument, finding stands. If it vanishes -> the finding is about output
formatting, a smaller/different result. Reported both ways.

Qwen2.5-Omni only (the model that showed the fixed default). ~1 pod-hour.

  python gpu/eval_schema_free_control.py
"""
import json
import sys
import time
from pathlib import Path

import torch

GPU_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(GPU_DIR)); sys.path.insert(0, str(GPU_DIR.parent))
sys.path.insert(0, str(GPU_DIR.parent / "scripts"))
from musicprobe.config import EXP_ROOT, RESULTS_ROOT  # noqa: E402
from train_track_d import load_qwen_omni_for_training  # noqa: E402
from generate_suite_c_modulation import build_item as build_mod  # noqa: E402
from generate_suite_c_style import build_item as build_style  # noqa: E402

# natural-language only -- no schema
QUESTIONS = {
    "modulation": "Does this chord progression change key partway through? "
                  "If so, roughly where, and what key does it move to?",
    "style": "What style or idiom does this chord progression sound like? "
             "Answer in a sentence.",
}
BUILDERS = {"modulation": build_mod, "style": build_style}
# content variants x a few transpositions -- enough to see if the default holds
ITEMS = [(v, t) for v in range(3) for t in (-4, 0, 4)]


def generate(processor, model, prompt, audio_path=None):
    content = []
    if audio_path is not None:
        content.append({"type": "audio", "audio": str(audio_path)})
    content.append({"type": "text", "text": prompt})
    conv = [{"role": "user", "content": content}]
    inputs = processor.apply_chat_template(conv, add_generation_prompt=True, tokenize=True,
                                           return_dict=True, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=180, do_sample=False, return_audio=False)
    if isinstance(out, tuple):
        out = out[0]
    return processor.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]


def main():
    model, processor, _ = load_qwen_omni_for_training()
    model.eval()
    for kind, q in QUESTIONS.items():
        build = BUILDERS[kind]
        for v, t in ITEMS:
            item_id = f"{kind[:4]}_nfschema_v{v}_t{t:+d}"
            out_path = RESULTS_ROOT / "suite_c" / f"{kind}_{item_id}_schemafree.json"
            if out_path.exists():
                continue
            item = build(item_id=item_id, transpose=t, variant=v)
            a = EXP_ROOT / item["audio_a"]
            b = EXP_ROOT / item["audio_b"]
            conds = {
                "audio_absent": (q, None),
                "correct_audio": (q, a),
                "swapped_audio": (q, b),
                "audio_plus_tool": (f"{item['tool_report_a']}\n\n{q}", a),
                "audio_plus_wrong_tool": (f"{item['tool_report_b']}\n\n{q}", a),
            }
            results = []
            for cn, (prompt, ap) in conds.items():
                t0 = time.time()
                r = generate(processor, model, prompt, ap)
                results.append({"condition": cn, "prompt": prompt,
                                "audio": str(ap) if ap else None,
                                "raw_response": r, "elapsed_s": round(time.time() - t0, 2)})
            out_path.parent.mkdir(parents=True, exist_ok=True)
            with open(out_path, "w") as f:
                json.dump({"item": item, "results": results, "schema_free": True}, f, indent=2)
            print(f"wrote {out_path}", flush=True)
    print("SCHEMA-FREE CONTROL DONE", flush=True)


if __name__ == "__main__":
    main()
