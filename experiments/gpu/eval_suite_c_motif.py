"""Suite C, phenomenon 6 (motif/transposition invariance) -- 5-condition
grounding test, scaled to n=51 for statistical weight (2026-08-26): 3
motif-shape variants x 17 transpositions (-8..+8 semitones), mirroring
the other phenomena's scale-ups. Base model only.

Resumable: skips any item whose result file already exists, and retries a
single item once (after a short pause) if it raises, before giving up on
that item and moving on.

  python gpu/eval_suite_c_motif.py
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
from generate_suite_c_motif import build_item  # noqa: E402
from musicprobe.suite_c_probes import add_probe_conditions  # noqa: E402

QUESTION = ("You'll hear a short phrase, a pause, then a second phrase. Is the second "
            "phrase the same melodic idea as the first, just shifted higher or lower "
            "(transposed) -- or is something about it actually different? Respond in "
            "exactly this format:\n"
            "claim: <your answer>\n"
            "evidence_span_seconds: <the timestamp range this claim rests on, or 'n/a'>\n"
            "measurement_or_tool_output: <the specific tool output you used, verbatim, "
            "or 'none used'>\n"
            "theory_rule_or_source_id: <the music-theory rule you applied, or 'n/a'>\n"
            "confidence: <low, medium, or high>")


def generate(processor, model, prompt, audio_path=None):
    content = []
    if audio_path is not None:
        content.append({"type": "audio", "audio": str(audio_path)})
    content.append({"type": "text", "text": prompt})
    conversation = [{"role": "user", "content": content}]
    inputs = processor.apply_chat_template(conversation, add_generation_prompt=True,
                                           tokenize=True, return_dict=True,
                                           return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=200, do_sample=False, return_audio=False)
    if isinstance(out, tuple):
        out = out[0]
    out = out[:, inputs["input_ids"].shape[1]:]
    return processor.batch_decode(out, skip_special_tokens=True)[0]


def run_item(model, processor, item_id, transpose, variant):
    item = build_item(item_id=item_id, transpose=transpose, variant=variant)
    audio_a = EXP_ROOT / item["audio_a"]
    audio_b = EXP_ROOT / item["audio_b"]

    conditions = {
        "audio_absent": dict(prompt=QUESTION, audio=None),
        "correct_audio": dict(prompt=QUESTION, audio=audio_a),
        "swapped_audio": dict(prompt=QUESTION, audio=audio_b),
        "audio_plus_tool": dict(
            prompt=f"{item['tool_report_a']}\n\n{QUESTION}", audio=audio_a),
        "audio_plus_wrong_tool": dict(
            prompt=f"{item['tool_report_b']}\n\n{QUESTION}", audio=audio_a),
    }

    results = []
    probe_meta = add_probe_conditions("motif", item, conditions, audio_a, audio_b)

    for cond_name, cfg in conditions.items():
        t0 = time.time()
        response = generate(processor, model, cfg["prompt"], cfg["audio"])
        elapsed = time.time() - t0
        results.append({
            "condition": cond_name, "prompt": cfg["prompt"],
            "audio": str(cfg["audio"]) if cfg["audio"] else None,
            "raw_response": response, "elapsed_s": round(elapsed, 2),
        })

    out_path = RESULTS_ROOT / "suite_c" / f"motif_{item_id}_base_model.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump({"item": item, "results": results, "probe_meta": probe_meta}, f, indent=2)
    print(f"wrote {out_path}")


# motif_001 (variant=0, transpose=0) is the original, already-reviewed item
# and is NOT re-run here to avoid recomputing it.
SCALED_ITEMS = [
    (f"motif_scaled_v{variant}_t{transpose:+d}", transpose, variant)
    for variant in range(6)
    for transpose in [-6, -3, 0, 3, 6]
]


def run():
    model, processor, _ = load_qwen_omni_for_training()
    model.eval()
    print(f"running {len(SCALED_ITEMS)} scaled motif items")
    for i, (item_id, transpose, variant) in enumerate(SCALED_ITEMS, 1):
        out_path = RESULTS_ROOT / "suite_c" / f"motif_{item_id}_base_model.json"
        if out_path.exists():
            try: _hp = bool(json.load(open(out_path)).get("probe_meta"))
            except Exception: _hp = False
            if _hp:
                print(f"[{i}/{len(SCALED_ITEMS)}] {item_id} -- done, skipping"); continue
        print(f"[{i}/{len(SCALED_ITEMS)}] {item_id} (variant={variant}, transpose={transpose})")
        try:
            run_item(model, processor, item_id=item_id, transpose=transpose, variant=variant)
        except Exception as e:
            print(f"  FAILED once ({e!r}), retrying after 5s in case it was a transient "
                  f"filesystem hiccup...")
            time.sleep(5)
            try:
                run_item(model, processor, item_id=item_id, transpose=transpose, variant=variant)
            except Exception as e2:
                print(f"  FAILED again ({e2!r}) -- giving up on {item_id}, continuing with "
                      f"the rest of the batch")


if __name__ == "__main__":
    run()