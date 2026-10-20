"""Suite C, phenomenon 3 (scale/mode) -- 5-condition grounding test,
scaled to n=51 for statistical weight (2026-08-26): 3 melodic-contour
variants x 17 transpositions (-8..+8 semitones), mirroring the
modulation/cadence scale-ups. MCQ format (scale/mode naming can have
multiple legitimately correct labels for the same notes, unlike
modulation's single right answer -- listing options avoids penalizing a
correct-but-differently-phrased free-text answer). Base model only.

Resumable: skips any item whose result file already exists, and retries a
single item once (after a short pause) if it raises, before giving up on
that item and moving on.

  python gpu/eval_suite_c_scale.py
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
from generate_suite_c_scale import build_item  # noqa: E402
from musicprobe.suite_c_probes import add_probe_conditions  # noqa: E402

QUESTION_TMPL = ("Which of the following best describes the scale/mode this melody uses?\n"
                  "{options}\n"
                  "Respond in exactly this format:\n"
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
    question = QUESTION_TMPL.format(
        options="\n".join(f"- {o}" for o in item["options"]))

    conditions = {
        "audio_absent": dict(prompt=question, audio=None),
        "correct_audio": dict(prompt=question, audio=audio_a),
        "swapped_audio": dict(prompt=question, audio=audio_b),
        "audio_plus_tool": dict(
            prompt=f"{item['tool_report_a']}\n\n{question}", audio=audio_a),
        "audio_plus_wrong_tool": dict(
            prompt=f"{item['tool_report_b']}\n\n{question}", audio=audio_a),
    }

    results = []
    probe_meta = add_probe_conditions("scale", item, conditions, audio_a, audio_b)

    for cond_name, cfg in conditions.items():
        t0 = time.time()
        response = generate(processor, model, cfg["prompt"], cfg["audio"])
        elapsed = time.time() - t0
        results.append({
            "condition": cond_name, "prompt": cfg["prompt"],
            "audio": str(cfg["audio"]) if cfg["audio"] else None,
            "raw_response": response, "elapsed_s": round(elapsed, 2),
        })

    out_path = RESULTS_ROOT / "suite_c" / f"scale_{item_id}_base_model.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump({"item": item, "results": results, "probe_meta": probe_meta}, f, indent=2)
    print(f"wrote {out_path}")


# scale_001 (variant=0, transpose=0) is the original, already-reviewed item
# and is NOT re-run here to avoid recomputing it.
#
# EXCLUDED (2026-08-26): a DSP-only preflight (no GPU cost) checked all
# 51 planned items' tool reports against ground truth before running any
# of them, and found 12 where pitch_classes_present's chroma-leakage
# threshold (calibrated only ever at tonic=C) misdetects the mode-defining
# note at low registers -- reproduces even on the original, unmodified
# melody, so it's a pre-existing tool limitation surfaced by testing new
# transpositions, not a bug in the new variants. Running these would hand
# the model a corrupted "ground truth" tool report. Excluded rather than
# silently trusted; see GROUNDING_PILOT_PLAN.md for the full preflight.
# 2026-09-02: re-run of preflight_suite_c_scaled.py across all 6 content
# variants (was 3). chroma-leakage / tonal-center mis-detection at low
# registers -- a pre-existing DSP-tool limitation surfaced by transposition,
# NOT a bug in the new variants. Excluded rather than hand the model a
# corrupted "ground truth" tool report.
_EXCLUDED = {(0, -8), (0, -6), (0, -4), (1, -8), (1, -7), (1, -6), (1, -5),
             (1, -4), (1, 3), (2, -6), (2, -4), (2, -3), (2, -2),
             (3, -7), (3, -6), (3, -4), (4, -6), (4, -4),
             (5, -6), (5, -4), (5, -2)}
SCALED_ITEMS = [
    (f"scale_scaled_v{variant}_t{transpose:+d}", transpose, variant)
    for variant in range(6)
    for transpose in [-6, -3, 0, 3, 6]
    if (variant, transpose) not in _EXCLUDED
]


def run():
    model, processor, _ = load_qwen_omni_for_training()
    model.eval()
    print(f"running {len(SCALED_ITEMS)} scaled scale/mode items")
    for i, (item_id, transpose, variant) in enumerate(SCALED_ITEMS, 1):
        out_path = RESULTS_ROOT / "suite_c" / f"scale_{item_id}_base_model.json"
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