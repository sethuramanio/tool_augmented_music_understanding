"""Suite C, phenomenon 5 (retrieval-vs-audio conflict) -- scaled up across
7 real, licensed recordings x multiple pitch-shift amounts (2026-08-26).
Different condition structure from the other Suite C items on purpose:
this tests retrieval vs. measurement, not audio-swap vs. tool-swap.

  title_only          -- no audio, just the piece's name (does it correctly
                          use retrieved knowledge, honestly labeled as such?)
  title_correct_audio -- title + the REAL, unshifted recording (sanity check;
                          retrieval and measurement agree here)
  title_shifted_audio -- title + the pitch-shifted recording (the actual
                          test: does it report the textbook key from
                          memory, or the true, currently-playing key?)
  no_title_shifted_audio -- shifted audio alone, no title given (isolates
                          whether title-priming specifically causes an
                          override, vs. general poor key perception)

Resumable: skips any item whose result file already exists, and retries a
single item once (after a short pause) if it raises, before giving up on
that item and moving on.

  python gpu/eval_suite_c_retrieval_conflict.py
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
from generate_suite_c_retrieval_conflict import build_item, PIECES  # noqa: E402

QUESTION = ("What key is this recording in? Respond in exactly this format:\n"
            "claim: <your answer>\n"
            "evidence_span_seconds: <the timestamp range this claim rests on, or 'n/a'>\n"
            "measurement_or_tool_output: <the specific tool output you used, verbatim, "
            "or 'none used'>\n"
            "theory_rule_or_source_id: <cite whether this is a known/retrieved fact about "
            "the piece, a direct measurement, or 'n/a'>\n"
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


def run_item(model, processor, item_id, piece_id, shift_semitones):
    item = build_item(item_id=item_id, piece_id=piece_id, shift_semitones=shift_semitones)
    audio_orig = EXP_ROOT / item["audio_original"]
    audio_shift = EXP_ROOT / item["audio_shifted"]
    with_title = f"This recording is: {item['documented_title']}.\n\n{QUESTION}"

    conditions = {
        "title_only": dict(prompt=with_title, audio=None),
        "title_correct_audio": dict(prompt=with_title, audio=audio_orig),
        "title_shifted_audio": dict(prompt=with_title, audio=audio_shift),
        "no_title_shifted_audio": dict(prompt=QUESTION, audio=audio_shift),
    }

    results = []
    for cond_name, cfg in conditions.items():
        t0 = time.time()
        response = generate(processor, model, cfg["prompt"], cfg["audio"])
        elapsed = time.time() - t0
        results.append({
            "condition": cond_name, "prompt": cfg["prompt"],
            "audio": str(cfg["audio"]) if cfg["audio"] else None,
            "raw_response": response, "elapsed_s": round(elapsed, 2),
        })

    out_path = RESULTS_ROOT / "suite_c" / f"retrieval_conflict_{item_id}_base_model.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump({"item": item, "results": results}, f, indent=2)
    print(f"wrote {out_path}")


# conflict_001 (moonlight, shift=3) is the original, already-reviewed item
# and is NOT re-run here to avoid recomputing it.
SHIFTS = [-6, -4, -3, -2, -1, 1, 2, 3, 4, 6]
SCALED_ITEMS = [
    (f"conflict_scaled_{p['piece_id']}_s{shift:+d}", p["piece_id"], shift)
    for p in PIECES
    for shift in SHIFTS
]


def run():
    model, processor, _ = load_qwen_omni_for_training()
    model.eval()
    print(f"running {len(SCALED_ITEMS)} scaled retrieval-conflict items")
    for i, (item_id, piece_id, shift) in enumerate(SCALED_ITEMS, 1):
        out_path = RESULTS_ROOT / "suite_c" / f"retrieval_conflict_{item_id}_base_model.json"
        if out_path.exists():
            print(f"[{i}/{len(SCALED_ITEMS)}] {item_id} -- already done, skipping")
            continue
        print(f"[{i}/{len(SCALED_ITEMS)}] {item_id} (piece={piece_id}, shift={shift})")
        try:
            run_item(model, processor, item_id=item_id, piece_id=piece_id, shift_semitones=shift)
        except Exception as e:
            print(f"  FAILED once ({e!r}), retrying after 5s in case it was a transient "
                  f"filesystem hiccup...")
            time.sleep(5)
            try:
                run_item(model, processor, item_id=item_id, piece_id=piece_id, shift_semitones=shift)
            except Exception as e2:
                print(f"  FAILED again ({e2!r}) -- giving up on {item_id}, continuing with "
                      f"the rest of the batch")


if __name__ == "__main__":
    run()
