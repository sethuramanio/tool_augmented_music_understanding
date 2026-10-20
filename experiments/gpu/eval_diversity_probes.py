"""Quick diversity-gap probes (2026-09-04) -- Qwen only, light condition
subset (audio_absent + correct_audio, direct perceptual question, no tool/
schema). See scripts/generate_diversity_probes.py for what these 15 items
are and why. Does the fixed-default story survive on cadence types
(plagal/half) and a modulation "stays in one key" control the main battery
never included?

  python gpu/eval_diversity_probes.py
"""
import json
import sys
from pathlib import Path

import torch

GPU_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(GPU_DIR)); sys.path.insert(0, str(GPU_DIR.parent))
from musicprobe.config import EXP_ROOT, RESULTS_ROOT  # noqa: E402
from train_track_d import load_qwen_omni_for_training  # noqa: E402

MANIFEST = GPU_DIR.parent / "manifests" / "diversity_probes.json"
OUT = RESULTS_ROOT / "diversity_probes_qwen.json"

QUESTION = {
    "cadence": ("What kind of cadence ends this progression (authentic/perfect, "
                "deceptive, half, plagal), and what chord does it resolve to?"),
    "modulation": ("Does the harmony stay in one key throughout, or modulate to a new "
                   "key partway through? If it modulates, is the new key major or minor?"),
    "structure": ("Does the third section return to the same material as the first "
                  "section, or introduce something new?"),
}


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


def run():
    items = json.loads(MANIFEST.read_text())
    model, processor, _ = load_qwen_omni_for_training()
    model.eval()

    OUT.parent.mkdir(parents=True, exist_ok=True)
    results = json.loads(OUT.read_text()) if OUT.exists() else {}

    for it in items:
        iid = it["item_id"]
        if iid in results:
            continue
        q = QUESTION[it["phenomenon"]]
        audio_path = EXP_ROOT / it["audio"]
        absent = generate(processor, model, q, audio_path=None)
        present = generate(processor, model, q, audio_path=audio_path)
        results[iid] = {
            "item": it, "question": q,
            "audio_absent": absent, "correct_audio": present,
        }
        print(f"[{iid}] ({it['phenomenon']}/{it['subtype']})")
        print(f"  GT: {it['ground_truth']}")
        print(f"  absent : {absent[:150]}")
        print(f"  audio  : {present[:150]}")
        print()
        OUT.write_text(json.dumps(results, indent=2))  # write after every item

    print(f"wrote {OUT}  ({len(results)} items)")


if __name__ == "__main__":
    run()
