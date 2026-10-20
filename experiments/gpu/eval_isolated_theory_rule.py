"""Isolated theory-rule check (2026-08-28), per user request: the scale/mode
compound test showed the model correctly quoting the tool's real content
(a raised 4th is present) and then concluding "C major, not Lydian" --
backwards, since a raised 4th IS the definition of Lydian. Before calling
that a pure reasoning failure, we need to rule out that it's actually a
KNOWLEDGE failure -- does it even have the rule right, in isolation, with
no audio, no compound task, no tool report to (mis)read?

Text-only, no audio, no GPU-heavy pipeline beyond loading the model once.
Five framings of the same underlying fact, to avoid trusting a single
wording:
  1. Direct application, same framing as the original failure (notes given).
  2. Multiple choice (removes free-text scoring ambiguity).
  3. Reverse direction (asks for the defining difference, not the label).
  4. General knowledge framing (no notes/scale given at all).
  5. Same rule, different key (G instead of C) -- rules out C-specific memorization.

  python gpu/eval_isolated_theory_rule.py
"""
import json
import sys
from pathlib import Path

import torch

GPU_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(GPU_DIR)); sys.path.insert(0, str(GPU_DIR.parent))
from musicprobe.config import RESULTS_ROOT  # noqa: E402
from train_track_d import load_qwen_omni_for_training  # noqa: E402

QUESTIONS = [
    ("direct_application_C",
     "A scale contains the notes C, D, E, F#, G, A, B -- that is, a major "
     "scale with the 4th degree raised by a semitone. What is this "
     "scale/mode called? Answer in one word or short phrase, then briefly "
     "explain why."),
    ("multiple_choice",
     "Which of the following modes has a raised 4th scale degree compared "
     "to the major (Ionian) scale?\n"
     "A) Lydian\nB) Mixolydian\nC) Dorian\nD) Phrygian\n"
     "Answer with just the letter and the mode name."),
    ("reverse_direction",
     "What is the single defining interval difference between C Lydian "
     "and C major (Ionian)? Answer in one sentence."),
    ("general_knowledge",
     "In music theory, what does a 'raised 4th' scale degree indicate "
     "about a scale's mode? Answer in one sentence."),
    ("direct_application_G",
     "A scale contains the notes G, A, B, C#, D, E, F# -- that is, a major "
     "scale with the 4th degree raised by a semitone. What is this "
     "scale/mode called? Answer in one word or short phrase, then briefly "
     "explain why."),
]


def generate(processor, model, prompt, max_new_tokens=150):
    conversation = [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
    inputs = processor.apply_chat_template(conversation, add_generation_prompt=True,
                                           tokenize=True, return_dict=True,
                                           return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                             return_audio=False)
    if isinstance(out, tuple):
        out = out[0]
    out = out[:, inputs["input_ids"].shape[1]:]
    return processor.batch_decode(out, skip_special_tokens=True)[0]


def run():
    model, processor, _ = load_qwen_omni_for_training()
    model.eval()

    results = {}
    for name, question in QUESTIONS:
        print(f"=== {name} ===")
        response = generate(processor, model, question)
        print(response)
        print()
        results[name] = {"question": question, "response": response}

    out_path = RESULTS_ROOT / "isolated_theory_rule.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    run()
