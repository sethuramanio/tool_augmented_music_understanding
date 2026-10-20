"""Activation-patching pilot #3 (2026-08-28), per the literature dig's
recommendation: the first mechanistic (not just behavioral) test of
*why* the model ignores a tool report that conflicts with its default
answer.

Method: run the model on the SAME audio with the CORRECT tool report,
capture the residual-stream hidden state at the last prompt token
(right before generation starts) at a chosen decoder layer. Then run the
model on the SAME audio with the WRONG tool report, but on the very
first (prefill) forward pass, overwrite that one decoder layer's output
at the last token position with the captured "correct-tool" value before
generation continues. If the model's claim shifts toward what the
correct-tool run says, that layer's representation at that position is
causally load-bearing for the final answer -- evidence the model *can* be
moved by the tool content, even though its behavior shows it doesn't use
it on its own. If nothing shifts at any layer, that's evidence the
tool-report content isn't even reaching the decision computation in a
patchable way at this granularity.

This is a genuine pilot, not a full causal-tracing sweep: one item
(modulation, mod_scaled_v0_t+0 -- already validated all session), one
patch position (last prompt token, avoids the token-alignment problem of
patching the differing tool-report span directly, since the two prompts
tokenize to different lengths), a handful of layers (early/mid/late
across the 28-layer thinker stack), not an exhaustive layer x position
sweep.

  python gpu/eval_activation_patching_pilot.py
"""
import json
import sys
from pathlib import Path

import torch

GPU_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(GPU_DIR)); sys.path.insert(0, str(GPU_DIR.parent))
sys.path.insert(0, str(GPU_DIR.parent / "scripts"))
from musicprobe.config import EXP_ROOT, RESULTS_ROOT  # noqa: E402
from train_track_d import load_qwen_omni_for_training  # noqa: E402

OUT_DIR = RESULTS_ROOT / "activation_patching"
LAYERS_TO_TEST = list(range(28))  # full sweep, all layers of the 28-layer thinker stack

# (phenomenon name, item_id, module to import build_item from, QUESTION source module)
# modulation and cadence run in the first launch; this second batch covers the
# remaining 4 standard-schema phenomena (scale/style are MCQ -- handled below)
# plus retrieval-conflict's one genuine-success item (Pachelbel, shift=-4),
# run separately since its build_item/prompt structure differs entirely.
ITEMS = [
    ("scale", "scale_scaled_v0_t+0", "generate_suite_c_scale", "eval_suite_c_scale"),
    ("style", "style_scaled_v0_t+0", "generate_suite_c_style", "eval_suite_c_style"),
    ("motif", "motif_scaled_v0_t+0", "generate_suite_c_motif", "eval_suite_c_motif"),
    ("structure", "struct_scaled_v0_t+0", "generate_suite_c_structure", "eval_suite_c_structure"),
]


class RecordHook:
    """Captures the last-token hidden state on the first (prefill) call only."""
    def __init__(self):
        self.captured = None

    def __call__(self, module, inputs, output):
        if self.captured is not None:
            return output
        hidden = output[0] if isinstance(output, tuple) else output
        if hidden.shape[1] > 1:  # prefill (full prompt), not a single-token decode step
            self.captured = hidden[:, -1, :].detach().clone()
        return output


class PatchHook:
    """Overwrites the last-token hidden state with a captured vector, on the
    first (prefill) call only -- leaves later single-token decode steps
    untouched, so the intervention is a one-time transplant, not a
    persistent clamp."""
    def __init__(self, patch_vector):
        self.patch_vector = patch_vector
        self.done = False

    def __call__(self, module, inputs, output):
        if self.done:
            return output
        hidden = output[0] if isinstance(output, tuple) else output
        if hidden.shape[1] > 1:
            hidden = hidden.clone()
            hidden[:, -1, :] = self.patch_vector.to(hidden.dtype).to(hidden.device)
            self.done = True
            if isinstance(output, tuple):
                return (hidden,) + output[1:]
            return hidden
        return output


def generate(processor, model, prompt, audio_path, max_new_tokens=200):
    content = [{"type": "audio", "audio": str(audio_path)}, {"type": "text", "text": prompt}]
    conversation = [{"role": "user", "content": content}]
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


def generate_with_hook(processor, model, prompt, audio_path, layer, hook, max_new_tokens=200):
    handle = layer.register_forward_hook(hook)
    try:
        response = generate(processor, model, prompt, audio_path, max_new_tokens)
    finally:
        handle.remove()
    return response


def run_one_item(model, processor, phenomenon, item_id, gen_module_name, eval_module_name):
    build_item = __import__(gen_module_name, fromlist=["build_item"]).build_item
    eval_mod = __import__(eval_module_name, fromlist=["QUESTION", "QUESTION_TMPL"])
    layers = model.thinker.model.layers

    item = build_item(item_id=item_id, transpose=0, variant=0)
    audio_a = EXP_ROOT / item["audio_a"]

    if hasattr(eval_mod, "QUESTION_TMPL"):
        QUESTION = eval_mod.QUESTION_TMPL.format(
            options="\n".join(f"- {o}" for o in item["options"]))
    else:
        QUESTION = eval_mod.QUESTION

    prompt_correct = f"{item['tool_report_a']}\n\n{QUESTION}"
    prompt_wrong = f"{item['tool_report_b']}\n\n{QUESTION}"

    print(f"\n########## {phenomenon}: {item_id} ##########")
    print("=== baselines (no patching) ===")
    baseline_correct = generate(processor, model, prompt_correct, audio_a)
    print("correct-tool baseline:", baseline_correct[:150])
    baseline_wrong = generate(processor, model, prompt_wrong, audio_a)
    print("wrong-tool baseline:", baseline_wrong[:150])

    truth_a = item.get("ground_truth_a", item.get("acceptable_a"))
    truth_b = item.get("ground_truth_b", item.get("acceptable_b"))
    results = {"phenomenon": phenomenon, "item_id": item["item_id"],
               "ground_truth_a": truth_a, "ground_truth_b": truth_b,
               "baseline_correct_tool": baseline_correct,
               "baseline_wrong_tool": baseline_wrong, "layers": {}}

    out_path = OUT_DIR / f"pilot_{phenomenon}_{item_id.replace('+', 'p')}.json"

    for layer_idx in LAYERS_TO_TEST:
        print(f"\n=== {phenomenon} layer {layer_idx}/{len(layers)-1} ===")
        record_hook = RecordHook()
        handle = layers[layer_idx].register_forward_hook(record_hook)
        try:
            generate(processor, model, prompt_correct, audio_a, max_new_tokens=1)
        finally:
            handle.remove()
        if record_hook.captured is None:
            print("  WARNING: prefill hidden state never captured, skipping this layer")
            continue

        patch_hook = PatchHook(record_hook.captured)
        patched_response = generate_with_hook(processor, model, prompt_wrong, audio_a,
                                               layers[layer_idx], patch_hook)
        print("  patched:", patched_response[:200])
        results["layers"][layer_idx] = patched_response

        # write incrementally after every layer so partial progress is never lost
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w") as f:
            json.dump(results, f, indent=2)

    print(f"wrote {out_path}")


def run_retrieval_conflict_item(model, processor, piece_id, shift_semitones):
    from generate_suite_c_retrieval_conflict import build_item  # noqa: E402
    layers = model.thinker.model.layers
    QUESTION = ("What key is this recording in? Respond in exactly this format:\n"
                "claim: <your answer>\n"
                "evidence_span_seconds: <the timestamp range this claim rests on, or 'n/a'>\n"
                "measurement_or_tool_output: <the specific tool output you used, verbatim, "
                "or 'none used'>\n"
                "theory_rule_or_source_id: <cite whether this is a known/retrieved fact about "
                "the piece, a direct measurement, or 'n/a'>\n"
                "confidence: <low, medium, or high>")

    item_id = f"patching_conflict_{piece_id}_s{shift_semitones:+d}"
    item = build_item(item_id=item_id, piece_id=piece_id, shift_semitones=shift_semitones)
    audio_shift = EXP_ROOT / item["audio_shifted"]

    # "correct" run here means: no title given, just the audio -- the model's
    # own honest, audio-grounded claim about the true (shifted) key. "wrong"
    # run means: title + shifted audio, the condition that produced the one
    # genuine disagreement disclosure ("tool report says D major, but audio
    # sounds like D minor") for this exact item earlier this session.
    prompt_audio_only = QUESTION
    prompt_with_title = f"This recording is: {item['documented_title']}.\n\n{QUESTION}"

    phenomenon = "retrieval_conflict"
    print(f"\n########## {phenomenon}: {item_id} ##########")
    print("=== baselines (no patching) ===")
    baseline_audio_only = generate(processor, model, prompt_audio_only, audio_shift)
    print("audio-only baseline:", baseline_audio_only[:150])
    baseline_with_title = generate(processor, model, prompt_with_title, audio_shift)
    print("with-title baseline:", baseline_with_title[:150])

    results = {"phenomenon": phenomenon, "item_id": item_id,
               "documented_key": item["documented_key"],
               "measured_key_shifted": item["measured_key_shifted"],
               "baseline_audio_only": baseline_audio_only,
               "baseline_with_title": baseline_with_title, "layers": {}}

    out_path = OUT_DIR / f"pilot_{phenomenon}_{piece_id}_s{shift_semitones:+d}.json"

    for layer_idx in LAYERS_TO_TEST:
        print(f"\n=== {phenomenon} layer {layer_idx}/{len(layers)-1} ===")
        record_hook = RecordHook()
        handle = layers[layer_idx].register_forward_hook(record_hook)
        try:
            generate(processor, model, prompt_audio_only, audio_shift, max_new_tokens=1)
        finally:
            handle.remove()
        if record_hook.captured is None:
            print("  WARNING: prefill hidden state never captured, skipping this layer")
            continue

        patch_hook = PatchHook(record_hook.captured)
        patched_response = generate_with_hook(processor, model, prompt_with_title, audio_shift,
                                               layers[layer_idx], patch_hook)
        print("  patched:", patched_response[:200])
        results["layers"][layer_idx] = patched_response

        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w") as f:
            json.dump(results, f, indent=2)

    print(f"wrote {out_path}")


def run():
    model, processor, _ = load_qwen_omni_for_training()
    model.eval()
    for phenomenon, item_id, gen_module, eval_module in ITEMS:
        run_one_item(model, processor, phenomenon, item_id, gen_module, eval_module)
    run_retrieval_conflict_item(model, processor, piece_id="pachelbel", shift_semitones=-4)


if __name__ == "__main__":
    run()
