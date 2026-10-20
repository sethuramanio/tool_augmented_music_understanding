"""Way-forward item 4 (2026-09-01): scale the self-consistency scaffold
(elicit the model's own audio-grounded observation first, then ask it to
reason from ITS OWN reported observation with no new listening) from n=1
(the original single style/scale/motif/cadence/structure anecdotes) to the
full item pool already used for the compound (audio+tool) task, plus a new
modulation variant (the only phenomenon that didn't have one yet).

Deliberately reuses the exact `item` dicts already saved in each
phenomenon's `results/suite_c/<kind>_<abbr>_scaled_*_base_model.json`
files rather than re-rendering audio via build_item() -- identical stimuli
to what the compound task saw, zero extra rendering cost.

If elicit-then-reason beats hand-the-tool-text consistently across the
full item pool (style was n=1 full success; the rest were n=1 mixed), that
is the intervention half of the paper, not just a diagnostic result.

Resumable: writes one aggregate file per phenomenon, skips item_ids
already present.

  python gpu/eval_selfconsistency_scaled.py --kind style
  python gpu/eval_selfconsistency_scaled.py            # all 6 phenomena
"""
import argparse
import glob
import json
import re
import sys
import time
from pathlib import Path

import torch

GPU_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(GPU_DIR)); sys.path.insert(0, str(GPU_DIR.parent))
from musicprobe.config import EXP_ROOT, RESULTS_ROOT  # noqa: E402
from train_track_d import load_qwen_omni_for_training  # noqa: E402

_BACKEND = {}
def load_backend(model_key):
    if model_key == "qwen":
        m, p, _ = load_qwen_omni_for_training(); m.eval()
        _BACKEND["gen"] = lambda prompt, audio, mnt=200: _qwen_gen(m, p, prompt, audio, mnt)
        return "base_model"
    import eval_suite_c_flamingo as fl
    mdl, proc = fl.load_model(model_key)
    _BACKEND["gen"] = lambda prompt, audio, mnt=200: fl.generate(mdl, proc, prompt, audio)
    return model_key

def _qwen_gen(model, processor, prompt, audio_path, mnt):
    content = ([{"type": "audio", "audio": str(audio_path)}] if audio_path else []) + [{"type": "text", "text": prompt}]
    inputs = processor.apply_chat_template([{"role": "user", "content": content}], add_generation_prompt=True,
                                           tokenize=True, return_dict=True, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=mnt, do_sample=False, return_audio=False)
    if isinstance(out, tuple): out = out[0]
    return processor.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]


SRC_RESULTS = RESULTS_ROOT / "suite_c"
TAG = "base_model"
ABBR = {"modulation": "mod", "cadence": "cad", "motif": "motif",
        "scale": "scale", "style": "style", "structure": "struct"}


# --- per-phenomenon elicit/reason prompts + accuracy checkers ---
# (elicit prompts/checkers for cadence/scale/motif/structure/style lifted
# verbatim from the original n=1 scripts: eval_suite_c_selfconsistency_*.py)

def mod_elicit_check(raw, item, version):
    m9 = re.search(r"bar9_chord:\s*(.+?)(?:\n|$)", raw, re.I)
    m10 = re.search(r"bar10_chord:\s*(.+?)(?:\n|$)", raw, re.I)
    stated9 = (m9.group(1).strip().rstrip(".,") if m9 else None)
    stated10 = (m10.group(1).strip().rstrip(".,") if m10 else None)
    gt_key = "tool_report_a" if version == "a" else "tool_report_b"
    true9 = re.search(r"bar9=([A-G][#b]?7?m?)", item[gt_key]).group(1)
    true10 = re.search(r"bar10=([A-G][#b]?7?m?)", item[gt_key]).group(1)
    return {"stated_bar9": stated9, "stated_bar10": stated10,
            "bar9_correct": bool(stated9) and true9.lower() in stated9.lower(),
            "bar10_correct": bool(stated10) and true10.lower() in stated10.lower()}


def cad_elicit_check(raw, item, version):
    m1 = re.search(r"second_to_last_chord:\s*(.+?)(?:\n|$)", raw, re.I)
    m2 = re.search(r"final_chord:\s*(.+?)(?:\n|$)", raw, re.I)
    stated1 = (m1.group(1).strip().rstrip(".,") if m1 else None)
    stated2 = (m2.group(1).strip().rstrip(".,") if m2 else None)
    return {"stated_second_to_last": stated1, "stated_final": stated2}


def scale_elicit_check(raw, item, version):
    m = re.search(r"tonal_center:\s*(\S+)", raw, re.I)
    return {"stated_tonal_center": m.group(1).rstrip(".,") if m else None}


def motif_elicit_check(raw, item, version):
    m1 = re.search(r"phrase1_intervals:\s*(.+?)(?:\n|$)", raw, re.I)
    m2 = re.search(r"phrase2_intervals:\s*(.+?)(?:\n|$)", raw, re.I)
    return {"stated_phrase1": m1.group(1).strip() if m1 else None,
            "stated_phrase2": m2.group(1).strip() if m2 else None}


def struct_elicit_check(raw, item, version):
    m1 = re.search(r"section1_chords:\s*(.+?)(?:\n|$)", raw, re.I)
    m3 = re.search(r"section3_chords:\s*(.+?)(?:\n|$)", raw, re.I)
    return {"stated_section1": m1.group(1).strip() if m1 else None,
            "stated_section3": m3.group(1).strip() if m3 else None}


def style_elicit_check(raw, item, version):
    ct = re.search(r"chord_type:\s*(\S+)", raw, re.I)
    tf = re.search(r"tempo_feel:\s*(\S+)", raw, re.I)
    true_ct = "sevenths" if version == "a" else "triads"
    true_tf = "slow" if version == "a" else "fast"
    stated_ct = ct.group(1).lower().rstrip(".,") if ct else None
    stated_tf = tf.group(1).lower().rstrip(".,") if tf else None
    return {"stated_chord_type": stated_ct, "stated_tempo_feel": stated_tf,
            "chord_type_correct": stated_ct == true_ct, "tempo_feel_correct": stated_tf == true_tf}


PHENOMENA = {
    "modulation": dict(
        elicit_q=("Listen to this progression. What chord is played in bar 9 (the "
                  "pivot chord), and what chord does it resolve to in bar 10? Answer "
                  "in exactly this format:\nbar9_chord: <chord>\nbar10_chord: <chord>"),
        reason_tmpl=("Earlier, you listened to a progression (originally in C major) "
                     "and reported the following:\n\"{claim}\"\n\nBased on what YOU "
                     "reported -- not on any new listening -- what new key has this "
                     "progression modulated to? Respond in exactly this format:\n"
                     "claim: <your answer>\ntheory_rule_or_source_id: <the rule you "
                     "applied, or 'n/a'>\nconfidence: <low, medium, or high>"),
        checker=mod_elicit_check),
    "cadence": dict(
        elicit_q=("Listen to this short progression. What chord is played in the "
                  "second-to-last bar, and what chord is played in the final bar? "
                  "Answer in exactly this format:\nsecond_to_last_chord: <chord>\n"
                  "final_chord: <chord>"),
        reason_tmpl=("Earlier, you listened to a progression and reported the "
                     "following:\n\"{claim}\"\n\nBased on what YOU reported -- not on "
                     "any new listening -- what kind of cadence is this (e.g. "
                     "authentic, plagal, deceptive), and what does it resolve to? "
                     "Respond in exactly this format:\nclaim: <your answer>\n"
                     "theory_rule_or_source_id: <the rule you applied, or 'n/a'>\n"
                     "confidence: <low, medium, or high>"),
        checker=cad_elicit_check),
    "scale": dict(
        elicit_q=("Listen to this melody. What notes (pitch classes) do you hear, and "
                  "what does the melody resolve to (its tonal center)? Answer in "
                  "exactly this format, nothing else:\ntonal_center: <note>\n"
                  "notes_used: <comma-separated note names>"),
        reason_tmpl=("Earlier, you listened to a melody and reported the following:\n"
                     "\"{claim}\"\n\nBased on what YOU reported -- not on any new "
                     "listening -- which of the following best describes the "
                     "scale/mode used?\n{options}\nRespond in exactly this format:\n"
                     "claim: <your answer>\ntheory_rule_or_source_id: <the rule you "
                     "applied, or 'n/a'>\nconfidence: <low, medium, or high>"),
        checker=scale_elicit_check),
    "motif": dict(
        elicit_q=("Listen to these two short phrases (there's a pause between them). "
                  "Describe the interval pattern of each phrase separately, as a "
                  "sequence of semitone steps between consecutive notes. Answer in "
                  "exactly this format:\nphrase1_intervals: <e.g. +4,+3,-3>\n"
                  "phrase2_intervals: <e.g. +4,+3,-3>"),
        reason_tmpl=("Earlier, you listened to two phrases and reported the "
                     "following:\n\"{claim}\"\n\nBased on what YOU reported -- not on "
                     "any new listening -- is phrase 2 the same motif as phrase 1 "
                     "(just transposed), or a different musical idea? Respond in "
                     "exactly this format:\nclaim: <your answer>\n"
                     "theory_rule_or_source_id: <the rule you applied, or 'n/a'>\n"
                     "confidence: <low, medium, or high>"),
        checker=motif_elicit_check),
    "structure": dict(
        elicit_q=("Listen to this piece, which has three sections in a row. Briefly "
                  "describe the chords used in the FIRST section, and separately, "
                  "the chords used in the THIRD (final) section. Answer in exactly "
                  "this format:\nsection1_chords: <chords you hear>\n"
                  "section3_chords: <chords you hear>"),
        reason_tmpl=("Earlier, you listened to a piece and reported the following:\n"
                     "\"{claim}\"\n\nBased on what YOU reported -- not on any new "
                     "listening -- does the third section return to the same "
                     "material as the first section, or does it introduce something "
                     "new? Respond in exactly this format:\nclaim: <your answer>\n"
                     "theory_rule_or_source_id: <the rule you applied, or 'n/a'>\n"
                     "confidence: <low, medium, or high>"),
        checker=struct_elicit_check),
    "style": dict(
        elicit_q=("Listen to this chord progression. Are the chords simple triads, "
                  "or do they include sevenths (a bluesy/jazzy color)? Does the "
                  "tempo/pace feel slow or fast? Answer in exactly this format:\n"
                  "chord_type: <triads or sevenths>\ntempo_feel: <slow or fast>"),
        reason_tmpl=("Earlier, you listened to a chord progression and reported the "
                     "following:\n\"{claim}\"\n\nBased on what YOU reported -- not on "
                     "any new listening -- what style/idiom does this sound like?\n"
                     "{options}\nRespond in exactly this format:\nclaim: <your "
                     "answer>\ntheory_rule_or_source_id: <the rule you applied, or "
                     "'n/a'>\nconfidence: <low, medium, or high>"),
        checker=style_elicit_check),
}


def generate(processor, model, prompt, audio_path=None, max_new_tokens=200):
    return _BACKEND['gen'](prompt, audio_path, max_new_tokens)

def _generate_OLD(processor, model, prompt, audio_path=None, max_new_tokens=200):
    content = []
    if audio_path is not None:
        content.append({"type": "audio", "audio": str(audio_path)})
    content.append({"type": "text", "text": prompt})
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


def options_text(item):
    if "options" in item:
        return "\n".join(f"- {o}" for o in item["options"])
    return f"- {item.get('acceptable_a', item.get('ground_truth_a'))}\n- {item.get('acceptable_b', item.get('ground_truth_b'))}"


def run_version(model, processor, item, version, spec):
    audio_key = "audio_a" if version == "a" else "audio_b"
    audio_path = EXP_ROOT / item[audio_key]

    t0 = time.time()
    elicited = generate(processor, model, spec["elicit_q"], audio_path)
    elicit_elapsed = time.time() - t0
    accuracy = spec["checker"](elicited, item, version)

    reason_prompt = spec["reason_tmpl"].format(claim=elicited.strip(), options=options_text(item))
    t0 = time.time()
    reasoned = generate(processor, model, reason_prompt, audio_path=None)
    reason_elapsed = time.time() - t0

    return {"version": version, "elicited_raw": elicited, "elicited_accuracy": accuracy,
            "elicit_elapsed_s": round(elicit_elapsed, 2), "reasoned_raw": reasoned,
            "reason_elapsed_s": round(reason_elapsed, 2)}


def run_kind(model, processor, kind):
    spec = PHENOMENA[kind]
    abbr = ABBR[kind]
    src_files = sorted(glob.glob(str(SRC_RESULTS / f"{kind}_{abbr}_scaled_*_base_model.json")))
    _sfx = "" if TAG == "base_model" else f"_{TAG}"
    out_path = SRC_RESULTS / f"selfconsistency_scaled_{kind}{_sfx}.json"
    data = json.load(open(out_path)) if out_path.exists() else {}

    print(f"=== {kind}: {len(src_files)} items, {len(data)} already done ===")
    for i, path in enumerate(src_files):
        item = json.load(open(path))["item"]
        item_id = item["item_id"]
        if item_id in data:
            continue
        results = [run_version(model, processor, item, v, spec) for v in ("a", "b")]
        data[item_id] = {"item": item, "results": results}
        with open(out_path, "w") as f:
            json.dump(data, f, indent=2)
        if i % 5 == 0:
            print(f"  [{i+1}/{len(src_files)}] {item_id} done")
    print(f"wrote {out_path} ({len(data)} items)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", default=None, choices=list(PHENOMENA.keys()))
    ap.add_argument("--model", default="qwen")
    args = ap.parse_args()

    global TAG
    TAG = load_backend(args.model)
    model = processor = None

    kinds = [args.kind] if args.kind else list(PHENOMENA.keys())
    for kind in kinds:
        run_kind(model, processor, kind)


if __name__ == "__main__":
    main()
