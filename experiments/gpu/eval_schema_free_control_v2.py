"""Schema-free control, extended to the 4 remaining phenomena (2026-09-04).

`eval_schema_free_control.py` only ever covered modulation + style. Prompted
by a direct question during review: the `structure` "integration failure"
(perceive OK, read-back OK, still wrong) turns out to be wrong EVEN WITH NO
TOOL REPORT AT ALL when the compound schema-formatted question is used
(`correct_audio`, no report, still fails) -- while the plain-language
perceive probe on the identical audio gets it right. That means the schema/
question-form itself, not audio+report integration specifically, may be
doing some or all of the work. This re-runs cadence, motif, scale, structure
(modulation already done in v1) with the SAME analytical question, same 5
conditions, MINUS the "claim: / evidence_span_seconds: / ..." scaffold --
directly comparable to the schema numbers in RUNDOWN §5.1/§5.2.

Qwen2.5-Omni only. If the fixed-default / no-swap-sensitivity pattern
persists schema-free -> the schema was just a measurement instrument,
finding stands as "integration failure." If it goes away (esp. for
structure's correct_audio) -> the mechanism is (also/instead) about the
answer-schema format, not evidence integration -- reframe needed.

  python gpu/eval_schema_free_control_v2.py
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
from generate_suite_c_cadence import build_item as build_cadence  # noqa: E402
from generate_suite_c_scale import build_item as build_scale  # noqa: E402
from generate_suite_c_motif import build_item as build_motif  # noqa: E402
from generate_suite_c_structure import build_item as build_structure  # noqa: E402

# natural-language only -- the SAME question the schema conditions ask,
# minus the "Respond in exactly this format: claim: / ..." scaffold.
QUESTIONS = {
    "cadence": lambda item: ("How does this short progression end -- what kind of cadence "
                              "is it, and what chord does it resolve to?"),
    "scale": lambda item: ("Which of the following best describes the scale/mode this "
                            "melody uses?\n" + "\n".join(f"- {o}" for o in item["options"])),
    "motif": lambda item: ("You'll hear a short phrase, a pause, then a second phrase. Is "
                            "the second phrase the same melodic idea as the first, just "
                            "shifted higher or lower (transposed) -- or is something about "
                            "it actually different?"),
    "structure": lambda item: ("This piece has three sections. Does the third section "
                                "return to the same material as the first section, or does "
                                "it introduce something new?"),
}
BUILDERS = {"cadence": build_cadence, "scale": build_scale, "motif": build_motif,
            "structure": build_structure}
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
    for kind, qfn in QUESTIONS.items():
        build = BUILDERS[kind]
        for v, t in ITEMS:
            item_id = f"{kind[:4]}_nfschema_v{v}_t{t:+d}"
            out_path = RESULTS_ROOT / "suite_c" / f"{kind}_{item_id}_schemafree.json"
            if out_path.exists():
                continue
            item = build(item_id=item_id, transpose=t, variant=v)
            q = qfn(item)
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
    print("SCHEMA-FREE CONTROL V2 DONE", flush=True)


if __name__ == "__main__":
    main()
