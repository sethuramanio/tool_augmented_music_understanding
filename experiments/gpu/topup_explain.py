"""Top-up the 2 'explain your working' conditions onto existing Suite C
result files (2026-09-03), without re-running the whole battery.

For each results/suite_c/{kind}_{item}_{tag}.json that already has
audio_plus_tool but not tool_explain_correct, rebuild the item, construct
the explain prompts (audio+tool + an explicit "explain what you read from
the tool, what you heard, how you combined them"), generate, append.

  python gpu/topup_explain.py --model qwen
  python gpu/topup_explain.py --model music_flamingo
  python gpu/topup_explain.py --model af3
  python gpu/topup_explain.py --model gemini-2.5-flash
"""
import argparse
import glob
import json
import sys
import time
from pathlib import Path

GPU_DIR = Path(__file__).resolve().parent
EXP_ROOT = GPU_DIR.parent
sys.path.insert(0, str(GPU_DIR)); sys.path.insert(0, str(GPU_DIR.parent))
sys.path.insert(0, str(GPU_DIR.parent / "scripts"))
from musicprobe.config import EXP_ROOT as ER, RESULTS_ROOT  # noqa: E402
from musicprobe.suite_c_probes import add_probe_conditions  # noqa: E402

GEN = {"cadence": "generate_suite_c_cadence", "modulation": "generate_suite_c_modulation",
       "motif": "generate_suite_c_motif", "scale": "generate_suite_c_scale",
       "structure": "generate_suite_c_structure", "style": "generate_suite_c_style"}
TAGS = {"qwen": "base_model", "music_flamingo": "music_flamingo", "af3": "af3"}


def get_gen(model):
    if model == "qwen":
        from train_track_d import load_qwen_omni_for_training
        import torch
        m, p, _ = load_qwen_omni_for_training(); m.eval()

        def g(prompt, audio):
            content = ([{"type": "audio", "audio": str(audio)}] if audio else []) + [{"type": "text", "text": prompt}]
            inp = p.apply_chat_template([{"role": "user", "content": content}], add_generation_prompt=True,
                                        tokenize=True, return_dict=True, return_tensors="pt").to(m.device)
            with torch.no_grad():
                out = m.generate(**inp, max_new_tokens=300, do_sample=False, return_audio=False)
            if isinstance(out, tuple):
                out = out[0]
            return p.batch_decode(out[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)[0]
        return g, "base_model"
    if model.startswith("gemini"):
        import eval_gemini_suite_c as gm
        gm.MODEL = model
        return (lambda prompt, audio: gm.call_gemini(None, None, prompt, Path(audio) if audio else None)), \
               model.replace("gemini-", "gemini").replace(".", "").replace("-", "")
    import eval_suite_c_flamingo as fl
    mdl, proc = fl.load_model(model)
    return (lambda prompt, audio: fl.generate(mdl, proc, prompt, audio)), model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    a = ap.parse_args()
    tag = TAGS.get(a.model, a.model.replace("gemini-", "gemini").replace(".", "").replace("-", ""))
    gdir = RESULTS_ROOT / ("suite_c_gemini" if a.model.startswith("gemini") else "suite_c")
    gen, tag = get_gen(a.model)

    files = sorted(glob.glob(str(RESULTS_ROOT / "suite_c" / f"*scaled*_base_model.json")))
    n = 0
    for bf in files:
        kind = Path(bf).name.split("_")[0]
        if kind not in GEN:
            continue
        item_id = Path(bf).name.replace(f"{kind}_", "", 1).replace("_base_model.json", "")
        target = gdir / f"{kind}_{item_id}_{tag}.json"
        if not target.exists():
            continue
        d = json.load(open(target))
        have = {r["condition"] for r in d["results"]}
        if "tool_explain_correct" in have and "tool_explain_wrong" in have:
            continue
        # use the item dict already saved in the target file -- it has
        # audio_a/b + tool_report_a/b + ground_truth_a/b; no re-render needed
        item = d["item"]
        audio_a = ER / item["audio_a"]
        conds = {"audio_plus_tool": {"prompt": None, "audio": audio_a},
                 "audio_plus_wrong_tool": {"prompt": None, "audio": audio_a}}
        # reuse the exact analytical prompt from the existing file
        qref = next((r["prompt"] for r in d["results"] if r["condition"] == "audio_plus_tool"), None)
        qwrong = next((r["prompt"] for r in d["results"] if r["condition"] == "audio_plus_wrong_tool"), None)
        if not qref or not qwrong:
            continue
        conds["audio_plus_tool"]["prompt"] = qref
        conds["audio_plus_wrong_tool"]["prompt"] = qwrong
        add_probe_conditions(kind, item, conds, audio_a, ER / item["audio_b"])  # adds tool_explain_*
        for cn in ("tool_explain_correct", "tool_explain_wrong"):
            if cn in have:
                continue
            t0 = time.time()
            try:
                resp = gen(conds[cn]["prompt"], conds[cn]["audio"])
            except Exception as e:
                resp = f"[GENERATION ERROR: {e!r}]"
            d["results"].append({"condition": cn, "prompt": conds[cn]["prompt"],
                                 "audio": str(conds[cn]["audio"]), "raw_response": resp,
                                 "elapsed_s": round(time.time() - t0, 2)})
        json.dump(d, open(target, "w"), indent=2)
        n += 1
        if n % 20 == 0:
            print(f"  {n} files topped up", flush=True)
    print(f"done: {n} files -> {tag}")


if __name__ == "__main__":
    main()
