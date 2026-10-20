"""Basic mechanistic probe (2026-09-12, revised same day): does the LM pay
LESS attention to the actual audio when the text handed to it is already a
stated verdict (F1), versus a raw measurement requiring a derivation step
(F4)?

REVISION NOTE: the first version of this script only compared F1 vs F4's
raw attn_audio_frac to each other. That is not enough on its own -- attention
magnitude is not a validated proxy for "how much the model used the audio."
A model could genuinely need only 10% of its attention mass on audio tokens
to fully succeed at the task; without a reference point for what a SUCCESSFUL
pass looks like, no raw frac number (10%, 40%, whatever) means anything by
itself. Two calibration points were added to fix this, both using data the
script already collects or can collect for free:
  (1) AUDIO_ONLY_REF condition -- no report at all, just audio + the bare
      question. This is the same condition as the paper's existing
      perception probe (Method's "Conditions and probes"), which for Qwen on
      structure scores 100% (60/60) -- i.e. a verified, successful,
      audio-only pass. Its attn_audio_frac is the "what does it look like
      when the model actually succeeds from audio alone" reference. Compare
      F1/F4's attention to THIS, not to each other in isolation.
  (2) correct-vs-incorrect split WITHIN each format. Every generation is
      already scored (is_correct), so the summary also reports mean
      attn_audio_frac separately for the generations that got the item right
      vs wrong, per format. If attention looks the same regardless of
      whether the model got the answer right, attention magnitude isn't
      tracking task success at all in this setup -- important to know before
      leaning on it as evidence of anything.

None of the three possible readings below is assumed going in -- report
whichever the numbers actually show, calibrated against (1) and broken down
by (2):
  F1 frac << reference frac   -> once handed a verdict, the model
                                 disengages from the audio.
  F1 frac ~= reference frac   -> attention to audio is unaffected by
                                 format; the failure is downstream of
                                 perception, not reduced audio engagement.
  F4 frac >= reference frac, F4 still wrong -> the strongest version of
                                 "perceives but won't derive": it looks at
                                 the audio as much as a successful pass
                                 does, and still fails.

This is still deliberately narrow -- NOT the full "linear probes /
activation patching" mechanistic follow-up flagged as future work in the
paper's Discussion section, and attention is still not a fully validated
usage signal even with these two calibrations. Report it as a basic,
suggestive probe, not as proof.

Reuses the exact eager-attention diagnostic already built and hardened in
attention_audio.py (same model class, same audio_token_id detection, same
assert_eager_attention hard-fail -- that assert caught a real silent bug
before: some transformers versions fall back to sdpa and silently return
wrong/absent attentions). Do not weaken or skip that assert.

Qwen2.5-Omni only (the only open-weight model this repo can extract
attention from without new per-architecture loader work -- see
attention_audio.py's PREPARERS). Uses Qwen/Qwen2.5-Omni-7B directly via
transformers, NOT train_track_d.load_qwen_omni_for_training (that loader
does not force eager attention and is not safe for this).

F1/F4 reuse the EXACT prompts and audio paths already scored in
results/format_sweep/*_base_model.json, so accuracy and attention come from
directly comparable inputs. AUDIO_ONLY_REF is a new prompt (QUESTION[phenom]
alone, no report) but the same audio and the same generation/attention
capture path, so it's comparable to F1/F4 on everything except the report.

  python gpu/eval_attention_by_format.py --phenom structure,modulation --n-per-phenom 15
  python gpu/eval_attention_by_format.py --smoke   # 2 items, sanity check only

Writes:
  results/mechanism/attn_by_format.csv        long format, one row per
                                               (phenom, item, version, format, step, layer)
  results/mechanism/attn_by_format_summary.csv  mean attn_audio_frac and
                                               accuracy by (phenom, format),
                                               AND by (phenom, format, correct)
"""
import argparse
import glob
import json
import sys
from pathlib import Path

GPU = Path(__file__).resolve().parent
EXP = GPU.parent
sys.path.insert(0, str(GPU))
sys.path.insert(0, str(EXP))
from musicprobe.config import RESULTS_ROOT, EXP_ROOT  # noqa: E402
from score_format_sweep import is_correct  # noqa: E402
from eval_format_sweep import QUESTION  # noqa: E402  (same question text as the scored runs)

MODEL_NAME = "Qwen/Qwen2.5-Omni-7B"
FORMATS = ("F1_verbatim_answer", "F4_multifact_report")
REF_FORMAT = "AUDIO_ONLY_REF"  # no report at all -- the calibration point
MAX_NEW_TOKENS = 60  # QUESTION templates ask for one sentence; 24 (attention_audio.py's
                     # default) is tuned for MCQ-length answers and would truncate these


def load_model_eager():
    """Same pattern as attention_audio.py's prepare_qwen_omni -- eager attention,
    same audio_token_id auto-detection, same hard assert. Do not diverge from
    this without re-verifying attn_implementation actually resolves to eager
    (see attention_audio.py's module docstring for what happens if you skip
    that check: silently flat, untrustworthy numbers)."""
    import torch
    from transformers import Qwen2_5OmniForConditionalGeneration, AutoProcessor

    processor = AutoProcessor.from_pretrained(MODEL_NAME)
    model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
        MODEL_NAME, torch_dtype="auto", device_map="auto",
        attn_implementation="eager").eval()

    tc = getattr(model.config, "thinker_config", None)
    def _atk(cfg):
        for f in ("audio_token_id", "audio_token_index"):
            v = getattr(cfg, f, None)
            if v is not None:
                return v
        return None
    audio_token_id = (_atk(tc) if tc is not None else None) or _atk(model.config)
    assert audio_token_id is not None, "can't find audio_token_id on this checkpoint"

    impls = {"top": getattr(model.config, "_attn_implementation", None)}
    if tc is not None:
        impls["thinker_config"] = getattr(tc, "_attn_implementation", None)
    bad = {k: v for k, v in impls.items() if v is not None and v != "eager"}
    print(f"[attn] resolved attn_implementation = {impls}")
    assert not bad, (
        f"attn_implementation did NOT resolve to 'eager' for {bad} -- "
        "output_attentions will be missing/wrong. Check the installed "
        "transformers version before trusting anything this script writes."
    )
    return model, processor, audio_token_id


def encode(processor, audio_token_id, prompt, audio_path, model):
    import torch
    import soundfile as sf
    import librosa
    target_sr = 16000
    y, sr = sf.read(EXP_ROOT / audio_path)
    if sr != target_sr:
        y = librosa.resample(y, orig_sr=sr, target_sr=target_sr)
    conversation = [{"role": "user", "content": [
        {"type": "audio", "audio": "stimulus.wav"},
        {"type": "text", "text": prompt}]}]
    text = processor.apply_chat_template(conversation, add_generation_prompt=True,
                                         tokenize=False)
    inputs = processor(text=text, audio=[y], sampling_rate=target_sr,
                       return_tensors="pt", padding=True).to(model.device)
    for k in list(inputs.keys()):
        if torch.is_floating_point(inputs[k]):
            inputs[k] = inputs[k].to(model.dtype)
    audio_mask = (inputs.input_ids[0] == audio_token_id)
    return inputs, audio_mask


def load_scored_items(phenom, n_per_phenom):
    """Pull already-scored base_model (Qwen) results for this phenom -- the
    same files Table 1 / Figure 1 are built from. Returns up to n_per_phenom
    (item, version) pairs, evenly spread across content items, not just the
    first n rows of one file. For every (item, version) this also emits the
    AUDIO_ONLY_REF calibration job: same audio, no report, bare question --
    so every item contributes a reference point alongside its F1/F4 rows."""
    out = []
    for f in sorted(glob.glob(str(RESULTS_ROOT / "format_sweep" / f"{phenom}_*_base_model.json"))):
        d = json.load(open(f))
        by_cond = {r["condition"]: r for r in d["results"]}
        for version in ("a", "b"):
            # 2026-09-14: the scored base_model files cover all 5 transpositions,
            # but a scoped checkout may only carry a subset of the stimuli tree
            # (the handoff repo ships just the 24 t+0 wavs). Skip versions whose
            # audio is absent rather than dying in sf.read halfway through a GPU
            # run. No-op where the full stimuli tree is present.
            if not (EXP_ROOT / d["item"][f"audio_{version}"]).exists():
                continue
            for fmt in FORMATS:
                cond = f"{version}__{fmt}__audio"
                r = by_cond.get(cond)
                if r is None:
                    continue
                out.append({
                    "phenom": phenom, "item_id": d["item"]["item_id"],
                    "version": version, "format": fmt,
                    "prompt": r["prompt"],
                    "audio_path": d["item"][f"audio_{version}"],
                    "ground_truth": r["ground_truth"],
                })
            # calibration: same audio, no report -- reuses the F1 row's
            # ground_truth (identical fact, just no text evidence attached)
            f1r = by_cond.get(f"{version}__F1_verbatim_answer__audio")
            if f1r is not None:
                out.append({
                    "phenom": phenom, "item_id": d["item"]["item_id"],
                    "version": version, "format": REF_FORMAT,
                    "prompt": QUESTION[phenom],
                    "audio_path": d["item"][f"audio_{version}"],
                    "ground_truth": f1r["ground_truth"],
                })
        if len({o["item_id"] for o in out}) >= n_per_phenom:
            break
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phenom", default="structure,modulation")
    ap.add_argument("--n-per-phenom", type=int, default=15,
                    help="content items per phenomenon (not the full n=60 -- this "
                         "is a lightweight diagnostic, not a powered replication)")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    phenoms = [p.strip() for p in a.phenom.split(",") if p.strip()]

    jobs = []
    for phenom in phenoms:
        jobs += load_scored_items(phenom, 2 if a.smoke else a.n_per_phenom)
    print(f"[attn_by_format] {len(jobs)} (item, format) rows across {phenoms}")

    import torch
    model, processor, audio_token_id = load_model_eager()

    rows = []
    for n, job in enumerate(jobs, 1):
        inputs, audio_mask = encode(processor, audio_token_id, job["prompt"],
                                    job["audio_path"], model)
        n_audio = int(audio_mask.sum())
        if n_audio == 0:
            print(f"  [skip] {job['phenom']}/{job['item_id']}/{job['format']}: "
                  "no audio tokens found in input_ids -- do not silently drop "
                  "this, investigate before trusting any other row")
            continue
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS,
                                 do_sample=False, output_attentions=True,
                                 return_dict_in_generate=True, return_audio=False)
        answer = processor.batch_decode(
            out.sequences[:, inputs.input_ids.shape[1]:],
            skip_special_tokens=True)[0]
        correct = is_correct(job["phenom"], job["version"], answer)
        for step, layers in enumerate(out.attentions):
            k_len = layers[0].shape[-1]
            if k_len >= audio_mask.shape[0]:
                m = torch.cat([audio_mask, torch.zeros(
                    k_len - audio_mask.shape[0], dtype=torch.bool,
                    device=audio_mask.device)])
            else:
                m = audio_mask[:k_len]
            for li, att in enumerate(layers):
                frac = att[0, :, -1, :][:, m].sum(-1).mean()
                rows.append({
                    "phenom": job["phenom"], "item_id": job["item_id"],
                    "version": job["version"], "format": job["format"],
                    "step": step, "layer": li,
                    "attn_audio_frac": float(frac),
                    "uniform_frac": n_audio / k_len,
                    "correct": bool(correct), "answer": answer,
                })
        if n % 5 == 0:
            print(f"  {n}/{len(jobs)}")

    import pandas as pd
    df = pd.DataFrame(rows)
    out_dir = RESULTS_ROOT / "mechanism"
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "attn_by_format.csv", index=False)

    # 2026-09-15: df is LONG -- one row per (item, version, format, step, layer).
    # Aggregating it directly made every per-generation quantity token x layer
    # weighted (longer generations counted more) and reported n_generations as a
    # row count: a 12-generation cell printed as "3304". Collapse to one row per
    # generation FIRST, then aggregate, so accuracy is a mean over generations
    # and n_generations is the real sample size.
    per_gen = (df.groupby(["phenom", "item_id", "version", "format"], as_index=False)
                 .agg(attn_audio_frac=("attn_audio_frac", "mean"),
                      uniform_frac=("uniform_frac", "mean"),
                      correct=("correct", "first")))

    summary = (per_gen.groupby(["phenom", "format"])
                 .agg(attn_audio_frac=("attn_audio_frac", "mean"),
                      uniform_frac=("uniform_frac", "mean"),
                      accuracy=("correct", "mean"),
                      n_generations=("correct", "size"))
                 .reset_index())
    # audio attention relative to what uniform allocation over the context would
    # give -- a raw frac of 0.03 means little without this denominator
    summary["attn_vs_uniform"] = (summary["attn_audio_frac"]
                                  / summary["uniform_frac"]).round(4)
    summary.to_csv(out_dir / "attn_by_format_summary.csv", index=False)

    # the calibration breakdown: does attention actually track success,
    # within each format? If attn_audio_frac(correct) ~= attn_audio_frac
    # (incorrect), attention magnitude isn't tracking task success here at
    # all -- say so plainly rather than reporting the raw fracs as if
    # meaningful on their own.
    by_correct = (per_gen.groupby(["phenom", "format", "correct"])
                    .agg(attn_audio_frac=("attn_audio_frac", "mean"),
                         n_generations=("correct", "size"))
                    .reset_index())
    by_correct.to_csv(out_dir / "attn_by_format_by_correctness.csv", index=False)

    print(f"\nwrote {out_dir}/attn_by_format.csv, "
          f"attn_by_format_summary.csv, attn_by_format_by_correctness.csv\n")
    print("-- mean attn_audio_frac + accuracy by format (compare F1/F4 to "
          f"{REF_FORMAT}, NOT just to each other) --")
    print(summary.to_string(index=False))
    print("\n-- same, split by whether that generation was correct (does "
          "attention actually track success?) --")
    print(by_correct.to_string(index=False))


if __name__ == "__main__":
    main()
