# Handoff update, 2026-09-15

Response to `MISSING_THINGS.md`. Written by Claude, working from Rupali's full
local checkout, at her request, so Sethuraman isn't blocked. Answers each item
in order.

---

## 1. `train_track_d.py` -- added, and the checkpoint question is answered

`load_qwen_omni_for_training()` loads the **stock public checkpoint**, nothing
fine-tuned or custom:

```python
MODEL_NAME = "Qwen/Qwen2.5-Omni-7B"
...
model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
    MODEL_NAME, torch_dtype="auto", device_map="cuda")
```

No LoRA adapter or other checkpoint is applied at load time -- the function
only *later* identifies where a LoRA would attach if training happens
(`build_lora_config`), but `load_qwen_omni_for_training()` itself just returns
the plain pretrained model. So a fresh run using this exact function is
comparable to the existing `base_model` column; nothing to guess.

**It also needed more than the one file.** Importing `train_track_d.py`
pulls in a chain that wasn't in the scoped checkout either -- verified by
actually importing it in this repo's own file layout, not just reading the
source:

```
train_track_d.py
  -> train_track_c.py            (_find_submodule, assert_lora_applied, _held_out_mask)
  -> musicprobe/scoring.py
  -> musicprobe/image_jobs.py
       -> musicprobe/jobs.py
       -> musicprobe/manifest.py
       -> musicprobe/prompts.py
            -> musicprobe/theory.py
       -> musicprobe/spectrograms.py
```

All of these are now added. Confirmed working end-to-end:

```
$ python -c "import train_track_d"   # from experiments/, with gpu/ on sys.path
train_track_d: OK
```

(That test used the `musicprobe/config.py` already in this checkout, so its
constants -- `EXP_ROOT`, `RESULTS_DIR`, `MANIFEST_PATH`, `MANIFEST_DIR`,
`GLOBAL_SEED` -- are confirmed sufficient; nothing else needed there.)

---

## 2. `eval_suite_c_flamingo.py` -- added, same treatment

`load_model()` also loads stock public checkpoints only:

```python
MODEL_IDS = {"music_flamingo": "nvidia/music-flamingo-hf", "af3": "nvidia/audio-flamingo-3-hf"}
```

No custom checkpoint concern here either.

**One more transitive dependency**, also not in the original list: it imports
`musicprobe/suite_c_probes.py` (`add_probe_conditions`) at module level. Added.
Confirmed:

```
$ python -c "import eval_suite_c_flamingo"
ModuleNotFoundError: No module named 'soundfile'
```

That's it -- the only remaining failure is a pip package (`soundfile`), not a
repo file. Install it in whichever venv runs this.

**`.venv-af` package versions -- I don't have this.** No `pip freeze` or
requirements file for `.venv-af` exists anywhere in Rupali's local checkout;
it was only ever set up ad hoc on the now-gone GPU pod. `RUNBOOK_mentor_2026-09-12.md`
confirms the split-venv pattern exists but doesn't pin versions. The only
concrete version note found anywhere is `transformers==5.15.1`, but that's
recorded against the *Qwen* venv (`GROUNDING_PILOT_PLAN.md`), not confirmed
for `.venv-af` -- don't assume it's the same pin. If your `.venv-af` install
of `AudioFlamingo3ForConditionalGeneration` works, a `pip freeze > venv-af-requirements.txt`
from it would close this permanently; nobody currently has a record of it.

---

## 3. The 96 stimulus wavs -- added

All 96 (structure + modulation, `t+3`/`t+6`/`t-3`/`t-6`, 24 each) copied in.
Both directories now hold the full 60 files (12 per transposition x 5
transpositions) matching what the scored result files reference, including
the exact example path you flagged (`mod_scaled_v0_t+3_target_Am.wav`).

---

## 4. Reconciling the two Qwen structure numbers (13% vs 36%)

They're from two different pipelines measuring different things -- not two
readings of the same number:

**36%** -- `paper/icassp/main.tex`, Results S:3.1 ("Major Findings"). Source:
`results/format_sweep/`, scored by `analysis/format_sweep_analysis.py`. It is
Qwen's **structure+modulation pooled**, no-audio, raw-format average across
F2/F4/F5/F6 (the bare-number / bundled-report / +distractors / JSON formats):
`(50+0+40+53)/4 = 35.75% ~ 36%` -- matches Table 1 exactly.

**13%** -- `paper/icassp/main.tex`, Results S:3.4 ("A potential fix"), the
baseline before the two-call elicit-then-answer mitigation. Source:
`results/suite_c/structure_*_base_model.json`, scored by `gpu/score_suite_c_v2.py`.
It is Qwen's **structure only** (not pooled with modulation), **audio
present**, the compound schema-formatted question with **no tool report at
all** (`correct_audio` condition) -- the `twoAFC` column, which requires both
the A-version and B-version answered correctly: **4/31 = 12.9% ~ 13%**.
Verified directly:

```
$ python gpu/score_suite_c_v2.py --tag base_model | grep structure
structure   0/31   4/31   4/31   31/31   4/31   4/31   4/31   7/31   30/30   30/30   26/30
                    ^^^^ twoAFC
```

So: different battery (`suite_c` vs `format_sweep`), different phenomenon
scope (structure alone vs structure+modulation pooled), different input
(audio + compound question, no report at all vs no-audio + a written report
in 4 raw formats). Not a discrepancy -- they were never meant to be the same
measurement. `paper/icassp/main.tex` and Table 1 were not touched, per your
ground rule; this is read-only, reported back here.

---

## Not touched

Per your own note, and matching it: the E1-E4 new prompt templates aren't
here. Someone should decide that before it's built.
