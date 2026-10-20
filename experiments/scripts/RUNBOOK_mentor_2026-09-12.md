# Runbook for Sethuraman -- ICASSP top-up runs (2026-09-12)

**STATUS as of this push: Task 1a is DONE, don't re-run it.** Gemini 3.6
Flash's audio-crossed sweep is fully filled (12/12 items) and passed the
sanity check below -- real separation between formats (F1 100%, F1x 0%,
F4/F5 visibly lower), not degenerate.

**Task 1b (Gemini 3.1 Pro) is PAUSED at 6/12 items (structure done,
modulation not started) -- Rupali's key ran out of funds.** Use your own
key for this one: `export GOOGLE_API_KEY=<your key>` then the same command
below. The script resumes by condition, so it picks up at item 7 and won't
redo or re-bill the first 6.

**Read this whole file before running anything.** Deadline is ICASSP,
Sept 16 AoE -- four days from today. Everything here is scoped to that:
reuse existing, already-debugged scripts wherever possible, and treat
anything that needs new integration code as optional with a hard cutoff.

**Ground rules, non-negotiable:**
1. Do not edit `paper/icassp/main.tex`, Table 1, or `fig_format_profile.py`.
   Rupali is writing the paper herself; your job here is to produce clean,
   verified result files and hand back summaries, not paper text or
   conclusions.
2. Do not touch or overwrite any existing file under `results/format_sweep/`
   for tags that already exist (`base_model`, `music_flamingo`, `af3`,
   `gemini25flash`, `gemini36flash`). Everything below either creates new
   tags or tops up genuinely missing conditions in an existing tag (the
   scripts already resume-by-condition and won't re-run what's done).
3. If anything errors or looks wrong (crashes, suspiciously flat numbers,
   near-100% or near-0% across the board where the paper's existing numbers
   aren't), STOP and report it rather than debugging for hours or pushing a
   number into a summary you're not sure about. A wrong number caught late
   is worse than a missing one.
4. Run from `experiments/`, using the existing `.venv` (or `.venv-af` for
   the flamingo-family loader, same as it's already split in this repo).

Priority order below. Do Task 1 first -- it's the highest value for the
least risk and doesn't need a GPU at all.

---

## Task 1 (do first, today, no GPU needed): frontier model gaps

Two things, both using the higher-quota Gemini key:

```bash
export GOOGLE_API_KEY=<the higher-access key>
cd experiments
```

**1a. Fill in Gemini 3.6 Flash's missing audio-crossed sweep.** It currently
only has no-audio results (checked directly: 14/14 results are `noaudio`,
zero `audio` conditions) -- this is a real, already-flagged gap in the
paper's Discussion section ("only one of the two frontier models has the
audio-crossed sweep"). The script resumes by condition, so this call only
runs what's missing; it will NOT redo the no-audio half.

```bash
python gpu/eval_format_sweep.py --model gemini-3.6-flash --phenom structure,modulation
```

**1b. Run a genuinely newer frontier model: Gemini 3.1 Pro.** This is
already the default `MODEL` in `gpu/eval_gemini_suite_c.py` -- it's wired
into the harness, just never actually run through the format sweep. Full
sweep, no-audio + audio, both phenomena:

```bash
python gpu/eval_format_sweep.py --model gemini-3.1-pro-preview --phenom structure,modulation
```

If the higher-access key has better audio-request rate limits than what was
used for the existing Gemini 2.5/3.6 runs, this is the one place that
matters -- audio calls are the slow/rate-limited half.

**Then score everything** (auto-discovers every tag under
`results/format_sweep/`, including the new ones -- no flags needed):

```bash
python gpu/score_format_sweep.py
```

Sanity check before reporting back: for `gemini31propreview`, F1 (verdict)
accuracy should be high (it is for every model tested so far) and there
should be *some* separation between F1/F3 and F4/F5 -- if F1 and F4 come
back identical, or everything is 0% or 100%, stop and flag it rather than
assuming it's a real result.

**Report back:** the printed score table for `gemini36flash` and
`gemini31propreview`, plus the path to the scored JSON if you use
`--json`.

---

## Task 2 (after Task 1, needs a GPU): basic mechanistic probe

A new script, `gpu/eval_attention_by_format.py`, already written and
syntax-checked (not yet run on a GPU). It reuses the exact eager-attention
diagnostic already hardened in `gpu/attention_audio.py` (same model class,
same `audio_token_id` detection, same hard-fail assert that caught a real
silent bug before -- some transformers versions fall back to `sdpa` and
silently return wrong attentions). It does **not** invent new mechanistic
machinery.

**What it measures:** across items already scored in the format sweep, does
the fraction of the model's attention landing on the audio tokens differ
between F1 (verdict, works) and F4 (bundled report, fails)?

**Important revision (same day, before any GPU run happened):** raw
attention fraction alone is not a valid signal by itself -- a model could
need only 10% attention on audio to fully succeed, so an isolated F1/F4
number means nothing without something to calibrate against. The script now
also runs an `AUDIO_ONLY_REF` condition per item (same audio, no report at
all, just the bare question -- this is the same shape as the paper's
existing perception probe, which for Qwen on structure is a *verified
successful* pass, 60/60). Compare F1 and F4's attn_audio_frac to this
reference, not just to each other. It also reports attn_audio_frac split by
whether that specific generation was scored correct or incorrect, within
each format -- if attention looks the same regardless of correctness,
attention magnitude isn't tracking task success in this setup at all, and
that's an important thing to know before leaning on any of these numbers.

Three possible outcomes, still not presupposed -- read whichever the
calibrated numbers actually show:
- F1 frac << reference frac: handed a verdict, the model disengages from
  the audio entirely.
- F1 frac ~= reference frac: attention to audio is unaffected by format;
  the failure is downstream of perception, not reduced engagement.
- F4 frac >= reference frac and F4 is still wrong: the strongest version of
  "perceives but won't derive" -- it looks at the audio as much as a
  successful pass does, and still fails.

This is intentionally a lightweight diagnostic on a subsample (default 15
items/phenomenon, not the full n=60) -- it is not a replacement for the
"linear probes / activation patching" mechanistic follow-up the paper
already lists as future work, and attention is still not a fully validated
usage signal even with this calibration added. Report it as suggestive, not
as proof. Writes a third file now too:
`results/mechanism/attn_by_format_by_correctness.csv`.

```bash
cd experiments
# smoke test first -- 2 items, sanity-check the output before committing GPU time
python gpu/eval_attention_by_format.py --smoke

# if that runs clean and prints a summary table, do the real pass
python gpu/eval_attention_by_format.py --phenom structure,modulation --n-per-phenom 15
```

Writes `results/mechanism/attn_by_format.csv` (long format) and
`results/mechanism/attn_by_format_summary.csv` (the table to actually look
at: mean `attn_audio_frac` and accuracy per phenom x format).

**Report back:** the printed summary table, and the two CSV files. Do not
draw a conclusion in prose -- hand back the numbers.

---

## Task 3 (optional stretch -- hard cutoff: end of day Sept 13)

NVIDIA's Audio Flamingo Next (released April 2026, successor to Audio
Flamingo 3, which is already in the paper) is real and open-weight. One
variant, `audio-flamingo-next-think`, is specifically tuned for multi-step
reasoning -- which would be a genuinely good test of this paper's exact
claim (does a reasoning-tuned model still fail the one-step derivation?).

**Flag this honestly: it is not a drop-in addition.** It needs a different
transformers model class than the existing Audio Flamingo 3 loader
(`AudioFlamingoNextForConditionalGeneration` / `AutoModel`, not
`AudioFlamingo3ForConditionalGeneration`), and an upgraded
transformers/accelerate -- likely its own venv, the same way `music_flamingo`
and `af3` already needed a separate `.venv-af` to avoid disturbing Qwen's
pinned environment. This is new integration work, not a config change.

```bash
python -m venv .venv-afnext && source .venv-afnext/bin/activate
pip install --upgrade transformers accelerate torch soundfile

python -c "
import torch
from transformers import AutoModel, AutoProcessor
mid = 'nvidia/audio-flamingo-next-think-hf'
processor = AutoProcessor.from_pretrained(mid)
model = AutoModel.from_pretrained(mid, torch_dtype=torch.bfloat16, device_map='auto').eval()
print('loaded OK:', type(model).__name__)
"
```

If that smoke-test load doesn't succeed cleanly (import errors, missing
config fields, `trust_remote_code` issues) within a couple hours of
attempts, **stop and drop this task**. Do not let it eat into the time
budget for Tasks 1-2 or for Rupali's own writing/proofreading time before
Sept 16. A working Task 1 + Task 2 and no AF-Next is a fine outcome. A
half-broken AF-Next integration reported at the last minute is not.

If it does load cleanly, the next step (only past this point) would be
wiring it into `gpu/eval_suite_c_flamingo.py`'s `MODEL_IDS` dict alongside
a new entry using this class, then running the same
`gpu/eval_format_sweep.py --model audio_flamingo_next --phenom structure,modulation`
pattern used for the existing open models -- but stop and check in before
doing that integration work, rather than guessing at it solo.

---

## When you're done

Send back, for whichever tasks completed: the printed score tables
(Task 1), the two CSVs (Task 2), and either "loaded cleanly, ready for next
step" or "dropped, here's where it broke" for Task 3. Rupali will fold
whatever's usable into the paper text herself.
