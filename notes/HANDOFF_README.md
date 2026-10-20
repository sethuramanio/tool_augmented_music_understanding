# ICASSP top-up runs -- handoff repo

Private, scoped handoff for three specific runs ahead of the ICASSP
submission (deadline: Sept 16 AoE, four days out as of this repo). Everything
you need is here: code, the exact item/stimulus files these scripts expect,
and the existing scored results for context.

**Start here: `experiments/scripts/RUNBOOK_mentor_2026-09-12.md`.** It has
the full context, priority order, exact commands, and explicit stop
conditions. Short version:

1. **Task 1 (no GPU, do first)** -- top up two Gemini gaps using your
   higher-access key: Gemini 3.6 Flash's missing audio-crossed sweep, and a
   full sweep (no-audio + audio) for Gemini 3.1 Pro, which is a genuinely
   newer frontier model not yet in the paper. Can run in parallel with
   Task 2 below -- different resource (API vs GPU), no shared state.
2. **Task 2 (GPU)** -- a basic mechanistic probe: does the model's attention
   to the actual audio differ between the verdict format (works) and the
   measurement format (fails)? Script is already written
   (`gpu/eval_attention_by_format.py`) and syntax-checked, not yet run on a
   GPU.
3. **Task 3 (optional, hard cutoff EOD Sept 13)** -- Audio Flamingo Next.
   Real integration work, not a config change; queue it up in parallel with
   1 and 2, but drop it cleanly if it's not loading within a couple hours of
   trying.

## What's already been verified to run

Task 1's exact commands were smoke-tested end to end from a copy of this
repo before it was pushed (import paths, item loading, and one live Gemini
API call each for `gemini-3.6-flash` and `gemini-3.1-pro-preview`) -- both
came back clean, coherent responses. Task 2's script is new and has only
been syntax-checked (no GPU available where it was written) -- run the
`--smoke` pass first, exactly as the runbook says, before committing GPU
time to the full pass.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install requests soundfile librosa pandas torch transformers accelerate
```

(`torch`/`transformers`/`accelerate` are only needed for Task 2 and Task 3;
Task 1 only needs `requests`.)

```bash
export GOOGLE_API_KEY=<your higher-access key>
```

## Repo layout

```
experiments/
  gpu/
    eval_format_sweep.py       # Task 1 -- the format sweep itself
    eval_gemini_suite_c.py     # Gemini API call wrapper (imported by eval_format_sweep.py)
    score_format_sweep.py      # scores + prints the comparison table
    eval_attention_by_format.py  # Task 2 -- the new mechanistic probe
    attention_audio.py         # the original attention diagnostic this reuses the pattern from (reference only)
  musicprobe/
    config.py                  # path constants (RESULTS_ROOT, EXP_ROOT etc.)
  results/
    suite_c/       # item definitions: audio paths, tool reports, ground truth (the 12 t+0 items -- 6 structure, 6 modulation)
    format_sweep/  # existing scored results for structure+modulation across all 5 models already in the paper, for context + correct resume behavior
  stimuli/
    suite_c/structure/, suite_c/modulation/   # the 24 audio files those 12 items reference
  scripts/
    RUNBOOK_mentor_2026-09-12.md   # the actual instructions -- read this
```

This is a scoped subset of a larger private project, not the full repo --
only what these three tasks need.

## Pushing results back

Commit new/updated files under `experiments/results/format_sweep/` and
`experiments/results/mechanism/` (Task 2's output) directly to `main` and
push -- this is a two-person handoff repo, no PR needed. Do not overwrite
or force-push over existing files; the scripts are designed to top up
missing conditions, not replace what's there.
