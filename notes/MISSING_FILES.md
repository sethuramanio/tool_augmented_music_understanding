# What I still need from you

Sethuraman, 2026-09-15. Replaces the earlier `MISSING_THINGS.md`.

**Everything you sent in `HANDOFF_UPDATE_2026-09-15.md` arrived and works.** I
re-verified all of it in my own checkout rather than assuming, and it's all
green. Three things are still outstanding, and only one of them is urgent.

---

## Confirmed working on my side

| What you sent | Verified here |
|---|---|
| `train_track_d.py` + its dependency chain | `import train_track_d` -> **OK** |
| `eval_suite_c_flamingo.py` + `suite_c_probes.py` | `import eval_suite_c_flamingo` -> **OK**, both model IDs resolve |
| The 96 transposed `.wav` files | **0 missing audio files.** 60 wavs in each of structure and modulation |
| The 13% vs 36% explanation | Clear, and it settles it -- see note below |

**The Qwen checkpoint answer is exactly what I needed.** Confirming
`load_qwen_omni_for_training()` returns the plain pretrained
`Qwen/Qwen2.5-Omni-7B` with no adapter means anything I generate is comparable
to the existing `base_model` column. That was the one thing I refused to guess
at, so thank you for checking it properly rather than assuming.

**The `.venv-af` gap turned out not to matter.** You noted nobody has a record
of those pins. They aren't needed: `transformers 5.17.0` (what I'm running)
already provides both `AudioFlamingo3ForConditionalGeneration` and
`MusicFlamingoForConditionalGeneration`, so one environment runs all three open
models. Nothing to reconstruct.

**On 13% vs 36%:** your explanation is right and my search couldn't have found
it. I was recomputing within `results/format_sweep/` only, and the 13% comes
from a different battery (`results/suite_c/`, scored by `score_suite_c_v2.py`)
that isn't part of this scoped checkout. No amount of re-slicing the data I had
would have produced it. Worth one sentence in the paper making explicit that the
two numbers are different measurements, since a reviewer who noticed the gap
will wonder.

---

## Still outstanding

### 1. A Google AI Studio API key -- the urgent one

The Gemini 3.1 Pro run is **154 of 336 conditions short** (7 of 12 result files:
structure finished, modulation one item in). It stopped when the funds ran out.

Our lab's Portkey gateway **cannot** substitute. I tested it directly: it
authenticates fine and serves Anthropic and OpenAI models, but it has no Google
integration at all -- every Gemini route returns "keys are not valid". The
harness also posts Google's own audio format, which Portkey's API wouldn't
accept even if a route existed.

There is no way around this from my side. Of everything left, this is the gap
your Discussion section already names, so it's probably the most valuable
remaining item.

### 2. Someone to hand-score 140 responses

To show the automatic scorer isn't itself manufacturing the gap between formats,
a person needs to score a sample by hand so it can be compared against the
scorer.

The sheet is ready: `results/reanalysis/e0_kappa_sample.csv` -- 140 responses,
20 from each of the 7 formats so no single format dominates the result. Fill in
the `human_label` column with `correct` / `incorrect`.

**It has to be a person, working without looking at the `auto_label` column.**
If I scored it with another model I'd only be measuring whether two models
agree, which says nothing about whether the scorer is trustworthy. Once filled
in, one command computes the agreement statistic overall and split by
verdict-style vs measurement-style formats.

### 3. A yes/no: should I write the new prompt templates?

This is now the **only** thing blocking the eight follow-up experiments. With
your files in place I have all five models, the full stimulus set, and free
GPUs. What doesn't exist yet is the prompts themselves.

The experiments, in plain terms:

| # | What it does |
|---|---|
| 1 | **Four-step ladder.** Asks the same question four ways: a bare measurement ("similarity = 1.0"); then adding what that measurement *means*; then adding the rule that turns it into an answer; then the full stated verdict. Shows *which* step the model is actually failing at. |
| 2 | **Wrong-measurement control.** Gives a measurement implying the *wrong* answer, to see whether the model follows it or ignores it. Decides whether we write "models ignore measurements" or "models misapply them" -- currently we can't honestly write either. |
| 3 | **Question-wording check.** Short vs compound phrasing, crossed with two ladder steps. Rules out the wording being the real cause. |
| 4 | **Paraphrase robustness.** Three rewordings, to show the effect isn't an artifact of one phrasing. |
| 5 | **Text-only control.** The same prompts given to a model with no audio training, to test whether this is an audio-model problem or a general language-model one. |
| 6 | **Verdict buried in clutter.** The answer is present but surrounded by distractor fields -- rules out "it just couldn't find it". |
| 7 | **Three-part breakdown.** Asks separately: can it read the measurement, does it know the rule, can it do both at once. Turns a prose argument into a table. |
| 8 | **Fix comparison.** Four prompting variants, to isolate which part of the proposed fix is doing the work. |

If yes, two settings should be frozen **before** anything runs, because changing
them afterwards would invalidate the comparison: the decoding settings (existing
runs are greedy, one sample per item -- I'd keep that unless you say otherwise),
and whether the A/B order within each pair gets counterbalanced.

---

## Two findings you should see before deciding

Both came out of re-analysing data already in the repo. Numbers are in
`results/reanalysis/` and `results/mechanism/`.

**1. Some cells reported as 50% are actually 0%.** Each item is a pair whose two
versions have opposite correct answers. A model that gives the *same* answer to
everything therefore scores exactly 50% -- right on one half of every pair,
wrong on the other -- while never getting a single item fully right. **21 cells
behave this way**, about 15% of the substantive cells, concentrated in Audio
Flamingo 3 (10 cells) and Music Flamingo (9). In one condition all 60 Audio
Flamingo 3 responses were the identical answer. Scored as pairs these are 0%,
not 50%.

**2. The attention probe's reference condition failed.** The condition meant to
show the model succeeding from audio alone -- the baseline everything else was
measured against -- scored **0 out of 12** on modulation, and on structure
produced **word-for-word identical answers for both halves of every pair**,
meaning it wasn't responding to the audio at all. Because that was the reference
point, the mechanistic conclusion the probe was designed to support isn't
available. I'd rather say that than report a number that looks meaningful and
isn't.

Together these matter for the write-up: given a text report the model scores
92-100%, but given only audio it fails completely. That is consistent with it
answering from the text and barely using the audio -- which sits awkwardly with
the perception-probe framing. Worth settling before more work is built on top of
it.

---

## Summary

1. **A Google AI Studio API key** -- unblocks the 154 remaining Gemini 3.1 Pro conditions
2. **A person to hand-score** `results/reanalysis/e0_kappa_sample.csv`
3. **Yes or no on writing the new prompt templates** (plus freezing the decoding settings)

Items 1 and 3 are the ones that decide what actually gets finished.
