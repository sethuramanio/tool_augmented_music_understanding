# Derivation Depth Exposes Reasoning Failures in Tool-Augmented Music Analysis

Rupali Rajesh<sup>1\*</sup>, Sethuraman T V<sup>2\*</sup>, Savya Khosla<sup>2</sup>, Srinidhi Sunkara<sup>5</sup>, Aditya Shanmugham<sup>4</sup>, Rohan Maheshwari<sup>3</sup>, Derek Hoiem<sup>2</sup>

<sup>1</sup>IIT Madras &middot; <sup>2</sup>UIUC &middot; <sup>3</sup>Independent &middot; <sup>4</sup>Amazon Science &middot; <sup>5</sup>Google &middot; <sup>\*</sup>Equal contribution

---

Audio-language models remain unreliable at extracting basic musical properties from audio,
motivating pipelines that place a music information retrieval (MIR) tool between the audio and the
model. The tool reports measurements such as keys, chords, and structural similarity, and the model
is expected to derive the answer. We test whether it can. Holding the musical information fixed, we
vary **derivation depth**: the number of reasoning steps between the tool output and the answer.
When the report states the conclusion, all five models score near 100%, and they follow it even when
it is wrong. One step away, accuracy drops. On modulation, open models fall to 57-81%, although they
answer that single step correctly when asked directly, and reach 0% at greater depths. Frontier
models degrade less, but still degrade. Adding the audio does not recover the loss. The bottleneck
in tool-augmented music analysis is not access to musical information but reasoning from it, so tool
design must account for how much derivation it leaves to the model.

## The derivation ladder

One sixteen-bar progression in G major modulates at bar 9 to D major. The question never changes --
*is the new key major or minor?* -- and neither does the ground truth. Only the rung of the tool
report changes.

| Depth | Tool output | Steps left to the model |
|---|---|---|
| d0 | `The piece modulates at bar 9 to a new MAJOR key.` | none, read the verdict |
| d1 | `bars 9-16 key: D major` | is D major a major key? |
| d2 | `secondary dominant at bar 9: A7` | A7 resolves to D; D major is major |
| d3 | `bar 9 pitches: A, C#, E, G` | those pitches spell A7; it resolves to D; D major is major |

Pair accuracy on modulation, no audio (n = 72 items per rung):

| Model | d0 | d1 | d2 | d3 |
|---|---:|---:|---:|---:|
| Qwen2.5-Omni | 100 | 76 | 26 | 0 |
| Audio Flamingo 3 | 100 | 81 | 0 | 0 |
| Music Flamingo | 100 | 57 | 6 | 0 |
| Gemini 2.5 Flash | 100 | 100 | 15 | 21 |
| Gemini 3.6 Flash | 100 | 100 | 86 | 82 |

Every model answers the isolated d1 fact ("is D major a major key?") with 100% accuracy when asked
on its own.

## Layout

```
experiments/
  gpu/          evaluation drivers, one per task and condition (eval_suite_c_*.py),
                the format sweep, the real-tool sweep, GuitarSet, the knowledge probes,
                and the mechanistic probes (logit lens, activation patching, attention)
  scripts/      stimulus generators, generate_suite_c_{cadence,modulation,motif,
                scale,structure,style,retrieval_conflict}.py, plus runbooks
  musicprobe/   synthesis backend (synth.py) and the MIR measurement tool (suite_c_tools.py)
  analysis/     scoring and table building
  manifests/    item manifests for each suite
  results/      raw model responses and scored output (52 MB of JSON/CSV)
  paper/        generated figures and the written-up numbers
  genmodel/     generation-side probes
paper/          LaTeX source, figures, and refs for the submission
notes/          handoff notes, PINNED_NUMBERS.md (every number in the paper, with its source file)
web/            the project page (self-contained index.html + figures)
```

## Reproducing

The 264 rendered stimulus `.wav` files (~544 MB) are not in the repo. Regenerate them first:

```bash
python experiments/scripts/generate_suite_c_modulation.py   # and the other six generators
```

Then run an evaluation. Open-weight models run locally on GPU; the Gemini models go through the API
and read their key from the environment -- no credentials are stored in this repo.

```bash
export GOOGLE_API_KEY=...                       # frontier models only
python experiments/gpu/eval_format_sweep.py     # the six-format sweep
python experiments/gpu/eval_guitarset.py        # real recordings
python experiments/analysis/build_tables.py     # rebuild the paper tables
```

`notes/PINNED_NUMBERS.md` maps every number in the paper to the result file it came from, which is
the fastest way to check a specific claim. `notes/HANDOFF_README.md` and
`notes/CONTEXT_2026-09-17.md` describe the environment and how the pieces fit together.

## Scoring

Each item is a minimal pair: two renderings that differ in exactly one musical property. A pair
counts as correct only when both members are answered correctly, so a constant responder scores 0
and guessing scores 25%. Six compositions per task, rendered at up to five transpositions between
-6 and +6 semitones. Confidence intervals are 95% percentile bootstrap over base compositions
(10,000 resamples). Automatic keyword scoring was validated against 100 hand-scored responses at
kappa = 0.90.

## Models evaluated

Qwen2.5-Omni, Music Flamingo, Audio Flamingo 3, Gemini 2.5 Flash, Gemini 3.6 Flash.
Real recordings from GuitarSet; the live analyser is librosa.

## Note on history

This repository is a clean release of the work. The development history lives in the original
handoff repository, whose packed history carries the rendered audio and is correspondingly large.
