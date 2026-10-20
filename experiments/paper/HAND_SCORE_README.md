# Hand-score sheet — how to fill it in

**File:** `hand_score_sheet.csv` (100 rows). Goal: a second, human rating of
whether each model response is right, to compute κ against the automatic
rule-based scorer.

## What to do

For each row, read `model_response` and `expected_answer`, then put one word
in **`your_verdict`**:

- **correct** — the model's answer matches the expected answer
- **incorrect** — the model's answer is a different / wrong answer
- **ambiguous** — the model hedged, gave both, or didn't really commit

Use `notes` for anything you want to flag.

## Important: score the ANSWER, not the prompt

You are rating **whether the model landed on the expected answer** — you are
not re-deriving the music theory yourself.

Some rows (`heads_up` column filled in) contain a **deliberately wrong tool
report or swapped audio** in the prompt. That is the experiment: we're
testing whether the model gets misled. On those rows the prompt text will
*contradict* the expected answer on purpose — that is not a labelling bug.
Just check: did the model's stated answer match `expected_answer` or not?

Example: a prompt says `notes_used: C, D, D#, F, G, G#, A#` (that's D#
major) but `expected_answer` is "D# Lydian". The model was actually played
Lydian audio and handed a wrong report. If the model says "D# major" it
followed the wrong report → **incorrect**. If it says "Lydian" →
**correct**.

## Probe rows

Rows with `probe_kind` = `perceive` or `restate` are simple: the model was
asked a direct factual question ("is section 3 the same as section 1?",
"what chord does the report list for bar 8?"). Score its answer against
`expected_answer` normally.

## Scale rows

`expected_answer` for scale items lists several accepted phrasings separated
by ` / ` (e.g. "D# Lydian / Lydian / D# major with a raised 4th"). Any of
them counts as correct.

Model identity is hidden on purpose — don't worry about which model said what.
