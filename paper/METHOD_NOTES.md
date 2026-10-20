# Method section: review notes (2026-09-24)

Nothing in `method.tex` was changed. These are the points I would fix, in
order of how much a reviewer would care.

## Wrong or misleading as written

0. **"Real recordings" conflates two experiments.** The verdict-minus-
   measurement result with a running librosa analyser (delta 60/73/54, tool
   correct on 56 of 60 pairs, wrong verdict followed 4/4) was run on the
   SYNTHETIC battery audio: `gpu/eval_format_sweep_realtool.py` reads
   `stimuli/suite_c/` and its result files are `mod_scaled_v*_t*`. GuitarSet
   (`gpu/eval_guitarset.py`) is a different test: key identification and
   chord-at-timestamp on real recordings, with the human annotation supplied
   as the tool (audio only 50 to 62% on an open-ended 24-key question, Gemini 8 to 15%, +correct annotation 97 to 100%,
   +wrong annotation followed 33 to 100%). The musician's 100% baseline is
   on the synthetic battery too. Results Finding 4 and the Method should say:
   (a) real analyser output on synthetic audio replicates the gap; (b) on
   real GuitarSet recordings models cannot identify the key from audio and
   follow whatever annotation they are given. I corrected one sentence in
   Finding 4 and rebuilt Table 4 accordingly; Method still needs the GuitarSet
   setup described (annotations as tool, four conditions, 60 clips).

1. **Table 1 examples for F4, F5, F6 do not match the stimuli.** The table
   shows `key_est: G major (0.94); seg: bars 9-16; mod: true`. The actual F4
   prompt is a bar-by-bar chord report:
   `chord_report: bar1=C, bar2=F, ..., bar8=C, bar9=D7, bar10=G, ..., bar16=G`.
   F5 is that report plus `tempo_bpm=104, time_signature=4/4, first_key=C
   major, rms_db=-15.5`; F6 is the same chords as JSON `{"chords_by_bar":
   {"1": "C", ...}}`. This matters for interpretation: the "raw tool output"
   never states a key at all, so F4 to F6 require deriving the key from a
   chord sequence, which is a deeper task than reading a key estimate. The
   F1x example should read `MINOR key (A minor)`, not `G minor` (the flipped
   verdict names the other version's actual key). F3 is `From bar 9 the
   harmony re-centres on G major, a major key (pivot chord D7)`.

2. **"up to 30 pairs per task (46 for scale/mode)"**: 46 cannot be pairs when
   the maximum is 30. Scale has 23 pairs (46 responses); `paper/NUMBERS.md`
   and the suite files agree (23 or 24 item files). Say "23 pairs for scale".

3. **The derivation ladder is not described in the Method** at all, yet
   Finding 2 and Table 3 use d0 to d3 and "72 generated items". A reviewer
   will not know that these are parametric items (12 tonics x named
   target relationships, secondary dominant at bar 9, letter-name chord
   spelling), distinct from the 6-composition battery, or what each rung
   contains for cadence and structure. The old text is in
   `everything_else.tex`, "Rungs" and "Stimuli" paragraphs; two sentences of
   it belong in Method. Same for the item bootstrap: the ladder resamples
   items, the battery resamples compositions; Method mentions only the latter.

4. **Knowledge probes (K1 to K4), the framing control, the real-recording
   setup (GuitarSet, librosa) and the two-call mitigation are all used in
   Results but not introduced in Method.** One sentence each is enough; the
   text exists in `everything_else.tex`.

5. **Figure label mismatch**: Method says "Two probes distinguish these cases
   (Fig.~\ref{fig:lens})" but the figure in Results is `fig:mech`. `fig:lens`
   is undefined and will print "??".

6. **Frontier models on the ladder and knowledge probes.** Method says the
   ladder and probes cover the open models; both Geminis now have the full
   ladder (three phenomena, n=72) and K1 to K4, and Table 3 shows them. Add
   "and both Gemini models through the same prompts via API" to the ladder
   description once it exists.

## Imprecise but not wrong

7. "Gemini 3.6 Flash" audio condition ran on 6 pairs per phenomenon; Method
   says every format is run in both conditions for every model. State the
   exception (it is in Table 2's caption).

8. "Each test item is a matched pair ... random guessing yields 25%": correct.
   Add that this is why the constant-responder cells (19 of 120) score 0 here
   and 50% under per-response scoring; that is the reason for the choice.

9. "In the report+audio condition, tests whether the audio can help" is
   missing its subject ("the report+audio condition tests whether ...").

10. "Each task has N=6 compositions ... five transpositions between -6 and
    +6" is right for the battery; make explicit that the ladder items are
    NOT transpositions of these (see point 3), otherwise the two n's (30 vs
    72) look inconsistent.

11. Mechanistic probes paragraph is now accurate (conditions, prefix, layers,
    strengths, leave-one-out). One nit: "on 72 generated items, structure F4
    on 30 items" is right; add "one model, Qwen2.5-Omni, because its
    perception probe is non-zero (21%) so a null result is interpretable;
    the Flamingos score 0% audio-only on structure".

## Things the Results now rely on that Method should mention

- Audio-only reference condition on the 72 ladder items (running for all
  five models as of this note) and the GuitarSet key-identification
  audio-only baseline: both appear in Table 4 ("Audio only" columns).
- Gemini runs use provider-default decoding through Vertex AI; Gemini 3.6
  Flash reasons internally by default (about 130 hidden tokens per answer),
  which is the explanation offered in Finding 2 for its ladder robustness.
