# Real-tool format sweep — results (2026-09-10)

F1–F6 rebuilt from a **running librosa analyser** on the stimulus audio,
not the hand-written `tool_report`:
- structure: chroma section self-similarity (s13 vs s23 → ABA/through-composed)
- modulation: Krumhansl-Schmuckler key of the second half → major/minor

Scripts: `gpu/eval_format_sweep_realtool.py`, extractors `analysis/mir_extractors.py`,
analysis `analysis/realtool_analysis.py`. Data: `results/format_sweep_realtool/`.

Models: **Qwen2.5-Omni, Music Flamingo, Audio Flamingo 3** — all three open
models, 60/60 items each, 1680 conds, 0 errors. (AF3's HF checkpoint took several
tries to download on the pod's network FS; it did complete.)

The librosa extractor's own verdict was correct on **56/60 pairs** for every
model (93%); the 4 tool-wrong pairs are analysed separately.

## Tool-CORRECT items (n=56 pairs) — the clean comparison with real tool output

| model | audio | F1 | F3 | F2 | F4 | F5 | F6 | **interp−raw Δ** | (synthetic Δ) |
|---|---|---|---|---|---|---|---|---|---|
| Qwen2.5-Omni     | −  | 100 | 100 | 80 | 0  | 5  | 75 | **+60 pp** | +64 |
| Qwen2.5-Omni     | +  | 100 | 100 | 57 | 28 | 23 | 62 | +57 pp | +48 |
| Music Flamingo   | −  | 100 | 100 | 21 | 26 | 7  | 53 | **+73 pp** | +65 |
| Music Flamingo   | +  | 100 | 100 | 75 | 42 | 19 | 53 | +52 pp | +67 |
| Audio Flamingo 3 | −  | 100 | 100 | 53 | 42 | 33 | 53 | **+54 pp** | +65 |
| Audio Flamingo 3 | +  | 100 |  89 | 44 | 7  | 28 | 53 | +61 pp | +58 |

**All three open models replicate the verdict/measurement gap with a real MIR
analyser's output** (Δ +54 to +73 pp no-audio, cf. +64/+65/+65 synthetic).
F1/F3 (verdict) = 100%; F4/F5 (bundled measurement) near floor; F2/F6
model-specific and intermediate, same as the synthetic sweep.

## Tool-WRONG items (n=4 pairs/model) — directional only

**F1 → 0/4 for all three models:** when the analyser's stated verdict is wrong,
the model follows it into error (consistent with the F1x control). n=4 is too
small for more than a directional claim — the extractor is accurate on 93% of
pairs, so the tool-wrong subset is inherently small on this battery.
