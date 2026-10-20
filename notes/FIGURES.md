# Figures for the v5 draft

## Made by script (do not hand-edit; rerun `python paper_merged/paper_figs.py`)

| File | Section | Source data |
|---|---|---|
| `figures/fig_depth_ladder.pdf` | Fig. 3, Sec. 5 | `results/format_sweep/{structure,modulation,cadence}_depth_*` |
| `figures/fig_logit_lens.pdf` | Fig. 4, Sec. 7 | `results/mechanism/logit_lens_{modulation_depth,structure}.csv` |
| `figures/fig1_format_profile.pdf` | Fig. 2, Sec. 4 | Rupali's `analysis/fig_format_profile.py`, regenerated 2026-09-21 |

Design choices, so they are not undone by accident:
- Width 3.49 in (spconf column), height about 1.8 in. Figure height, not
  prose, was what pushed v4 past four pages.
- Each model has its own colour, linestyle and marker, so the plots read in
  greyscale and under colour-vision deficiency.
- Legends sit below the axes; inside any panel they covered data.
- Chance line (25%) drawn dotted on the ladder; zero-margin line on the lens.
- Frontier models (Gemini 3.6 Flash, Gemini 2.5 Flash) are drawn in two greys
  on the ladder, so the open/frontier split reads without a fourth and fifth
  hue; they appear automatically when their result files exist.

## For the authors to draw: Fig. 1 (`figures/fig1_pipeline_ladder.pdf`)

The red placeholder in `main.tex` specifies it. Summary:

- Column width, aspect about 2.2:1, two panels side by side.
- Panel (a), left third: the pipeline. Boxes: audio -> MIR tool -> text
  report -> audio-language model -> answer. Two arrows into the model,
  labelled "no-audio" (report only) and "audio-crossed" (report + audio).
- Panel (b), right two thirds: one modulation item written at four depths,
  one small monospace box per depth, stacked or in a row:
  - d0: `modulates at bar 9 to a new MAJOR key (D major)`
  - d1: `home_key: G major, bars9_16_key: D major`
  - d2: `home_key: G major, pivot_chord_bar9: A7`
  - d3: `home_key: G major, bar9_pitches: A, C#, E, G`
  A single arrow from d3 back to d0 labelled with the derivation chain:
  `spell -> V7 of D -> D major -> major`.
- Fonts: Times or Nimbus Roman to match the body; 7 to 8 pt in-figure text.
- Keep it monochrome or use the same three-colour palette as the other
  figures (#2a78d6, #eb6834, #1baf7a).

Once the PDF exists, replace the `\fig{...}` line in `main.tex` with
`\includegraphics[width=\columnwidth]{fig1_pipeline_ladder.pdf}`.
The placeholder block is roughly the height the real figure will take, so
the page count should not move.
