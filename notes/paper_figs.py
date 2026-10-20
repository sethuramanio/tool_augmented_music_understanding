"""Figures for the merged ICASSP draft, built from the result CSVs.

Every figure here is regenerated from data, so re-running after an experiment
refresh updates the PDFs in place and the text cannot drift from the plots.

Design constraints, all measured rather than assumed:
  * The binding constraint on page length was figure HEIGHT, not prose
    (her v4 header). Each figure is therefore held to roughly 2:1 at column
    width (3.49 in, the spconf column), matching her own profile figure.
  * Three series carry a distinct linestyle and marker as well as colour, so
    the plots read in greyscale print and under colour-vision deficiency.
  * Colours are slots 1-3 of the validated dataviz palette, fixed order.

  python paper_merged/paper_figs.py
"""
import csv
import glob
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
EXP = HERE.parent / "experiments"
RES = EXP / "results"
OUT = HERE / "figures"
OUT.mkdir(exist_ok=True)
sys.path.insert(0, str(EXP / "gpu"))
sys.path.insert(0, str(EXP))
from score_format_sweep import is_correct  # noqa: E402

SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]
STYLE = [("-", "o"), ("--", "s"), (":", "^")]
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#d8d7d2"
MODELS = [("base_model", "Qwen2.5-Omni"), ("af3", "Audio Flamingo 3"),
          ("music_flamingo", "Music Flamingo")]
# Frontier models, plotted only when their ladder files exist. Drawn in greys
# so the open/frontier split reads at a glance without a fourth and fifth hue.
FRONTIER = [("gemini36flash", "Gemini 3.6 Flash", "#3a3a3a", ("-.", "D")),
            ("gemini25flash", "Gemini 2.5 Flash", "#9a9a9a", ((0, (4, 1, 1, 1)), "v"))]
COLW = 3.49  # spconf column width, inches

plt.rcParams.update({
    "font.size": 7.5, "axes.labelsize": 7.5, "axes.titlesize": 8,
    "xtick.labelsize": 6.8, "ytick.labelsize": 6.8, "legend.fontsize": 6.8,
    "axes.edgecolor": MUTED, "axes.linewidth": 0.5,
    "xtick.color": MUTED, "ytick.color": MUTED,
    "text.color": INK, "axes.labelcolor": INK,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.015,
    "font.family": "serif", "font.serif": ["Times", "Nimbus Roman", "DejaVu Serif"],
})


def tidy(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, axis="y", color=GRID, linewidth=0.4, zorder=0)
    ax.set_axisbelow(True)


def pair_acc_by_format(phenom):
    """(tag, format) -> pair accuracy, no-audio, generated suite."""
    cells = defaultdict(lambda: defaultdict(dict))
    for f in glob.glob(str(RES / "format_sweep" / f"{phenom}_*.json")):
        d = json.load(open(f))
        if d["phenom"] != phenom:
            continue
        for r in d["results"]:
            if r["with_audio"]:
                continue
            cells[(d["tag"], r["format"])][d["item"]["item_id"]][r["version"]] = \
                is_correct(phenom, r["version"], r.get("raw_response", ""))
    out = {}
    for k, items in cells.items():
        full = [v for v in items.values() if len(v) == 2]
        if full:
            out[k] = 100 * sum(all(v.values()) for v in full) / len(full)
    return out


# --------------------------------------------------------------- Figure: depth
def fig_depth():
    """Three phenomena side by side. The phenomenon-dependence IS the finding,
    so it must be three panels, not one pooled line."""
    PH = [("structure_depth", "Structure"), ("modulation_depth", "Modulation"),
          ("cadence_depth", "Cadence")]
    RUNGS = ["d0_verdict", "d1_target_key", "d2_pivot_chord", "d3_pivot_pitches"]
    fig, axes = plt.subplots(1, 3, figsize=(COLW, 2.05), sharey=True)
    for ax, (ph, title) in zip(axes, PH):
        acc = pair_acc_by_format(ph)
        for i, (tag, name) in enumerate(MODELS):
            ys = [acc.get((tag, r)) for r in RUNGS]
            xs = [d for d, y in enumerate(ys) if y is not None]
            ys = [y for y in ys if y is not None]
            ls, mk = STYLE[i]
            ax.plot(xs, ys, ls, marker=mk, color=SERIES[i], label=name,
                    linewidth=1.3, markersize=3.2, zorder=3)
        for tag, name, col, (ls, mk) in FRONTIER:
            ys = [acc.get((tag, r)) for r in RUNGS]
            if not any(y is not None for y in ys):
                continue
            xs = [d for d, y in enumerate(ys) if y is not None]
            ys = [y for y in ys if y is not None]
            ax.plot(xs, ys, linestyle=ls, marker=mk, color=col, label=name,
                    linewidth=1.1, markersize=2.8, zorder=3)
        ax.axhline(25, color=MUTED, linewidth=0.6, linestyle=(0, (1, 2)), zorder=2)
        ax.set_title(title, pad=3)
        ax.set_xticks([0, 1, 2, 3])
        ax.set_xlim(-0.25, 3.25)
        ax.set_ylim(-4, 104)
        tidy(ax)
    axes[0].set_ylabel("pair accuracy (%)")
    axes[1].set_xlabel("derivation steps required")
    axes[2].annotate("chance", xy=(3.2, 25), xytext=(-1, 3), ha="right",
                     textcoords="offset points", fontsize=6, color=MUTED)
    # legend below the axes: inside any panel it covers data
    # legend from whichever panel has the most series (frontier may be partial)
    h, l = max((ax.get_legend_handles_labels() for ax in axes), key=lambda t: len(t[0]))
    ncol = 3 if len(l) <= 3 else 3
    fig.legend(h, l, frameon=False, loc="lower center", ncol=ncol,
               bbox_to_anchor=(0.5, -0.02), handlelength=2.2, columnspacing=1.0)
    fig.subplots_adjust(bottom=0.34 if len(l) <= 3 else 0.42)
    p = OUT / "fig_depth_ladder.pdf"
    fig.savefig(p)
    plt.close(fig)
    print(f"wrote {p}")


# ---------------------------------------------------------------- Figure: lens
def fig_lens():
    """Modulation vs structure under the failing condition. Same axes on both
    panels so the difference in the failing-condition curve reads directly."""
    PANELS = [("modulation_depth", "Modulation", "fail_d2", "ref_d0"),
              ("structure", "Structure", "fail_F4", "ref_F1")]
    fig, axes = plt.subplots(1, 2, figsize=(COLW, 1.25), sharey=True)
    for ax, (ph, title, fail, ref) in zip(axes, PANELS):
        p = RES / "mechanism" / f"logit_lens_{ph}.csv"
        if not p.exists():
            ax.text(0.5, 0.5, "pending", ha="center", transform=ax.transAxes)
            continue
        agg = defaultdict(list)
        for r in csv.DictReader(open(p)):
            agg[(r["rung"], int(r["layer"]))].append(float(r["margin"]))
        layers = sorted({L for _, L in agg})
        for i, (key, label) in enumerate([(ref, "verdict supplied"),
                                          (fail, "derivation required")]):
            ys = [sum(agg[(key, L)]) / len(agg[(key, L)]) for L in layers]
            ls, mk = STYLE[i]
            ax.plot(layers, ys, ls, color=SERIES[i], label=label, linewidth=1.3,
                    marker=mk, markersize=2.2, markevery=4, zorder=3)
        ax.axhline(0, color=MUTED, linewidth=0.6, linestyle=(0, (1, 2)), zorder=2)
        ax.set_title(title, pad=3)
        ax.set_xlabel("layer")
        tidy(ax)
    axes[0].set_ylabel("log-prob margin\n(correct $-$ incorrect)")
    axes[0].legend(frameon=False, loc="upper left", handlelength=1.6,
                   borderaxespad=0.1, fontsize=6, labelspacing=0.2)
    p = OUT / "fig_logit_lens.pdf"
    fig.savefig(p)
    plt.close(fig)
    print(f"wrote {p}")


if __name__ == "__main__":
    fig_depth()
    fig_lens()
