"""Audio-only open-ended task (2026-12-05), Reviewer 7111-M1 point 1.

WHY. The reviewer's concern: everywhere in the paper, audio either does
nothing (audio-only accuracy at/below chance on the synthetic/GuitarSet
tasks) or gets ignored in favor of a wrong tool report. That leaves it
unclear whether audio ever contributes anything in this pipeline at all. A
genuinely open-ended, non-binary, non-derivation task where audio access
should obviously help is the natural control -- if models fail here too, the
paper's claim is about something deeper than "models ignore audio". If they
succeed, it shows audio access per se is not the limiting factor; the
multi-step tool-report derivation specifically is.

TASK. Tempo estimation (BPM), continuous open-ended answer, no multiple
choice, no minimal pair, no "report" to derive from at all -- reusing the
repo's own pre-existing `musicprobe/generators/tempo_meter.py` stimulus
generator (sample-accurate numpy click tracks, BPM drawn continuously from
U(55,185) specifically so a round-number guessing prior, e.g. "probably
120", is detectable against the ground truth distribution). No new stimulus
design was needed -- this generator already existed, unused.

CONDITIONS, same prompt text, audio attached or not:
  with_audio     the click track is attached
  no_audio       bare question, no audio at all -- the guessing-prior control

SCORING. Continuous, not pair-accuracy: mean absolute error (MAE) in BPM, and
fraction of answers within +/-15 BPM of ground truth, for each condition. A
large MAE drop with audio = audio genuinely informative here, in contrast to
the near/below-chance audio-only numbers everywhere else in the paper.

  python gpu/eval_tempo_bpm.py --model qwen --limit 30
  python gpu/eval_tempo_bpm.py --model af3

Writes results/tempo_bpm/tempo_bpm_<tag>.json and prints the MAE/tolerance
table.
"""
import argparse
import json
import re
import sys
from pathlib import Path

GPU = Path(__file__).resolve().parent
EXP = GPU.parent
sys.path.insert(0, str(GPU))
sys.path.insert(0, str(EXP))
import numpy as np  # noqa: E402

from musicprobe.config import RESULTS_ROOT  # noqa: E402
from musicprobe.generators import tempo_meter  # noqa: E402
from eval_format_sweep import load_gen  # noqa: E402

QUESTION = ("Listen to this audio clip of a click track and estimate its tempo "
            "in beats per minute (BPM). Answer with a single number only.")
TOLERANCE_BPM = 15.0


def parse_bpm(resp):
    if not resp:
        return None
    m = re.search(r"(\d+(?:\.\d+)?)", resp)
    return float(m.group(1)) if m else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--seed", type=int, default=20261205)
    a = ap.parse_args()

    rng = np.random.default_rng(a.seed)
    rows = [r for r in tempo_meter.generate(rng) if r.task == "tempo_bpm"]
    if a.limit:
        rows = rows[:a.limit]
    print(f"{len(rows)} tempo_bpm items, model={a.model}", flush=True)

    gen = load_gen(a.model)
    out_rows = []
    for i, r in enumerate(rows):
        audio_path = str(EXP / r.audio_path)
        truth = float(r.ground_truth)
        for cond, audio in (("with_audio", audio_path), ("no_audio", None)):
            resp = gen(QUESTION, audio)
            guess = parse_bpm(resp)
            err = abs(guess - truth) if guess is not None else None
            out_rows.append({"stimulus_id": r.stimulus_id, "condition": cond,
                              "truth_bpm": truth, "guess_bpm": guess,
                              "abs_error": err, "response": " ".join(resp.split())[:150]})
        if (i + 1) % 10 == 0:
            print(f"  {i+1}/{len(rows)}", flush=True)

    out_dir = RESULTS_ROOT / "tempo_bpm"
    out_dir.mkdir(parents=True, exist_ok=True)
    p = out_dir / f"tempo_bpm_{a.model}.json"
    json.dump(out_rows, open(p, "w"), indent=1)
    print(f"\nwrote {p}")

    print(f"\n{'condition':12} {'MAE (BPM)':>10} {'% within +/-15':>15} {'n (parsed/total)':>18}")
    for cond in ("with_audio", "no_audio"):
        errs = [r["abs_error"] for r in out_rows if r["condition"] == cond and r["abs_error"] is not None]
        n_total = sum(1 for r in out_rows if r["condition"] == cond)
        mae = sum(errs) / len(errs) if errs else float("nan")
        within = 100 * sum(1 for e in errs if e <= TOLERANCE_BPM) / len(errs) if errs else float("nan")
        print(f"{cond:12} {mae:10.1f} {within:14.1f}% {len(errs):>8}/{n_total:<8}")


if __name__ == "__main__":
    main()
