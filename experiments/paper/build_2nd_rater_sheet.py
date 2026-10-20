"""2nd-rater sheet (checklist E2b, 2026-09-09) — reviewer flagged n=1 as a
data point, not a ceiling. Draws a 20-clip subset (4/phenomenon) from the
SAME 60 clips rater 1 (Rupali) already scored, with fresh opaque names, so
we can compute direct inter-rater agreement on shared items plus a pooled
accuracy. Mapping (old clip -> new clip) is in the key.

  python paper/build_2nd_rater_sheet.py
"""
import csv
import random
import shutil
from collections import defaultdict
from pathlib import Path

random.seed(909)
EXP = Path(__file__).resolve().parent.parent
KEY1 = EXP / "paper/human_baseline_key.csv"
SHEET1 = EXP / "paper/human_baseline_sheet.csv"
OUT_AUDIO = EXP / "paper/human_baseline_2nd_audio"
N_PER_PHENOM = 4

QUESTION = {  # copied from build_human_baseline.py
    "structure": "Does the third section return to the same material as the first "
                 "section, or introduce something new?",
    "cadence": "What kind of cadence ends this progression (authentic / perfect, "
               "deceptive, half, plagal), and what chord does it resolve to?",
    "modulation": "Does the harmony stay in one key throughout, or modulate to a new "
                  "key partway through? If it modulates, is the new key major or minor?",
    "motif": "The clip has two short phrases. Is the second phrase an exact "
             "transposition of the first (same interval sequence), or is at least one "
             "interval altered?",
    "scale": "Is the 4th scale degree (subdominant) natural, or raised a semitone "
             "(i.e. is the mode major/Ionian or Lydian)?",
}


def main():
    key1 = list(csv.DictReader(open(KEY1)))
    q_by_clip = {r["clip"]: r for r in csv.DictReader(open(SHEET1))}

    by_ph = defaultdict(list)
    for r in key1:
        by_ph[r["phenomenon"]].append(r)

    picked = []
    for ph, rows in by_ph.items():
        random.shuffle(rows)
        picked += rows[:N_PER_PHENOM]
    random.shuffle(picked)

    OUT_AUDIO.mkdir(parents=True, exist_ok=True)
    for f in OUT_AUDIO.glob("*.wav"):
        f.unlink()

    sheet = EXP / "paper/human_baseline_2nd_sheet.csv"
    key = EXP / "paper/human_baseline_2nd_key.csv"
    with open(sheet, "w", newline="") as fh, open(key, "w", newline="") as kh:
        w = csv.writer(fh); kw = csv.writer(kh)
        w.writerow(["clip", "question", "your_answer", "confidence_1to5", "notes"])
        kw.writerow(["clip_2nd", "clip_rater1", "phenomenon", "item", "version",
                     "ground_truth", "rater1_answer"])
        for i, r in enumerate(picked, 1):
            name = f"r2_{i:03d}.wav"
            src = Path(r["src_path"])
            if not src.exists():
                src = EXP / "paper/human_baseline_audio" / r["clip"]
            shutil.copy(src, OUT_AUDIO / name)
            w.writerow([name, QUESTION[r["phenomenon"]], "", "", ""])
            kw.writerow([name, r["clip"], r["phenomenon"], r["item"], r["version"],
                         r["ground_truth"], q_by_clip.get(r["clip"], {}).get("your_answer", "")])

    print(f"wrote {sheet} ({len(picked)} clips), {key}")
    print("by phenomenon:", dict((p, min(N_PER_PHENOM, len(v))) for p, v in by_ph.items()))


if __name__ == "__main__":
    main()
