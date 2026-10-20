"""Build the audio-only human baseline pack (checklist E2).

For a trained musician (Rupali). Each row = one audio clip + the SAME
analytical question the models were asked, audio only (no tool, no
annotation). She fills in an answer + a 1-5 confidence. We then score her
2AFC (both A and B of a minimal pair correct) and compare to the models'
audio_only 2AFC -- establishes whether the task is even doable from audio.

Clips are copied to paper/human_baseline_audio/ with opaque names
(hb_001.wav ...) so version A/B and phenomenon are not guessable from the
filename. The mapping lives in paper/human_baseline_key.csv.

  python paper/build_human_baseline.py
"""
import csv
import glob
import json
import random
import shutil
from pathlib import Path

random.seed(717)
EXP = Path(__file__).resolve().parent.parent
OUT_AUDIO = EXP / "paper/human_baseline_audio"
QUESTION = {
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
    # style/idiom dropped from the battery 2026-09-04 (musician review) -- see
    # paper/RUNDOWN.md §5.10.
}


def main():
    OUT_AUDIO.mkdir(parents=True, exist_ok=True)
    for f in OUT_AUDIO.glob("*.wav"):
        f.unlink()

    pairs = []  # (phenomenon, item_id, {a: path, b: path})
    for phenom in QUESTION:
        for bf in sorted(glob.glob(str(EXP / "results/suite_c" /
                                       f"{phenom}_*scaled*_t+0_base_model.json"))):
            d = json.load(open(bf))
            it = d["item"]
            pa = EXP / it["audio_a"]
            pb = EXP / it["audio_b"]
            if pa.exists() and pb.exists():
                pairs.append((phenom, it["item_id"], {"a": pa, "b": pb}))

    # build rows: one per (pair, version)
    rows = []
    for phenom, iid, ab in pairs:
        for v in ("a", "b"):
            rows.append({"phenom": phenom, "item": iid, "version": v, "src": ab[v]})
    random.shuffle(rows)
    # avoid the two versions of a pair sitting adjacent
    for i in range(1, len(rows)):
        if rows[i]["item"] == rows[i - 1]["item"]:
            for j in range(i + 1, len(rows)):
                if rows[j]["item"] != rows[i - 1]["item"]:
                    rows[i], rows[j] = rows[j], rows[i]
                    break

    sheet = EXP / "paper/human_baseline_sheet.csv"
    key = EXP / "paper/human_baseline_key.csv"
    with open(sheet, "w", newline="") as fh, open(key, "w", newline="") as kh:
        w = csv.writer(fh)
        kw = csv.writer(kh)
        w.writerow(["clip", "question", "your_answer", "confidence_1to5", "notes"])
        kw.writerow(["clip", "phenomenon", "item", "version", "ground_truth", "src_path"])
        for i, r in enumerate(rows, 1):
            name = f"hb_{i:03d}.wav"
            shutil.copy(r["src"], OUT_AUDIO / name)
            w.writerow([name, QUESTION[r["phenom"]], "", "", ""])
            gt_file = EXP / "results/suite_c" / f"{r['phenom']}_{r['item']}_base_model.json"
            gt = ""
            if gt_file.exists():
                gt = json.load(open(gt_file))["item"].get(f"ground_truth_{r['version']}", "")
            kw.writerow([name, r["phenom"], r["item"], r["version"], gt, str(r["src"])])

    print(f"wrote {sheet}  ({len(rows)} clips)")
    print(f"wrote {key}")
    print(f"clips in {OUT_AUDIO}")
    from collections import Counter
    print("by phenomenon:", dict(Counter(r["phenom"] for r in rows)))


if __name__ == "__main__":
    main()
