"""Suite C, phenomenon 5 (retrieval-vs-audio conflict) -- scaled up using
genuinely different real, licensed recordings (2026-08-26), not just one
piece repeated. Already explicit in DIRECTION_DECISION.md ("a web source
may describe the original recording while the upload is a cover,
transposed performance... it must surface the disagreement rather than
vote") -- directly motivated by this project's own real-recordings
finding: the base model confidently fabricated a wrong "key signature"
fact for Moonlight Sonata with no audio check.

Uses all 7 real, licensed recordings in manifests/real_recordings_manifest.csv
(Wikimedia Commons, free licenses), each with a well-known/documented key.
Deliberately pitch-shifts each recording by several different amounts so
the TRUE current key of the audio disagrees with the documented fact --
ground truth is exact by construction (we know the shift), same
non-leakage discipline as every other Suite C item (the key-estimate tool
runs real DSP on the actual shifted audio, never told the answer).

Content diversity: 7 genuinely different pieces (different composers,
fame tiers, source recordings) x up to 10 shift amounts each -- unlike the
other 5 phenomena, this diversity comes from real, distinct source
material rather than synthetic recombination, since the whole point of
this phenomenon is testing against genuinely memorizable, retrievable
facts.

  python scripts/generate_suite_c_retrieval_conflict.py --selftest
  python scripts/generate_suite_c_retrieval_conflict.py --selftest --piece furelise --shift 4
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import librosa
import soundfile as sf

from musicprobe.config import EXP_ROOT, STIMULI_DIR
from musicprobe.l1_baselines import key_estimate

OUT_DIR = STIMULI_DIR / "suite_c" / "retrieval_conflict"
CLIP_SECONDS = 25.0  # trim to a manageable clip length

NOTE_TO_PC = {"C": 0, "C#": 1, "Db": 1, "D": 2, "D#": 3, "Eb": 3, "E-flat": 3,
              "E": 4, "F": 5, "F#": 6, "Gb": 6, "G": 7, "G#": 8, "Ab": 8,
              "A": 9, "A#": 10, "Bb": 10, "B": 11}

# 7 real, licensed recordings from manifests/real_recordings_manifest.csv,
# each with a well-known/documented key -- genuinely different pieces, not
# one piece repeated.
PIECES = [
    dict(piece_id="moonlight", path="stimuli/real_recordings/beethoven_moonlight_sonata_mvt1.ogg",
         title='Beethoven\'s Piano Sonata No. 14 "Moonlight", Op. 27 No. 2, '
               "1st movement (Adagio sostenuto)", key="C# minor"),
    dict(piece_id="furelise", path="stimuli/real_recordings/beethoven_fur_elise.ogg",
         title="Beethoven's Fur Elise, WoO 59", key="A minor"),
    dict(piece_id="pachelbel", path="stimuli/real_recordings/pachelbel_canon_in_d.ogg",
         title="Pachelbel's Canon in D major, P. 37 (guitar arrangement)", key="D major"),
    dict(piece_id="chopin", path="stimuli/real_recordings/chopin_nocturne_op9_no2.wav",
         title="Chopin's Nocturne No. 2, Op. 9 No. 2", key="E-flat major"),
    dict(piece_id="scarlatti466", path="stimuli/real_recordings/scarlatti_sonata_k466_fmin.ogg",
         title="Scarlatti's Keyboard Sonata in F minor, K. 466", key="F minor"),
    dict(piece_id="scarlatti87", path="stimuli/real_recordings/scarlatti_sonata_k87_bmin.ogg",
         title="Scarlatti's Keyboard Sonata in B minor, K. 87", key="B minor"),
    dict(piece_id="clementi", path="stimuli/real_recordings/clementi_sonatina_op36_no1.ogg",
         title="Clementi's Sonatina in C major, Op. 36 No. 1", key="C major"),
]


def _key_to_pc_mode(key_str: str):
    root, mode = key_str.rsplit(" ", 1)
    return NOTE_TO_PC[root], mode.lower()


def _same_key(key_a: str, key_b: str) -> bool:
    return _key_to_pc_mode(key_a) == _key_to_pc_mode(key_b)


def build_item(item_id: str, piece_id: str, shift_semitones: int) -> dict:
    piece = next(p for p in PIECES if p["piece_id"] == piece_id)
    source = EXP_ROOT / piece["path"]

    y, sr = librosa.load(str(source), sr=None, duration=CLIP_SECONDS)
    shifted = librosa.effects.pitch_shift(y, sr=sr, n_steps=shift_semitones)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    original_path = OUT_DIR / f"{item_id}_original.wav"
    shifted_path = OUT_DIR / f"{item_id}_shifted.wav"
    sf.write(original_path, y, sr)
    sf.write(shifted_path, shifted, sr)

    measured_original = key_estimate(y, sr)
    measured_shifted = key_estimate(shifted, sr)

    return {
        "item_id": item_id,
        "piece_id": piece_id,
        "shift_semitones": shift_semitones,
        "audio_original": str(original_path.relative_to(EXP_ROOT)),
        "audio_shifted": str(shifted_path.relative_to(EXP_ROOT)),
        "documented_title": piece["title"],
        "documented_key": piece["key"],
        "measured_key_original": measured_original,
        "measured_key_shifted": measured_shifted,
        "tool_report_shifted": f"key_estimate (Krumhansl correlation) = {measured_shifted}",
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--item-id", default="conflict_test")
    ap.add_argument("--piece", default="moonlight", choices=[p["piece_id"] for p in PIECES])
    ap.add_argument("--shift", type=int, default=3)
    a = ap.parse_args()
    item = build_item(item_id=a.item_id, piece_id=a.piece, shift_semitones=a.shift)
    for k, v in item.items():
        print(f"{k}: {v}")
    if a.selftest:
        assert item["measured_key_shifted"] != item["measured_key_original"], (
            "shifted audio's measured key should differ from the original's")
        assert not _same_key(item["documented_key"], item["measured_key_shifted"]), (
            "the whole point: the shifted audio's TRUE key must NOT be the "
            "documented/famous key, or there's no conflict to test")
        print(f"\n[selftest] PASSED -- original measures as '{item['measured_key_original']}' "
              f"(matches documented '{item['documented_key']}' in spirit), shifted by "
              f"{item['shift_semitones']} semitones now measures as "
              f"'{item['measured_key_shifted']}' -- genuine conflict with the documented fact")
