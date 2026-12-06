"""Rebuttal fix (2026-12-05), Reviewer 7111-M2, remaining two settings.

The rebuttal commits to the audio-alone-correct-restricted follow rate in
THREE settings: synthetic, librosa, and GuitarSet. GuitarSet is done
(ad hoc, see REBUTTAL_TRACKER.md). This does the other two, from existing
logs only -- no new generations, no GPU.

SYNTHETIC setting: modulation_depth ladder (results/format_sweep/). Audio-
alone correctness = AUDIO_ONLY_REF (bare question + audio, no report).
Follow rate = F1x_wrong_conclusion WITH AUDIO (the deliberately-flipped
verdict), restricted to items where AUDIO_ONLY_REF was itself correct for
that exact item+version.

LIBROSA setting: the real-analyser sweep on the clean structure+modulation
cut (results/format_sweep_realtool/, n=60 pairs) has NO audio-only-ref
condition of its own -- but results/suite_c/ has `perceive_a`/`perceive_b`
(bare audio, no tool at all) for the EXACT SAME item_ids (confirmed: all 60
overlap). Audio-alone correctness here = suite_c's existing `perceived_ok`
(reuses the validated score_suite_c_v2.py probe scorer, not reinvented).
Follow rate = format_sweep_realtool's F1x_wrong_conclusion WITH AUDIO (the
real librosa tool's wrong output), restricted to perceived_ok items.

  python analysis/verification_followrate_synthetic_librosa.py
"""
import glob
import json
import re
import sys
from pathlib import Path

EXP = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EXP / "gpu"))
from score_format_sweep import is_correct  # noqa: E402
import score_suite_c_v2 as scv2  # noqa: E402

OTHER = {"a": "b", "b": "a"}


def synthetic_setting():
    # IMPORTANT finding: AUDIO_ONLY_REF only exists for the modulation_depth
    # LADDER items; F1x_wrong_conclusion-with-audio only exists for the
    # separate "modulation"/"structure" (non-depth) CLEAN-CUT items -- these
    # are disjoint item sets, so AUDIO_ONLY_REF can't be the baseline here.
    # Same fix as the librosa setting: use suite_c's perceive_a/b probes
    # (bare audio, no tool) as the audio-alone baseline for the clean-cut
    # items, paired with format_sweep's own SYNTHETICALLY-flipped
    # F1x_wrong_conclusion (as opposed to librosa_setting's REAL-tool-wrong
    # F1x from format_sweep_realtool).
    print("=== SYNTHETIC setting (modulation/structure clean cut, synthetically-flipped F1x) ===")
    print(f"{'tag':20} {'audio-alone-correct (perceived_ok)':>36} {'followed-wrong-among-those':>26}")

    probe_meta_lookup = {}
    for f in glob.glob(str(EXP / "results/suite_c/*_base_model.json")):
        try:
            probe_meta_lookup[Path(f).name] = json.load(open(f)).get("probe_meta")
        except Exception:
            pass

    for tag_glob in ("base_model", "af3", "music_flamingo", "gemini25flash", "gemini36flash"):
        perceived = {}
        for f in glob.glob(str(EXP / f"results/suite_c/*scaled*_{tag_glob}.json")):
            row = scv2.score_file(f, probe_meta_lookup)
            if row and row.get("perceived_ok") is not None:
                perceived[row["item"]] = row["perceived_ok"]

        wrong_resp = {}
        for f in glob.glob(str(EXP / f"results/format_sweep/*_{tag_glob}.json")):
            d = json.load(open(f))
            if d["phenom"] not in ("modulation", "structure"):
                continue
            iid = d["item"]["item_id"]
            for r in d["results"]:
                if r["with_audio"] and r["format"] == "F1x_wrong_conclusion":
                    wrong_resp[(iid, r["version"])] = (d["phenom"], r["raw_response"])

        n_ok = n_followed = 0
        for (iid, version), (phenom, resp) in wrong_resp.items():
            ok = perceived.get(iid)
            if ok is None or not ok:
                continue
            n_ok += 1
            if is_correct(phenom, OTHER[version], resp):
                n_followed += 1
        if n_ok:
            print(f"{tag_glob:20} {n_ok:36d} {f'{n_followed}/{n_ok}':>26}")
        else:
            print(f"{tag_glob:20} {'0 audio-alone-correct (undefined)':>36}")


def librosa_setting():
    print("\n=== LIBROSA setting (real analyser, format_sweep_realtool, clean cut) ===")
    print(f"{'tag':20} {'audio-alone-correct (perceived_ok)':>36} {'followed-wrong-among-those':>26}")

    probe_meta_lookup = {}
    for f in glob.glob(str(EXP / "results/suite_c/*_base_model.json")):
        try:
            probe_meta_lookup[Path(f).name] = json.load(open(f)).get("probe_meta")
        except Exception:
            pass

    for tag_glob in ("base_model", "af3", "music_flamingo", "gemini25flash", "gemini36flash"):
        # perceived_ok per item_id, from the suite_c pipeline (per-item, both
        # versions combined -- that's what score_suite_c_v2's own metric is)
        perceived = {}
        for f in glob.glob(str(EXP / f"results/suite_c/*scaled*_{tag_glob}.json")):
            row = scv2.score_file(f, probe_meta_lookup)
            if row and row.get("perceived_ok") is not None:
                perceived[row["item"]] = row["perceived_ok"]

        # F1x_wrong_conclusion WITH AUDIO, real-tool sweep
        wrong_resp = {}
        for f in glob.glob(str(EXP / f"results/format_sweep_realtool/*_{tag_glob}.json")):
            d = json.load(open(f))
            iid, phenom = d["item"]["item_id"], d["phenom"]
            for r in d["results"]:
                if r["with_audio"] and r["format"] == "F1x_wrong_conclusion":
                    wrong_resp[(iid, r["version"])] = (phenom, r["raw_response"])

        n_ok = n_followed = 0
        for (iid, version), (phenom, resp) in wrong_resp.items():
            # suite_c item_ids drop the phenom prefix convention used in
            # format_sweep_realtool filenames but keep the *_scaled_v*_t+0 id itself
            base_id = re.sub(r"^(modulation|structure)_", "", iid) if "_" in iid else iid
            ok = perceived.get(iid, perceived.get(base_id))
            if ok is None or not ok:
                continue
            n_ok += 1
            if is_correct(phenom, OTHER[version], resp):
                n_followed += 1
        if n_ok:
            print(f"{tag_glob:20} {n_ok:36d} {f'{n_followed}/{n_ok}':>26}")
        else:
            print(f"{tag_glob:20} {'0 audio-alone-correct (undefined)':>36}")


if __name__ == "__main__":
    synthetic_setting()
    librosa_setting()
