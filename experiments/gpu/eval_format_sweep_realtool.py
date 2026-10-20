"""Format sweep with REAL MIR-tool output (reviewer point: the synthetic
`tool_report` is a hand-designed schema, not a running analyser's output).

Identical protocol to `eval_format_sweep.py`, but F1-F6 are built from
`analysis/mir_extractors.py` run on the actual stimulus audio:

  structure  -> chroma section self-similarity (Foote-style)
  modulation -> Krumhansl-Schmuckler key of first vs. second half
                + a major/minor triad-template per-bar chord track

F1/F3 state the *tool's* verdict (a rule applied to the real measurement),
which is not always right -- so each item records `tool_correct_{a,b}` and
the analysis can split "tool right" (the clean format comparison, now with
real tool output) from "tool wrong" (does the model follow the tool's wrong
verdict on F1 but its prior on F2-F6?).

  # on the pod, after rsyncing analysis/ + gpu/ and regenerating stimuli:
  python gpu/eval_format_sweep_realtool.py --model qwen --all-transpose --phenom structure,modulation
  python gpu/eval_format_sweep_realtool.py --model music_flamingo --all-transpose --phenom structure,modulation
  python gpu/eval_format_sweep_realtool.py --model af3 --all-transpose --phenom structure,modulation

Resume-safe (skips conditions already written). Reads item dicts from
results/suite_c/, audio from stimuli/suite_c/.
"""
import argparse
import glob
import json
import sys
import time
from pathlib import Path

GPU = Path(__file__).resolve().parent
EXP = GPU.parent
sys.path.insert(0, str(GPU))
sys.path.insert(0, str(EXP))
sys.path.insert(0, str(EXP / "analysis"))
from musicprobe.config import RESULTS_ROOT, EXP_ROOT  # noqa: E402
from eval_format_sweep import QUESTION, build_prompt, load_gen  # noqa: E402
import mir_extractors as mx  # noqa: E402

OUT = RESULTS_ROOT / "format_sweep_realtool"


# ---- format builders from real extractor output ----

def _fmt_structure(fields, verdict):
    s12, s13, s23 = (fields["section1_vs_section2"], fields["section1_vs_section3"],
                     fields["section2_vs_section3"])
    ident = "essentially identical to" if "ABA" in verdict or "ternary" in verdict else "unrelated to"
    return {
        "F1_verbatim_answer": f"analysis_result -- form: {verdict}",
        "F2_atomic_measure": f"analysis_result -- section1_vs_section3_similarity: {s13:g}",
        "F3_prose": (f"The analysis tool reports that the third section is {ident} "
                     f"the first section (self-similarity {s13:g})."),
        "F4_multifact_report": (f"structure_report: section1_vs_section2={s12:g}, "
                                f"section1_vs_section3={s13:g}, section2_vs_section3={s23:g}"),
        "F5_multifact_distr": (f"structure_report: tempo_bpm=112, global_key=C major, "
                               f"rms_db=-18.3, n_onsets=48, section1_vs_section2={s12:g}, "
                               f"section1_vs_section3={s13:g}, section2_vs_section3={s23:g}, "
                               f"duration_s=15.2"),
        "F6_json": json.dumps({"section_self_similarity":
                               {"s1_vs_s2": s12, "s1_vs_s3": s13, "s2_vs_s3": s23}}),
    }


def _fmt_modulation(fields, verdict):
    k1, k2, chords = fields["first_half_key"], fields["second_half_key"], fields["chord_report"]
    mode = k2.split()[1]
    return {
        "F1_verbatim_answer": f"analysis_result -- {verdict}",
        "F2_atomic_measure": f"analysis_result -- second_half_key: {k2}",
        "F3_prose": (f"From the midpoint the harmony re-centres on {k2}, a {mode} key."),
        "F4_multifact_report": f"chord_report: {chords}",
        "F5_multifact_distr": (f"chord_report: tempo_bpm=104, time_signature=4/4, "
                               f"first_half_key={k1}, rms_db=-15.5, {chords}, n_bars=16"),
        "F6_json": json.dumps({"first_half_key": k1, "second_half_key": k2,
                               "chords_by_bar": chords}),
    }


FMT = {"structure": _fmt_structure, "modulation": _fmt_modulation}


def _tool_correct(phenom, version, meta):
    if phenom == "structure":
        return meta["returns"] == (version == "a")     # a = ABA, b = ABC
    return meta["new_mode"] == ("major" if version == "a" else "minor")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--all-transpose", action="store_true")
    ap.add_argument("--phenom", default="structure,modulation")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    PHENOMENA = tuple(p.strip() for p in a.phenom.split(",") if p.strip())
    assert all(p in FMT for p in PHENOMENA), f"real-tool extractors only for {list(FMT)}"
    AUDIO_MODES = (False, True)
    tag = {"qwen": "base_model", "music_flamingo": "music_flamingo",
           "af3": "af3"}.get(a.model, a.model.replace("gemini-", "gemini").replace(".", "").replace("-", ""))
    OUT.mkdir(parents=True, exist_ok=True)

    pat = "scaled*_base_model.json" if a.all_transpose else "scaled*_t+0_base_model.json"
    items = []
    for phenom in PHENOMENA:
        for f in sorted(glob.glob(str(RESULTS_ROOT / "suite_c" / f"{phenom}_*{pat}"))):
            items.append((phenom, json.load(open(f))["item"]))
    if a.smoke:
        items = items[:1]
    print(f"{len(items)} items x 6 formats x 2 audio x 2 versions  [REAL TOOL]", flush=True)

    gen = load_gen(a.model)
    n = 0
    for phenom, it in items:
        target = OUT / f"{phenom}_{it['item_id']}_{tag}.json"
        rec = json.loads(target.read_text()) if target.exists() else {
            "item": it, "phenom": phenom, "model": a.model, "tag": tag,
            "tool": "librosa", "results": []}
        done = {r["condition"] for r in rec["results"]}

        # real extraction per version (once)
        ext = {}
        for v in ("a", "b"):
            fields, verdict, meta = mx.EXTRACT[phenom](it[f"audio_{v}"])
            ext[v] = {"fields": fields, "verdict": verdict, "meta": meta,
                      "tool_correct": bool(_tool_correct(phenom, v, meta))}
        rec["tool_correct_a"] = ext["a"]["tool_correct"]
        rec["tool_correct_b"] = ext["b"]["tool_correct"]
        rec["real_fields"] = {v: ext[v]["fields"] for v in ("a", "b")}

        for version in ("a", "b"):
            other = "b" if version == "a" else "a"
            audio = EXP_ROOT / it[f"audio_{version}"]
            fmts = FMT[phenom](ext[version]["fields"], ext[version]["verdict"])
            fmts["F1x_wrong_conclusion"] = FMT[phenom](
                ext[other]["fields"], ext[other]["verdict"])["F1_verbatim_answer"]
            for fname, fstr in fmts.items():
                for with_audio in AUDIO_MODES:
                    cond = f"{version}__{fname}__{'audio' if with_audio else 'noaudio'}"
                    if cond in done:
                        continue
                    prompt = build_prompt(phenom, fstr, with_audio)
                    t0 = time.time()
                    try:
                        resp = gen(prompt, audio if with_audio else None)
                    except Exception as e:
                        resp = f"[GEN ERROR: {e!r}]"
                    rec["results"].append({
                        "condition": cond, "version": version, "format": fname,
                        "with_audio": with_audio, "prompt": prompt,
                        "ground_truth": it.get(f"ground_truth_{version}") or f"version_{version}",
                        "tool_verdict": ext[version]["verdict"],
                        "tool_correct": ext[version]["tool_correct"],
                        "raw_response": resp, "elapsed_s": round(time.time() - t0, 2)})
                    n += 1
            target.write_text(json.dumps(rec, indent=1))
        if a.smoke:
            for r in rec["results"]:
                print("--", r["condition"], "| tool_ok", r["tool_correct"])
                print("   ", " ".join(r["raw_response"].split())[:200])
    print(f"done: {n} new generations -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
