"""Format sweep (2026-09-03) -- the one non-derivative experiment.

Question: does the FORMAT of a supplied measurement determine whether an
audio-LLM uses it? Same underlying fact, 6 presentations, with/without
audio, minimal-pair 2AFC.

Phenomena: structure (rule: sim>=0.9 => ABA) and cadence (rule: V->I
authentic, V->vi deceptive). Both need a theory rule applied to the fact,
so this is not trivial copying.

Formats, same fact:
  F1 verbatim_answer   the conclusion stated outright
  F2 atomic_measure    one number/token, rule still needed
  F3 prose             one fact in a sentence
  F4 multifact_report  our current bundled "structure_report: a=..,b=..,c=.."
  F5 multifact_distr   F4 + 4 irrelevant fields
  F6 json              nested JSON dict

Conditions: F1..F6 x {no_audio, with_audio}. Prompt is plain (no schema).

  python gpu/eval_format_sweep.py --model qwen
  python gpu/eval_format_sweep.py --model music_flamingo
  python gpu/eval_format_sweep.py --model af3
  python gpu/eval_format_sweep.py --model gemini-2.5-flash
  python gpu/eval_format_sweep.py --model qwen --smoke
"""
import argparse
import glob
import json
import re
import time
from pathlib import Path

GPU = Path(__file__).resolve().parent
EXP = GPU.parent
import sys
sys.path.insert(0, str(GPU))
sys.path.insert(0, str(EXP))
from musicprobe.config import RESULTS_ROOT, EXP_ROOT  # noqa: E402

QUESTION = {
    "structure": "This piece has three sections. Does the third section return to the "
                 "same material as the first section, or does it introduce something new? "
                 "Answer in one sentence, starting with 'The third section'.",
    "cadence": "How does this short progression end -- is it an authentic cadence or a "
               "deceptive cadence? Answer in one sentence, naming the cadence type.",
    "scale": "Is this melody in a Lydian mode (raised 4th scale degree) or a "
             "major / Ionian mode (natural 4th scale degree)? Answer in one sentence.",
    "modulation": "Does this progression modulate to a new key partway through, and if "
                  "so is the new key major or minor? Answer in one sentence.",
    # generated depth-ladder items ask exactly the shipped modulation question,
    # so scoring and phrasing stay comparable
    "modulation_depth": "Does this progression modulate to a new key partway through, and if "
                        "so is the new key major or minor? Answer in one sentence.",
    "cadence_depth": "How does this short progression end -- is it an authentic cadence or a "
                     "deceptive cadence? Answer in one sentence, naming the cadence type.",
    "structure_depth": "This piece has three sections. Does the third section return to the "
                       "same material as the first section, or does it introduce something new? "
                       "Answer in one sentence, starting with 'The third section'.",
}


def sim13(tr):
    m = re.search(r"section1_vs_section3=(-?[\d.]+)", tr)
    return float(m.group(1)) if m else float("nan")


def sim12_23(tr):
    a = re.search(r"section1_vs_section2=(-?[\d.]+)", tr)
    b = re.search(r"section2_vs_section3=(-?[\d.]+)", tr)
    return (float(a.group(1)) if a else 0.7), (float(b.group(1)) if b else 0.3)


def bar_chord(tr, b):
    m = re.search(rf"bar{b}=([A-G][#b]?m?(?:aj)?7?)", tr)
    return m.group(1) if m else "?"


def formats_structure(tr, version, gt=None):
    s13 = sim13(tr)
    s12, s23 = sim12_23(tr)
    returns = s13 >= 0.9
    concl = ("ABA / ternary -- the third section is a return of the opening section"
             if returns else
             "through-composed -- the third section is new material, not a return")
    return {
        "F1_verbatim_answer": f"analysis_result -- form: {concl}",
        "F2_atomic_measure": f"analysis_result -- section1_vs_section3_similarity: {s13:g}",
        "F3_prose": (f"The analysis tool reports that the third section is "
                     + ("essentially identical to" if returns else "unrelated to")
                     + f" the first section (self-similarity {s13:g})."),
        "F4_multifact_report": (f"structure_report: section1_vs_section2={s12:g}, "
                                f"section1_vs_section3={s13:g}, section2_vs_section3={s23:g}"),
        "F5_multifact_distr": (f"structure_report: tempo_bpm=112, global_key=C major, "
                               f"rms_db=-18.3, n_onsets=48, section1_vs_section2={s12:g}, "
                               f"section1_vs_section3={s13:g}, section2_vs_section3={s23:g}, "
                               f"duration_s=13.2"),
        "F6_json": json.dumps({"section_self_similarity": {
            "s1_vs_s2": s12, "s1_vs_s3": s13, "s2_vs_s3": s23}}),
        # --- semantic bridge ladder, rungs B and C (2026-09-15) ---
        # Rung A is F2_atomic_measure and rung D is F1_verbatim_answer above --
        # they are not duplicated here, so the ladder costs only these two new
        # conditions per item for models already run. Each rung adds exactly one
        # thing to the rung before it, so a recovery between two adjacent rungs
        # localises the failure to the piece that was just added.
        # B = A + what the number MEANS (no task rule).
        "F2b_measure_meaning": (
            f"analysis_result -- section1_vs_section3_similarity: {s13:g}\n"
            "(section1_vs_section3_similarity is a 0-1 self-similarity score: a "
            "score of 1 means the two sections are identical material, and a "
            "score of 0 means they share no material.)"),
        # C = B + the task rule, stated in both directions so neither answer is
        # hinted at. Still stops short of stating the conclusion -- that is D.
        "F2c_measure_meaning_rule": (
            f"analysis_result -- section1_vs_section3_similarity: {s13:g}\n"
            "(section1_vs_section3_similarity is a 0-1 self-similarity score: a "
            "score of 1 means the two sections are identical material, and a "
            "score of 0 means they share no material.)\n"
            "(If sections 1 and 3 are identical, the form is ABA / ternary. If "
            "sections 1 and 3 are not identical, the form is through-composed.)"),
        # --- wrong-rule control (2026-09-15): the ladder's F1x ---
        # Identical to rung C except the rule's mapping is inverted, so
        # following it yields the WRONG answer while the measurement and its
        # gloss still point at the right one. Near 0% => rules are copied, not
        # reasoned with, exactly as verdicts are, and "supplying the rule helps"
        # collapses into "the rule made the answer more copyable". Near C's
        # accuracy => the model reasons from the measurement and overrides a
        # false rule. Without this cell the ladder's C-recovery is ambiguous.
        "F2c_inverted_rule": (
            f"analysis_result -- section1_vs_section3_similarity: {s13:g}\n"
            "(section1_vs_section3_similarity is a 0-1 self-similarity score: a "
            "score of 1 means the two sections are identical material, and a "
            "score of 0 means they share no material.)\n"
            "(If sections 1 and 3 are identical, the form is through-composed. "
            "If sections 1 and 3 are not identical, the form is ABA / ternary.)"),
    }


def formats_cadence(tr, version, gt=None):
    b7, b8 = bar_chord(tr, 7), bar_chord(tr, 8)
    b1 = bar_chord(tr, 1)  # tonic reference (bars 1-6 identical across versions)
    # version a = authentic (V-I), version b = deceptive (V-vi) -- fixed by
    # the generator, transposition-invariant. (b8==b1 also identifies it.)
    authentic = version == "a"
    concl = (f"authentic cadence (V-I): the dominant ({b7}) resolves to the tonic ({b8})"
             if authentic else
             f"deceptive cadence (V-vi): the dominant ({b7}) resolves to {b8} (vi), not the tonic")
    chords = ", ".join(f"bar{i}={bar_chord(tr, i)}" for i in range(1, 9))
    return {
        "F1_verbatim_answer": f"analysis_result -- cadence: {concl}",
        "F2_atomic_measure": f"analysis_result -- bar7_chord: {b7}, bar8_chord: {b8}, tonic: {b1}",
        "F3_prose": (f"The analysis tool reports that the progression moves from {b7} "
                     f"in bar 7 to {b8} in bar 8 (the tonic is {b1})."),
        "F4_multifact_report": f"chord_report: {chords}",
        "F5_multifact_distr": (f"chord_report: tempo_bpm=96, time_signature=4/4, "
                               f"rms_db=-16.1, {chords}, n_notes=31"),
        "F6_json": json.dumps({"tonic": b1, "chords_by_bar": {
            str(i): bar_chord(tr, i) for i in range(1, 9)}}),
    }


def _notes_used(tr):
    m = re.search(r"notes_used:\s*([^|]+)", tr)
    return m.group(1).strip() if m else "?"


_PCNAME = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
_NAMEPC = {"C": 0, "C#": 1, "DB": 1, "D": 2, "D#": 3, "EB": 3, "E": 4, "F": 5,
           "F#": 6, "GB": 6, "G": 7, "G#": 8, "AB": 8, "A": 9, "A#": 10, "BB": 10, "B": 11}


def formats_scale(tr, version, gt=None):
    notes = _notes_used(tr)
    m = re.search(r"tonal_center:\s*([A-G][#b]?)", tr)
    center = m.group(1) if m else "C"
    cpc = _NAMEPC.get(center.upper(), 0)
    nat4 = _PCNAME[(cpc + 5) % 12]
    raised4 = _PCNAME[(cpc + 6) % 12]
    # version a = Lydian (raised 4th), b = Ionian (natural 4th) -- consistent
    # across transpositions (verified from the tool reports)
    raised = version == "a"
    deg4 = raised4 if raised else nat4
    concl = (f"{center} Lydian -- the 4th degree is raised ({raised4})" if raised
             else f"{center} major / Ionian -- the 4th degree is natural ({nat4})")
    return {
        "F1_verbatim_answer": f"analysis_result -- mode: {concl}",
        "F2_atomic_measure": f"analysis_result -- scale_degree_4: {'raised' if raised else 'natural'} ({deg4})",
        "F3_prose": (f"The melody's fourth scale degree is {deg4}, "
                     + ("a raised (augmented) fourth above the tonic."
                        if raised else "a perfect fourth above the tonic.")),
        "F4_multifact_report": f"scale_report: tonal_center={center}, notes_used=[{notes}]",
        "F5_multifact_distr": (f"scale_report: tempo_bpm=100, rms_db=-17.0, n_notes=7, "
                               f"range_semitones=12, tonal_center={center}, "
                               f"notes_used=[{notes}], duration_s=8.0"),
        "F6_json": json.dumps({"tonal_center": center,
                               "notes_used": [x.strip() for x in notes.split(",")]}),
    }


_GT_KEYS = re.compile(r"modulates from (.+?) to (.+?) at bar 9")


def modulation_keys(gt, major):
    """(home_key, target_key) for THIS item, from its ground truth.

    2026-09-21 fix. These were hardcoded "G major"/"A minor" -- the t+0 values --
    so for the other four transpositions the report shown to the model named the
    wrong tonic (ground_truth correctly says D# major, C minor, ...). The
    major/minor class word stayed right, which is why the defect did not move
    the score, but the report was factually wrong 4 times in 5.
    """
    m = _GT_KEYS.search(gt or "")
    if m:
        return m.group(1).strip(), m.group(2).strip()
    return "C major", ("G major" if major else "A minor")     # t+0 fallback


def formats_modulation(tr, version, gt=None):
    b9 = bar_chord(tr, 9)
    # a: second half a major key (V/V); b: a minor key (vi)
    major = version == "a"
    home, target = modulation_keys(gt, major)
    concl = (f"modulates at bar 9 to a new MAJOR key ({target})" if major
             else f"modulates at bar 9 to a new MINOR key ({target})")
    chords = ", ".join(f"bar{i}={bar_chord(tr, i)}" for i in range(1, 17))
    return {
        "F1_verbatim_answer": f"analysis_result -- {concl}",
        # unchanged manipulation (still no home key) -- only the tonic is now
        # correct per transposition. Kept as-is so the published cell stays
        # comparable; F2h below is the specified counterpart.
        "F2_atomic_measure": f"analysis_result -- bars9_16_key: {target}",
        # F2 + the opening key. F2 alone never states that bars 9-16 DIFFER from
        # the opening, so "it does not modulate, it remains in <key>" is a
        # defensible reading of it -- and is verbatim what every model returns,
        # scoring 0%. This variant supplies the missing premise and nothing
        # else, so the pair measures how much of F2's floor is
        # under-specification rather than failure to derive.
        "F2h_measure_with_home": (f"analysis_result -- home_key: {home}, "
                                  f"bars9_16_key: {target}"),
        "F3_prose": (f"From bar 9 the harmony re-centres on {target}, a {'major' if major else 'minor'} key "
                     f"(pivot chord {b9})."),
        "F4_multifact_report": f"chord_report: {chords}",
        "F5_multifact_distr": (f"chord_report: tempo_bpm=104, time_signature=4/4, "
                               f"first_key=C major, rms_db=-15.5, {chords}, n_bars=16"),
        "F6_json": json.dumps({"chords_by_bar": {str(i): bar_chord(tr, i) for i in range(1, 17)}}),
        # --- semantic bridge ladder, rungs B and C (2026-09-15) ---
        # See formats_structure for the design note. A = F2_atomic_measure,
        # D = F1_verbatim_answer. Note the modulation rung A ("bars9_16_key:
        # G major") is already a shade more semantic than the structure one
        # ("similarity: 1.0") -- it names a key rather than giving a bare
        # number -- so the two phenomena are not perfectly matched in how far
        # rung A sits from the answer. Worth stating if the ladders differ.
        "F2b_measure_meaning": (
            f"analysis_result -- bars9_16_key: {'G major' if major else 'A minor'}\n"
            "(bars9_16_key is the key the passage is in from bar 9 to the end. "
            "The piece begins in C major.)"),
        "F2c_measure_meaning_rule": (
            f"analysis_result -- bars9_16_key: {'G major' if major else 'A minor'}\n"
            "(bars9_16_key is the key the passage is in from bar 9 to the end. "
            "The piece begins in C major.)\n"
            "(If bars9_16_key is a different key from the opening key, the piece "
            "modulates. The new key is major or minor according to that key's own "
            "quality.)"),
        # Wrong-rule control -- see formats_structure for the design note.
        # NOTE: this is a larger textual delta from rung C than the structure
        # version is. C's modulation rule is phrased relationally ("according to
        # that key's own quality"), which has no clean one-word inversion, so the
        # mapping is spelled out explicitly instead. The structure pair is the
        # tighter minimal pair of the two; prefer it if only one is reported.
        "F2c_inverted_rule": (
            f"analysis_result -- bars9_16_key: {'G major' if major else 'A minor'}\n"
            "(bars9_16_key is the key the passage is in from bar 9 to the end. "
            "The piece begins in C major.)\n"
            "(If bars9_16_key names a major key, the piece modulates to a MINOR "
            "key. If bars9_16_key names a minor key, the piece modulates to a "
            "MAJOR key.)"),
    }


def _tr_field(tr, key):
    r"""Read a PIPE-DELIMITED field from a generated tool report.

    The leading `\|` matters: the report starts with a comma-separated
    chord_report that also contains `bar7=`/`bar8=`, so an unanchored search
    finds that one first and returns "E, bar8=A" instead of "E". Anchoring to
    the pipe picks the dedicated field. Values may contain commas
    (bar8_pitches=A,C#,E), so the value class stops only at the next pipe."""
    m = re.search(rf"\|\s*{key}=([^|]+)", tr)
    return m.group(1).strip() if m else "?"


def formats_modulation_depth(tr, version, gt=None):
    """Derivation-depth ladder for the generated modulation items.

    d1/d2/d3 present the SAME fact at increasing derivation depth, so accuracy
    across them is an effective-derivation-budget curve rather than a binary.
    Unlike formats_modulation these are all computed FROM the item's own tool
    report, so every item yields different prompt text -- which is the whole
    reason this generator exists.
    """
    target = _tr_field(tr, "target_key")        # e.g. "A minor"
    pivot = _tr_field(tr, "pivot_bar9")         # e.g. "E7"
    pitches = _tr_field(tr, "pivot_pitches")    # e.g. "E,G#,B,D"
    home = _tr_field(tr, "home_key")
    chords = _tr_field(tr, "chord_report") if "chord_report=" in tr else \
        tr.split("|")[0].replace("chord_report:", "").strip()
    quality = "MAJOR" if target.endswith("major") else "MINOR"
    return {
        # 0 steps -- the verdict, for the top of the ladder
        "d0_verdict": (f"analysis_result -- modulates at bar 9 to a new "
                       f"{quality} key ({target})"),
        # 1 step -- the target key is named; classify its quality.
        # home_key is included here for the SAME reason d2/d3 carry it: without
        # it the prompt never establishes that bars 9-16 differ from the
        # opening, and the model rightly answers "does not modulate, it remains
        # in <key>" -- scored wrong, but a prompt artefact, not a derivation
        # failure. The first version omitted it and read 0%.
        "d1_target_key": (f"analysis_result -- home_key: {home}, "
                          f"bars9_16_key: {target}"),
        # 2 steps -- the pivot chord is named; identify what it tonicises, then
        # classify. Requires knowing X7 acts as V7 of the key a fifth below.
        "d2_pivot_chord": (f"analysis_result -- home_key: {home}, "
                           f"pivot_chord_bar9: {pivot}"),
        # d2 + the rule needed to close it. This is the minimal pair the
        # rule-vector patching uses: identical text except for the added
        # parenthetical, and unlike the shipped B/C pair it sits on items whose
        # prompts actually differ from each other. Both directions of the
        # major/minor mapping are stated, so neither answer is hinted.
        "d2r_pivot_chord_rule": (
            f"analysis_result -- home_key: {home}, pivot_chord_bar9: {pivot}\n"
            "(A dominant seventh chord on X acts as V7 of the key whose tonic "
            "lies a perfect fifth below X. Whether that key is major or minor "
            "follows its degree in the home key: the keys on degrees IV, V and "
            "flat-VII are major; the keys on degrees ii, iii and vi are minor.)"),
        # 3 steps -- only the pitches; spell the chord, identify the pivot
        # function, find the target, classify.
        "d3_pivot_pitches": (f"analysis_result -- home_key: {home}, "
                             f"bar9_pitches: {pitches}"),
        # the bundled report, for comparability with the shipped F4
        "d_full_report": f"chord_report: {chords}",
    }


def formats_cadence_depth(tr, version, gt=None):
    """Depth ladder for the generated cadence items -- the second phenomenon,
    so the ladder is not resting on modulation alone. Same shape as
    formats_modulation_depth: one fact, four distances from the answer."""
    home = _tr_field(tr, "home_key")
    b7, b8 = _tr_field(tr, "bar7"), _tr_field(tr, "bar8")
    func = _tr_field(tr, "bar8_function")
    pitches = _tr_field(tr, "bar8_pitches")
    chords = tr.split("|")[0].replace("chord_report:", "").strip()
    concl = "authentic cadence (V-I)" if version == "a" else "deceptive cadence (V-vi)"
    return {
        "d0_verdict": f"analysis_result -- cadence: {concl}",
        "d1_target_key": (f"analysis_result -- home_key: {home}, "
                          f"bar8_function: {func}"),
        "d2_pivot_chord": (f"analysis_result -- home_key: {home}, "
                           f"bar7: {b7}, bar8: {b8}"),
        "d3_pivot_pitches": (f"analysis_result -- home_key: {home}, "
                             f"bar7: {b7}, bar8_pitches: {pitches}"),
        "d_full_report": f"chord_report: {chords}",
    }


def formats_structure_depth(tr, version, gt=None):
    """Depth ladder for the generated structure items -- the third phenomenon.
    Same four-rung shape as the modulation and cadence ladders."""
    home = _tr_field(tr, "home_key")
    label = _tr_field(tr, "s13_label")
    s13 = _tr_field(tr, "s13")
    p1 = _tr_field(tr, "section1_pitches")
    p3 = _tr_field(tr, "section3_pitches")
    report = tr.split("|")[0].replace("structure_report:", "").strip()
    concl = ("ABA / ternary -- the third section is a return of the opening section"
             if version == "a" else
             "through-composed -- the third section is new material, not a return")
    return {
        "d0_verdict": f"analysis_result -- form: {concl}",
        "d1_target_key": (f"analysis_result -- home_key: {home}, "
                          f"section1_vs_section3: {label}"),
        "d2_pivot_chord": (f"analysis_result -- home_key: {home}, "
                           f"section1_vs_section3_similarity: {s13}"),
        "d3_pivot_pitches": (f"analysis_result -- home_key: {home}, "
                             f"section1_pitches: {p1}, section3_pitches: {p3}"),
        "d_full_report": f"structure_report: {report}",
    }


FMT = {"structure": formats_structure, "cadence": formats_cadence,
       "scale": formats_scale, "modulation": formats_modulation,
       "modulation_depth": formats_modulation_depth,
       "cadence_depth": formats_cadence_depth,
       "structure_depth": formats_structure_depth}


def build_prompt(phenom, fmt_string, with_audio):
    lead = ("Evidence from an automatic analysis tool is given below. Use it.\n"
            if not with_audio else
            "You are given the audio and evidence from an automatic analysis tool.\n")
    return f"{lead}\n{fmt_string}\n\n{QUESTION[phenom]}"


_LOADED = {}  # model key -> loaded weights, so a second load_gen() call reuses them


def load_gen(model, max_new_tokens=None, prefill=None):
    """max_new_tokens=None keeps each backend's historical default (200 for
    Qwen, 400 for the Flamingo models) so previously-collected conditions stay
    comparable; pass an explicit value to override it for ANY backend.
    Weights are loaded once per process and shared between generators.

    Original note: max_new_tokens defaults to 200, the value every existing sweep used --
    do not change that default or previously-collected conditions stop being
    comparable. Chain-of-thought prompts need more: Qwen spends the whole 200
    on preamble and never reaches its answer, which reads as 0% accuracy when
    it is really truncation."""
    if model == "qwen":
        from train_track_d import load_qwen_omni_for_training
        import torch
        if "qwen" not in _LOADED:
            _m, _p, _ = load_qwen_omni_for_training(); _m.eval()
            _LOADED["qwen"] = (_m, _p)
        m, p = _LOADED["qwen"]
        mnt = max_new_tokens or 200

        def g(prompt, audio):
            content = ([{"type": "audio", "audio": str(audio)}] if audio else []) + \
                      [{"type": "text", "text": prompt}]
            if prefill is not None:
                # assistant-turn prefill (text-only): the reply is forced to
                # continue from this text; it is prepended to the return value.
                assert not audio, "prefill is only implemented for text-only prompts"
                text = p.apply_chat_template([{"role": "user", "content": content}],
                                             add_generation_prompt=True, tokenize=False) + prefill
                inp = p(text=text, return_tensors="pt").to(m.device)
                with torch.no_grad():
                    out = m.generate(**inp, max_new_tokens=mnt, do_sample=False, return_audio=False)
                if isinstance(out, tuple):
                    out = out[0]
                return prefill + p.batch_decode(out[:, inp["input_ids"].shape[1]:],
                                                skip_special_tokens=True)[0]
            inp = p.apply_chat_template([{"role": "user", "content": content}],
                                        add_generation_prompt=True, tokenize=True,
                                        return_dict=True, return_tensors="pt").to(m.device)
            with torch.no_grad():
                out = m.generate(**inp, max_new_tokens=mnt, do_sample=False, return_audio=False)
            if isinstance(out, tuple):
                out = out[0]
            return p.batch_decode(out[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)[0]
        return g
    if model.startswith("gemini"):
        import eval_gemini_suite_c as gm
        gm.MODEL = model
        return lambda prompt, audio: gm.call_gemini(None, None, prompt,
                                                    Path(audio) if audio else None)
    import eval_suite_c_flamingo as fl
    if model not in _LOADED:
        _LOADED[model] = fl.load_model(model)
    mdl, proc = _LOADED[model]
    mnt = max_new_tokens or 400
    return lambda prompt, audio: fl.generate(mdl, proc, prompt, audio, max_new_tokens=mnt, prefill=prefill)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--audio-only-ref", action="store_true",
                    help="run ONLY the audio-only reference condition: the bare "
                         "question plus the stimulus, no report. Written as format "
                         "AUDIO_ONLY_REF so it sits beside the ladder rungs. (2026-09-24: "
                         "needed so the perception baseline exists on the same 72 "
                         "generated items as the ladder, for open and frontier models.)")
    ap.add_argument("--noaudio", action="store_true",
                    help="only the no-audio conditions (for slow audio APIs)")
    ap.add_argument("--items-from", default="suite_c",
                    help="where to read item definitions from. suite_c (default) has only "
                         "the 12 t+0 items; format_sweep has all 30 per phenomenon, which "
                         "is what --all-transpose needs to actually do anything. Any "
                         "other value is read as a results/ subdirectory (e.g. suite_gen, "
                         "the parametric generator's output), whose files are not "
                         "transposition-named so the scaled*/t+0 filter is skipped.")
    ap.add_argument("--all-transpose", action="store_true",
                    help="use all 5 transpositions per content item, not just t+0 "
                         "(5x data; still cluster-bootstrap by content for significance)")
    ap.add_argument("--phenom", default="structure,cadence,scale,modulation",
                    help="comma-separated subset to run (default: all 4). "
                         "e.g. --phenom structure,modulation for the fast clean-phenomena pass")
    a = ap.parse_args()
    PHENOMENA = tuple(p.strip() for p in a.phenom.split(",") if p.strip())
    AUDIO_MODES = (False,) if a.noaudio else (False, True)
    tag = {"qwen": "base_model", "music_flamingo": "music_flamingo",
           "af3": "af3"}.get(a.model, a.model.replace("gemini-", "gemini").replace(".", "").replace("-", ""))
    outdir = RESULTS_ROOT / "format_sweep"
    outdir.mkdir(parents=True, exist_ok=True)

    items = []
    pat = "scaled*_base_model.json" if a.all_transpose else "scaled*_t+0_base_model.json"
    # 2026-09-15: results/suite_c/ only carries the 12 t+0 item definitions, so
    # --all-transpose was silently a no-op -- it globbed the same 12 files and
    # printed the same count. The transposed item definitions DO exist, embedded
    # as the "item" key of the scored results/format_sweep/*_base_model.json
    # files (30 per phenomenon). --items-from format_sweep reads them from
    # there, which is what the n=60 conditions need. Default is unchanged.
    src_dir = a.items_from
    if src_dir not in ("suite_c", "format_sweep"):
        pat = "*_base_model.json"   # generated suites aren't transposition-named
    for phenom in PHENOMENA:
        for f in sorted(glob.glob(str(RESULTS_ROOT / src_dir / f"{phenom}_*{pat}"))):
            d = json.load(open(f))
            items.append((phenom, d["item"]))
    if a.items_from == "format_sweep" and not a.all_transpose:
        items = [(p, it) for p, it in items if it["item_id"].endswith("_t+0")]
    if a.smoke:
        items = items[:1]
    print(f"{len(items)} items x 6 formats x 2 audio x 2 versions", flush=True)

    gen = load_gen(a.model)
    n = 0
    for phenom, it in items:
        target = outdir / f"{phenom}_{it['item_id']}_{tag}.json"
        if a.smoke:
            # 2026-09-15: smoke deliberately re-runs every condition (done is
            # reset below), but it used to load the existing file into `rec` and
            # then append -- so a smoke run against an already-populated tag
            # wrote a SECOND copy of all 28 conditions into it. The documented
            # smoke command targets `qwen`, i.e. the base_model files the paper
            # is built from. Send smoke output to its own file instead.
            target = outdir / f"{phenom}_{it['item_id']}_{tag}__smoke.json"
        if target.exists() and not a.smoke:
            done = {r["condition"] for r in json.load(open(target)).get("results", [])}
        else:
            done = set()
        rec = {"item": it, "phenom": phenom, "model": a.model, "tag": tag, "results": []}
        if target.exists() and not a.smoke:
            rec = json.load(open(target))
        for version in ("a", "b"):
            other = "b" if version == "a" else "a"
            tr = it[f"tool_report_{version}"]
            # text-only generated suites (e.g. cadence_depth) carry no audio_*
            # keys, because rendering needs a soundfont this repo does not have.
            # Resolve lazily and skip the audio half for them rather than
            # KeyError-ing before a single no-audio condition has run.
            audio = (EXP_ROOT / it[f"audio_{version}"]
                     if f"audio_{version}" in it else None)
            fmts = FMT[phenom](tr, version, it.get(f"ground_truth_{version}"))
            # W0.5 copying control: F1x = the stated conclusion for the WRONG
            # version. If the model still tracks truth -> reasoning; if it
            # follows the (wrong) stated conclusion -> copying.
            # the wrong-version controls only apply to phenomena that HAVE the
            # formats they mirror -- the generated depth ladder uses d0..d3
            # names and supplies its own, so skip rather than KeyError
            other_fmts = FMT[phenom](it[f"tool_report_{other}"], other,
                                     it.get(f"ground_truth_{other}"))
            if "F1_verbatim_answer" in other_fmts:
                fmts["F1x_wrong_conclusion"] = other_fmts["F1_verbatim_answer"]
            # W0.5's counterpart one rung down: the MEASUREMENT for the wrong
            # version, so the number itself implies the wrong answer while the
            # audio still says otherwise. F1x asks "does it copy a stated
            # verdict?"; this asks "does it even read the measurement?".
            # Accuracy near the model's default => measurements are ignored;
            # accuracy that flips to the wrong answer => they are read and
            # misapplied. Without this the headline verb can't be chosen
            # honestly, and reviewers will notice it missing beside F1x.
            if "F2_atomic_measure" in other_fmts:
                fmts["F2x_wrong_measure"] = other_fmts["F2_atomic_measure"]
            if a.audio_only_ref:
                # the bare question with the stimulus and no report at all
                fmts = {"AUDIO_ONLY_REF": None}
            for fname, fstr in fmts.items():
                for with_audio in ((True,) if fname == "AUDIO_ONLY_REF" else AUDIO_MODES):
                    if with_audio and audio is None:
                        continue          # no stimulus for this item
                    cond = f"{version}__{fname}__{'audio' if with_audio else 'noaudio'}"
                    if cond in done:
                        continue
                    prompt = (QUESTION[phenom] if fname == "AUDIO_ONLY_REF"
                              else build_prompt(phenom, fstr, with_audio))
                    t0 = time.time()
                    try:
                        resp = gen(prompt, audio if with_audio else None)
                    except Exception as e:
                        resp = f"[GEN ERROR: {e!r}]"
                    rec["results"].append({
                        "condition": cond, "version": version, "format": fname,
                        "with_audio": with_audio, "prompt": prompt,
                        "ground_truth": it.get(f"ground_truth_{version}")
                        or it.get(f"answer_{version}") or f"version_{version}",
                        "raw_response": resp, "elapsed_s": round(time.time() - t0, 2)})
                    n += 1
            json.dump(rec, open(target, "w"), indent=1)
        if a.smoke:
            for r in rec["results"]:
                print("--", r["condition"]); print("  ", " ".join(r["raw_response"].split())[:200])
    print(f"done: {n} new generations -> {outdir}", flush=True)


if __name__ == "__main__":
    main()
