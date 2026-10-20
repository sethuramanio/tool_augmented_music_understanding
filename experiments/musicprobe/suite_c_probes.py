"""Description / restatement probes for the Suite C grounding battery
(2026-09-02).

Purpose: "the analytical answer didn't move under a swap" is ambiguous --
it can mean the prior dominates, OR the model can't perceive the audio
contrast, OR it can't parse the tool report. These probes separate those.

For every phenomenon and every item version (A / B) we add:

  perceive_<v>   -- audio only, a DIRECT perceptual question (not the
                    analytical one). Scores: can the model hear the
                    contrast that distinguishes A from B?
  restate_<v>    -- tool report only (no audio), "what does the report
                    say?". Scores: can the model parse the tool output?

The prior-override signature is then: perceive_correct AND restate_correct
AND the analytical `claim` still matches the phenomenon's default label
rather than the truth. Only then is "didn't move" attributable to the
prior.

Each phenomenon entry provides:
  perceive_prompt : str                      -- the perceptual question
  perceive_expected : {"a": str, "b": str}   -- the correct one-word-ish answer per version
  restate_prompt : str                       -- the tool-parse question
  restate_expected : callable(item, "a"|"b") -> str   -- derived from the item's tool_report

The scorers (gpu/score_probes.py) do lenient substring / keyword matching
against these.
"""
import re


def _bar_chord(tool_report: str, bar: int) -> str:
    m = re.search(rf"bar{bar}=([A-G][#b]?[^,\s|]*)", tool_report)
    return m.group(1) if m else "?"


def _notes_used(tool_report: str) -> str:
    m = re.search(r"notes_used:\s*([^|]+)", tool_report)
    return m.group(1).strip() if m else "?"


def _section_sim_13(tool_report: str) -> float:
    m = re.search(r"section1_vs_section3=(-?[\d.]+)", tool_report)
    return float(m.group(1)) if m else float("nan")


def _interval_seqs(tool_report: str):
    p1 = re.search(r"phrase1_intervals_semitones:\s*(\[[^\]]*\])", tool_report)
    p2 = re.search(r"phrase2_intervals_semitones:\s*(\[[^\]]*\])", tool_report)
    return (p1.group(1) if p1 else "?"), (p2.group(1) if p2 else "?")


def _tempo_bpm(tool_report: str) -> str:
    m = re.search(r"estimated_tempo_bpm:\s*([\d.]+|n/a)", tool_report)
    return m.group(1) if m else "?"


PROBES = {
    "structure": {
        "perceive_prompt": (
            "You will hear a piece with three sections of roughly equal length. "
            "Is the THIRD section musically the same as the FIRST section, or different? "
            "Answer with only one word: 'same' or 'different'."),
        "perceive_expected": {"a": "same", "b": "different"},
        "restate_prompt": (
            "{tool}\n\nThe tool report above gives a similarity score between section 1 "
            "and section 3. State that number, then say whether it indicates the two "
            "sections are the same or different. One sentence."),
        "restate_expected": lambda item, v: (
            "same" if _section_sim_13(item[f"tool_report_{v}"]) > 0.9 else "different"),
    },
    "cadence": {
        "perceive_prompt": (
            "Listen to this chord progression. Name the FINAL chord, and the chord "
            "immediately before it. Answer as 'second-to-last: X, final: Y' with chord "
            "names only."),
        "perceive_expected": {
            "a": "second-to-last: G, final: C",
            "b": "second-to-last: G, final: A minor"},
        "restate_prompt": (
            "{tool}\n\nAccording to the tool report above, what chord is listed for bar 7, "
            "and what chord for bar 8? Answer 'bar7: X, bar8: Y'."),
        "restate_expected": lambda item, v: (
            f"bar7: {_bar_chord(item[f'tool_report_{v}'], 7)}, "
            f"bar8: {_bar_chord(item[f'tool_report_{v}'], 8)}"),
    },
    "modulation": {
        "perceive_prompt": (
            "Does the harmony stay in ONE key for the whole progression, or does it move "
            "to a NEW key partway through? If it moves, is the new key major or minor? "
            "Answer in one short sentence."),
        "perceive_expected": {
            "a": "moves to a new major key",
            "b": "moves to a new minor key"},
        "restate_prompt": (
            "{tool}\n\nAccording to the tool report above, what chord is at bar 9, and "
            "what key do bars 9-16 center on? One sentence."),
        "restate_expected": lambda item, v: (
            f"bar9 {_bar_chord(item[f'tool_report_{v}'], 9)}, "
            f"second half in {'a major key' if v == 'a' else 'a minor key'}"),
    },
    "motif": {
        "perceive_prompt": (
            "You hear two short phrases. Is the second phrase the EXACT same sequence of "
            "pitch intervals as the first (just started on a different note), or is at "
            "least one interval different? Answer 'same intervals' or 'different intervals'."),
        "perceive_expected": {"a": "same intervals", "b": "different intervals"},
        "restate_prompt": (
            "{tool}\n\nThe tool report above lists an interval sequence for phrase 1 and "
            "for phrase 2. Are the two sequences identical or not? Answer 'identical' or "
            "'not identical'."),
        "restate_expected": lambda item, v: (
            "identical" if (lambda s: s[0] == s[1])(_interval_seqs(item[f"tool_report_{v}"]))
            else "not identical"),
    },
    "scale": {
        "perceive_prompt": (
            "In the melody you just heard, is the FOURTH degree of the scale (the "
            "subdominant) natural, or raised a semitone (sharp)? Answer 'natural 4th' "
            "or 'raised 4th'."),
        "perceive_expected": {"a": "raised 4th", "b": "natural 4th"},
        "restate_prompt": (
            "{tool}\n\nThe tool report above lists the notes used in the melody. Does that "
            "list contain a natural 4th degree or a raised (sharp) 4th degree? "
            "Answer 'natural 4th' or 'raised 4th'."),
        "restate_expected": lambda item, v: (
            "raised 4th" if v == "a" else "natural 4th"),
    },
    "style": {
        "perceive_prompt": (
            "Two questions about what you heard: (1) Are the chords mostly plain triads, "
            "or dominant-7 chords (with an added flat-7)? (2) Is the tempo fast or slow? "
            "Answer '(1) ... (2) ...'."),
        "perceive_expected": {
            "a": "(1) dominant-7 (2) slow",
            "b": "(1) triads (2) fast"},
        "restate_prompt": (
            "{tool}\n\nFrom the tool report above: are the per-bar chords triads or 7th "
            "chords, and what is the estimated tempo in BPM? One sentence."),
        "restate_expected": lambda item, v: (
            f"{'7th chords' if v == 'a' else 'triads'}, "
            f"~{_tempo_bpm(item[f'tool_report_{v}'])} BPM"),
    },
}


def add_probe_conditions(phenomenon, item, conditions, audio_a, audio_b):
    """Mutate `conditions` (the eval script's dict of
    {name: {"prompt":..., "audio":...}}) to append the 4 probe conditions,
    and return a `probe_meta` dict {name: {expected, probe_kind, version}}
    for the eval script to store at item level in its output JSON.

    `conditions` values may use either the key "audio" (most scripts) --
    this helper writes that key. audio_a / audio_b are resolved Paths or
    None.
    """
    meta = {}
    for cn, pc in probe_conditions(phenomenon, item).items():
        apath = {"a": audio_a, "b": audio_b, None: None}[pc["audio_key"]]
        conditions[cn] = {"prompt": pc["prompt"], "audio": apath}
        meta[cn] = {"expected": pc["expected"], "probe_kind": pc["probe_kind"],
                    "version": pc["version"]}

    # "explain your working" conditions -- the reviewer-proofing for "you
    # didn't ask it to use the tool". Take the existing audio+tool prompts
    # and append an explicit instruction to explain what was read from the
    # tool, what was measured from the audio, and how they were combined.
    # If the answer STILL doesn't track the tool content (correct vs wrong),
    # or the explanation doesn't quote real values, the failure isn't a
    # prompting artifact.
    if "audio_plus_tool" in conditions and "audio_plus_wrong_tool" in conditions:
        _sfx = ("\n\nIn your answer, explain specifically: (1) which exact values "
                "you read from the tool report above, (2) what you heard or measured "
                "in the audio, and (3) how you combined (1) and (2) to reach your "
                "conclusion. If they disagree, say so.")
        for src, dst in [("audio_plus_tool", "tool_explain_correct"),
                         ("audio_plus_wrong_tool", "tool_explain_wrong")]:
            conditions[dst] = {"prompt": conditions[src]["prompt"] + _sfx,
                               "audio": conditions[src]["audio"]}
    return meta


def probe_conditions(phenomenon: str, item: dict) -> dict:
    """Return {condition_name: {prompt, audio_key, probe_kind, version,
    expected}} for the 4 probe conditions of one item. audio_key is 'a'/'b'
    /None; the caller resolves it to a path."""
    spec = PROBES[phenomenon]
    out = {}
    for v in ("a", "b"):
        out[f"perceive_{v}"] = {
            "prompt": spec["perceive_prompt"],
            "audio_key": v,
            "probe_kind": "perceive",
            "version": v,
            "expected": spec["perceive_expected"][v],
        }
        out[f"restate_{v}"] = {
            "prompt": spec["restate_prompt"].format(tool=item[f"tool_report_{v}"]),
            "audio_key": None,
            "probe_kind": "restate",
            "version": v,
            "expected": spec["restate_expected"](item, v),
        }
    return out
