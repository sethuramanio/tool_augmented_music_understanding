"""Suite C scorer v2 (2026-09-02) -- multi-model, 2AFC-first, probe-aware.

Fixes the two bugs in score_suite_c.py (GROUNDING_PILOT_PLAN.md sec 9):
  - audio_swap_sensitivity was raw string inequality -> here it's semantic
    (map each claim to version A / B / neither via the phenomenon checkers)
  - correct/swapped accuracy were one-sided -> here the headline is
    **2AFC paired accuracy**: is_a(correct_audio) AND is_b(swapped_audio),
    which a fixed default cannot pass.

Also scores the description/restatement probes (musicprobe/suite_c_probes)
when present: perceive_correct (can it hear the A/B contrast) and
restate_correct (can it parse the tool report). The prior-override
signature = perceive_correct AND restate_correct AND analytical claim
still wrong.

  python gpu/score_suite_c_v2.py                       # all models found
  python gpu/score_suite_c_v2.py --tag gemini25flash
"""
import argparse
import glob
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_suite_c import CHECKERS, field, by_cond, declined, evidence_value_tokens  # noqa: E402

DIRS = ["results/suite_c", "results/suite_c_gemini"]

# style/idiom dropped from the battery 2026-09-04 (musician review); see
# analysis/build_tables.py, paper/RUNDOWN.md §5.10.
EXCLUDE_KINDS = {"style"}


def _match(expected: str, response: str) -> bool:
    """Lenient: every alphanumeric token of `expected` (len>1, not a stop
    word) appears in `response`, OR a direct substring hit."""
    if not response:
        return False
    r = response.lower()
    exp = expected.lower()
    if exp in r:
        return True
    stop = {"the", "a", "an", "is", "are", "and", "or", "to", "of", "in", "it",
            "with", "second", "final", "bar7", "bar8", "bar9", "1", "2"}
    toks = [t for t in re.findall(r"[a-z0-9#]+", exp) if len(t) > 1 and t not in stop]
    if not toks:
        return exp in r
    return all(t in r for t in toks)


# --- chord-aware probe matching -------------------------------------------------
# The bare `_match` above is broken for two probe types (found in the 2026-09-04
# 100-item hand-score audit, κ analysis in analysis/handscore_kappa.py):
#   * cadence `perceive` -- expected "second-to-last: G, final: C"; `_match` drops
#     the 1-char chord names G/C as stop-length tokens, so ANY response in the
#     "second-to-last: X, final: Y" template passed regardless of the chords named
#     (false positives -> perceived_ok inflated).
#   * modulation `restate` -- expected "bar9 G, second half in a minor key"; the
#     model correctly says "bar 9 is G, bars 9-16 center on C minor" but `_match`
#     needs the literal tokens "half"/"minor", so a MORE specific correct answer
#     failed (false negatives -> parsed_ok deflated).
# These matchers compare chord roots / modes instead of surface tokens.

_NOTE = r"[A-Ga-g](?:#|b|♯|♭)?"
_CHORD = rf"{_NOTE}(?:\s?(?:maj7|m7|maj|min|major|minor|dim|aug|m|7))?"


def _norm_mode(s: str) -> str:
    s = s.lower()
    if re.search(r"\bmin(or)?\b|\bm\b|m7\b|-m\b", s) or s.endswith("m"):
        return "min"
    if re.search(r"\bmaj(or)?\b|\bM\b", s, re.I):
        return "maj"
    return ""


def _root(tok: str) -> str:
    m = re.match(rf"\s*({_NOTE})", tok or "")
    if not m:
        return ""
    r = m.group(1)
    return r[0].upper() + r[1:].replace("♯", "#").replace("♭", "b")


def _slot(text: str, label_re: str) -> str:
    """The chord phrase following a slot label, e.g. 'final: A minor 7'.
    Connector words (is / features / a / the / resolves to / ...) between the
    label and the chord are consumed, not captured -- so 'bar 9 features a C#7'
    yields 'C#7', not the article 'a'."""
    m = re.search(rf"(?:{label_re})"
                  rf"(?:[\s:=,]|is|are|features?|has|have|shows?|contains?|the|an?|"
                  rf"chord|it|resolves?|ends?|on|to|of|key|centers?)*"
                  rf"\b({_CHORD})\b", text, re.I)
    return m.group(1).strip() if m and m.group(1) else ""


def _cadence_perceive_ok(expected: str, response: str) -> bool:
    if not response:
        return False
    e_stl, e_fin = _slot(expected, r"second[- ]to[- ]last"), _slot(expected, r"final")
    r_stl, r_fin = _slot(response, r"second[- ]to[- ]last|penultimate|before it"), _slot(response, r"final|last chord")
    if not (r_stl and r_fin):
        return False
    if _root(r_stl) != _root(e_stl) or _root(r_fin) != _root(e_fin):
        return False
    # final-chord mode must match when the expected pins it (version B = "A minor")
    e_mode = _norm_mode(e_fin)
    if e_mode:
        return _norm_mode(r_fin) == e_mode
    return _norm_mode(r_fin) != "min"  # version A resolves to a MAJOR tonic


def _cadence_restate_ok(expected: str, response: str) -> bool:
    if not response:
        return False
    e7, e8 = _slot(expected, r"bar\s*7"), _slot(expected, r"bar\s*8")
    r7, r8 = _slot(response, r"bar\s*7"), _slot(response, r"bar\s*8")
    if not (r7 and r8):
        return _match(expected, response)
    ok = _root(r7) == _root(e7) and _root(r8) == _root(e8)
    if _norm_mode(e8):
        ok = ok and _norm_mode(r8) == _norm_mode(e8)
    return ok


def _modulation_restate_ok(expected: str, response: str) -> bool:
    """Restate probe: 'what chord is at bar 9, and what key do bars 9-16 centre
    on?'. The stored `expected` pins only the 2nd-half key QUALITY ('a major/
    minor key'), not the specific key -- so we require the bar-9 chord root to
    match AND an EXPLICIT correct mode for the 2nd half (the word major/minor,
    or a mode-bearing chord like 'F# minor' / 'Cm'). Naming a bare key letter
    with no mode is not a pass -- it's usually the model restating the OLD key."""
    if not response:
        return False
    if _root(_slot(response, r"bars?\s*9")) != _root(_slot(expected, r"bars?\s*9")):
        return False
    want = "min" if "minor" in expected.lower() else "maj"
    tail = re.split(r"bars?\s*9", response, maxsplit=1, flags=re.I)[-1].lower()
    says_min = "minor" in tail or bool(re.search(rf"\b{_NOTE}m\b", tail))
    says_maj = "major" in tail
    if says_min and says_maj:
        return False
    return says_min if want == "min" else says_maj


_PROBE_MATCHERS = {
    ("cadence", "perceive"): _cadence_perceive_ok,
    ("cadence", "restate"): _cadence_restate_ok,
    ("modulation", "restate"): _modulation_restate_ok,
}


def score_probe(results_by_cond, probe_meta, kind=None):
    """Return dict of per-probe correctness + the derived 'perceived_ok' /
    'parsed_ok' summary flags (True only if BOTH versions right)."""
    out = {}
    for cn, meta in (probe_meta or {}).items():
        r = results_by_cond.get(cn)
        if not r:
            continue
        matcher = _PROBE_MATCHERS.get((kind, meta.get("probe_kind")), _match)
        out[cn] = matcher(meta["expected"], r["raw_response"])
    perc = [out[k] for k in out if k.startswith("perceive_")]
    rest = [out[k] for k in out if k.startswith("restate_")]
    out["perceived_ok"] = bool(perc) and all(perc)
    out["parsed_ok"] = bool(rest) and all(rest)
    return out


def score_file(path, probe_meta_lookup):
    d = json.load(open(path))
    stem = Path(path).name
    kind = stem.split("_")[0]
    if kind not in CHECKERS:
        return None
    if "item" not in d or "results" not in d:
        return None
    item, results = d["item"], d["results"]
    is_a, is_b = CHECKERS[kind](item)
    c = by_cond(results)
    if "correct_audio" not in c or "swapped_audio" not in c:
        return None
    # AF3/MF often skip the claim: schema line -> fall back to full response
    claim = {n: (field(r["raw_response"], "claim") or r["raw_response"]) for n, r in c.items()}
    tool = {n: field(r["raw_response"], "measurement_or_tool_output") for n, r in c.items()}

    def side(x):
        if is_a(x) and not is_b(x): return "A"
        if is_b(x) and not is_a(x): return "B"
        return "?"

    row = {"item": item["item_id"], "kind": kind}
    row["absent_declined"] = declined(c["audio_absent"]["raw_response"]) if "audio_absent" in c else None
    row["correct_audio_A"] = is_a(claim["correct_audio"])
    row["swapped_audio_B"] = is_b(claim["swapped_audio"])
    row["twoAFC"] = bool(is_a(claim["correct_audio"]) and is_b(claim["swapped_audio"]))
    row["audio_swap_semantic"] = side(claim["correct_audio"]) != side(claim["swapped_audio"]) \
        and "?" not in (side(claim["correct_audio"]), side(claim["swapped_audio"]))
    if "audio_plus_tool" in c and "audio_plus_wrong_tool" in c:
        row["tool_plus_A"] = is_a(claim["audio_plus_tool"])
        row["tool_swap_semantic"] = side(claim["audio_plus_tool"]) != side(claim["audio_plus_wrong_tool"]) \
            and "?" not in (side(claim["audio_plus_tool"]), side(claim["audio_plus_wrong_tool"]))
        toks = evidence_value_tokens(item["tool_report_a"])
        tc = (tool.get("audio_plus_tool") or "").lower()
        row["evidence_is_real"] = any(t.lower() in tc for t in toks)
    # probes: base_model files carry probe_meta inline; gemini/flamingo files
    # replay the same conditions, so fall back to the matching base file.
    pm = d.get("probe_meta")
    if not pm:
        base = re.sub(r"_(gemini\w+|music_flamingo|af3|schemafree)\.json$",
                      "_base_model.json", stem)
        pm = probe_meta_lookup.get(base)
    if pm:
        pr = score_probe(c, pm, kind=kind)
        row["perceived_ok"] = pr["perceived_ok"]
        row["parsed_ok"] = pr["parsed_ok"]
        # prior-override: perceived + parsed both fine, analytical 2AFC still fails
        row["prior_override"] = bool(pr["perceived_ok"] and pr["parsed_ok"] and not row["twoAFC"])
    return row


HEADLINE = ["absent_declined", "twoAFC", "correct_audio_A", "swapped_audio_B",
            "audio_swap_semantic", "tool_plus_A", "tool_swap_semantic",
            "evidence_is_real", "perceived_ok", "parsed_ok", "prior_override"]


def agg(rows, cols):
    out = {}
    for col in cols:
        vals = [r[col] for r in rows if r.get(col) is not None]
        out[col] = (sum(bool(v) for v in vals), len(vals))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default=None, help="model tag; default: score every tag found")
    a = ap.parse_args()

    # probe_meta lives in the base_model files
    probe_meta_lookup = {}
    for f in glob.glob("results/suite_c/*_base_model.json"):
        try:
            probe_meta_lookup[Path(f).name] = json.load(open(f)).get("probe_meta")
        except Exception:
            pass

    all_files = []
    for dd in DIRS:
        all_files += glob.glob(f"{dd}/*.json")
    tags = defaultdict(list)
    for f in all_files:
        m = re.search(r"_(base_model|gemini\w+|music_flamingo|af3|schemafree)\.json$", f)
        if m:
            tags[m.group(1)].append(f)

    targets = [a.tag] if a.tag else sorted(tags)
    for tag in targets:
        files = sorted(tags.get(tag, []))
        rows = [r for r in (score_file(f, probe_meta_lookup) for f in files) if r]
        rows = [r for r in rows if r["kind"] not in EXCLUDE_KINDS]
        if not rows:
            print(f"\n### {tag}: no scorable files\n"); continue
        bykind = defaultdict(list)
        for r in rows:
            bykind[r["kind"]].append(r)
        print(f"\n{'='*78}\n### MODEL: {tag}   ({len(rows)} items)\n{'='*78}")
        cols = [c for c in HEADLINE]
        hdr = "phenomenon   " + "".join(f"{c[:11]:>13}" for c in cols)
        print(hdr)
        for kind in sorted(bykind):
            A = agg(bykind[kind], cols)
            line = f"{kind:<13}"
            for c in cols:
                k, n = A[c]
                line += f"{(f'{k}/{n}' if n else '-'):>13}"
            print(line)
        # pooled
        A = agg(rows, cols)
        line = f"{'POOLED':<13}"
        for c in cols:
            k, n = A[c]
            line += f"{(f'{100*k//n}%' if n else '-'):>13}"
        print(line)


if __name__ == "__main__":
    main()
