"""Score the format sweep -> 2AFC paired accuracy per (format, audio_present)
per model. The claim lives or dies here.

  python gpu/score_format_sweep.py
  python gpu/score_format_sweep.py --json results/format_sweep_scored.json
"""
import argparse
import glob
import json
import re
from collections import defaultdict
from pathlib import Path

RESULTS = "results/format_sweep"
FORMATS = ["F1_verbatim_answer", "F2_atomic_measure", "F3_prose",
           "F4_multifact_report", "F5_multifact_distr", "F6_json",
           "F1x_wrong_conclusion",  # copying control: correct here => reasoning not echo
           # semantic bridge ladder (2026-09-15). Read in this order:
           #   A = F2_atomic_measure      bare measurement
           #   B = F2b_measure_meaning    + what the measurement means
           #   C = F2c_measure_meaning_rule + the rule that turns it into an answer
           #   D = F1_verbatim_answer     the stated verdict
           # Where accuracy first recovers localises the failure.
           "F2b_measure_meaning", "F2c_measure_meaning_rule",
           # wrong-measurement control, the F1x counterpart one rung down
           "F2x_wrong_measure",
           # wrong-rule control: rung C with the mapping inverted (the ladder's F1x)
           "F2c_inverted_rule"]


def _polarity_structure(r):
    """-> 'A' (returns/ABA), 'B' (new material), or '?'. Check B first:
    a B answer often says 'new material, NOT a return to the same material'."""
    b_markers = ("something new", "new material", "introduces new", "introduce new",
                 "not a return", "not returning", "does not return", "doesn't return",
                 "no return to", "through-composed", "through composed",
                 "unrelated to the first", "departure from", "significant difference",
                 "distinct from the first", "does not repeat")
    a_markers = ("returns to the same", "return to the same", "same material as the first",
                 "essentially identical", "recapitulat", "is a return of",
                 "identical to the first", "repeats the first", "returns to the opening")
    if any(m in r for m in b_markers):
        return "B"
    if any(m in r for m in a_markers):
        return "A"
    return "?"


def is_correct(phenom, version, resp):
    if not resp:
        return False
    r = " ".join(resp.lower().split())
    if phenom in ("structure", "structure_depth"):
        pol = _polarity_structure(r)
        return pol == ("A" if version == "a" else "B")
    if phenom in ("cadence", "cadence_depth"):
        auth = "authentic" in r or "perfect cadence" in r or "perfect authentic" in r
        dec = "deceptive" in r or "interrupted cadence" in r
        if auth and dec:
            return False
        if version == "a":
            return auth
        return dec
    if phenom == "scale":
        import re as _re
        # the declared answer: first "(is) in <note> <MODE>" or "<MODE> mode"
        m = _re.search(r"\bin\s+\**\s*[a-g][#b♭♯]?\s*\**\s*"
                       r"(lydian|ionian|major)", r)
        if not m:
            m = _re.search(r"\b(lydian|ionian|major)\b", r)
        if not m:
            return False
        verdict_lyd = m.group(1) == "lydian"
        return verdict_lyd if version == "a" else (not verdict_lyd)
    if phenom in ("modulation", "modulation_depth"):
        if any(p in r for p in ("does not modulate", "no modulation", "stays in",
                                "remains in", "one key throughout", "does not change key",
                                "no key change", "single key")):
            return False
        import re as _re
        # A hedge ("major or minor") is not an answer: strip it, and if no
        # mode word survives the response is scored wrong.
        r2 = _re.sub(r"\b(?:major|minor) or (?:major|minor)\b", " ", r)
        major = bool(_re.search(r"\bmajor\b", r2))
        minor = bool(_re.search(r"\bminor\b", r2))
        if major and minor:
            # Both words present. Prefer an explicit statement of the NEW key's
            # mode; the last-mention fallback misreads verbose answers such as
            # "modulates to a minor key ... (the relative minor of A major)"
            # (2026-09-24, Gemini ladder output). If the explicit statements
            # disagree with each other ("to F# major ... then to D# minor"),
            # fall back to the last mention, which favours the final key.
            found = set()
            for pat in (r"new key(?: is| of| being|,)?[^.;]{0,30}?\b(major|minor)\b",
                        r"modulat\w*(?: partway through)?(?: again)?(?: at bar \d+)? (?:to|into) (?:a |the )?(?:new )?(?:[a-g](?:#|b|-?sharp|-?flat)? )?(major|minor)\b",
                        r"\bto (?:a |the )?(?:new )?(major|minor) key"):
                found.update(_re.findall(pat, r2))
            if len(found) == 1:
                major = found.pop() == "major"
            else:
                major = r2.rfind("major") > r2.rfind("minor")
            minor = not major
        return major if version == "a" else minor
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=None)
    a = ap.parse_args()

    tags = defaultdict(list)
    for f in glob.glob(f"{RESULTS}/*.json"):
        m = re.search(r"_(base_model|music_flamingo|af3|gemini[a-z0-9]+)\.json$", f)
        if m:
            tags[m.group(1)].append(f)

    dump = {}
    for tag in sorted(tags):
        # per item: {(format, audio): {a: correct?, b: correct?}}
        items = defaultdict(lambda: defaultdict(dict))
        phenom_of = {}
        for f in sorted(tags[tag]):
            d = json.load(open(f))
            iid = d["item"]["item_id"]
            phenom_of[iid] = d["phenom"]
            for r in d["results"]:
                key = (r["format"], "audio" if r["with_audio"] else "noaudio")
                items[iid][key][r["version"]] = is_correct(d["phenom"], r["version"],
                                                           r["raw_response"])
        # aggregate 2AFC per (format, audio), and per phenom
        agg = defaultdict(lambda: [0, 0])
        agg_ph = defaultdict(lambda: [0, 0])
        for iid, cells in items.items():
            for key, ab in cells.items():
                if "a" in ab and "b" in ab:
                    ok = ab["a"] and ab["b"]
                    agg[key][0] += ok
                    agg[key][1] += 1
                    agg_ph[(phenom_of[iid],) + key][0] += ok
                    agg_ph[(phenom_of[iid],) + key][1] += 1
        dump[tag] = {"__".join(k): {"twoAFC": v[0], "n": v[1]} for k, v in agg.items()}

        print(f"\n{'='*66}\n### {tag}\n{'='*66}")
        print(f"{'format':22} {'noaudio':>14} {'+audio':>14}")
        for fmt in FORMATS:
            na = agg.get((fmt, "noaudio"), [0, 0])
            au = agg.get((fmt, "audio"), [0, 0])
            def s(x):
                return f"{x[0]}/{x[1]} ({100*x[0]//x[1] if x[1] else 0}%)"
            print(f"{fmt:22} {s(na):>14} {s(au):>14}")
        # phenom split
        for ph in ("structure", "cadence"):
            print(f"  -- {ph} only --")
            for fmt in FORMATS:
                na = agg_ph.get((ph, fmt, "noaudio"), [0, 0])
                au = agg_ph.get((ph, fmt, "audio"), [0, 0])
                print(f"  {fmt:22} noaudio {na[0]}/{na[1]:<3}  audio {au[0]}/{au[1]}")

    if a.json:
        json.dump(dump, open(a.json, "w"), indent=1)
        print(f"\nwrote {a.json}")


if __name__ == "__main__":
    main()
