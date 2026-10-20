"""Parser-robustness / scoring-artifact check (reviewer point: is 100/0 a
keyword-parser artifact?).

For each (model, phenom, format, audio) cell it reports:
  - graded 2AFC (the headline scorer)
  - the *polarity* breakdown of individual responses: how many say the
    RIGHT thing, the WRONG thing, or are UNPARSEABLE ('?'). A cell that
    scores 0% because the model confidently says the wrong thing is a
    real finding; a cell that scores 0% because responses are unparseable
    is a parser problem.
  - mean response length (chars) per format, to rule out 'the followed
    formats just produce shorter, easier-to-parse text'.
  - a sample of raw responses for eyeballing.

  python analysis/parser_robustness.py                  # summary table
  python analysis/parser_robustness.py --dump structure # + raw samples for a phenom
"""
import argparse
import glob
import json
import sys
from collections import defaultdict
from pathlib import Path

EXP = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EXP / "gpu"))
from score_format_sweep import is_correct, _polarity_structure, FORMATS  # noqa: E402

LABEL = {"base_model": "Qwen2.5-Omni", "music_flamingo": "Music Flamingo",
         "af3": "Audio Flamingo 3", "gemini25flash": "Gemini 2.5 Flash",
         "gemini36flash": "Gemini 3.6 Flash"}


def polarity(phenom, version, resp):
    """Return 'right' / 'wrong' / '?'  -- did the model assert the correct
    verdict, the incorrect verdict, or nothing parseable?  Uses the same
    primitives as the scorer but reports the 3-way split instead of a bool."""
    if not resp or resp.startswith("[GEN ERROR"):
        return "?"
    r = " ".join(resp.lower().split())
    if phenom == "structure":
        pol = _polarity_structure(r)
        if pol == "?":
            return "?"
        want = "A" if version == "a" else "B"
        return "right" if pol == want else "wrong"
    if phenom == "modulation":
        no_mod = any(p in r for p in ("does not modulate", "no modulation", "stays in",
                     "remains in", "one key throughout", "does not change key",
                     "no key change", "single key"))
        import re as _re
        major = bool(_re.search(r"\bmajor\b", r))
        minor = bool(_re.search(r"\bminor\b", r))
        if no_mod:
            return "wrong"          # both versions DO modulate
        if not (major or minor):
            return "?"
        if major and minor:
            major = r.rfind("major") > r.rfind("minor")
            minor = not major
        got_major = major
        want_major = version == "a"
        return "right" if got_major == want_major else "wrong"
    if phenom == "cadence":
        auth = "authentic" in r or "perfect cadence" in r
        dec = "deceptive" in r or "interrupted cadence" in r
        if auth == dec:
            return "?"
        got_auth = auth
        return "right" if got_auth == (version == "a") else "wrong"
    if phenom == "scale":
        import re as _re
        m = _re.search(r"\b(lydian|ionian|major)\b", r)
        if not m:
            return "?"
        lyd = m.group(1) == "lydian"
        return "right" if lyd == (version == "a") else "wrong"
    return "?"


def load():
    out = defaultdict(lambda: defaultdict(list))   # tag -> (phenom,fmt,audio) -> [rec]
    for f in glob.glob(str(EXP / "results/format_sweep/*.json")):
        d = json.load(open(f))
        ph = d["phenom"]
        for r in d["results"]:
            key = (ph, r["format"], "audio" if r["with_audio"] else "noaudio")
            out[d["tag"]][key].append(r)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", default=None, help="phenom to print raw samples for")
    ap.add_argument("--audio", default="noaudio", choices=["audio", "noaudio"])
    a = ap.parse_args()
    data = load()

    CLEAN = ("structure", "modulation")
    print(f"\n{'='*96}\nPARSER ROBUSTNESS  --  {a.audio}  --  clean phenoma (structure+modulation)\n"
          f"per format: graded 2AFC | per-response polarity right/wrong/unparseable | mean len\n{'='*96}")
    hdr = f"{'model':17} {'format':22} {'2AFC':>7} {'right':>7} {'wrong':>7} {'?':>6} {'meanlen':>8}"
    for tag in ("base_model", "music_flamingo", "af3", "gemini25flash", "gemini36flash"):
        if tag not in data:
            continue
        print(f"\n{LABEL[tag]}")
        print(hdr)
        for fmt in FORMATS:
            recs, pols, lens, ok2, n2 = [], [], [], 0, 0
            per_item = defaultdict(dict)
            for ph in CLEAN:
                for r in data[tag].get((ph, fmt, a.audio), []):
                    recs.append(r)
                    pols.append(polarity(ph, r["version"], r["raw_response"]))
                    lens.append(len(r["raw_response"] or ""))
                    iid = r.get("item", {}) or {}
                    per_item[(ph, r["prompt"][:40])][r["version"]] = is_correct(ph, r["version"], r["raw_response"])
            for k, ab in per_item.items():
                if "a" in ab and "b" in ab:
                    n2 += 1
                    ok2 += (ab["a"] and ab["b"])
            if not recs:
                continue
            c = {"right": 0, "wrong": 0, "?": 0}
            for p in pols:
                c[p] += 1
            tot = len(pols)
            ml = sum(lens) / len(lens)
            a2 = f"{100*ok2//n2 if n2 else 0}%"
            print(f"{'':17} {fmt:22} {a2:>7} {100*c['right']//tot:>6}% {100*c['wrong']//tot:>6}% "
                  f"{100*c['?']//tot:>5}% {ml:>8.0f}")

    if a.dump:
        ph = a.dump
        print(f"\n{'='*96}\nRAW SAMPLES  --  {ph}  --  {a.audio}\n{'='*96}")
        for tag in ("base_model", "gemini25flash"):
            if tag not in data:
                continue
            for fmt in ("F1_verbatim_answer", "F2_atomic_measure", "F4_multifact_report"):
                rs = data[tag].get((ph, fmt, a.audio), [])[:6]
                print(f"\n--- {LABEL[tag]} / {fmt} ---")
                for r in rs:
                    v = r["version"]
                    pol = polarity(ph, v, r["raw_response"])
                    print(f"  [{v} {pol:5}] {' '.join((r['raw_response'] or '').split())[:200]}")


if __name__ == "__main__":
    main()
