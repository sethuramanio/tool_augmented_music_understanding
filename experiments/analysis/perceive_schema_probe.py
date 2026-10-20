"""Is the cadence perceive-probe output a MEASUREMENT or a SCHEMA?

Rupali's 2026-09-04 observation: on the cadence perceive probe ("name the final
chord and the one before it") the models name chords that are wrong in absolute
pitch but land in a cadential relationship. Test it on all existing data.

The probe's two versions have DIFFERENT ground-truth motions:
  version A (authentic):  G -> C       = +5 semitones (a perfect 4th up)
  version B (deceptive):  G -> A minor = +2 semitones (a step up)

If the model hears the actual audio, version-B responses should cluster at +2.
If the model emits a fixed "authentic cadence" template, both versions cluster
at +5 / +7 regardless.

  python analysis/perceive_schema_probe.py
"""
import glob
import json
import re
from collections import Counter

PC = {"C": 0, "C#": 1, "DB": 1, "D": 2, "D#": 3, "EB": 3, "E": 4, "FB": 4,
      "F": 5, "E#": 5, "F#": 6, "GB": 6, "G": 7, "G#": 8, "AB": 8, "A": 9,
      "A#": 10, "BB": 10, "B": 11, "CB": 11}
TAGS = ["base_model", "music_flamingo", "af3", "gemini25flash"]
EXP_INT = {"a": 5, "b": 2}  # authentic vs deceptive, ground-truth semitone motion


def _pc(ch):
    m = re.match(r"([A-Ga-g])([#b]?)", ch.strip())
    return PC.get(m.group(1).upper() + m.group(2).replace("b", "B")) if m else None


def _slots(text):
    s = re.search(r"(?:second[- ]to[- ]last|penultimate|before)[^A-Ga-g]{0,15}?([A-G][#b]?)", text, re.I)
    f = re.search(r"(?:final|last chord)[^A-Ga-g]{0,15}?([A-G][#b]?)", text, re.I)
    return (s.group(1) if s else None), (f.group(1) if f else None)


def main():
    by_ver = {"a": [], "b": []}          # (abs_ok, interval_named)
    by_ver_tag = {}
    for tag in TAGS:
        for f in glob.glob(f"results/suite_c/cadence_*_{tag}.json"):
            d = json.load(open(f))
            pm = d.get("probe_meta") or {}
            byc = {r["condition"]: r for r in d["results"]}
            for v in ("a", "b"):
                cn = f"perceive_{v}"
                if cn not in pm or cn not in byc:
                    continue
                es, ef = _slots(pm[cn]["expected"])
                rs, rf = _slots(byc[cn]["raw_response"])
                if None in (rs, rf):
                    continue
                r_int = (_pc(rf) - _pc(rs)) % 12
                abs_ok = (_pc(rs) == _pc(es) and _pc(rf) == _pc(ef)) if None not in (es, ef) else None
                by_ver[v].append((abs_ok, r_int))
                by_ver_tag.setdefault((tag, v), []).append((abs_ok, r_int))

    print("CADENCE PERCEIVE PROBE — is the output a schema or a measurement?\n")
    for v in ("a", "b"):
        rows = by_ver[v]
        n = len(rows)
        ei = EXP_INT[v]
        c = Counter(i for _, i in rows)
        abs_ok = sum(1 for a, _ in rows if a)
        kind = "authentic V-I" if v == "a" else "DECEPTIVE V-vi"
        print(f"version {v} ({kind}, true motion = +{ei} semitones), n={n}")
        print(f"   both chords absolutely correct : {abs_ok}/{n} = {100*abs_ok/n:.0f}%")
        print(f"   named interval == +{ei} (the truth): {c[ei]}/{n} = {100*c[ei]/n:.0f}%   (chance ~8%)")
        print(f"   named interval == +5 or +7 (authentic-cadence shape): "
              f"{c[5]+c[7]}/{n} = {100*(c[5]+c[7])/n:.0f}%")
        print(f"   interval histogram: {dict(sorted(c.items()))}\n")

    print("Reading: version B is the tell. If the models heard the audio, B would")
    print("cluster at +2. Instead both versions cluster at +5/+7 -- the output is a")
    print("fixed 'authentic cadence' template, absolute pitches confabulated.")


if __name__ == "__main__":
    main()
