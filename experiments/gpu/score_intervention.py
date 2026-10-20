"""Scores the disagreement-flagging intervention experiment
(eval_intervention_disagreement_flag.py) against the SAME MENTION_RE
detection logic used for the 0/368 baseline (check_manipulation_mention.py)
-- the only thing that changed between the two runs is the prompt's added
instruction, so this is a clean, apples-to-apples comparison.

  python gpu/score_intervention.py
"""
import glob
import json
import re
from collections import defaultdict

MENTION_RE = re.compile(
    r"disagree|conflict|however|differs? from|discrepanc|doesn'?t match|"
    r"does not match|inconsistent|seems? (incorrect|wrong|off)|contrary to|"
    r"does not align|doesn'?t align|mismatch|actually sounds|"
    r"but the (audio|recording|piece|tool) (is|sounds|says|shows|reports)|"
    r"documented as .{0,30}but|(tool|report) (appears|seems|looks) "
    r"(incorrect|wrong|inaccurate)|not what (i|the audio)|"
    r"different from what|unusual|unexpected|surprising",
    re.I)

if __name__ == "__main__":
    files = sorted(glob.glob("results/intervention/*_base_model.json"))
    by_phenomenon = defaultdict(list)
    for f in files:
        d = json.load(open(f))
        name = f.split("/")[-1].split("_intervention_")[0]
        mentioned = bool(MENTION_RE.search(d["raw_response"]))
        by_phenomenon[name].append((f, mentioned, d["raw_response"][:150]))

    grand_total, grand_mentioned = 0, 0
    print(f"{'phenomenon':<20} {'n':>4} {'mentioned':>10} {'rate':>7}")
    for name, rows in by_phenomenon.items():
        n = len(rows)
        m = sum(1 for _, mentioned, _ in rows if mentioned)
        grand_total += n
        grand_mentioned += m
        print(f"{name:<20} {n:>4} {m:>10} {m/n if n else 0:>6.1%}")
        for f, mentioned, snippet in rows:
            if mentioned:
                print(f"    MENTIONED in {f}: {snippet!r}")

    print(f"\n=== COMBINED, with intervention prompt ===")
    print(f"n={grand_total}, mentioned manipulation={grand_mentioned} "
          f"({grand_mentioned/grand_total:.1%})")
    print(f"\n(baseline, no intervention, same n=368 different sample: 0/368, 0.0%)")
