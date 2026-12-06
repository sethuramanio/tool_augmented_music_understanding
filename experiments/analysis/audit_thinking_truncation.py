"""Audit Qwen3-Omni Thinking's truncated responses (2026-12-06).

WHY. The naive scorer (score_format_sweep.is_correct) scans the ENTIRE
raw response for major/minor keyword patterns. For Thinking, most
responses never close their <think> block within the 800-token budget --
they're still actively deliberating, often stating BOTH "the new key is
X major" and "modulate to X minor" within the same unclosed response
(confirmed by hand on several d2_pivot_chord cases). The naive scorer then
falls back to "whichever word appears last in the text" to break the tie,
which has nothing to do with whether the model actually resolved
anything -- it's reading the model's live indecision, not its answer.

THE FIX, principled not heuristic. Qwen3's own format marks the boundary:
<think>...</think> then the real answer. If `</think>` is present, score
ONLY the text after it (the model's actual stated answer, discarding the
scratch pad entirely, even if the scratch pad rambled or contradicted
itself along the way). If `</think>` is absent, the model never gave a
final answer at all -- score as unresolved/incorrect, never credit a
keyword match found while the model was still actively reasoning.

  python analysis/audit_thinking_truncation.py

Prints, per rung: resolution rate (% with a closed </think>), naive pair
accuracy (current method), and audited pair accuracy (the principled
fix). Writes results/mechanism/thinking_truncation_audit.csv (one row per
response) for traceability.
"""
import csv
import glob
import json
import sys
from collections import defaultdict
from pathlib import Path

EXP = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EXP / "gpu"))
from score_format_sweep import is_correct  # noqa: E402


def main():
    files = glob.glob(str(EXP / "results/format_sweep/*qwen3omni_thinking*.json"))
    rows = []
    for f in files:
        d = json.load(open(f))
        phenom, iid = d["phenom"], d["item"]["item_id"]
        for r in d["results"]:
            resp = r["raw_response"]
            version = r["version"]
            closed = "</think>" in resp
            final_answer = resp.split("</think>", 1)[1] if closed else ""
            naive_ok = is_correct(phenom, version, resp)
            audited_ok = is_correct(phenom, version, final_answer) if closed else False
            rows.append({"item_id": iid, "rung": r["format"], "version": version,
                         "closed": int(closed), "naive_correct": int(naive_ok),
                         "audited_correct": int(audited_ok),
                         "agree": int(naive_ok == audited_ok) if closed else None,
                         "response_len": len(resp)})

    out = EXP / "results/mechanism/thinking_truncation_audit.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {out} ({len(rows)} rows)\n")

    by_rung = defaultdict(lambda: defaultdict(dict))  # rung -> item_id -> {version: (closed,naive,audited)}
    for r in rows:
        by_rung[r["rung"]][r["item_id"]][r["version"]] = (r["closed"], r["naive_correct"], r["audited_correct"])

    print(f"{'rung':20} {'n items':>8} {'resolved %':>11} {'naive pair%':>13} {'audited pair%':>15} {'disagree':>9}")
    for rung, items in by_rung.items():
        full = [v for v in items.values() if len(v) == 2]
        n = len(full)
        resolved_pct = 100 * sum(c for v in full for c, _, _ in v.values()) / (2 * n) if n else float("nan")
        naive_pair = 100 * sum(all(nc for _, nc, _ in v.values()) for v in full) / n if n else float("nan")
        audited_pair = 100 * sum(all(ac for _, _, ac in v.values()) for v in full) / n if n else float("nan")
        disagree = sum(1 for v in full for c, nc, ac in v.values() if c and nc != ac)
        print(f"{rung:20} {n:8d} {resolved_pct:10.1f}% {naive_pair:12.1f}% {audited_pair:14.1f}% {disagree:9d}")

    print("\n'audited pair%' treats any unresolved (no </think>) response as incorrect.")
    print("'disagree' = cases where the model DID close </think>, but scoring the")
    print("full text vs. just the post-</think> answer gives a different verdict --")
    print("i.e. the scratch pad itself was misleading even when a real answer existed.")


if __name__ == "__main__":
    main()
