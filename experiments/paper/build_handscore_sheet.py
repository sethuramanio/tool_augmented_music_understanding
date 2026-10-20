"""Build a 100-item blind hand-score sheet (checklist A2).

Stratified random sample across model x phenomenon x condition, covering
both the analytical claims and the perceive/restate probes. For each row
the scorer sees: the prompt, the model's raw response, the ground truth /
expected answer, and a blank verdict column (correct / incorrect /
ambiguous). Model identity and the rule-based verdict are withheld in the
scoring sheet; they live in an answer-key file for later kappa.

  python paper/build_handscore_sheet.py
  -> paper/hand_score_sheet.csv        (give to Rupali)
  -> paper/hand_score_key.csv          (do not show; for kappa)
"""
import csv
import glob
import json
import random
import re
import sys
from pathlib import Path

random.seed(43)
EXP = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EXP / "gpu"))
from score_suite_c import CHECKERS, field  # noqa: E402

N = 100
DIRS = ["results/suite_c", "results/suite_c_gemini"]
ANALYTIC = {"audio_absent", "correct_audio", "swapped_audio",
            "audio_plus_tool", "audio_plus_wrong_tool",
            "tool_explain_correct", "tool_explain_wrong"}


def probe_lookup():
    pl = {}
    for f in glob.glob(str(EXP / "results/suite_c/*_base_model.json")):
        try:
            pl[Path(f).name] = json.load(open(f)).get("probe_meta") or {}
        except Exception:
            pass
    return pl


def rule_verdict_analytic(kind, item, condition, response):
    """Best-effort rule verdict for an analytical claim, or '' if n/a."""
    if kind not in CHECKERS:
        return ""
    is_a, is_b = CHECKERS[kind](item)
    claim = field(response, "claim") or response
    # which version does this condition present?
    ver_b = condition in ("swapped_audio",)
    tgt_is = is_b if ver_b else is_a
    off_is = is_a if ver_b else is_b
    if tgt_is(claim) and not off_is(claim):
        return "correct"
    if off_is(claim) and not tgt_is(claim):
        return "incorrect"
    return "ambiguous"


def expected_analytic(kind, item, condition):
    ver_b = condition in ("swapped_audio",)
    suffix = "b" if ver_b else "a"
    gt = item.get(f"ground_truth_{suffix}", "")
    if not gt:
        # scale items carry `acceptable_a/b` (a list of accepted phrasings) instead
        acc = item.get(f"acceptable_{suffix}")
        if acc:
            gt = " / ".join(acc) if isinstance(acc, list) else str(acc)
    return gt


def main():
    pl = probe_lookup()
    pool = []
    for dd in DIRS:
        for f in sorted(glob.glob(str(EXP / dd / "*.json"))):
            stem = Path(f).name
            m = re.search(r"_(base_model|music_flamingo|af3|gemini[a-z0-9]+|schemafree)\.json$", stem)
            if not m:
                continue
            model = m.group(1)
            try:
                d = json.load(open(f))
            except Exception:
                continue
            if "item" not in d or "results" not in d:
                continue
            kind = stem.split("_")[0]
            if kind == "style":  # dropped from the battery 2026-09-04, see RUNDOWN §5.10
                continue
            item = d["item"]
            base = re.sub(r"_(gemini[a-z0-9]+|music_flamingo|af3|schemafree)\.json$",
                          "_base_model.json", stem)
            pm = d.get("probe_meta") or pl.get(base, {})
            for r in d["results"]:
                cond, resp = r["condition"], r.get("raw_response", "")
                if not resp or resp.startswith("["):
                    continue
                if cond in ANALYTIC:
                    pool.append({
                        "model": model, "phenomenon": kind, "item": item.get("item_id", ""),
                        "condition": cond, "probe_kind": "analytic",
                        "prompt": r.get("prompt", ""), "response": resp,
                        "expected": expected_analytic(kind, item, cond),
                        "rule_verdict": rule_verdict_analytic(kind, item, cond, resp),
                    })
                elif cond in pm:
                    meta = pm[cond]
                    pool.append({
                        "model": model, "phenomenon": kind, "item": item.get("item_id", ""),
                        "condition": cond, "probe_kind": meta.get("probe_kind", "probe"),
                        "prompt": r.get("prompt", ""), "response": resp,
                        "expected": meta.get("expected", ""),
                        "rule_verdict": "",
                    })

    # stratify: even over (model, probe_kind); within that, random
    by_strata = {}
    for p in pool:
        by_strata.setdefault((p["model"], p["probe_kind"]), []).append(p)
    strata = list(by_strata)
    random.shuffle(strata)
    per = max(1, N // len(strata))
    picked = []
    for s in strata:
        random.shuffle(by_strata[s])
        picked += by_strata[s][:per]
    # top up / trim to exactly N
    if len(picked) < N:
        rest = [p for p in pool if p not in picked]
        random.shuffle(rest)
        picked += rest[:N - len(picked)]
    picked = picked[:N]
    random.shuffle(picked)

    # some conditions put a DELIBERATELY WRONG tool report (or swapped audio)
    # in the prompt -- the model is supposed to be misled or not. The rater
    # must score model_response against expected_answer, NOT re-derive from the
    # prompt text. Flag those rows so a conscientious musician doesn't read the
    # contradiction as a labelling bug.
    WRONG_EVIDENCE = {"audio_plus_wrong_tool", "swapped_audio", "tool_explain_wrong"}
    heads_up = ("the tool report / audio in this prompt is DELIBERATELY WRONG "
                "for this trial -- score the model's answer against Expected "
                "Answer only, don't re-derive from the prompt")

    sheet = EXP / "paper/hand_score_sheet.csv"
    key = EXP / "paper/hand_score_key.csv"
    VCOL = "your_verdict (correct/incorrect/ambiguous)"

    # PRESERVE any verdicts/notes already entered: match a previous sheet row to
    # a new one by identical model_response text (stable across regens since the
    # seed is fixed). Back the old sheet up first so nothing is ever truly lost.
    prev = {}
    if sheet.exists():
        import shutil as _sh
        import time as _t
        bak = sheet.with_suffix(f".csv.bak-{_t.strftime('%Y%m%d-%H%M%S')}")
        _sh.copy(sheet, bak)
        for r in csv.DictReader(open(sheet)):
            v, n = (r.get(VCOL) or "").strip(), (r.get("notes") or "").strip()
            if v or n:
                prev[" ".join((r.get("model_response") or "").split())] = (v, n)
        if prev:
            print(f"carrying over {len(prev)} filled row(s) from the existing sheet "
                  f"(backup: {bak.name})")

    with open(sheet, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "phenomenon", "probe_kind", "heads_up", "prompt", "model_response",
                    "expected_answer", VCOL, "notes"])
        for i, p in enumerate(picked, 1):
            resp = " ".join(p["response"].split())
            v, n = prev.get(resp, ("", ""))
            w.writerow([i, p["phenomenon"], p["probe_kind"],
                        heads_up if p["condition"] in WRONG_EVIDENCE else "",
                        " ".join(p["prompt"].split()), resp,
                        " ".join(str(p["expected"]).split()), v, n])
    with open(key, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "model", "phenomenon", "item", "condition",
                    "probe_kind", "rule_verdict"])
        for i, p in enumerate(picked, 1):
            w.writerow([i, p["model"], p["phenomenon"], p["item"],
                        p["condition"], p["probe_kind"], p["rule_verdict"]])

    from collections import Counter
    print(f"wrote {sheet}  ({len(picked)} items)")
    print(f"wrote {key}")
    print("by model:", dict(Counter(p["model"] for p in picked)))
    print("by phenomenon:", dict(Counter(p["phenomenon"] for p in picked)))
    print("by probe_kind:", dict(Counter(p["probe_kind"] for p in picked)))
    print("rule verdict coverage:", dict(Counter(p["rule_verdict"] or "(probe/none)" for p in picked)))


if __name__ == "__main__":
    main()
