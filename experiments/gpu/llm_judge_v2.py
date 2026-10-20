"""LLM-judge rescore v2 (2026-09-03) — all models, analytical claims AND
the description/restatement probes, via raw REST (the google.genai SDK
went 90x slow; text-only REST is fine).

For every (model, item, condition) the judge (gemini-2.5-flash, text-only)
sees the model's response + the stated ground truth / expected probe
answer and returns CORRECT / INCORRECT / AMBIGUOUS. Reports:
  - rule-vs-judge agreement (the "how many scoring bugs did you miss" number)
  - judge-based perceived_ok / parsed_ok / prior_override per model
    (the mechanistic claim — is the open-model failure integration, not
    perception/parsing — must survive the judge, not just the regex)

  python gpu/llm_judge_v2.py                 # all models, full
  python gpu/llm_judge_v2.py --tag base_model --kind structure
  python gpu/llm_judge_v2.py --limit 50
"""
import argparse
import base64  # noqa: F401
import glob
import json
import os
import re
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

GPU_DIR = Path(__file__).resolve().parent
EXP_ROOT = GPU_DIR.parent
sys.path.insert(0, str(GPU_DIR))
from score_suite_c import CHECKERS, field  # noqa: E402

RES = EXP_ROOT / "results" / "suite_c"
GRES = EXP_ROOT / "results" / "suite_c_gemini"
OUT = EXP_ROOT / "results" / "llm_judge_v2.csv"
API = "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent"

for _l in (EXP_ROOT / ".env").read_text().splitlines() if (EXP_ROOT / ".env").exists() else []:
    if _l.strip() and not _l.startswith("#") and "=" in _l:
        k, _, v = _l.partition("="); os.environ.setdefault(k.strip(), v.strip().strip('"'))

JUDGE = """You are grading whether a model's answer to a music question matches the correct answer.

CORRECT ANSWER: {gt}

MODEL'S ANSWER: {ans}

Step 1: In one short phrase, state the specific claim the model made (e.g. "authentic cadence to C", "E minor", "same/returns", "declined to answer").
Step 2: Compare to the correct answer. They match only if the CORE musical content is the same: same cadence TYPE (authentic vs deceptive vs half vs plagal), same key, same mode, same chord, same yes/no, same same-vs-different. Near-misses and wrong types do NOT match.
Step 3: End your reply with exactly one line: "VERDICT: CORRECT" or "VERDICT: INCORRECT" or "VERDICT: AMBIGUOUS" (AMBIGUOUS only if the model gave no determinable answer)."""


def judge(gt, ans, retries=4):
    key = os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
    body = {"contents": [{"parts": [{"text": JUDGE.format(gt=gt, ans=ans or "(no answer)")}]}],
            "generationConfig": {"thinkingConfig": {"thinkingBudget": 512}, "maxOutputTokens": 1500}}
    for a in range(retries):
        try:
            r = requests.post(f"{API}?key={key}", json=body, timeout=45)
            if r.status_code == 200:
                cs = r.json().get("candidates", [])
                t = "".join(p.get("text", "") for p in cs[0]["content"]["parts"]).upper() if cs else ""
                m = re.search(r"VERDICT:\s*(CORRECT|INCORRECT|AMBIGUOUS)", t)
                if m: return m.group(1)
                return "AMBIGUOUS"
            raise RuntimeError(f"{r.status_code}:{r.text[:120]}")
        except Exception as e:
            print(f"    judge retry {a+1}: {e}", flush=True)
            time.sleep(min(40, 2 ** a * 5))
    return "ERROR"


COND_GT = {"correct_audio": "a", "swapped_audio": "b",
           "audio_plus_tool": "a", "audio_plus_wrong_tool": "a"}


def gt_for(item, ab):
    for k in (f"ground_truth_{ab}", f"acceptable_{ab}"):
        v = item.get(k)
        if isinstance(v, list):
            return " / ".join(v)
        if v:
            return v
    return None


def all_files():
    out = []
    for pat, tag in [("*_base_model.json", "base_model"),
                     ("*_music_flamingo.json", "music_flamingo"),
                     ("*_af3.json", "af3")]:
        out += [(f, tag) for f in glob.glob(str(RES / pat)) if "_001_" not in Path(f).name]
    out += [(f, "gemini25flash") for f in glob.glob(str(GRES / "*_gemini25flash.json"))]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag"); ap.add_argument("--kind"); ap.add_argument("--limit", type=int)
    a = ap.parse_args()

    # probe_meta lives in the base files
    pm_lookup = {}
    for f in glob.glob(str(RES / "*_base_model.json")):
        try:
            pm_lookup[Path(f).name] = json.load(open(f)).get("probe_meta")
        except Exception:
            pass

    files = all_files()
    if a.tag:
        files = [(f, t) for f, t in files if t == a.tag]
    if a.kind:
        files = [(f, t) for f, t in files if Path(f).name.startswith(a.kind)]
    files.sort()
    if a.limit:
        files = files[:a.limit]

    tasks = []  # (meta-dict-without-judge, gt, ans)
    for path, tag in files:
        d = json.load(open(path)); item = d["item"]
        kind = Path(path).name.split("_")[0]
        if kind not in CHECKERS:
            continue
        conds = {r["condition"]: r["raw_response"] for r in d["results"]}
        base = re.sub(r"_(music_flamingo|af3|gemini25flash)\.json$", "_base_model.json", Path(path).name)
        pm = d.get("probe_meta") or pm_lookup.get(base) or {}
        for cond, ab in COND_GT.items():
            if cond not in conds:
                continue
            gt = gt_for(item, ab)
            if not gt:
                continue
            ans = field(conds[cond], "claim") or conds[cond]
            tasks.append((dict(tag=tag, kind=kind, item=item["item_id"], cond=cond,
                               kindof="claim", gt=gt, ans=ans[:400]), gt, ans))
        for cond, meta in pm.items():
            if cond not in conds:
                continue
            tasks.append((dict(tag=tag, kind=kind, item=item["item_id"], cond=cond,
                               kindof="probe", gt=meta["expected"], ans=conds[cond][:400]),
                          meta["expected"], conds[cond]))
    print(f"{len(tasks)} judgments to run", flush=True)
    rows = []
    done = [0]
    def _run(t):
        meta, gt, ans = t
        meta["judge"] = judge(gt, ans)
        done[0] += 1
        if done[0] % 200 == 0:
            print(f"  {done[0]}/{len(tasks)}", flush=True)
        return meta
    with ThreadPoolExecutor(max_workers=8) as ex:
        rows = list(ex.map(_run, tasks))

    OUT.write_text("tag,kind,item,cond,kindof,judge,gt,ans\n" + "\n".join(
        f'"{r["tag"]}","{r["kind"]}","{r["item"]}","{r["cond"]}","{r["kindof"]}","{r["judge"]}",'
        f'"{r["gt"][:120].replace(chr(34), "")}","{r["ans"][:200].replace(chr(34), "")}"' for r in rows))
    print(f"\nwrote {OUT}  ({len(rows)} judgments)")

    # ---- summary: judge-based perceived_ok / parsed_ok / prior_override ----
    by = defaultdict(lambda: defaultdict(dict))  # (tag,kind,item) -> {cond: judge}
    for r in rows:
        by[(r["tag"], r["kind"], r["item"])][r["cond"]] = r["judge"]

    agg = defaultdict(lambda: defaultdict(lambda: [0, 0]))  # tag -> metric -> [k,n]
    for (tag, kind, it), cj in by.items():
        def ok(c):
            return cj.get(c) == "CORRECT"
        perc = [ok(c) for c in cj if c.startswith("perceive_")]
        rest = [ok(c) for c in cj if c.startswith("restate_")]
        twoafc = ok("correct_audio") and ok("swapped_audio")
        if perc:
            agg[tag]["perceived_ok"][0] += all(perc); agg[tag]["perceived_ok"][1] += 1
        if rest:
            agg[tag]["parsed_ok"][0] += all(rest); agg[tag]["parsed_ok"][1] += 1
        if "correct_audio" in cj and "swapped_audio" in cj:
            agg[tag]["twoAFC"][0] += twoafc; agg[tag]["twoAFC"][1] += 1
        if perc and rest and "correct_audio" in cj:
            agg[tag]["prior_override"][0] += (all(perc) and all(rest) and not twoafc)
            agg[tag]["prior_override"][1] += 1

    print("\n=== JUDGE-BASED (per model) ===")
    for tag, m in agg.items():
        print(f"  {tag}: " + "  ".join(
            f"{k}={v[0]}/{v[1]}" for k, v in m.items()))


if __name__ == "__main__":
    main()
