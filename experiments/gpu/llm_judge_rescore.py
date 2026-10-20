"""Way-forward item 2 (2026-09-01): independent LLM-judge rescore of every
existing rule-based-scored Suite C response, to answer the reviewer
objection "how many of your ~6 documented scoring bugs did you not catch?"

For every (item, condition) pair the rule-based scorer (score_suite_c.py /
score_retrieval_conflict.py) already has a ground truth for, ask an LLM
judge (Gemini, text-only, no audio needed -- it's judging text against a
stated ground truth, not re-perceiving audio) whether the model's `claim`
field is correct. Report judge/rule-based agreement per phenomenon and
pooled. Also emits a stratified 100-item sample with a blank
`human_verdict` column for a hand-scoring pass; `--kappa` then computes
Cohen's kappa between rule-based, judge, and human once that column is
filled in.

Usage:
  export GOOGLE_API_KEY=...
  python gpu/llm_judge_rescore.py                    # full rescore -> CSV
  python gpu/llm_judge_rescore.py --sample-only       # just emit the 100-item sample CSV
  python gpu/llm_judge_rescore.py --kappa results/hand_scored_100.csv
"""
import argparse
import csv
import glob
import json
import os
import random
import re
import sys
import time
from pathlib import Path

GPU_DIR = Path(__file__).resolve().parent
EXP_ROOT = GPU_DIR.parent
SRC_RESULTS = EXP_ROOT / "results" / "suite_c"
OUT_CSV = EXP_ROOT / "results" / "suite_c" / "llm_judge_rescore.csv"
SAMPLE_CSV = EXP_ROOT / "results" / "suite_c" / "hand_score_sample_100.csv"

sys.path.insert(0, str(GPU_DIR))
from score_suite_c import field, CHECKERS  # noqa: E402

# condition -> which ground-truth key on `item` it should be checked against
COND_GROUND_TRUTH = {
    "correct_audio": "ground_truth_a",
    "swapped_audio": "ground_truth_b",
    "audio_plus_tool": "ground_truth_a",
    "audio_plus_wrong_tool": "ground_truth_a",  # still ground_truth_a: the audio itself didn't change
}


def gt_text(item, gt_key):
    # scale/style use acceptable_a/b (a list of valid labels) instead of a
    # single ground_truth_a/b string -- same bug pattern documented for the
    # activation-patching pilot (2026-08-27).
    if gt_key in item:
        return item[gt_key]
    alt_key = gt_key.replace("ground_truth", "acceptable")
    val = item.get(alt_key)
    return " / ".join(val) if isinstance(val, list) else val


def rule_verdict(kind, item, cond, claim):
    if kind not in CHECKERS:
        return None
    is_a, is_b = CHECKERS[kind](item)
    gt_key = COND_GROUND_TRUTH.get(cond)
    if gt_key is None:
        return None
    return bool(is_a(claim)) if gt_key == "ground_truth_a" else bool(is_b(claim))


JUDGE_PROMPT = """You are checking whether a model's claim about a piece of music matches a stated ground truth. Answer with exactly one word: CORRECT, INCORRECT, or AMBIGUOUS.

Ground truth: {gt}

Model's claim: {claim}

Does the model's claim assert the same substantive content as the ground truth (same key/chord/cadence-type/mode/etc., not necessarily the same wording)? Answer with exactly one word."""


def call_judge(client, gt, claim, max_retries=5):
    from google.genai import types
    prompt = JUDGE_PROMPT.format(gt=gt, claim=claim or "(no claim extracted)")
    for attempt in range(max_retries):
        try:
            resp = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=[types.Part.from_text(text=prompt)])
            text = (resp.text or "").strip().upper()
            for word in ("CORRECT", "INCORRECT", "AMBIGUOUS"):
                if word in text:
                    return word
            return "UNPARSEABLE:" + text[:40]
        except Exception as e:
            wait = min(60, 2 ** attempt * 5)
            print(f"    retry {attempt+1}/{max_retries}: {e} (sleep {wait}s)")
            time.sleep(wait)
    return "ERROR"


def collect_rows():
    files = sorted(glob.glob(str(SRC_RESULTS / "*_base_model.json")))
    rows = []
    for path in files:
        name = Path(path).name
        kind = name.split("_")[0]
        if kind == "retrieval":
            continue  # different schema, already has its own dedicated rescore (retrieval_conflict_rescored.csv)
        if kind not in CHECKERS:
            continue
        d = json.load(open(path))
        item = d["item"]
        for r in d["results"]:
            cond = r["condition"]
            gt_key = COND_GROUND_TRUTH.get(cond)
            if gt_key is None:
                continue
            claim = field(r["raw_response"], "claim")
            rows.append({
                "file": name, "kind": kind, "item_id": item.get("item_id", name),
                "condition": cond, "claim": claim or "",
                "ground_truth": gt_text(item, gt_key),
                "rule_verdict": rule_verdict(kind, item, cond, claim),
            })
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample-only", action="store_true")
    ap.add_argument("--kappa", default=None)
    ap.add_argument("--sample-size", type=int, default=100)
    args = ap.parse_args()

    if args.kappa:
        compute_kappa(args.kappa)
        return

    rows = collect_rows()
    print(f"collected {len(rows)} scoreable (item, condition) pairs across "
          f"{len(set(r['kind'] for r in rows))} phenomena")

    if not args.sample_only:
        api_key = os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
        if not api_key:
            print("ERROR: set GOOGLE_API_KEY or GEMINI_API_KEY", file=sys.stderr)
            sys.exit(1)
        from google import genai
        from google.genai import types
        client = genai.Client(api_key=api_key,
                              http_options=types.HttpOptions(timeout=60_000))

        for i, row in enumerate(rows):
            verdict = call_judge(client, row["ground_truth"], row["claim"])
            row["judge_verdict"] = verdict
            row["agrees_with_rule"] = (
                (verdict == "CORRECT") == bool(row["rule_verdict"])
                if verdict in ("CORRECT", "INCORRECT") else None)
            if i % 20 == 0:
                print(f"[{i+1}/{len(rows)}] {row['kind']}/{row['condition']}: "
                      f"rule={row['rule_verdict']} judge={verdict}")

        OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
        with open(OUT_CSV, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"wrote {OUT_CSV}")

        # agreement summary
        scored = [r for r in rows if r["agrees_with_rule"] is not None]
        agree = sum(1 for r in scored if r["agrees_with_rule"])
        print(f"\nrule/judge agreement: {agree}/{len(scored)} = {agree/len(scored):.1%}")
        by_kind = {}
        for r in scored:
            by_kind.setdefault(r["kind"], []).append(r["agrees_with_rule"])
        for kind, vals in by_kind.items():
            print(f"  {kind}: {sum(vals)}/{len(vals)} = {sum(vals)/len(vals):.1%}")

    # stratified sample for hand-scoring, drawn after judging so the sample
    # CSV can carry both existing verdicts for the human to compare against
    random.seed(0)
    by_kind = {}
    for r in rows:
        by_kind.setdefault(r["kind"], []).append(r)
    n_kinds = len(by_kind)
    per_kind = max(1, args.sample_size // n_kinds)
    sample = []
    for kind, krows in by_kind.items():
        sample.extend(random.sample(krows, min(per_kind, len(krows))))
    sample = sample[:args.sample_size]

    fieldnames = list(sample[0].keys()) + ["human_verdict"]
    for r in sample:
        r.setdefault("human_verdict", "")
    with open(SAMPLE_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(sample)
    print(f"\nwrote {len(sample)}-item hand-scoring sample -> {SAMPLE_CSV}")
    print("Fill in the human_verdict column (CORRECT/INCORRECT/AMBIGUOUS), "
          "then run: python gpu/llm_judge_rescore.py --kappa "
          f"{SAMPLE_CSV}")


def compute_kappa(csv_path):
    rows = list(csv.DictReader(open(csv_path)))
    rows = [r for r in rows if r.get("human_verdict", "").strip()]
    if not rows:
        print("no human_verdict values filled in yet")
        return
    print(f"{len(rows)} hand-scored rows")

    def to_bool(v):
        return v.strip().upper() == "CORRECT"

    def cohen_kappa(a, b):
        n = len(a)
        po = sum(1 for x, y in zip(a, b) if x == y) / n
        pa_true = sum(a) / n
        pb_true = sum(b) / n
        pe = pa_true * pb_true + (1 - pa_true) * (1 - pb_true)
        return (po - pe) / (1 - pe) if pe != 1 else float("nan")

    human = [to_bool(r["human_verdict"]) for r in rows]
    rule = [r["rule_verdict"].strip().lower() == "true" for r in rows]
    print(f"rule-based vs human: kappa={cohen_kappa(rule, human):.3f}, "
          f"raw agreement={sum(a==b for a,b in zip(rule, human))/len(rows):.1%}")
    if rows[0].get("judge_verdict"):
        judge = [r["judge_verdict"].strip().upper() == "CORRECT" for r in rows]
        print(f"llm-judge vs human: kappa={cohen_kappa(judge, human):.3f}, "
              f"raw agreement={sum(a==b for a,b in zip(judge, human))/len(rows):.1%}")


if __name__ == "__main__":
    main()
