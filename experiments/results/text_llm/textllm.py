"""W1: the derivation ladder given to TEXT-ONLY LLMs.

The no-audio condition of the paper is already pure text, so the identical
report strings can be sent to a model with no audio training at all. This is
the comparison R2 asks for: is the depth collapse an audio-LM failure, or
general LLM reasoning over tool output?

Uses the repo's own build_prompt(..., with_audio=False) and is_correct, so the
numbers land in the same units as Table 3.
"""
import json, glob, os, sys, time, argparse
from concurrent.futures import ThreadPoolExecutor
EXP = "/mnt/data/sethu/data/tool_augmented_music_understanding/experiments"
sys.path.insert(0, EXP + "/gpu"); sys.path.insert(0, EXP)
os.chdir(EXP)
from eval_format_sweep import FMT, build_prompt
from score_format_sweep import is_correct
from portkey_ai import Portkey

PHENOM = "modulation_depth"
RUNGS = ["d0_verdict", "d1_target_key", "d2_pivot_chord",
         "d2r_pivot_chord_rule", "d3_pivot_pitches"]

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--limit", type=int, default=None)
ap.add_argument("--out", required=True)
ap.add_argument("--workers", type=int, default=8)
a = ap.parse_args()

client = Portkey(api_key=os.environ["PORTKEY_API_KEY"])
files = sorted(glob.glob(f"{EXP}/results/suite_gen/{PHENOM}_*.json"))
items = [json.load(open(f))["item"] for f in files]
if a.limit: items = items[:a.limit]

jobs = []
for it in items:
    for ver in ("a", "b"):
        fmts = FMT[PHENOM](it[f"tool_report_{ver}"], ver)
        for rung in RUNGS:
            jobs.append((it["item_id"], ver, rung,
                         build_prompt(PHENOM, fmts[rung], False)))
print(f"{len(items)} items x 2 versions x {len(RUNGS)} rungs = {len(jobs)} calls", flush=True)

def run(j):
    iid, ver, rung, prompt = j
    for attempt in range(5):
        try:
            reasoning = any(t in a.model for t in ("gpt-5", "/o3", "/o4"))
            kw = ({"max_completion_tokens": 4000} if reasoning
                  else {"max_tokens": 200, "temperature": 0})
            r = client.chat.completions.create(
                model=a.model, messages=[{"role": "user", "content": prompt}], **kw)
            return dict(item_id=iid, version=ver, rung=rung,
                        response=(r.choices[0].message.content or "").strip())
        except Exception as e:
            if attempt == 4:
                return dict(item_id=iid, version=ver, rung=rung,
                            response="", error=f"{type(e).__name__}: {e}"[:200])
            time.sleep(min(30, 2 ** attempt * 3))

t0 = time.time()
with ThreadPoolExecutor(max_workers=a.workers) as ex:
    out = list(ex.map(run, jobs))
json.dump(out, open(a.out, "w"), indent=1)
err = sum(1 for o in out if o.get("error"))
print(f"done in {time.time()-t0:.0f}s, {err} errors -> {a.out}", flush=True)

from collections import defaultdict
by = defaultdict(dict)
for o in out:
    by[(o["rung"], o["item_id"])][o["version"]] = is_correct(PHENOM, o["version"], o["response"])
print(f"\n{'rung':<24}{'pair acc':>10}{'n pairs':>9}")
for rung in RUNGS:
    p = [v for (r, _), v in by.items() if r == rung and len(v) == 2]
    if p: print(f"{rung:<24}{100*sum(1 for v in p if all(v.values()))/len(p):>9.0f}%{len(p):>9}")
