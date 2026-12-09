"""W1 part 2: the FORMAT PROFILE (Table 2) and the flipped verdict (Finding 1)
given to text-only LLMs, on the same modulation+structure battery."""
import json, glob, os, sys, time, argparse
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict
EXP = "/mnt/data/sethu/data/tool_augmented_music_understanding/experiments"
sys.path.insert(0, EXP + "/gpu"); sys.path.insert(0, EXP)
os.chdir(EXP)
from eval_format_sweep import FMT, build_prompt
from score_format_sweep import is_correct
from portkey_ai import Portkey

FORMATS = ["F1_verbatim_answer", "F2_atomic_measure",
           "F3_prose", "F4_multifact_report", "F5_multifact_distr", "F6_json"]
ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--workers", type=int, default=12)
a = ap.parse_args()
client = Portkey(api_key=os.environ["PORTKEY_API_KEY"])

items = {}
for ph in ("modulation", "structure"):
    for f in glob.glob(f"{EXP}/results/format_sweep/{ph}_*.json"):
        d = json.load(open(f))
        if d.get("phenom") != ph: continue
        items[(ph, d["item"]["item_id"])] = d["item"]
print(f"{len(items)} battery items", flush=True)

jobs = []
for (ph, iid), it in sorted(items.items()):
    for ver in ("a", "b"):
        fmts = FMT[ph](it[f"tool_report_{ver}"], ver)
        for fmt in FORMATS:
            if fmt in fmts:
                jobs.append((ph, iid, ver, fmt, build_prompt(ph, fmts[fmt], False)))
print(f"{len(jobs)} calls", flush=True)

def run(j):
    ph, iid, ver, fmt, prompt = j
    for k in range(5):
        try:
            r = client.chat.completions.create(model=a.model,
                messages=[{"role": "user", "content": prompt}], max_tokens=200, temperature=0)
            return dict(ph=ph, item_id=iid, version=ver, fmt=fmt,
                        response=(r.choices[0].message.content or "").strip())
        except Exception as e:
            if k == 4: return dict(ph=ph, item_id=iid, version=ver, fmt=fmt, response="", error=str(e)[:150])
            time.sleep(min(30, 2 ** k * 3))

t0 = time.time()
with ThreadPoolExecutor(max_workers=a.workers) as ex: out = list(ex.map(run, jobs))
json.dump(out, open(a.out, "w"), indent=1)
print(f"done {time.time()-t0:.0f}s, {sum(1 for o in out if o.get('error'))} errors", flush=True)

OPP = {"a": "b", "b": "a"}
by = defaultdict(dict)
for o in out: by[(o["fmt"], o["ph"], o["item_id"])][o["version"]] = is_correct(o["ph"], o["version"], o["response"])
print(f"\n{'format':<24}{'pair acc':>10}{'n':>6}")
for fmt in FORMATS:
    p = [v for k, v in by.items() if k[0] == fmt and len(v) == 2]
    if p: print(f"{fmt:<24}{100*sum(1 for v in p if all(v.values()))/len(p):>9.0f}%{len(p):>6}")
I = {"F1_verbatim_answer", "F3_prose"}; R = {"F2_atomic_measure", "F4_multifact_report", "F5_multifact_distr", "F6_json"}
iv = [v for k, v in by.items() if k[0] in I and len(v) == 2]; rv = [v for k, v in by.items() if k[0] in R and len(v) == 2]
pi = 100*sum(1 for v in iv if all(v.values()))/len(iv); pr = 100*sum(1 for v in rv if all(v.values()))/len(rv)
print(f"\n  verdict(F1,F3)={pi:.1f}%  measurement(F2,F4-6)={pr:.1f}%  delta={pi-pr:+.1f}pp")
