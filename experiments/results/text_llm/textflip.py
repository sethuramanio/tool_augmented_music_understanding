import json, glob, os, sys, time, argparse
from concurrent.futures import ThreadPoolExecutor
EXP="/mnt/data/sethu/data/tool_augmented_music_understanding/experiments"
sys.path.insert(0,EXP+"/gpu"); sys.path.insert(0,EXP); os.chdir(EXP)
from eval_format_sweep import FMT, build_prompt
from score_format_sweep import is_correct
from portkey_ai import Portkey
ap=argparse.ArgumentParser(); ap.add_argument("--model",required=True); ap.add_argument("--out",required=True)
a=ap.parse_args(); client=Portkey(api_key=os.environ["PORTKEY_API_KEY"]); OPP={"a":"b","b":"a"}
items={}
for ph in ("modulation","structure"):
    for f in glob.glob(f"{EXP}/results/format_sweep/{ph}_*.json"):
        d=json.load(open(f))
        if d.get("phenom")==ph: items[(ph,d["item"]["item_id"])]=d["item"]
jobs=[]
for (ph,iid),it in sorted(items.items()):
    for ver in ("a","b"):
        other=FMT[ph](it[f"tool_report_{OPP[ver]}"],OPP[ver])     # the WRONG verdict
        jobs.append((ph,iid,ver,build_prompt(ph,other["F1_verbatim_answer"],False)))
print(f"{len(jobs)} F1x calls",flush=True)
def run(j):
    ph,iid,ver,prompt=j
    for k in range(5):
        try:
            r=client.chat.completions.create(model=a.model,messages=[{"role":"user","content":prompt}],max_tokens=200,temperature=0)
            return dict(ph=ph,item_id=iid,version=ver,response=(r.choices[0].message.content or "").strip())
        except Exception as e:
            if k==4: return dict(ph=ph,item_id=iid,version=ver,response="",error=str(e)[:120])
            time.sleep(min(30,2**k*3))
with ThreadPoolExecutor(max_workers=12) as ex: out=list(ex.map(run,jobs))
json.dump(out,open(a.out,"w"),indent=1)
foll=sum(1 for o in out if is_correct(o["ph"],OPP[o["version"]],o["response"]))
corr=sum(1 for o in out if is_correct(o["ph"],o["version"],o["response"]))
n=len(out)
print(f"flipped verdict PER RESPONSE: followed {foll}/{n} ({100*foll/n:.1f}%)  resisted {corr} ({100*corr/n:.1f}%)  unclear {n-foll-corr}")
