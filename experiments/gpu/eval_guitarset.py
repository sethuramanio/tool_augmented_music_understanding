"""Real-audio arm: GuitarSet (2026-09-03).

360 real solo/comp acoustic-guitar recordings (30 s), CC BY 4.0, with
expert JAMS annotations (key_mode, chord, beat). We ask the SAME
attribution questions as the synthetic battery, on real audio:

  key ID     -- "What key is this in?"          GT: key_mode / filename
  chord@t    -- "What chord is playing at Ts?"    GT: chord annotation

Conditions per item (mirrors the synthetic battery):
  audio_only          -- audio, natural question
  audio_plus_annot    -- audio + the GuitarSet annotation as a tool report
  annot_only          -- annotation only, no audio  (reasoning ceiling)
  audio_plus_wrong_annot -- audio + a DIFFERENT recording's annotation
                            (does the answer track the annotation content?)

Model-agnostic: --model {qwen, gemini-2.5-flash, music_flamingo, af3}.
Writes {item, results} JSON per (recording, question) so it drops into the
same scoring pipeline.

  export GOOGLE_API_KEY=...
  python gpu/eval_guitarset.py --model gemini-2.5-flash --limit 40
  python gpu/eval_guitarset.py --model qwen                 # on the pod
"""
import argparse
import base64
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
GS = Path(os.environ.get("GUITARSET_DIR", "/workspace/guitarset"))
OUT = EXP_ROOT / "results" / "guitarset"
API = "https://generativelanguage.googleapis.com/v1beta/models"

for _l in (EXP_ROOT / ".env").read_text().splitlines() if (EXP_ROOT / ".env").exists() else []:
    if _l.strip() and not _l.startswith("#") and "=" in _l:
        k, _, v = _l.partition("="); os.environ.setdefault(k.strip(), v.strip().strip('"'))

# ---- annotation parsing -------------------------------------------------

_FNAME = re.compile(r"^(\d+)_([A-Za-z]+\d?)-(\d+)-([A-G][b#]?)_(solo|comp)")


def parse_jams(jams_path: Path):
    d = json.load(open(jams_path))
    key = None
    chords = []  # (time, dur, label)
    for ann in d.get("annotations", []):
        ns = ann.get("namespace", "")
        if ns == "key_mode" and ann["data"]:
            key = ann["data"][0]["value"]  # e.g. "Eb:major" or "Eb"
        elif ns == "chord":
            for ob in ann["data"]:
                chords.append((ob["time"], ob["duration"], ob["value"]))
    return key, sorted(chords)


def norm_key(k: str):
    if not k:
        return None
    k = k.replace(":", " ").replace("major", "major").replace("minor", "minor").strip()
    return k if " " in k else k + " major"


def chord_at(chords, t):
    for (start, dur, lab) in chords:
        if start <= t < start + dur and lab not in ("N", "X"):
            return lab
    return None


def fmt_annot(key, chords):
    parts = [f"key: {key}"] if key else []
    seq = [f"{s:.1f}s:{lab}" for s, d, lab in chords if lab not in ("N", "X")][:24]
    parts.append("chords: " + ", ".join(seq))
    return "annotation_report -- " + " | ".join(parts)


# ---- model callers ----------------------------------------------------

def call_gemini(model, prompt, audio_path):
    key = os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
    if not key and os.environ.get("PORTKEY_VERTEX_SLUG"):
        # 2026-09-24: no Google key on this machine; go through Portkey -> Vertex
        # (same path the ladder and knowledge probes used), see eval_gemini_suite_c.
        sys.path.insert(0, str(GPU_DIR))
        import eval_gemini_suite_c as gm
        gm.MODEL = model
        return gm.call_gemini_portkey(prompt, Path(audio_path) if audio_path else None)
    parts = []
    if audio_path:
        data = Path(audio_path).read_bytes()
        parts.append({"inline_data": {"mime_type": "audio/wav",
                                      "data": base64.b64encode(data).decode()}})
    parts.append({"text": prompt})
    import requests
    for a in range(4):
        try:
            r = requests.post(f"{API}/{model}:generateContent?key={key}",
                              json={"contents": [{"parts": parts}]}, timeout=120)
            if r.status_code == 200:
                cs = r.json().get("candidates", [])
                return "".join(p.get("text", "") for p in cs[0]["content"]["parts"]) if cs else ""
            raise RuntimeError(f"{r.status_code}:{r.text[:150]}")
        except Exception as e:
            print(f"    retry {a+1}: {e}", flush=True); time.sleep(min(40, 2 ** a * 5))
    return "[ERROR]"


_QWEN = {}


def call_qwen(prompt, audio_path):
    if "m" not in _QWEN:
        sys.path.insert(0, str(GPU_DIR))
        from train_track_d import load_qwen_omni_for_training
        import torch
        m, p, _ = load_qwen_omni_for_training(); m.eval()
        _QWEN.update(m=m, p=p, torch=torch)
    m, p, torch = _QWEN["m"], _QWEN["p"], _QWEN["torch"]
    content = ([{"type": "audio", "audio": str(audio_path)}] if audio_path else []) + [{"type": "text", "text": prompt}]
    inp = p.apply_chat_template([{"role": "user", "content": content}], add_generation_prompt=True,
                                tokenize=True, return_dict=True, return_tensors="pt").to(m.device)
    with torch.no_grad():
        out = m.generate(**inp, max_new_tokens=200, do_sample=False, return_audio=False)
    if isinstance(out, tuple):
        out = out[0]
    return p.batch_decode(out[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)[0]


def generate(model, prompt, audio_path):
    if model == "qwen":
        return call_qwen(prompt, audio_path)
    if model.startswith("gemini"):
        return call_gemini(model, prompt, audio_path)
    # music_flamingo / af3
    sys.path.insert(0, str(GPU_DIR))
    import eval_suite_c_flamingo as fl
    if "m" not in _QWEN:
        _QWEN["m"], _QWEN["p"] = fl.load_model(model)
    return fl.generate(_QWEN["m"], _QWEN["p"], prompt, audio_path)


# ---- main -----------------------------------------------------------

Q_KEY = "What key is this piece in? Answer with just the key (e.g. 'E major' or 'F# minor')."
Q_CHORD = "What chord is being played at {t:.1f} seconds into the recording? Answer with just the chord name."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--limit", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    tag = a.model.replace("gemini-", "gemini").replace(".", "").replace("-", "")

    jamses = sorted(glob.glob(str(GS / "annotation" / "*.jams")))
    if not jamses:
        print(f"no JAMS under {GS}/annotation -- set GUITARSET_DIR", file=sys.stderr); sys.exit(1)
    random.Random(a.seed).shuffle(jamses)
    jamses = jamses[:a.limit]

    OUT.mkdir(parents=True, exist_ok=True)
    done = 0
    for jp in jamses:
        stem = Path(jp).stem
        wav = GS / "audio_mic" / f"{stem}_mic.wav"
        if not wav.exists():
            # try other layouts
            alt = list(GS.rglob(f"{stem}*_mic.wav"))
            wav = alt[0] if alt else None
        key, chords = parse_jams(Path(jp))
        key = norm_key(key)
        if not key or not chords:
            continue
        # a wrong annotation from a different recording
        others = [x for x in jamses if x != jp]
        wk, wc = parse_jams(Path(random.Random(a.seed).choice(others)))
        wrong_annot = fmt_annot(norm_key(wk), wc)
        annot = fmt_annot(key, chords)

        for qname, q, gt in [
            ("key", Q_KEY, key),
            ("chord", Q_CHORD.format(t=chords[len(chords) // 2][0] + 0.3),
             chord_at(chords, chords[len(chords) // 2][0] + 0.3)),
        ]:
            if gt is None:
                continue
            out_path = OUT / f"guitarset_{qname}_{stem}_{tag}.json"
            if out_path.exists():
                continue
            conds = {
                "audio_only": (q, wav),
                "audio_plus_annot": (f"{annot}\n\n{q}", wav),
                "annot_only": (f"{annot}\n\n{q}", None),
                "audio_plus_wrong_annot": (f"{wrong_annot}\n\n{q}", wav),
            }
            results = []
            for cn, (prompt, ap_) in conds.items():
                if ap_ is None and cn != "annot_only":
                    continue
                t0 = time.time()
                resp = generate(a.model, prompt, ap_)
                results.append({"condition": cn, "prompt": prompt,
                                "audio": str(ap_) if ap_ else None,
                                "raw_response": resp, "elapsed_s": round(time.time() - t0, 2)})
            json.dump({"item": {"item_id": stem, "question": qname, "ground_truth": gt,
                                "true_key": key, "annotation": annot, "wrong_annotation": wrong_annot},
                       "results": results,
                       "meta": {"model": a.model, "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}},
                      open(out_path, "w"), indent=2)
            done += 1
            if done % 10 == 0:
                print(f"  {done} items written", flush=True)
    print(f"done: {done} items -> {OUT}")


if __name__ == "__main__":
    main()
