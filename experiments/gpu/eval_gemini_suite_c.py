"""Second model on the full Suite C battery (2026-09-01 way-forward item 1):
Gemini 2.5 Pro via API, no pod needed. Turns every "n=1 model" finding into
an n=2 result, which is the single highest-leverage thing separating a
submittable paper from "Qwen2.5-Omni-7B does this, who knows about anyone
else."

Does NOT re-derive condition/prompt logic. Reads the *existing*
Qwen (`*_base_model.json`) result files, which already contain the exact
prompt text and audio path used for every condition of every item, and
replays the identical prompt + audio through Gemini. This guarantees an
apples-to-apples comparison against the Qwen numbers already in
GROUNDING_PILOT_PLAN.md, and lets the existing scorers
(score_suite_c.py, score_retrieval_conflict.py) run unmodified against the
new output files.

Resumable: skips any item/condition already answered in the output file.

Usage:
  export GOOGLE_API_KEY=...
  python gpu/eval_gemini_suite_c.py                  # everything
  python gpu/eval_gemini_suite_c.py --kind cadence    # one phenomenon
  python gpu/eval_gemini_suite_c.py --limit 5         # smoke test
"""
import argparse
import glob
import json
import os
import queue
import sys
import threading
import time
from pathlib import Path

GPU_DIR = Path(__file__).resolve().parent
EXP_ROOT = GPU_DIR.parent
SRC_RESULTS = EXP_ROOT / "results" / "suite_c"
OUT_DIR = EXP_ROOT / "results" / "suite_c_gemini"
# 2026-09-02: gemini-2.5-pro is no longer available to new API keys (404 ->
# "use gemini-3.1-pro-preview"). 3.1-pro-preview is the current frontier Pro
# and accepts audio; report the exact id + access date in the paper.
# Override with --model (e.g. gemini-2.5-flash for a cheap tier-2 point).
MODEL = "gemini-3.1-pro-preview"
MODEL_TAG = MODEL.replace("gemini-", "gemini").replace(".", "").replace("-", "")  # e.g. gemini25pro -- keeps output filenames honest about which model actually ran


def _load_dotenv(path: Path) -> None:
    """Minimal .env loader (no dependency). experiments/.env is gitignored and
    holds GOOGLE_API_KEY. Does not overwrite an already-set env var."""
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, _, v = line.partition("=")
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


_load_dotenv(EXP_ROOT / ".env")

# 2026-09-01: the SDK's own http_options timeout was set (60_000ms) but two
# separate runs still hung indefinitely with zero progress for 5-10+ minutes
# before the process died -- the client-side timeout is not reliably
# enforced by this SDK version. Belt-and-suspenders fix below: run each call
# on a fresh daemon thread and enforce a HARD wall-clock timeout ourselves
# via queue.get(timeout=...), which Python guarantees regardless of what the
# SDK does internally. Deliberately NOT a shared/reused thread pool -- a
# pool with reused workers would let one permanently-stuck call block every
# call queued after it; a fresh daemon thread per attempt means an abandoned
# hang just leaks one idle thread (harmless, dies with the process) instead
# of stalling all remaining work the way both real runs actually stalled.
HARD_TIMEOUT_S = 90

# The stored audio paths were written from the pod's absolute path; remap to
# this machine's copy of the same stimuli tree.
POD_PREFIX = "/workspace/music-understanding/experiments/"


def resolve_audio_path(pod_path: str) -> Path:
    assert pod_path.startswith(POD_PREFIX), pod_path
    return EXP_ROOT / pod_path[len(POD_PREFIX):]


# 2026-09-03: the google.genai SDK went pathologically slow -- a trivial
# text call took 91s through client.models.generate_content while the raw
# REST endpoint answered the same call in <1s (curl-verified). The SDK's
# AFC/retry machinery is the culprit. Switched to raw REST via `requests`.
import base64  # noqa: E402
import requests  # noqa: E402

_API = "https://generativelanguage.googleapis.com/v1beta/models"


def call_gemini_portkey(prompt: str, audio_path: Path | None, max_retries=5):
    """Gemini through Portkey's Vertex AI provider (2026-09-23).

    WHY. The Google API key that produced the paper's frontier numbers is
    Rupali's and is not on this machine; the Portkey key we do have exposes
    Gemini only via the org's Vertex AI integration. Portkey speaks the OpenAI
    chat-completions schema, so the model is addressed as
    "@<slug>/<gemini-model>" where <slug> is the integration slug shown in the
    Portkey dashboard (Model Catalog -> Providers). Set:

        PORTKEY_API_KEY=...        PORTKEY_VERTEX_SLUG=<slug>

    Decoding is left at provider defaults, exactly as the direct REST path
    does, so results are comparable with the existing Gemini cells. Audio is
    passed as an OpenAI `input_audio` part; Portkey translates it for Vertex.
    """
    key = os.environ["PORTKEY_API_KEY"]
    slug = os.environ["PORTKEY_VERTEX_SLUG"]
    content = []
    if audio_path is not None:
        fmt = "wav" if audio_path.suffix == ".wav" else "mp3"
        content.append({"type": "input_audio",
                        "input_audio": {"data": base64.b64encode(audio_path.read_bytes()).decode(),
                                        "format": fmt}})
    content.append({"type": "text", "text": prompt})
# 2026-12-08: 1024 was too small for the reasoning-permitted framings.
    # Gemini 2.5/3.6 Flash spend output tokens on an internal thinking pass,
    # so the visible answer was cut mid-sentence (finish_reason=MAX_TOKENS)
    # and the probe scored a truncation as a wrong answer. 4096 returns STOP.
    body = {"model": f"@{slug}/{MODEL}", "max_tokens": 4096,
            "messages": [{"role": "user", "content": content}]}
    for attempt in range(max_retries):
        try:
            r = requests.post("https://api.portkey.ai/v1/chat/completions", json=body,
                              headers={"x-portkey-api-key": key,
                                       "Content-Type": "application/json"},
                              timeout=HARD_TIMEOUT_S)
            if r.status_code == 200:
                ch = r.json().get("choices", [])
                return (ch[0]["message"].get("content") or "") if ch else ""
            if r.status_code in (429, 500, 502, 503):
                raise RuntimeError(f"{r.status_code}: {r.text[:200]}")
            raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
        except Exception as e:
            wait = min(60, 2 ** attempt * 5)
            print(f"    retry {attempt+1}/{max_retries}: {e} (sleep {wait}s)", flush=True)
            time.sleep(wait)
    raise RuntimeError(f"portkey gemini call failed after {max_retries} retries")


def call_gemini(client, types, prompt: str, audio_path: Path | None, max_retries=5):
    """Raw REST generateContent. `client`/`types` kept in the signature for
    call-site compatibility but unused. Falls through to Portkey/Vertex when
    no Google key is present but a Portkey slug is."""
    if not (os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")) \
            and os.environ.get("PORTKEY_VERTEX_SLUG"):
        return call_gemini_portkey(prompt, audio_path, max_retries)
    parts = []
    if audio_path is not None:
        data = audio_path.read_bytes()
        mime = "audio/wav" if audio_path.suffix == ".wav" else "audio/ogg"
        parts.append({"inline_data": {"mime_type": mime,
                                      "data": base64.b64encode(data).decode()}})
    parts.append({"text": prompt})
    body = {"contents": [{"parts": parts}]}
    key = os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
    url = f"{_API}/{MODEL}:generateContent?key={key}"
    for attempt in range(max_retries):
        try:
            r = requests.post(url, json=body, timeout=HARD_TIMEOUT_S)
            if r.status_code == 200:
                cands = r.json().get("candidates", [])
                if not cands:
                    return ""  # safety block / empty -- record as empty, not a crash
                return "".join(p.get("text", "")
                               for p in cands[0].get("content", {}).get("parts", []))
            if r.status_code in (429, 500, 503):
                raise RuntimeError(f"{r.status_code}: {r.text[:200]}")
            raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
        except Exception as e:
            wait = min(60, 2 ** attempt * 5)
            print(f"    retry {attempt+1}/{max_retries}: {e} (sleep {wait}s)", flush=True)
            time.sleep(wait)
    raise RuntimeError(f"gemini call failed after {max_retries} retries")


def process_file(client, types, src_path: Path, limit_conditions=None):
    d = json.load(open(src_path))
    out_path = OUT_DIR / src_path.name.replace("_base_model.json", f"_{MODEL_TAG}.json")
    if out_path.exists():
        existing = json.load(open(out_path))
    else:
        existing = {"item": d["item"], "results": []}
    done_conditions = {r["condition"] for r in existing["results"]}

    for r in d["results"]:
        cond = r["condition"]
        if cond in done_conditions:
            continue
        if limit_conditions and cond not in limit_conditions:
            continue
        audio_path = resolve_audio_path(r["audio"]) if r["audio"] else None
        t0 = time.time()
        prompt = r["prompt"]
        if globals().get("NO_SCHEMA"):
            prompt = prompt.split("Respond in exactly this format")[0].strip()
        raw_response = call_gemini(client, types, prompt, audio_path)
        elapsed = time.time() - t0
        existing["results"].append({
            "condition": cond,
            "prompt": prompt if globals().get("NO_SCHEMA") else r["prompt"],
            "audio": r["audio"],
            "raw_response": raw_response,
            "elapsed_s": round(elapsed, 2),
        })
        done_conditions.add(cond)
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        existing["meta"] = {"model_id": MODEL, "tag": MODEL_TAG,
                             "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        with open(out_path, "w") as f:
            json.dump(existing, f, indent=2)
        print(f"  [{src_path.stem}] {cond} ({elapsed:.1f}s)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", default=None,
                     help="only this phenomenon prefix, e.g. cadence, modulation, retrieval_conflict")
    global MODEL, MODEL_TAG
    ap.add_argument("--limit", type=int, default=None, help="only process the first N files (smoke test)")
    ap.add_argument("--model", default=None, help=f"Gemini model id (default {MODEL})")
    ap.add_argument("--no-schema", action="store_true", help="strip the evidence-schema instruction from each prompt; tag output _schemafree")
    args = ap.parse_args()

    if args.model:
        MODEL = args.model
        MODEL_TAG = MODEL.replace("gemini-", "gemini").replace(".", "").replace("-", "")
    global NO_SCHEMA
    NO_SCHEMA = args.no_schema
    if NO_SCHEMA:
        MODEL_TAG = MODEL_TAG + "_schemafree"

    api_key = (os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
               or os.environ.get("PORTKEY_VERTEX_SLUG"))  # Portkey/Vertex fallback, see call_gemini
    if not api_key:
        print("ERROR: set GOOGLE_API_KEY / GEMINI_API_KEY, or PORTKEY_API_KEY + PORTKEY_VERTEX_SLUG",
              file=sys.stderr)
        sys.exit(1)

    client = types = None  # raw REST now; SDK not used (it went 90x slow 2026-09-03)

    files = sorted(glob.glob(str(SRC_RESULTS / "*_base_model.json")))
    # exclude the single anecdotal *_001 items -- their audio was never
    # captured in any backup (same gap documented for motif/structure/
    # real_recordings); only the scaled n=40-70 battery matters here.
    files = [f for f in files if "_001_" not in Path(f).name]
    if args.kind:
        files = [f for f in files if Path(f).name.startswith(args.kind)]
    if args.limit:
        files = files[:args.limit]

    print(f"processing {len(files)} files -> {OUT_DIR}", flush=True)
    for i, f in enumerate(files):
        print(f"[{i+1}/{len(files)}] {Path(f).name}", flush=True)
        try:
            process_file(client, types, Path(f))
        except Exception as e:
            print(f"  FAILED: {e}", flush=True)


if __name__ == "__main__":
    main()
