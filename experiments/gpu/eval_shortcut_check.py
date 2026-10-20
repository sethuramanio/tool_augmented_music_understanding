"""B2 -- run the elicit-then-reason fix on the shortcut-broken modulation
items (2026-09-04). See scripts/generate_shortcut_check.py: bar 9 AND bar
10 are both the pivot dominant, tonic doesn't appear until bar 11, so the
elicit step's reported chords can't be parroted into the reasoning step's
answer. If reasoning accuracy holds up here (vs. the +21pp seen on the
normal battery), the fix is real V7->I inference, not a shortcut.

  python gpu/eval_shortcut_check.py
"""
import json
import sys
from pathlib import Path

GPU_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(GPU_DIR)); sys.path.insert(0, str(GPU_DIR.parent))
from musicprobe.config import RESULTS_ROOT  # noqa: E402
from eval_selfconsistency_scaled import (load_backend, run_version, PHENOMENA,  # noqa: E402
                                          mod_elicit_check)

MANIFEST = GPU_DIR.parent / "manifests" / "shortcut_check.json"
OUT = RESULTS_ROOT / "shortcut_check_qwen.json"


def main():
    items = json.loads(MANIFEST.read_text())
    tag = load_backend("qwen")
    spec = PHENOMENA["modulation"]

    out = json.loads(OUT.read_text()) if OUT.exists() else {}
    for item in items:
        iid = item["item_id"]
        if iid in out:
            continue
        results = [run_version(None, None, item, v, spec) for v in ("a", "b")]
        out[iid] = {"item": item, "results": results}
        for r in results:
            print(f"[{iid} v{r['version']}] elicited: {r['elicited_raw'][:100].strip()}")
            print(f"    accuracy: {r['elicited_accuracy']}")
            print(f"    reasoned: {r['reasoned_raw'][:150].strip()}")
        OUT.write_text(json.dumps(out, indent=2))
    print(f"wrote {OUT}  ({len(out)} items)  tag={tag}")


if __name__ == "__main__":
    main()
