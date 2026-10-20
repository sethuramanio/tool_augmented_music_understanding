"""One-off repair (2026-09-01), generalized from regenerate_motif_stimuli.py:
several phenomena's scaled audio files were never captured in any local
backup (only the v0_t+0 pair survived for motif and structure) -- same
"pushed pod-to-pod, never actually landed in the backup folder" pattern
already documented once for real_recordings. Since all Suite C stimuli are
deterministic fluidsynth renders, regenerate from each phenomenon's
generate_suite_c_<kind>.build_item() and verify field-for-field
determinism against the already-backed-up result JSONs (which recorded
the ORIGINAL render's ground_truth/tool_report fields) before trusting
the regenerated audio for any new eval.

  python scripts/regenerate_stimuli.py --kind motif
  python scripts/regenerate_stimuli.py --kind structure
"""
import argparse
import glob
import importlib
import json
import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
EXP_ROOT = SCRIPTS_DIR.parent
sys.path.insert(0, str(SCRIPTS_DIR))

RESULTS = EXP_ROOT / "results" / "suite_c"
ABBR = {"modulation": "mod", "cadence": "cad", "motif": "motif",
        "scale": "scale", "style": "style", "structure": "struct"}
FIELD_KEYS = {
    "default": ("ground_truth_a", "ground_truth_b", "tool_report_a", "tool_report_b"),
    "style": ("acceptable_a", "acceptable_b", "tool_report_a", "tool_report_b"),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", required=True, choices=list(ABBR.keys()))
    args = ap.parse_args()

    mod = importlib.import_module(f"generate_suite_c_{args.kind}")
    build_item = mod.build_item
    abbr = ABBR[args.kind]
    fields = FIELD_KEYS.get(args.kind, FIELD_KEYS["default"])

    files = sorted(glob.glob(str(RESULTS / f"{args.kind}_{abbr}_scaled_*_base_model.json")))
    print(f"{len(files)} {args.kind} result files")

    mismatches = []
    for f in files:
        stored_item = json.load(open(f))["item"]
        item_id, transpose, variant = stored_item["item_id"], stored_item["transpose"], stored_item["variant"]
        fresh_item = build_item(item_id=item_id, transpose=transpose, variant=variant)
        for key in fields:
            if key not in stored_item:
                continue
            if fresh_item[key] != stored_item[key]:
                mismatches.append((item_id, key, stored_item[key], fresh_item[key]))

    print(f"regenerated {len(files)} items")
    if mismatches:
        print(f"MISMATCHES: {len(mismatches)}")
        for item_id, key, old, new in mismatches[:10]:
            print(f"  {item_id} {key}: stored={old!r} fresh={new!r}")
        sys.exit(1)
    else:
        print("PASS: every regenerated item's fields exactly match the originally-recorded "
              "values -- rendering is deterministic, regenerated audio is trustworthy.")


if __name__ == "__main__":
    main()
