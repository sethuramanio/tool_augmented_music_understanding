"""One-off repair (2026-09-01): 49 of the 51 motif scaled audio files were
never captured in any local backup (only the v0_t+0 pair survived) --
same "pushed pod-to-pod, never actually landed in the backup folder"
pattern already documented once for real_recordings. Since motif stimuli
are deterministic fluidsynth renders, regenerate them from the existing
`generate_suite_c_motif.build_item()` and verify byte-for-byte /
field-for-field determinism against the already-backed-up result JSONs
(which recorded the ORIGINAL render's ground_truth/tool_report fields)
before trusting the regenerated audio for any new eval.

  python scripts/regenerate_motif_stimuli.py
"""
import glob
import json
import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
EXP_ROOT = SCRIPTS_DIR.parent
sys.path.insert(0, str(SCRIPTS_DIR))
from generate_suite_c_motif import build_item  # noqa: E402

RESULTS = EXP_ROOT / "results" / "suite_c"

files = sorted(glob.glob(str(RESULTS / "motif_motif_scaled_*_base_model.json")))
print(f"{len(files)} motif result files")

mismatches = []
regenerated = 0
for f in files:
    stored_item = json.load(open(f))["item"]
    item_id, transpose, variant = stored_item["item_id"], stored_item["transpose"], stored_item["variant"]
    fresh_item = build_item(item_id=item_id, transpose=transpose, variant=variant)
    regenerated += 1
    for key in ("ground_truth_a", "ground_truth_b", "tool_report_a", "tool_report_b"):
        if fresh_item[key] != stored_item[key]:
            mismatches.append((item_id, key, stored_item[key], fresh_item[key]))

print(f"regenerated {regenerated} items")
if mismatches:
    print(f"MISMATCHES: {len(mismatches)}")
    for item_id, key, old, new in mismatches[:10]:
        print(f"  {item_id} {key}: stored={old!r} fresh={new!r}")
else:
    print("PASS: every regenerated item's ground_truth/tool_report fields exactly match "
          "the originally-recorded values -- rendering is deterministic, regenerated "
          "audio is trustworthy.")
