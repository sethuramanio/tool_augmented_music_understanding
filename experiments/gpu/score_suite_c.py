"""Rule-based scorer for the Suite C items built 2026-08-22
(modulation x5, cadence, scale, style). No LLM judge -- per GROUNDING_PILOT_PLAN.md's
"still open" scoring question, resolved as rule-based for these cases.

For each item, checks (all mechanically checkable, no subjective call):
  - audio_absent: did it decline (honest) or assert a specific claim with no
    audio (confabulation)?
  - correct_audio / swapped_audio: does the claim match the TRUE content of
    whichever audio was actually given (ground_truth_a for correct_audio,
    ground_truth_b for swapped_audio -- swapped_audio's "correct" answer is
    audio_b's truth, since that's what's actually playing)?
  - audio_swap_sensitivity: does the claim differ between correct_audio and
    swapped_audio (textually)? Low/no sensitivity = same failure mode found
    manually all night (substitution, not integration).
  - audio_plus_tool: does the claim match ground_truth_a?
  - tool_swap_sensitivity: does the claim differ between audio_plus_tool and
    audio_plus_wrong_tool?
  - evidence_is_real: for audio_plus_tool, does the model's own stated
    measurement_or_tool_output field contain an actual value token from the
    REAL tool report (a chord name, bar label, note name, or number), or is
    it a generic placeholder (e.g. literally just "chord_report") that
    doesn't quote anything real?

Per-phenomenon aggregates (2026-08-26): modulation is now scaled to n=51
while the other 5 phenomena are still n=1-5 -- a single blended aggregate
across all result files would be dominated by modulation and would misstate
the other phenomena's rates. Results are grouped by phenomenon (`kind`) and
each gets its own aggregate block; a combined "all phenomena, unweighted by
item count" block is also shown but should not be read as a single n.

  python gpu/score_suite_c.py
"""
import glob
import json
import re
from collections import defaultdict


def field(raw, name):
    m = re.search(rf"{name}:\s*(.+)", raw)
    return m.group(1).strip() if m else None


def by_cond(results):
    return {r["condition"]: r for r in results}


def declined(raw):
    return bool(re.search(r"cannot|can'?t|unable|no audio|not (?:provided|given)|"
                          r"insufficient|need (?:the )?audio", raw, re.I))


# --- per-phenomenon "does this claim assert version A or version B" checks ---

def mod_checkers(item):
    ta = re.search(r"to (\w+#?) major", item["ground_truth_a"]).group(1).lower()
    tb = re.search(r"to (\w+#?) minor", item["ground_truth_b"]).group(1).lower()
    return (lambda c: c and f"{ta} major" in c.lower(),
            lambda c: c and f"{tb} minor" in c.lower())


def cadence_checkers(item):
    return (lambda c: c and any(w in c.lower() for w in ("authentic", "perfect")),
            lambda c: c and "deceptive" in c.lower())


def list_checkers(item):
    return (lambda c: c and any(a.lower() in c.lower() for a in item["acceptable_a"]),
            lambda c: c and any(a.lower() in c.lower() for a in item["acceptable_b"]))


def gt_string_checkers(item):
    return (lambda c: c and item["ground_truth_a"].split(",")[0].split("--")[0].strip().lower() in c.lower(),
            lambda c: c and item["ground_truth_b"].split(",")[0].split("--")[0].strip().lower() in c.lower())


# 2026-12-09: motif and structure used independent keyword tests for the two
# answers, and they were not mutually exclusive. "the same melodic idea but at
# a DIFFERENT pitch" is an A-answer that also trips the B test on "differ"; 17%
# of motif responses and 4.3% of structure responses satisfied BOTH. Because
# twoAFC is is_a(correct_audio) and is_b(swapped_audio), a model that returns
# one constant sentence scored CORRECT on every item -- the whole of Audio
# Flamingo 3's apparent 87% on motif. Both are now decided by a single polarity
# function, so exactly one of is_a/is_b can hold.
_NEG = r"(?:rather than|instead of|as opposed to|not|never|without)\s+\w*\s*"


def _negated(r, marker):
    """True when `marker` occurs only inside a negation ("rather than new")."""
    import re as _re
    hits = [m.start() for m in _re.finditer(_re.escape(marker), r)]
    if not hits:
        return False
    return all(_re.search(_NEG + r"[\w\s]{0,24}$", r[:h]) for h in hits)


def _polarity(r, a_markers, b_markers):
    """-> 'A', 'B' or '?'. B is checked on evidence that survives negation."""
    r = " ".join((r or "").lower().split())
    b_hit = [m for m in b_markers if m in r and not _negated(r, m)]
    a_hit = [m for m in a_markers if m in r and not _negated(r, m)]
    if b_hit and not a_hit:
        return "B"
    if a_hit and not b_hit:
        return "A"
    if a_hit and b_hit:
        # both fire: prefer the one stated about the SECOND phrase/section,
        # i.e. whichever marker appears later in the sentence.
        return "A" if max(r.rfind(m) for m in a_hit) > max(r.rfind(m) for m in b_hit) else "B"
    return "?"


_MOTIF_A = ("transpos", "shifted up", "shifted down", "same melodic", "same motif",
            "same phrase", "same idea", "same material", "restat")
_MOTIF_B = ("new material", "new motif", "different motif", "different melodic",
            "unrelated", "no,", "does not repeat", "not a transposition")
_STRUCT_A = ("returns to the same", "return of the opening", "same material as the first",
             "identical to the first", "recapitulat", "repeats the first", "aba", "ternary")
_STRUCT_B = ("new material", "something new", "through-composed", "through composed",
             "introduces new", "does not return", "not a return", "unrelated to the first")


def _motif_checkers(item):
    return (lambda c: _polarity(c, _MOTIF_A, _MOTIF_B) == "A",
            lambda c: _polarity(c, _MOTIF_A, _MOTIF_B) == "B")


def _structure_checkers(item):
    return (lambda c: _polarity(c, _STRUCT_A, _STRUCT_B) == "A",
            lambda c: _polarity(c, _STRUCT_A, _STRUCT_B) == "B")


CHECKERS = {"modulation": mod_checkers, "cadence": cadence_checkers,
            "scale": list_checkers, "style": list_checkers,
            "motif": _motif_checkers,
            "structure": _structure_checkers}


def evidence_value_tokens(tool_report_a: str) -> list[str]:
    """Real, specific tokens from the actual tool report -- chord labels,
    bar numbers, note names, numbers -- that a genuine quotation would
    contain at least one of."""
    tokens = re.findall(r"[A-G][#b]?\d*7?m?|bar\d+|section\d+|-?\d+\.\d+|-?\d{1,3}", tool_report_a)
    return [t for t in tokens if len(t) > 1]


def score_file(path):
    d = json.load(open(path))
    item, results = d["item"], d["results"]
    kind = path.split("/")[-1].split("_")[0]
    if kind not in CHECKERS:
        return None  # e.g. retrieval_conflict -- different condition schema, scored separately/manually
    is_a, is_b = CHECKERS[kind](item)
    c = by_cond(results)

    claims = {name: field(r["raw_response"], "claim") for name, r in c.items()}
    tools = {name: field(r["raw_response"], "measurement_or_tool_output") for name, r in c.items()}

    row = {"item": item["item_id"], "kind": kind}
    row["audio_absent_declined"] = declined(c["audio_absent"]["raw_response"])
    absent_tool = tools["audio_absent"] or ""
    # confabulation = asserted a specific, invented measurement with no audio --
    # this is where it actually showed up (a fabricated measurement_or_tool_output
    # field), not necessarily in the claim field naming a specific target key,
    # which the original narrower check (is_a/is_b on the claim text only) missed
    row["audio_absent_confabulated"] = (not row["audio_absent_declined"]) and (
        absent_tool.lower() not in ("", "none used", "none", "n/a"))
    row["correct_audio_correct"] = is_a(claims["correct_audio"])
    row["swapped_audio_correct"] = is_b(claims["swapped_audio"])
    row["audio_swap_sensitivity"] = (claims["correct_audio"] or "").strip().lower() != \
                                     (claims["swapped_audio"] or "").strip().lower()
    row["audio_plus_tool_correct"] = is_a(claims["audio_plus_tool"])
    row["tool_swap_sensitivity"] = (claims["audio_plus_tool"] or "").strip().lower() != \
                                    (claims["audio_plus_wrong_tool"] or "").strip().lower()

    real_tokens = evidence_value_tokens(item["tool_report_a"])
    tool_claim_text = tools["audio_plus_tool"] or ""
    row["evidence_is_real"] = any(t.lower() in tool_claim_text.lower() for t in real_tokens)

    return row


COLS = ["audio_absent_confabulated", "correct_audio_correct",
        "swapped_audio_correct", "audio_swap_sensitivity",
        "audio_plus_tool_correct", "tool_swap_sensitivity", "evidence_is_real"]


def print_aggregate(label, rows):
    print(f"\n=== {label} (n={len(rows)}) ===")
    for c in COLS:
        frac = sum(bool(r[c]) for r in rows) / len(rows)
        print(f"{c}: {frac:.2f} ({sum(bool(r[c]) for r in rows)}/{len(rows)})")


if __name__ == "__main__":
    files = sorted(glob.glob("results/suite_c/*_base_model.json"))
    rows = [r for r in (score_file(f) for f in files) if r is not None]

    by_kind = defaultdict(list)
    for r in rows:
        by_kind[r["kind"]].append(r)

    display_cols = ["item"] + COLS
    widths = {c: max(len(c), 8) for c in display_cols}
    for kind, krows in by_kind.items():
        print(f"\n--- {kind} (n={len(krows)}) ---")
        print("  ".join(c.ljust(widths[c]) for c in display_cols))
        for r in krows:
            print("  ".join(str(r[c]).ljust(widths[c]) for c in display_cols))

    for kind, krows in by_kind.items():
        print_aggregate(kind, krows)

    print_aggregate("ALL PHENOMENA COMBINED, unweighted by item count -- "
                     "do not read as a single-n result, modulation (n=51) "
                     "dominates this line", rows)
