"""Does the knowledge exist, or merely fail to come out cold? (2026-09-19)

THE DISAGREEMENT THIS SETTLES. Two probes of the same fact disagree:

  * results/isolated_theory_rule_all.json (Rupali) asks rich, contextualised
    questions and the model looks competent -- but `direct_application` states
    "a D7 chord (the V7 of G)" inside the prompt, i.e. it hands over the very
    fact being tested, and `multiple_choice` supplies the answer among four
    options. Its one uncued item, `reverse_direction`, the model gets WRONG.
  * gpu/knowledge_probe.py (ours) asks the same fact tersely, answer-only, and
    scores 17-19% on two of three models.

Both can be true. "The model does not know X" and "the model cannot produce X
without a cue" are different claims with different consequences, and neither
probe separates them, because framing and question were varied together.

THIS CONTROL. One fact -- the secondary-dominant relation, the pivotal sub-skill
for ladder depth two -- asked four ways on the SAME items:

  cold   bare question, answer only                (our current form)
  mcq    identical question, four options          (her framing)
  cued   the general rule stated, then the question
  cot    bare question, but reasoning permitted

Read it as:
  all four low          -> the knowledge is genuinely absent; ladder depths two
                           and three are confounded and must be reported as such.
  cold low, others high -> the knowledge is present but not retrievable cold.
                           The ladder prompts ARE cold, so the depth collapse
                           stays a retrieval/application failure rather than a
                           knowledge gap -- a stronger and more interesting claim.
  cot high, mcq low     -> it is inference-time compute, not recognition.

  python gpu/knowledge_framing_probe.py --model qwen

Writes results/mechanism/knowledge_framing_<tag>.csv
"""
import argparse
import csv
import glob
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

GPU = Path(__file__).resolve().parent
EXP = GPU.parent
sys.path.insert(0, str(GPU))
sys.path.insert(0, str(EXP))
from musicprobe.config import RESULTS_ROOT  # noqa: E402
from eval_format_sweep import load_gen  # noqa: E402
from knowledge_probe import notes_in, enharm  # noqa: E402

PHENOM = "modulation_depth"
_LETTERS = ["C", "D", "E", "F", "G", "A", "B"]


def distractors(correct, rng):
    """Three wrong options that are plausible confusions, not random notes:
    a fifth the WRONG way (the model's observed error), a step away, and the
    pivot's own root -- so MCQ cannot be solved by eliminating nonsense."""
    li = _LETTERS.index(correct[0])
    opts = [_LETTERS[(li + 1) % 7], _LETTERS[(li + 4) % 7], _LETTERS[(li + 3) % 7]]
    opts = [o for o in opts if not (enharm(o) & enharm(correct))][:3]
    while len(opts) < 3:
        c = _LETTERS[rng.randrange(7)]
        if not (enharm(c) & enharm(correct)) and c not in opts:
            opts.append(c)
    return opts


def build(item, version, rng):
    tr = item[f"tool_report_{version}"]

    def f(k):
        m = re.search(rf"{k}=([^|]+)", tr)
        return m.group(1).strip() if m else "?"

    pivot = f("pivot_bar9")                      # 'A7'
    target_root = re.match(r"([A-G][#b]?)", f("target_key")).group(1)
    opts = distractors(target_root, rng)
    choices = [target_root] + opts
    rng.shuffle(choices)
    letters = "ABCD"
    mcq = "\n".join(f"{letters[i]}) {c}" for i, c in enumerate(choices))
    correct_letter = letters[choices.index(target_root)]

    return [
        ("cold",
         f"The chord {pivot} is the dominant seventh (V7) of which key? "
         f"Answer with the tonic note of that key only."),
        ("mcq",
         f"The chord {pivot} is the dominant seventh (V7) of which key?\n{mcq}\n"
         f"Answer with just the letter."),
        ("cued",
         f"A dominant seventh chord resolves down a perfect fifth to its tonic. "
         f"Using that rule: the chord {pivot} is the dominant seventh (V7) of "
         f"which key? Answer with the tonic note of that key only."),
        ("cot",
         f"The chord {pivot} is the dominant seventh (V7) of which key? "
         f"Think step by step, then give the tonic note of that key."),
    ], target_root, correct_letter


def score(framing, resp, target_root, correct_letter):
    if not resp:
        return False
    if framing == "mcq":
        m = re.search(r"\b([ABCD])\b", resp)
        return bool(m) and m.group(1) == correct_letter
    if framing == "cot":
        # 2026-12-08: the old rule took the last three notes named anywhere in the
        # response. In a worked derivation the model names many notes in passing
        # ("go down a fifth from A: G, F#, E..."), so the window landed mid-working
        # and the score tracked where the trace happened to stop rather than what
        # the model concluded. Read the FINAL SENTENCE and take its last note; fall
        # back to the last note overall only if that sentence names none.
        tail = _normalise_accidentals(_final_sentence(resp))
        ns = notes_in(tail) or notes_in(_normalise_accidentals(resp))
        return bool(ns) and bool(enharm(ns[-1]) & enharm(target_root))
    return any(enharm(n) & enharm(target_root) for n in notes_in(resp))


def _normalise_accidentals(text):
    """Rewrite spelled-out accidentals to symbol form before note parsing.

    Models gloss their answer -- "**F#** (F-sharp)", "Eb (E-flat)". NOTE_RE
    stops at the hyphen, so "F-sharp" parses as a bare "F", and taking the
    last note named then yields F instead of F#. Normalising first keeps the
    gloss from overwriting the answer it is restating."""
    import re as _re
    t = _re.sub(r"\b([A-G])[-\u2010-\u2015\s]?sharp\b", r"\1#", text or "", flags=_re.I)
    t = _re.sub(r"\b([A-G])[-\u2010-\u2015\s]?flat\b", r"\1b", t, flags=_re.I)
    return t


def _final_sentence(text):
    """Last sentence of a worked answer: the conclusion, not the working."""
    t = " ".join((text or "").split())
    if not t:
        return ""
    parts = [x for x in re.split(r"(?<=[.!?])\s+|\n+", t) if x.strip()]
    return parts[-1] if parts else t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--seed", type=int, default=20260919)
    a = ap.parse_args()
    rng = random.Random(a.seed)

    files = sorted(glob.glob(str(RESULTS_ROOT / "suite_gen" / f"{PHENOM}_*.json")))
    items = [json.load(open(f))["item"] for f in files]
    if a.limit:
        items = items[:a.limit]
    tag = {"qwen": "base_model"}.get(a.model, a.model)
    print(f"{len(items)} items x 4 framings x 2 versions, model={a.model}", flush=True)

    # cot needs headroom: the reasoning preamble alone exceeds the 200-token
    # default on Qwen, so a truncated answer scores as wrong. Everything else
    # keeps the default the rest of the battery uses.
    gen = load_gen(a.model)
    gen_long = load_gen(a.model, max_new_tokens=600) if a.model == "qwen" else gen
    rows = []
    for it in items:
        for version in ("a", "b"):
            qs, target_root, correct_letter = build(it, version, rng)
            for framing, q in qs:
                resp = (gen_long if framing == "cot" else gen)(q, None)
                ok = score(framing, resp, target_root, correct_letter)
                rows.append({"item_id": it["item_id"], "version": version,
                             "framing": framing, "expected": target_root,
                             "correct_letter": correct_letter, "question": q,
                             # rebuttal fix (2026-12-05): no truncation. The old
                             # [:600] cut off most `cot` responses before their
                             # stated conclusion (confirmed: 68-95% of saved
                             # Gemini cot rows hit exactly 600 chars), making
                             # offline rescoring of cot impossible even though
                             # `ok` above was correctly computed on the full text.
                             "response": " ".join(resp.split()),
                             "correct": int(ok)})
    out = RESULTS_ROOT / "mechanism" / f"knowledge_framing_{tag}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nwrote {out}")

    agg = defaultdict(list)
    for r in rows:
        agg[r["framing"]].append(r["correct"])
    print(f"\nSAME FACT, FOUR FRAMINGS -- {tag}")
    for k in ("cold", "mcq", "cued", "cot"):
        v = agg.get(k)
        if v:
            print(f"  {k:6s} {100*sum(v)/len(v):5.1f}%   (n={len(v)})")


if __name__ == "__main__":
    main()
