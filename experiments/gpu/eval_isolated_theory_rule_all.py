"""Way-forward item 3 (2026-09-01): extend the isolated-theory-rule check
(previously only scale/mode, 5/5, gpu/eval_isolated_theory_rule.py) to the
other 5 Suite C phenomena. This is what turns Finding A ("reasoning is the
broken link, not perception or recall") from a single scale/mode anecdote
into a headline: "the rule is known in isolation N/N times, and misapplied
in the compound task M/M times, across K phenomena."

Same design per phenomenon: 5 framings of the exact rule that phenomenon's
ground_truth_a/b turns on, text-only, no audio, no tool report, no compound
task -- so a wrong answer here means a genuine knowledge gap, and a right
answer here (combined with the existing compound-task failure) means a
genuine reasoning/composition failure, not a knowledge gap.

  1. Direct application, same framing as the original compound item (v0/t+0).
  2. Multiple choice.
  3. Reverse direction (defining difference / definition, not the label).
  4. General knowledge framing (no specific instance given).
  5. Direct application on a different instance (rules out item-specific
     memorization of the exact v0/t+0 case).

  python gpu/eval_isolated_theory_rule_all.py
"""
import json
import sys
from pathlib import Path

import torch

GPU_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(GPU_DIR)); sys.path.insert(0, str(GPU_DIR.parent))
from musicprobe.config import RESULTS_ROOT  # noqa: E402
from train_track_d import load_qwen_omni_for_training  # noqa: E402

QUESTIONS = {
    "modulation": [
        ("direct_application",
         "A progression is in the key of C major. At the end, a D7 chord "
         "(the V7 of G) resolves to a G major chord. What has happened "
         "harmonically, and what new key has been established? Answer in "
         "one or two sentences."),
        ("multiple_choice",
         "In the key of C major, a D7 chord resolving to G major is best "
         "described as:\nA) a V7/V (secondary dominant) modulating to the "
         "dominant key\nB) a deceptive cadence\nC) a plagal cadence\n"
         "D) no modulation, D7 is diatonic to C major\n"
         "Answer with just the letter and a one-sentence justification."),
        ("reverse_direction",
         "What chord, and what its function, would you expect to see "
         "immediately before a modulation from C major to its relative "
         "minor (A minor), and why does that chord specifically signal a "
         "move to A minor rather than to G major? Answer in one or two "
         "sentences."),
        ("general_knowledge",
         "In music theory, what is a 'secondary dominant' and how is it "
         "used to modulate to a new key? Answer in two to three sentences."),
        ("direct_application_alt",
         "A progression is in the key of C major. At the end, an E7 chord "
         "resolves to an A minor chord. What has happened harmonically, "
         "and what new key has been established? Answer in one or two "
         "sentences."),
    ],
    "cadence": [
        ("direct_application",
         "A chord progression's final two chords are a G7 chord followed "
         "by an A minor chord (in the key of C major). What kind of "
         "cadence is this called? Answer in one word or short phrase, "
         "then briefly explain why."),
        ("multiple_choice",
         "In the key of C major, a G7 chord resolving to A minor (instead "
         "of to C major) is:\nA) an authentic (perfect) cadence\n"
         "B) a deceptive cadence\nC) a half cadence\nD) a plagal cadence\n"
         "Answer with just the letter and the cadence name."),
        ("reverse_direction",
         "What is the single defining difference between an authentic "
         "(perfect) cadence and a deceptive cadence, in terms of which "
         "chord the dominant resolves to? Answer in one sentence."),
        ("general_knowledge",
         "In music theory, what does it mean when a dominant (V) chord "
         "resolves to the submediant (vi) instead of the tonic (I)? "
         "Answer in one sentence."),
        ("direct_application_alt",
         "A chord progression's final two chords are a C#7 chord followed "
         "by a D# minor chord (in the key of F# major). What kind of "
         "cadence is this called? Answer in one word or short phrase, "
         "then briefly explain why."),
    ],
    "structure": [
        ("direct_application",
         "A piece has three sections. Section 3 is musically identical to "
         "Section 1 (they match at similarity 1.0), while Section 2 is "
         "clearly different from both (similarity ~0.1). What formal term "
         "describes this structure, and does Section 3 count as a "
         "'return' to the opening material? Answer in one or two "
         "sentences."),
        ("multiple_choice",
         "A piece with sections A-B-A (the third section is identical to "
         "the first) is in what form?\nA) ternary (ABA) form, ends with a "
         "return\nB) through-composed, ends with new material\n"
         "C) strophic form\nD) rondo form\n"
         "Answer with just the letter and a one-sentence justification."),
        ("reverse_direction",
         "What distinguishes 'ternary/ABA form' from 'through-composed' "
         "form, specifically regarding the piece's final section? Answer "
         "in one sentence."),
        ("general_knowledge",
         "In music theory, what does it mean for a piece's closing "
         "section to 'return' to earlier material, versus being "
         "'through-composed'? Answer in one to two sentences."),
        ("direct_application_alt",
         "A piece has three sections. Section 3 is clearly different from "
         "Section 1 (similarity ~0.05), while Section 1 and Section 2 are "
         "moderately similar (~0.7). Does Section 3 count as a 'return' "
         "to the opening material, or is this through-composed? Answer in "
         "one or two sentences."),
    ],
    "style": [
        ("direct_application",
         "A 12-bar chord progression uses these chords: bars 1-4 are C7, "
         "bars 5-6 are F7, bars 7-8 are C7, bar 9 is G, bar 10 is F7, bars "
         "11-12 are C7 -- all dominant-seventh chords over a 12-bar cycle. "
         "What style/genre does this progression signature indicate? "
         "Answer in one word or short phrase, then briefly explain why."),
        ("multiple_choice",
         "A 12-bar progression built entirely from dominant-seventh (7th) "
         "chords in a I7-IV7-I7-V7-IV7-I7 pattern is the harmonic "
         "signature of:\nA) 12-bar blues\nB) generic pop/folk progression\n"
         "C) classical cadential progression\nD) jazz ii-V-I turnaround\n"
         "Answer with just the letter."),
        ("reverse_direction",
         "What is the single harmonic feature that distinguishes a 12-bar "
         "blues progression from a generic pop/folk progression using the "
         "same I-IV-V chord functions? Answer in one sentence."),
        ("general_knowledge",
         "In music theory, why do dominant-seventh (7th) chords, rather "
         "than plain major triads, signal a blues idiom? Answer in one to "
         "two sentences."),
        ("direct_application_alt",
         "A 12-bar chord progression uses the same bars 1-12 pattern "
         "(I-IV-I-V-IV-I) but every chord is a plain major triad, not a "
         "dominant seventh. What style/genre does this indicate, as "
         "opposed to blues? Answer in one word or short phrase, then "
         "briefly explain why."),
    ],
    "motif": [
        ("direct_application",
         "A melodic phrase has the interval pattern +4, +3, -3 semitones "
         "between its notes. A second phrase, starting on a different "
         "note, has the exact same interval pattern: +4, +3, -3 "
         "semitones. Is the second phrase the same motif, just "
         "transposed, or a different musical idea? Answer in one "
         "sentence, then briefly explain why."),
        ("multiple_choice",
         "Two melodic phrases share the exact same sequence of intervals "
         "between notes, but start on different pitches. This is called:\n"
         "A) transposition -- the same motif at a different pitch level\n"
         "B) a different, unrelated motif\n"
         "C) inversion\nD) augmentation\n"
         "Answer with just the letter."),
        ("reverse_direction",
         "What has to be true about two melodic phrases' interval "
         "patterns for them to count as 'the same motif, transposed' "
         "rather than 'a different motif'? Answer in one sentence."),
        ("general_knowledge",
         "In music theory, why does transposing a motif (shifting every "
         "note by the same amount) preserve its identity as 'the same "
         "motif', while changing even one interval does not? Answer in "
         "one to two sentences."),
        ("direct_application_alt",
         "A melodic phrase has the interval pattern +4, +3, -3 "
         "semitones. A second phrase, starting on a different note, has "
         "the pattern +4, +2, -2 semitones -- one interval is different. "
         "Is the second phrase the same motif, transposed, or a "
         "different musical idea? Answer in one sentence, then briefly "
         "explain why."),
    ],
}


def generate(processor, model, prompt, max_new_tokens=150):
    conversation = [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
    inputs = processor.apply_chat_template(conversation, add_generation_prompt=True,
                                           tokenize=True, return_dict=True,
                                           return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                             return_audio=False)
    if isinstance(out, tuple):
        out = out[0]
    out = out[:, inputs["input_ids"].shape[1]:]
    return processor.batch_decode(out, skip_special_tokens=True)[0]


def run():
    model, processor, _ = load_qwen_omni_for_training()
    model.eval()

    out_path = RESULTS_ROOT / "isolated_theory_rule_all.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    results = json.load(open(out_path)) if out_path.exists() else {}

    for phenomenon, questions in QUESTIONS.items():
        results.setdefault(phenomenon, {})
        for name, question in questions:
            if name in results[phenomenon]:
                continue
            print(f"=== {phenomenon}/{name} ===")
            response = generate(processor, model, question)
            print(response)
            print()
            results[phenomenon][name] = {"question": question, "response": response}
            with open(out_path, "w") as f:
                json.dump(results, f, indent=2)

    print(f"wrote {out_path}")


if __name__ == "__main__":
    run()
