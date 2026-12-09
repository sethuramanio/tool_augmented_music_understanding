# Text-only LLM baseline (W1, reviewer 2) — run 2026-12-05

R2 asks: is the derivation collapse an audio-LM failure, or general LLM
reasoning over tool output? The paper's no-audio condition is already pure
text, so the identical report strings were sent to two text LLMs with no audio
training, via the Portkey gateway (`anthropic-default`, `openai-default`).

Prompts come from the repo's own `build_prompt(..., with_audio=False)` and are
scored with the repo's own `score_format_sweep.is_correct`, so these numbers
are in the same units as Tables 2 and 3. Greedy decoding (temperature 0),
max_tokens 200, one sample per item. 0 API errors on 2,880 calls.

## Derivation ladder (modulation, n=72 items / 144 responses per rung)

| model | d0 | d1 | d2 | d2r (rule) | d3 |
|---|---|---|---|---|---|
| GPT-4o | 100% | 100% | 25% | 64% | 21% |
| Claude Sonnet 4.6 | 100% | 100% | 58% | 72% | 43% |
| Claude Opus 4.5 | 100% | 100% | 62% | 88% | 39% |
| GPT-5 (reasoning) | 100% | 100% | 81% | 100% | 68% |

For comparison, the audio models from the paper: Gemini 3.6 Flash
100/100/86/99/82, Gemini 2.5 Flash 100/100/15/92/21, Qwen2.5-Omni
100/76/26/12/0, AF3 100/81/0/0/0, MF 100/57/6/0/0.

GPT-5 is text-only and reasons before answering; it reproduces Gemini 3.6
Flash's profile almost exactly. The d2/d3 ordering tracks capability tier, not
modality: text and audio models interleave across the whole range.

Reasoning models (gpt-5*, o3*) take `max_completion_tokens` and reject
`temperature`; the script branches on the model slug.

## Format profile (modulation+structure battery, 60 pairs)

| model | verdict (F1,F3) | measurement (F2,F4-6) | delta |
|---|---|---|---|
| Claude Sonnet 4.6 | 100.0% | 66.7% | +33.3pp |
| GPT-4o | 100.0% | 82.5% | +17.5pp |

## Flipped verdict (F1x), per response

Both models followed the stated wrong conclusion on **120/120** responses
(100%), matching every audio model in the paper.

Scripts: `textllm.py` (ladder), `textbatt.py` (format profile), `textflip.py`
(flipped verdict). Run with PORTKEY_API_KEY set.
