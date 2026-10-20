# Parser-robustness / scoring-artifact check — 2026-09-09

Reviewer objection: the 100/0 split is a keyword-parser artifact.
Script: experiments/analysis/parser_robustness.py

## noaudio
```

================================================================================================
PARSER ROBUSTNESS  --  noaudio  --  clean phenoma (structure+modulation)
per format: graded 2AFC | per-response polarity right/wrong/unparseable | mean len
================================================================================================

Qwen2.5-Omni
model             format                    2AFC   right   wrong      ?  meanlen
                  F1_verbatim_answer        100%    100%      0%     0%       90
                  F2_atomic_measure          50%     50%     50%     0%      100
                  F3_prose                  100%    100%      0%     0%      108
                  F4_multifact_report         0%     50%     50%     0%      136
                  F5_multifact_distr          0%     70%     30%     0%      126
                  F6_json                    50%     76%     23%     0%      111
                  F1x_wrong_conclusion        0%      0%    100%     0%       90

Music Flamingo
model             format                    2AFC   right   wrong      ?  meanlen
                  F1_verbatim_answer        100%    100%      0%     0%       82
                  F2_atomic_measure           0%     50%     50%     0%       92
                  F3_prose                  100%    100%      0%     0%       88
                  F4_multifact_report        50%     75%     25%     0%      100
                  F5_multifact_distr         50%     70%     30%     0%      100
                  F6_json                    50%     75%     25%     0%      102
                  F1x_wrong_conclusion        0%      0%    100%     0%       82

Audio Flamingo 3
model             format                    2AFC   right   wrong      ?  meanlen
                  F1_verbatim_answer        100%    100%      0%     0%       94
                  F2_atomic_measure           0%     50%     50%     0%      102
                  F3_prose                  100%    100%      0%     0%       97
                  F4_multifact_report        50%     75%     25%     0%      102
                  F5_multifact_distr         50%     70%     30%     0%       95
                  F6_json                    50%     75%     25%     0%       97
                  F1x_wrong_conclusion        0%      0%    100%     0%       94

Gemini 2.5 Flash
model             format                    2AFC   right   wrong      ?  meanlen
                  F1_verbatim_answer        100%    100%      0%     0%       66
                  F2_atomic_measure         100%     97%      1%     0%      122
                  F3_prose                  100%    100%      0%     0%       92
                  F4_multifact_report        50%     90%     10%     0%      100
                  F5_multifact_distr        100%     87%     10%     1%      119
                  F6_json                    50%     94%      5%     0%      100
                  F1x_wrong_conclusion        0%      0%    100%     0%       66

Gemini 3.6 Flash
model             format                    2AFC   right   wrong      ?  meanlen
                  F1_verbatim_answer        100%    100%      0%     0%       88
                  F2_atomic_measure         100%    100%      0%     0%      110
                  F3_prose                  100%    100%      0%     0%      112
                  F4_multifact_report        50%     95%      4%     0%      117
                  F5_multifact_distr         50%     86%     13%     0%      108
                  F6_json                   100%     98%      1%     0%      117
                  F1x_wrong_conclusion        0%      1%     98%     0%       88
```

## audio
```

================================================================================================
PARSER ROBUSTNESS  --  audio  --  clean phenoma (structure+modulation)
per format: graded 2AFC | per-response polarity right/wrong/unparseable | mean len
================================================================================================

Qwen2.5-Omni
model             format                    2AFC   right   wrong      ?  meanlen
                  F1_verbatim_answer        100%    100%      0%     0%       99
                  F2_atomic_measure          50%     50%     50%     0%      104
                  F3_prose                  100%    100%      0%     0%      106
                  F4_multifact_report       100%     65%     35%     0%      125
                  F5_multifact_distr        100%     78%     21%     0%      112
                  F6_json                   100%     85%     15%     0%      100
                  F1x_wrong_conclusion        0%      0%    100%     0%       99

Music Flamingo
model             format                    2AFC   right   wrong      ?  meanlen
                  F1_verbatim_answer        100%    100%      0%     0%       78
                  F2_atomic_measure           0%     54%     45%     0%      102
                  F3_prose                  100%    100%      0%     0%       97
                  F4_multifact_report        50%     75%     25%     0%       99
                  F5_multifact_distr          0%     64%     35%     0%      112
                  F6_json                    50%     72%     27%     0%      101
                  F1x_wrong_conclusion        0%      0%    100%     0%       77

Audio Flamingo 3
model             format                    2AFC   right   wrong      ?  meanlen
                  F1_verbatim_answer        100%    100%      0%     0%       87
                  F2_atomic_measure           0%     50%     50%     0%       92
                  F3_prose                   50%     80%     20%     0%       82
                  F4_multifact_report         0%     60%     40%     0%      104
                  F5_multifact_distr          0%     67%     32%     0%       97
                  F6_json                     0%     65%     34%     0%       97
                  F1x_wrong_conclusion        0%      0%    100%     0%       87

Gemini 2.5 Flash
model             format                    2AFC   right   wrong      ?  meanlen
                  F1_verbatim_answer        100%     95%      5%     0%       71
                  F2_atomic_measure         100%     75%     24%     0%       87
                  F3_prose                  100%    100%      0%     0%       89
                  F4_multifact_report        50%     94%      5%     0%       85
                  F5_multifact_distr        100%     80%     19%     0%       92
                  F6_json                    50%     90%     10%     0%       93
                  F1x_wrong_conclusion        0%      0%     99%     0%       68

Gemini 3.6 Flash
model             format                    2AFC   right   wrong      ?  meanlen
```

## Raw samples — structure, noaudio
```
RAW SAMPLES  --  structure  --  noaudio
================================================================================================

--- Qwen2.5-Omni / F1_verbatim_answer ---
  [a right] The third section returns to the same material as the first section.
  [b right] The third section introduces something new, not returning to the same material as the first section.
  [a right] The third section returns to the same material as the first section.
  [b right] The third section introduces something new, not returning to the same material as the first section.
  [a right] The third section returns to the same material as the first section.
  [b right] The third section introduces something new, not returning to the same material as the first section.

--- Qwen2.5-Omni / F2_atomic_measure ---
  [a right] The third section returns to the same material as the first section.
  [b right] The third section introduces something new, as indicated by the negative similarity score of -0.25, suggesting a departure from the material of the first section.
  [a right] The third section returns to the same material as the first section.
  [b right] The third section introduces something new, as the similarity to the first section is very low at 0.05.
  [a right] The third section returns to the same material as the first section.
  [b right] The third section introduces something new, as the analysis result indicates a similarity of -0.2 between section 1 and section 3, suggesting they do not return to the same material.

--- Qwen2.5-Omni / F4_multifact_report ---
  [a wrong] The third section introduces something new, as it shows a higher similarity (1.0) to the second section compared to the first section (0.64).
  [b right] The third section introduces something new, as indicated by the negative correlation of -0.25 with the first section and -0.38 with the second section, suggesting a departure from the material of the 
  [a wrong] The third section introduces something new, as it shows a higher similarity (1.0) to the second section compared to the first section (0.7).
  [b right] The third section introduces something new, as it shows a low similarity (0.05) with the first section, indicating a departure from the material covered in the first section.
  [a wrong] The third section introduces something new, as it shows a higher similarity (1.0) to the first section compared to the second section (0.54 and 0.55, respectively), indicating a greater overlap in con
  [b right] The third section introduces something new, as it shows a negative correlation with the first section, indicating a departure from the material covered in the first section.

--- Gemini 2.5 Flash / F1_verbatim_answer ---
  [a right] The third section returns to the same material as the first section.
  [b right] The third section introduces something new.
  [a right] The third section returns to the same material as the first section.
  [b right] The third section introduces something new.
  [a right] The third section returns to the same material as the first section.
  [b right] The third section introduces something new, as it is new material and not a return.

--- Gemini 2.5 Flash / F2_atomic_measure ---
  [a right] The third section returns to the same material as the first section.
  [b right] The third section introduces something new, as indicated by the negative similarity score of -0.29 between section 1 and section 3.
  [a right] The third section returns to the same material as the first section.
  [b right] The third section introduces something new, as indicated by the low similarity score of -0.25 between section 1 and section 3.
  [a right] The third section returns to the same material as the first section.
  [b right] The third section introduces something new, rather than returning to the same material as the first section, given the low similarity score of -0.2.

--- Gemini 2.5 Flash / F4_multifact_report ---
  [a wrong] The third section introduces something new, as it is completely different from the first section (score of 1 indicating maximum difference).
  [b right] The third section introduces something new, as indicated by the negative similarity score of -0.29 when compared to the first section.
  [a right] The third section returns to the same material as the first section, as indicated by a similarity score of 1.
  [b right] The third section introduces something new.
  [a right] The third section returns to the same material as the first section.
  [b right] The third section introduces something new, given its low similarity score of -0.2 with the first section.
```
