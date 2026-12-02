# Fine-tune v3 (distilled) vs base qwen3:8b, demo eval set, 3 Dec 2026 (Capo-Bot, RTX 3080)

v3 = Qwen3-8B + QLoRA trained on base qwen3:8b's own best Thinking-mode answers (judge-filtered), as Direct-mode
answers and as concise-reasoning Thinking examples (scripts/distill.py, configs/finetune_qwen3_8b_qlora_v3.json).
Same 58 questions x 2 repeats, same judge (qwen3:14b, flagged answers re-checked), router v0.5, NVML GPU energy.
Base Direct/Thinking rows are the 2 Dec baseline answers; both routed rows were run with router v0.5.

| Model | Mode | Key-point score | Critical errors | Any error | Repetition | Truncated | GPU Wh/answer | Tokens (med) | Time (med) |
|---|---|---|---|---|---|---|---|---|---|
| v3 | Direct | **95.4** | 0.000 | 0.000 | 0.000 | 0.000 | 0.107 | 130 | 1.2 s |
| v3 | Routed | 95.6 | 0.000 | 0.009 | 0.000 | 0.000 | 0.215 | 150 | 1.4 s |
| v3 | Thinking | 95.2 | 0.000 | 0.000 | 0.000 | 0.000 | 0.287 | 352 | 3.2 s |
| base | Direct | 89.6 | 0.009 | 0.009 | 0.000 | 0.000 | 0.098 | 117 | 1.1 s |
| base | Routed | 93.6 | 0.009 | 0.009 | 0.000 | 0.000 | 0.218 | 133 | 1.3 s |
| base | Thinking | 94.7 | 0.000 | 0.000 | 0.000 | 0.000 | 0.297 | 348 | 3.2 s |

By category (v3 Direct vs base Direct): comparison 97.5 vs 94.8, definition 99.0 vs 96.0, detail 86.1 vs 82.5,
follow-up 92.4 vs 80.7, list 97.3 vs 96.9, why/how 96.2 vs 85.3.

Gate (amended rule 1, all other rules as pre-registered): PASS on rules 1, 2, 3, 5. Rule 4 (MedMCQA reasoning
check) still to run: the first attempt failed to load the model because the judge still held the GPU.
End goal: Goal A (Thinking cheaper than base Thinking) met, 0.287 vs 0.297 Wh (3%); Goal B met (95.2 vs 94.7).

## Headline (pending the MCQ check and team review of the eval set)
v3 in Direct mode scores 95.4 vs base Thinking 94.7 while using 64% less GPU energy per answer (0.107 vs 0.297 Wh).

## Caveats
- 58 questions, key points drafted by us and not yet reviewed by the team; one automatic judge from the same
  model family (qwen3:14b). A blind human grading pass (scripts/eval_demo.py sheet) should confirm the ranking.
- GPU energy only (NVML); whole-PC energy comes with the smart-plug measurements.

## Rule 4: MedMCQA reasoning check (40 multiple-choice questions, both modes, 1 repeat)
| Mode | Accuracy base -> v3 | GPU Wh/answer base -> v3 | Output tokens base -> v3 |
|---|---|---|---|
| Direct (quick) | 0.650 -> 0.650 | 0.0442 -> 0.0533 | 57.9 -> 69.0 |
| Thinking | 0.675 -> 0.700 | 0.4841 -> 0.5928 | 593.5 -> 739.3 |

No accuracy drop (max allowed 0.03): rule 4 PASSES, so v3 passes all five gate rules.
Energy caveat: on these exam-style questions v3 writes ~20% more tokens and uses ~20% more GPU energy in both modes
(it was trained to give full explanations). On the demo-style eval its Thinking mode used 3% less. So the
"cheaper Thinking" end goal holds on demo-style questions only; we do not claim fine-tuning saves inference power
in general. The demo-relevant saving is Direct mode reaching base-Thinking quality (95.4 vs 94.7) at 0.107 vs 0.297 Wh.

## Routing policies with v3 (same 58 questions x 2, judge as above)
| Setup | Score | Any error | GPU Wh/answer | Thinking share |
|---|---|---|---|---|
| base, always Thinking (unoptimized) | 94.7 | 0.000 | 0.297 | 100% |
| base + router v0.5 | 93.6 | 0.009 | 0.218 | 38% |
| v3 + router v0.5 | 95.6 | 0.009 | 0.215 | 38% |
| v3 + direct-detail | 95.0 | 0.017 | 0.166 | 10% |
| **v3 + direct-first (deployed)** | **95.6** | 0.017 | **0.132** | 0% |
| v3, Direct only | 95.4 | 0.000 | 0.107 | 0% |

direct-first: Thinking only for calculations (none in this set); "in detail" requests answered in Direct with the
longer-answer prompt. Result: 56% less GPU energy per answer than the unoptimized model, at a higher score.
Policy chosen on this same set, so confirm on new questions before calling it final.
