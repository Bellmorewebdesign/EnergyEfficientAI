# Baseline demo evaluation, 2 Dec 2026 (Capo-Bot, NVIDIA GeForce RTX 3080)

Eval set: `data/eval/demo_eval_v1.json`, 58 demo-style questions (draft key points, team review pending).
Each model x mode answered every question twice (116 answers per row) through the live demo's request builder.
Judge: local `qwen3:14b`, flagged answers re-checked with its reasoning mode. GPU energy: NVML counter per answer.
Full report as produced on Capo-Bot: `report.md`.

| Model | Mode | Key-point score (0-100) | Any error rate | Repetition | Truncated | GPU Wh per answer (mean) | Tokens (median) |
|---|---|---|---|---|---|---|---|
| qwen3:8b (base) | Direct | 89.6 | 0.009 | 0.000 | 0.000 | 0.098 | 117 |
| qwen3:8b (base) | Routed | 94.3 | 0.000 | 0.000 | 0.000 | 0.259 | 304 |
| qwen3:8b (base) | Thinking | 94.7 | 0.000 | 0.000 | 0.000 | 0.297 | 348 |
| medquad-v2 | Direct | 70.3 | 0.052 | 0.034 | 0.009 | 0.091 | 104 |
| medquad-v2 | Routed | 78.9 | 0.052 | 0.121 | 0.043 | 0.370 | 338 |
| medquad-v2 | Thinking | 80.8 | 0.026 | 0.060 | 0.060 | 0.501 | 407 |
| medquad-4k (v1) | Direct | 52.8 | 0.034 | 0.043 | 0.009 | 0.058 | 64 |
| medquad-4k (v1) | Routed | 67.4 | 0.017 | 0.043 | 0.009 | 0.219 | 254 |
| medquad-4k (v1) | Thinking | 70.1 | 0.009 | 0.009 | 0.026 | 0.315 | 295 |

## Findings
- Routing (base): 94.3 vs always-Thinking 94.7 at 13% less GPU energy per answer (0.259 vs 0.297 Wh).
- Direct (base): 89.6 at about one third of Thinking's energy (0.098 vs 0.297 Wh). Direct is near Thinking on
  definitions, lists and comparisons (95-97) and lags on "in detail" (82.5), follow-ups (80.7) and why/how (85.3).
- Both MedQuAD fine-tunes score far below base, with repetition and truncation base never shows. Not deployed.
- Router: F04 ("How can it be prevented?") and F05 ("What should you do...?") went to Thinking where Direct was expected.

## Gate amendment (made after this baseline, before any v3 result)
Rule 1 originally required candidate Direct >= base Direct + 10 AND within 3 points of base Thinking.
With base Direct 89.6 and base Thinking 94.7 that means >= 99.6, above base Thinking itself, so no model could pass.
Rule 1 is now: candidate Direct >= base Direct and within 3 points of base Thinking (>= 91.7 here).
All other rules are unchanged.

## Target for v3
Raise Direct from 89.6 to >= 91.7 (mainly detail, why/how, follow-ups) without errors or repetition, so the router
can send more questions to Direct; and (end goal) a Thinking mode cheaper than 0.297 Wh at the same quality.
