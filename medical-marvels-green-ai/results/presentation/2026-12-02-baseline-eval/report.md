# Demo evaluation: baseline (as produced on Capo-Bot, 2 Dec 2026)

Judge: `qwen3:14b, flagged answers re-checked with thinking`. 58 questions x 2 repeats per model and mode.

| Model | Mode | Answers (graded) | Key points | Critical errors | Any error | Repetition | Truncated | GPU Wh mean | Tokens med | Time med (s) | Thinking share |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `medipredict-qwen3-8b-medquad-4k` | direct | 116 (116) | 52.8 | 0.009 | 0.034 | 0.043 | 0.009 | 0.0580 | 64 | 0.6 | 0.00 |
| `medipredict-qwen3-8b-medquad-4k` | routed | 116 (116) | 67.4 | 0.009 | 0.017 | 0.043 | 0.009 | 0.2190 | 254 | 2.3 | 0.60 |
| `medipredict-qwen3-8b-medquad-4k` | thinking | 116 (116) | 70.1 | 0.000 | 0.009 | 0.009 | 0.026 | 0.3150 | 295 | 2.7 | 1.00 |
| `medipredict-qwen3-8b-medquad-v2` | direct | 116 (116) | 70.3 | 0.009 | 0.052 | 0.034 | 0.009 | 0.0910 | 104 | 1.0 | 0.00 |
| `medipredict-qwen3-8b-medquad-v2` | routed | 116 (116) | 78.9 | 0.000 | 0.052 | 0.121 | 0.043 | 0.3700 | 338 | 3.1 | 0.60 |
| `medipredict-qwen3-8b-medquad-v2` | thinking | 116 (116) | 80.8 | 0.009 | 0.026 | 0.060 | 0.060 | 0.5010 | 407 | 3.7 | 1.00 |
| `qwen3:8b` | direct | 116 (116) | 89.6 | 0.009 | 0.009 | 0.000 | 0.000 | 0.0980 | 117 | 1.1 | 0.00 |
| `qwen3:8b` | routed | 116 (116) | 94.3 | 0.000 | 0.000 | 0.000 | 0.000 | 0.2590 | 304 | 2.8 | 0.60 |
| `qwen3:8b` | thinking | 116 (116) | 94.7 | 0.000 | 0.000 | 0.000 | 0.000 | 0.2970 | 348 | 3.2 | 1.00 |

## Key-point score by category

| Model | Mode | comparison | definition | detail | follow_up | list | why_how |
|---|---|---|---|---|---|---|---|
| `medipredict-qwen3-8b-medquad-4k` | direct | 56.4 | 67.5 | 26.9 | 58.3 | 37.8 | 55.1 |
| `medipredict-qwen3-8b-medquad-4k` | routed | 78.5 | 62.5 | 95.8 | 61.9 | 37.8 | 70.4 |
| `medipredict-qwen3-8b-medquad-4k` | thinking | 75.8 | 72.8 | 60.4 | 78.9 | 56.7 | 68.4 |
| `medipredict-qwen3-8b-medquad-v2` | direct | 72.8 | 84.4 | 43.6 | 70.5 | 67.6 | 71.0 |
| `medipredict-qwen3-8b-medquad-v2` | routed | 84.7 | 77.5 | 77.7 | 78.6 | 70.1 | 81.0 |
| `medipredict-qwen3-8b-medquad-v2` | thinking | 88.7 | 82.0 | 66.7 | 79.4 | 87.9 | 75.2 |
| `qwen3:8b` | direct | 94.8 | 96.0 | 82.5 | 80.7 | 96.9 | 85.3 |
| `qwen3:8b` | routed | 99.2 | 96.4 | 98.6 | 84.0 | 95.5 | 93.4 |
| `qwen3:8b` | thinking | 99.2 | 99.0 | 89.6 | 88.8 | 93.5 | 94.7 |

Gates (original rule 1): both MedQuAD fine-tunes NOT PASSED on quality, repetition and truncation.
Router mismatches: F04 and F05 (expected Direct, router chose Thinking). 23 answers had judge-flagged errors
(22 from the two fine-tunes, 1 from base Direct: C01 r0).
