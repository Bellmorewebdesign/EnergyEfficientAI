# Router v0.5 on the demo eval set, 2 Dec 2026 (Capo-Bot, RTX 3080, base qwen3:8b)

Change: plain comparisons go to Direct; Thinking is kept for why/how, "in detail", explanations and calculations.
Same 58 questions x 2 repeats, same judge (qwen3:14b, flagged answers re-checked) and GPU energy method (NVML) as the
baseline. Direct and Thinking rows are the baseline's own answers; only the routed row is new.

| Strategy | Key-point score | Any error | GPU Wh per answer (mean) | Tokens (median) | Time (median) | Sent to Thinking |
|---|---|---|---|---|---|---|
| Always Thinking | 94.7 | 0.000 | 0.297 | 348 | 3.2 s | 100% |
| Router v0.4 (baseline) | 94.3 | 0.000 | 0.259 | 304 | 2.8 s | 60% |
| **Router v0.5** | **93.6** | 0.009 | **0.219** | 133 | 1.3 s | 38% |
| Always Direct | 89.6 | 0.009 | 0.098 | 117 | 1.1 s | 0% |

- v0.5 uses 26% less GPU energy per answer than always-Thinking (v0.4: 13%), for 1.1 points of quality.
- Caveat: the v0.5 rule was chosen after looking at these same 58 questions (category scores in the baseline),
  so this is a development result. It must be confirmed on new questions the router has not seen before it is
  reported as a final number.
