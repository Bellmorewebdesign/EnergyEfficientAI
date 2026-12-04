# Routing at the wall: controlled ABBA batch, 2 Dec 2026 (Capo-Bot whole-PC smart plug)

Capo-Bot running fine-tuned v3 (medipredict-qwen3-8b-v3). Batch batch-20261202-1833, run from Atlas straight to
Capo-Bot's bridge; the 58 demo eval questions cycled for 20 minutes per block; real visitors diverted to Atlas's backup.
Order: idle 5 min, A, B, B, A, idle 5 min. A = always Thinking. B = routed (direct-first: every answer went Direct).
Plug: Third Reality 3RSP03028BZ on Capo-Bot's whole power cord, read through Home Assistant (readings backfilled
from Home Assistant's recorder for the hours the live logger was down).

| Block | Answers | Mean W (samples) | Sample-based Wh | Counter Wh (coverage) | Wh/answer, samples | Wh/answer, counter / coverage | GPU Wh |
|---|---|---|---|---|---|---|---|
| idle | 0 | 58.6 | 4.88 (5 min) | n/a | n/a | n/a | 0 |
| A always Thinking | 309 | 395.1 | 131.97 | 120.65 (0.910) | 0.427 | 0.429 | 97.19 |
| B routed | 701 | 376.4 | 125.56 | 120.55 (0.959) | 0.179 | 0.179 | 85.92 |
| B routed | 700 | 376.7 | 125.59 | 110.55 (0.879) | 0.179 | 0.180 | 85.94 |
| A always Thinking | 307 | 400.0 | 134.18 | 130.73 (0.978) | 0.437 | 0.435 | 97.96 |
| idle | 0 | 66.1 | 5.51 (5 min) | n/a | n/a | n/a | 0 |

## Result
- Whole-PC energy per answer: always Thinking 0.432 Wh (mean of both A blocks), routed 0.179 Wh: 59% less.
- Above the idle baseline (~62 W): 0.363 vs 0.150 Wh per answer, also 59% less.
- The two methods agree within about 1% once the kWh counter is scaled to the share of the block it covers.
- Under continuous load the PC draws similar power in both modes (397 vs 377 W); the saving comes mainly from
  routed answers finishing faster: 2.27x as many answers in the same 20 minutes.
- GPU-only (NVML) per answer: 0.317 vs 0.123 Wh (61% less), consistent with the wall measurement.

## Caveats
- Throughput test (back-to-back questions). With sparse real traffic, the PC idles between questions; idle/sleep savings
  are measured separately in the two-day test (4-5 Dec).
- Routing policy chosen on these same 58 questions; confirm on new questions before calling it final.
