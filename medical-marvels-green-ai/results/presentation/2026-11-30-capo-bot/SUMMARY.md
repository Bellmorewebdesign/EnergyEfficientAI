# Capo-Bot measurements, 2026-11-30

Source files are in `raw/` and `screenshots/`. See `README.txt` for what each file is and what was only
reported in chat.

## Qwen3-8B on Ollama: Direct (quick) vs Thinking

File: `raw/qwen3-8b_modes_20261130-102505-350442.csv`. 20 questions, each run in both modes (40 runs).
Ollama `qwen3:8b`, explicit `think=false` / `think=true`, the same system prompt, temperature 0.6,
top_p 0.95, top_k 20, seed 42, num_ctx 4096, num_predict 2048. GPU energy is from the NVML counter.
All 40 runs stopped normally (none hit the token cap) and none were flagged.

| Median per answer | Direct | Thinking | Thinking ÷ Direct (median of 20 paired ratios) |
|---|---|---|---|
| Output tokens (incl. thinking) | 58 | 236.5 | 4.04× |
| Time to first visible word | 0.075 s | 1.564 s | — |
| Total time | 0.595 s | 2.217 s | 3.70× |
| GPU energy | 0.0494 Wh | 0.1912 Wh | 3.91× |
| GPU energy, all 20 questions | 1.000 Wh | 3.903 Wh | |

Thinking appeared in 0 of 20 Direct runs and in 20 of 20 Thinking runs.
**Accuracy was not graded in this run**, so these numbers show cost only, not whether Thinking answered better.

## Qwen2.5-7B on Ollama (earlier baseline)

File: `raw/qwen2.5-7b_20261130-100749-552274.csv`. 20 questions, temperature 0, seed 42, num_ctx 2048,
num_predict 256. Medians: 46.5 output tokens, 0.445 s, 0.0342 Wh GPU energy. The settings differ from the
Qwen3 run (temperature, context, token cap), so the two models are not a controlled comparison.

## Other measurements (from README.txt)

- **QLoRA smoke fine-tune** (Qwen3-8B, 4-bit, 20 steps, 200 examples): 158.2 s, 13.5 Wh NVML GPU energy,
  eval loss 1.323. This is a pipeline check, not an accuracy result.
- **Smoke adapter, Hugging Face 4-bit inference**, one question in thinking mode: correct (pancreas),
  250 tokens, 22.9 s, 0.710 Wh.
- **Smart plug** (whole-PC wall power): it read 0.0 W in S3 sleep. That is the plug's reading, not proof of
  zero draw. 91.7 W and 63.3 W were seen with the workload unspecified.
