# MediPredict-AI: Prototype report

## v0.3 status: Qwen3-8B quick vs thinking routing (not yet run on the RTX 3080)

**Research question:** can automatic routing between Qwen3's quick and thinking modes reduce
GPU energy per answer while preserving accuracy on medical education questions?

**No Qwen3 results exist yet.** The code was built and tested without a GPU, Ollama or model
weights. The stand-ins, and what remains untested, are listed in
[`QWEN3_ROUTING.md`](QWEN3_ROUTING.md). Results will go in `results/qwen3/`. This section should
then report the numbers as measured, including questions where thinking used more energy and
was still wrong, and any loss of thinking-mode accuracy after fine-tuning.

Design decisions that affect interpretation:
- **Controlled comparison:** both modes get identical messages, sampling, seed and output cap
  (4096 tokens, thinking included). Only Ollama's `think` field differs. Every request is a
  fresh chat.
- **Router:** an OR-rule of at most two thresholds on question-text features, costing
  microseconds of CPU. It is fitted on MedMCQA plus synthetic dev questions, never on the
  baseline. Routing time is inside the measured energy and timing window.
- **Fine-tuning format:** MedQuAD has no reasoning traces, so training uses non-thinking format
  only. Thinking mode is checked before and after tuning on a separate, answer-keyed
  multiple-choice set.
- **Accuracy:** the 20 baseline questions are graded blind (correct/partial/incorrect) unless
  the baseline file carries answer keys. With n = 20, one question equals 5 points.

---


## v0.2 status: real model + MedQuAD fine-tuning (not yet run on the RTX 3080)

v0.2 adds:
- LoRA fine-tuning of Qwen2.5-0.5B-Instruct (1.5B as an option) on MedQuAD;
- a merged local deployment model;
- measured GPU energy through NVML;
- a base-vs-fine-tuned comparison with a training-energy break-even count.

**No real-model results exist yet.** The build environment has no GPU and cannot download from
Hugging Face. What was verified there:
- The whole code path (prepare → train → merge → deploy → experiment → compare) runs end to
  end on CPU with a tiny randomly initialised Qwen2-architecture model and synthetic
  MedQuAD-format XML. This is the automated test `tests/test_finetune_smoke.py`.
- Its outputs are gibberish by design. As expected, they failed verification, were retried at
  standard precision, and came back as the safe fallback message.
- 64/64 tests pass with torch 2.15, transformers 5.24 and peft 0.22.

Hypotheses to test on the 3080. Do not assume any of them:
1. Budget-hinted fine-tuning makes generated length follow the adaptive budget. It can be
   falsified by comparing tokens in B vs A for the fine-tuned and base models.
2. Fewer generated tokens lower measured GPU energy per query. Fixed per-query overheads may
   dominate for a 0.5B model.
3. bitsandbytes int8/int4 lowers energy. For small models it is often slower; v0.1 already saw
   an increase for non-BLAS int8.
4. The one-off training energy pays back within a realistic number of queries
   (`compare_runs.py` reports the break-even count).

Known limitations of the v0.2 design:
- ROUGE-L against NIH reference text rewards matching wording, not correctness.
- Answers trimmed to fit the budget hint can make the model terser than the reference, which
  lowers ROUGE-L.
- MedQuAD focuses on diseases, genetics and drugs, and is not balanced across topics.
- Fine-tuning can change refusal and safety behaviour. The pipeline's safety floor (conservative
  budget, verification, notices) still applies, but the high-risk prompts must be reviewed
  manually after fine-tuning.
- CPU int8 uses `torch.ao` dynamic quantization, which is deprecated in torch 2.15. GPU int8 uses
  bitsandbytes instead.

---

## v0.1 results (mock model)

> **Not clinically validated.** This prototype tests energy-efficiency techniques on synthetic
> educational prompts. It makes no claim about clinical accuracy or safety.

### What was run

- **Model:** the deterministic **mock model** only. torch/transformers were not installed in the
  build environment, so the local Hugging Face backend (`configs/hf_qwen05b.json`) was
  implemented but **not run**. Its code path has not been tested against a real model.
- **Hardware:** Linux container, 4 CPUs, Python 3.13, numpy 2.x.
- **Energy:** RAPL and NVML were **not available**. Every energy figure below is
  **ESTIMATED** as process CPU time × 10 W per busy core. It is a CPU-time proxy, not a
  measurement, and can't show differences in power draw between kernels.
- **Prompts:** 22 synthetic prompts in five categories: simple, explanatory, multi-step,
  high-risk and uncertain. Repeats: A–D ×5, precision sweep ×3, tight budget ×3. Conditions were
  interleaved in a seeded random order, with a warm-up pass first.
- **Statistics:** paired bootstrap 95% CI against the baseline. A change is called significant
  only if the CI excludes 0.
- **Simulated parts of the mock model:** the answer text, "overthinking" (reasoning length
  grows with the budget it's given), the accuracy loss when the budget is too small, and
  quantization accuracy effects (int8: +10% reasoning; int4: drops one fact on about half the
  items).
- **Real parts of the mock model:** per-token matrix-multiply compute in the chosen dtype, so
  latency and CPU time are genuine responses to token count and numeric precision.

Raw data: `results/mock_A-D/`, `results/mock_precision_sweep/`, `results/mock_tight_budget/`.

### Results: conditions A–D (`results/mock_A-D`)

| | Condition | Energy/query (est.) | Generated tokens | Latency | Quality |
|---|---|---|---|---|---|
| A | fixed, fp32 | 0.366 J | 166.3 | 36.8 ms | 1.00 |
| B | adaptive, fp32 | 0.342 J (−6.7%, CI includes 0) | 153.0 (−8.0%) | 34.5 ms | 1.00 |
| C | fixed, int8 | 2.43 J (**+563%**) | 168.5 | 244 ms | 1.00 |
| D | adaptive, int8, verify all | 2.23 J (**+509%**) | 154.5 | 225 ms | 1.00 |

Quality is the fraction of each prompt's reference key facts found in the answer. It is a crude
keyword proxy. With the mock model it reflects the simulated behaviour, not a real model.

### Measured improvements

1. **Adaptive budgets cut tokens for simple and explanatory queries.** In condition B, simple
   queries fell from 158 to 43 tokens (about −73%, about −70% estimated energy) and explanatory
   queries from 164 to 121 tokens, with no quality loss. This depends on the simulated
   overthinking behaviour. A real model that stops early on easy questions would gain less.
2. **Quantization shrank weight memory as expected:** −50% at fp16, −75% at int8, −87.5% at
   int4.

### Failed or null optimizations

1. **The overall energy saving from adaptive budgets (B vs A) is not robust.** One run of the
   same configuration gave −10% (significant) and the committed re-run gave −6.7% (CI includes
   0). The conservative budget (352 tokens, above the fixed 256) raised tokens for high-risk
   queries (161 → 219) and uncertain queries (164 → 221). That offsets most of the saving,
   because 8 of the 22 prompts are conservative. **Fewer tokens overall did not reliably mean
   less energy.**
2. **Quantization increased energy in every case.** int8 cost +542 to +563% and fp16 +1391%,
   even though weight memory fell 50–87%. numpy has no optimized int8 or fp16 matrix-multiply
   kernels, while fp32 uses multithreaded BLAS. **Smaller memory did not mean less energy.** This
   is a property of this compute kernel, not of quantization in general. Real backends
   (fbgemm/qnnpack dynamic int8, bitsandbytes, llama.cpp) may behave differently and must be
   measured.
3. **int4 lost quality:** quality fell from 1.00 to 0.70 (simulated), with no energy benefit.
4. **bf16 was requested but isn't supported by the mock.** It fell back to fp32 and was recorded
   as `precision_supported=False`, so it gave no change (−0.8%, not significant), as expected.
5. **Lightweight verification does not catch incomplete answers** (`results/mock_tight_budget`).
   With deliberately small budgets (32/64/96), B saved 32% energy but quality fell 16%. D had
   verification on every query but still lost 17% quality, with a 0% retry rate. The
   under-budgeted answers were fluent and well-formed but missing facts, so they passed every
   rule-based check (non-empty, not truncated, no unsafe phrasing). Verification only catches
   truncation, empty or non-answers, repetition, unsafe directives and specific dosing on
   high-risk queries.

### Safety and risk handling (tested)

- The rule-based risk classifier agreed with all 22 labeled scenarios. This is expected,
  because its rules were written alongside those prompts, so it is **not** evidence that it
  generalizes.
- High-risk and uncertain queries got the conservative budget (in adaptive mode), forced
  verification and a safety notice in every condition.
- Fallback behaviour is covered by tests:
  - a failed check is retried once with the retry budget at standard precision;
  - if it fails again, or the backend raises an error, a fixed safe message is returned.
- Outbound network connections are blocked while the pipeline runs, and a test checks this.

### Limitations

- Energy figures are estimates from CPU time. On hardware with RAPL or NVML, the same code
  records `measured` values, which can differ from these.
- The mock model's quality and token behaviour is designed, not learned. None of these results
  say anything about a real LLM. The next step is to run `configs/hf_qwen05b.json` on hardware
  with RAPL or NVML.
- The complexity estimator is a hand-weighted heuristic with two thresholds fitted on 18
  calibration prompts. It agreed with 20 of 22 held-out tier labels.
- The quality metric (key-fact recall) can't judge correctness, harm or clinical
  appropriateness.
- The test set is small (22 prompts), so the confidence intervals cover repeat noise but not
  how representative the prompts are.
- The fixed and conservative budgets are illustrative choices, not tuned values.
