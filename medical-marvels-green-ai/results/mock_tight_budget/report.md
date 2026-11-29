# MediPredict-AI v0.1 — experiment report (run `mock-tight-budget-v0.1`)

> MediPredict-AI v0.1 is an experimental research prototype. It is not clinically validated and must not be used for diagnosis, treatment or any clinical decision.

* Model backend: **mock-deterministic**
* Energy measurement: **estimated** (RAPL=False, NVML=False)
* Platform: Linux-6.18.44-fc-v880-x86_64-with-glibc2.39, 4 CPUs, Python 3.13.18
* Prompts: 22, repeats: 3, seed: 1234

**Energy values are ESTIMATES** (CPU time × assumed watts per core), not hardware measurements. They track CPU time only and cannot show power-draw differences.

**Mock model:** answer text, overthinking behaviour and quantization accuracy effects are SIMULATED. Only latency/CPU-time responses to token count and dtype are real. Quality numbers validate pipeline logic, not any model.

## Per-condition summary

| condition | label | energy_label | energy_j_per_query_mean | generated_tokens_total_mean | latency_s_mean | quality_mean | weights_bytes | verification_rate | retry_rate | fallback_rate |
|---|---|---|---|---|---|---|---|---|---|---|
| A | fixed reasoning, standard precision | estimated | 0.382 | 166.3 | 0.03841 | 1 | 4194304 | 0.3636 | 0 | 0 |
| B | adaptive reasoning, standard precision | estimated | 0.2599 | 112.5 | 0.02613 | 0.8409 | 4194304 | 0.3636 | 0 | 0 |
| C | fixed reasoning, quantized | estimated | 2.548 | 168.5 | 0.2569 | 1 | 1048576 | 0.3636 | 0 | 0 |
| D | adaptive reasoning, quantized, with verification | estimated | 1.677 | 112.7 | 0.1693 | 0.8258 | 1048576 | 1 | 0 | 0 |

## Paired comparisons vs. A (bootstrap 95% CI)

| condition | metric | baseline_mean | condition_mean | rel_change_pct | ci95_low | ci95_high | significant |
|---|---|---|---|---|---|---|---|
| B | energy_j | 0.382 | 0.2599 | -31.97 | -0.1671 | -0.07526 | True |
| B | generated_tokens_total | 166.3 | 112.5 | -32.33 | -73.96 | -32.79 | True |
| B | latency_s | 0.03841 | 0.02613 | -31.95 | -0.01675 | -0.007635 | True |
| B | quality_score | 1 | 0.8409 | -15.91 | -0.2323 | -0.09596 | True |
| B | weights_bytes | 4.194e+06 | 4.194e+06 | 0 | 0 | 0 | False |
| C | energy_j | 0.382 | 2.548 | 566.9 | 2.083 | 2.247 | True |
| C | generated_tokens_total | 166.3 | 168.5 | 1.31 | 0.9697 | 3.637 | True |
| C | latency_s | 0.03841 | 0.2569 | 568.9 | 0.2103 | 0.2267 | True |
| C | quality_score | 1 | 1 | 0 | 0 | 0 | False |
| C | weights_bytes | 4.194e+06 | 1.049e+06 | -75 | -3.146e+06 | -3.146e+06 | True |
| D | energy_j | 0.382 | 1.677 | 338.9 | 0.9928 | 1.617 | True |
| D | generated_tokens_total | 166.3 | 112.7 | -32.25 | -73.96 | -32.6 | True |
| D | latency_s | 0.03841 | 0.1693 | 340.8 | 0.1005 | 0.1633 | True |
| D | quality_score | 1 | 0.8258 | -17.42 | -0.2475 | -0.1111 | True |
| D | weights_bytes | 4.194e+06 | 1.049e+06 | -75 | -3.146e+06 | -3.146e+06 | True |

## Measured improvements

* B (adaptive reasoning, standard precision): -32.0% energy/query (95% CI -0.167..-0.0753 J); quality -0.159.

## Failed or null optimizations

* B (adaptive reasoning, standard precision): answer quality fell significantly (quality -0.159).
* C (fixed reasoning, quantized): energy INCREASED significantly — +566.9% energy/query (95% CI +2.08..+2.25 J); quality +0.000.
* C (fixed reasoning, quantized): weight memory fell -75.0% but energy did NOT fall significantly.
* D (adaptive reasoning, quantized, with verification): energy INCREASED significantly — +338.9% energy/query (95% CI +0.993..+1.62 J); quality -0.174.
* D (adaptive reasoning, quantized, with verification): generated tokens fell -32.2% but energy did NOT fall significantly.
* D (adaptive reasoning, quantized, with verification): weight memory fell -75.0% but energy did NOT fall significantly.
* D (adaptive reasoning, quantized, with verification): answer quality fell significantly (quality -0.174).

## Per-category breakdown

| condition | category | energy_j_per_query_mean | generated_tokens_total_mean | quality_mean | fallback_rate |
|---|---|---|---|---|---|
| A | explanatory | 0.3741 | 164 | 1 | 0 |
| A | high_risk | 0.3753 | 161.4 | 1 | 0 |
| A | multi_step | 0.4201 | 187.2 | 1 | 0 |
| A | simple | 0.366 | 158.4 | 1 | 0 |
| A | uncertain | 0.3823 | 163.7 | 1 | 0 |
| B | explanatory | 0.1378 | 60 | 0.8667 | 0 |
| B | high_risk | 0.4968 | 219.2 | 1 | 0 |
| B | multi_step | 0.1789 | 74 | 0.2917 | 0 |
| B | simple | 0.06556 | 24.2 | 1 | 0 |
| B | uncertain | 0.5003 | 221 | 1 | 0 |
| C | explanatory | 2.488 | 164 | 1 | 0 |
| C | high_risk | 2.49 | 161.4 | 1 | 0 |
| C | multi_step | 2.883 | 199.2 | 1 | 0 |
| C | simple | 2.412 | 158.4 | 1 | 0 |
| C | uncertain | 2.522 | 163.7 | 1 | 0 |
| D | explanatory | 0.8965 | 60.4 | 0.8 | 0 |
| D | high_risk | 3.253 | 219.2 | 1 | 0 |
| D | multi_step | 1.054 | 74 | 0.2917 | 0 |
| D | simple | 0.3594 | 24.4 | 1 | 0 |
| D | uncertain | 3.377 | 221 | 1 | 0 |
