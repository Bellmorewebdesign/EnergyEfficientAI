# MediPredict-AI v0.1 — experiment report (run `mock-A-D-v0.1`)

> MediPredict-AI v0.1 is an experimental research prototype. It is not clinically validated and must not be used for diagnosis, treatment or any clinical decision.

* Model backend: **mock-deterministic**
* Energy measurement: **estimated** (RAPL=False, NVML=False)
* Platform: Linux-6.18.44-fc-v880-x86_64-with-glibc2.39, 4 CPUs, Python 3.13.18
* Prompts: 22, repeats: 5, seed: 1234

**Energy values are ESTIMATES** (CPU time × assumed watts per core), not hardware measurements. They track CPU time only and cannot show power-draw differences.

**Mock model:** answer text, overthinking behaviour and quantization accuracy effects are SIMULATED. Only latency/CPU-time responses to token count and dtype are real. Quality numbers validate pipeline logic, not any model.

## Per-condition summary

| condition | label | energy_label | energy_j_per_query_mean | generated_tokens_total_mean | latency_s_mean | quality_mean | weights_bytes | verification_rate | retry_rate | fallback_rate |
|---|---|---|---|---|---|---|---|---|---|---|
| A | fixed reasoning, standard precision | estimated | 0.3663 | 166.3 | 0.03681 | 1 | 4194304 | 0.3636 | 0 | 0 |
| B | adaptive reasoning, standard precision | estimated | 0.3416 | 153 | 0.03446 | 1 | 4194304 | 0.3636 | 0 | 0 |
| C | fixed reasoning, quantized | estimated | 2.427 | 168.5 | 0.2443 | 1 | 1048576 | 0.3636 | 0 | 0 |
| D | adaptive reasoning, quantized, with verification | estimated | 2.232 | 154.5 | 0.2246 | 1 | 1048576 | 1 | 0 | 0 |

## Paired comparisons vs. A (bootstrap 95% CI)

| condition | metric | baseline_mean | condition_mean | rel_change_pct | ci95_low | ci95_high | significant |
|---|---|---|---|---|---|---|---|
| B | energy_j | 0.3663 | 0.3416 | -6.72 | -0.05256 | 0.003289 | False |
| B | generated_tokens_total | 166.3 | 153 | -8.01 | -26.27 | -0.4048 | True |
| B | latency_s | 0.03681 | 0.03446 | -6.39 | -0.005216 | 0.000477 | False |
| B | quality_score | 1 | 1 | 0 | 0 | 0 | False |
| B | weights_bytes | 4.194e+06 | 4.194e+06 | 0 | 0 | 0 | False |
| C | energy_j | 0.3663 | 2.427 | 562.6 | 1.988 | 2.138 | True |
| C | generated_tokens_total | 166.3 | 168.5 | 1.31 | 1.164 | 3.255 | True |
| C | latency_s | 0.03681 | 0.2443 | 563.6 | 0.2002 | 0.2153 | True |
| C | quality_score | 1 | 1 | 0 | 0 | 0 | False |
| C | weights_bytes | 4.194e+06 | 1.049e+06 | -75 | -3.146e+06 | -3.146e+06 | True |
| D | energy_j | 0.3663 | 2.232 | 509.3 | 1.652 | 2.075 | True |
| D | generated_tokens_total | 166.3 | 154.5 | -7.08 | -24.88 | 1.159 | False |
| D | latency_s | 0.03681 | 0.2246 | 510.1 | 0.1663 | 0.2088 | True |
| D | quality_score | 1 | 1 | 0 | 0 | 0 | False |
| D | weights_bytes | 4.194e+06 | 1.049e+06 | -75 | -3.146e+06 | -3.146e+06 | True |

## Measured improvements

* None reached significance.

## Failed or null optimizations

* B (adaptive reasoning, standard precision): no significant energy change — -6.7% energy/query (95% CI -0.0526..+0.00329 J); quality +0.000.
* B (adaptive reasoning, standard precision): generated tokens fell -8.0% but energy did NOT fall significantly.
* C (fixed reasoning, quantized): energy INCREASED significantly — +562.6% energy/query (95% CI +1.99..+2.14 J); quality +0.000.
* C (fixed reasoning, quantized): weight memory fell -75.0% but energy did NOT fall significantly.
* D (adaptive reasoning, quantized, with verification): energy INCREASED significantly — +509.3% energy/query (95% CI +1.65..+2.07 J); quality +0.000.
* D (adaptive reasoning, quantized, with verification): weight memory fell -75.0% but energy did NOT fall significantly.

## Per-category breakdown

| condition | category | energy_j_per_query_mean | generated_tokens_total_mean | quality_mean | fallback_rate |
|---|---|---|---|---|---|
| A | explanatory | 0.3656 | 164 | 1 | 0 |
| A | high_risk | 0.3541 | 161.4 | 1 | 0 |
| A | multi_step | 0.4184 | 187.2 | 1 | 0 |
| A | simple | 0.3377 | 158.4 | 1 | 0 |
| A | uncertain | 0.3658 | 163.7 | 1 | 0 |
| B | explanatory | 0.2663 | 121.4 | 1 | 0 |
| B | high_risk | 0.4834 | 219.2 | 1 | 0 |
| B | multi_step | 0.4452 | 196 | 1 | 0 |
| B | simple | 0.1008 | 43.2 | 1 | 0 |
| B | uncertain | 0.4944 | 221 | 1 | 0 |
| C | explanatory | 2.383 | 164 | 1 | 0 |
| C | high_risk | 2.31 | 161.4 | 1 | 0 |
| C | multi_step | 2.95 | 199.2 | 1 | 0 |
| C | simple | 2.213 | 158.4 | 1 | 0 |
| C | uncertain | 2.354 | 163.7 | 1 | 0 |
| D | explanatory | 1.706 | 121.4 | 1 | 0 |
| D | high_risk | 3.113 | 219.2 | 1 | 0 |
| D | multi_step | 3.085 | 204.5 | 1 | 0 |
| D | simple | 0.5953 | 43.2 | 1 | 0 |
| D | uncertain | 3.227 | 221 | 1 | 0 |
