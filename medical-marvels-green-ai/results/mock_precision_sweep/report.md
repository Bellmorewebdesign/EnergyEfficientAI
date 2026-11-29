# MediPredict-AI v0.1 — experiment report (run `mock-precision-sweep-v0.1`)

> MediPredict-AI v0.1 is an experimental research prototype. It is not clinically validated and must not be used for diagnosis, treatment or any clinical decision.

* Model backend: **mock-deterministic**
* Energy measurement: **estimated** (RAPL=False, NVML=False)
* Platform: Linux-6.18.44-fc-v880-x86_64-with-glibc2.39, 4 CPUs, Python 3.13.18
* Prompts: 22, repeats: 3, seed: 99

**Energy values are ESTIMATES** (CPU time × assumed watts per core), not hardware measurements. They track CPU time only and cannot show power-draw differences.

**Mock model:** answer text, overthinking behaviour and quantization accuracy effects are SIMULATED. Only latency/CPU-time responses to token count and dtype are real. Quality numbers validate pipeline logic, not any model.

## Per-condition summary

| condition | label | energy_label | energy_j_per_query_mean | generated_tokens_total_mean | latency_s_mean | quality_mean | weights_bytes | verification_rate | retry_rate | fallback_rate |
|---|---|---|---|---|---|---|---|---|---|---|
| P-fp32 | fixed, fp32 | estimated | 0.3671 | 166.3 | 0.03674 | 1 | 4194304 | 0.3636 | 0 | 0 |
| P-fp16 | fixed, fp16 | estimated | 5.473 | 166.3 | 0.5515 | 1 | 2097152 | 0.3636 | 0 | 0 |
| P-bf16 | fixed, bf16 | estimated | 0.3642 | 166.3 | 0.03657 | 1 | 4194304 | 0.3636 | 0 | 0 |
| P-int8 | fixed, int8 | estimated | 2.358 | 168.5 | 0.2373 | 1 | 1048576 | 0.3636 | 0 | 0 |
| P-int4 | fixed, int4 | estimated | 2.382 | 168.4 | 0.2406 | 0.7046 | 524288 | 0.3636 | 0 | 0 |

## Paired comparisons vs. A (bootstrap 95% CI)

| condition | metric | baseline_mean | condition_mean | rel_change_pct | ci95_low | ci95_high | significant |
|---|---|---|---|---|---|---|---|
| P-fp16 | energy_j | 0.3671 | 5.473 | 1391 | 4.91 | 5.314 | True |
| P-fp16 | generated_tokens_total | 166.3 | 166.3 | 0 | 0 | 0 | False |
| P-fp16 | latency_s | 0.03674 | 0.5515 | 1401 | 0.4944 | 0.5356 | True |
| P-fp16 | quality_score | 1 | 1 | 0 | 0 | 0 | False |
| P-fp16 | weights_bytes | 4.194e+06 | 2.097e+06 | -50 | -2.097e+06 | -2.097e+06 | True |
| P-bf16 | energy_j | 0.3671 | 0.3642 | -0.8 | -0.01165 | 0.005307 | False |
| P-bf16 | generated_tokens_total | 166.3 | 166.3 | 0 | 0 | 0 | False |
| P-bf16 | latency_s | 0.03674 | 0.03657 | -0.46 | -0.00107 | 0.000724 | False |
| P-bf16 | quality_score | 1 | 1 | 0 | 0 | 0 | False |
| P-bf16 | weights_bytes | 4.194e+06 | 4.194e+06 | 0 | 0 | 0 | False |
| P-int8 | energy_j | 0.3671 | 2.358 | 542.3 | 1.931 | 2.056 | True |
| P-int8 | generated_tokens_total | 166.3 | 168.5 | 1.31 | 0.9394 | 3.576 | True |
| P-int8 | latency_s | 0.03674 | 0.2373 | 545.9 | 0.1943 | 0.2072 | True |
| P-int8 | quality_score | 1 | 1 | 0 | 0 | 0 | False |
| P-int8 | weights_bytes | 4.194e+06 | 1.049e+06 | -75 | -3.146e+06 | -3.146e+06 | True |
| P-int4 | energy_j | 0.3671 | 2.382 | 548.8 | 1.914 | 2.13 | True |
| P-int4 | generated_tokens_total | 166.3 | 168.4 | 1.23 | -1.319 | 5.985 | False |
| P-int4 | latency_s | 0.03674 | 0.2406 | 554.8 | 0.1935 | 0.2157 | True |
| P-int4 | quality_score | 1 | 0.7046 | -29.54 | -0.3889 | -0.2108 | True |
| P-int4 | weights_bytes | 4.194e+06 | 5.243e+05 | -87.5 | -3.67e+06 | -3.67e+06 | True |

## Measured improvements

* None reached significance.

## Failed or null optimizations

* P-fp16 (fixed, fp16): energy INCREASED significantly — +1390.7% energy/query (95% CI +4.91..+5.31 J); quality +0.000.
* P-fp16 (fixed, fp16): weight memory fell -50.0% but energy did NOT fall significantly.
* P-bf16 (fixed, bf16): no significant energy change — -0.8% energy/query (95% CI -0.0116..+0.00531 J); quality +0.000.
* P-int8 (fixed, int8): energy INCREASED significantly — +542.3% energy/query (95% CI +1.93..+2.06 J); quality +0.000.
* P-int8 (fixed, int8): weight memory fell -75.0% but energy did NOT fall significantly.
* P-int4 (fixed, int4): energy INCREASED significantly — +548.8% energy/query (95% CI +1.91..+2.13 J); quality -0.295.
* P-int4 (fixed, int4): weight memory fell -87.5% but energy did NOT fall significantly.
* P-int4 (fixed, int4): answer quality fell significantly (quality -0.295).

## Per-category breakdown

| condition | category | energy_j_per_query_mean | generated_tokens_total_mean | quality_mean | fallback_rate |
|---|---|---|---|---|---|
| P-fp32 | explanatory | 0.3595 | 164 | 1 | 0 |
| P-fp32 | high_risk | 0.3638 | 161.4 | 1 | 0 |
| P-fp32 | multi_step | 0.4144 | 187.2 | 1 | 0 |
| P-fp32 | simple | 0.3429 | 158.4 | 1 | 0 |
| P-fp32 | uncertain | 0.3628 | 163.7 | 1 | 0 |
| P-fp16 | explanatory | 5.499 | 164 | 1 | 0 |
| P-fp16 | high_risk | 5.66 | 161.4 | 1 | 0 |
| P-fp16 | multi_step | 5.903 | 187.2 | 1 | 0 |
| P-fp16 | simple | 5.096 | 158.4 | 1 | 0 |
| P-fp16 | uncertain | 5.171 | 163.7 | 1 | 0 |
| P-bf16 | explanatory | 0.3688 | 164 | 1 | 0 |
| P-bf16 | high_risk | 0.3644 | 161.4 | 1 | 0 |
| P-bf16 | multi_step | 0.4055 | 187.2 | 1 | 0 |
| P-bf16 | simple | 0.3306 | 158.4 | 1 | 0 |
| P-bf16 | uncertain | 0.357 | 163.7 | 1 | 0 |
| P-int8 | explanatory | 2.256 | 164 | 1 | 0 |
| P-int8 | high_risk | 2.468 | 161.4 | 1 | 0 |
| P-int8 | multi_step | 2.716 | 199.2 | 1 | 0 |
| P-int8 | simple | 2.133 | 158.4 | 1 | 0 |
| P-int8 | uncertain | 2.244 | 163.7 | 1 | 0 |
| P-int4 | explanatory | 2.287 | 158.4 | 0.8333 | 0 |
| P-int4 | high_risk | 2.28 | 158.4 | 0.85 | 0 |
| P-int4 | multi_step | 3.068 | 217.2 | 0.8542 | 0 |
| P-int4 | simple | 2.145 | 153.8 | 0.2 | 0 |
| P-int4 | uncertain | 2.191 | 160.7 | 0.8889 | 0 |
