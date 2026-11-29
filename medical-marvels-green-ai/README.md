# MediPredict-AI v0.1: Medical Marvels Green AI prototype

> **Research prototype. Not clinically validated. Not a medical device. Not medical advice.**
> It exists to measure whether adaptive reasoning budgets and quantization reduce LLM
> inference energy without hurting answer quality. Do not use it for any clinical decision.

A small Python prototype that runs locally. It sends each query through:

| # | Component | Module |
|---|---|---|
| 1 | Query complexity estimator (feature-weighted heuristic) | `medipredict/complexity.py` |
| 2 | Transparent clinical-risk **test** classifier (named regex rules) | `medipredict/risk.py` |
| 3 | Adaptive reasoning-budget selector | `medipredict/budget.py` |
| 4 | Single-model inference interface (mock + optional local HF model) | `medipredict/models/` |
| 5 | Optional quantization / precision configuration | `medipredict/quantization.py` |
| 6 | Lightweight output verification + retry/fallback | `medipredict/verification.py`, `pipeline.py` |
| 7 | Energy, latency, token and memory measurement | `medipredict/measurement.py` |

Everything runs on your machine. While the pipeline runs, `medipredict/local_only.py` blocks
outbound socket connections, so prompts and outputs can't leave it. The test
prompts are synthetic and contain no patient data. No model is trained or fine-tuned.

## Installation

Python 3.10 or newer. The core (mock model) needs only **numpy**, and the tests need **pytest**.

```bash
cd medical-marvels-green-ai
```

```bash
python -m venv .venv && source .venv/bin/activate
```

```bash
pip install -r requirements.txt
```

### Optional: a real small open-weight model

```bash
pip install -r requirements-hf.txt
```

This is the only step that uses the network, a one-time weight download done outside the pipeline:

```bash
huggingface-cli download Qwen/Qwen2.5-0.5B-Instruct
```

After that, inference loads the weights with `local_files_only=True` and runs offline. You can
use any small causal LM: set `model.hf.model_id` in `configs/hf_qwen05b.json`.

What each precision needs:

| precision | CPU | CUDA GPU |
|---|---|---|
| fp32 | yes | yes |
| bf16 | yes (fast only with hardware bf16) | yes |
| fp16 | no | yes |
| int8 | torch dynamic quantization | needs `bitsandbytes` |
| int4 | no | needs `bitsandbytes` |

If you request a precision the hardware doesn't support, the pipeline doesn't hide it. It runs
at the standard precision and writes `precision_supported=False` and the precision it actually
used into the CSV.

### Energy measurement

| Source | Label in CSV | Requirement |
|---|---|---|
| Intel/AMD RAPL (`/sys/class/powercap`) | `measured` | Linux, readable counters (often root only: `sudo chmod a+r /sys/class/powercap/intel-rapl:*/energy_uj`) |
| NVIDIA NVML energy counter | `measured` | `pip install nvidia-ml-py`, Volta or newer GPU |
| CPU-time × assumed W/core | `estimated` | always available (configurable in `measurement`) |
| none | `unsupported` (energy left empty) | `estimate_when_unmeasured: false` |

RAPL measures the whole CPU package, so it includes other processes. Close other workloads
before measuring.

## Usage

**"Training" (router calibration only).** No language model is trained or fine-tuned. This step
fits the two complexity-tier thresholds on `data/calibration_prompts.json`, which is a separate
set from the evaluation prompts, and writes them to `configs/calibrated_thresholds.json`.

```bash
python scripts/train.py
```

**Inference** on a single query, with full diagnostics:

```bash
python scripts/infer.py "What are the warning signs of a stroke?"
```

```bash
python scripts/infer.py --mode fixed --precision int8 --verify "Which organ produces insulin?"
```

```bash
python scripts/infer.py --config configs/hf_qwen05b.json "Explain how vaccines work."
```

**Reproducible experiment**, conditions A–D (about 1.5 min on 4 CPUs with the mock model):

```bash
python scripts/run_experiment.py --out results/mock_A-D
```

```bash
python scripts/run_experiment.py --experiment configs/precision_sweep.json --out results/mock_precision_sweep
```

```bash
python scripts/run_experiment.py --config configs/tight_budget.json --repeats 3 --out results/mock_tight_budget
```

```bash
python scripts/run_experiment.py --config configs/hf_qwen05b.json --out results/hf_qwen05b
```

Each run writes these files to its output folder:

- `results.csv`: one row per query, with condition, complexity, risk, budget, precision, verification, tokens, latency, CPU time, energy and its label, memory, and quality
- `summary.csv`, `summary_by_category.csv`
- `comparisons_vs_A.csv`: paired bootstrap 95% confidence intervals against the baseline
- `experiment_log.jsonl`: full detail for every query, including the output text
- `run_metadata.json`: config snapshot and environment
- `report.md`: findings generated automatically

**Tests:**

```bash
python -m pytest -q
```

## Experimental conditions (`configs/experiment.json`)

| | Budget | Precision | Verification |
|---|---|---|---|
| A | fixed 256 | fp32 | high-risk/uncertain only (safety floor) |
| B | adaptive 64/160/288, conservative 352 | fp32 | high-risk/uncertain only |
| C | fixed 256 | int8 | high-risk/uncertain only |
| D | adaptive | int8 | **all queries** |

**Safety floor:** in every condition, high-risk or uncertain queries are always verified and
always get a safety notice. In adaptive mode they also get the conservative (largest) budget.

## Layout

```
medipredict/        source package
configs/            pipeline + experiment configs (JSON)
data/               synthetic test prompts, calibration prompts, mock-model knowledge
scripts/            train.py (calibration), infer.py, run_experiment.py
tests/              pytest suite (budget, risk, verification, fallback, measurement, experiment)
results/            committed experiment outputs from the reference run
REPORT.md           concise findings, limitations and failed optimizations
```
