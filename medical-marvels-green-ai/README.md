# MediPredict-AI v0.3: Medical Marvels Green AI prototype

> **Research prototype. Not clinically validated. Not a medical device. Not medical advice.**
> It measures whether adaptive reasoning budgets, quantization and a small fine-tuned model
> reduce LLM inference energy without hurting answer quality. Do not use it for any clinical
> decision.

**What's new in v0.3:** a Qwen3-8B experiment on the RTX 3080, run through Ollama. It compares
quick (`think: false`), thinking (`think: true`) and automatic routing on the same weights, with
measured GPU energy. It also adds a 4-bit QLoRA fine-tune of Qwen3-8B on MedQuAD in
non-thinking format, exported as a separate Ollama model. **Runbook with exact commands:
[`QWEN3_ROUTING.md`](QWEN3_ROUTING.md).** The existing 20-question Qwen2.5-7B baseline is
registered as a protected hold-out set and kept out of training and router development.

**v0.2:** a real local model (Qwen2.5-Instruct) LoRA fine-tuned on the public
**MedQuAD** dataset. Training and deployment both run on one PC with an **RTX 3080**. v0.1 used a
mock model only and did no training. The mock model is still the default, so the test suite and
the pipeline logic run anywhere.

## Architecture

| # | Component | Module |
|---|---|---|
| 1 | Query complexity estimator (feature-weighted heuristic) | `medipredict/complexity.py` |
| 2 | Transparent clinical-risk **test** classifier (named regex rules) | `medipredict/risk.py` |
| 3 | Adaptive reasoning-budget selector | `medipredict/budget.py` |
| 4 | Single-model inference interface (mock or local HF model) | `medipredict/models/` |
| 5 | Precision configuration (fp32/bf16/fp16/int8/int4) | `medipredict/quantization.py` |
| 6 | Lightweight output verification + retry/fallback | `medipredict/verification.py`, `pipeline.py` |
| 7 | Energy, latency, token and memory measurement | `medipredict/measurement.py` |
| 8 | MedQuAD preparation + LoRA fine-tuning (v0.2) | `medipredict/finetune/` |

Training and inference build prompts with the same code (`medipredict/prompting.py`). Each
training example carries a budget hint ("Answer in under about N words"), and its answer is
trimmed to fit that hint. The fine-tuned model therefore learns to follow the budget the
adaptive selector picks, which is what lets adaptive budgets change a real model's output
length.

**Privacy:**
- Prompts and outputs never leave the PC. Outbound network is blocked while the pipeline runs
  and during the training loop.
- The network is used only for the one-time downloads: base model weights and MedQuAD.
- MedQuAD is public NIH consumer-health Q&A with no patient data. The 22 test prompts are
  synthetic.

---

## Quick start: mock model (any machine, CPU only)

```bash
cd medical-marvels-green-ai
```

```bash
pip install -r requirements.txt
```

```bash
python -m pytest -q
```

```bash
python scripts/run_experiment.py --out results/mock_A-D
```

---

## Setup on the RTX 3080 PC (training and deployment)

Tested code paths: Linux. They are written to also run on Windows: no `/proc`, `resource` or
fork-based data loading is required. The commands below work in bash or PowerShell; on Windows
use `python` and `\` in paths where needed.

**1. Environment.** Use Python 3.10–3.12 and a recent NVIDIA driver.

```bash
python -m venv .venv
```

Activate it with `source .venv/bin/activate` (Linux) or `.venv\Scripts\activate` (Windows).

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu124
```

```bash
pip install -r requirements-train.txt
```

```bash
python -c "import torch; print(torch.cuda.get_device_name(0), torch.cuda.is_bf16_supported())"
```

The last command should print `NVIDIA GeForce RTX 3080 True`.

**2. Download MedQuAD once** (CC BY 4.0, Ben Abacha & Demner-Fushman 2019):

```bash
git clone https://github.com/abachaa/MedQuAD external/MedQuAD
```

**3. Prepare the data.** This step runs on the CPU. It cleans the data, drops the subsets whose
answers were removed for copyright, de-duplicates, removes questions close to our evaluation
prompts, splits by source document, and trims each answer to its budget.

```bash
python scripts/prepare_medquad.py --config configs/finetune_qwen05b_medquad.json
```

Output goes to `data/prepared/medquad/`, with counts in `data_card.json`. Held-out evaluation
prompts are written to `medquad_eval_prompts.json`.

**4. Fine-tune with LoRA on the 3080.** First do a quick sanity run of a few minutes:

```bash
python scripts/train.py --config configs/finetune_qwen05b_medquad.json --max-steps 30 --max-train 500 --output-dir runs/sanity
```

Then the full run, one epoch:

```bash
python scripts/train.py --config configs/finetune_qwen05b_medquad.json
```

- The base model downloads once on the first run.
- `runs/qwen05b-medquad-lora/training_summary.json` records losses and **measured training
  energy** from NVML, labeled.
- Larger option: `configs/finetune_qwen15b_medquad.json` (Qwen2.5-1.5B). If that runs out of
  memory, set `"qlora_4bit": true`.

**5. Merge the adapter** into a standalone local model folder, used for deployment:

```bash
python scripts/merge_adapter.py --config configs/finetune_qwen05b_medquad.json
```

The merged model is written to `models/medipredict-qwen2.5-0.5b-medquad/`.

**6. Deploy on the same PC.** This runs offline, on the GPU:

```bash
python scripts/infer.py --config configs/hf_medipredict_ft.json "What are the symptoms of glaucoma?"
```

**7. Measure base vs. fine-tuned**, conditions A–D, with energy measured by NVML. Run it on the
synthetic prompts and on the held-out MedQuAD prompts:

```bash
python scripts/run_experiment.py --config configs/hf_qwen05b.json --experiment configs/experiment_gpu.json --out results/gpu_base_synthetic
```

```bash
python scripts/run_experiment.py --config configs/hf_medipredict_ft.json --experiment configs/experiment_gpu.json --out results/gpu_ft_synthetic
```

```bash
python scripts/run_experiment.py --config configs/hf_qwen05b.json --experiment configs/experiment_gpu.json --prompts data/prepared/medquad/medquad_eval_prompts.json --out results/gpu_base_medquad
```

```bash
python scripts/run_experiment.py --config configs/hf_medipredict_ft.json --experiment configs/experiment_gpu.json --prompts data/prepared/medquad/medquad_eval_prompts.json --out results/gpu_ft_medquad
```

```bash
python scripts/compare_runs.py results/gpu_base_medquad results/gpu_ft_medquad --training-summary runs/qwen05b-medquad-lora/training_summary.json --out results/base_vs_ft_medquad.csv
```

`compare_runs.py` reports per-condition changes. It also reports a **break-even query count**:
how many queries the per-query energy saving needs to pay back the one-off training energy.

Close other GPU workloads (games, browsers with GPU acceleration) while measuring. The NVML
counter covers the whole GPU.

### Precision support on the RTX 3080

| precision | How it runs |
|---|---|
| bf16 | native on Ampere; **standard precision for GPU configs** |
| fp16 | native |
| int8 / int4 | `bitsandbytes` (LLM.int8 / NF4). Fewer bytes of weights, but often *slower* for small models. Measure it, don't assume it. |
| fp32 | supported, mainly as a reference |

If you request a precision that isn't available, the pipeline runs at the standard precision and
records `precision_supported=False` in the CSV.

### Energy measurement

| Source | Label | Notes |
|---|---|---|
| NVIDIA NVML GPU energy counter | `measured` | RTX 3080 supported; needs `nvidia-ml-py` |
| Intel/AMD RAPL (Linux `/sys/class/powercap`) | `measured` | CPU package; often needs read permission |
| CPU-time × assumed W/core | `estimated` | fallback only; **excludes GPU energy** |
| none | `unsupported` | energy left empty, never zero |

On Windows, RAPL isn't readable, so energy is GPU-only (NVML). That is fine for GPU inference,
but the CPU share is not counted.

---

## Scripts

| Script | Purpose |
|---|---|
| `scripts/prepare_medquad.py` | MedQuAD → budget-tagged train/val/test JSONL + held-out eval prompts |
| `scripts/train.py` | LoRA fine-tune with measured training energy |
| `scripts/merge_adapter.py` | merge LoRA → standalone local model folder |
| `scripts/infer.py` | one query through the full pipeline, with diagnostics |
| `scripts/run_experiment.py` | A–D (or precision sweep) → CSV + report |
| `scripts/compare_runs.py` | base vs. fine-tuned + training-energy break-even |
| `scripts/calibrate_router.py` | fit complexity-tier thresholds (no model weights involved) |

## Conditions (`configs/experiment.json` for the mock, `configs/experiment_gpu.json` for the GPU)

| | Budget | Precision | Verification |
|---|---|---|---|
| A | fixed 256 | standard (fp32 mock / bf16 GPU) | high-risk/uncertain only (safety floor) |
| B | adaptive 64/160/288, conservative 352 | standard | high-risk/uncertain only |
| C | fixed 256 | int8 | high-risk/uncertain only |
| D | adaptive | int8 | **all queries** |

## Quality metrics

- **Synthetic prompts:** key-fact recall.
- **MedQuAD held-out prompts:** ROUGE-L F1 against the NIH reference answer.

Both are crude, transparent proxies. Neither one assesses clinical correctness or safety.

## Layout

```
medipredict/           source package (finetune/ = v0.2 data prep + LoRA training)
configs/               pipeline, experiment and fine-tuning configs (JSON)
data/                  synthetic test & calibration prompts, mock-model knowledge
scripts/               see table above
tests/                 pytest suite (incl. tiny-model train→merge→deploy smoke test)
results/               committed mock-model experiment outputs (v0.1)
REPORT.md              findings, limitations, failed optimizations
external/ runs/ models/ data/prepared/   created on the PC; git-ignored
```

## Attribution

MedQuAD: Asma Ben Abacha and Dina Demner-Fushman, "A Question-Entailment Approach to Question
Answering", BMC Bioinformatics 20, 511 (2019). The dataset is licensed CC BY 4.0. The
fine-tuned weights are a derivative of the base model, so the base model's license
(Qwen2.5: Apache-2.0) also applies to them.
