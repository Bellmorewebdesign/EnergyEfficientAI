# Qwen3-8B quick vs thinking routing: runbook for Capo-Bot

> **Research prototype. Not clinically validated. Not medical advice.**

**Research question:** can automatic routing between quick (`think: false`) and thinking
(`think: true`) modes reduce GPU energy per answer while preserving accuracy on medical
education questions?

**Machine:** Capo-Bot, an Ubuntu PC with one RTX 3080 (10 GB). Every command below runs there,
in `medical-marvels-green-ai/`, inside the project venv. Prompts and answers go only to the local
Ollama server. The internet is used only for the one-time downloads: the Qwen3-8B weights,
MedQuAD, MedMCQA and llama.cpp.

## What was and wasn't tested before handing this over

The build environment had **no GPU, no Ollama and no Hugging Face access**, so everything was
tested on CPU with stand-ins:

| Piece | How it was tested | Not tested |
|---|---|---|
| Ollama client and benchmark (fresh chats, `think` field, identical options, timing, flags, no reasoning text saved) | A fake Ollama server that streams like the real one: thinking chunks, inline `<think>` tags split across chunks, truncation, errors | Real Ollama or Qwen3 behaviour, real timings |
| GPU energy | A fake `nvidia-smi` power stream; the "unavailable" label | **The NVML energy counter on a real RTX 3080**. Watt-hours have never been measured. |
| Qwen3 chat formatting for training | A tiny random Qwen3-architecture model with a template that mimics Qwen3's thinking switch. On the PC, `check_qwen3_template()` checks the **real** template and stops if it doesn't match. | The real Qwen3 template, until your first run |
| Fine-tuner | 2 CPU training steps on the tiny model in Qwen3 non-thinking format. The 4-bit preparation was tested on CPU with a stand-in 4-bit parameter and with real Qwen3-8B shapes on the meta device. | **4-bit QLoRA (bitsandbytes), paged 8-bit AdamW, GPU memory use, the 8B model**. None of these ran. |
| Router | Fitting, leave-one-out validation, refusal to fit on the baseline set, decision reasons; synthetic results | Results on real Qwen3 answers |
| HF direct vs thinking (`hf_local.py`, `hf_mode_compare.py`) | Tiny Qwen3-architecture model with a real LoRA adapter on CPU: explicit `enable_thinking` False/True, the router choosing the mode before encoding, reasoning split from the answer (with `<think>` tags as special or ordinary tokens), detection of `<think>` content in direct mode, and the adapter changing outputs | **The real Qwen3-8B + adapter in 4-bit on the GPU, real thinking output, NVML energy** |
| Ollama export | Modelfile generation (only FROM replaced; template kept); refusal to overwrite `qwen3:8b`; dry run | Merge, GGUF conversion, quantization, `ollama create` |

Treat the first run of each GPU step as its real test.

---

## 0. One-time setup

Get the code:

```bash
git clone https://github.com/Bellmorewebdesign/EnergyEfficentAi ~/EnergyEfficentAi
```

```bash
cd ~/EnergyEfficentAi
```

```bash
git checkout claude/nifty-galileo-lks016
```

```bash
cd medical-marvels-green-ai
```

Create the venv and install:

```bash
python3 -m venv .venv
```

```bash
source .venv/bin/activate
```

```bash
pip install torch
```

```bash
pip install -r requirements-train.txt
```

```bash
python -c "import torch, bitsandbytes; print(torch.cuda.get_device_name(0), torch.cuda.is_bf16_supported())"
```

Check Ollama (the `think` field needs Ollama 0.9 or newer) and pull the base model:

```bash
ollama --version
```

```bash
ollama pull qwen3:8b
```

Confirm the GPU energy counter works. This prints `measured: NVML energy counter` if it does:

```bash
python -c "from medipredict.thinking.gpu import GpuEnergyMeter as M; print(M().info())"
```

### Protect the Qwen2.5-7B baseline (do this before anything else)

Point this at your existing 20-question baseline file: .json, .jsonl, .csv or .txt, with the
question field auto-detected. The file is copied **byte for byte**, checksummed and
fingerprinted. Data prep, router development and every benchmark on it check the fingerprints.
The original file is never modified.

```bash
python scripts/register_holdout.py /path/to/your/qwen25_7b_baseline_file.json --name qwen25_7b_baseline
```

Commit `data/holdout/qwen25_7b_baseline/` so the baseline stays preserved in git. If the file
has answer keys (`answer_letter` + `choices`, `key_facts`, or `reference_answer`), they're used
for grading. Otherwise grade blind; see step 1.

---

## 1. Evaluate Qwen3 before training: quick vs thinking on the 20 baseline questions

```bash
python scripts/qwen3_benchmark.py --holdout data/holdout/qwen25_7b_baseline/manifest.json --conditions quick,thinking --out results/qwen3/base_holdout_modes
```

How the run is set up:
- Each request is a **fresh chat**: system prompt plus one question.
- Both modes get the same system instruction (answer in at most three sentences), the same
  prompt, the same sampling (`temperature 0.6, top_p 0.95, top_k 20, seed 42`) and the same
  output cap (`num_predict 4096`, which includes thinking tokens). Only `think` differs. All of
  this is in `configs/qwen3_benchmark.json`.
- The run does 3 repeats, with the conditions interleaved in a seeded random order. It warms
  up first and measures idle GPU power.

Per answer, `results.csv` records:
- the final visible answer;
- whether thinking was observed, and how (the thinking field or inline tags);
- output tokens;
- time to first visible answer, and total time;
- stop reason;
- GPU Wh and how it was obtained (`measured: NVML energy counter`, or labeled
  estimates / `unavailable`);
- flags: `missing_answer`, `truncated`, `over_3_sentences`, `thinking_when_off`,
  `no_thinking_when_on`, `error`.

**Reasoning text is discarded as it streams and never written to disk.** Only its character
count is kept.

Grade blind. The sheet hides which mode produced each answer:

```bash
python scripts/qwen3_grade.py export results/qwen3/base_holdout_modes
```

Fill in `results/qwen3/base_holdout_modes/grading_sheet.csv` with correct, partial or
incorrect, then import:

```bash
python scripts/qwen3_grade.py import results/qwen3/base_holdout_modes
```

---

## 2. Router development (separate questions) and the router experiment

Build the router-dev and reasoning-check sets from MedMCQA (answer-keyed multiple-choice
questions). Anything overlapping the baseline is dropped:

```bash
python scripts/prepare_router_dev.py --holdout data/holdout/qwen25_7b_baseline/manifest.json
```

Run both modes on the dev set:

```bash
python scripts/qwen3_benchmark.py --questions data/router_dev/router_dev.json --conditions quick,thinking --out results/qwen3/base_router_dev
```

Fit the explainable rule. It refuses to fit on the baseline set. It writes
`configs/router_rule.json` and `results/qwen3/base_router_dev/router_fit.md`, which includes a
leave-one-out estimate:

```bash
python scripts/qwen3_router_fit.py results/qwen3/base_router_dev
```

The router experiment runs on the baseline questions with the same `qwen3:8b` weights:
always quick vs always thinking vs auto. Routing time sits inside the measured energy and
timing window.

```bash
python scripts/qwen3_benchmark.py --holdout data/holdout/qwen25_7b_baseline/manifest.json --conditions quick,thinking,auto --out results/qwen3/base_holdout_router
```

```bash
python scripts/qwen3_grade.py export results/qwen3/base_holdout_router
```

Grade the sheet, then import:

```bash
python scripts/qwen3_grade.py import results/qwen3/base_holdout_router
```

`report.md` lists every question where **thinking used more energy and was still not fully
correct**, every question where quick beat thinking, and every routing decision with its
reason.

Also record the reasoning-check baseline, used later to catch loss of reasoning after tuning:

```bash
python scripts/qwen3_benchmark.py --questions data/router_dev/reasoning_check.json --conditions quick,thinking --out results/qwen3/base_reasoning_check
```

---

## 3. Training smoke test (short)

Free the GPU, get the data and prepare it. Data prep refuses to run unless the baseline is
registered, and excludes the baseline, router-dev and reasoning-check questions:

```bash
ollama stop qwen3:8b
```

```bash
git clone https://github.com/abachaa/MedQuAD external/MedQuAD
```

```bash
python scripts/prepare_medquad.py --config configs/finetune_qwen3_8b_qlora.json
```

Measure real GPU memory before claiming the model fits. The probe runs 3 complete optimizer
steps (16 accumulation micro-batches each, plus the paged 8-bit AdamW step) on the longest
examples. It prints VRAM after each stage and checks that:
- only LoRA adapters are trainable, in FP32;
- the base is frozen;
- the embedding and output head stay in BF16;
- every adapter gets finite, nonzero gradients.

It exits with code 1 if any check fails. Results go to `runs/memory_probe/memory_probe.json`.

```bash
python scripts/gpu_memory_probe.py --config configs/finetune_qwen3_8b_qlora.json
```

If headroom is under ~500 MiB, rerun the probe with a shorter sequence. If that fits, set the
same `max_seq_len` in the config. Lowering LoRA `r` also helps.

```bash
python scripts/gpu_memory_probe.py --config configs/finetune_qwen3_8b_qlora.json --seq-len 384
```

Short training smoke test (20 optimizer steps on 200 examples):

```bash
python scripts/train.py --config configs/finetune_qwen3_8b_qlora.json --max-steps 20 --max-train 200 --output-dir runs/qwen3-smoke
```

Check `runs/qwen3-smoke/training_summary.json`. It should contain
`chat_template_check.full_turn_matches: true`, `peak_vram_during_training`, a falling loss, and
`training_energy` with its label.

### 3b. Check both thinking modes with the adapter (Hugging Face backend, on the 3080)

`medipredict/models/hf_local.py` calls Qwen3's chat template with an explicit
`enable_thinking` flag: `False` for direct mode and `True` for thinking mode. It uses the same
system prompt the adapter was trained with. The router picks the mode before the prompt is
encoded. The result records the mode, the reason, the thinking-token count and whether any
`<think>` content was generated. Reasoning text is removed from the answer.

The model loads in 4-bit NF4 with the adapter unmerged, exactly as trained. A BF16 Qwen3-8B
doesn't fit in 10 GB.

Run the same adapter on the same question in both modes. Each mode gets the same cap and
sampling, with mode order alternating over 3 repeats. Per answer you get generated tokens
(thinking vs answer), latency and NVML GPU energy. The script exits with code 1 if direct mode
produces any `<think>` content.

```bash
ollama stop qwen3:8b
```

```bash
python scripts/hf_mode_compare.py --adapter runs/qwen3-smoke/adapter --out results/qwen3/hf_modes_smoke
```

One question routed automatically:

```bash
python scripts/infer.py --config configs/hf_qwen3_8b_adapter.json --adapter runs/qwen3-smoke/adapter --think-mode auto "Explain why loop diuretics can cause low potassium levels."
```

**The 20-step smoke adapter only checks that the code works.** It trained for 20 optimizer steps
on 200 examples. It is not a trained medical model and its answers say nothing about medical
quality. The comparison report labels every adapter from its own `training_summary.json`. No
adapter from this project is clinically validated.

## 4. Real run

```bash
ollama stop qwen3:8b
```

```bash
python scripts/train.py --config configs/finetune_qwen3_8b_qlora.json
```

The run is one epoch with batch size 1 × 16 gradient accumulation, saving to
`runs/qwen3-8b-medquad-qlora/`. Training energy comes from NVML and is labeled.

**Why non-thinking format:** MedQuAD has question-and-answer pairs but no reasoning. Training
them as thinking-mode turns would teach the model to produce empty or invented reasoning. So
every example uses Qwen3's chat template with `enable_thinking=False`: an empty `<think></think>`
block, then the answer trimmed to three sentences. This is exactly what Ollama serves when
`think: false`. Thinking mode gets no direct training, but it shares the weights, so step 6
checks it.

## 5. Export the adapter as a new Ollama model (original `qwen3:8b` kept)

Build llama.cpp's quantizer once. The CPU build is enough for converting and quantizing.

```bash
git clone https://github.com/ggml-org/llama.cpp ~/llama.cpp
```

```bash
cmake -S ~/llama.cpp -B ~/llama.cpp/build
```

```bash
cmake --build ~/llama.cpp/build --target llama-quantize -j
```

Give the converter its own venv, so its pinned requirements don't touch the training venv:

```bash
python3 -m venv ~/llama.cpp/.venv
```

```bash
~/llama.cpp/.venv/bin/pip install -r ~/llama.cpp/requirements/requirements-convert_hf_to_gguf.txt
```

Before exporting, check free RAM and disk. The CPU merge needs about 17 GB of free RAM;
intermediate files need about 40 GB of disk.

```bash
free -g
```

```bash
df -h .
```

Export:

```bash
python scripts/export_to_ollama.py --config configs/finetune_qwen3_8b_qlora.json --llama-cpp ~/llama.cpp --convert-python ~/llama.cpp/.venv/bin/python
```

```bash
ollama list
```

`ollama list` should show both `qwen3:8b` and `medipredict-qwen3-8b-medquad`.

The export merges the LoRA into bf16 Qwen3-8B, converts it to GGUF and quantizes to
**Q4_K_M**, the same quantization as `qwen3:8b`. It then creates the new model from a Modelfile
copied from `qwen3:8b` with only the FROM line changed, so the chat template and `think`
support carry over. It stops with an error if the new model doesn't report the `thinking`
capability.

## 6. Rerun the benchmark with the tuned model

Router experiment on the baseline questions, using the router rule fitted on the base model's
dev set:

```bash
python scripts/qwen3_benchmark.py --holdout data/holdout/qwen25_7b_baseline/manifest.json --conditions quick,thinking,auto --model medipredict-qwen3-8b-medquad --out results/qwen3/ft_holdout_router
```

Reasoning check in both modes (auto-graded multiple-choice):

```bash
python scripts/qwen3_benchmark.py --questions data/router_dev/reasoning_check.json --conditions quick,thinking --model medipredict-qwen3-8b-medquad --out results/qwen3/ft_reasoning_check
```

Compare before vs after. This flags a thinking-mode accuracy drop, reasoning appearing less
often, more truncation, or reasoning leaking into quick mode:

```bash
python scripts/qwen3_compare.py results/qwen3/base_reasoning_check results/qwen3/ft_reasoning_check
```

Grade base and tuned answers in one shared blind sheet, then compare:

```bash
python scripts/qwen3_grade.py export results/qwen3/base_holdout_router --also results/qwen3/ft_holdout_router --sheet results/qwen3/holdout_router_grading_sheet.csv
```

```bash
python scripts/qwen3_grade.py import results/qwen3/base_holdout_router --also results/qwen3/ft_holdout_router --sheet results/qwen3/holdout_router_grading_sheet.csv
```

```bash
python scripts/qwen3_compare.py results/qwen3/base_holdout_router results/qwen3/ft_holdout_router
```

The router rule was fitted on the base model. To test a rule fitted on the tuned model, rerun
step 2's dev benchmark with `--model medipredict-qwen3-8b-medquad` and fit to a new file with
`--out configs/router_rule_ft.json`. Then pass `--router-rule configs/router_rule_ft.json`.

---

## Reading the results honestly

- **Energy:**
  - Energy is the whole GPU's energy during each answer window, idle draw included.
    `energy_wh_above_idle` subtracts the idle power measured before the run.
  - Close other GPU programs, and run under similar thermal conditions.
- **Tokens:** `output_tokens` counts thinking tokens too. Fewer tokens don't by themselves
  prove less energy; only the energy columns do.
- **Time to first visible answer:** in thinking mode, the visible answer starts only after
  reasoning ends.
- **Accuracy:**
  - With 20 questions, one question is 5 points of accuracy.
  - Report the grades as they are, including questions where thinking cost more and was still
    wrong.
  - The router's leave-one-out estimate is the realistic one; in-sample numbers are
    optimistic.
- **Quantization mismatch:** the QLoRA adapter is trained on an NF4 base, then merged into
  bf16 and requantized to Q4_K_M. Small differences from that mismatch are expected.
