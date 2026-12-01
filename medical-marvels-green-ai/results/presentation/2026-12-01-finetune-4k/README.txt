Fine-tune run: qwen3-8b-medquad-4k (Capo-Bot, NVIDIA GeForce RTX 3080, 1 Dec 2026)
QLoRA on Qwen3-8B, 4-bit NF4, MedQuAD, qwen3_nothink format.
train_examples: 4000   steps: 250   epoch: 1.0   trainable_params: 43,646,976
train loss at step 100: 0.7647
eval_loss: 0.7139 (eval_runtime 35.79 s, 8.383 samples/s)
Training energy: 0.1429 kWh, measured by NVML (GPU only), wall time 1696 s
Peak VRAM during training: allocated 6.669 GiB, device used 8.357 / 9.644 GiB
Per-step time: about 6.4 s/it
Output: runs/qwen3-8b-medquad-4k/{adapter, checkpoints, training_log.jsonl, training_summary.json}
