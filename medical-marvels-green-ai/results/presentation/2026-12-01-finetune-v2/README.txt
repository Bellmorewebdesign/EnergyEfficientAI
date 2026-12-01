Fine-tune run v2: qwen3-8b-medquad-v2 (Capo-Bot, NVIDIA GeForce RTX 3080, 1 Dec 2026)
QLoRA on Qwen3-8B, 4-bit NF4; config configs/finetune_qwen3_8b_qlora_v2.json
Data: 4,000 MedQuAD answers, echoed opening question removed, up to 6 whole sentences, demo system prompt.
steps 250, epoch 1.0, train_loss 0.987, eval_loss 0.952 (v2 held-out answers; not comparable to v1's 0.714,
whose targets were shorter 3-sentence answers)
Training energy: 769,668 J = 0.2138 kWh (NVML, GPU only), wall 2,540 s
Peak VRAM: allocated 7.18 GiB, reserved 9.20 GiB of 9.64 GiB
Gradient checks: 250/250 steps ok
Outcome: answered demo questions worse than base qwen3:8b (see 2026-12-01-model-comparison); not deployed.
