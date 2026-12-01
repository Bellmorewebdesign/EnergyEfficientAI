MediPredict tests through November 30, 2026

Included raw files
- Qwen3:8b quick/thinking mode benchmark CSV.
- Qwen2.5:7b benchmark CSV. A second uploaded copy was byte-identical and is omitted.
- GPU memory probe terminal output.
- Three Home Assistant smart-plug screenshots.

Results reported in chat, without raw machine files available here
- Qwen3-8B QLoRA smoke training: 20 steps; 200 train examples; 300 evaluation examples; 43,646,976 trainable parameters; runtime 158.2 s; training loss 1.3; eval loss 1.3230333; NVML GPU energy 0.0135 kWh (13.5 Wh). Adapter saved on Capo-Bot at runs/qwen3-smoke/adapter. Whole-PC training energy was not measured.
- 4-bit inference with that adapter, question 'Which organ produces insulin? Answer in one sentence.': correct answer, pancreas; 250 generated tokens including thinking; 22.8816 s latency; NVML GPU energy 2556.652 J (0.71018 Wh). The CLI JSON was pasted in chat but is unavailable as a standalone original file.
- Earlier Qwen2.5:7b short-prompt HTTP tests: 2 simultaneous requests at 1.368101 and 0.773325 s; 7 simultaneous requests at 1.365813, 2.554773, 3.150672, 0.773100, 3.745384, 1.959456, and 4.338286 s. All HTTP 200. Responses were discarded.
- Home Assistant setup snapshots showed 91.7 W, then 63.3 W. These were observed displays with workload unspecified. During S3 sleep the plug displayed 0.0 W, current 0.00 A, voltage 120.7 V, cumulative 0.050 kWh. The 0.050 kWh value covers the plug's session and is not the energy of one sleep/wake cycle. It does not establish zero actual standby draw.
- Atlas at 192.168.1.14 successfully woke Capo-Bot at 192.168.1.147 using a Wake-on-LAN packet. A later cycle yielded a working interactive SSH session. No measured wake-to-answer latency yet.
- Deep S3 suspend log from an earlier test showed entry at 20:49:49 and resume at 20:54:46 local time, a 4m57s interval; that earlier wake used the physical button. The later Wake-on-LAN test was reported successful.
- s2idle attempts failed immediately with amdgpu error -22.

Scope and interpretation
- GPU energy comes from NVML. Smart-plug power is whole-PC AC wall power.
- Qwen3 mode CSV and Qwen2.5 CSV are prior tests; they do not by themselves measure the smoke fine-tuned adapter.
- Accuracy, full training artifacts, Home Assistant database, sleep/wake logs, and continuous smart-plug history remain on the user's machines or require further measurement. This ZIP contains the files available in this chat workspace plus the explicitly identified chat results.
