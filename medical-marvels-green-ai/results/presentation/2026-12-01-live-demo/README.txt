Live end-to-end chat test, 1 Dec 2026 (about 05:35 UTC)
Path: website demo page (branch build, served under https://energyefficientai.org in headless Chromium)
      -> https://api.energyefficientai.org (Cloudflare Tunnel) -> Atlas gateway -> Capo-Bot bridge -> Ollama
Model: medipredict-qwen3-8b-medquad-4k (Qwen3-8B + QLoRA on 4,000 MedQuAD examples, Q4_K_M)
Router: v0.3 hand-set rule (Thinking if >= 2 reasoning cues or >= 2 numbers). One conversation, 4 questions.

Q  Mode      Question                                   First word  Total (browser)  Tokens  GPU energy
1  Direct    What is hypertension? (model cold, loaded)   2.22 s      2.72 s           58      n/a (answer shorter than two 0.5 s GPU samples; avg ~73 W shown)
2  Direct    What are its common symptoms? (follow-up)    0.41 s      0.85 s           50      n/a (avg ~89 W shown)
3  Thinking  Why does long-term high BP damage kidneys... 4.57 s      5.12 s          519      0.348 Wh, avg 290 W, peak 54 C
4  Thinking  Why ACE inhibitor for both... (follow-up)    3.68 s      4.11 s          407      0.256 Wh, avg 284 W, peak 56 C

Times are measured in the browser from sending the question. "Tokens" is Ollama's eval_count and includes
thinking tokens. No thinking text reached the browser in any answer. Answer quality not scored.
Raw per-question records: live-chat-test.json
