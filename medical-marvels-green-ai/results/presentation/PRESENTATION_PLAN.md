# Presentation flow (agreed 1 Dec 2026)

1. **Present the solutions**: fine-tuning, selective routing, idle power management, cooling design (and compression as background).
2. **Explain how we implemented some of them**: what we built on the remote PC, and what we measured.
3. **Share the results**: our model vs the base, covering accuracy (more accurate or the same), power drawn, and efficiency.
   Only numbers from controlled tests go on slides (see results/presentation/*).
4. **Then share the website URL** (energyefficientai.org) so people can try the demo themselves.

## Website support for this flow
- The demo page carries a short side note: "We used compression, routing, ... to make this model ___".
  Every blank is filled only with a measured result; until then it says results are coming.
- Numbers to fill in as they're measured:
  - [ ] accuracy vs base qwen3:8b (eval set, judge + blind human grading)
  - [ ] GPU Wh per answer, tuned Direct vs base Thinking
  - [ ] whole-PC Wh from the smart plug (thinking vs non-thinking, idle vs asleep)
  - [x] Direct vs Thinking GPU energy, 30 Nov: 0.049 vs 0.191 Wh median (same 20 questions)
