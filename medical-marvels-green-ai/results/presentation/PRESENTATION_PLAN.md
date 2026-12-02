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

## Live energy panel on the demo page (built 2 Dec 2026)
- Under the chat: energy used this conversation (big), percent saved vs "every question in Thinking mode", and an
  illustrative data center projection (lb of CO2 per day). Updates after every answer; "New conversation" resets it.
- Example questions (5 Direct, 5 Thinking) sit in a folded "Example questions" list under the message box.
- **Smart plug hookup (to do with Home Assistant):** the bridge's `done` event should include `pc_energy_wh` (whole-PC Wh
  for that answer, from the plug's power readings over the answer's time window). The page then uses it automatically and
  labels it "Measured at the wall (smart plug, whole PC)". The per-answer line already shows "whole-PC energy" when present.
- After the controlled smart-plug test, set `savings.thinkingRatioPc` in `js/demo-config.js` to the measured
  Thinking/Direct whole-PC ratio. Until then the GPU ratio (3.9, 30 Nov test) is used.
- Projection constants (in `js/demo-config.js`): 1,000,000 questions/day, PUE 1.5, 0.81 lb CO2/kWh (U.S. grid, EIA 2023).

## End goal for the fine-tuned model (2 Dec 2026)
At least as accurate as base Qwen3-8B, and less energy in **both** modes:
- Direct mode: Thinking-quality answers, so more questions can skip Thinking.
- Thinking mode: the same answer with shorter, focused reasoning, so even Thinking uses less than base Thinking.
To be shown only after testing on unseen questions (eval gate + "Goal A/B" lines in the report).
