/* MediPredict Demo chat settings (used on the homepage and demo.html).
 *
 * endpoint   URL the chat sends questions to (HTTPS, with CORS allowing this site).
 *            null = the remote PC isn't connected; the chat says "MediPredict AI demo is offline."
 *            and offers Retry.
 *
 *            Point it at the always-on gateway (medical-marvels-green-ai/server/gateway.py)
 *            through the Cloudflare Tunnel, e.g. "https://demo.example.org/api/chat".
 * statusUrl  Optional. Defaults to the endpoint with /chat replaced by /status. The page reads
 *            it on load and every 20 s: {"state":"ready"|"asleep"|"waking"|"unavailable"}.
 *
 * protocol   "medipredict": the gateway, which passes on our bridge's events
 *            (medical-marvels-green-ai/server/bridge.py) and adds wake status first:
 *              {"type":"status","state":"asleep"}                 deliberately asleep, waking now
 *              {"type":"status","state":"waking","detail":"Powering on","elapsed_s":3}
 *              {"type":"status","state":"ready"}                  AI service can take the prompt
 *              {"type":"error","code":"wake_timeout"|"unavailable"}
 *            POST {messages:[{role,content}...]} -> NDJSON stream, one event per line:
 *              {"type":"ack"}                                     request received
 *              {"type":"queued","position":1}                     waiting for the GPU
 *              {"type":"route","model":"qwen2.5:7b","mode":"thinking",
 *               "options":["direct","thinking"],"reason":"..."}    mode chosen ("direct"/"quick" or "thinking")
 *              {"type":"start"}                                   GPU started answering
 *              {"type":"token","text":"..."}                      answer text
 *              {"type":"idle","samples":[{"t_s":-4,"power_w":38,"gpu_temp_c":44}, ...]}
 *                  optional: readings just before the request, model loaded (t_s < 0)
 *              {"type":"telemetry","t_s":1.2,"power_w":212,"gpu_temp_c":61,"pc_power_w":340,"active_requests":1}
 *                  power_w = GPU power, pc_power_w = whole-PC power (e.g. from a wall meter), optional
 *                  t_s = seconds since the request arrived; active_requests > 1 labels
 *                  readings "whole GPU"
 *              {"type":"done","elapsed_s":4.8,"tokens":212,"active_requests_max":1,
 *               "energy_wh":0.071,"energy_method":"...","pc_energy_wh":0.12,
 *               "score":{"reference":true,"label":"correct"}}
 *                  energy_wh = GPU energy for this request, pc_energy_wh = whole PC, both optional;
 *                  score only for benchmark questions with a reference answer
 *              {"type":"error","message":"..."}
 *            "mode" and "options" are shown only when sent. Missing readings are hidden.
 *
 *            "ollama": Ollama's own /api/chat stream. Shows the model, the answer and
 *            token timings; no reasoning mode or GPU readings.
 *
 * model, system   Used only with protocol "ollama".
 * historyLimit    Earlier messages sent with each question, so follow-ups make sense.
 * renders.pc      Optional image of the GPU to replace its line drawing (110x40 box).
 * fineTuned       Set true only after a fine-tuning run is verified; the demo then says so.
 * savings         The energy panel under the chat. Each answer's energy comes from the server:
 *                 pc_energy_wh (smart plug, whole PC) when the server sends it, otherwise
 *                 energy_wh (graphics card). "Every question in Thinking mode" is estimated by
 *                 multiplying each Direct answer by thinkingRatio (Thinking answers count as is).
 *                 The page calls that baseline "an unoptimized model": the base model, always in
 *                 Thinking mode, no routing. When a fine-tuned model goes live, set thinkingRatio to
 *                 base-Thinking energy / tuned-Direct energy, and thinkingAnswerRatio to
 *                 base-Thinking / tuned-Thinking, both from the eval report, so the meter also counts
 *                 what fine-tuning saves. idleWhPerAnswer (from the smart-plug test) can then add the
 *                 savings from powering down between questions.
 *                 Update thinkingRatio from new controlled tests; the smart-plug test can set
 *                 thinkingRatioPc. The data center line is an illustrative projection:
 *                 questionsPerDay x saved Wh per question x pue x lbCo2PerKwh.
 */
window.DEMO_CONFIG = {
  endpoint: "https://api.energyefficientai.org/api/chat",
  protocol: "medipredict",
  model: "medipredict-qwen3-8b-v3",
  system: "You are MediPredict, a medical education assistant. Answer clearly and briefly. You do not give medical advice; for emergencies, tell people to contact emergency services.",
  historyLimit: 12,
  connectTimeoutMs: 20000,
  renders: { pc: null },
  fineTuned: true,
  savings: {
    thinkingRatio: 2.25,         // GPU, 3 Dec 2026 eval (58 q x 2): base always-Thinking 0.297 Wh / v3 direct-first 0.132 Wh
    thinkingRatioPc: 2.41,       // whole PC at the wall, 2 Dec ABBA batch: always-Thinking 0.432 / routed v3 0.179 Wh per answer
    thinkingAnswerRatio: 1.035,  // GPU, 3 Dec eval: base Thinking 0.297 Wh / v3 Thinking 0.287 Wh
    idleWhPerAnswer: null,       // average idle energy saved per answer by powering down (smart plug), once measured
    questionsPerDay: 1000000,    // projection scale
    pue: 1.5,                    // data center overhead (cooling, power delivery); typical facilities ~1.5
    lbCo2PerKwh: 0.81            // U.S. average grid, EIA, 2023
  }
};
