/* MediPredict Lab chat settings.
 *
 * endpoint   URL the chat sends questions to (HTTPS, with CORS allowing this site).
 *            null = the remote PC isn't connected; the chat shows that and offers Retry.
 *
 * protocol   "medipredict": our bridge (medical-marvels-green-ai/server/bridge.py).
 *            POST {messages:[{role,content}...]} -> NDJSON stream, one event per line:
 *              {"type":"ack"}                                     request received
 *              {"type":"queued","position":1}                     waiting for the GPU
 *              {"type":"route","model":"qwen2.5:7b","mode":"thinking",
 *               "options":["quick","thinking"],"reason":"..."}     reasoning mode chosen
 *              {"type":"start"}                                   GPU started answering
 *              {"type":"token","text":"..."}                      answer text
 *              {"type":"idle","samples":[{"t_s":-4,"power_w":38,"gpu_temp_c":44}, ...]}
 *                  optional: readings just before the request, model loaded (t_s < 0)
 *              {"type":"telemetry","t_s":1.2,"power_w":212,"gpu_temp_c":61,"pc_power_w":340,"active_requests":1}
 *                  power_w = GPU power, pc_power_w = whole-PC power (e.g. from a wall meter), optional
 *                  t_s = seconds since the request arrived; active_requests > 1 labels
 *                  readings "whole GPU"
 *              {"type":"done","elapsed_s":4.8,"tokens":212,"active_requests_max":1}
 *              {"type":"error","message":"..."}
 *            "mode" and "options" are shown only when sent. Missing readings are hidden.
 *
 *            "ollama": Ollama's own /api/chat stream. Shows the model, the answer and
 *            token timings; no reasoning mode or GPU readings.
 *
 * model, system   Used only with protocol "ollama".
 * historyLimit    Earlier messages sent with each question, so follow-ups make sense.
 * renders.pc      Optional image of the remote PC to replace the line drawing (316x136 box).
 */
window.DEMO_CONFIG = {
  endpoint: null,
  protocol: "medipredict",
  model: "qwen2.5:7b",
  system: "You are MediPredict, a medical education assistant. Answer clearly and briefly. You do not give medical advice; for emergencies, tell people to contact emergency services.",
  historyLimit: 12,
  connectTimeoutMs: 20000,
  renders: { pc: null },
  experimentUrl: "demo.html#experiments"
};
