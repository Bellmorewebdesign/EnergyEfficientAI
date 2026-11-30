/* Model demo settings.
 *
 * endpoint   URL the chat page sends questions to. Leave null while the PC is offline.
 *            GitHub Pages is HTTPS, so this must be HTTPS too (e.g. a Cloudflare Tunnel)
 *            and must allow this site's origin (CORS).
 *
 * protocol   What the endpoint speaks. The page animates only what it can confirm.
 *
 *   "medipredict"  Our bridge (medical-marvels-green-ai/server/bridge.py) in front of Ollama.
 *                  POST {messages:[{role,content}...]} -> NDJSON stream of events:
 *                    {"type":"ack"}                                  request received
 *                    {"type":"queued","position":1}                  waiting for the GPU
 *                    {"type":"route","model":"qwen2.5:7b","mode":"standard",
 *                     "options":["standard"],"reason":"..."}          route chosen
 *                    {"type":"start"}                                generation started
 *                    {"type":"token","text":"..."}                   answer text
 *                    {"type":"telemetry","gpu_temp_c":61,"power_w":212,"util_pct":90}
 *                    {"type":"done","elapsed_s":4.8,"tokens":212,"energy_wh":0.07,
 *                     "energy_method":"...","gpu_temp_peak_c":63,"power_avg_w":205}
 *                    {"type":"error","message":"..."}
 *                  When "options" lists more than one route (e.g. ["quick","thinking"]),
 *                  the drawing shows the fork and highlights "mode".
 *
 *   "ollama"       Ollama's own /api/chat, streaming. Confirms: connection, model name,
 *                  first words, finish and token timings. No queue, route reason or GPU
 *                  readings, so the hardware journey is labeled as an illustration.
 *                  Don't expose raw Ollama to the internet; prefer the bridge.
 *
 * model, system   Used only with protocol "ollama" (the bridge sets its own).
 * historyLimit    How many earlier messages to send so follow-ups like "why?" make sense.
 * renders         Optional images to replace the line drawing later, e.g.
 *                 { pc: "assets/renders/pc-side.png", radiator: "assets/renders/radiator.png" }
 *                 PC box is 200x132, radiator box is 60x92 (drawing units), transparent PNG.
 */
window.DEMO_CONFIG = {
  endpoint: null,
  protocol: "medipredict",
  model: "qwen2.5:7b",
  system: "You are MediPredict-AI, a student research prototype. Answer general health questions clearly and briefly. You are not a doctor and do not give medical advice; for emergencies, tell people to contact emergency services.",
  historyLimit: 12,
  connectTimeoutMs: 20000,
  coolingInstalled: false,
  renders: { pc: null, radiator: null },
  experimentUrl: "experiment.html"
};
