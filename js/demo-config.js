/* Model demo settings.
 *
 * endpoint      URL of the RTX 3080 backend, e.g. "https://<your-tunnel>/api/ask".
 *               Leave null until it's running. GitHub Pages is HTTPS, so the backend
 *               must be HTTPS too and must allow this site's origin (CORS).
 *
 *   Request  POST JSON  { "question": "..." }
 *   Response JSON       {
 *     "answer": "...",
 *     "notice": "optional safety notice",
 *     "telemetry": {
 *       "gpu_temp_c": 61,          // peak or end-of-run GPU temperature
 *       "gpu_util_pct": 87,        // average utilization during the request
 *       "power_w": 212.4,          // average board power during the request
 *       "energy_wh": 0.071,        // NVML energy counter delta for the request
 *       "duration_s": 1.2,
 *       "measured_at": "2026-12-01T15:04:05Z"
 *     }
 *   }
 *
 * recordedRun   A saved real run, shown (clearly labeled "Recorded example") when the
 *               model is offline. Same shape as the response above, plus "question".
 *               Leave the file out until you have a real recording; never fill it by hand.
 */
window.DEMO_CONFIG = {
  endpoint: null,
  recordedRun: "data/recorded-run.json",
  timeoutMs: 60000
};
