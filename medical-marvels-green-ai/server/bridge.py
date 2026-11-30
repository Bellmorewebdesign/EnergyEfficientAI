"""MediPredict-AI bridge: sits between the website and Ollama on the RTX 3080 PC.

Why it exists
- The chat page animates only what the PC confirms. Ollama alone reports the model name,
  answer text and timings. This bridge adds the rest: "received", "waiting for the GPU",
  the route it chose and why, and live GPU readings.
- It keeps Ollama itself off the internet. Only POST /api/chat is accepted, the model is
  fixed here, and only this site's origin may call it.

Run (Python 3.10+, no extra packages; nvidia-smi comes with the NVIDIA driver):
    python server/bridge.py --origin https://bellmorewebdesign.github.io

Then expose http://127.0.0.1:8787 over HTTPS (for example with a Cloudflare Tunnel) and put
that URL + "/api/chat" in js/demo-config.js with protocol "medipredict".

Response: one JSON object per line (application/x-ndjson). See js/demo-config.js.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MAX_MESSAGES = 24
MAX_CHARS = 2000
SYSTEM_PROMPT = (
    "You are MediPredict-AI, a student research prototype. Answer general health questions "
    "clearly and briefly. You are not a doctor and do not give medical advice; for "
    "emergencies, tell people to contact emergency services."
)


# --------------------------------------------------------------------------- routing
def choose_route(messages: list[dict], model: str) -> dict:
    """Pick a route for this question and say why.

    Today there is one route. When a quick/thinking split exists, return
    options=["quick", "thinking"] and set mode to the chosen one; the website then draws
    the fork and highlights the choice. Keep `reason` to one short sentence.
    """
    return {
        "model": model,
        "mode": "standard",
        "options": ["standard"],
        "reason": "Only route set up so far.",
    }


# --------------------------------------------------------------------------- GPU readings
class GpuSampler:
    """Polls nvidia-smi while a request runs. Energy is integrated from power samples."""

    QUERY = "temperature.gpu,power.draw,utilization.gpu"

    def __init__(self, interval: float = 0.5):
        self.available = shutil.which("nvidia-smi") is not None
        self.interval = interval
        self.samples: list[tuple[float, float | None, float | None, float | None]] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def read(self):
        out = subprocess.run(
            ["nvidia-smi", f"--query-gpu={self.QUERY}", "--format=csv,noheader,nounits", "-i", "0"],
            capture_output=True, text=True, timeout=2,
        ).stdout.strip()
        vals = []
        for v in out.split(","):
            try:
                vals.append(float(v))
            except ValueError:
                vals.append(None)
        while len(vals) < 3:
            vals.append(None)
        return vals[0], vals[1], vals[2]

    def start(self):
        if not self.available:
            return
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        while not self._stop.is_set():
            try:
                t, p, u = self.read()
                self.samples.append((time.monotonic(), t, p, u))
            except Exception:
                pass
            self._stop.wait(self.interval)

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)

    def latest(self):
        return self.samples[-1] if self.samples else None

    def summary(self, t_from: float):
        pts = [s for s in self.samples if s[0] >= t_from and s[2] is not None]
        if len(pts) < 2:
            return {}
        wh = 0.0
        for (t0, _, p0, _), (t1, _, p1, _) in zip(pts, pts[1:]):
            wh += (p0 + p1) / 2 * (t1 - t0) / 3600
        temps = [s[1] for s in pts if s[1] is not None]
        return {
            "energy_wh": round(wh, 5),
            "energy_method": "estimated from nvidia-smi power samples, whole GPU",
            "power_avg_w": round(sum(s[2] for s in pts) / len(pts), 1),
            "gpu_temp_peak_c": max(temps) if temps else None,
        }


# --------------------------------------------------------------------------- server
class Bridge(BaseHTTPRequestHandler):
    server_version = "MediPredictBridge/1"
    gpu_lock: threading.Semaphore
    waiting = 0
    waiting_lock = threading.Lock()
    opts: argparse.Namespace

    def _cors(self):
        origin = self.headers.get("Origin", "")
        if origin in self.opts.origin:
            self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Vary", "Origin")
            self.send_header("Access-Control-Allow-Methods", "POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")

    def do_OPTIONS(self):
        self.send_response(204)
        self._cors()
        self.end_headers()

    def do_GET(self):
        self.send_error(404)

    def _send(self, obj):
        self.wfile.write((json.dumps(obj) + "\n").encode())
        self.wfile.flush()

    def do_POST(self):
        if self.path.rstrip("/") != "/api/chat":
            return self.send_error(404)
        origin = self.headers.get("Origin")
        if origin and origin not in self.opts.origin:
            return self.send_error(403, "origin not allowed")
        try:
            length = min(int(self.headers.get("Content-Length", 0)), 200_000)
            body = json.loads(self.rfile.read(length) or b"{}")
            messages = clean_messages(body.get("messages"))
        except Exception:
            return self.send_error(400, "bad request")

        t_received = time.monotonic()
        self.send_response(200)
        self._cors()
        self.send_header("Content-Type", "application/x-ndjson")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()
        self.close_connection = True

        try:
            self._send({"type": "ack"})
            if not self.gpu_lock.acquire(blocking=False):
                with Bridge.waiting_lock:
                    Bridge.waiting += 1
                    position = Bridge.waiting
                self._send({"type": "queued", "position": position})
                self.gpu_lock.acquire()
                with Bridge.waiting_lock:
                    Bridge.waiting -= 1
            try:
                self._answer(messages, t_received)
            finally:
                self.gpu_lock.release()
        except (BrokenPipeError, ConnectionResetError):
            pass  # visitor left

    def _answer(self, messages, t_received):
        route = choose_route(messages, self.opts.model)
        self._send({"type": "route", **route})

        payload = {
            "model": route["model"],
            "stream": True,
            "messages": [{"role": "system", "content": SYSTEM_PROMPT}] + messages,
        }
        req = urllib.request.Request(
            self.opts.ollama.rstrip("/") + "/api/chat",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        sampler = GpuSampler()
        sampler.start()
        started = None
        tokens = None
        gen_s = None
        last_tel = 0.0
        try:
            with urllib.request.urlopen(req, timeout=self.opts.timeout) as res:
                for raw in res:
                    if not raw.strip():
                        continue
                    chunk = json.loads(raw)
                    if chunk.get("error"):
                        self._send({"type": "error", "message": "model error"})
                        return
                    text = (chunk.get("message") or {}).get("content") or ""
                    if text:
                        if started is None:
                            started = time.monotonic()
                            self._send({"type": "start"})
                        self._send({"type": "token", "text": text})
                    now = time.monotonic()
                    s = sampler.latest()
                    if s and now - last_tel > 1.0:
                        last_tel = now
                        self._send({"type": "telemetry", "gpu_temp_c": s[1], "power_w": s[2], "util_pct": s[3]})
                    if chunk.get("done"):
                        tokens = chunk.get("eval_count")
                        gen_s = (chunk.get("eval_duration") or 0) / 1e9 or None
                        break
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
            self._send({"type": "error", "message": "model unavailable"})
            return
        finally:
            sampler.stop()

        done = {
            "type": "done",
            "elapsed_s": round(time.monotonic() - t_received, 2),
            "tokens": tokens,
            "gen_s": gen_s,
        }
        done.update(sampler.summary(started or t_received))
        self._send(done)

    def log_message(self, fmt, *args):  # keep visitor questions out of logs
        if self.opts.verbose:
            super().log_message(fmt, *args)


def clean_messages(msgs) -> list[dict]:
    if not isinstance(msgs, list) or not msgs:
        raise ValueError("messages required")
    out = []
    for m in msgs[-MAX_MESSAGES:]:
        role = m.get("role")
        content = m.get("content")
        if role not in ("user", "assistant") or not isinstance(content, str):
            raise ValueError("bad message")
        out.append({"role": role, "content": content[:MAX_CHARS]})
    if out[-1]["role"] != "user":
        raise ValueError("last message must be from the user")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--origin", action="append", default=[],
                    help="website origin allowed to call the bridge (repeatable)")
    ap.add_argument("--ollama", default="http://127.0.0.1:11434")
    ap.add_argument("--model", default="qwen2.5:7b")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8787)
    ap.add_argument("--concurrent", type=int, default=1, help="answers generated at once")
    ap.add_argument("--timeout", type=float, default=300)
    ap.add_argument("--verbose", action="store_true")
    opts = ap.parse_args()
    if not opts.origin:
        opts.origin = ["https://bellmorewebdesign.github.io"]
    Bridge.opts = opts
    Bridge.gpu_lock = threading.Semaphore(opts.concurrent)
    print(f"MediPredict bridge on http://{opts.host}:{opts.port}/api/chat -> {opts.ollama} ({opts.model})")
    print(f"Allowed origins: {', '.join(opts.origin)}")
    print("GPU readings:", "nvidia-smi" if shutil.which("nvidia-smi") else "not available (no nvidia-smi)")
    ThreadingHTTPServer((opts.host, opts.port), Bridge).serve_forever()


if __name__ == "__main__":
    main()
