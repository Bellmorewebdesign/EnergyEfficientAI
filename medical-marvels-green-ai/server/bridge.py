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

With the always-on gateway (server/gateway.py), run the bridge on the home network instead:
    python server/bridge.py --host 0.0.0.0 --gateway-key SHARED_SECRET
Then only the gateway (which sends the key) can call it, and it adds:
    GET  /api/health   is the AI service ready for a prompt? is anything running?
    POST /api/sleep    suspend this PC, only if training, answers and the queue are idle
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent          # medical-marvels-green-ai/
sys.path.insert(0, str(ROOT))
from medipredict.thinking.ollama import ThinkStripper  # noqa: E402
from medipredict.thinking.prompts import SYSTEM_PROMPT, demo_system  # noqa: E402
from medipredict.thinking.router import RoutingRule, features  # noqa: E402
from medipredict.thinking.demo_router import LeadQuestionStripper, route_chat  # noqa: E402

# Generation limits per mode (Ollama num_predict). Thinking counts its reasoning tokens too.
NUM_PREDICT = {"direct": 700, "thinking": 3500, "standard": 1200}

MAX_MESSAGES = 24
MAX_CHARS = 2000
FEATURE_WORDS = {
    "reasoning_cues": "asks the model to explain, compare or reason",
    "numbers": "includes numbers to work with",
    "calc_terms": "asks for a calculation",
    "multi_part": "has several parts",
    "negation": "uses a negated multiple-choice stem",
    "n_words": "is long",
}


# --------------------------------------------------------------------------- routing
def choose_route(messages: list[dict], opts) -> dict:
    """Pick Direct or Thinking for the latest question and say why, in plain words.

    --modes route    : the router decides. --router demo (default) is the v0.4 chat router in
                       medipredict/thinking/demo_router.py; --router benchmark is the v0.3 rule
                       (configs/router_rule.json) used for the measured benchmarks
    --modes direct   : always Direct;  --modes thinking : always Thinking
    --modes none     : the model has no thinking switch (e.g. qwen2.5); one Standard route
    """
    model = opts.model
    if opts.modes == "none":
        return {"model": model, "mode": "standard", "options": ["standard"], "reason": "This model has one mode."}
    if opts.modes in ("direct", "thinking"):
        return {"model": model, "mode": opts.modes, "options": ["direct", "thinking"],
                "reason": f"The server is set to {opts.modes} mode for every question."}
    if getattr(opts, "router", "demo") == "demo":
        r = route_chat(messages, getattr(opts, "policy", "v0.5"))
        return {"model": model, "mode": r["mode"], "options": ["direct", "thinking"], "reason": r["reason"],
                "_detail": r["detail"], "_messages": r["messages"]}
    question = messages[-1]["content"]
    decision, _ = opts.rule.decide({"question": question})
    f = features({"question": question})
    if decision == "thinking":
        fired = [c for c in opts.rule.conditions if c.holds(f)]
        why = FEATURE_WORDS.get(fired[0].feature, fired[0].feature) if fired else "looks multi-step"
        reason = f"Thinking: the question {why}."
    else:
        reason = "Direct: a single-step question, so it's answered straight away."
    return {"model": model, "mode": "direct" if decision == "quick" else "thinking",
            "options": ["direct", "thinking"], "reason": reason}


# --------------------------------------------------------------------------- GPU readings
class GpuSampler:
    """Polls nvidia-smi while a request runs. Energy is integrated from power samples."""

    QUERY = "temperature.gpu,power.draw,utilization.gpu,memory.used"

    def __init__(self, interval: float = 0.5, on_sample=None):
        self.on_sample = on_sample   # called from the sampler thread after each reading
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
        while len(vals) < 4:
            vals.append(None)
        return vals[0], vals[1], vals[2], vals[3]

    def start(self):
        if not self.available:
            return
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        while not self._stop.is_set():
            try:
                t, p, u, m = self.read()
                self.samples.append((time.monotonic(), t, p, u))
                if self.on_sample:
                    self.on_sample(t, p, u, m)
            except Exception:
                pass
            self._stop.wait(self.interval)

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)
            try:   # one last reading at the end, so short answers still span two samples
                t, p, u, _ = self.read()
                self.samples.append((time.monotonic(), t, p, u))
            except Exception:
                pass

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


def telemetry_snapshot(opts) -> dict:
    """One set of readings for dashboards. Read-only: never loads the model or resets a timer."""
    out = {"at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "model": opts.model,
           "model_loaded": model_loaded(opts, opts.model), "training": training_running(opts)}
    if shutil.which("nvidia-smi"):
        try:
            t, p, u, m = GpuSampler().read()
            out.update(gpu_temp_c=t, power_w=p, util_pct=u, vram_used_mib=m)
        except Exception:
            pass
    with Bridge.waiting_lock:
        out.update(active=Bridge.active, queued=Bridge.waiting)
    return out


# --------------------------------------------------------------------------- server
# Scripts that use the GPU for a long time. While one runs, this PC answers no visitors (Atlas's backup
# does), reports itself busy, and refuses to go to sleep, so the bridge can stay running as a service.
GPU_JOBS = ("scripts/train.py", "scripts/distill.py", "scripts/eval_demo.py", "scripts/qwen3_benchmark.py",
            "scripts/export_to_ollama.py", "scripts/gpu_memory_probe.py", "scripts/demo_quality_check.py",
            "scripts/hf_mode_compare.py", "scripts/retrain_")


def gpu_job_running(opts) -> str | None:
    """Name of a running GPU job (or the training lock file), else None."""
    if opts.training_lock and os.path.exists(opts.training_lock):
        return "training lock"
    if shutil.which("pgrep"):
        for job in GPU_JOBS:
            if subprocess.run(["pgrep", "-f", job], capture_output=True).returncode == 0:
                return job.rsplit("/", 1)[-1]
    return None


def training_running(opts) -> bool:
    return gpu_job_running(opts) is not None


def ollama_ready(opts) -> bool:
    """The AI service can accept a prompt: Ollama answers and has the model."""
    try:
        with urllib.request.urlopen(opts.ollama.rstrip("/") + "/api/tags", timeout=2) as r:
            tags = json.loads(r.read() or b"{}")
        names = {m.get("name") for m in tags.get("models", [])} | {m.get("model") for m in tags.get("models", [])}
        return opts.model in names or f"{opts.model}:latest" in names
    except Exception:
        return False


def model_loaded(opts, model: str) -> bool | None:
    """Is the model already in GPU memory? (Ollama /api/ps). None if Ollama didn't say."""
    try:
        with urllib.request.urlopen(opts.ollama.rstrip("/") + "/api/ps", timeout=2) as r:
            ps = json.loads(r.read() or b"{}")
        names = {m.get("name") for m in ps.get("models", [])} | {m.get("model") for m in ps.get("models", [])}
        return model in names or f"{model}:latest" in names
    except Exception:
        return None


def default_sleep_cmd() -> list[str]:
    system = platform.system()
    if system == "Windows":
        return ["rundll32.exe", "powrprof.dll,SetSuspendState", "0,1,0"]
    if system == "Darwin":
        return ["pmset", "sleepnow"]
    return ["systemctl", "suspend"]


class Bridge(BaseHTTPRequestHandler):
    server_version = "MediPredictBridge/1"
    gpu_lock: threading.Semaphore
    waiting = 0
    active = 0
    suspend_until = 0.0      # wall clock; while in the future, a suspend is under way
    batch_until = 0.0        # wall clock; while in the future, an energy test batch is running (see force_mode)
    waiting_lock = threading.Lock()
    opts: argparse.Namespace

    def _key_ok(self) -> bool:
        key = self.opts.gateway_key
        return not key or self.headers.get("X-Gateway-Key") == key

    def _json(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    @staticmethod
    def suspending() -> bool:
        # Wall clock on purpose: it keeps counting through sleep, so the flag clears after resume.
        return time.time() < Bridge.suspend_until

    def _health(self):
        # Read-only: checking health never loads the model or touches keep_alive.
        with Bridge.waiting_lock:
            active, queued = Bridge.active, Bridge.waiting
        suspending = self.suspending()
        job = gpu_job_running(self.opts) or ("energy test batch" if time.time() < Bridge.batch_until else None)
        return {"service": "up", "ready": (not suspending) and not job and ollama_ready(self.opts),
                "model": self.opts.model, "active": active, "queued": queued, "training": bool(job),
                "gpu_job": job, "suspending": suspending}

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
        path = self.path.rstrip("/")
        if path not in ("/api/health", "/api/telemetry"):
            return self.send_error(404)
        if not self._key_ok():
            return self.send_error(403)
        if path == "/api/telemetry":
            return self._json(200, telemetry_snapshot(self.opts))
        self._json(200, self._health())

    def _sleep(self):
        training = training_running(self.opts)
        # Check and commit in one step, so a question can't slip in between.
        with Bridge.waiting_lock:
            busy = [k for k, v in (("training", training), ("active", Bridge.active), ("queued", Bridge.waiting)) if v]
            if not busy:
                Bridge.suspend_until = time.time() + 30
        if busy:
            return self._json(409, {"ok": False, "busy": busy})
        self._json(200, {"ok": True})
        cmd = self.opts.sleep_cmd.split() if self.opts.sleep_cmd else default_sleep_cmd()
        threading.Timer(1.0, lambda: subprocess.Popen(cmd)).start()

    def _send(self, obj):
        # The GPU sampler thread also writes telemetry, so lines are written one at a time.
        lock = self.__dict__.setdefault("_wlock", threading.Lock())
        with lock:
            self.wfile.write((json.dumps(obj) + "\n").encode())
            self.wfile.flush()

    def do_POST(self):
        if not self._key_ok():
            return self.send_error(403)
        if self.path.rstrip("/") == "/api/sleep":
            return self._sleep()
        if self.path.rstrip("/") != "/api/chat":
            return self.send_error(404)
        origin = self.headers.get("Origin")
        if origin and origin not in self.opts.origin:
            return self.send_error(403, "origin not allowed")
        try:
            length = min(int(self.headers.get("Content-Length", 0)), 200_000)
            body = json.loads(self.rfile.read(length) or b"{}")
            messages = clean_messages(body.get("messages"))
            # Energy test batches (scripts/plug_batch.py) force a mode. The gateway strips this field from
            # visitors' requests, so only the test, which talks to this bridge directly with the key, sets it.
            force = body.get("force_mode") if body.get("force_mode") in ("direct", "thinking", "route") else None
        except Exception:
            return self.send_error(400, "bad request")

        job = gpu_job_running(self.opts)
        with Bridge.waiting_lock:
            if self.suspending() or job:
                refuse = True
            else:
                refuse = False
                Bridge.active += 1
        if refuse:
            return self._json(503, {"error": "busy" if job else "suspending", "gpu_job": job})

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
                self._answer(messages, t_received, force)
            finally:
                self.gpu_lock.release()
        except (BrokenPipeError, ConnectionResetError):
            pass  # visitor left
        finally:
            with Bridge.waiting_lock:
                Bridge.active -= 1

    def _answer(self, messages, t_received, force=None):
        route = choose_route(messages, self.opts)
        if force:
            Bridge.batch_until = time.time() + 120      # keep visitors on the backup while the batch runs
            if force != "route":                         # "route": normal routing, but still a test request
                route.update(mode=force, reason=f"Forced to {force} by the energy test batch")
        if self.opts.server_name:
            route["server"] = self.opts.server_name
        self._send({"type": "route", **{k: v for k, v in route.items() if not k.startswith("_")}})
        t_route = time.monotonic()

        # Readings flow every second from here on, including while the model loads or thinks.
        tel = {"last": 0.0, "on": True}

        def on_sample(t, p, u, m):
            now = time.monotonic()
            if not tel["on"] or now - tel["last"] < 1.0:
                return
            tel["last"] = now
            with Bridge.waiting_lock:
                active = Bridge.active
            try:
                self._send({"type": "telemetry", "t_s": round(now - t_received, 2), "gpu_temp_c": t,
                            "power_w": p, "util_pct": u, "vram_used_mib": m, "active_requests": active})
            except Exception:
                tel["on"] = False    # visitor left; the main thread notices on its next write

        sampler = GpuSampler(interval=0.2, on_sample=on_sample)
        sampler.start()

        if model_loaded(self.opts, route["model"]) is False:
            self._send({"type": "loading", "model": route["model"]})   # first answer after keep_alive ran out
        payload = build_payload(messages, route, self.opts)
        req = urllib.request.Request(
            self.opts.ollama.rstrip("/") + "/api/chat",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        started = None
        tokens = None
        gen_s = None
        strip = ThinkStripper()          # drops inline <think> text, even split across chunks
        lead = LeadQuestionStripper() if getattr(self.opts, "router", "demo") == "demo" else None
        thinking_seen = False
        first_visible = None
        try:
            with urllib.request.urlopen(req, timeout=self.opts.timeout) as res:
                for raw in res:
                    if not raw.strip():
                        continue
                    chunk = json.loads(raw)
                    if chunk.get("error"):
                        self._send({"type": "error", "message": "model error"})
                        return
                    msg = chunk.get("message") or {}
                    raw = msg.get("content") or ""
                    text = strip.feed(raw)
                    if lead and text:
                        text = lead.feed(text)
                    thinking_now = bool((msg.get("thinking") or "").strip()) or (raw and not text and strip.in_think)
                    if (thinking_now or text) and started is None:
                        started = time.monotonic()
                        self._send({"type": "start"})
                    if thinking_now and not thinking_seen:
                        thinking_seen = True
                        self._send({"type": "thinking"})   # the page shows "Thinking…"; the text is never sent
                    if text:
                        if first_visible is None:
                            first_visible = time.monotonic()
                        self._send({"type": "token", "text": text})
                    if chunk.get("done"):
                        tokens = chunk.get("eval_count")
                        gen_s = (chunk.get("eval_duration") or 0) / 1e9 or None
                        break
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
            self._send({"type": "error", "message": "model unavailable"})
            return
        finally:
            tel["on"] = False
            sampler.stop()

        tail = strip.flush()
        if lead:
            tail = lead.feed(tail) + lead.flush() if tail else lead.flush()
        if tail:
            self._send({"type": "token", "text": tail})
        done = {
            "type": "done",
            "elapsed_s": round(time.monotonic() - t_received, 2),
            "tokens": tokens,          # Ollama eval_count: includes any thinking tokens
            "gen_s": gen_s,
            "mode": route["mode"],
            "thinking_observed": thinking_seen,
            "first_visible_s": None if first_visible is None else round(first_visible - t_received, 3),
        }
        done.update(sampler.summary(t_route))   # from routing on: prompt reading, any model load and the answer
        self._send(done)

    def log_message(self, fmt, *args):  # keep visitor questions out of logs
        if self.opts.verbose:
            super().log_message(fmt, *args)


def build_payload(messages: list[dict], route: dict, opts) -> dict:
    """The Ollama /api/chat request for one answer (also used by scripts/demo_quality_check.py)."""
    demo = getattr(opts, "router", "demo") == "demo"
    system = demo_system(route.get("_detail", False)) if demo else SYSTEM_PROMPT
    payload = {
        "model": route["model"],
        "stream": True,
        "keep_alive": opts.keep_alive,
        "messages": [{"role": "system", "content": system}] + route.get("_messages", messages),
        "options": {"num_predict": NUM_PREDICT.get(route["mode"], 1200)},
    }
    if route["mode"] in ("direct", "thinking"):
        payload["think"] = route["mode"] == "thinking"   # Ollama's explicit switch (>= 0.9)
    return payload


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
    ap.add_argument("--model", default=os.environ.get("MEDIPREDICT_MODEL", "qwen3:8b"),
                    help="Ollama model to answer with (e.g. the fine-tuned model once exported to Ollama)")
    ap.add_argument("--modes", choices=["route", "direct", "thinking", "none"], default="route",
                    help="route = the router picks Direct or Thinking per question; none = model has no thinking switch")
    ap.add_argument("--policy", default=os.environ.get("MEDIPREDICT_ROUTER_POLICY", "v0.5"),
                    help="which questions get Thinking (medipredict/thinking/demo_router.py POLICIES): "
                         "v0.5 (base model), direct-detail or direct-first (fine-tuned v3)")
    ap.add_argument("--router", choices=["demo", "benchmark"], default="demo",
                    help="demo = v0.4 chat router + demo prompt; benchmark = v0.3 rule + benchmark prompt")
    ap.add_argument("--router-rule", default=str(ROOT / "configs" / "router_rule.json"))
    ap.add_argument("--keep-alive", default=os.environ.get("MEDIPREDICT_KEEP_ALIVE", "5m"),
                    help="how long Ollama keeps the model in GPU memory after each answer")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8787)
    ap.add_argument("--concurrent", type=int, default=1, help="answers generated at once")
    ap.add_argument("--timeout", type=float, default=300)
    ap.add_argument("--gateway-key", default=os.environ.get("MEDIPREDICT_GATEWAY_KEY"),
                    help="shared secret the gateway sends; required on every request when set")
    ap.add_argument("--training-lock", default=None,
                    help="file that exists while training runs (sleep is refused while it does)")
    ap.add_argument("--sleep-cmd", default=None, help="command that suspends this PC (default per OS)")
    ap.add_argument("--server-name", default=os.environ.get("MEDIPREDICT_SERVER_NAME", ""),
                    help='label sent with each answer when this is not the main server, e.g. "Atlas (backup)"')
    ap.add_argument("--verbose", action="store_true")
    opts = ap.parse_args()
    if not opts.origin:
        opts.origin = ["https://bellmorewebdesign.github.io"]
    opts.rule = RoutingRule.load(opts.router_rule) if opts.modes == "route" and opts.router == "benchmark" else None
    Bridge.opts = opts
    Bridge.gpu_lock = threading.Semaphore(opts.concurrent)
    print(f"MediPredict bridge on http://{opts.host}:{opts.port}/api/chat -> {opts.ollama} ({opts.model}, keep_alive {opts.keep_alive})")
    print(f"Allowed origins: {', '.join(opts.origin)}")
    print("Modes:", opts.modes + (f" ({opts.rule.describe()})" if opts.rule else
                                  f" (demo chat router, policy {opts.policy})" if opts.modes == "route" else ""))
    print("GPU readings:", "nvidia-smi" if shutil.which("nvidia-smi") else "not available (no nvidia-smi)")
    ThreadingHTTPServer((opts.host, opts.port), Bridge).serve_forever()


if __name__ == "__main__":
    main()
