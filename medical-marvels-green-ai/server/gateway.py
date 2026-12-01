"""MediPredict gateway: the demo's public entry point, on the always-on home server.

The website talks to this gateway through the Cloudflare Tunnel. The gateway talks to the
bridge on the AI server (Capo-Bot) over the home network. Because the gateway never sleeps,
a visitor's question can arrive while Capo-Bot is asleep; the gateway wakes it, holds the
question, and passes it on once the AI service is ready.

Run (Python 3.10+, no extra packages):
    python server/gateway.py --bridge http://capo-bot.local:8787 --gateway-key SHARED_SECRET \\
        --mac AA:BB:CC:DD:EE:FF --presenter-token PRESENTER_SECRET \\
        --origin https://bellmorewebdesign.github.io --origin https://energyefficientai.org
Point the Cloudflare Tunnel at http://127.0.0.1:8788 and set the site's endpoint to
https://<tunnel host>/api/chat.

Endpoints
    GET  /api/status            {"state": "ready" | "asleep" | "waking" | "unavailable", ...}
    POST /api/chat              NDJSON stream: status events, then the bridge's own events
    POST /api/presenter/sleep   presenter only (Authorization: Bearer PRESENTER_SECRET);
                                refused unless training, answers and the queue are idle
    POST /api/presenter/wake    presenter only

States
    ready        the AI service can accept a prompt now
    asleep       Capo-Bot was deliberately put to sleep with /api/presenter/sleep
    waking       a wake request was sent and the gateway is waiting for the AI service
    unavailable  Capo-Bot or its AI service isn't answering and wasn't put to sleep on
                 purpose (it may have crashed); the gateway does not try to wake it
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


# --------------------------------------------------------------------------- state
class State:
    """Deliberate-sleep flag (survives restarts) plus one shared wake-up."""

    def __init__(self, path: str):
        self.path = path
        self.lock = threading.Lock()
        self.sleeping = False
        self.slept_at = None
        self.waking = False
        self.wake_started = None
        self.wake_failed_at = None
        self.detail = ""
        if os.path.exists(path):
            try:
                d = json.load(open(path))
                self.sleeping, self.slept_at = bool(d.get("sleeping")), d.get("slept_at")
            except Exception:
                pass

    def save(self):
        tmp = self.path + ".tmp"
        with open(tmp, "w") as f:
            json.dump({"sleeping": self.sleeping, "slept_at": self.slept_at}, f)
        os.replace(tmp, self.path)

    def mark_asleep(self):
        with self.lock:
            self.sleeping, self.slept_at = True, time.time()
            self.save()

    def mark_awake(self):
        with self.lock:
            if self.sleeping:
                self.sleeping, self.slept_at = False, None
                self.save()
            self.waking = False


def magic_packet(mac: str, broadcast: str, port: int = 9):
    raw = bytes.fromhex(mac.replace(":", "").replace("-", ""))
    if len(raw) != 6:
        raise ValueError("bad MAC address")
    pkt = b"\xff" * 6 + raw * 16
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
        s.sendto(pkt, (broadcast, port))


# --------------------------------------------------------------------------- gateway
class Gateway(BaseHTTPRequestHandler):
    server_version = "MediPredictGateway/1"
    opts: argparse.Namespace
    state: State
    _health_cache = (0.0, None)
    _health_lock = threading.Lock()

    # ---- talking to the bridge ----
    @classmethod
    def bridge_req(cls, path, data=None, timeout=2.0):
        req = urllib.request.Request(
            cls.opts.bridge.rstrip("/") + path,
            data=None if data is None else json.dumps(data).encode(),
            headers={"Content-Type": "application/json", "X-Gateway-Key": cls.opts.gateway_key or ""},
            method="GET" if data is None else "POST",
        )
        return urllib.request.urlopen(req, timeout=timeout)

    @classmethod
    def health(cls, fresh=False):
        """Bridge health, or None if Capo-Bot / the bridge doesn't answer. Cached briefly."""
        with cls._health_lock:
            t, h = cls._health_cache
            if not fresh and time.monotonic() - t < 1.5:
                return h
            try:
                with cls.bridge_req("/api/health", timeout=1.5) as r:
                    h = json.loads(r.read())
            except Exception:
                h = None
            cls._health_cache = (time.monotonic(), h)
            return h

    @classmethod
    def current(cls, fresh=False):
        """(state, detail) from health plus the deliberate-sleep flag."""
        st = cls.state
        h = cls.health(fresh)
        if h and h.get("ready"):
            st.mark_awake()
            return "ready", ""
        if st.waking:
            return "waking", "Starting the AI service" if h else "Powering on"
        if h is None and st.sleeping:
            return "asleep", ""
        return "unavailable", ""

    # ---- waking (one wake-up shared by every waiting visitor) ----
    @classmethod
    def wake(cls):
        st = cls.state
        with st.lock:
            if st.waking:
                return
            st.waking, st.wake_started, st.wake_failed_at = True, time.monotonic(), None
        threading.Thread(target=cls._wake_run, daemon=True).start()

    @classmethod
    def _wake_run(cls):
        st, o = cls.state, cls.opts
        try:
            if o.wake_cmd:
                subprocess.Popen(o.wake_cmd, shell=True)
            elif o.mac:
                for _ in range(3):
                    magic_packet(o.mac, o.broadcast)
                    time.sleep(0.2)
        except Exception:
            pass
        deadline = st.wake_started + o.wake_timeout
        while time.monotonic() < deadline:
            h = cls.health(fresh=True)
            if h and h.get("ready"):
                st.mark_awake()
                return
            time.sleep(0.5)
        with st.lock:
            st.waking, st.wake_failed_at = False, time.monotonic()

    # ---- HTTP ----
    def _cors(self):
        origin = self.headers.get("Origin", "")
        if origin in self.opts.origin:
            self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Vary", "Origin")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")

    def _json(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self._cors()
        self.send_header("Content-Type", "application/json")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _origin_ok(self):
        origin = self.headers.get("Origin")
        return not origin or origin in self.opts.origin

    def do_OPTIONS(self):
        self.send_response(204)
        self._cors()
        self.end_headers()

    def do_GET(self):
        if self.path.rstrip("/") != "/api/status":
            return self.send_error(404)
        if not self._origin_ok():
            return self.send_error(403)
        state, detail = self.current()
        out = {"state": state}
        if detail:
            out["detail"] = detail
        if state == "waking":
            out["elapsed_s"] = round(time.monotonic() - self.state.wake_started, 1)
        self._json(200, out)

    def do_POST(self):
        path = self.path.rstrip("/")
        if path.startswith("/api/presenter/"):
            return self._presenter(path.rsplit("/", 1)[-1])
        if path != "/api/chat":
            return self.send_error(404)
        if not self._origin_ok():
            return self.send_error(403, "origin not allowed")
        length = min(int(self.headers.get("Content-Length", 0)), 200_000)
        body = self.rfile.read(length)

        self.send_response(200)
        self._cors()
        self.send_header("Content-Type", "application/x-ndjson")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()
        self.close_connection = True
        try:
            self._chat(body)
        except (BrokenPipeError, ConnectionResetError):
            pass  # visitor left

    def _send(self, obj):
        self.wfile.write((json.dumps(obj) + "\n").encode())
        self.wfile.flush()

    def _chat(self, body):
        state, _ = self.current(fresh=True)
        if state == "unavailable":
            self._send({"type": "status", "state": "unavailable"})
            self._send({"type": "error", "code": "unavailable"})
            return
        if state != "ready":
            # Asleep or already waking: one shared wake request, this visitor's own status.
            if state == "asleep":
                self._send({"type": "status", "state": "asleep"})
            self.wake()
            last = 0.0
            while True:
                st = self.state
                if not st.waking:
                    state, _ = self.current(fresh=True)
                    if state == "ready":
                        break
                    self._send({"type": "error", "code": "wake_timeout"})
                    return
                now = time.monotonic()
                if now - last >= 1.0:
                    last = now
                    _, detail = self.current()
                    self._send({"type": "status", "state": "waking", "detail": detail,
                                "elapsed_s": round(now - st.wake_started, 1)})
                time.sleep(0.25)
        self._send({"type": "status", "state": "ready"})
        # Pass the question to the bridge and stream its events straight back.
        try:
            with self.bridge_req("/api/chat", json.loads(body or b"{}"), timeout=self.opts.answer_timeout) as res:
                for raw in res:
                    if raw.strip():
                        self.wfile.write(raw if raw.endswith(b"\n") else raw + b"\n")
                        self.wfile.flush()
        except urllib.error.HTTPError as e:
            self._send({"type": "error", "code": "bad_request" if e.code == 400 else "unavailable"})
        except (urllib.error.URLError, TimeoutError, OSError):
            self._send({"type": "error", "code": "unavailable"})

    def _presenter(self, action):
        token = self.opts.presenter_token
        if not token or self.headers.get("Authorization") != f"Bearer {token}":
            return self.send_error(403)
        if action == "wake":
            self.wake()
            return self._json(202, {"ok": True, "state": "waking"})
        if action != "sleep":
            return self.send_error(404)
        h = self.health(fresh=True)
        if not h:
            return self._json(409, {"ok": False, "reason": "AI server isn't answering"})
        busy = [k for k in ("training", "active", "queued") if h.get(k)]
        if busy:
            return self._json(409, {"ok": False, "busy": busy})
        try:
            with self.bridge_req("/api/sleep", {}, timeout=5) as r:
                ok = json.loads(r.read()).get("ok")
        except urllib.error.HTTPError as e:
            try:
                return self._json(409, json.loads(e.read()))
            except Exception:
                return self._json(409, {"ok": False})
        except Exception:
            ok = False
        if not ok:
            return self._json(409, {"ok": False})
        self.state.mark_asleep()
        Gateway._health_cache = (0.0, None)
        self._json(200, {"ok": True, "state": "asleep"})

    def log_message(self, fmt, *args):  # keep visitor questions out of logs
        if self.opts.verbose:
            super().log_message(fmt, *args)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bridge", required=True, help="bridge URL on the AI server, e.g. http://capo-bot.local:8787")
    ap.add_argument("--gateway-key", default=os.environ.get("MEDIPREDICT_GATEWAY_KEY"), help="shared secret, same as the bridge's")
    ap.add_argument("--presenter-token", default=os.environ.get("MEDIPREDICT_PRESENTER_TOKEN"), help="secret for presenter sleep/wake")
    ap.add_argument("--origin", action="append", default=[], help="website origin allowed (repeatable)")
    ap.add_argument("--mac", help="AI server's network card MAC address, for Wake-on-LAN")
    ap.add_argument("--broadcast", default="255.255.255.255", help="broadcast address for Wake-on-LAN")
    ap.add_argument("--wake-cmd", help="command to wake the AI server instead of Wake-on-LAN (e.g. a smart plug)")
    ap.add_argument("--wake-timeout", type=float, default=120, help="seconds to wait for the AI service")
    ap.add_argument("--answer-timeout", type=float, default=600)
    ap.add_argument("--state-file", default="gateway-state.json")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8788)
    ap.add_argument("--verbose", action="store_true")
    opts = ap.parse_args()
    if not opts.origin:
        opts.origin = ["https://bellmorewebdesign.github.io", "https://energyefficientai.org"]
    if not (opts.mac or opts.wake_cmd):
        print("Warning: no --mac or --wake-cmd, so the gateway can't wake the AI server.")
    Gateway.opts = opts
    Gateway.state = State(opts.state_file)
    print(f"MediPredict gateway on http://{opts.host}:{opts.port} -> {opts.bridge}")
    print(f"Allowed origins: {', '.join(opts.origin)}")
    print("Deliberately asleep:", Gateway.state.sleeping)
    ThreadingHTTPServer((opts.host, opts.port), Gateway).serve_forever()


if __name__ == "__main__":
    main()
