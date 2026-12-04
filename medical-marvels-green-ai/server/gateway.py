"""MediPredict gateway (runs on Atlas, the always-on home server).

The website talks to Atlas through the Cloudflare Tunnel. Atlas talks to the bridge on
Capo-Bot (the AI server) over the home network. Atlas never sleeps, so a question can arrive
while Capo-Bot is asleep: Atlas sends one wake packet for everyone waiting, holds each
question, and passes it on once the AI service is ready.

Auto-suspend: after --idle-suspend (default 30m) with no answers, counted from when the last
answer finished, Atlas puts Capo-Bot to sleep through the same guarded path the presenter uses
(refused while training, answering or queued). Status checks and page views don't reset it.

Run (Python 3.10+, no extra packages), see server/README.md for the full setup:
    python server/gateway.py --bridge http://CAPO-BOT-IP:8787 --gateway-key SHARED \\
        --mac AA:BB:CC:DD:EE:FF --presenter-token PRESENTER --site-dir /path/to/site

Endpoints
    GET  /api/status            {"state": "ready" | "asleep" | "waking" | "suspending" | "unavailable"}
    POST /api/chat              NDJSON: status events, then the bridge's own events
    POST /api/presenter/sleep   presenter only (Authorization: Bearer PRESENTER)
    POST /api/presenter/wake    presenter only
    POST /api/petition          sign the petition (JSON: first_name, last_name, email, role, consent)
    GET  /api/petition/count    {"count": n}
    GET  /<admin path>/login    signature portal (see admin_portal.py): login, all signature
                                details, search, CSV export, delete. The path is secret
                                (--admin-path) and every portal response is noindex.
    GET  /robots.txt            disallows everything
    GET  /anything-else         the website from --site-dir (petition included), if set;
                                served by Atlas alone, so it works while Capo-Bot sleeps

Request log (--log-file, one JSON line per question, never the question text):
    start_state, received_at, wake_packet_at, forwarded_s, first_token_s, total_s, model, mode,
    model_loaded, outcome. Suspend and wake events are logged too.
"""

from __future__ import annotations

import argparse
import datetime as dt
import itertools
import json
import mimetypes
import os
import re
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import base64
import hmac
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from petition import PetitionStore, RateLimiter  # noqa: E402
from admin_portal import Portal  # noqa: E402
from research_db import ResearchDB, utc_now  # noqa: E402
import uuid  # noqa: E402


def duration(text: str) -> float:
    """'30m', '5m', '90s', '1h' or plain seconds -> seconds."""
    m = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*([smh]?)\s*", str(text))
    if not m:
        raise argparse.ArgumentTypeError(f"bad duration: {text}")
    return float(m.group(1)) * {"": 1, "s": 1, "m": 60, "h": 3600}[m.group(2)]


def now_iso() -> str:
    return dt.datetime.now().astimezone().isoformat(timespec="milliseconds")


def magic_packet(mac: str, broadcast: str, port: int = 9):
    raw = bytes.fromhex(mac.replace(":", "").replace("-", ""))
    if len(raw) != 6:
        raise ValueError("bad MAC address")
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
        s.sendto(b"\xff" * 6 + raw * 16, (broadcast, port))


# --------------------------------------------------------------------------- shared state
class State:
    def __init__(self, path: str):
        self.path = path
        self.lock = threading.Condition()
        self.sleeping = False            # Capo-Bot was put to sleep on purpose (persisted)
        self.waking = False
        self.wake_started = None         # monotonic
        self.wake_packet_at = None       # ISO time the packet went out
        self.phase = None                # None | "checking" | "suspending"
        self.cancel_suspend = False
        self.in_flight = 0               # questions Atlas is holding or streaming
        self.main_active = 0             # answers streaming from Capo-Bot right now
        self.backup_active = 0           # answers streaming from Atlas's own backup model right now
        self.last_answer_end = time.monotonic()   # inactivity counts from here
        if os.path.exists(path):
            try:
                self.sleeping = bool(json.load(open(path)).get("sleeping"))
            except Exception:
                pass

    def save(self):
        tmp = self.path + ".tmp"
        with open(tmp, "w") as f:
            json.dump({"sleeping": self.sleeping, "at": now_iso()}, f)
        os.replace(tmp, self.path)

    def set_sleeping(self, value: bool):
        with self.lock:
            if self.sleeping != value:
                self.sleeping = value
                self.save()


class Log:
    def __init__(self, path):
        self.path, self.lock = path, threading.Lock()

    def write(self, **rec):
        line = json.dumps(rec)
        print(line, flush=True)
        if self.path:
            with self.lock, open(self.path, "a") as f:
                f.write(line + "\n")


# --------------------------------------------------------------------------- gateway
class Gateway(BaseHTTPRequestHandler):
    server_version = "MediPredictGateway/2"
    protocol_version = "HTTP/1.0"
    opts: argparse.Namespace
    state: State
    log: Log
    ids = itertools.count(1)
    _health_cache = (0.0, None)
    _health_lock = threading.Lock()

    # ---- bridge ----
    @classmethod
    def bridge_req(cls, path, data=None, timeout=2.0, backup=False):
        base = cls.opts.backup_bridge if backup else cls.opts.bridge
        key = (cls.opts.backup_key or cls.opts.gateway_key) if backup else cls.opts.gateway_key
        req = urllib.request.Request(
            base.rstrip("/") + path,
            data=None if data is None else json.dumps(data).encode(),
            headers={"Content-Type": "application/json", "X-Gateway-Key": key or ""},
            method="GET" if data is None else "POST")
        return urllib.request.urlopen(req, timeout=timeout)

    @classmethod
    def health(cls, fresh=False):
        """Bridge health or None. Read-only: never resets the idle timer or keep_alive."""
        with cls._health_lock:
            t, h = cls._health_cache
            if not fresh and time.monotonic() - t < 1.0:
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
        st = cls.state
        if st.phase == "suspending":
            return "suspending", "Going to sleep"
        h = cls.health(fresh)
        if h and h.get("ready"):
            if st.sleeping:
                st.set_sleeping(False)
            return "ready", ""
        if h and h.get("gpu_job"):
            return "busy", f"Running {h['gpu_job']}"   # awake, but a training/eval job has the GPU
        if st.waking:
            return "waking", "Starting the AI service" if h else "Powering on"
        if h is None and st.sleeping:
            return "asleep", ""
        return "unavailable", ""

    # ---- wake: one packet for everyone waiting ----
    @classmethod
    def wake(cls, reason="question"):
        st = cls.state
        with st.lock:
            if st.waking:
                return
            st.waking, st.wake_started, st.wake_packet_at = True, time.monotonic(), None
        threading.Thread(target=cls._wake_run, args=(reason,), daemon=True).start()

    @classmethod
    def _wake_run(cls, reason):
        st, o = cls.state, cls.opts
        try:
            if o.wake_cmd:
                subprocess.Popen(o.wake_cmd, shell=True)
            elif o.mac:
                magic_packet(o.mac, o.broadcast)
            st.wake_packet_at = now_iso()
            cls.log.write(event="wake_packet", at=st.wake_packet_at, reason=reason)
        except Exception as e:
            cls.log.write(event="wake_packet_failed", at=now_iso(), error=str(e))
        deadline = st.wake_started + o.wake_timeout
        while time.monotonic() < deadline:
            h = cls.health(fresh=True)
            if h and h.get("ready"):
                st.set_sleeping(False)
                with st.lock:
                    st.waking = False
                    st.last_answer_end = time.monotonic()   # a fresh wake gets a full idle window
                    st.lock.notify_all()
                cls.log.write(event="ready", at=now_iso(), wake_s=round(time.monotonic() - st.wake_started, 2))
                return
            time.sleep(0.25)
        with st.lock:
            st.waking = False
            st.lock.notify_all()
        cls.log.write(event="wake_timeout", at=now_iso())

    # ---- guarded sleep: shared by the presenter and the idle timer ----
    @classmethod
    def guarded_sleep(cls, reason):
        st = cls.state
        with st.lock:
            if st.phase or st.waking or st.sleeping:
                return 409, {"ok": False, "reason": "already sleeping or changing state"}
            if st.in_flight:
                return 409, {"ok": False, "busy": ["active"]}
            st.phase, st.cancel_suspend = "checking", False
        try:
            h = cls.health(fresh=True)
            if not h:
                return 409, {"ok": False, "reason": "AI server isn't answering"}
            busy = [k for k in ("training", "active", "queued") if h.get(k)]
            if busy:
                return 409, {"ok": False, "busy": busy}
            # Last chance for a newly arrived question to call the suspend off.
            with st.lock:
                if st.cancel_suspend or st.in_flight:
                    cls.log.write(event="suspend_cancelled", at=now_iso(), reason="question arrived")
                    return 409, {"ok": False, "reason": "a question arrived"}
                st.phase = "suspending"
            try:
                with cls.bridge_req("/api/sleep", {}, timeout=5) as r:
                    ok = bool(json.loads(r.read()).get("ok"))
            except urllib.error.HTTPError as e:
                try:
                    return 409, json.loads(e.read())
                except Exception:
                    return 409, {"ok": False}
            except Exception:
                return 409, {"ok": False, "reason": "couldn't reach the AI server"}
            if not ok:
                return 409, {"ok": False}
            st.set_sleeping(True)
            cls.log.write(event="suspend", at=now_iso(), reason=reason)
            # Wait until Capo-Bot is really down, so no question is sent into a sleeping PC.
            deadline = time.monotonic() + cls.opts.suspend_timeout
            while time.monotonic() < deadline and cls.health(fresh=True) is not None:
                time.sleep(0.25)
            if cls.health(fresh=True) is not None:
                st.set_sleeping(False)
                cls.log.write(event="suspend_failed", at=now_iso())
                return 409, {"ok": False, "reason": "the AI server didn't go to sleep"}
            cls.log.write(event="asleep", at=now_iso())
            return 200, {"ok": True, "state": "asleep"}
        finally:
            with st.lock:
                st.phase = None
                st.lock.notify_all()

    @classmethod
    def idle_limit(cls) -> float:
        """Idle seconds before suspending Capo-Bot. --idle-suspend-file (if it exists) overrides --idle-suspend,
        so a test schedule can switch sleep on and off without restarting the gateway."""
        f = cls.opts.idle_suspend_file
        if f and os.path.exists(f):
            try:
                return duration(open(f).read().strip() or "0")
            except Exception:
                pass
        return cls.opts.idle_suspend

    @classmethod
    def idle_loop(cls):
        st, o = cls.state, cls.opts
        while True:
            time.sleep(o.idle_check)
            limit = cls.idle_limit()
            if limit <= 0:
                continue
            with st.lock:
                idle_for = time.monotonic() - st.last_answer_end
                eligible = not (st.sleeping or st.waking or st.phase or st.in_flight)
            if eligible and idle_for >= limit:
                code, res = cls.guarded_sleep("idle")
                if code != 200:
                    cls.log.write(event="idle_suspend_skipped", at=now_iso(), idle_s=round(idle_for, 1), result=res)

    # ---- HTTP ----
    def _cors(self):
        origin = self.headers.get("Origin", "")
        if origin in self.opts.origin:
            self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Vary", "Origin")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.send_header("Access-Control-Allow-Credentials", "true")   # petition cooldown cookie

    def _json(self, code, obj, headers=None):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self._cors()
        for k, v in (headers or []):
            self.send_header(k, v)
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

    # ---- petition (Atlas only; works while Capo-Bot sleeps) ----
    petition: PetitionStore
    flood = RateLimiter(limit=300, window=600)   # whole-form flood guard; no per-IP signing limit
    portal: Portal

    def _client(self):
        return self.headers.get("CF-Connecting-IP") or self.client_address[0]

    def _petition_sign(self):
        if not self._origin_ok():
            return self._json(403, {"ok": False, "error": "origin"})
        if not self.flood.allow("all"):
            return self._json(429, {"ok": False, "error": "rate_limited",
                                    "message": "The petition is getting a lot of signatures right now. Please try again in a few minutes."})
        try:
            length = min(int(self.headers.get("Content-Length", 0)), 10_000)
            data = json.loads(self.rfile.read(length) or b"{}")
        except Exception:
            return self._json(400, {"ok": False, "error": "invalid", "errors": {"form": "Invalid submission."}})
        if isinstance(data, dict) and (data.get("website") or "").strip():
            return self._json(201, {"ok": True})        # spam-trap field filled: pretend success, store nothing
        rec, errors = self.petition.validate(data)
        if errors:
            return self._json(400, {"ok": False, "error": "invalid", "errors": errors})
        if self._cooldown_active():
            # Same browser signed less than a minute ago: answer exactly like a success, store nothing.
            self.log.write(event="petition_cooldown", at=now_iso())
            return self._json(201, {"ok": True, "count": self.petition.count(), "goal": self.opts.petition_goal})
        result = self.petition.add(rec, {"ip": self._client(), "country": self.headers.get("CF-IPCountry"),
                                         "user_agent": self.headers.get("User-Agent")})
        if result == "duplicate":
            return self._json(409, {"ok": False, "error": "duplicate",
                                    "message": "This email has already signed. Thank you!",
                                    "count": self.petition.count(), "goal": self.opts.petition_goal},
                              [("Set-Cookie", self._cooldown_cookie())])   # no trying other emails right away
        self.log.write(event="petition_signed", at=now_iso(), count=self.petition.count())
        return self._json(201, {"ok": True, "count": self.petition.count(), "goal": self.opts.petition_goal},
                          [("Set-Cookie", self._cooldown_cookie())])

    # ---- signing cooldown: one signature per browser per minute, never shown to the visitor ----
    COOLDOWN_S = 60
    _cooldown_key = os.urandom(32)

    def _cooldown_cookie(self) -> str:
        ts = str(int(time.time()))
        sig = hmac.new(self._cooldown_key, ts.encode(), "sha256").hexdigest()[:32]
        secure = "" if getattr(self.opts, "insecure_cookies", False) else "; Secure"
        return f"mp_cd={ts}.{sig}; Max-Age={self.COOLDOWN_S}; Path=/api/petition; HttpOnly; SameSite=Strict{secure}"

    def _cooldown_left(self) -> int:
        """Seconds left on this browser's signing lock (0 = none)."""
        for part in (self.headers.get("Cookie") or "").split(";"):
            k, _, v = part.strip().partition("=")
            ts, _, sig = v.partition(".")
            if k == "mp_cd" and ts.isdigit() and hmac.compare_digest(
                    sig, hmac.new(self._cooldown_key, ts.encode(), "sha256").hexdigest()[:32]):
                return max(0, int(self.COOLDOWN_S - (time.time() - int(ts))))
        return 0

    def _cooldown_active(self) -> bool:
        for part in (self.headers.get("Cookie") or "").split(";"):
            k, _, v = part.strip().partition("=")
            if k != "mp_cd":
                continue
            ts, _, sig = v.partition(".")
            good = hmac.new(self._cooldown_key, ts.encode(), "sha256").hexdigest()[:32]
            if ts.isdigit() and hmac.compare_digest(sig, good) and time.time() - int(ts) < self.COOLDOWN_S:
                return True
        return False

    def do_GET(self):
        url = urllib.parse.urlparse(self.path)
        path = url.path
        if self.portal.matches(path):
            return self.portal.handle(self, "GET", path, url.query)
        if path == "/robots.txt":
            body = b"User-agent: *\nDisallow: /\n"
            self.send_response(200)
            self.send_header("Content-Type", "text/plain")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            return self.wfile.write(body)
        if path.rstrip("/") == "/api/petition/session":
            # Lets the page show the confirmation instead of a form right after this browser signed.
            if not self._origin_ok():
                return self.send_error(403)
            left = self._cooldown_left()
            return self._json(200, {"signed": left > 0, "for_s": left, "count": self.petition.count(),
                                    "goal": self.opts.petition_goal})
        if path.rstrip("/") == "/api/petition/count":
            return self._json(200, {"count": self.petition.count(), "goal": self.opts.petition_goal})
        if path.rstrip("/") == "/api/status":
            if not self._origin_ok():
                return self.send_error(403)
            state, detail = self.current()        # read-only: no timer is touched
            out = {"state": state}
            if self.opts.backup_bridge:
                out["backup"] = True                  # Atlas answers while Capo-Bot is asleep or busy
            if detail:
                out["detail"] = detail
            if state == "waking" and self.state.wake_started:
                out["elapsed_s"] = round(time.monotonic() - self.state.wake_started, 1)
            return self._json(200, out)
        if path.rstrip("/") == "/api/telemetry":
            # Readings from Capo-Bot when it's up. Never wakes it and never touches the idle timer.
            if not self._origin_ok():
                return self.send_error(403)
            state, _ = self.current()
            out = {"state": state}
            if state == "ready":
                try:
                    with self.bridge_req("/api/telemetry", timeout=3.0) as r:
                        out["readings"] = json.loads(r.read())
                except Exception:
                    out["readings"] = None
            return self._json(200, out)
        if path.startswith("/api/"):
            return self.send_error(404)
        return self._static(path)

    def _static(self, path):
        """The website, served by Atlas alone (works while Capo-Bot sleeps)."""
        root = self.opts.site_dir
        if not root:
            return self.send_error(404)
        rel = urllib.parse.unquote(path).lstrip("/") or "index.html"
        full = os.path.realpath(os.path.join(root, rel))
        if os.path.isdir(full):
            full = os.path.join(full, "index.html")
        if not full.startswith(os.path.realpath(root) + os.sep) or not os.path.isfile(full):
            return self.send_error(404)
        with open(full, "rb") as f:
            body = f.read()
        self.send_response(200)
        self.send_header("Content-Type", mimetypes.guess_type(full)[0] or "application/octet-stream")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        if self.portal.matches(urllib.parse.urlparse(self.path).path):
            return self.portal.handle(self, "POST", urllib.parse.urlparse(self.path).path)
        path = self.path.rstrip("/")
        if path == "/api/petition":
            return self._petition_sign()
        if path.startswith("/api/presenter/"):
            return self._presenter(path.rsplit("/", 1)[-1])
        if path != "/api/chat":
            return self.send_error(404)
        if not self._origin_ok():
            return self.send_error(403, "origin not allowed")
        length = min(int(self.headers.get("Content-Length", 0)), 200_000)
        body = self.rfile.read(length)
        st = self.state
        with st.lock:
            st.in_flight += 1
            if st.phase == "checking":
                st.cancel_suspend = True        # call off a suspend that hasn't started yet
        self.send_response(200)
        self._cors()
        self.send_header("Content-Type", "application/x-ndjson")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()
        self.close_connection = True
        rec = {"event": "question", "id": next(self.ids), "received_at": now_iso()}
        conv, team = "", False
        try:
            j = json.loads(body or b"{}")
            conv, team = str(j.get("conversation_id") or ""), j.get("team") is True
        except Exception:
            pass
        with st.lock:
            main_active = st.main_active
        research = {"request_id": str(uuid.uuid4()), "received_at": utc_now(),
                    "conversation_id": conv[:64] if re.fullmatch(r"[A-Za-z0-9_-]{8,64}", conv) else None,
                    "ip": self._client() if self.opts.store_visitor_ip else None,
                    "country": self.headers.get("CF-IPCountry"), "team": int(team),
                    "main_active_start": main_active, **self._meter_snapshot("start")}
        t0 = time.monotonic()
        try:
            self._chat(body, rec, t0)
        except (BrokenPipeError, ConnectionResetError):
            rec["outcome"] = "visitor_left"
        finally:
            with st.lock:
                st.in_flight -= 1
                if rec.get("forwarded_s") is not None:
                    st.last_answer_end = time.monotonic()   # inactivity counts from here
            rec["total_s"] = round(time.monotonic() - t0, 3)
            self.log.write(**rec)
            if self.research:
                try:
                    research.update({k: rec.get(k) for k in (
                        "served_by", "start_state", "model", "mode", "first_token_s", "total_s", "outcome",
                        "output_tokens", "gen_s", "gpu_energy_wh", "gpu_avg_w", "energy_method")},
                        model_loaded=None if rec.get("model_loaded") is None else int(bool(rec.get("model_loaded"))),
                        woke_main=rec.get("woke_main", 0), ended_at=utc_now(), **self._meter_snapshot("end"))
                    self.research.log_prompt(research)
                except Exception as ex:      # research logging must never break answering
                    self.log.write(event="research_log_failed", at=now_iso(), error=str(ex))

    def _send(self, obj):
        self.wfile.write((json.dumps(obj) + "\n").encode())
        self.wfile.flush()

    def _wait_phase(self):
        st = self.state
        with st.lock:
            while st.phase:
                st.lock.wait(0.5)
                if st.phase == "suspending":
                    return True
        return False

    research: ResearchDB | None = None

    def _meter_snapshot(self, when: str) -> dict:
        """Newest Capo-Bot plug readings (value + the sensor's own last_updated) from the meter logger."""
        if not self.research:
            return {}
        out = {}
        for key, entity in (("kwh", self.opts.meter_kwh), ("w", self.opts.meter_power)):
            r = self.research.latest_reading(entity) if entity else None
            out[f"{key}_{when}"] = r["value"] if r else None
            out[f"{key}_{when}_updated"] = r["updated"] if r else None
        return out

    # ---- backup model on Atlas ----
    def _pick_backup(self):
        """(reason shown to the visitor, wake Capo-Bot?) when Atlas's backup should answer, else None.

        Capo-Bot stays the main server: Atlas only answers while Capo-Bot is asleep, waking, going to
        sleep or unreachable, or when Capo-Bot is already answering someone and Atlas is free."""
        if not self.opts.backup_bridge:
            return None
        st = self.state
        with st.lock:
            if st.backup_active:
                return None                      # backup busy: the main server takes it (or queues it)
            phase, main_busy = st.phase, st.main_active > 0
        if phase:
            return "Answered by Atlas (backup) while the main server goes to sleep", False
        state, _ = self.current(fresh=True)
        if state == "asleep":
            return "Answered by Atlas (backup) while the main server wakes", True
        if state == "waking":
            return "Answered by Atlas (backup) while the main server wakes", False
        if state == "unavailable":
            return "Answered by Atlas (backup): the main server is unreachable", False
        if state == "busy" or main_busy:
            return "Answered by Atlas (backup): the main server is busy", False
        return None

    def _forward(self, body, rec, t0, backup=False):
        """Stream one answer from a bridge to the visitor. Returns "ok", "error", or "connect_failed"
        (nothing was sent yet, so the caller can still try the other server)."""
        st = self.state
        counter = "backup_active" if backup else "main_active"
        with st.lock:
            setattr(st, counter, getattr(st, counter) + 1)
        sent = False
        try:
            payload = json.loads(body or b"{}")
            if isinstance(payload, dict):
                payload.pop("force_mode", None)          # test-only field: visitors can never force a mode
                payload.pop("team", None)
            with self.bridge_req("/api/chat", payload, timeout=self.opts.answer_timeout,
                                 backup=backup) as res:
                for raw in res:
                    if not raw.strip():
                        continue
                    self.wfile.write(raw if raw.endswith(b"\n") else raw + b"\n")
                    self.wfile.flush()
                    sent = True
                    try:
                        ev = json.loads(raw)
                    except Exception:
                        continue
                    t = ev.get("type")
                    if t == "route":
                        rec["model"], rec["mode"] = ev.get("model"), ev.get("mode")
                        rec.setdefault("model_loaded", True)
                    elif t == "loading":
                        rec["model_loaded"] = False
                    elif t in ("start", "token") and "first_token_s" not in rec:
                        rec["first_token_s"] = round(time.monotonic() - t0, 3)
                    elif t == "done":
                        rec["outcome"] = "answered"
                        rec.update(output_tokens=ev.get("tokens"), gen_s=ev.get("gen_s"),
                                   gpu_energy_wh=ev.get("energy_wh"), gpu_avg_w=ev.get("power_avg_w"),
                                   energy_method=ev.get("energy_method"))
                    elif t == "error":
                        rec["outcome"] = "error"
            return "ok"
        except urllib.error.HTTPError as e:
            if not sent and backup:
                return "connect_failed"
            self._send({"type": "error", "code": "bad_request" if e.code == 400 else "unavailable"})
            rec["outcome"] = f"bridge_http_{e.code}"
            return "error"
        except (urllib.error.URLError, TimeoutError, OSError):
            if not sent and backup:
                return "connect_failed"
            self._send({"type": "error", "code": "unavailable"})
            rec["outcome"] = "bridge_unreachable"
            return "error"
        finally:
            with st.lock:
                setattr(st, counter, getattr(st, counter) - 1)

    def _chat(self, body, rec, t0):
        st = self.state
        pick = self._pick_backup()
        if pick:
            reason, wake = pick
            if wake:
                self.wake("question answered by backup")
                rec["woke_main"] = 1
            rec.update(served_by="backup", backup_reason=reason, start_state=self.current()[0])
            self._send({"type": "status", "state": "ready", "server": "backup", "detail": reason})
            rec["forwarded_s"] = round(time.monotonic() - t0, 3)
            if self._forward(body, rec, t0, backup=True) != "connect_failed":
                return
            rec.update(served_by="main", backup_failed=True)   # backup down: fall back to the main path
            rec.pop("forwarded_s", None)
        # A suspend that was already committed: wait until Capo-Bot is down, then wake it.
        with st.lock:
            phase = st.phase
        if phase == "checking":
            self._wait_phase()
        with st.lock:
            phase = st.phase
        if phase == "suspending":
            rec["start_state"] = "suspending"
            self._send({"type": "status", "state": "waking", "detail": "Finishing going to sleep, then waking"})
            with st.lock:
                while st.phase:
                    st.lock.wait(0.5)
                    self._send({"type": "status", "state": "waking", "detail": "Finishing going to sleep, then waking",
                                "elapsed_s": round(time.monotonic() - t0, 1)})
        state, _ = self.current(fresh=True)
        rec.setdefault("start_state", state)
        if state == "unavailable":
            self._send({"type": "status", "state": "unavailable"})
            self._send({"type": "error", "code": "unavailable"})
            rec["outcome"] = "unavailable"
            return
        if state == "busy":          # awake but running a GPU job, and no backup to answer instead
            self._send({"type": "status", "state": "busy"})
            self._send({"type": "error", "code": "busy"})
            rec["outcome"] = "busy"
            return
        if state != "ready":
            if state == "asleep":
                self._send({"type": "status", "state": "asleep"})
            self.wake()
            rec["woke_main"] = 1
            last = 0.0
            while True:
                with st.lock:
                    waking = st.waking
                    if waking:
                        st.lock.wait(0.25)
                if not waking:
                    state, _ = self.current(fresh=True)
                    if state == "ready":
                        break
                    self._send({"type": "error", "code": "wake_timeout"})
                    rec.update(outcome="wake_timeout", wake_packet_at=st.wake_packet_at)
                    return
                now = time.monotonic()
                if now - last >= 1.0:
                    last = now
                    _, detail = self.current()
                    self._send({"type": "status", "state": "waking", "detail": detail,
                                "elapsed_s": round(now - st.wake_started, 1)})
            rec["wake_packet_at"] = st.wake_packet_at
        self._send({"type": "status", "state": "ready"})
        rec["forwarded_s"] = round(time.monotonic() - t0, 3)
        rec.setdefault("served_by", "main")
        self._forward(body, rec, t0)

    def _presenter(self, action):
        token = self.opts.presenter_token
        if not token or self.headers.get("Authorization") != f"Bearer {token}":
            return self.send_error(403)
        if action == "wake":
            self.wake("presenter")
            return self._json(202, {"ok": True, "state": "waking"})
        if action == "sleep":
            code, res = self.guarded_sleep("presenter")
            return self._json(code, res)
        return self.send_error(404)

    def log_message(self, fmt, *args):
        if self.opts.verbose:
            super().log_message(fmt, *args)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bridge", required=True, help="bridge URL on Capo-Bot, e.g. http://192.168.1.50:8787")
    ap.add_argument("--gateway-key", default=os.environ.get("MEDIPREDICT_GATEWAY_KEY"))
    ap.add_argument("--no-visitor-ip", dest="store_visitor_ip", action="store_false",
                    default=os.environ.get("MEDIPREDICT_STORE_VISITOR_IP", "1") != "0",
                    help="don't store demo visitors' IP addresses (school-safe: no student PII). Country is still kept")
    ap.add_argument("--research-db", default=os.environ.get("MEDIPREDICT_RESEARCH_DB", "research.sqlite"),
                    help="SQLite file for the prompt log, smart-plug readings and demo usage ('' to turn off)")
    ap.add_argument("--meter-kwh", default=os.environ.get("MEDIPREDICT_METER_KWH", "sensor.server_pc_summation_delivered"))
    ap.add_argument("--meter-power", default=os.environ.get("MEDIPREDICT_METER_POWER", "sensor.server_pc_power"))
    ap.add_argument("--backup-bridge", default=os.environ.get("MEDIPREDICT_BACKUP_BRIDGE"),
                    help="a second bridge on Atlas with its own model, e.g. http://127.0.0.1:8790: it answers while "
                         "Capo-Bot is asleep, waking or unreachable, and takes overflow when Capo-Bot is busy")
    ap.add_argument("--backup-key", default=os.environ.get("MEDIPREDICT_BACKUP_KEY"),
                    help="key for the backup bridge (default: --gateway-key)")
    ap.add_argument("--presenter-token", default=os.environ.get("MEDIPREDICT_PRESENTER_TOKEN"))
    ap.add_argument("--origin", action="append", default=[], help="website origin allowed (repeatable)")
    ap.add_argument("--mac", help="Capo-Bot's network card MAC address, for Wake-on-LAN")
    ap.add_argument("--broadcast", default="255.255.255.255")
    ap.add_argument("--wake-cmd", help="command to wake Capo-Bot instead of Wake-on-LAN")
    ap.add_argument("--wake-timeout", type=duration, default=duration("120s"))
    ap.add_argument("--idle-suspend", type=duration, default=duration(os.environ.get("MEDIPREDICT_IDLE_SUSPEND", "30m")),
                    help="suspend Capo-Bot after this long with no answers (0 = never)")
    ap.add_argument("--idle-suspend-file", default=os.environ.get("MEDIPREDICT_IDLE_SUSPEND_FILE"),
                    help="file holding the idle time (e.g. 30m, or 0 for never); read on every check, overrides --idle-suspend")
    ap.add_argument("--idle-check", type=duration, default=duration("15s"), help="how often to check the idle timer")
    ap.add_argument("--suspend-timeout", type=duration, default=duration("60s"), help="wait this long for Capo-Bot to go down")
    ap.add_argument("--answer-timeout", type=duration, default=duration("10m"))
    ap.add_argument("--site-dir", help="serve this website folder (petition included) from Atlas")
    ap.add_argument("--petition-db", default="petition.sqlite", help="SQLite file for petition signatures")
    ap.add_argument("--admin-password", default=os.environ.get("MEDIPREDICT_ADMIN_PASSWORD"),
                    help="signature portal password; without it the portal is switched off (404)")
    ap.add_argument("--petition-goal", type=int, default=int(os.environ.get("MEDIPREDICT_PETITION_GOAL", "1000")),
                    help="signature goal shown on the site's progress meter and in the portal")
    ap.add_argument("--admin-user", default=os.environ.get("MEDIPREDICT_ADMIN_USER", "admin"))
    ap.add_argument("--admin-path", default=os.environ.get("MEDIPREDICT_ADMIN_PATH", "admin"),
                    help="secret URL path of the signature portal, e.g. portal-3f9c1a7b2e")
    ap.add_argument("--admin-tz", default=os.environ.get("MEDIPREDICT_ADMIN_TZ", "America/New_York"),
                    help="time zone for times shown in the portal")
    ap.add_argument("--insecure-cookies", action="store_true",
                    help="local testing over plain http only: portal cookie without Secure")
    ap.add_argument("--state-file", default="gateway-state.json")
    ap.add_argument("--log-file", default="gateway-requests.jsonl")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8788)
    ap.add_argument("--verbose", action="store_true")
    opts = ap.parse_args()
    if not opts.origin:
        opts.origin = ["https://bellmorewebdesign.github.io", "https://energyefficientai.org"]
    if not (opts.mac or opts.wake_cmd):
        print("Warning: no --mac or --wake-cmd, so Atlas can't wake Capo-Bot.")
    Gateway.opts = opts
    Gateway.state = State(opts.state_file)
    Gateway.log = Log(opts.log_file)
    Gateway.petition = PetitionStore(opts.petition_db)
    Gateway.research = ResearchDB(opts.research_db) if opts.research_db else None
    Gateway.portal = Portal(opts, Gateway.petition, Gateway.log, Gateway.research)
    if opts.admin_password:
        print(f"Signature portal: {Gateway.portal.base}/login (user {Gateway.portal.user})")
    threading.Thread(target=Gateway.idle_loop, daemon=True).start()
    Gateway.log.write(event="gateway_start", at=now_iso(), bridge=opts.bridge, idle_suspend_s=opts.idle_suspend,
                      sleeping=Gateway.state.sleeping, site_dir=opts.site_dir)
    ThreadingHTTPServer((opts.host, opts.port), Gateway).serve_forever()


if __name__ == "__main__":
    main()
