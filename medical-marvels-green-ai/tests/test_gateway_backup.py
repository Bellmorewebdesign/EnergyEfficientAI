"""Atlas backup model: who answers when Capo-Bot is free, asleep, busy or unreachable, and fallback."""

import json
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

SERVER = Path(__file__).resolve().parent.parent / "server"


def fake_bridge(name, delay=0.0, up=True, port=0):
    """A stand-in bridge: /api/health, and /api/chat streaming a short answer tagged with its name."""
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            b = json.dumps({"service": "up", "ready": H.up, "model": "qwen3:8b", "active": 0, "queued": 0,
                            "training": False, "suspending": False}).encode()
            self.send_response(200); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)

        def do_POST(self):
            H.last_body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            H.calls += 1
            self.send_response(200); self.send_header("Content-Type", "application/x-ndjson"); self.end_headers()
            route = {"type": "route", "model": "qwen3:8b", "mode": "direct"}
            if name != "main":
                route["server"] = "Atlas (backup)"
            for ev in ({"type": "ack"}, route, {"type": "start"}):
                self.wfile.write((json.dumps(ev) + "\n").encode()); self.wfile.flush()
            time.sleep(H.delay)
            for ev in ({"type": "token", "text": f"answer from {name}"}, {"type": "done", "elapsed_s": 0.1}):
                self.wfile.write((json.dumps(ev) + "\n").encode()); self.wfile.flush()
    H.calls, H.delay, H.up = 0, delay, up
    srv = ThreadingHTTPServer(("127.0.0.1", port), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, H


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def start_gateway(tmp, main_url, backup_url, sleeping=False):
    port = free_port()
    state = tmp / f"state-{port}.json"
    if sleeping:
        state.write_text(json.dumps({"sleeping": True}))
    p = subprocess.Popen([sys.executable, str(SERVER / "gateway.py"), "--bridge", main_url, "--wake-cmd", "true",
                          "--wake-timeout", "3", "--idle-suspend", "0", "--port", str(port),
                          "--petition-db", str(tmp / f"p-{port}.sqlite"), "--state-file", str(state),
                          "--log-file", str(tmp / f"log-{port}.jsonl"), "--origin", "https://energyefficientai.org",
                          "--research-db", str(tmp / f"research-{port}.sqlite")]
                         + (["--backup-bridge", backup_url] if backup_url else []),
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(50):
        try:
            socket.create_connection(("127.0.0.1", port), 0.2).close()
            break
        except OSError:
            time.sleep(0.1)
    return p, port


def ask(port, messages=None):
    messages = messages or [{"role": "user", "content": "What is anemia?"}]
    req = urllib.request.Request(f"http://127.0.0.1:{port}/api/chat", method="POST",
                                 data=json.dumps({"messages": messages}).encode(),
                                 headers={"Content-Type": "application/json", "Origin": "https://energyefficientai.org"})
    with urllib.request.urlopen(req, timeout=30) as r:
        evs = [json.loads(l) for l in r if l.strip()]
    text = "".join(e.get("text", "") for e in evs if e["type"] == "token")
    route = next((e for e in evs if e["type"] == "route"), {})
    status = [e for e in evs if e["type"] == "status"]
    return text, route, status, evs


def status(port):
    req = urllib.request.Request(f"http://127.0.0.1:{port}/api/status", headers={"Origin": "https://energyefficientai.org"})
    return json.loads(urllib.request.urlopen(req, timeout=10).read())


@pytest.fixture
def servers():
    main, MH = fake_bridge("main")
    back, BH = fake_bridge("backup")
    yield (f"http://127.0.0.1:{main.server_port}", MH), (f"http://127.0.0.1:{back.server_port}", BH)
    main.shutdown(); back.shutdown()


def test_main_answers_when_free(servers, tmp_path):
    (mu, MH), (bu, BH) = servers
    p, port = start_gateway(tmp_path, mu, bu)
    try:
        text, route, st, _ = ask(port)
        assert text == "answer from main" and "server" not in route and BH.calls == 0
        assert status(port)["backup"] is True
    finally:
        p.terminate()


def test_backup_answers_right_away_while_main_is_asleep_and_wakes_it(servers, tmp_path):
    (mu, MH), (bu, BH) = servers
    p, port = start_gateway(tmp_path, "http://127.0.0.1:1", bu, sleeping=True)   # Capo-Bot off (asleep on purpose)
    try:
        assert status(port)["state"] == "asleep"
        t0 = time.monotonic()
        text, route, st, _ = ask(port)
        assert text == "answer from backup" and route["server"] == "Atlas (backup)"
        assert time.monotonic() - t0 < 3                          # no waiting for the wake
        assert st[0]["server"] == "backup" and "wakes" in st[0]["detail"]
        log = [json.loads(l) for l in (tmp_path / f"log-{port}.jsonl").read_text().splitlines()]
        assert any(r.get("event") == "wake_packet" for r in log)  # Capo-Bot was woken for what follows
        q = [r for r in log if r.get("event") == "question"][-1]
        assert q["served_by"] == "backup"
    finally:
        p.terminate()


def test_backup_takes_overflow_when_main_is_busy(servers, tmp_path):
    (mu, MH), (bu, BH) = servers
    MH.delay = 2.0
    p, port = start_gateway(tmp_path, mu, bu)
    try:
        out = {}
        t = threading.Thread(target=lambda: out.setdefault("first", ask(port)))
        t.start()
        time.sleep(0.6)
        second = ask(port)
        t.join()
        assert out["first"][0] == "answer from main"
        assert second[0] == "answer from backup" and "busy" in second[2][0]["detail"]
    finally:
        p.terminate()


def test_backup_answers_when_main_unreachable(servers, tmp_path):
    (mu, MH), (bu, BH) = servers
    p, port = start_gateway(tmp_path, "http://127.0.0.1:1", bu)
    try:
        text, route, st, _ = ask(port)
        assert text == "answer from backup" and "unreachable" in st[0]["detail"]
    finally:
        p.terminate()


def test_falls_back_to_main_path_when_backup_is_down(servers, tmp_path):
    (mu, MH), _ = servers
    p, port = start_gateway(tmp_path, mu, "http://127.0.0.1:1")
    try:
        MH.delay = 1.5
        out = {}
        t = threading.Thread(target=lambda: out.setdefault("first", ask(port)))
        t.start()
        time.sleep(0.5)
        second = ask(port)            # main busy, backup down: waits for main instead of failing
        t.join()
        assert second[0] == "answer from main" and out["first"][0] == "answer from main"
    finally:
        p.terminate()


def test_without_backup_nothing_changes(servers, tmp_path):
    (mu, MH), _ = servers
    p, port = start_gateway(tmp_path, mu, None)
    try:
        assert "backup" not in status(port)
        assert ask(port)[0] == "answer from main"
    finally:
        p.terminate()


def test_follow_up_goes_to_main_once_it_has_woken(servers, tmp_path):
    """Asleep: Atlas answers the first question and wakes Capo-Bot. Once Capo-Bot is up, the follow-up in the
    same conversation goes to Capo-Bot, with the whole conversation so far."""
    _, (bu, BH) = servers
    main_port = free_port()
    p, port = start_gateway(tmp_path, f"http://127.0.0.1:{main_port}", bu, sleeping=True)
    main = None
    try:
        first = ask(port)
        assert first[0] == "answer from backup"
        main, MH = fake_bridge("main", port=main_port)          # Capo-Bot finishes waking
        for _ in range(40):
            if status(port)["state"] == "ready":
                break
            time.sleep(0.25)
        assert status(port)["state"] == "ready"
        convo = [{"role": "user", "content": "What is anemia?"}, {"role": "assistant", "content": first[0]},
                 {"role": "user", "content": "What causes it?"}]
        follow = ask(port, convo)
        assert follow[0] == "answer from main" and "server" not in follow[1]
        assert MH.last_body["messages"] == convo                 # Capo-Bot sees the earlier turns
    finally:
        p.terminate()
        if main:
            main.shutdown()


def busy_bridge():
    """Awake, but a GPU job (e.g. training) has the GPU: health says not ready with gpu_job set."""
    class H(BaseHTTPRequestHandler):
        calls = 0

        def log_message(self, *a):
            pass

        def do_GET(self):
            b = json.dumps({"service": "up", "ready": False, "gpu_job": "distill.py", "training": True,
                            "active": 0, "queued": 0, "suspending": False}).encode()
            self.send_response(200); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)

        def do_POST(self):
            H.calls += 1
            self.send_response(503); self.end_headers()
    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, H


def test_gpu_job_on_main_goes_to_backup_without_waking(servers, tmp_path):
    _, (bu, BH) = servers
    busy, MH = busy_bridge()
    p, port = start_gateway(tmp_path, f"http://127.0.0.1:{busy.server_port}", bu)
    try:
        assert status(port)["state"] == "busy"
        text, route, st, _ = ask(port)
        assert text == "answer from backup" and "busy" in st[0]["detail"] and MH.calls == 0
        log = [json.loads(l) for l in (tmp_path / f"log-{port}.jsonl").read_text().splitlines()]
        assert not any(r.get("event") == "wake_packet" for r in log)
    finally:
        p.terminate(); busy.shutdown()


def test_gpu_job_without_backup_says_busy(tmp_path):
    busy, MH = busy_bridge()
    p, port = start_gateway(tmp_path, f"http://127.0.0.1:{busy.server_port}", None)
    try:
        text, route, st, evs = ask(port)
        assert any(e.get("code") == "busy" for e in evs if e["type"] == "error") and MH.calls == 0
    finally:
        p.terminate(); busy.shutdown()
