"""Research database, meter logger, prompt logging through the gateway, and the portal's usage tab."""

import json
import re
import sqlite3
import sys
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

SERVER = Path(__file__).resolve().parent.parent / "server"
sys.path.insert(0, str(SERVER))

from research_db import ResearchDB  # noqa: E402
import meter  # noqa: E402


def prompt(db, rid, conv, ip, at, **kw):
    db.log_prompt({"request_id": rid, "conversation_id": conv, "received_at": at, "ip": ip, "outcome": "answered",
                   "served_by": kw.get("served_by", "main"), "mode": kw.get("mode", "direct"),
                   "gpu_energy_wh": kw.get("wh", 0.1)})


def test_conversations_group_follow_ups_and_hide_ips(tmp_path):
    db = ResearchDB(str(tmp_path / "r.sqlite"))
    prompt(db, "1", "convAAAAAAAA", "1.1.1.1", "2026-12-03T10:00:00+00:00")
    prompt(db, "2", "convAAAAAAAA", "1.1.1.1", "2026-12-03T10:01:00+00:00", mode="thinking")   # follow-up
    prompt(db, "3", "convBBBBBBBB", "1.1.1.1", "2026-12-03T10:02:00+00:00")                   # new conversation
    prompt(db, "4", None, "2.2.2.2", "2026-12-03T11:00:00+00:00")       # old page without an id...
    prompt(db, "5", None, "2.2.2.2", "2026-12-03T11:20:00+00:00")       # ...within 30 min: same conversation
    prompt(db, "6", None, "2.2.2.2", "2026-12-03T13:00:00+00:00")       # 100 min later: a new one
    convs = db.conversations()
    assert len(convs) == 4
    a = next(c for c in convs if c["started"].startswith("2026-12-03T10:00"))
    assert a["questions"] == 2 and a["thinking"] == 1 and a["direct"] == 1
    db.set_excluded("1.1.1.1", True)
    assert len(db.conversations(db.excluded_ips())) == 2
    db.set_excluded("1.1.1.1", False)
    assert len(db.conversations(db.excluded_ips())) == 4


def test_readings_store_only_new_updates(tmp_path):
    db = ResearchDB(str(tmp_path / "r.sqlite"))
    assert db.add_reading("sensor.p", "391.2", "W", "2026-12-02T02:25:46+00:00")
    assert not db.add_reading("sensor.p", "391.2", "W", "2026-12-02T02:25:46+00:00")   # same update: ignored
    assert db.add_reading("sensor.p", "unavailable", None, "2026-12-02T02:26:00+00:00")
    assert db.add_reading("sensor.p", "403.9", "W", "2026-12-02T02:31:06+00:00")
    assert db.latest_reading("sensor.p")["value"] == 403.9
    assert [r["value"] for r in db.readings("sensor.p")] == [391.2, None, 403.9]


class FakeHA(BaseHTTPRequestHandler):
    states = {}
    seen_auth = []

    def log_message(self, *a):
        pass

    def do_GET(self):
        FakeHA.seen_auth.append(self.headers.get("Authorization"))
        if self.headers.get("Authorization") != "Bearer secret-token":
            self.send_response(401); self.end_headers(); return
        e = self.path.rsplit("/", 1)[-1]
        st = FakeHA.states[e]
        b = json.dumps({"entity_id": e, "state": st[0], "last_updated": st[1],
                        "attributes": {"unit_of_measurement": st[2]}}).encode()
        self.send_response(200); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)


def test_meter_logger_polls_and_dedupes_and_never_logs_the_token(tmp_path, capsys):
    tok = tmp_path / "ha-token"
    tok.write_text("secret-token\n"); tok.chmod(0o600)
    FakeHA.states = {"sensor.server_pc_power": ("391.2", "2026-12-02T02:25:46+00:00", "W"),
                     "sensor.server_pc_summation_delivered": ("2.4468", "2026-12-02T02:23:17+00:00", "kWh")}
    srv = ThreadingHTTPServer(("127.0.0.1", 0), FakeHA)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    db = ResearchDB(str(tmp_path / "r.sqlite"))
    logs = []
    t = threading.Thread(target=meter.poll_forever, args=(db, f"http://127.0.0.1:{srv.server_port}", "secret-token",
                                                         meter.DEFAULT_ENTITIES, 0.2, logs.append), daemon=True)
    t.start()
    time.sleep(0.7)
    FakeHA.states["sensor.server_pc_power"] = ("403.9", "2026-12-02T02:31:06+00:00", "W")
    time.sleep(0.7)
    srv.shutdown()
    assert [r["value"] for r in db.readings("sensor.server_pc_power")] == [391.2, 403.9]      # 7 polls, 2 rows
    assert len(db.readings("sensor.server_pc_summation_delivered")) == 1
    assert set(FakeHA.seen_auth) == {"Bearer secret-token"}
    assert not any("secret-token" in m for m in logs)


def test_gateway_logs_each_prompt_without_text(tmp_path):
    from test_gateway_backup import fake_bridge, start_gateway, ask
    main, MH = fake_bridge("main")
    p, port = start_gateway(tmp_path, f"http://127.0.0.1:{main.server_port}", None)
    try:
        rdb = ResearchDB(str(tmp_path / f"research-{port}.sqlite"))
        rdb.add_reading("sensor.server_pc_summation_delivered", "2.5", "kWh", "2026-12-03T10:00:00+00:00")
        rdb.add_reading("sensor.server_pc_power", "390", "W", "2026-12-03T10:00:05+00:00")
        convo = [{"role": "user", "content": "SECRET-QUESTION-TEXT about anemia"}]
        req = urllib.request.Request(f"http://127.0.0.1:{port}/api/chat", method="POST",
                                     data=json.dumps({"messages": convo, "conversation_id": "abc123def456"}).encode(),
                                     headers={"Content-Type": "application/json", "Origin": "https://energyefficientai.org",
                                              "CF-Connecting-IP": "203.0.113.9", "CF-IPCountry": "US"})
        urllib.request.urlopen(req, timeout=20).read()
        time.sleep(0.3)
        rows = rdb.prompts()
        assert len(rows) == 1
        r = rows[0]
        assert r["conversation_id"] == "abc123def456" and r["ip"] == "203.0.113.9" and r["country"] == "US"
        assert r["served_by"] == "main" and r["outcome"] == "answered" and r["ended_at"]
        assert r["kwh_start"] == 2.5 and r["kwh_start_updated"].startswith("2026-12-03T10:00:00")
        assert r["w_end"] == 390.0
        raw = (tmp_path / f"research-{port}.sqlite").read_bytes()
        assert b"SECRET-QUESTION-TEXT" not in raw                       # the question is never stored
    finally:
        p.terminate(); main.shutdown()


def test_portal_usage_tab(tmp_path):
    from test_signature_portal import gw as _gw  # noqa: F401  (fixture module import for helpers)
    import subprocess, socket
    d = tmp_path
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    db = ResearchDB(str(d / "research.sqlite"))
    prompt(db, "1", "convAAAAAAAA", "198.51.100.1", "2026-12-03T10:00:00+00:00")
    prompt(db, "2", "convAAAAAAAA", "198.51.100.1", "2026-12-03T10:01:00+00:00")
    prompt(db, "3", "convBBBBBBBB", "127.0.0.1", "2026-12-03T10:05:00+00:00", served_by="backup")
    gw = subprocess.Popen([sys.executable, str(SERVER / "gateway.py"), "--bridge", "http://127.0.0.1:1", "--wake-cmd", "true",
                           "--idle-suspend", "0", "--port", str(port), "--petition-db", str(d / "p.sqlite"),
                           "--state-file", str(d / "s.json"), "--log-file", str(d / "l.jsonl"), "--research-db",
                           str(d / "research.sqlite"), "--admin-password", "pw", "--admin-path", "portal-x",
                           "--insecure-cookies"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(50):
            try:
                socket.create_connection(("127.0.0.1", port), 0.2).close(); break
            except OSError:
                time.sleep(0.1)
        import http.client, urllib.parse
        def req(method, path, form=None, cookie=None):
            c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
            h = {"Host": f"127.0.0.1:{port}"}
            body = None
            if form is not None:
                body = urllib.parse.urlencode(form); h["Content-Type"] = "application/x-www-form-urlencoded"
                h["Origin"] = f"http://127.0.0.1:{port}"
            if cookie:
                h["Cookie"] = cookie
            c.request(method, path, body=body, headers=h); r = c.getresponse()
            return r.status, dict(r.getheaders()), r.read().decode()
        assert req("GET", "/portal-x/usage")[0] == 303                      # login required
        s, h, _ = req("POST", "/portal-x/login", {"username": "admin", "password": "pw"})
        cookie = re.search(r"(mp_portal=[^;]+)", h["Set-Cookie"]).group(1)
        s, h, b = req("GET", "/portal-x/usage", cookie=cookie)
        assert s == 200 and "<b>2</b> conversations" in b and "198.51.100.1" in b and "(you)" in b
        assert "AI demo usage" in b and 'href="/portal-x/"' in b                   # tabs
        assert "anemia" not in b.lower()
        csrf = re.search(r'name="csrf" value="([^"]+)"', b).group(1)
        req("POST", "/portal-x/usage/hide", {"csrf": csrf, "mine": "1"}, cookie)   # hide my own IP (127.0.0.1)
        s, h, b = req("GET", "/portal-x/usage", cookie=cookie)
        assert "<b>1</b> conversations" in b and "Your IP is hidden" in b
        assert req("POST", "/portal-x/usage/hide", {"mine": "1"}, cookie)[1].get("Location", "").endswith("/login")  # no CSRF
    finally:
        gw.terminate()


def test_meter_raises_when_stalled(tmp_path):
    import pytest
    tok_states = {"sensor.server_pc_power": ("100", "2026-12-02T02:25:46+00:00", "W"),
                  "sensor.server_pc_summation_delivered": ("1.0", "2026-12-02T02:25:46+00:00", "kWh")}
    FakeHA.states = tok_states
    srv = ThreadingHTTPServer(("127.0.0.1", 0), FakeHA)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    db = ResearchDB(str(tmp_path / "r.sqlite"))
    logs = []
    try:
        with pytest.raises(meter.Stalled):    # the same readings forever: nothing new -> stalled
            meter.poll_forever(db, f"http://127.0.0.1:{srv.server_port}", "secret-token", meter.DEFAULT_ENTITIES,
                               0.05, logs.append, heartbeat_s=0.1, stall_s=0.4, max_loops=200)
        assert any(m.startswith("heartbeat") for m in logs)
    finally:
        srv.shutdown()


class FakeHAHistory(BaseHTTPRequestHandler):
    seen = []

    def log_message(self, *a):
        pass

    def do_GET(self):
        FakeHAHistory.seen.append(self.path)
        if self.headers.get("Authorization") != "Bearer secret-token":
            self.send_response(401); self.end_headers(); return
        series = [[{"entity_id": "sensor.server_pc_power", "state": "300.5", "attributes": {"unit_of_measurement": "W"},
                    "last_updated": "2026-12-02T23:40:00+00:00"},
                   {"entity_id": "sensor.server_pc_power", "state": "310.0", "last_updated": "2026-12-02T23:40:05+00:00"}],
                  [{"entity_id": "sensor.server_pc_summation_delivered", "state": "8.5",
                    "last_updated": "2026-12-02T23:45:00+00:00"}]]
        b = json.dumps(series).encode()
        self.send_response(200); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)


def test_backfill_from_home_assistant_history(tmp_path):
    srv = ThreadingHTTPServer(("127.0.0.1", 0), FakeHAHistory)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    db = ResearchDB(str(tmp_path / "r.sqlite"))
    try:
        url = f"http://127.0.0.1:{srv.server_port}"
        added = meter.backfill(db, url, "secret-token", meter.DEFAULT_ENTITIES, "2026-12-02T23:30:00+00:00",
                               "2026-12-03T01:30:00+00:00", log=lambda *_: None)
        assert added == {"sensor.server_pc_power": 2, "sensor.server_pc_summation_delivered": 1}
        assert [r["value"] for r in db.readings("sensor.server_pc_power")] == [300.5, 310.0]
        again = meter.backfill(db, url, "secret-token", meter.DEFAULT_ENTITIES, "2026-12-02T23:30:00+00:00",
                               "2026-12-03T01:30:00+00:00", log=lambda *_: None)
        assert again == {}                                            # running it twice adds nothing
        assert "significant_changes_only=0" in FakeHAHistory.seen[0]
    finally:
        srv.shutdown()


def test_bulk_import_of_many_readings(tmp_path):
    import resource
    db = ResearchDB(str(tmp_path / "r.sqlite"))
    rows = [("sensor.p", str(300 + i % 50), "W", f"2026-12-02T{(i // 3600) % 24:02d}:{(i // 60) % 60:02d}:{i % 60:02d}+00:00")
            for i in range(20000)]
    soft, _ = resource.getrlimit(resource.RLIMIT_NOFILE)
    assert db.add_readings(rows) == {"sensor.p": 20000}
    assert db.add_readings(rows) == {}                       # idempotent
    for i in range(min(3000, soft * 3)):                     # many single inserts: connections must be closed
        db.add_reading("sensor.q", "1", "W", f"2026-12-03T00:00:{i:05d}+00:00")
    assert len(db.readings("sensor.q")) == min(3000, soft * 3)
