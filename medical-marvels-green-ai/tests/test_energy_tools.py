"""Energy report math, the routing batch's forced mode, the daily schedule and the idle-suspend file."""

import datetime as dt
import json
import sys
import time
import urllib.request
from pathlib import Path

SERVER = Path(__file__).resolve().parent.parent / "server"
sys.path.insert(0, str(SERVER))

import daily_traffic  # noqa: E402
import energy_report as R  # noqa: E402
from research_db import ResearchDB  # noqa: E402

UTC = dt.timezone.utc
T0 = dt.datetime(2026, 12, 3, 15, 0, 0, tzinfo=UTC)


def at(sec):
    return (T0 + dt.timedelta(seconds=sec)).isoformat()


def test_power_estimate_sample_and_hold(tmp_path):
    db = ResearchDB(str(tmp_path / "r.sqlite"))
    for sec, w in ((-10, 100.0), (30, 300.0), (90, 100.0)):
        db.add_reading("p", str(w), "W", at(sec))
    est = R.power_estimate(db, "p", T0, T0 + dt.timedelta(seconds=120))
    # 100 W for 30 s + 300 W for 60 s + 100 W for 30 s = 3000 + 18000 + 3000 W*s = 6.6667 Wh
    assert abs(est["wh_est"] - 6.6667) < 1e-3 and est["samples_inside"] == 2 and not est.get("low_confidence")
    short = R.power_estimate(db, "p", T0 + dt.timedelta(seconds=40), T0 + dt.timedelta(seconds=45))
    assert short["low_confidence"] and short["samples_inside"] == 0 and abs(short["wh_est"] - 300 * 5 / 3600) < 1e-4


def test_counter_never_reports_unchanged_as_zero(tmp_path):
    db = ResearchDB(str(tmp_path / "r.sqlite"))
    db.add_reading("k", "2.500", "kWh", at(0))
    db.add_reading("k", "2.500", "kWh", at(1))             # a re-report with the same value
    c = R.counter_energy(db, "k", T0, T0 + dt.timedelta(seconds=60))
    assert c["kwh_delta"] == 0 and "below meter resolution" in c["note"]
    db.add_reading("k", "2.550", "kWh", at(450))
    c = R.counter_energy(db, "k", T0, T0 + dt.timedelta(seconds=900))
    assert c["wh_delta"] == 50.0 and c["coverage"] == 0.5 and c["updates"] == 3
    assert R.counter_energy(db, "k", T0 + dt.timedelta(seconds=500), T0 + dt.timedelta(seconds=600))["kwh_delta"] is None


def test_prompt_rows_mark_shared_and_backup(tmp_path, monkeypatch):
    db = ResearchDB(str(tmp_path / "r.sqlite"))
    monkeypatch.setitem(R.PLUGS, "capo-bot", ("k", "p"))
    db.add_reading("p", "300", "W", at(-5))
    for rid, s, e, by in (("a", 0, 10, "main"), ("b", 5, 12, "main"), ("c", 30, 35, "main"), ("d", 1, 3, "backup")):
        db.log_prompt({"request_id": rid, "received_at": at(s), "ended_at": at(e), "served_by": by, "outcome": "answered"})
    rows = {r["request_id"]: r for r in R.prompt_rows(db, None)}
    assert rows["a"]["shared"] and rows["b"]["shared"] and not rows["c"]["shared"]
    assert "estimated" in rows["a"]["energy_label"] and "shared" in rows["a"]["energy_label"]
    assert "backup" in rows["d"]["note"]
    assert abs(rows["c"]["pc_wh_estimate"] - 300 * 5 / 3600) < 1e-4 and rows["c"]["low_confidence"]


def test_daily_schedule_is_identical_each_day():
    items = [{"question": f"q{i}"} for i in range(58)]
    a = daily_traffic.schedule(dt.date(2026, 12, 3), items, 24, "08:00", "23:00", 2026)
    b = daily_traffic.schedule(dt.date(2026, 12, 4), items, 24, "08:00", "23:00", 2026)
    assert len(a) == 24
    assert [(w.time(), q, g) for w, q, g in a] == [(w.time(), q, g) for w, q, g in b]
    assert all(8 <= w.hour < 23 for w, _, _ in a)


def test_visitors_cannot_force_a_mode_and_batch_diverts_visitors(tmp_path):
    from test_gateway_backup import fake_bridge, start_gateway
    main, MH = fake_bridge("main")
    p, port = start_gateway(tmp_path, f"http://127.0.0.1:{main.server_port}", None)
    try:
        req = urllib.request.Request(f"http://127.0.0.1:{port}/api/chat", method="POST",
                                     data=json.dumps({"messages": [{"role": "user", "content": "hi"}],
                                                      "force_mode": "thinking"}).encode(),
                                     headers={"Content-Type": "application/json", "Origin": "https://energyefficientai.org"})
        urllib.request.urlopen(req, timeout=20).read()
        assert "force_mode" not in MH.last_body                       # stripped by the gateway
    finally:
        p.terminate(); main.shutdown()


def test_bridge_force_mode_marks_batch(monkeypatch):
    import types
    import bridge
    route = {"model": "m", "mode": "direct", "reason": "r"}
    monkeypatch.setattr(bridge, "choose_route", lambda msgs, opts: dict(route))
    seen = {}

    class Stop(Exception):
        pass

    def fake_build(messages, r, opts):
        seen.update(r)
        raise Stop()
    monkeypatch.setattr(bridge, "build_payload", fake_build)
    h = bridge.Bridge.__new__(bridge.Bridge)
    h.opts = types.SimpleNamespace(server_name="", ollama="http://x", model="m")
    h._send = lambda obj: None
    bridge.Bridge.batch_until = 0
    for force, want in (("thinking", "thinking"), ("route", "direct")):
        try:
            h._answer([{"role": "user", "content": "x"}], time.monotonic(), force)
        except Stop:
            pass
        assert seen["mode"] == want and bridge.Bridge.batch_until > time.time()


def test_idle_suspend_file_overrides(tmp_path):
    import types
    import gateway
    f = tmp_path / "idle"
    gateway.Gateway.opts = types.SimpleNamespace(idle_suspend_file=str(f), idle_suspend=0.0)
    assert gateway.Gateway.idle_limit() == 0.0                  # no file: the command-line value
    f.write_text("30m")
    assert gateway.Gateway.idle_limit() == 1800.0
    f.write_text("0")
    assert gateway.Gateway.idle_limit() == 0.0
