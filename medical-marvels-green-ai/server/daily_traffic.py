#!/usr/bin/env python3
"""The same scheduled demo questions every test day, through the real gateway (run on Atlas).

    python3 server/daily_traffic.py --days 2026-12-03,2026-12-04 --sleep off,on

Each day gets the SAME schedule (fixed seed): --sessions conversations at fixed times between --from and --to
(local time), each 1-3 questions from the demo eval set, 20-60 s apart, like a visitor reading answers. Questions go
through the gateway exactly like visitors' (so waking, the backup and routing all behave as live), with
conversation ids starting "traffic-" so reports can tell them apart. At local midnight before each test day it writes
the gateway's idle-suspend file: "off" -> 0 (Capo-Bot never sleeps), "on" -> --idle (default 30m).
Leave it running (nohup) for the whole test. It logs only times and outcomes, never question text.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import random
import secrets
import time
import urllib.request
from pathlib import Path

try:
    from zoneinfo import ZoneInfo
    LOCAL = ZoneInfo("America/New_York")
except Exception:  # pragma: no cover
    LOCAL = dt.timezone(dt.timedelta(hours=-5))

HERE = Path(__file__).resolve().parent


def schedule(day: dt.date, items: list, sessions: int, start: str, end: str, seed: int) -> list:
    """[(when, [conversation questions...])] for one day; identical for every day with the same seed."""
    rng = random.Random(seed)
    h0, m0 = map(int, start.split(":"))
    h1, m1 = map(int, end.split(":"))
    lo, hi = h0 * 60 + m0, h1 * 60 + m1
    out = []
    for minute in sorted(rng.sample(range(lo, hi), sessions)):
        k = rng.choice([1, 1, 2, 2, 3])
        qs = [rng.randrange(len(items)) for _ in range(k)]
        gaps = [rng.randint(20, 60) for _ in range(k)]
        when = dt.datetime.combine(day, dt.time(minute // 60, minute % 60), LOCAL)
        out.append((when, qs, gaps))
    return out


def ask(gateway: str, messages: list, conv: str) -> dict:
    req = urllib.request.Request(gateway.rstrip("/") + "/api/chat", method="POST",
                                 data=json.dumps({"messages": messages, "conversation_id": conv}).encode(),
                                 headers={"Content-Type": "application/json", "Origin": "https://energyefficientai.org"})
    text, served, mode, ok = "", "main", None, False
    with urllib.request.urlopen(req, timeout=900) as r:
        for line in r:
            if not line.strip():
                continue
            e = json.loads(line)
            t = e.get("type")
            if t == "token":
                text += e.get("text", "")
            elif t == "route":
                mode = e.get("mode")
                served = "backup" if e.get("server") else "main"
            elif t == "done":
                ok = True
    return {"answer": text, "served": served, "mode": mode, "ok": ok}


def sleep_until(t: dt.datetime) -> None:
    while True:
        left = (t - dt.datetime.now(LOCAL)).total_seconds()
        if left <= 0:
            return
        time.sleep(min(left, 60))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--days", required=True, help="comma list of local dates, e.g. 2026-12-03,2026-12-04")
    ap.add_argument("--sleep", required=True, help="comma list, one per day: off or on")
    ap.add_argument("--idle", default="30m")
    ap.add_argument("--idle-file", default=str(Path.home() / "medipredict/data/idle_suspend"))
    ap.add_argument("--gateway", default="http://127.0.0.1:8788")
    ap.add_argument("--eval", default=str(HERE.parent / "data/eval/demo_eval_v1.json"))
    ap.add_argument("--sessions", type=int, default=24)
    ap.add_argument("--from", dest="t_from", default="08:00")
    ap.add_argument("--to", dest="t_to", default="23:00")
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args(argv)
    days = [dt.date.fromisoformat(d) for d in a.days.split(",")]
    modes = a.sleep.split(",")
    if len(days) != len(modes) or any(m not in ("on", "off") for m in modes):
        raise SystemExit("--days and --sleep need one entry each, sleep = on/off")
    items = json.loads(Path(a.eval).read_text())["items"]
    for day, mode in zip(days, modes):
        midnight = dt.datetime.combine(day, dt.time(0), LOCAL)
        sleep_until(midnight)
        Path(a.idle_file).write_text(a.idle if mode == "on" else "0")
        print(f"{day}: sleep {mode} (idle-suspend {a.idle if mode == 'on' else '0'})", flush=True)
        for when, qs, gaps in schedule(day, items, a.sessions, a.t_from, a.t_to, a.seed):
            if when < dt.datetime.now(LOCAL):
                continue
            sleep_until(when)
            conv = "traffic-" + secrets.token_hex(8)
            history = []
            for qi, gap in zip(qs, gaps):
                it = items[qi]
                msgs = (history or list(it.get("context") or [])) + [{"role": "user", "content": it["question"]}]
                t0 = time.monotonic()
                try:
                    r = ask(a.gateway, msgs, conv)
                    history = msgs + [{"role": "assistant", "content": r["answer"]}]
                    print(f"  {dt.datetime.now(LOCAL):%H:%M:%S} {conv} {r['served']:6} {r['mode']} "
                          f"{time.monotonic() - t0:5.1f}s {'ok' if r['ok'] else 'NOT ANSWERED'}", flush=True)
                except Exception as ex:
                    print(f"  {dt.datetime.now(LOCAL):%H:%M:%S} {conv} error {ex}", flush=True)
                time.sleep(gap)
    Path(a.idle_file).write_text("0")
    print("Test days finished; sleep switched off. Report: python3 server/energy_report.py days --from ... --to ...")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
