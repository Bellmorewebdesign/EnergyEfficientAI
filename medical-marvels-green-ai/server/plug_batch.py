#!/usr/bin/env python3
"""Controlled routing comparison measured at the wall (run on Atlas, with the meter service running).

    set -a; . ~/medipredict/data/secrets.env; set +a
    python3 server/plug_batch.py --block-min 20            # idle, A, B, B, A, idle  (A = always Thinking, B = routed)
    python3 server/energy_report.py batch                  # after the last counter update (about 10 minutes later)

It sends the demo eval questions (follow-ups with their fixed earlier turn) straight to Capo-Bot's bridge with the
gateway key, cycling through them until each block's time is up. ABBA order cancels slow drift (warming up, cooling
down). While a block runs, the bridge reports itself busy, so the gateway sends real visitors to Atlas's backup and
they don't mix into the measurement. Idle blocks at the start and end give the baseline. Block start/end times,
answer counts and the bridge's GPU Wh are saved in research.sqlite (batch_blocks); energy_report.py joins them with
the plug readings. Never prints question text into the database.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sqlite3
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from research_db import ResearchDB, utc_now  # noqa: E402

MODES = {"A": ("thinking", "always Thinking"), "B": ("route", "routed")}


def ask(bridge: str, key: str, messages: list, force: str, timeout: float = 600) -> dict:
    req = urllib.request.Request(bridge.rstrip("/") + "/api/chat", method="POST",
                                 data=json.dumps({"messages": messages, "force_mode": force}).encode(),
                                 headers={"Content-Type": "application/json", "X-Gateway-Key": key})
    done, mode = {}, None
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for line in r:
            if not line.strip():
                continue
            e = json.loads(line)
            if e.get("type") == "route":
                mode = e.get("mode")
            elif e.get("type") == "done":
                done = e
            elif e.get("type") == "error":
                raise RuntimeError(e.get("message") or e.get("code") or "error")
    return {"mode": mode, "gpu_wh": done.get("energy_wh"), "tokens": done.get("tokens")}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bridge", default="http://192.168.1.147:8787")
    ap.add_argument("--key", default=os.environ.get("MEDIPREDICT_GATEWAY_KEY"))
    ap.add_argument("--eval", default=str(HERE.parent / "data/eval/demo_eval_v1.json"))
    ap.add_argument("--db", default=os.environ.get("MEDIPREDICT_RESEARCH_DB", "research.sqlite"))
    ap.add_argument("--order", default="ABBA")
    ap.add_argument("--block-min", type=float, default=20)
    ap.add_argument("--idle-min", type=float, default=5)
    ap.add_argument("--batch-id", default=None)
    a = ap.parse_args(argv)
    if not a.key:
        sys.exit("No key: load secrets.env first (MEDIPREDICT_GATEWAY_KEY)")
    items = json.loads(Path(a.eval).read_text())["items"]
    convs = [list(it.get("context") or []) + [{"role": "user", "content": it["question"]}] for it in items]
    db = ResearchDB(a.db)
    with sqlite3.connect(db.path) as c:
        c.execute("CREATE TABLE IF NOT EXISTS batch_blocks (batch_id TEXT, block INTEGER, label TEXT, start TEXT, end TEXT, "
                  "answers INTEGER, errors INTEGER, gpu_wh REAL, tokens INTEGER, modes TEXT)")
    bid = a.batch_id or dt.datetime.now().strftime("batch-%Y%m%d-%H%M")
    plan = ["idle"] + list(a.order) + ["idle"]
    total = a.idle_min * 2 + a.block_min * len(a.order)
    print(f"{bid}: {' '.join(plan)}, about {total:.0f} minutes. Visitors go to Atlas's backup meanwhile.", flush=True)
    qi = 0
    for n, blk in enumerate(plan):
        start = utc_now()
        answers = errors = tokens = 0
        gpu = 0.0
        modes = {}
        if blk == "idle":
            print(f"[{n + 1}/{len(plan)}] idle {a.idle_min:g} min", flush=True)
            time.sleep(a.idle_min * 60)
            label = "idle"
        else:
            force, label = MODES[blk]
            print(f"[{n + 1}/{len(plan)}] {blk} = {label}, {a.block_min:g} min", flush=True)
            t_end = time.monotonic() + a.block_min * 60
            while time.monotonic() < t_end:
                try:
                    r = ask(a.bridge, a.key, convs[qi % len(convs)], force)
                    answers += 1
                    gpu += r["gpu_wh"] or 0.0
                    tokens += r["tokens"] or 0
                    modes[r["mode"]] = modes.get(r["mode"], 0) + 1
                except Exception as ex:
                    errors += 1
                    print(f"   error: {ex}", flush=True)
                    time.sleep(5)
                qi += 1
            print(f"   {answers} answers, {errors} errors, GPU {gpu:.2f} Wh, modes {modes}", flush=True)
        with sqlite3.connect(db.path) as c:
            c.execute("INSERT INTO batch_blocks VALUES (?,?,?,?,?,?,?,?,?,?)",
                      (bid, n, label, start, utc_now(), answers, errors, gpu, tokens, json.dumps(modes)))
    print(f"Done. Wait about 10 minutes for the last kWh counter update, then: python3 server/energy_report.py batch --batch {bid}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
