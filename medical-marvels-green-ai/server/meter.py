#!/usr/bin/env python3
"""Smart-plug logger for Atlas: saves every NEW Home Assistant sensor reading to research.sqlite.

    python3 server/meter.py --db ~/medipredict/data/research.sqlite
    python3 server/meter.py --once            # print the current readings and exit (a quick check)
    python3 server/meter.py cadence           # how often each sensor actually updated (min/median/max)
    python3 server/meter.py export > meter.csv

Home Assistant runs in Docker on Atlas and publishes port 8123 on 192.168.1.14 only (not 127.0.0.1).
The long-lived access token is read from a file that only Atlas has (default
/home/ldawg/.config/medipredict/ha-token, mode 600). It is kept in memory and never logged or printed.

Every --interval seconds (default 5) it reads each entity's state. A reading is stored only when the
sensor's own last_updated changes, so polling faster never creates new measurements. The value, its unit,
the sensor's last_updated and the time Atlas observed it are all kept. Non-numeric states (unavailable,
unknown) are kept too, with value NULL.

Entities (default: Capo-Bot's plug; add Atlas's later with --entity):
    sensor.server_pc_power                  whole-PC power, W
    sensor.server_pc_summation_delivered    cumulative energy, kWh
Never use the plug's switch entity to turn a PC off: cutting power is not a safe substitute for suspend.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from research_db import ResearchDB  # noqa: E402

DEFAULT_ENTITIES = ["sensor.server_pc_power", "sensor.server_pc_summation_delivered"]


def read_token(path: str) -> str:
    p = Path(path).expanduser()
    mode = p.stat().st_mode & 0o777
    if mode & 0o077:
        print(f"warning: {p} is readable by other users (mode {oct(mode)}); run: chmod 600 {p}", file=sys.stderr)
    tok = p.read_text().strip()
    if not tok:
        raise SystemExit(f"{p} is empty")
    return tok


def get_state(base: str, token: str, entity: str, timeout: float = 8.0) -> dict:
    req = urllib.request.Request(f"{base.rstrip('/')}/api/states/{entity}",
                                 headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        d = json.loads(r.read())
    return {"state": d.get("state"), "unit": (d.get("attributes") or {}).get("unit_of_measurement"),
            "updated": d.get("last_updated")}


def poll_forever(db: ResearchDB, base: str, token: str, entities: list[str], interval: float, log=print) -> None:
    errors = 0
    while True:
        t0 = time.monotonic()
        for e in entities:
            try:
                s = get_state(base, token, e)
                if s["updated"] and db.add_reading(e, s["state"], s["unit"], s["updated"]):
                    log(f"{s['updated']}  {e} = {s['state']} {s['unit'] or ''}".rstrip())
                errors = 0
            except urllib.error.HTTPError as ex:
                errors += 1
                if ex.code in (401, 403):
                    log(f"Home Assistant refused the token for {e} (HTTP {ex.code}); check the token file")
                elif errors % 12 == 1:
                    log(f"HTTP {ex.code} reading {e}")
            except Exception as ex:   # network hiccup, HA restarting: keep going, log now and then
                errors += 1
                if errors % 12 == 1:
                    log(f"could not read {e}: {type(ex).__name__}: {ex}")
        time.sleep(max(0.5, interval - (time.monotonic() - t0)))


def cadence(db: ResearchDB, entities: list[str]) -> None:
    for e in entities:
        rows = [r for r in db.readings(e) if r["updated"]]
        times = [datetime.fromisoformat(r["updated"]) for r in rows]
        gaps = [(b - a).total_seconds() for a, b in zip(times, times[1:])]
        if not gaps:
            print(f"{e}: {len(rows)} readings, not enough to measure cadence")
            continue
        q = statistics.quantiles(gaps, n=10) if len(gaps) >= 10 else [min(gaps)] * 9
        print(f"{e}: {len(rows)} readings from {rows[0]['updated']} to {rows[-1]['updated']}\n"
              f"   seconds between updates: min {min(gaps):.1f}, p10 {q[0]:.1f}, median {statistics.median(gaps):.1f}, "
              f"p90 {q[-1]:.1f}, max {max(gaps):.1f}; non-numeric states: {sum(r['value'] is None for r in rows)}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", nargs="?", default="run", choices=["run", "cadence", "export"])
    ap.add_argument("--db", default=os.environ.get("MEDIPREDICT_RESEARCH_DB", "research.sqlite"))
    ap.add_argument("--ha", default=os.environ.get("MEDIPREDICT_HA_URL", "http://192.168.1.14:8123"))
    ap.add_argument("--token-file", default=os.environ.get("MEDIPREDICT_HA_TOKEN_FILE",
                                                           "/home/ldawg/.config/medipredict/ha-token"))
    ap.add_argument("--entity", action="append", default=None, help="sensor entity id (repeatable)")
    ap.add_argument("--interval", type=float, default=5.0)
    ap.add_argument("--once", action="store_true", help="print current readings and exit")
    a = ap.parse_args(argv)
    entities = a.entity or DEFAULT_ENTITIES
    db = ResearchDB(str(Path(a.db).expanduser()))

    if a.command == "cadence":
        cadence(db, entities)
        return 0
    if a.command == "export":
        w = csv.writer(sys.stdout)
        w.writerow(["entity", "value", "state", "sensor_updated", "observed_at"])
        for e in entities:
            for r in db.readings(e):
                w.writerow([e, r["value"], r["state"], r["updated"], r["observed"]])
        return 0
    token = read_token(a.token_file)
    if a.once:
        for e in entities:
            s = get_state(a.ha, token, e)
            print(f"{e}: {s['state']} {s['unit'] or ''} (updated {s['updated']})")
        return 0
    print(f"meter logger: {', '.join(entities)} every {a.interval:g}s from {a.ha} -> {a.db}", flush=True)
    poll_forever(db, a.ha, token, entities, a.interval, log=lambda m: print(m, flush=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
