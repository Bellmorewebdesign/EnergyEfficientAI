#!/usr/bin/env python3
"""Energy reports from research.sqlite (run on Atlas). Whole-PC energy comes from the smart plugs.

    python3 server/energy_report.py window --start 2026-12-03T09:00 --end 2026-12-03T10:00
    python3 server/energy_report.py days --from 2026-12-03 --to 2026-12-04
    python3 server/energy_report.py batch [--batch ID]          # routing comparison (server/plug_batch.py)
    python3 server/energy_report.py prompts --since 2026-12-03 > prompts_energy.csv
    python3 server/meter.py cadence                              # how often each sensor really updates

Two ways to get energy over a window, both reported:
  counter   change in the plug's cumulative kWh between the first update at/after the start and the last
            update at/before the end. This is the meter's own measurement, but it only covers the time between
            those two updates (reported as coverage) and it updates about every few minutes.
  samples   the power readings integrated over the window, each reading held until the next one (sample and
            hold). This is an ESTIMATE from samples, labelled as such, and it is what per-prompt numbers use.
Per-prompt whole-PC Wh is always an estimate: prompts are seconds long and the counter rarely moves during one.
An unchanged counter is reported as "below meter resolution", never as zero energy. Prompts that overlapped other
Capo-Bot prompts are marked shared: the plug measures their combined energy and it is not split between people.
Times without a zone are read as America/New_York.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from research_db import ResearchDB  # noqa: E402

try:
    from zoneinfo import ZoneInfo
    LOCAL = ZoneInfo("America/New_York")
except Exception:  # pragma: no cover
    LOCAL = dt.timezone(dt.timedelta(hours=-5))

PLUGS = {
    "capo-bot": ("sensor.server_pc_summation_delivered", "sensor.server_pc_power"),
    "atlas": ("sensor.third_reality_inc_3rsp02028bz_summation_delivered_2", "sensor.third_reality_inc_3rsp02028bz_power_2"),
}


def ts(s) -> dt.datetime:
    t = s if isinstance(s, dt.datetime) else dt.datetime.fromisoformat(str(s))
    return t if t.tzinfo else t.replace(tzinfo=LOCAL)


def iso(t: dt.datetime) -> str:
    return t.astimezone(dt.timezone.utc).isoformat(timespec="seconds")


def power_estimate(db: ResearchDB, entity: str, start: dt.datetime, end: dt.datetime, lookback_s: float = 120) -> dict:
    """Sample-and-hold integral of power readings over [start, end]. An estimate, never a meter measurement."""
    rows = [r for r in db.readings(entity, iso(start - dt.timedelta(seconds=lookback_s)), iso(end)) if r["value"] is not None]
    if not rows:
        return {"wh_est": None, "samples_inside": 0, "mean_w": None, "note": "no power readings"}
    pts = [(ts(r["updated"]), r["value"]) for r in rows]
    before = [p for p in pts if p[0] <= start]
    inside = [p for p in pts if start < p[0] <= end]
    if not before and not inside:
        return {"wh_est": None, "samples_inside": 0, "mean_w": None, "note": "no reading before the window"}
    seq = ([(start, before[-1][1])] if before else []) + inside
    wh = 0.0
    for (t0, w), nxt in zip(seq, seq[1:] + [(end, None)]):
        t1 = min(nxt[0], end)
        if t1 > t0:
            wh += w * (t1 - t0).total_seconds() / 3600
    covered = (end - seq[0][0]).total_seconds()
    span = (end - start).total_seconds()
    return {"wh_est": round(wh, 5), "samples_inside": len(inside),
            "mean_w": round(wh * 3600 / covered, 1) if covered > 0 else None,
            "note": "" if before else "first reading came after the window started"
            } | ({"low_confidence": True} if len(inside) < 2 and span > 0 else {})


def counter_energy(db: ResearchDB, entity: str, start: dt.datetime, end: dt.datetime) -> dict:
    rows = [r for r in db.readings(entity, iso(start), iso(end)) if r["value"] is not None]
    if len(rows) < 2:
        return {"kwh_delta": None, "updates": len(rows), "coverage": 0.0,
                "note": "fewer than two counter updates in the window"}
    a, b = rows[0], rows[-1]
    span = (ts(b["updated"]) - ts(a["updated"])).total_seconds()
    delta = b["value"] - a["value"]
    return {"kwh_delta": round(delta, 6), "wh_delta": round(delta * 1000, 3), "updates": len(rows),
            "from": a["updated"], "to": b["updated"],
            "coverage": round(span / max(1e-9, (end - start).total_seconds()), 3),
            "wh_per_hour_covered": round(delta * 1000 * 3600 / span, 2) if span > 0 else None,
            "note": "" if delta > 0 else "counter did not change: below meter resolution, not zero energy"}


def window(db, start, end) -> dict:
    out = {"start": iso(start), "end": iso(end), "hours": round((end - start).total_seconds() / 3600, 4)}
    for name, (kwh, w) in PLUGS.items():
        out[name] = {"counter": counter_energy(db, kwh, start, end), "samples": power_estimate(db, w, start, end)}
    return out


def prompt_rows(db: ResearchDB, since: str | None):
    rows = db.prompts(since)
    main = [r for r in rows if r["served_by"] == "main" and r["ended_at"]]
    kwh_e, w_e = PLUGS["capo-bot"]
    for r in rows:
        out = {k: r[k] for k in ("request_id", "conversation_id", "received_at", "ended_at", "served_by", "start_state",
                                 "mode", "model", "outcome", "output_tokens", "gpu_energy_wh", "kwh_start",
                                 "kwh_start_updated", "kwh_end", "kwh_end_updated")}
        if r["served_by"] != "main" or not r["ended_at"]:
            out.update(note="answered by Atlas's backup: Capo-Bot's plug does not see it" if r["served_by"] == "backup"
                       else "no end time")
            yield out
            continue
        s, e = ts(r["received_at"]), ts(r["ended_at"])
        shared = [o["request_id"] for o in main if o is not r and ts(o["received_at"]) < e and ts(o["ended_at"]) > s]
        est = power_estimate(db, w_e, s, e)
        later = [x for x in db.readings(kwh_e, iso(e)) if x["value"] is not None]
        out.update(pc_wh_estimate=est["wh_est"], pc_mean_w=est["mean_w"], power_samples_inside=est["samples_inside"],
                   low_confidence=bool(est.get("low_confidence")), shared=bool(shared), shared_with=" ".join(shared),
                   next_kwh=later[0]["value"] if later else None, next_kwh_updated=later[0]["updated"] if later else None,
                   counter_moved=(r["kwh_end"] or 0) > (r["kwh_start"] or 0),
                   energy_label="estimated from plug power samples" + (" (shared interval)" if shared else ""))
        yield out


def state_hours(log_path: str, start: dt.datetime, end: dt.datetime) -> dict:
    """Hours Capo-Bot spent asleep, from the gateway's event log (suspend -> asleep -> wake_packet -> ready)."""
    if not log_path or not os.path.exists(log_path):
        return {}
    events = []
    for line in open(log_path):
        try:
            e = json.loads(line)
        except Exception:
            continue
        if e.get("event") in ("asleep", "wake_packet", "ready", "suspend") and e.get("at"):
            events.append((ts(e["at"]), e["event"]))
    events.sort()
    asleep, since, wakes = 0.0, None, 0
    for t, ev in events:
        if ev == "asleep":
            since = t
        elif ev in ("wake_packet", "ready") and since:
            a, b = max(since, start), min(t, end)
            asleep += max(0.0, (b - a).total_seconds())
            since = None
        if ev == "wake_packet" and start <= t <= end:
            wakes += 1
    if since:
        asleep += max(0.0, (end - max(since, start)).total_seconds())
    return {"capo_asleep_hours": round(asleep / 3600, 3), "wakes": wakes}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["window", "days", "batch", "prompts"])
    ap.add_argument("--db", default=os.environ.get("MEDIPREDICT_RESEARCH_DB", "research.sqlite"))
    ap.add_argument("--gateway-log", default="gateway-requests.jsonl")
    ap.add_argument("--start")
    ap.add_argument("--end")
    ap.add_argument("--from", dest="day_from")
    ap.add_argument("--to", dest="day_to")
    ap.add_argument("--since")
    ap.add_argument("--batch")
    a = ap.parse_args(argv)
    db = ResearchDB(str(Path(a.db).expanduser()))

    if a.command == "window":
        print(json.dumps(window(db, ts(a.start), ts(a.end)), indent=2))
    elif a.command == "days":
        d0 = dt.date.fromisoformat(a.day_from)
        d1 = dt.date.fromisoformat(a.day_to or a.day_from)
        while d0 <= d1:
            s = dt.datetime.combine(d0, dt.time(0), LOCAL)
            e = s + dt.timedelta(days=1)
            rep = window(db, s, e)
            rep["prompts"] = sum(1 for p in db.prompts(iso(s)) if ts(p["received_at"]) < e)
            rep.update(state_hours(a.gateway_log, s, e))
            print(json.dumps({"day": d0.isoformat(), **rep}, indent=2))
            d0 += dt.timedelta(days=1)
    elif a.command == "batch":
        with sqlite3.connect(db.path) as c:
            try:
                blocks = c.execute("SELECT batch_id, block, label, start, end, answers, errors, gpu_wh FROM batch_blocks "
                                   + ("WHERE batch_id = ? " if a.batch else "") + "ORDER BY start",
                                   (a.batch,) if a.batch else ()).fetchall()
            except sqlite3.OperationalError:
                blocks = []
        if not blocks:
            print("no batch blocks recorded")
            return 1
        idle_w = None
        missing = [b for b in blocks if not db.readings(PLUGS["capo-bot"][1], b[3], b[4])]
        if missing:
            print(f"WARNING: no smart-plug readings during {len(missing)} of {len(blocks)} blocks. Was the meter "
                  "service running? (systemctl status medipredict-meter). Wall-power results for those blocks "
                  "are missing; the GPU column is still valid.\n")
        print("| batch | block | label | minutes | answers | counter Wh (coverage) | Wh/answer (counter) | sample Wh | mean W | GPU Wh |")
        print("|---|---|---|---|---|---|---|---|---|---|")
        for bid, blk, label, s, e, n, err, gwh in blocks:
            w = window(db, ts(s), ts(e))["capo-bot"]
            c, sm = w["counter"], w["samples"]
            if label == "idle" and sm["mean_w"]:
                idle_w = sm["mean_w"]
            per = (c.get("wh_delta") / n) if c.get("wh_delta") and n else None
            print(f"| {bid} | {blk} | {label} | {(ts(e) - ts(s)).total_seconds() / 60:.1f} | {n} | "
                  f"{c.get('wh_delta')} ({c.get('coverage')}) | {per and round(per, 4)} | {sm['wh_est']} | {sm['mean_w']} | "
                  f"{gwh and round(gwh, 3)} |")
        if idle_w:
            print(f"\nIdle baseline (mean of idle blocks' power samples): about {idle_w} W. Subtract idle W x block hours "
                  "from a block's Wh for energy above idle. Counter Wh only covers its coverage fraction of the block.")
    else:
        rows = list(prompt_rows(db, a.since))
        if not rows:
            print("no prompts logged")
            return 1
        keys = sorted({k for r in rows for k in r}, key=lambda k: list(rows[0]).index(k) if k in rows[0] else 99)
        w = csv.DictWriter(sys.stdout, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
