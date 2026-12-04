"""Research database on Atlas (research.sqlite): prompt log, smart-plug readings, demo usage.

Tables
  prompts         one row per AI prompt through the gateway. NEVER the question or answer text.
                  Request/conversation ids, times, IP and country (for the portal's usage tab), which
                  server answered, route, model, tokens, GPU energy from the bridge, and the newest
                  smart-plug readings (value + the sensor's own last_updated) at the start and end.
  meter_readings  every NEW smart-plug reading the meter logger sees (server/meter.py): the sensor's
                  own last_updated time and the time Atlas observed it. A reading that did not change
                  is not stored again, so polling faster never invents measurements.
  usage_excluded_ips  IPs hidden from the portal's usage tab (for example the team's own).

Energy honesty: per-prompt whole-PC Wh is never stored as a measurement here. scripts/energy_join.py
estimates it later from the surrounding power samples and labels it as an estimate.
"""

from __future__ import annotations

import contextlib
import datetime as dt
import sqlite3
import threading

SCHEMA = """
CREATE TABLE IF NOT EXISTS prompts (
    request_id        TEXT PRIMARY KEY,
    conversation_id   TEXT,
    received_at       TEXT NOT NULL,      -- UTC ISO, when Atlas received the prompt
    ended_at          TEXT,               -- UTC ISO, when the answer finished (or failed)
    ip                TEXT,
    country           TEXT,
    served_by         TEXT,               -- main (Capo-Bot) | backup (Atlas)
    start_state       TEXT,               -- ready | asleep | waking | busy | unavailable | suspending
    model             TEXT,
    mode              TEXT,               -- direct | thinking
    model_loaded      INTEGER,            -- 0 if the model had to be loaded first
    woke_main         INTEGER,            -- 1 if this prompt triggered a Wake-on-LAN
    first_token_s     REAL,
    total_s           REAL,
    outcome           TEXT,
    output_tokens     INTEGER,
    gen_s             REAL,
    gpu_energy_wh     REAL,               -- from the answering server's GPU (bridge), estimated from samples
    gpu_avg_w         REAL,
    energy_method     TEXT,
    main_active_start INTEGER,            -- Capo-Bot answers already streaming when this one began
    kwh_start         REAL, kwh_start_updated TEXT,   -- Capo-Bot plug cumulative kWh + its last_updated
    kwh_end           REAL, kwh_end_updated   TEXT,
    w_start           REAL, w_start_updated   TEXT,   -- Capo-Bot plug power + its last_updated
    w_end             REAL, w_end_updated     TEXT,
    team              INTEGER DEFAULT 0   -- 1 = sent from a device the team marked with the team link
);
CREATE INDEX IF NOT EXISTS prompts_received ON prompts(received_at);
CREATE INDEX IF NOT EXISTS prompts_conv ON prompts(conversation_id);
CREATE TABLE IF NOT EXISTS meter_readings (
    entity        TEXT NOT NULL,
    value         REAL,                   -- NULL when the state is not a number (unavailable, unknown)
    state         TEXT NOT NULL,
    unit          TEXT,
    sensor_updated TEXT NOT NULL,         -- Home Assistant's last_updated for this state
    observed_at   TEXT NOT NULL,          -- when Atlas first saw it
    UNIQUE(entity, sensor_updated)
);
CREATE INDEX IF NOT EXISTS meter_entity_time ON meter_readings(entity, sensor_updated);
CREATE TABLE IF NOT EXISTS usage_excluded_ips (ip TEXT PRIMARY KEY, added_at TEXT NOT NULL);
"""

PROMPT_COLS = ["request_id", "conversation_id", "received_at", "ended_at", "ip", "country", "served_by",
               "start_state", "model", "mode", "model_loaded", "woke_main", "first_token_s", "total_s", "outcome",
               "output_tokens", "gen_s", "gpu_energy_wh", "gpu_avg_w", "energy_method", "main_active_start",
               "kwh_start", "kwh_start_updated", "kwh_end", "kwh_end_updated",
               "w_start", "w_start_updated", "w_end", "w_end_updated", "team"]
CONVERSATION_GAP_S = 30 * 60      # prompts without a conversation id: same IP within 30 min = one conversation


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="milliseconds")


class ResearchDB:
    def __init__(self, path: str):
        self.path = path
        self.lock = threading.Lock()
        with self._conn() as c:
            c.executescript(SCHEMA)
            if "team" not in {r[1] for r in c.execute("PRAGMA table_info(prompts)")}:
                c.execute("ALTER TABLE prompts ADD COLUMN team INTEGER DEFAULT 0")

    @contextlib.contextmanager
    def _conn(self):
        """One connection per operation, committed and CLOSED afterwards (bulk imports open thousands)."""
        c = sqlite3.connect(self.path, timeout=30)
        try:
            c.execute("PRAGMA journal_mode=WAL")
            yield c
            c.commit()
        except BaseException:
            c.rollback()
            raise
        finally:
            c.close()

    # ---------------------------------------------------------------- prompts
    def log_prompt(self, rec: dict) -> None:
        row = [rec.get(k) for k in PROMPT_COLS]
        with self.lock, self._conn() as c:
            c.execute(f"INSERT OR REPLACE INTO prompts ({', '.join(PROMPT_COLS)}) "
                      f"VALUES ({', '.join('?' for _ in PROMPT_COLS)})", row)

    def prompts(self, since: str | None = None) -> list[dict]:
        with self._conn() as c:
            q = f"SELECT {', '.join(PROMPT_COLS)} FROM prompts"
            args = ()
            if since:
                q += " WHERE received_at >= ?"
                args = (since,)
            return [dict(zip(PROMPT_COLS, r)) for r in c.execute(q + " ORDER BY received_at", args)]

    # ---------------------------------------------------------------- meter
    def add_reading(self, entity: str, state: str, unit: str | None, sensor_updated: str) -> bool:
        """Store a reading if it is new for this entity. Returns True if stored."""
        try:
            value = float(state)
        except (TypeError, ValueError):
            value = None
        with self.lock, self._conn() as c:
            cur = c.execute("INSERT OR IGNORE INTO meter_readings (entity, value, state, unit, sensor_updated, observed_at) "
                            "VALUES (?, ?, ?, ?, ?, ?)", (entity, value, str(state), unit, sensor_updated, utc_now()))
            return cur.rowcount > 0

    def add_readings(self, rows: list[tuple]) -> dict:
        """Bulk insert [(entity, state, unit, sensor_updated)] in one transaction. Returns new rows per entity."""
        added: dict[str, int] = {}
        now = utc_now()
        with self.lock, self._conn() as c:
            for entity, state, unit, updated in rows:
                try:
                    value = float(state)
                except (TypeError, ValueError):
                    value = None
                cur = c.execute("INSERT OR IGNORE INTO meter_readings (entity, value, state, unit, sensor_updated, "
                                "observed_at) VALUES (?, ?, ?, ?, ?, ?)", (entity, value, str(state), unit, updated, now))
                if cur.rowcount > 0:
                    added[entity] = added.get(entity, 0) + 1
        return added

    def latest_reading(self, entity: str) -> dict | None:
        """Newest numeric reading of an entity, with the sensor's own update time."""
        with self._conn() as c:
            r = c.execute("SELECT value, sensor_updated, observed_at FROM meter_readings WHERE entity = ? AND value IS NOT NULL "
                          "ORDER BY sensor_updated DESC LIMIT 1", (entity,)).fetchone()
        return {"value": r[0], "updated": r[1], "observed": r[2]} if r else None

    def readings(self, entity: str, start: str | None = None, end: str | None = None) -> list[dict]:
        q, args = "SELECT value, state, sensor_updated, observed_at FROM meter_readings WHERE entity = ?", [entity]
        if start:
            q += " AND sensor_updated >= ?"; args.append(start)
        if end:
            q += " AND sensor_updated <= ?"; args.append(end)
        with self._conn() as c:
            return [{"value": v, "state": s, "updated": u, "observed": o}
                    for v, s, u, o in c.execute(q + " ORDER BY sensor_updated", args)]

    # ---------------------------------------------------------------- usage (portal)
    def excluded_ips(self) -> list[str]:
        with self._conn() as c:
            return [r[0] for r in c.execute("SELECT ip FROM usage_excluded_ips ORDER BY ip")]

    def set_excluded(self, ip: str, excluded: bool) -> None:
        ip = (ip or "").strip()[:64]
        if not ip:
            return
        with self.lock, self._conn() as c:
            if excluded:
                c.execute("INSERT OR IGNORE INTO usage_excluded_ips (ip, added_at) VALUES (?, ?)", (ip, utc_now()))
            else:
                c.execute("DELETE FROM usage_excluded_ips WHERE ip = ?", (ip,))

    def conversations(self, exclude: list[str] | None = None, include_team: bool = False) -> list[dict]:
        """Group prompts into conversations. With a conversation id from the page, prompts sharing it are one
        conversation. Without one (older cached page), the same IP within 30 minutes counts as one."""
        exclude = set(exclude or [])
        convs: dict[str, dict] = {}
        last_by_ip: dict[str, tuple[str, dt.datetime]] = {}
        for p in self.prompts():
            if (p["ip"] and p["ip"] in exclude) or (p.get("team") and not include_team):
                continue
            t = dt.datetime.fromisoformat(p["received_at"])
            key = p["conversation_id"]
            if not key:
                prev = last_by_ip.get(p["ip"] or "")
                if prev and (t - prev[1]).total_seconds() <= CONVERSATION_GAP_S:
                    key = prev[0]
                else:
                    key = f"ip:{p['ip']}:{p['received_at']}"
                last_by_ip[p["ip"] or ""] = (key, t)
            c = convs.setdefault(key, {"started": p["received_at"], "last": p["received_at"], "ip": p["ip"],
                                       "team": bool(p.get("team")),
                                       "country": p["country"], "questions": 0, "answered": 0, "backup": 0,
                                       "thinking": 0, "direct": 0, "gpu_wh": 0.0})
            c["last"] = p["received_at"]
            c["questions"] += 1
            c["answered"] += p["outcome"] == "answered"
            c["backup"] += p["served_by"] == "backup"
            c["thinking"] += p["mode"] == "thinking"
            c["direct"] += p["mode"] == "direct"
            c["gpu_wh"] += p["gpu_energy_wh"] or 0.0
        return sorted(convs.values(), key=lambda c: c["started"], reverse=True)
