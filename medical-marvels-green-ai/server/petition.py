"""Petition signatures for the G.R.E.E.N. AI website, stored in SQLite on Atlas.

Atlas stays on when Capo-Bot sleeps, so signing never depends on the AI server.

Stored per signature: first name, last name, email (unique, case-insensitive), role,
consent, the time it was received (UTC), and the signer's IP address, country (from
Cloudflare) and browser, for spotting spam. Signing is not limited per IP, because many
people can share one school or hospital network; duplicates are blocked by email.
The team views and exports signatures in the signature portal (admin_portal.py).
"""

from __future__ import annotations

import csv
import datetime as dt
import html
import io
import re
import sqlite3
import threading
import time

ROLES = [
    "Patient or community member",
    "Student",
    "Clinician",
    "Healthcare administrator",
    "Researcher or engineer",
    "Other",
]
EMAIL = re.compile(r"^[^\s@]+@[^\s@]+\.[^\s@]{2,}$")
SCHEMA = """
CREATE TABLE IF NOT EXISTS signatures (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at  TEXT NOT NULL,
    first_name  TEXT NOT NULL,
    last_name   TEXT NOT NULL,
    email       TEXT NOT NULL UNIQUE COLLATE NOCASE,
    role        TEXT NOT NULL,
    consent     INTEGER NOT NULL
);
"""
# Columns added after the first release; added to existing databases on start.
EXTRA_COLUMNS = {"ip": "TEXT", "country": "TEXT", "user_agent": "TEXT", "email_key": "TEXT"}
GMAIL = {"gmail.com", "googlemail.com"}


def email_key(email: str) -> str:
    """One key per real inbox, so an address can't sign twice under another spelling.

    Lower-cased; "+anything" before the @ removed (jane+2@x.org is jane@x.org; most providers
    deliver both to the same inbox); for Gmail, dots removed and googlemail.com = gmail.com.
    """
    local, _, domain = email.strip().lower().rpartition("@")
    local = local.split("+", 1)[0]
    if domain in GMAIL:
        local, domain = local.replace(".", ""), "gmail.com"
    return f"{local}@{domain}"
FULL_COLUMNS = ["id", "created_at", "first_name", "last_name", "email", "role", "consent", "ip", "country", "user_agent"]


class RateLimiter:
    """At most `limit` events per key per `window` seconds (memory only).

    The petition uses one shared key: a flood guard for the whole form, not a per-IP limit."""

    def __init__(self, limit=8, window=600):
        self.limit, self.window = limit, window
        self.hits: dict[str, list[float]] = {}
        self.lock = threading.Lock()

    def allow(self, key: str) -> bool:
        now = time.monotonic()
        with self.lock:
            hits = [t for t in self.hits.get(key, []) if now - t < self.window]
            if len(hits) >= self.limit:
                self.hits[key] = hits
                return False
            hits.append(now)
            self.hits[key] = hits
            # forget old senders
            if len(self.hits) > 5000:
                self.hits = {k: v for k, v in self.hits.items() if v and now - v[-1] < self.window}
            return True


class PetitionStore:
    def __init__(self, path: str):
        self.path = path
        self.lock = threading.Lock()
        with self._conn() as c:
            c.executescript(SCHEMA)
            have = {r[1] for r in c.execute("PRAGMA table_info(signatures)")}
            for col, typ in EXTRA_COLUMNS.items():
                if col not in have:
                    c.execute(f"ALTER TABLE signatures ADD COLUMN {col} {typ}")
            c.execute("UPDATE signatures SET ip = NULL WHERE ip IS NOT NULL")   # IPs are no longer kept
            for sid, em in c.execute("SELECT id, email FROM signatures WHERE email_key IS NULL").fetchall():
                c.execute("UPDATE signatures SET email_key = ? WHERE id = ?", (email_key(em), sid))
            try:   # enforced by the database too, once existing rows allow it
                c.execute("CREATE UNIQUE INDEX IF NOT EXISTS signatures_email_key ON signatures(email_key)")
            except sqlite3.IntegrityError:
                pass   # older rows already share a key; add() still refuses new duplicates

    def _conn(self):
        c = sqlite3.connect(self.path, timeout=10)
        c.execute("PRAGMA journal_mode=WAL")
        return c

    @staticmethod
    def validate(data) -> tuple[dict, dict]:
        """(clean record, errors by field)."""
        if not isinstance(data, dict):
            return {}, {"form": "Invalid submission."}
        get = lambda k: (data.get(k) or "").strip() if isinstance(data.get(k), str) else ""
        rec = {"first_name": get("first_name"), "last_name": get("last_name"),
               "email": get("email").lower(), "role": get("role"), "consent": data.get("consent") is True}
        errors = {}
        for k, label in (("first_name", "first name"), ("last_name", "last name")):
            if not rec[k]:
                errors[k] = f"Enter your {label}."
            elif len(rec[k]) > 80:
                errors[k] = f"Your {label} is too long."
        if not EMAIL.match(rec["email"]) or len(rec["email"]) > 200:
            errors["email"] = "Enter a valid email."
        if rec["role"] not in ROLES:
            errors["role"] = "Choose one."
        if not rec["consent"]:
            errors["consent"] = "Check the box to sign."
        return rec, errors

    def add(self, rec: dict, meta: dict | None = None) -> str:
        """'ok' or 'duplicate'. meta: ip, country, user_agent (trimmed)."""
        meta = meta or {}
        clip = lambda v, n: (str(v)[:n] if v else None)
        key = email_key(rec["email"])
        with self.lock, self._conn() as c:
            if c.execute("SELECT 1 FROM signatures WHERE email_key = ? OR email = ?", (key, rec["email"])).fetchone():
                return "duplicate"
            try:
                c.execute("INSERT INTO signatures (created_at, first_name, last_name, email, role, consent, "
                          "ip, country, user_agent, email_key) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                          (dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), rec["first_name"],
                           rec["last_name"], rec["email"], rec["role"], 1, clip(meta.get("ip"), 64),
                           clip(meta.get("country"), 8), clip(meta.get("user_agent"), 300), key))
                return "ok"
            except sqlite3.IntegrityError:
                return "duplicate"

    def count(self) -> int:
        with self._conn() as c:
            return c.execute("SELECT COUNT(*) FROM signatures").fetchone()[0]

    def rows_full(self) -> list[dict]:
        with self._conn() as c:
            cur = c.execute(f"SELECT {', '.join(FULL_COLUMNS)} FROM signatures ORDER BY id")
            return [dict(zip(FULL_COLUMNS, r)) for r in cur.fetchall()]

    def delete(self, sid: int) -> dict | None:
        """Remove one signature; returns what was removed, or None."""
        with self.lock, self._conn() as c:
            row = c.execute(f"SELECT {', '.join(FULL_COLUMNS)} FROM signatures WHERE id = ?", (sid,)).fetchone()
            if not row:
                return None
            c.execute("DELETE FROM signatures WHERE id = ?", (sid,))
            return dict(zip(FULL_COLUMNS, row))

    @staticmethod
    def _cell(v) -> str:
        """CSV cell that spreadsheets won't run as a formula."""
        s = "" if v is None else str(v)
        return "'" + s if s[:1] in ("=", "+", "-", "@", "\t", "\r") else s

    def csv_full(self, fmt_time=None) -> str:
        out = io.StringIO()
        w = csv.writer(out)
        w.writerow(["id", "signed_at_utc", "signed_at_local", "first_name", "last_name", "email", "role",
                    "consent", "country", "user_agent"])
        for r in self.rows_full():
            w.writerow([self._cell(x) for x in (
                r["id"], r["created_at"], fmt_time(r["created_at"]) if fmt_time else r["created_at"],
                r["first_name"], r["last_name"], r["email"], r["role"], "yes" if r["consent"] else "no",
                r["country"], r["user_agent"])])
        return out.getvalue()
