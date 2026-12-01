"""Petition signatures for the G.R.E.E.N. AI website, stored in SQLite on Atlas.

Atlas stays on when Capo-Bot sleeps, so signing never depends on the AI server.

Stored per signature: first name, last name, email (unique, case-insensitive), role,
consent, and the time it was received (UTC). IP addresses are NOT stored; they are only
kept in memory for a few minutes to rate-limit repeated submissions.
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


class RateLimiter:
    """At most `limit` submissions per sender per `window` seconds (memory only)."""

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

    def add(self, rec: dict) -> str:
        """'ok' or 'duplicate'."""
        with self.lock, self._conn() as c:
            try:
                c.execute("INSERT INTO signatures (created_at, first_name, last_name, email, role, consent) "
                          "VALUES (?, ?, ?, ?, ?, ?)",
                          (dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), rec["first_name"],
                           rec["last_name"], rec["email"], rec["role"], 1))
                return "ok"
            except sqlite3.IntegrityError:
                return "duplicate"

    def count(self) -> int:
        with self._conn() as c:
            return c.execute("SELECT COUNT(*) FROM signatures").fetchone()[0]

    def rows(self) -> list[tuple]:
        with self._conn() as c:
            return c.execute("SELECT id, created_at, first_name, last_name, email, role FROM signatures ORDER BY id").fetchall()

    def csv_text(self) -> str:
        out = io.StringIO()
        w = csv.writer(out)
        w.writerow(["id", "signed_at_utc", "first_name", "last_name", "email", "role"])
        w.writerows(self.rows())
        return out.getvalue()

    def admin_html(self) -> str:
        rows = self.rows()
        by_role = {}
        for r in rows:
            by_role[r[5]] = by_role.get(r[5], 0) + 1
        body = "".join("<tr>" + "".join(f"<td>{html.escape(str(v))}</td>" for v in r) + "</tr>" for r in rows)
        roles = " · ".join(f"{html.escape(k)}: {v}" for k, v in sorted(by_role.items()))
        return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Petition signatures</title>
<style>body{{font-family:system-ui,sans-serif;margin:24px;color:#171C19;background:#F7F7F2}}
table{{border-collapse:collapse;width:100%;font-size:14px}}th,td{{text-align:left;padding:8px;border-bottom:1px solid #D9DAD1}}
th{{border-bottom:1px solid #171C19}}a{{color:#165B46}}</style></head><body>
<h1>Petition signatures: {len(rows)}</h1><p>{roles or "No signatures yet."}</p>
<p><a href="/admin/petition.csv">Download CSV</a></p>
<table><thead><tr><th>#</th><th>Signed (UTC)</th><th>First</th><th>Last</th><th>Email</th><th>Role</th></tr></thead>
<tbody>{body}</tbody></table></body></html>"""
