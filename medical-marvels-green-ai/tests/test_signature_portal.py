"""Signature portal and petition storage, through a real gateway process on a free port."""

import http.client
import json
import re
import socket
import subprocess
import sys
import time
import urllib.parse
from pathlib import Path

import pytest

SERVER = Path(__file__).resolve().parent.parent / "server"


@pytest.fixture(scope="module")
def gw(tmp_path_factory):
    d = tmp_path_factory.mktemp("gw")
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    p = subprocess.Popen([sys.executable, str(SERVER / "gateway.py"), "--bridge", "http://127.0.0.1:1",
                          "--wake-cmd", "true", "--idle-suspend", "0", "--port", str(port),
                          "--petition-db", str(d / "p.sqlite"), "--state-file", str(d / "s.json"),
                          "--log-file", str(d / "log.jsonl"), "--research-db", str(d / "research.sqlite"), "--admin-password", "pw-for-tests",
                          "--admin-path", "secret-portal", "--insecure-cookies",
                          "--origin", "https://energyefficientai.org"],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(50):
        try:
            socket.create_connection(("127.0.0.1", port), 0.2).close()
            break
        except OSError:
            time.sleep(0.1)
    yield port, d
    p.terminate()
    p.wait(5)


def req(port, method, path, body=None, headers=None):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=20)
    hd = {"Host": f"127.0.0.1:{port}", **(headers or {})}
    if isinstance(body, dict):
        body = urllib.parse.urlencode(body)
        hd["Content-Type"] = "application/x-www-form-urlencoded"
    c.request(method, path, body=body, headers=hd)
    r = c.getresponse()
    return r.status, dict(r.getheaders()), r.read().decode("utf-8", "replace")


def sign(port, email, ip="203.0.113.5"):
    body = json.dumps({"first_name": "Ada", "last_name": "Lovelace", "email": email, "role": "Student", "consent": True})
    return req(port, "POST", "/api/petition", body, {"Content-Type": "application/json", "Origin": "https://energyefficientai.org",
                                                    "CF-Connecting-IP": ip, "CF-IPCountry": "US", "User-Agent": "UA-test"})


def login(port, password="pw-for-tests", ip="192.0.2.1"):
    return req(port, "POST", "/secret-portal/login", {"username": "admin", "password": password},
               {"Origin": f"http://127.0.0.1:{port}", "CF-Connecting-IP": ip})


def test_shared_ip_not_limited_and_duplicates_blocked(gw):
    port, _ = gw
    for i in range(12):
        assert sign(port, f"s{i}@example.org")[0] == 201
    assert sign(port, "S0@EXAMPLE.org")[0] == 409


def test_portal_hidden_and_noindex(gw):
    port, _ = gw
    assert req(port, "GET", "/admin/petition")[0] == 404
    s, h, b = req(port, "GET", "/robots.txt")
    assert "Disallow: /" in b and "secret" not in b
    s, h, b = req(port, "GET", "/secret-portal/login")
    assert s == 200 and "noindex" in h["X-Robots-Tag"] and "frame-ancestors 'none'" in h["Content-Security-Policy"]
    assert req(port, "GET", "/secret-portal/")[0] == 303


def test_login_lockout_per_ip(gw):
    port, _ = gw
    for i in range(5):
        assert login(port, f"wrong{i}", ip="192.0.2.99")[0] == 401
    assert login(port, ip="192.0.2.99")[0] == 429          # locked even with the right password
    assert login(port, ip="192.0.2.100")[0] == 303          # other IPs unaffected


def test_dashboard_export_delete_logout(gw):
    port, _ = gw
    sign(port, "delete-me@example.org")
    s, h, _ = login(port)
    cookie = re.search(r"(mp_portal=[^;]+)", h["Set-Cookie"]).group(1)
    s, h, b = req(port, "GET", "/secret-portal/", headers={"Cookie": cookie})
    assert s == 200 and "203.0.113.5" not in b and "UA-test" in b and "delete-me@example.org" in b
    csrf = re.search(r'name="csrf" value="([^"]+)"', b).group(1)
    s, h, csv = req(port, "GET", "/secret-portal/export.csv", headers={"Cookie": cookie})
    assert s == 200 and "consent,country,user_agent" in csv.splitlines()[0]
    sid = re.search(r"\n(\d+),[^\n]*delete-me@example.org", csv).group(1)
    origin = {"Cookie": cookie, "Origin": f"http://127.0.0.1:{port}"}
    assert req(port, "POST", "/secret-portal/delete", {"id": sid}, origin)[1]["Location"].endswith("/login")  # no CSRF
    s, h, _ = req(port, "POST", "/secret-portal/delete", {"id": sid, "csrf": csrf}, origin)
    assert s == 303 and f"deleted={sid}" in h["Location"]
    assert "delete-me@example.org" not in req(port, "GET", "/secret-portal/", headers={"Cookie": cookie})[2]
    req(port, "POST", "/secret-portal/logout", {"csrf": csrf}, origin)
    assert req(port, "GET", "/secret-portal/", headers={"Cookie": cookie})[0] == 303


def test_hidden_cooldown_same_browser(gw):
    port, _ = gw
    s, h, b = sign(port, "cool1@example.org", ip="198.51.100.20")
    assert s == 201 and "mp_cd=" in h.get("Set-Cookie", "") and "HttpOnly" in h["Set-Cookie"]
    count = json.loads(b)["count"]
    cookie = re.search(r"(mp_cd=[^;]+)", h["Set-Cookie"]).group(1)
    body = json.dumps({"first_name": "B", "last_name": "C", "email": "cool2@example.org", "role": "Student", "consent": True})
    s, h, b = req(port, "POST", "/api/petition", body, {"Content-Type": "application/json", "Cookie": cookie,
                                                       "Origin": "https://energyefficientai.org"})
    assert s == 201 and json.loads(b) == {"ok": True, "count": count, "goal": 1000}   # looks normal, not stored
    s, _, b = req(port, "POST", "/api/petition", body, {"Content-Type": "application/json", "Cookie": "mp_cd=1.forged",
                                                       "Origin": "https://energyefficientai.org"})
    assert s == 201 and json.loads(b)["count"] == count + 1                          # forged cookie ignored
    assert "cooldown" not in b


def test_session_check_and_duplicate_also_locks(gw):
    port, _ = gw
    o = {"Origin": "https://energyefficientai.org"}
    assert json.loads(req(port, "GET", "/api/petition/session", headers=o)[2])["signed"] is False
    sign(port, "lock1@example.org")
    s, h, b = sign(port, "LOCK1@example.org")                    # duplicate email
    assert s == 409 and "mp_cd=" in h.get("Set-Cookie", "")      # also locks this browser
    cookie = re.search(r"(mp_cd=[^;]+)", h["Set-Cookie"]).group(1)
    j = json.loads(req(port, "GET", "/api/petition/session", headers={**o, "Cookie": cookie})[2])
    assert j["signed"] is True and 0 < j["for_s"] <= 60 and j["goal"] == 1000
    assert req(port, "GET", "/api/petition/session", headers={"Origin": "https://evil.example"})[0] == 403


def test_one_signature_per_inbox_ever(tmp_path):
    sys.path.insert(0, str(SERVER))
    from petition import PetitionStore, email_key
    assert email_key("J.A.N.E+petition@GoogleMail.com") == "jane@gmail.com"
    assert email_key("jane+2@school.edu") == "jane@school.edu"
    assert email_key("j.ane@school.edu") == "j.ane@school.edu"          # dots only ignored for Gmail
    st = PetitionStore(str(tmp_path / "p.sqlite"))
    rec = lambda e: {"first_name": "A", "last_name": "B", "email": e, "role": "Student", "consent": True}
    assert st.add(rec("jane@gmail.com")) == "ok"
    for alias in ("JANE@gmail.com", "j.a.n.e@gmail.com", "jane+petition@gmail.com", "jane@googlemail.com"):
        assert st.add(rec(alias)) == "duplicate", alias
    assert st.add(rec("jane@school.edu")) == "ok" and st.add(rec("jane+x@school.edu")) == "duplicate"
    assert st.count() == 2


def test_existing_database_is_upgraded(tmp_path):
    import sqlite3
    sys.path.insert(0, str(SERVER))
    from petition import PetitionStore
    db = tmp_path / "old.sqlite"
    c = sqlite3.connect(db)
    c.execute("CREATE TABLE signatures (id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT NOT NULL, first_name TEXT NOT NULL,"
              " last_name TEXT NOT NULL, email TEXT NOT NULL UNIQUE COLLATE NOCASE, role TEXT NOT NULL, consent INTEGER NOT NULL)")
    c.execute("INSERT INTO signatures (created_at, first_name, last_name, email, role, consent) VALUES ('t','A','B','x.y@gmail.com','Student',1)")
    c.commit(); c.close()
    st = PetitionStore(str(db))
    assert st.add({"first_name": "A", "last_name": "B", "email": "xy+1@gmail.com", "role": "Student", "consent": True}) == "duplicate"
    assert st.count() == 1
