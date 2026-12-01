#!/usr/bin/env python3
"""Check the live signature portal through Cloudflare, without printing its path or password.

Run on Atlas after loading secrets.env:
    cd ~/medipredict/data && set -a && . ./secrets.env && set +a && \
    python3 ~/medipredict/EnergyEfficientAI/medical-marvels-green-ai/server/check_portal.py

It makes ONE wrong-password attempt on purpose (five would lock your home IP out for
15 minutes, since Atlas and your browser share it). Nothing is changed or deleted.
"""

from __future__ import annotations

import http.client
import os
import re
import sys
import urllib.parse

HOST = sys.argv[1] if len(sys.argv) > 1 else "api.energyefficientai.org"
path = "/" + (os.environ.get("MEDIPREDICT_ADMIN_PATH") or "").strip("/")
user = os.environ.get("MEDIPREDICT_ADMIN_USER", "admin")
pw = os.environ.get("MEDIPREDICT_ADMIN_PASSWORD")
if path == "/" or not pw:
    sys.exit("Load secrets.env first (MEDIPREDICT_ADMIN_PATH and MEDIPREDICT_ADMIN_PASSWORD are not set).")

ok_all = True


def req(method, p, form=None, headers=None):
    c = http.client.HTTPSConnection(HOST, timeout=30)
    hd = {"User-Agent": "portal-check/1", **(headers or {})}
    body = None
    if form is not None:
        body = urllib.parse.urlencode(form)
        hd["Content-Type"] = "application/x-www-form-urlencoded"
        hd.setdefault("Origin", f"https://{HOST}")
    c.request(method, p, body=body, headers=hd)
    r = c.getresponse()
    return r.status, {k.lower(): v for k, v in r.getheaders()}, r.read().decode("utf-8", "replace")


def check(name, cond):
    global ok_all
    ok_all &= bool(cond)
    print(("PASS  " if cond else "FAIL  ") + name)


s, h, b = req("GET", path + "/login")
check("login page loads over HTTPS (200)", s == 200 and "Signature portal" in b)
check("search engines told not to index it", "noindex" in h.get("x-robots-tag", "") and 'name="robots"' in b)
check("strict content security policy, no framing", "default-src 'none'" in h.get("content-security-policy", "")
      and "frame-ancestors 'none'" in h.get("content-security-policy", ""))
check("not cached", "no-store" in h.get("cache-control", ""))
s, h, _ = req("GET", path + "/")
check("dashboard without login sends you to the login page", s == 303 and h.get("location", "").endswith("/login"))
s, h, _ = req("GET", path + "/export.csv")
check("CSV download without login is refused", s == 303)
s, _, _ = req("GET", path + "-wrong/login")
check("a slightly wrong portal address is a plain 404", s == 404)
s, _, b = req("GET", "/robots.txt")
check("robots.txt blocks everything and doesn't mention the portal", "Disallow: /" in b and path.strip("/") not in b)
s, _, _ = req("POST", path + "/login", {"username": user, "password": pw}, {"Origin": "https://evil.example"})
check("login from another website is refused (403)", s == 403)
s, _, b = req("POST", path + "/login", {"username": user, "password": pw + "-wrong"})
check("wrong password is rejected (401)", s == 401 and "Wrong username or password" in b)

s, h, _ = req("POST", path + "/login", {"username": user, "password": pw})
cookie_hdr = h.get("set-cookie", "")
check("right password signs in (303)", s == 303 and h.get("location", "").rstrip("/").endswith(path))
check("session cookie is __Host-, Secure, HttpOnly, SameSite=Strict",
      cookie_hdr.startswith("__Host-mp_portal=") and all(f in cookie_hdr for f in ("Secure", "HttpOnly", "SameSite=Strict")))
m = re.match(r"(__Host-mp_portal=[^;]+)", cookie_hdr)
if not m:
    sys.exit("could not sign in; stopping")
cookie = m.group(1)
s, h, b = req("GET", path + "/", headers={"Cookie": cookie})
n = re.search(r"<b>(\d+)</b>signatures", b)
check(f"dashboard loads when signed in ({n.group(1) if n else '?'} signatures)", s == 200 and n)
check("dashboard shows the detail columns", all(c in b for c in ("IP address", "Country", "Browser", "Consent")))
s, h, csv = req("GET", path + "/export.csv", headers={"Cookie": cookie})
check("CSV download works", s == 200 and csv.lstrip("﻿").startswith("id,signed_at_utc"))
csrf = re.search(r'name="csrf" value="([^"]+)"', b).group(1)
s, h, _ = req("POST", path + "/logout", {"csrf": csrf}, {"Cookie": cookie})
check("sign out works", s == 303)
s, _, _ = req("GET", path + "/", headers={"Cookie": cookie})
check("old session stops working after sign out", s == 303)
print("\nALL GOOD" if ok_all else "\nSOMETHING FAILED - paste this output (it contains no secrets)")
