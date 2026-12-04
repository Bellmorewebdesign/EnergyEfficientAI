"""Signature portal for the petition, served by the Atlas gateway.

    https://api.energyefficientai.org/<admin path>/login

Security
- Lives under a secret path (--admin-path / MEDIPREDICT_ADMIN_PATH). Nothing on the website
  links to it, every response says noindex/nofollow, and robots.txt does not mention it.
  Any other path under it, and every path when no password is set, is a plain 404.
- Username + password (MEDIPREDICT_ADMIN_USER, default "admin"; MEDIPREDICT_ADMIN_PASSWORD),
  compared in constant time.
- Login rate limits: 5 failed attempts per IP in 15 minutes locks that IP out for 15 minutes;
  30 failed attempts from all IPs together in 15 minutes pauses all logins for 15 minutes.
  Every failure also waits one second.
- Sessions: random 256-bit token in an HttpOnly, Secure, SameSite=Strict cookie, kept in
  memory only. 30 minutes idle or 8 hours total, whichever comes first. Restarting the
  gateway signs everyone out.
- Every POST needs a same-origin request and, once signed in, the session's CSRF token.
- Strict Content-Security-Policy with a per-response nonce; no third-party scripts or fonts;
  the page can't be framed.
- Every login, failed login, logout, export and deletion is written to the gateway log
  (with the IP; never the password).
"""

from __future__ import annotations

import datetime as dt
import hmac
import html
import json
import secrets
import threading
import time
import urllib.parse

try:
    from zoneinfo import ZoneInfo
except ImportError:  # pragma: no cover
    ZoneInfo = None

SESSION_IDLE = 30 * 60
SESSION_MAX = 8 * 3600
IP_FAILS, IP_WINDOW = 5, 15 * 60
GLOBAL_FAILS, GLOBAL_WINDOW = 30, 15 * 60
COOKIE = "__Host-mp_portal"


class LoginGuard:
    """Failed-login counting per IP and overall (memory only)."""

    def __init__(self):
        self.ip: dict[str, list[float]] = {}
        self.all: list[float] = []
        self.lock = threading.Lock()

    def blocked(self, ip: str) -> int:
        """Seconds until this IP may try again (0 = allowed)."""
        now = time.monotonic()
        with self.lock:
            self.all = [t for t in self.all if now - t < GLOBAL_WINDOW]
            fails = [t for t in self.ip.get(ip, []) if now - t < IP_WINDOW]
            self.ip[ip] = fails
            wait = 0
            if len(fails) >= IP_FAILS:
                wait = max(wait, int(IP_WINDOW - (now - fails[-IP_FAILS])) + 1)
            if len(self.all) >= GLOBAL_FAILS:
                wait = max(wait, int(GLOBAL_WINDOW - (now - self.all[-GLOBAL_FAILS])) + 1)
            return wait

    def fail(self, ip: str):
        now = time.monotonic()
        with self.lock:
            self.ip.setdefault(ip, []).append(now)
            self.all.append(now)
            if len(self.ip) > 10000:
                self.ip = {k: v for k, v in self.ip.items() if v and now - v[-1] < IP_WINDOW}

    def success(self, ip: str):
        with self.lock:
            self.ip.pop(ip, None)


class Sessions:
    def __init__(self):
        self.s: dict[str, dict] = {}
        self.lock = threading.Lock()

    def create(self, user: str, ip: str) -> dict:
        tok = secrets.token_urlsafe(32)
        now = time.monotonic()
        rec = {"token": tok, "csrf": secrets.token_urlsafe(24), "user": user, "ip": ip,
               "created": now, "seen": now}
        with self.lock:
            self.s = {k: v for k, v in self.s.items() if self._alive(v, now)}
            self.s[tok] = rec
        return rec

    @staticmethod
    def _alive(v, now):
        return now - v["seen"] < SESSION_IDLE and now - v["created"] < SESSION_MAX

    def get(self, tok: str | None) -> dict | None:
        if not tok:
            return None
        now = time.monotonic()
        with self.lock:
            v = self.s.get(tok)
            if not v or not self._alive(v, now):
                self.s.pop(tok, None)
                return None
            v["seen"] = now
            return v

    def end(self, tok: str | None):
        with self.lock:
            self.s.pop(tok or "", None)


CSS = """
:root{--paper:#F7F7F2;--ink:#171C19;--muted:#5F665F;--line:#D9DAD1;--green:#165B46;--warn:#9A3412}
a{color:var(--green)}*{box-sizing:border-box}body{margin:0;font:15px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif;color:var(--ink);background:var(--paper)}
main{max-width:1280px;margin:0 auto;padding:24px 16px 64px}
h1{font-size:28px;margin:0 0 4px;letter-spacing:-.01em}h2{font-size:17px;margin:32px 0 10px}
.muted{color:var(--muted)}.mono{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:13px}
.top{display:flex;justify-content:space-between;align-items:flex-start;gap:16px;flex-wrap:wrap;border-bottom:1px solid var(--ink);padding-bottom:16px}
.btn{display:inline-block;background:var(--green);color:#fff;border:0;padding:9px 16px;font:inherit;font-weight:600;text-decoration:none;cursor:pointer;border-radius:2px}
.btn.quiet{background:transparent;color:var(--green);border:1px solid var(--green)}
.btn.danger{background:transparent;color:var(--warn);border:1px solid var(--warn);padding:4px 10px;font-size:13px}
.stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:1px;background:var(--line);border:1px solid var(--line);margin-top:20px}
.stats div{background:var(--paper);padding:14px}.stats b{display:block;font-size:26px}
table{border-collapse:collapse;width:100%;font-size:14px}th,td{text-align:left;padding:8px 10px;border-bottom:1px solid var(--line);vertical-align:top}
th{border-bottom:1px solid var(--ink);white-space:nowrap;cursor:pointer;user-select:none}th:hover{color:var(--green)}
.scroll{overflow-x:auto;border:1px solid var(--line);background:#fff}
input[type=search],input[type=text],input[type=password]{font:inherit;padding:9px 10px;border:1px solid var(--ink);background:#fff;width:100%}
.bar{display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin:12px 0}.bar input{max-width:360px}
.login{max-width:380px;margin:12vh auto 0;padding:0 16px}.login label{display:block;margin:16px 0 6px;font-weight:600}
.msg{border-left:3px solid var(--warn);padding:8px 12px;background:#fff;margin:16px 0}.ok{border-color:var(--green)}
.ua{max-width:320px;overflow-wrap:anywhere;color:var(--muted);font-size:12px}
.bars div{display:flex;gap:10px;align-items:center;font-size:13px;margin:4px 0}.bars span.b{background:var(--green);height:10px;display:inline-block}
.bars .rl{width:14em}
.tabs{display:flex;gap:4px;border-bottom:1px solid var(--line);margin-bottom:20px}.tabs a{padding:10px 14px;text-decoration:none;color:var(--muted);font-weight:600;border-bottom:2px solid transparent;margin-bottom:-1px}
.tabs a[aria-current]{color:var(--ink);border-bottom-color:var(--green)}.tabs a:hover{color:var(--ink)}
form.inline{display:inline-flex;gap:6px;align-items:center;margin:0}.chip{border:1px solid var(--line);background:#fff;padding:4px 10px}
.linkish{background:none;border:0;color:var(--green);cursor:pointer;font:inherit;font-size:13px;text-decoration:underline;padding:0}
.bar input[type=text]{max-width:220px}button[disabled]{opacity:.6;cursor:default}
.goal{margin-top:20px;background:#fff;border:1px solid var(--line);padding:16px}
.goal-row{display:flex;justify-content:space-between;gap:12px;flex-wrap:wrap;align-items:baseline}.goal-row b{font-size:26px}
.goal-track{height:12px;background:#E6E7DF;margin-top:10px;overflow:hidden}.goal-fill{display:block;height:100%;width:0;background:var(--green)}.stats b.latest{font-size:15px;padding-top:9px}.mt{margin-top:16px}
"""


class Portal:
    def __init__(self, opts, store, log, research=None):
        self.opts, self.store, self.log, self.research = opts, store, log, research
        p = "/" + (opts.admin_path or "admin").strip("/")
        self.base = p
        self.user = opts.admin_user or "admin"
        self.password = opts.admin_password
        self.guard = LoginGuard()
        self.sessions = Sessions()
        self.tz = None
        if ZoneInfo and getattr(opts, "admin_tz", None):
            try:
                self.tz = ZoneInfo(opts.admin_tz)
            except Exception:
                self.tz = None
        self.secure_cookie = not getattr(opts, "insecure_cookies", False)

    # ---------------------------------------------------------------- routing
    def matches(self, path: str) -> bool:
        return path == self.base or path.startswith(self.base + "/")

    def handle(self, h, method: str, path: str, query: str = ""):
        if not self.password:
            return h.send_error(404)
        sub = path[len(self.base):] or "/"
        sess = self.sessions.get(self._cookie(h))
        if method == "GET":
            if sub == "/login":
                return self._login_page(h, sess)
            if sub in ("/", ""):
                if not sess:
                    return self._redirect(h, self.base + "/login")
                qs = urllib.parse.parse_qs(query)
                notice = ""
                if qs.get("deleted", [""])[0].isdigit():
                    notice = f"Deleted signature #{qs['deleted'][0]}."
                elif qs.get("missing", [""])[0].isdigit():
                    notice = f"Signature #{qs['missing'][0]} was not found."
                return self._dashboard(h, sess, notice)
            if sub == "/export.csv":
                return self._export(h, sess) if sess else self._redirect(h, self.base + "/login")
            if sub == "/usage":
                if not sess:
                    return self._redirect(h, self.base + "/login")
                return self._usage(h, sess, "team=1" in (query or ""))
            return h.send_error(404)
        if method == "POST":
            if not self._same_origin(h):
                return self._page(h, 403, "Forbidden", "<p>Request refused.</p>")
            form = self._form(h)
            if sub == "/login":
                return self._login(h, form)
            if not sess or not hmac.compare_digest(form.get("csrf", ""), sess["csrf"]):
                return self._redirect(h, self.base + "/login")
            if sub == "/logout":
                self.sessions.end(sess["token"])
                self.log.write(event="portal_logout", at=self._now(), ip=self._ip(h), user=sess["user"])
                return self._redirect(h, self.base + "/login", clear=True)
            if sub == "/delete":
                return self._delete(h, sess, form)
            if sub in ("/usage/hide", "/usage/show") and self.research:
                ip = form.get("ip") or (self._ip(h) if form.get("mine") else "")
                self.research.set_excluded(ip, sub == "/usage/hide")
                return self._redirect(h, self.base + "/usage")
        return h.send_error(404)

    # ---------------------------------------------------------------- helpers
    def _now(self):
        return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")

    @staticmethod
    def _ip(h):
        return h.headers.get("CF-Connecting-IP") or h.client_address[0]

    def _cookie(self, h):
        name = COOKIE if self.secure_cookie else COOKIE.replace("__Host-", "")
        for part in (h.headers.get("Cookie") or "").split(";"):
            k, _, v = part.strip().partition("=")
            if k == name:
                return v
        return None

    def _same_origin(self, h) -> bool:
        origin = h.headers.get("Origin")
        host = h.headers.get("Host", "")
        if not origin:
            return h.headers.get("Sec-Fetch-Site", "same-origin") in ("same-origin", "none")
        return urllib.parse.urlparse(origin).netloc == host

    @staticmethod
    def _form(h) -> dict:
        try:
            n = min(int(h.headers.get("Content-Length", 0)), 4096)
            raw = h.rfile.read(n).decode("utf-8", "replace")
        except Exception:
            return {}
        return {k: v[0] for k, v in urllib.parse.parse_qs(raw, keep_blank_values=True).items()}

    def _headers(self, h, nonce: str | None = None):
        csp = "default-src 'none'; img-src 'self' data:; form-action 'self'; frame-ancestors 'none'; base-uri 'none'"
        if nonce:
            csp += f"; style-src 'nonce-{nonce}'; script-src 'nonce-{nonce}'"
        h.send_header("Content-Security-Policy", csp)
        h.send_header("X-Robots-Tag", "noindex, nofollow, noarchive, nosnippet")
        h.send_header("Cache-Control", "no-store")
        h.send_header("Referrer-Policy", "same-origin")   # no-referrer would make browsers send Origin: null on our own form posts
        h.send_header("X-Content-Type-Options", "nosniff")
        h.send_header("X-Frame-Options", "DENY")
        h.send_header("Strict-Transport-Security", "max-age=31536000")

    def _set_cookie(self, value: str, max_age: int) -> str:
        flags = "Path=/; HttpOnly; SameSite=Strict" + ("; Secure" if self.secure_cookie else "")
        name = COOKIE if self.secure_cookie else COOKIE.replace("__Host-", "")
        return f"{name}={value}; Max-Age={max_age}; {flags}"

    def _redirect(self, h, to: str, cookie: str | None = None, clear: bool = False):
        h.send_response(303)
        h.send_header("Location", to)
        self._headers(h)
        if cookie:
            h.send_header("Set-Cookie", cookie)
        if clear:
            h.send_header("Set-Cookie", self._set_cookie("", 0))
        h.send_header("Content-Length", "0")
        h.end_headers()

    def _page(self, h, code: int, title: str, body: str, script: str = ""):
        nonce = secrets.token_urlsafe(16)
        doc = (f'<!doctype html><html lang="en"><head><meta charset="utf-8">'
               f'<meta name="viewport" content="width=device-width, initial-scale=1">'
               f'<meta name="robots" content="noindex, nofollow, noarchive">'
               f'<title>{html.escape(title)}</title><style nonce="{nonce}">{CSS}</style></head>'
               f'<body>{body}' + (f'<script nonce="{nonce}">{script}</script>' if script else "") + '</body></html>')
        data = doc.encode()
        h.send_response(code)
        h.send_header("Content-Type", "text/html; charset=utf-8")
        self._headers(h, nonce)
        h.send_header("Content-Length", str(len(data)))
        h.end_headers()
        h.wfile.write(data)

    def _fmt_time(self, iso: str) -> str:
        try:
            t = dt.datetime.fromisoformat(iso)
            if self.tz:
                t = t.astimezone(self.tz)
            return t.strftime("%Y-%m-%d %H:%M:%S %Z")
        except Exception:
            return iso

    # ---------------------------------------------------------------- pages
    def _login_page(self, h, sess, msg: str = "", code: int = 200):
        if sess and not msg:
            return self._redirect(h, self.base + "/")
        note = f'<div class="msg">{html.escape(msg)}</div>' if msg else ""
        body = f"""<div class="login"><h1>Signature portal</h1>
<p class="muted">G.R.E.E.N. AI petition. Team members only.</p>{note}
<form method="post" action="{self.base}/login" autocomplete="on">
<label for="u">Username</label><input id="u" name="username" type="text" autocomplete="username" required>
<label for="p">Password</label><input id="p" name="password" type="password" autocomplete="current-password" required>
<p><button class="btn" type="submit">Sign in</button></p></form></div>"""
        return self._page(h, code, "Sign in", body)

    def _login(self, h, form: dict):
        ip = self._ip(h)
        wait = self.guard.blocked(ip)
        if wait:
            self.log.write(event="portal_login_blocked", at=self._now(), ip=ip, retry_s=wait)
            return self._login_page(h, None, f"Too many failed attempts. Try again in {max(1, wait // 60)} minutes.", 429)
        user_ok = hmac.compare_digest(form.get("username", "").encode(), self.user.encode())
        pw_ok = hmac.compare_digest(form.get("password", "").encode(), self.password.encode())
        if not (user_ok and pw_ok):
            self.guard.fail(ip)
            self.log.write(event="portal_login_failed", at=self._now(), ip=ip)
            time.sleep(1.0)
            return self._login_page(h, None, "Wrong username or password.", 401)
        self.guard.success(ip)
        s = self.sessions.create(self.user, ip)
        self.log.write(event="portal_login", at=self._now(), ip=ip, user=self.user)
        return self._redirect(h, self.base + "/", cookie=self._set_cookie(s["token"], SESSION_MAX))

    def _dashboard(self, h, sess, notice: str = ""):
        rows = self.store.rows_full()
        n = len(rows)
        by_role: dict[str, int] = {}
        by_day: dict[str, int] = {}
        countries = set()
        for r in rows:
            by_role[r["role"]] = by_role.get(r["role"], 0) + 1
            day = self._fmt_time(r["created_at"])[:10]
            by_day[day] = by_day.get(day, 0) + 1
            if r.get("country"):
                countries.add(r["country"])
        today = dt.datetime.now(self.tz or dt.timezone.utc).strftime("%Y-%m-%d")
        latest = self._fmt_time(rows[-1]["created_at"]) if rows else "none yet"
        esc = html.escape
        goal = max(1, int(getattr(self.opts, "petition_goal", 1000) or 1000))
        pct = min(100.0, 100.0 * n / goal)
        goal_text = "Goal reached!" if n >= goal else f"{pct:.1f}% of our goal · {goal - n:,} to go"
        role_bars = "".join(
            f'<div><span class="rl">{esc(k)}</span><span class="b" data-w="{max(4, int(220 * v / n))}"></span>'
            f'<span class="mono">{v}</span></div>' for k, v in sorted(by_role.items(), key=lambda kv: -kv[1])) if n else ""
        trs = []
        for r in reversed(rows):
            trs.append(
                "<tr>"
                f'<td class="mono">{r["id"]}</td>'
                f'<td class="mono" data-sort="{esc(r["created_at"])}">{esc(self._fmt_time(r["created_at"]))}</td>'
                f'<td>{esc(r["first_name"])}</td><td>{esc(r["last_name"])}</td>'
                f'<td><a href="mailto:{esc(r["email"])}">{esc(r["email"])}</a></td>'
                f'<td>{esc(r["role"])}</td><td>{"Yes" if r["consent"] else "No"}</td>'
                f'<td class="mono">{esc(r.get("ip") or "")}</td><td class="mono">{esc(r.get("country") or "")}</td>'
                f'<td class="ua">{esc(r.get("user_agent") or "")}</td>'
                f'<td><form method="post" action="{self.base}/delete" class="del">'
                f'<input type="hidden" name="csrf" value="{sess["csrf"]}"><input type="hidden" name="id" value="{r["id"]}">'
                f'<button class="btn danger" type="submit">Delete</button></form></td>'
                "</tr>")
        note = f'<div class="msg ok">{esc(notice)}</div>' if notice else ""
        body = f"""<main>
{self._tabs("petition")}
<div class="top"><div><h1>Petition signatures</h1>
<p class="muted">Signed in as {esc(sess["user"])}. Times shown in {esc(self.opts.admin_tz or "UTC")}. Sessions end after 30 idle minutes.</p></div>
<div class="bar"><a class="btn" href="{self.base}/export.csv">Download CSV</a>
<form method="post" action="{self.base}/logout"><input type="hidden" name="csrf" value="{sess["csrf"]}"><button class="btn quiet" type="submit">Sign out</button></form></div></div>
{note}
<div class="goal"><div class="goal-row"><span><b>{n:,}</b> / {goal:,} signatures</span>
<span class="muted">{goal_text}</span></div>
<div class="goal-track" role="progressbar" aria-label="Signatures toward our goal" aria-valuemin="0"
aria-valuemax="{goal}" aria-valuenow="{min(n, goal)}"><span class="goal-fill" data-pct="{pct:.2f}"></span></div></div>
<div class="stats"><div><b>{n}</b>signatures</div><div><b>{by_day.get(today, 0)}</b>today</div>
<div><b>{len(by_role)}</b>roles represented</div><div><b>{len(countries)}</b>countries</div>
<div><b class="mono latest">{esc(latest)}</b>latest signature</div></div>
<h2>By role</h2><div class="bars">{role_bars or '<p class="muted">No signatures yet.</p>'}</div>
<h2>All signatures</h2>
<div class="bar"><input type="search" id="q" placeholder="Search name, email, role, IP" aria-label="Search signatures">
<span class="muted" id="shown">{n} shown</span></div>
<div class="scroll"><table id="t"><thead><tr><th>#</th><th>Signed</th><th>First name</th><th>Last name</th><th>Email</th>
<th>Role</th><th>Consent</th><th>IP address</th><th>Country</th><th>Browser</th><th></th></tr></thead>
<tbody>{"".join(trs) or '<tr><td colspan="11" class="muted">No signatures yet.</td></tr>'}</tbody></table></div>
<p class="muted mt">Country comes from Cloudflare. Deleting removes a signature for good; use it for test or spam entries.</p>
</main>"""
        script = """
document.querySelectorAll('.bars .b').forEach(b=>{b.style.width=b.dataset.w+'px'});
document.querySelectorAll('.goal-fill').forEach(f=>{const p=+f.dataset.pct;f.style.width=(p>0?Math.max(p,0.6):0)+'%'});
const q=document.getElementById('q'),rows=[...document.querySelectorAll('#t tbody tr')],shown=document.getElementById('shown');
q.addEventListener('input',()=>{const s=q.value.toLowerCase();let n=0;rows.forEach(r=>{const m=r.textContent.toLowerCase().includes(s);r.hidden=!m;if(m)n++});shown.textContent=n+' shown'});
document.querySelectorAll('form.del').forEach(f=>f.addEventListener('submit',e=>{const r=f.closest('tr').children;if(!confirm('Delete signature #'+r[0].textContent+' ('+r[2].textContent+' '+r[3].textContent+')? This cannot be undone.'))e.preventDefault()}));
document.querySelectorAll('#t th').forEach((th,i)=>th.addEventListener('click',()=>{const tb=document.querySelector('#t tbody');const dir=th.dataset.dir=th.dataset.dir==='asc'?'desc':'asc';
const key=r=>{const c=r.children[i];return c?(c.dataset.sort||c.textContent):''};
[...tb.rows].sort((a,b)=>{const x=key(a),y=key(b);const nx=+x,ny=+y;const c=(!isNaN(nx)&&!isNaN(ny)&&x!==''&&y!=='')?nx-ny:x.localeCompare(y);return dir==='asc'?c:-c}).forEach(r=>tb.appendChild(r))}));
"""
        return self._page(h, 200, "Petition signatures", body, script)

    def _tabs(self, current: str) -> str:
        tabs = [("petition", "Petition", self.base + "/"), ("usage", "AI demo usage", self.base + "/usage")]
        return ('<nav class="tabs" aria-label="Portal sections">' + "".join(
            f'<a href="{u}"{" aria-current=page" if k == current else ""}>{html.escape(t)}</a>' for k, t, u in tabs)
            + "</nav>")

    def _usage(self, h, sess, show_team: bool = False):
        esc = html.escape
        if not self.research:
            return self._page(h, 200, "AI demo usage", f"<main>{self._tabs('usage')}<p>Usage logging is off.</p></main>")
        hidden = self.research.excluded_ips()
        convs = self.research.conversations(exclude=hidden, include_team=show_team)
        storing_ip = getattr(self.opts, "store_visitor_ip", True)
        today = dt.datetime.now(self.tz or dt.timezone.utc).strftime("%Y-%m-%d")
        n_q = sum(c["questions"] for c in convs)
        ips = {c["ip"] for c in convs}
        today_n = sum(1 for c in convs if self._fmt_time(c["started"])[:10] == today)
        backup_q = sum(c["backup"] for c in convs)
        my_ip = self._ip(h)
        rows = []
        for c in convs:
            served = []
            if c["questions"] - c["backup"]:
                served.append(f"Capo-Bot {c['questions'] - c['backup']}")
            if c["backup"]:
                served.append(f"Atlas {c['backup']}")
            rows.append(
                "<tr>"
                f'<td class="mono" data-sort="{esc(c["started"])}">{esc(self._fmt_time(c["started"]))}</td>'
                f'<td class="mono">{esc(c["ip"]) if c["ip"] else "<span class=muted>not stored</span>"}'
                f'{" <span class=muted>(you)</span>" if c["ip"] and c["ip"] == my_ip else ""}'
                f'{" <span class=muted>(team)</span>" if c.get("team") else ""}</td>'
                f'<td class="mono">{esc(c["country"] or "")}</td>'
                f'<td class="mono">{c["questions"]}</td>'
                f'<td class="mono">{c["direct"]} / {c["thinking"]}</td>'
                f'<td>{esc(", ".join(served))}</td>'
                f'<td class="mono">{c["gpu_wh"]:.3f}</td>'
                f'<td class="mono" data-sort="{esc(c["last"])}">{esc(self._fmt_time(c["last"]))}</td>'
                f'<td><form method="post" action="{self.base}/usage/hide" class="inline"><input type="hidden" name="csrf" '
                f'value="{sess["csrf"]}"><input type="hidden" name="ip" value="{esc(c["ip"] or "")}">'
                f'<button class="btn danger" type="submit">Hide IP</button></form></td>'
                "</tr>")
        chips = "".join(
            f'<form method="post" action="{self.base}/usage/show" class="inline chip"><input type="hidden" name="csrf" '
            f'value="{sess["csrf"]}"><input type="hidden" name="ip" value="{esc(ip)}"><span class="mono">{esc(ip)}</span>'
            f'<button type="submit" class="linkish" aria-label="Show {esc(ip)} again">show again</button></form>'
            for ip in hidden) or '<span class="muted">None</span>'
        mine_hidden = my_ip in hidden
        body = f"""<main>
{self._tabs("usage")}
<div class="top"><div><h1>AI demo usage</h1>
<p class="muted">Conversations with the MediPredict demo. Questions and answers are never stored, only when a conversation
happened, where it came from and how it was answered. Follow-up questions count toward the same conversation.</p></div></div>
<div class="goal"><div class="goal-row"><span><b>{len(convs):,}</b> conversations</span>
<span class="muted">{today_n} today · {n_q:,} questions · {len(ips)} different IPs · {backup_q} answered by Atlas</span></div></div>
<h2>Your own testing</h2>
<p class="muted">Devices opened once with the demo's team link (demo.html?team=on) are marked as team and left out of
these numbers. {'<a href="' + self.base + '/usage">Hide team devices</a>' if show_team else '<a href="' + self.base + '/usage?team=1">Show team devices too</a>'}.
{"" if storing_ip else "Visitor IP addresses are not being stored (school-safe mode); older rows may still have them."}</p>
<h2>Hidden IPs</h2>
<p class="muted">Hide your own or the team's IPs so testing doesn't count. Hidden conversations are still kept, just not shown or counted.</p>
<div class="bar">{chips}</div>
<div class="bar">
<form method="post" action="{self.base}/usage/hide" class="inline"><input type="hidden" name="csrf" value="{sess["csrf"]}">
<input type="hidden" name="mine" value="1"><button class="btn quiet" type="submit"{" disabled" if mine_hidden else ""}>
{"Your IP is hidden" if mine_hidden else "Hide my IP (" + esc(my_ip) + ")"}</button></form>
<form method="post" action="{self.base}/usage/hide" class="inline"><input type="hidden" name="csrf" value="{sess["csrf"]}">
<input type="text" name="ip" placeholder="Another IP to hide" aria-label="IP to hide"> <button class="btn quiet" type="submit">Hide</button></form>
</div>
<h2>Conversations</h2>
<div class="bar"><input type="search" id="q" placeholder="Search IP, country, date" aria-label="Search conversations">
<span class="muted" id="shown">{len(convs)} shown</span></div>
<div class="scroll"><table id="t"><thead><tr><th>Started</th><th>IP address</th><th>Country</th><th>Questions</th>
<th>Direct / Thinking</th><th>Answered by</th><th>GPU Wh</th><th>Last question</th><th></th></tr></thead>
<tbody>{"".join(rows) or '<tr><td colspan="9" class="muted">No conversations yet.</td></tr>'}</tbody></table></div>
<p class="muted mt">Times in {esc(self.opts.admin_tz or "UTC")}. Country comes from Cloudflare.</p>
</main>"""
        script = """
const q=document.getElementById('q'),rows=[...document.querySelectorAll('#t tbody tr')],shown=document.getElementById('shown');
q.addEventListener('input',()=>{const s=q.value.toLowerCase();let n=0;rows.forEach(r=>{const m=r.textContent.toLowerCase().includes(s);r.hidden=!m;if(m)n++});shown.textContent=n+' shown'});
document.querySelectorAll('#t th').forEach((th,i)=>th.addEventListener('click',()=>{const tb=document.querySelector('#t tbody');const dir=th.dataset.dir=th.dataset.dir==='asc'?'desc':'asc';
const key=r=>{const c=r.children[i];return c?(c.dataset.sort||c.textContent):''};
[...tb.rows].sort((a,b)=>{const x=key(a),y=key(b);const nx=parseFloat(x),ny=parseFloat(y);const c=(!isNaN(nx)&&!isNaN(ny)&&/^[0-9.]+$/.test(x)&&/^[0-9.]+$/.test(y))?nx-ny:x.localeCompare(y);return dir==='asc'?c:-c}).forEach(r=>tb.appendChild(r))}));
"""
        return self._page(h, 200, "AI demo usage", body, script)

    def _export(self, h, sess):
        data = self.store.csv_full(self._fmt_time).encode("utf-8-sig")
        self.log.write(event="portal_export", at=self._now(), ip=self._ip(h), user=sess["user"], rows=self.store.count())
        h.send_response(200)
        h.send_header("Content-Type", "text/csv; charset=utf-8")
        h.send_header("Content-Disposition",
                      f'attachment; filename="petition-signatures-{dt.date.today().isoformat()}.csv"')
        self._headers(h)
        h.send_header("Content-Length", str(len(data)))
        h.end_headers()
        h.wfile.write(data)

    def _delete(self, h, sess, form):
        try:
            sid = int(form.get("id", ""))
        except ValueError:
            return self._redirect(h, self.base + "/")
        rec = self.store.delete(sid)
        if rec:
            self.log.write(event="portal_delete", at=self._now(), ip=self._ip(h), user=sess["user"],
                           signature_id=sid, email=rec["email"])
        return self._redirect(h, self.base + (f"/?deleted={sid}" if rec else f"/?missing={sid}"))
