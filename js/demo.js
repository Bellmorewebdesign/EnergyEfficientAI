// MediPredict Demo chat (full page and the compact homepage version).
// For every question: a bubble travels to the connection gate, the gate opens when the
// remote PC answers, the bubble takes the Direct or Thinking path the backend chose, the
// GPU works, and the reply travels back. Stages advance only on real backend events.
// Readings the backend doesn't send are left out.
(function () {
  "use strict";
  var cfg = window.DEMO_CONFIG || {};
  var thread = document.getElementById("thread");
  var form = document.getElementById("ask-form");
  if (!thread || !form) return;
  var input = document.getElementById("question");
  var sendBtn = document.getElementById("send");
  var empty = document.getElementById("chat-empty");
  var clearBtn = document.getElementById("chat-clear");
  var conn = document.getElementById("conn");
  var tpl = document.getElementById("run-template");
  var motionQuery = window.matchMedia ? window.matchMedia("(prefers-reduced-motion: reduce)") : { matches: false };

  var OFFLINE = "MediPredict AI demo is offline.";
  var CONN = {
    ready: "Ready",
    asleep: "Server asleep · Send a question to wake it.",
    operational: "Operational",
    waking: "Waking server…",
    suspending: "Server going to sleep · Send a question to wake it.",
    unavailable: "Server unavailable",
    busy: "Server busy · Try again in a few minutes",
    offline: OFFLINE,
    idle: "Remote PC"
  };
  var statusUrl = cfg.statusUrl || (cfg.endpoint ? cfg.endpoint.replace(/\/chat\/?$/, "/status") : null);
  // Natural pace for each stage (ms), about five seconds in total.
  var STAGES = ["sent", "gate", "route", "gpu", "return"];
  var MIN = { sent: 800, gate: 600, route: 1100, gpu: 1300, "return": 1100 };
  var LABEL = {
    sent: "Sending to remote PC",
    gate: "Connected",
    queued: "Waiting for server",
    gpu: "Generating answer",
    "return": "Answer on its way back"
  };

  function modeKey(m) {
    if (!m) return null;
    m = String(m).toLowerCase();
    if (m === "quick" || m === "direct") return "direct";
    if (m === "thinking" || m === "think") return "think";
    return "other";
  }
  function modeName(m) {
    var k = modeKey(m);
    if (k === "direct") return "Direct mode";
    if (k === "think") return "Thinking mode";
    if (k === "other") return m.charAt(0).toUpperCase() + m.slice(1) + " mode";
    return null;
  }

  document.querySelectorAll("[data-if-finetuned]").forEach(function (n) { n.hidden = !cfg.fineTuned; });

  var history = [];
  // A random id per conversation (new one on "New conversation"), so follow-ups count as one
  // conversation in the team's usage stats. It carries nothing about the visitor or the questions.
  function newConversationId() {
    var a = new Uint8Array(12);
    (window.crypto || window.msCrypto).getRandomValues(a);
    return Array.prototype.map.call(a, function (b) { return ("0" + b.toString(16)).slice(-2); }).join("");
  }
  var conversationId = newConversationId();
  // Team devices: open demo.html?team=on once (or ?team=off to undo) so the team's own testing is
  // left out of the usage numbers. Stored only in this browser.
  var teamDevice = false;
  try {
    var tp = new URLSearchParams(location.search).get("team");
    if (tp === "on") localStorage.setItem("medipredict-team", "1");
    if (tp === "off") localStorage.removeItem("medipredict-team");
    teamDevice = localStorage.getItem("medipredict-team") === "1";
    if (tp) history.replaceState(null, "", location.pathname + location.hash);
  } catch (_) {}
  var busy = false;
  var latestRun = null;

  setConn(cfg.endpoint ? "idle" : "offline");

  // Example questions: clicking one asks it and folds the list away again.
  var drawer = document.getElementById("example-drawer");
  document.querySelectorAll("[data-example]").forEach(function (b) {
    b.addEventListener("click", function () {
      if (busy) { input.value = b.textContent; input.focus(); return; }
      input.value = b.textContent;
      if (drawer) drawer.open = false;
      if (form.requestSubmit) form.requestSubmit(); else form.dispatchEvent(new Event("submit", { cancelable: true }));
    });
  });

  // Energy panel: totals for this conversation, updated after every answer.
  var SV = cfg.savings || {};
  var session = { used: 0, allThinking: 0, idle: 0, n: 0, source: null };
  function svText(id, t) { var n = document.getElementById(id); if (n) n.textContent = t; }
  function fmtLb(v) {
    return v >= 2000 ? (v / 2000).toFixed(v >= 20000 ? 0 : 1) + " tons" : v >= 10 ? Math.round(v).toLocaleString("en-US") + " lb" : v.toFixed(1) + " lb";
  }
  function renderSavings() {
    if (!document.getElementById("savings")) return;
    if (!session.n) {
      svText("sv-used", "0 Wh"); svText("sv-pct", "\u2013"); svText("sv-co2", "\u2013");
      svText("sv-b-route", "\u2013"); svText("sv-b-idle", SV.idleWhPerAnswer ? "\u2013" : "being measured");
      svText("sv-src", "Ask a question to start the meter.");
      return;
    }
    svText("sv-used", fmtWh(session.used));
    svText("sv-used-l", "used for " + session.n + (session.n === 1 ? " answer" : " answers") + " so far");
    // One combined figure; the breakdown below splits it into routing/optimization and powering down.
    var baseline = session.allThinking + session.idle;
    var saved = Math.max(0, baseline - session.used);
    var pct = baseline > 0 ? Math.round(100 * saved / baseline) : 0;
    var routePct = baseline > 0 ? Math.round(100 * Math.max(0, session.allThinking - session.used) / baseline) : 0;
    svText("sv-b-route", routePct + "%");
    svText("sv-b-idle", SV.idleWhPerAnswer ? Math.max(0, pct - routePct) + "%" : "being measured");
    svText("sv-pct", pct + "%");
    svText("sv-pct-l", pct > 0 ? "less than an unoptimized model"
      : "saved so far: every question needed full reasoning");
    var kwhDay = (saved / session.n) * (SV.questionsPerDay || 1e6) / 1000 * (SV.pue || 1);
    svText("sv-co2", fmtLb(kwhDay * (SV.lbCo2PerKwh || 0.81)));
    svText("sv-co2-l", "of CO\u2082 a data center answering " + (SV.questionsPerDay || 1e6).toLocaleString("en-US")
      + " questions a day like these would save daily");
    svText("sv-src", session.source === "pc" ? "Measured at the wall (smart plug, whole PC)" : "From the graphics card's power readings");
  }
  function addToSavings(done, mode) {
    var pc = done.pc_energy_wh, gpu = done.energy_wh;
    var useWall = pc != null && (session.source === "pc" || session.n === 0);
    var e = useWall ? pc : gpu;
    if (e == null || !(mode === "direct" || mode === "think")) return;
    if (session.n === 0) session.source = useWall ? "pc" : "gpu";
    var ratio = (session.source === "pc" && SV.thinkingRatioPc) || SV.thinkingRatio || 1;
    session.used += e;
    // Unoptimized baseline: base model, always Thinking, no routing, never powering down.
    session.allThinking += mode === "think" ? e * (SV.thinkingAnswerRatio || 1) : e * ratio;
    session.idle += SV.idleWhPerAnswer || 0;        // powering down between questions, once measured
    session.n += 1;
    renderSavings();
  }

  form.addEventListener("submit", function (e) {
    e.preventDefault();
    var text = input.value.trim();
    if (!text || busy) return;
    input.value = "";
    newTurn(text);
  });

  clearBtn.addEventListener("click", function () {
    if (latestRun) latestRun.cancel();
    history = [];
    conversationId = newConversationId();
    session = { used: 0, allThinking: 0, idle: 0, n: 0, source: null };
    renderSavings();
    thread.innerHTML = "";
    empty.hidden = false;
    clearBtn.hidden = true;
    setBusy(false);
    input.focus();
  });

  function setConn(state) {
    if (state === "online") state = "ready";
    conn.dataset.state = state;
    conn.classList.toggle("on", state === "ready" || state === "operational");
    conn.textContent = CONN[state] || CONN.idle;
  }

  // Server state from the always-on gateway, so visitors see it before asking.
  function checkStatus() {
    if (!statusUrl || cfg.protocol === "ollama" || busy || document.hidden) return;
    fetch(statusUrl, { cache: "no-store" })
      .then(function (r) { if (!r.ok) throw new Error(r.status); return r.json(); })
      .then(function (d) {
        // With Atlas's backup model, the demo answers whatever the main server is doing.
        var s = d.backup && d.state !== "ready" ? "operational" : d.state;
        if (!busy && CONN[s]) setConn(s);
      })
      .catch(function () { if (!busy) setConn("offline"); });
  }
  checkStatus();
  setInterval(checkStatus, 20000);
  document.addEventListener("visibilitychange", checkStatus);

  function setBusy(b) {
    busy = b;
    sendBtn.disabled = b;
    sendBtn.firstChild.nodeValue = b ? "Wait " : "Send ";
  }

  function el(tag, cls, text) {
    var n = document.createElement(tag);
    if (cls) n.className = cls;
    if (text != null) n.textContent = text;
    return n;
  }

  function nearBottom() { return window.innerHeight + window.scrollY >= document.body.scrollHeight - 160; }

  function fmtWh(v) { return (v < 0.01 ? v.toFixed(4) : v < 1 ? v.toFixed(3) : v.toFixed(2)) + " Wh"; }

  function newTurn(text) {
    empty.hidden = true;
    clearBtn.hidden = false;
    if (latestRun && latestRun.state === "failed") latestRun.dropRetry();
    var userLi = el("li", "msg msg-user");
    userLi.appendChild(el("div", "bubble-user", text));
    var botLi = el("li", "msg msg-bot");
    var botText = el("div", "bubble-bot");
    botLi.appendChild(botText);
    thread.appendChild(userLi);
    thread.appendChild(botLi);
    var run = new Run(text, userLi, botLi, botText);
    latestRun = run;
    run.start();
    userLi.scrollIntoView({ block: "nearest", behavior: motionQuery.matches ? "auto" : "smooth" });
  }

  // ---------------------------------------------------------------------------
  // Answers often use markdown (**bold**, headings, numbered and bulleted lists). Render it as real
  // formatting. Everything the model writes is HTML-escaped FIRST; only our own tags are added after.
  function esc(t) { return t.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;"); }
  function inlineMd(t) {
    return esc(t)
      .replace(/\*\*([^*\n]+?)\*\*/g, "<strong>$1</strong>")
      .replace(/__([^_\n]+?)__/g, "<strong>$1</strong>")
      .replace(/(^|[^*\w])\*([^*\n]+?)\*(?!\w)/g, "$1<em>$2</em>")
      .replace(/`([^`\n]+)`/g, "<code>$1</code>")
      .replace(/\*\*/g, "");                                  // a bold marker still open mid-stream
  }
  function renderMd(text) {
    var out = [], para = [], list = null, sub = null;
    function closeSub() { if (sub) { out[out.length - 1] = out[out.length - 1].replace(/<\/li>$/, "<ul>" + sub.join("") + "</ul></li>"); sub = null; } }
    function closeList() { closeSub(); if (list) { out.push("</" + list + ">"); list = null; } }
    function flushPara() { if (para.length) { out.push("<p>" + para.join("<br>") + "</p>"); para = []; } }
    text.replace(/\r/g, "").split("\n").forEach(function (line) {
      var m;
      if (!line.trim()) { flushPara(); closeList(); return; }
      if ((m = line.match(/^\s*#{1,6}\s+(.*)$/)) || (m = line.match(/^\s*\*\*([^*]+)\*\*\s*:?\s*$/))) {
        flushPara(); closeList(); out.push("<h4>" + inlineMd(m[1].replace(/\*\*/g, "")) + "</h4>"); return;
      }
      var indent = (line.match(/^\s*/) || [""])[0].length;
      if ((m = line.match(/^\s*[-*•]\s+(.*)$/)) && list && indent >= 2) {
        (sub = sub || []).push("<li>" + inlineMd(m[1]) + "</li>"); return;
      }
      var num = line.match(/^\s*(\d+)[.)]\s+(.*)$/), bul = line.match(/^\s*[-*•]\s+(.*)$/);
      if (num || bul) {
        flushPara(); closeSub();
        var kind = num ? "ol" : "ul";
        if (list !== kind) { closeList(); out.push(num && num[1] !== "1" ? '<ol start="' + num[1] + '">' : "<" + kind + ">"); list = kind; }
        out.push("<li>" + inlineMd(num ? num[2] : bul[1]) + "</li>");
        return;
      }
      if (list) {
        if (indent >= 2) { out[out.length - 1] = out[out.length - 1].replace(/<\/li>$/, "<br>" + inlineMd(line.trim()) + "</li>"); return; }
        closeList();
      }
      para.push(inlineMd(line.trim()));
    });
    flushPara(); closeList();
    return out.join("");
  }
  function showAnswer(node, text) { node.classList.add("md"); node.innerHTML = renderMd(text); }

  function Run(text, userLi, botLi, botText) {
    this.text = text;
    this.userLi = userLi;
    this.botLi = botLi;
    this.botText = botText;
    this.attempt = 0;
  }

  Run.prototype.start = function () {
    var self = this;
    var attempt = ++this.attempt;
    if (this.root) this.root.remove();
    var old = this.botLi.querySelector(".after");
    if (old) old.remove();
    this.botText.textContent = "";

    this.root = tpl.content.firstElementChild.cloneNode(true);
    this.userLi.appendChild(this.root);
    var svg = this.svg = this.root.querySelector(".run-dwg");
    this.q = svg.querySelector(".d-q");
    this.a = svg.querySelector(".d-a");
    this.pIn = svg.querySelector(".d-in");
    this.paths = { direct: svg.querySelector(".d-path-direct"), think: svg.querySelector(".d-path-think"), main: svg.querySelector(".d-path-main") };
    this.labelEl = this.root.querySelector("[data-label]");
    this.stepEl = this.root.querySelector("[data-step]");
    this.timeEl = this.root.querySelector("[data-time]");
    this.routeEl = this.root.querySelector("[data-route]");
    if (cfg.renders && cfg.renders.pc) {
      svg.querySelector(".d-pc-render").setAttribute("href", cfg.renders.pc);
      svg.classList.add("has-pc-render");
    }

    this.state = "running";
    this.ev = {};
    this.samples = [];
    this.idle = [];
    this.shared = false;
    this.answer = "";
    this.t0 = performance.now();
    this.tween = null;
    setBusy(true);

    this.place(this.q, this.pIn, 0);
    this.enter(0);
    this.request(attempt);
    var loop = function () {
      if (!self.alive(attempt)) return;
      self.tick();
      self.raf = requestAnimationFrame(loop);
    };
    this.raf = requestAnimationFrame(loop);
  };

  Run.prototype.alive = function (attempt) { return attempt === this.attempt && this.state === "running"; };
  Run.prototype.cancel = function () { this.state = "cancelled"; if (this.ctrl) this.ctrl.abort(); cancelAnimationFrame(this.raf); };
  Run.prototype.now = function () { return (performance.now() - this.t0) / 1000; };

  // ---- backend ---------------------------------------------------------------
  Run.prototype.request = function (attempt) {
    var self = this;
    if (!cfg.endpoint) {
      setTimeout(function () { if (self.alive(attempt)) self.fail(OFFLINE, true); }, MIN.sent + 200);
      return;
    }
    var msgs = history.slice(-(cfg.historyLimit || 12)).concat([{ role: "user", content: this.text }]);
    var body = cfg.protocol === "ollama"
      ? { model: cfg.model, stream: true, messages: (cfg.system ? [{ role: "system", content: cfg.system }] : []).concat(msgs) }
      : { messages: msgs, conversation_id: conversationId, team: teamDevice };
    this.ctrl = new AbortController();
    var timer = setTimeout(function () { self.ctrl.abort(); }, cfg.connectTimeoutMs || 20000);
    fetch(cfg.endpoint, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
      signal: this.ctrl.signal
    }).then(function (res) {
      clearTimeout(timer);
      if (!self.alive(attempt)) return;
      if (!res.ok || !res.body) throw new Error("HTTP " + res.status);
      if (cfg.protocol === "ollama") self.onEvent({ type: "ack" }, attempt);
      return self.readStream(res.body, attempt);
    }).catch(function () {
      clearTimeout(timer);
      if (!self.alive(attempt)) return;
      if (self.ev.ack) self.fail(self.answer ? "The answer stopped early." : "The remote PC stopped responding.", false);
      else self.fail(OFFLINE, true);
    });
  };

  Run.prototype.readStream = function (stream, attempt) {
    var self = this;
    var reader = stream.getReader();
    var decoder = new TextDecoder();
    var buf = "";
    function pump() {
      return reader.read().then(function (r) {
        if (!self.alive(attempt)) { reader.cancel(); return; }
        if (r.done) {
          if (buf.trim()) self.line(buf, attempt);
          if (!self.ev.done && self.alive(attempt)) throw new Error("stream ended");
          return;
        }
        buf += decoder.decode(r.value, { stream: true });
        var lines = buf.split("\n");
        buf = lines.pop();
        lines.forEach(function (l) { if (l.trim()) self.line(l, attempt); });
        return pump();
      });
    }
    return pump();
  };

  Run.prototype.line = function (l, attempt) {
    var msg;
    try { msg = JSON.parse(l.replace(/^data:\s*/, "")); } catch (e) { return; }
    if (cfg.protocol === "ollama") this.fromOllama(msg, attempt);
    else this.onEvent(msg, attempt);
  };

  // Ollama reports the model, the text and timings, but not a mode or readings.
  Run.prototype.fromOllama = function (m, attempt) {
    if (m.error) return this.onEvent({ type: "error" }, attempt);
    if (!this.ev.route && m.model) this.onEvent({ type: "route", model: m.model }, attempt);
    var t = m.message && m.message.content;
    if (t) this.onEvent({ type: "token", text: t }, attempt);
    if (m.done) this.onEvent({ type: "done", tokens: m.eval_count || null, gen_s: m.eval_duration ? m.eval_duration / 1e9 : null }, attempt);
  };

  Run.prototype.onEvent = function (e, attempt) {
    if (!this.alive(attempt)) return;
    switch (e.type) {
      case "status":
        if (e.state === "asleep") { this.ev.wake = true; this.ev.asleep = true; setConn("waking"); }
        else if (e.state === "waking") { this.ev.wake = true; this.ev.wakeDetail = e.detail || ""; this.ev.wakeElapsed = e.elapsed_s; setConn("waking"); }
        else if (e.state === "ready") { this.ev.ready = true; setConn("ready"); }
        else if (e.state === "unavailable") setConn("unavailable");
        break;
      case "ack": this.ev.ack = true; setConn("ready"); break;
      case "loading": this.ev.loading = true; break;
      case "thinking": this.ev.thinking = true; break;   // Thinking mode is reasoning; text is never sent   // model unloaded after keep_alive; loading now
      case "queued": this.ev.queued = true; break;
      case "route": this.ev.route = e; break;
      case "start": this.ev.queued = false; this.ev.start = true; break;
      case "token":
        this.ev.queued = false;
        this.ev.start = true;
        this.answer += e.text || "";
        var stick = nearBottom();
        showAnswer(this.botText, this.answer);   // answer shows as soon as it arrives, formatted
        if (stick) window.scrollTo(0, document.body.scrollHeight);
        break;
      case "idle":
        (e.samples || []).forEach(function (s) { this.idle.push({ t: s.t_s, power: s.power_w, temp: s.gpu_temp_c, pc: s.pc_power_w }); }, this);
        break;
      case "telemetry":
        this.samples.push({ t: e.t_s != null ? e.t_s : this.now(), power: e.power_w, temp: e.gpu_temp_c, pc: e.pc_power_w });
        if (e.active_requests > 1) this.shared = true;
        break;
      case "done":
        this.ev.done = e;
        this.ev.ack = true;
        this.ev.queued = false;
        if (!this.ev.route) this.ev.route = { model: cfg.model };
        this.ev.start = true;
        this.tEnd = this.now();
        if (e.active_requests_max > 1) this.shared = true;
        history.push({ role: "user", content: this.text });
        history.push({ role: "assistant", content: this.answer });
        setBusy(false);
        break;
      case "error":
        if (e.code === "wake_timeout") {
          setConn("asleep");
          this.fail("The server didn't wake up in time. Your question is saved.", true);
          this.root.classList.remove("waking", "wake-pulse");
          this.root.classList.add("asleep");
        }
        else if (e.code === "unavailable") { setConn("unavailable"); this.fail("Server unavailable.", !this.ev.ack); }
        else if (e.code === "busy") { setConn("busy"); this.fail("The server is busy with a test run. Please try again in a few minutes.", true); }
        else this.fail("The remote PC reported a problem.", false);
        break;
    }
  };

  // ---- animation -------------------------------------------------------------
  Run.prototype.gateOpen = function (next) {
    switch (STAGES[next]) {
      case "gate": return !!this.ev.ack;
      case "route": return !!this.ev.route && !this.ev.queued;
      case "gpu": return !!this.ev.start;
      case "return": return !!this.ev.done;
      default: return true;
    }
  };

  Run.prototype.tick = function () {
    var now = performance.now();
    var inStage = now - this.stageT0;
    var name = STAGES[this.stage];
    if (this.tween) this.stepTween(now);
    var waking = this.ev.wake && !this.ev.ack && this.state === "running";
    if (name === "sent" && !this.tween && waking) {
      if (!this.root.classList.contains("waking")) {
        this.root.classList.add("waking", "wake-pulse");
        this.wakeT0 = now;
      }
      this.setLabel("Waking server…");
    }
    if (this.root.classList.contains("waking") && !waking) this.root.classList.remove("waking", "asleep");
    if (this.ev.asleep && !this.ev.ready) this.root.classList.add("asleep");
    if (name === "gate") {
      this.setLabel(this.ev.queued ? LABEL.queued : LABEL.gate);
      this.root.classList.toggle("queued", !!this.ev.queued);
    }
    if (name === "route" && inStage >= MIN.route && !this.tween && !this.ev.start && this.ev.loading) {
      this.setLabel("Loading model…");
    }
    if (inStage >= MIN[name] && !this.tween) {
      if (this.stage === STAGES.length - 1) return this.finish();
      if (this.gateOpen(this.stage + 1)) this.enter(this.stage + 1);
    }
    if (STAGES[this.stage] === "gpu") this.setLabel(this.ev.thinking && !this.answer ? "Thinking…" : LABEL.gpu);
    var parts = [], tip = [];
    var last = this.samples[this.samples.length - 1];
    if (name === "gpu" && last) {
      if (last.temp != null) { parts.push(Math.round(last.temp) + " °C"); tip.push("GPU temperature (°C)"); }
      if (last.power != null) { parts.push(Math.round(last.power) + " W GPU"); tip.push("GPU power (W)"); }
      if (last.pc != null) { parts.push(Math.round(last.pc) + " W whole PC"); tip.push("Whole-PC power (W)"); }
      if (this.shared) { parts.push("shared"); tip.push("shared by several visitors"); }
    }
    var total = (now - this.t0) / 1000;
    if (waking && name === "sent" && this.wakeT0 && now - this.wakeT0 > 5000) {
      // Waking is taking a while: keep the real status visible.
      if (this.ev.wakeDetail) parts.push(this.ev.wakeDetail);
    }
    if (total > 3 && name !== "return") parts.push(total.toFixed(1) + " s");
    this.timeEl.textContent = parts.join(" · ");
    this.timeEl.title = tip.join(", ");
    this.root.classList.toggle("long", name === "gpu" && inStage > 2500);
  };

  Run.prototype.setLabel = function (t) { if (this.labelEl.textContent !== t) this.labelEl.textContent = t; };

  Run.prototype.enter = function (i) {
    this.stage = i;
    this.stageT0 = performance.now();
    var name = STAGES[i];
    this.stepEl.textContent = (i + 1) + "/" + STAGES.length;
    var r = this.root;
    if (name === "sent") {
      this.setLabel(LABEL.sent);
      this.go(this.q, [[this.pIn, 0, 1]], MIN.sent);
    } else if (name === "gate") {
      r.classList.add("gate-open");
    } else if (name === "route") {
      var route = this.ev.route || {};
      var key = modeKey(route.mode);
      this.key = key === "direct" || key === "think" ? key : "main";
      r.classList.add("route-" + this.key);
      this.setLabel(modeName(route.mode) || "Model selected");
      this.routeEl.hidden = false;
      this.routeEl.innerHTML = "";
      this.routeEl.appendChild(el("b", null, route.model || cfg.model || ""));
      if (route.reason) this.routeEl.appendChild(el("span", null, route.reason));
      this.go(this.q, [[this.paths[this.key], 0, 1]], MIN.route);
    } else if (name === "gpu") {
      r.classList.add("gpu-on");
      this.q.style.opacity = 0;
      this.setLabel(LABEL.gpu);
    } else if (name === "return") {
      r.classList.remove("gpu-on");
      this.setLabel(LABEL["return"]);
      this.a.style.opacity = 1;
      this.go(this.a, [[this.paths[this.key], 1, 0], [this.pIn, 1, 0]], MIN["return"]);
    }
  };

  // Move a bubble along one or more path segments: [path, fromFraction, toFraction].
  Run.prototype.go = function (bubble, segs, ms) {
    bubble.style.opacity = 1;
    var lens = segs.map(function (s) { return s[0].getTotalLength() * Math.abs(s[2] - s[1]); });
    var total = lens.reduce(function (a, b) { return a + b; }, 0) || 1;
    if (motionQuery.matches) {
      var lastSeg = segs[segs.length - 1];
      this.place(bubble, lastSeg[0], lastSeg[2]);
      this.tween = null;
      return;
    }
    this.tween = { bubble: bubble, segs: segs, lens: lens, total: total, t0: performance.now(), ms: ms * 0.85 };
  };

  Run.prototype.place = function (bubble, path, f) {
    var p = path.getPointAtLength(path.getTotalLength() * f);
    bubble.setAttribute("transform", "translate(" + p.x.toFixed(1) + " " + p.y.toFixed(1) + ")");
  };

  Run.prototype.stepTween = function (now) {
    var t = this.tween;
    var k = Math.min(1, (now - t.t0) / t.ms);
    var e = k < .5 ? 2 * k * k : 1 - Math.pow(-2 * k + 2, 2) / 2;
    var d = e * t.total;
    for (var i = 0; i < t.segs.length; i++) {
      if (d <= t.lens[i] || i === t.segs.length - 1) {
        var s = t.segs[i];
        var f = t.lens[i] ? Math.min(1, d / t.lens[i]) : 1;
        this.place(t.bubble, s[0], s[1] + (s[2] - s[1]) * f);
        break;
      }
      d -= t.lens[i];
    }
    if (k >= 1) this.tween = null;
  };

  // ---- endings ---------------------------------------------------------------
  Run.prototype.finish = function () {
    this.state = "done";
    cancelAnimationFrame(this.raf);
    this.root.remove();
    this.root = null;

    var d = this.ev.done || {};
    var route = this.ev.route || {};
    var elapsed = d.elapsed_s != null ? d.elapsed_s : (this.tEnd || this.now());
    var after = el("div", "after");

    // Compact result: mode · time · energy (or power), with what it covers.
    var bits = [];
    var mn = modeName(route.mode);
    if (route.server) bits.push(route.server);   // e.g. "Atlas (backup)" when the main server was asleep or busy
    if (mn) bits.push(mn);
    bits.push(elapsed.toFixed(1) + " s");
    var shared = this.shared ? ", shared server" : "";
    var est = d.energy_method && /estimat/i.test(d.energy_method) ? " est." : "";
    if (d.energy_wh != null) bits.push(fmtWh(d.energy_wh) + " GPU energy" + est + shared);
    if (d.pc_energy_wh != null) bits.push(fmtWh(d.pc_energy_wh) + " whole-PC energy" + shared);
    var avg = function (arr) { return arr.length ? Math.round(arr.reduce(function (a, b) { return a + b; }, 0) / arr.length) : null; };
    var gpuW = avg(this.samples.map(function (s) { return s.power; }).filter(function (v) { return v != null; }));
    var pcW = avg(this.samples.map(function (s) { return s.pc; }).filter(function (v) { return v != null; }));
    if (d.energy_wh == null && gpuW != null) bits.push(gpuW + " W average GPU power" + shared);
    if (d.pc_energy_wh == null && pcW != null) bits.push(pcW + " W average whole-PC power" + shared);
    if (d.score && d.score.reference) bits.push("Benchmark score: " + d.score.label);
    after.appendChild(el("p", "run-result", bits.join(" · ")));
    if (!this.shared) addToSavings(d, modeKey(route.mode));   // a shared GPU would mix in other visitors' energy

    // Details: graph and full readings.
    var det = el("details", "run-details");
    det.appendChild(el("summary", null, "Run details"));
    var body = el("div", "run-body");
    if (this.samples.length >= 2) body.appendChild(this.graph());
    var dl = el("dl");
    function row(k, v) { var w = el("div"); w.appendChild(el("dt", null, k)); w.appendChild(el("dd", null, v)); dl.appendChild(w); }
    row("Model", route.model || cfg.model);
    if (mn) row("Mode", mn);
    if (route.reason) row("Why this mode", route.reason);
    row("Response time", elapsed.toFixed(1) + " s");
    if (d.tokens) row("Tokens", d.tokens + (d.gen_s ? " · " + Math.round(d.tokens / d.gen_s) + " per second" : ""));
    var temps = this.samples.map(function (s) { return s.temp; }).filter(function (v) { return v != null; });
    var scope = this.shared ? " · shared by several visitors" : "";
    if (temps.length) row("GPU temperature (°C)", "peak " + Math.round(Math.max.apply(null, temps)) + scope);
    if (gpuW != null) row("GPU power (W)", "average " + gpuW + scope);
    if (pcW != null) row("Whole-PC power (W)", "average " + pcW + scope);
    if (d.energy_wh != null) row("GPU energy (Wh)", fmtWh(d.energy_wh).replace(" Wh", "") + (d.energy_method ? " · " + d.energy_method : "") + scope);
    if (d.pc_energy_wh != null) row("Whole-PC energy (Wh)", fmtWh(d.pc_energy_wh).replace(" Wh", "") + scope);
    body.appendChild(dl);
    det.appendChild(body);
    after.appendChild(det);
    this.botLi.appendChild(after);
  };

  // GPU power, whole-PC power and GPU temperature over the run.
  Run.prototype.graph = function () {
    var ns = "http://www.w3.org/2000/svg";
    var W = 520, H = 210, L = 44, R = 44, T = 18, B = 34;
    var all = this.idle.concat(this.samples);
    var tMin = Math.min(0, all[0].t), tMax = Math.max(this.tEnd || 0, all[all.length - 1].t);
    var pw = all.map(function (s) { return s.power; }).concat(all.map(function (s) { return s.pc; })).filter(function (v) { return v != null; });
    var hasPc = all.some(function (s) { return s.pc != null; });
    if (hasPc) { H += 16; B += 16; }
    var tp = all.map(function (s) { return s.temp; }).filter(function (v) { return v != null; });
    var pMax = Math.max(50, Math.ceil(Math.max.apply(null, pw.length ? pw : [0]) / 50) * 50);
    var tLo = tp.length ? Math.floor(Math.min.apply(null, tp) / 10) * 10 : 0;
    var tHi = tp.length ? Math.ceil((Math.max.apply(null, tp) + 0.01) / 10) * 10 : 100;
    function x(t) { return L + (t - tMin) / ((tMax - tMin) || 1) * (W - L - R); }
    function yP(v) { return T + (1 - v / pMax) * (H - T - B); }
    function yT(v) { return T + (1 - (v - tLo) / ((tHi - tLo) || 1)) * (H - T - B); }
    function node(tag, attrs, text) {
      var n = document.createElementNS(ns, tag);
      for (var k in attrs) n.setAttribute(k, attrs[k]);
      if (text != null) n.textContent = text;
      return n;
    }
    var svg = node("svg", { viewBox: "0 0 " + W + " " + H, "class": "run-graph", role: "img",
      "aria-label": "GPU power" + (hasPc ? ", whole-PC power" : "") + " and GPU temperature during this run" });
    if (this.idle.length) {
      svg.appendChild(node("rect", { x: x(tMin), y: T, width: x(0) - x(tMin), height: H - T - B, "class": "g-idle" }));
      svg.appendChild(node("text", { x: x(tMin) + 4, y: T + 12, "class": "g-note" }, "Idle, model loaded"));
    }
    [0, pMax / 2, pMax].forEach(function (v) {
      svg.appendChild(node("line", { x1: L, x2: W - R, y1: yP(v), y2: yP(v), "class": "g-grid" }));
      svg.appendChild(node("text", { x: L - 6, y: yP(v) + 4, "class": "g-axis", "text-anchor": "end" }, String(v)));
    });
    if (tp.length) [tLo, tHi].forEach(function (v) {
      svg.appendChild(node("text", { x: W - R + 6, y: yT(v) + 4, "class": "g-axis" }, String(v)));
    });
    svg.appendChild(node("line", { x1: x(0), x2: x(0), y1: T - 6, y2: H - B, "class": "g-start" }));
    svg.appendChild(node("text", { x: x(0) + 4, y: H - B - 6, "class": "g-note" }, "Request began"));
    function line(key, y, cls, tip) {
      var pts = all.filter(function (s) { return s[key] != null; }).map(function (s) { return x(s.t).toFixed(1) + "," + y(s[key]).toFixed(1); });
      if (pts.length > 1) {
        var pl = node("polyline", { points: pts.join(" "), "class": cls });
        pl.appendChild(node("title", {}, tip));
        svg.appendChild(pl);
      }
    }
    if (hasPc) line("pc", yP, "g-pc", "Whole-PC power (W)");
    line("power", yP, "g-power", "GPU power (W)");
    if (tp.length) line("temp", yT, "g-temp", "GPU temperature (°C)");
    var step = Math.max(1, Math.ceil((tMax - tMin) / 6));
    for (var s = Math.ceil(tMin); s <= Math.ceil(tMax); s += step) {
      svg.appendChild(node("text", { x: x(s), y: H - B + 16, "class": "g-axis", "text-anchor": "middle" }, s + " s"));
    }
    svg.appendChild(node("text", { x: L, y: H - (hasPc ? 18 : 2), "class": "g-key g-key-power" }, "— GPU power (W)" + (hasPc ? "   ·· Whole-PC power (W)" : "") + ", left axis"));
    if (tp.length) svg.appendChild(node("text", hasPc ? { x: L, y: H - 2, "class": "g-key" } : { x: W - R, y: H - 2, "class": "g-key", "text-anchor": "end" }, "--- GPU temperature (°C), right axis"));
    return svg;
  };

  // Offline: the bubble stops at the closed gate.
  Run.prototype.fail = function (message, atGate) {
    var self = this;
    this.state = "failed";
    if (this.ctrl) this.ctrl.abort();
    cancelAnimationFrame(this.raf);
    this.tween = null;
    var r = this.root;
    r.classList.add("failed");
    r.classList.remove("gpu-on", "gate-open");
    if (atGate) this.place(this.q, this.pIn, 1);
    this.q.style.opacity = atGate ? 1 : 0;
    this.a.style.opacity = 0;
    this.labelEl.textContent = message;
    this.stepEl.textContent = "";
    this.timeEl.remove();
    var retry = el("button", "btn-quiet", "Retry");
    retry.type = "button";
    retry.addEventListener("click", function () { self.start(); });
    r.querySelector(".run-status").appendChild(retry);
    this.retryBtn = retry;
    if (atGate) setConn("offline");
    setBusy(false);
  };

  Run.prototype.dropRetry = function () {
    if (this.retryBtn) this.retryBtn.remove();
    this.retryBtn = null;
  };
})();
