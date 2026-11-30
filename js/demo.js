// MediPredict Lab chat. Each message gets its own run: the request travels to the remote PC,
// the backend's chosen reasoning mode is highlighted, the GPU lights up while it works,
// and the answer streams back. Stages advance only on backend events. Metrics the
// backend doesn't send are hidden.
(function () {
  "use strict";
  var cfg = window.DEMO_CONFIG || {};
  var thread = document.getElementById("thread");
  var form = document.getElementById("ask-form");
  var input = document.getElementById("question");
  var sendBtn = document.getElementById("send");
  var empty = document.getElementById("chat-empty");
  var clearBtn = document.getElementById("chat-clear");
  var conn = document.getElementById("conn");
  var tpl = document.getElementById("run-template");
  var motionQuery = window.matchMedia ? window.matchMedia("(prefers-reduced-motion: reduce)") : { matches: false };

  // Natural pace for each stage (ms), about five seconds in total.
  var STAGES = ["sent", "received", "route", "gpu", "return"];
  var MIN = { sent: 900, received: 600, route: 1400, gpu: 1300, "return": 900 };
  var LABEL = {
    sent: "Sending to remote PC",
    received: "Received by remote PC",
    queued: "Waiting for the GPU",
    route: "Choosing a reasoning mode",
    gpu: "Generating answer",
    "return": "Answer on its way back"
  };
  var MODE_NAME = { quick: "Quick answer", thinking: "Thinking", standard: "Standard" };

  var history = [];      // completed turns only
  var busy = false;
  var latestRun = null;

  setConn(cfg.endpoint ? "idle" : "offline");

  document.querySelectorAll("[data-example]").forEach(function (b) {
    b.addEventListener("click", function () { input.value = b.textContent; input.focus(); });
  });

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
    thread.innerHTML = "";
    empty.hidden = false;
    clearBtn.hidden = true;
    setBusy(false);
    input.focus();
  });

  function setConn(state) {
    conn.classList.toggle("on", state === "online");
    conn.textContent = state === "online" ? "Remote PC online"
      : state === "offline" ? "Remote PC offline" : "Remote PC";
  }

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

  function nearBottom() {
    return window.innerHeight + window.scrollY >= document.body.scrollHeight - 160;
  }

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
    this.svg = this.root.querySelector(".run-dwg");
    this.pulse = this.svg.querySelector(".d-pulse");
    this.net = this.svg.querySelector(".d-net");
    this.labelEl = this.root.querySelector("[data-label]");
    this.stepEl = this.root.querySelector("[data-step]");
    this.timeEl = this.root.querySelector("[data-time]");
    this.routeEl = this.root.querySelector("[data-route]");
    if (cfg.renders && cfg.renders.pc) {
      this.svg.querySelector(".d-pc-render").setAttribute("href", cfg.renders.pc);
      this.svg.classList.add("has-pc-render");
    }

    this.state = "running";
    this.ev = {};
    this.samples = [];        // {t, power, temp} in seconds from request start
    this.idle = [];           // samples before the request, model loaded
    this.shared = false;      // several requests on the GPU at once
    this.answer = "";
    this.t0 = performance.now();
    this.tween = null;
    setBusy(true);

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

  Run.prototype.cancel = function () {
    this.state = "cancelled";
    if (this.ctrl) this.ctrl.abort();
    cancelAnimationFrame(this.raf);
  };

  // ---- backend ---------------------------------------------------------------
  Run.prototype.request = function (attempt) {
    var self = this;
    if (!cfg.endpoint) {
      setTimeout(function () { if (self.alive(attempt)) self.fail("The remote PC isn't connected right now."); }, MIN.sent + 300);
      return;
    }
    var msgs = history.slice(-(cfg.historyLimit || 12)).concat([{ role: "user", content: this.text }]);
    var body = cfg.protocol === "ollama"
      ? { model: cfg.model, stream: true, messages: (cfg.system ? [{ role: "system", content: cfg.system }] : []).concat(msgs) }
      : { messages: msgs };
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
      if (self.alive(attempt)) self.fail(self.answer ? "The answer stopped early." : "Couldn't reach the remote PC.");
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

  // Ollama reports the model, the text and final timings, but not a reasoning mode.
  Run.prototype.fromOllama = function (m, attempt) {
    if (m.error) return this.onEvent({ type: "error" }, attempt);
    if (!this.ev.route && m.model) this.onEvent({ type: "route", model: m.model }, attempt);
    var t = m.message && m.message.content;
    if (t) this.onEvent({ type: "token", text: t }, attempt);
    if (m.done) {
      this.onEvent({ type: "done", tokens: m.eval_count || null, gen_s: m.eval_duration ? m.eval_duration / 1e9 : null }, attempt);
    }
  };

  Run.prototype.now = function () { return (performance.now() - this.t0) / 1000; };

  Run.prototype.onEvent = function (e, attempt) {
    if (!this.alive(attempt)) return;
    switch (e.type) {
      case "ack": this.ev.ack = true; setConn("online"); break;
      case "queued": this.ev.queued = true; break;
      case "route": this.ev.queued = false; this.ev.route = e; break;
      case "start": this.ev.queued = false; this.ev.start = true; break;
      case "token":
        this.ev.start = true;
        this.answer += e.text || "";
        var stick = nearBottom();
        this.botText.textContent = this.answer;
        if (stick) window.scrollTo(0, document.body.scrollHeight);
        break;
      case "idle":     // optional: readings from before the request, model loaded
        (e.samples || []).forEach(function (s) {
          this.idle.push({ t: s.t_s, power: s.power_w, temp: s.gpu_temp_c, pc: s.pc_power_w });
        }, this);
        break;
      case "telemetry":
        this.samples.push({ t: e.t_s != null ? e.t_s : this.now(), power: e.power_w, temp: e.gpu_temp_c, pc: e.pc_power_w });
        if (e.active_requests > 1) this.shared = true;
        break;
      case "done":
        this.ev.done = e;
        this.ev.ack = true;
        if (!this.ev.route) this.ev.route = { model: cfg.model };
        this.ev.start = true;
        this.tEnd = this.now();
        if (e.active_requests_max > 1) this.shared = true;
        history.push({ role: "user", content: this.text });
        history.push({ role: "assistant", content: this.answer });
        setBusy(false);
        break;
      case "error":
        this.fail("The remote PC reported a problem.");
        break;
    }
  };

  // ---- animation -------------------------------------------------------------
  Run.prototype.gateOpen = function (next) {
    switch (STAGES[next]) {
      case "received": return !!this.ev.ack;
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
    if (name === "received") this.setLabel(this.ev.queued ? LABEL.queued : LABEL.received);
    if (inStage >= MIN[name]) {
      if (this.stage === STAGES.length - 1) return this.finish();
      if (this.gateOpen(this.stage + 1)) this.enter(this.stage + 1);
    }
    var parts = [];
    var last = this.samples[this.samples.length - 1];
    var tip = [];
    if (name === "gpu" && last) {
      if (last.temp != null) { parts.push(Math.round(last.temp) + " °C"); tip.push("GPU temperature " + Math.round(last.temp) + " °C"); }
      if (last.power != null) { parts.push(Math.round(last.power) + " W"); tip.push("GPU power " + Math.round(last.power) + " W"); }
      if (last.pc != null) { parts.push("PC " + Math.round(last.pc) + " W"); tip.push("Whole-PC power " + Math.round(last.pc) + " W"); }
      if (this.shared) { parts.push("whole GPU"); tip.push("Shared with other visitors"); }
    }
    var total = (now - this.t0) / 1000;
    if (total > 3 && name !== "return") parts.push(total.toFixed(1) + " s");
    this.timeEl.textContent = parts.join(" · ");
    this.timeEl.title = tip.join(", ");
    this.root.classList.toggle("thinking", name === "gpu" && inStage > 2500);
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
      this.moveAlong(this.net, 0, 1, MIN.sent);
    } else if (name === "received") {
      r.setAttribute("data-port", "on");
    } else if (name === "route") {
      this.showRoute(this.ev.route);
    } else if (name === "gpu") {
      r.setAttribute("data-gpu", "on");
      this.pulse.style.opacity = 0;
      this.setLabel(LABEL.gpu);
    } else if (name === "return") {
      r.setAttribute("data-gpu", "");
      this.setLabel(LABEL["return"]);
      this.moveAlong(this.net, 1, 0, MIN["return"]);
    }
  };

  Run.prototype.showRoute = function (route) {
    var opts = route.options || [];
    var forked = opts.length > 1;
    var hasMode = !!route.mode;
    this.root.classList.toggle("forked", forked);
    var key = forked ? (opts.indexOf(route.mode) === 0 ? "up" : "down") : "main";
    var path = this.svg.querySelector(".d-route-" + key);
    path.classList.add("chosen");
    this.svg.querySelector(".d-model-" + key).classList.add("chosen");
    var mainText = this.svg.querySelector(".d-mtext-main");
    mainText.textContent = (hasMode ? (MODE_NAME[route.mode] || route.mode) : (route.model || "")).toUpperCase().slice(0, 14);
    this.root.setAttribute("data-route-on", "true");
    this.moveAlong(path, 0, 1, 700);

    var modeName = hasMode ? (MODE_NAME[route.mode] || route.mode) : null;
    this.setLabel(modeName ? "Mode: " + modeName : "Model selected");
    this.routeEl.hidden = false;
    this.routeEl.innerHTML = "";
    this.routeEl.appendChild(el("b", null, route.model || cfg.model || ""));
    if (route.reason) this.routeEl.appendChild(el("span", null, route.reason));
  };

  Run.prototype.moveAlong = function (path, a, b, ms) {
    var len = path.getTotalLength();
    this.pulse.style.opacity = 1;
    if (motionQuery.matches) {
      var p = path.getPointAtLength(len * b);
      this.pulse.setAttribute("cx", p.x); this.pulse.setAttribute("cy", p.y);
      this.tween = null;
      return;
    }
    this.tween = { path: path, len: len, a: a, b: b, t0: performance.now(), ms: ms * 0.85 };
  };

  Run.prototype.stepTween = function (now) {
    var t = this.tween;
    var k = Math.min(1, (now - t.t0) / t.ms);
    var e = k < .5 ? 2 * k * k : 1 - Math.pow(-2 * k + 2, 2) / 2;
    var p = t.path.getPointAtLength(t.len * (t.a + (t.b - t.a) * e));
    this.pulse.setAttribute("cx", p.x); this.pulse.setAttribute("cy", p.y);
    if (k >= 1) {
      this.tween = null;
      var name = STAGES[this.stage];
      if (name === "sent" || name === "received") this.pulse.style.opacity = .55;
      if (name === "return") this.pulse.style.opacity = 0;
    }
  };

  // ---- endings ---------------------------------------------------------------
  Run.prototype.finish = function () {
    this.state = "done";
    cancelAnimationFrame(this.raf);
    this.root.remove();
    this.root = null;

    var d = this.ev.done || {};
    var route = this.ev.route || {};
    var modeName = route.mode ? (MODE_NAME[route.mode] || route.mode) : null;
    var elapsed = d.elapsed_s != null ? d.elapsed_s : (this.tEnd || this.now());

    var after = el("div", "after");
    var det = el("details", "run-details");
    var sum = el("summary", null, "View run details");
    sum.appendChild(el("span", "meta", [route.model || cfg.model, modeName, elapsed.toFixed(1) + " s"].filter(Boolean).join(" · ")));
    det.appendChild(sum);

    var body = el("div", "run-body");
    if (this.samples.length >= 2) body.appendChild(this.graph());
    var dl = el("dl");
    function row(k, v) { var w = el("div"); w.appendChild(el("dt", null, k)); w.appendChild(el("dd", null, v)); dl.appendChild(w); }
    row("Model", route.model || cfg.model);
    if (modeName) row("Reasoning mode", modeName);
    if (route.reason) row("Why this mode", route.reason);
    row("Response time", elapsed.toFixed(1) + " s");
    if (d.tokens) row("Tokens", d.tokens + (d.gen_s ? " · " + Math.round(d.tokens / d.gen_s) + " per second" : ""));
    var temps = this.samples.map(function (s) { return s.temp; }).filter(function (v) { return v != null; });
    var powers = this.samples.map(function (s) { return s.power; }).filter(function (v) { return v != null; });
    var scope = this.shared ? " · whole GPU, shared with other visitors" : "";
    if (temps.length) row("GPU temperature (°C)", "peak " + Math.round(Math.max.apply(null, temps)) + scope);
    if (powers.length) row("GPU power (W)", "average " + Math.round(powers.reduce(function (a, b) { return a + b; }, 0) / powers.length) + scope);
    var pcs = this.samples.map(function (s) { return s.pc; }).filter(function (v) { return v != null; });
    if (pcs.length) row("Whole-PC power (W)", "average " + Math.round(pcs.reduce(function (a, b) { return a + b; }, 0) / pcs.length) + (this.shared ? " · shared with other visitors" : ""));
    body.appendChild(dl);
    var note = el("p", "run-note");
    note.appendChild(document.createTextNode("Per-question GPU energy (Wh) and accuracy come from our benchmark runs. "));
    var link = el("a", null, "See experiments");
    link.href = cfg.experimentUrl || "demo.html#experiments";
    note.appendChild(link);
    body.appendChild(note);
    det.appendChild(body);
    after.appendChild(det);
    this.botLi.appendChild(after);
  };

  // GPU power and temperature over the run, with idle and request-start markers.
  Run.prototype.graph = function () {
    var ns = "http://www.w3.org/2000/svg";
    var W = 520, H = 210, L = 44, R = 44, T = 18, B = 34;
    var all = this.idle.concat(this.samples);
    var tMin = Math.min(0, all[0].t), tMax = Math.max(this.tEnd || 0, all[all.length - 1].t);
    var pw = all.map(function (s) { return s.power; }).concat(all.map(function (s) { return s.pc; })).filter(function (v) { return v != null; });
    var hasPc = all.some(function (s) { return s.pc != null; });
    if (hasPc) { H += 16; B += 16; }   // room for a second key line
    var tp = all.map(function (s) { return s.temp; }).filter(function (v) { return v != null; });
    var pMax = Math.max(50, Math.ceil(Math.max.apply(null, pw.length ? pw : [0]) / 50) * 50);
    var tLo = tp.length ? Math.floor(Math.min.apply(null, tp) / 10) * 10 : 0;
    var tHi = tp.length ? Math.ceil(Math.max.apply(null, tp) / 10) * 10 + (Math.max.apply(null, tp) % 10 === 0 ? 10 : 0) : 100;
    function x(t) { return L + (t - tMin) / ((tMax - tMin) || 1) * (W - L - R); }
    function yP(v) { return T + (1 - v / pMax) * (H - T - B); }
    function yT(v) { return T + (1 - (v - tLo) / ((tHi - tLo) || 1)) * (H - T - B); }
    function node(tag, attrs, text) {
      var n = document.createElementNS(ns, tag);
      for (var k in attrs) n.setAttribute(k, attrs[k]);
      if (text != null) n.textContent = text;
      return n;
    }
    var svg = node("svg", { viewBox: "0 0 " + W + " " + H, class: "run-graph", role: "img",
      "aria-label": "GPU power" + (hasPc ? ", whole-PC power" : "") + " and GPU temperature during this run, on the remote PC" });
    if (this.idle.length) {
      svg.appendChild(node("rect", { x: x(tMin), y: T, width: x(0) - x(tMin), height: H - T - B, class: "g-idle" }));
      svg.appendChild(node("text", { x: x(tMin) + 4, y: T + 12, class: "g-note" }, "Idle, model loaded"));
    }
    [0, pMax / 2, pMax].forEach(function (v) {
      svg.appendChild(node("line", { x1: L, x2: W - R, y1: yP(v), y2: yP(v), class: "g-grid" }));
      svg.appendChild(node("text", { x: L - 6, y: yP(v) + 4, class: "g-axis", "text-anchor": "end" }, String(v)));
    });
    if (tp.length) [tLo, tHi].forEach(function (v) {
      svg.appendChild(node("text", { x: W - R + 6, y: yT(v) + 4, class: "g-axis g-temp-t" }, String(v)));
    });
    svg.appendChild(node("line", { x1: x(0), x2: x(0), y1: T - 6, y2: H - B, class: "g-start" }));
    svg.appendChild(node("text", { x: x(0) + 4, y: H - B - 6, class: "g-note" }, "Request began"));
    function line(key, y, cls, tip) {
      var pts = all.filter(function (s) { return s[key] != null; }).map(function (s) { return x(s.t).toFixed(1) + "," + y(s[key]).toFixed(1); });
      if (pts.length > 1) {
        var pl = node("polyline", { points: pts.join(" "), class: cls });
        pl.appendChild(node("title", {}, tip));
        svg.appendChild(pl);
      }
    }
    if (hasPc) line("pc", yP, "g-pc", "Whole-PC power (W)");
    line("power", yP, "g-power", "GPU power (W)");
    if (tp.length) line("temp", yT, "g-temp", "GPU temperature (°C)");
    var secs = Math.ceil(tMax);
    for (var s = Math.ceil(tMin); s <= secs; s += Math.max(1, Math.ceil((secs - tMin) / 6))) {
      svg.appendChild(node("text", { x: x(s), y: H - B + 16, class: "g-axis", "text-anchor": "middle" }, s + " s"));
    }
    svg.appendChild(node("text", { x: L, y: H - (hasPc ? 18 : 2), class: "g-key g-key-power" }, "— GPU power (W)" + (hasPc ? "   ·· Whole-PC power (W)" : "") + ", left axis"));
    if (tp.length) svg.appendChild(node("text", hasPc ? { x: L, y: H - 2, class: "g-key g-key-temp" } : { x: W - R, y: H - 2, class: "g-key g-key-temp", "text-anchor": "end" }, "--- GPU temperature (°C), right axis"));
    return svg;
  };

  Run.prototype.fail = function (message) {
    var self = this;
    this.state = "failed";
    if (this.ctrl) this.ctrl.abort();
    cancelAnimationFrame(this.raf);
    this.root.classList.add("failed");
    this.root.setAttribute("data-gpu", "");
    this.pulse.style.opacity = 0;
    this.labelEl.textContent = message;
    this.timeEl.remove();
    var retry = el("button", "btn-quiet", "Retry");
    retry.type = "button";
    retry.addEventListener("click", function () { self.start(); });
    this.root.querySelector(".run-status").appendChild(retry);
    this.retryBtn = retry;
    setConn("offline");
    setBusy(false);
  };

  Run.prototype.dropRetry = function () {
    if (this.retryBtn) this.retryBtn.remove();
    this.retryBtn = null;
  };
})();
