// MediPredict-AI chat: every message gets its own run, which animates the trip to our
// RTX 3080 PC and back. A stage only advances when the backend confirms it; anything the
// backend can't confirm is labeled as an illustration.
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

  // Natural pace for each stage (ms). Total is about five seconds.
  var STAGES = ["sent", "received", "route", "gpu", "return"];
  var MIN = { sent: 900, received: 600, route: 1400, gpu: 1300, "return": 900 };
  var LABEL = {
    sent: "Sending your question",
    received: "Received by our PC",
    queued: "Waiting for the GPU",
    route: "Choosing a route",
    gpu: "GPU writing the answer",
    "return": "Answer on its way back"
  };
  var MODE_NAME = { standard: "Standard", quick: "Quick answer", thinking: "Thinking" };

  var history = [];      // completed turns only: {role, content}
  var busy = false;
  var latestRun = null;
  var runCount = 0;

  setConn(cfg.endpoint ? "idle" : "offline");

  document.querySelectorAll("[data-example]").forEach(function (b) {
    b.addEventListener("click", function () { input.value = b.textContent; input.focus(); });
  });

  form.addEventListener("submit", function (e) {
    e.preventDefault();
    var text = input.value.trim();
    if (!text || busy) return;
    input.value = "";
    startConversationTurn(text);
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
    conn.textContent = state === "online" ? "Our RTX 3080 is online"
      : state === "offline" ? "Our PC is offline" : "Our RTX 3080 PC";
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

  function startConversationTurn(text) {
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
    this.id = ++runCount;
    this.text = text;
    this.userLi = userLi;
    this.botLi = botLi;
    this.botText = botText;
    this.attempt = 0;
  }

  Run.prototype.start = function () {
    var self = this;
    this.attempt += 1;
    var attempt = this.attempt;
    if (this.root) this.root.remove();
    if (this.details) { this.details.remove(); this.details = null; }
    this.botText.textContent = "";
    var after = this.botLi.querySelector(".after");
    if (after) after.remove();

    this.root = tpl.content.firstElementChild.cloneNode(true);
    this.userLi.appendChild(this.root);
    this.svg = this.root.querySelector(".run-dwg");
    this.pulse = this.svg.querySelector(".d-pulse");
    this.net = this.svg.querySelector(".d-net");
    this.labelEl = this.root.querySelector("[data-label]");
    this.stepEl = this.root.querySelector("[data-step]");
    this.timeEl = this.root.querySelector("[data-time]");
    this.routeEl = this.root.querySelector("[data-route]");
    this.tagEl = this.root.querySelector("[data-tag]");
    this.applyRenders();

    this.state = "running";
    this.ev = {};            // confirmed backend events
    this.confirmed = [];     // names, in order, for run details
    this.telemetry = null;
    this.answer = "";
    this.t0 = performance.now();
    this.stage = -1;
    this.tween = null;
    this.coolingTag = cfg.coolingInstalled ? "" : "Proposed cooling design";
    this.tagEl.textContent = "Illustration" + (this.coolingTag ? " · " + this.coolingTag : "");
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

  Run.prototype.alive = function (attempt) {
    return attempt === this.attempt && this.state === "running";
  };

  Run.prototype.cancel = function () {
    this.state = "cancelled";
    if (this.ctrl) this.ctrl.abort();
    cancelAnimationFrame(this.raf);
  };

  Run.prototype.applyRenders = function () {
    var r = cfg.renders || {};
    if (r.pc) { this.svg.querySelector(".d-pc-render").setAttribute("href", r.pc); this.svg.classList.add("has-pc-render"); }
    if (r.radiator) { this.svg.querySelector(".d-rad-render").setAttribute("href", r.radiator); this.svg.classList.add("has-rad-render"); }
  };

  Run.prototype.confirm = function (name) {
    if (this.confirmed.indexOf(name) === -1) this.confirmed.push(name);
  };

  // ---- backend ---------------------------------------------------------------
  Run.prototype.request = function (attempt) {
    var self = this;
    if (!cfg.endpoint) {
      setTimeout(function () {
        if (self.alive(attempt)) self.fail("Our PC isn't connected right now.");
      }, MIN.sent + 300);
      return;
    }
    var msgs = history.slice(-(cfg.historyLimit || 12)).concat([{ role: "user", content: this.text }]);
    var body = cfg.protocol === "ollama"
      ? { model: cfg.model, stream: true, messages: (cfg.system ? [{ role: "system", content: cfg.system }] : []).concat(msgs) }
      : { messages: msgs };

    this.ctrl = new AbortController();
    var connectTimer = setTimeout(function () { self.ctrl.abort(); }, cfg.connectTimeoutMs || 20000);

    fetch(cfg.endpoint, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
      signal: this.ctrl.signal
    }).then(function (res) {
      clearTimeout(connectTimer);
      if (!self.alive(attempt)) return;
      if (!res.ok || !res.body) throw new Error("HTTP " + res.status);
      if (cfg.protocol === "ollama") self.onEvent({ type: "ack" }, attempt);
      return self.readStream(res.body, attempt);
    }).catch(function (err) {
      clearTimeout(connectTimer);
      if (!self.alive(attempt)) return;
      self.fail(self.answer ? "The answer stopped early." : "Couldn't reach our PC.");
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

  // Map Ollama's /api/chat stream onto our events. Only what Ollama reports is confirmed.
  Run.prototype.fromOllama = function (m, attempt) {
    if (m.error) return this.onEvent({ type: "error", message: m.error }, attempt);
    if (!this.ev.route && m.model) {
      this.onEvent({ type: "route", model: m.model, mode: "standard", options: ["standard"], reason: null, reasonFromPage: true, confirmAs: "model name" }, attempt);
    }
    var t = m.message && m.message.content;
    if (t) {
      if (!this.ev.start) this.onEvent({ type: "start" }, attempt);
      this.onEvent({ type: "token", text: t }, attempt);
    }
    if (m.done) {
      var tokens = m.eval_count || null;
      var gen = m.eval_duration ? m.eval_duration / 1e9 : null;
      this.onEvent({ type: "done", tokens: tokens, gen_s: gen, elapsed_s: m.total_duration ? m.total_duration / 1e9 : null }, attempt);
    }
  };

  Run.prototype.onEvent = function (e, attempt) {
    if (!this.alive(attempt)) return;
    switch (e.type) {
      case "ack": this.ev.ack = true; this.confirm("received"); setConn("online"); break;
      case "queued": this.ev.queued = e.position || true; this.confirm("queued"); break;
      case "route": this.ev.queued = false; this.ev.route = e; this.confirm(e.confirmAs || "route chosen"); break;
      case "start": this.ev.queued = false; this.ev.start = true; this.confirm("generation started"); break;
      case "token":
        if (!this.ev.start) { this.ev.start = true; this.confirm("generation started"); }
        this.answer += e.text || "";
        var stick = nearBottom();
        this.botText.textContent = this.answer;
        if (stick) window.scrollTo(0, document.body.scrollHeight);
        break;
      case "telemetry":
        this.telemetry = this.telemetry || { samples: 0, peak: null };
        this.telemetry.temp = e.gpu_temp_c; this.telemetry.power = e.power_w; this.telemetry.util = e.util_pct;
        if (e.gpu_temp_c != null) this.telemetry.peak = Math.max(this.telemetry.peak || 0, e.gpu_temp_c);
        this.telemetry.samples++;
        this.confirm("GPU readings");
        this.tagEl.textContent = this.coolingTag || "Live GPU readings";
        break;
      case "done":
        this.ev.done = e; this.confirm("answer finished");
        if (!this.ev.ack) { this.ev.ack = true; }
        if (!this.ev.route) { this.ev.route = { model: cfg.model, mode: "standard", options: ["standard"], reasonFromPage: true }; }
        this.ev.start = true;
        history.push({ role: "user", content: this.text });
        history.push({ role: "assistant", content: this.answer });
        setBusy(false);
        break;
      case "error":
        this.fail(e.message ? "Our PC reported a problem." : "Couldn't reach our PC.");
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

    if (name === "received") {
      this.setLabel(this.ev.queued ? LABEL.queued : LABEL.received);
      this.root.setAttribute("data-gpu", this.ev.queued ? "waiting" : "");
    }

    if (inStage >= MIN[name]) {
      if (this.stage === STAGES.length - 1) return this.finish();
      if (this.gateOpen(this.stage + 1)) this.enter(this.stage + 1);
    }

    // Elapsed time and live readings. Long runs keep subtle motion at the GPU.
    var total = (now - this.t0) / 1000;
    var parts = [];
    if (name === "gpu" && this.telemetry) {
      if (this.telemetry.temp != null) parts.push(Math.round(this.telemetry.temp) + " °C");
      if (this.telemetry.power != null) parts.push(Math.round(this.telemetry.power) + " W");
    }
    if (total > 3 && name !== "return") parts.push(total.toFixed(1) + " s");
    this.timeEl.textContent = parts.join(" · ");
    this.root.classList.toggle("thinking", name === "gpu" && inStage > 2500);
  };

  Run.prototype.setLabel = function (t) {
    if (this.labelEl.textContent !== t) this.labelEl.textContent = t;
  };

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
      this.setLabel(this.ev.queued ? LABEL.queued : LABEL.received);
    } else if (name === "route") {
      this.showRoute(this.ev.route);
    } else if (name === "gpu") {
      r.setAttribute("data-gpu", "on");
      this.pulse.style.opacity = 0;
      this.setLabel(LABEL.gpu);
    } else if (name === "return") {
      r.setAttribute("data-gpu", "");
      r.setAttribute("data-port", "on");
      this.setLabel(LABEL["return"]);
      this.moveAlong(this.net, 1, 0, MIN["return"]);
    }
  };

  Run.prototype.showRoute = function (route) {
    var opts = (route.options && route.options.length) ? route.options : [route.mode || "standard"];
    var forked = opts.length > 1;
    this.root.classList.toggle("forked", forked);
    var key = "main";
    if (forked) key = opts.indexOf(route.mode) === 0 ? "up" : "down";
    var path = this.svg.querySelector(".d-route-" + key);
    path.classList.add("chosen");
    this.svg.querySelector(".d-model-" + key).classList.add("chosen");
    this.root.setAttribute("data-route-on", "true");
    this.moveAlong(path, 0, 1, 700);

    var mode = MODE_NAME[route.mode] || route.mode || "Standard";
    var reason = route.reason || (opts.length <= 1 ? "Only route set up so far." : "");
    this.setLabel("Route: " + mode);
    this.routeEl.hidden = false;
    this.routeEl.innerHTML = "";
    this.routeEl.appendChild(el("b", null, route.model || cfg.model || "model"));
    this.routeEl.appendChild(el("span", null, reason));
  };

  // Move the pulse along a path from fraction a to b.
  Run.prototype.moveAlong = function (path, a, b, ms) {
    var len = path.getTotalLength();
    if (motionQuery.matches) {
      var p = path.getPointAtLength(len * b);
      this.pulse.setAttribute("cx", p.x); this.pulse.setAttribute("cy", p.y);
      this.pulse.style.opacity = 1;
      this.tween = null;
      return;
    }
    this.tween = { path: path, len: len, a: a, b: b, t0: performance.now(), ms: ms * 0.85 };
    this.pulse.style.opacity = 1;
  };

  Run.prototype.stepTween = function (now) {
    var t = this.tween;
    var k = Math.min(1, (now - t.t0) / t.ms);
    var e = k < .5 ? 2 * k * k : 1 - Math.pow(-2 * k + 2, 2) / 2;
    var p = t.path.getPointAtLength(t.len * (t.a + (t.b - t.a) * e));
    this.pulse.setAttribute("cx", p.x); this.pulse.setAttribute("cy", p.y);
    if (k >= 1) {
      this.tween = null;
      // waiting at the port for the backend: blink gently
      if (STAGES[this.stage] === "sent" || STAGES[this.stage] === "received") this.pulse.style.opacity = .55;
      if (STAGES[this.stage] === "return") this.pulse.style.opacity = 0;
    }
  };

  // ---- endings ---------------------------------------------------------------
  Run.prototype.finish = function () {
    this.state = "done";
    cancelAnimationFrame(this.raf);
    var d = this.ev.done || {};
    var route = this.ev.route || {};
    var clientS = (performance.now() - this.t0) / 1000;
    var mode = MODE_NAME[route.mode] || route.mode || "Standard";
    var opts = route.options || ["standard"];
    var elapsed = d.elapsed_s != null ? d.elapsed_s : clientS;

    var det = el("details", "run-details");
    var sum = el("summary", null, "View run details");
    sum.appendChild(el("span", "meta", (route.model || cfg.model) + " · " + mode + " · " + elapsed.toFixed(1) + " s"));
    det.appendChild(sum);
    var dl = el("dl");
    function row(k, v) { var w = el("div"); w.appendChild(el("dt", null, k)); w.appendChild(el("dd", null, v)); dl.appendChild(w); }
    row("Model", route.model || cfg.model);
    row("Mode", mode + (opts.length <= 1 ? " (the only route set up so far)" : ""));
    var reason = route.reason || (opts.length <= 1 ? "Only one route is set up, so every question uses it." : "Not reported.");
    row("Why", reason + (route.reasonFromPage ? " (explained by this page; our PC didn't send a reason)" : ""));
    var time = elapsed.toFixed(1) + " s total";
    if (d.tokens) time += " · " + d.tokens + " tokens";
    if (d.tokens && d.gen_s) time += " · " + (d.tokens / d.gen_s).toFixed(0) + " tokens/s";
    row("Time", time);
    if (this.telemetry) {
      var g = [];
      if (d.gpu_temp_peak_c != null || this.telemetry.peak != null) g.push("peak " + Math.round(d.gpu_temp_peak_c != null ? d.gpu_temp_peak_c : this.telemetry.peak) + " °C");
      if (d.power_avg_w != null) g.push("avg " + Math.round(d.power_avg_w) + " W");
      if (d.energy_wh != null) g.push(d.energy_wh.toFixed(3) + " Wh" + (d.energy_method ? " (" + d.energy_method + ")" : ""));
      row("GPU", g.join(" · ") || "Readings received");
    } else {
      row("GPU", "Our PC didn't send GPU readings for this run.");
    }
    row("Confirmed", this.confirmed.length ? "Our PC reported: " + this.confirmed.join(", ") + "." : "Nothing confirmed.");
    var illus = ["the cooling loop (proposed design" + (cfg.coolingInstalled ? "" : ", not installed yet") + ")"];
    if (!this.telemetry) illus.unshift("GPU heat");
    if (this.confirmed.indexOf("queued") === -1 && cfg.protocol === "ollama") illus.unshift("queue status");
    row("Illustrated", illus.join(", ") + ".");
    det.appendChild(dl);

    this.root.remove();
    this.root = null;
    this.details = det;
    this.userLi.appendChild(det);

    var after = el("div", "after");
    var a = el("a", null, "See our experiment →");
    a.href = cfg.experimentUrl || "experiment.html";
    after.appendChild(a);
    this.botLi.appendChild(after);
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

  // A newer message changes the history, so an older failed run can't be retried.
  Run.prototype.dropRetry = function () {
    if (this.retryBtn) this.retryBtn.remove();
    this.retryBtn = null;
  };
})();
