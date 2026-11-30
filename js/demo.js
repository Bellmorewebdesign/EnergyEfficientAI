// Model demo: one input, answer first, then the run's GPU readings on request.
(function () {
  var cfg = window.DEMO_CONFIG || {};
  var form = document.getElementById("ask-form");
  var input = document.getElementById("question");
  var conn = document.getElementById("conn");
  var answer = document.getElementById("answer");
  var qEcho = document.getElementById("q-echo");
  var aText = document.getElementById("a-text");
  var aNotice = document.getElementById("a-notice");
  var usage = document.getElementById("usage");
  var srcBadge = document.getElementById("usage-source");
  var recorded = null;

  conn.textContent = cfg.endpoint ? "Live on our RTX 3080" : "Model offline";
  if (cfg.endpoint) conn.classList.add("on");

  if (cfg.recordedRun) {
    fetch(cfg.recordedRun, { cache: "no-store" })
      .then(function (r) { return r.ok ? r.json() : null; })
      .then(function (j) { if (j && j.answer && j.telemetry) recorded = j; })
      .catch(function () {});
  }

  document.querySelectorAll("[data-example]").forEach(function (b) {
    b.addEventListener("click", function () { input.value = b.textContent; input.focus(); });
  });

  function fmt(v, digits, unit) {
    if (v === null || v === undefined || isNaN(v)) return "—";
    return Number(v).toFixed(digits) + '<span class="u">' + unit + "</span>";
  }

  function show(question, data, source) {
    answer.hidden = false;
    qEcho.textContent = question;
    aText.textContent = data.answer;
    aNotice.hidden = !data.notice;
    aNotice.textContent = data.notice || "";

    var t = data.telemetry;
    usage.hidden = !t;
    usage.open = false;
    if (!t) return;
    document.getElementById("r-temp").innerHTML = fmt(t.gpu_temp_c, 0, "°C");
    document.getElementById("r-util").innerHTML = fmt(t.gpu_util_pct, 0, "%");
    document.getElementById("r-power").innerHTML = fmt(t.power_w, 0, "W");
    document.getElementById("r-energy").innerHTML = fmt(t.energy_wh, 3, "Wh");
    srcBadge.className = "source-badge " + source;
    if (source === "live") {
      srcBadge.textContent = "Live reading · this request";
    } else {
      var when = t.measured_at ? new Date(t.measured_at).toLocaleDateString(undefined, { year: "numeric", month: "short", day: "numeric" }) : "";
      srcBadge.textContent = "Recorded example" + (when ? " · " + when : "") + " · not your question";
    }
  }

  function offline(question) {
    if (recorded) {
      show(recorded.question || question, recorded, "recorded");
      aNotice.hidden = false;
      aNotice.textContent = "Our model is offline right now, so this is a recorded answer to a different question. " + (recorded.notice || "");
    } else {
      show(question, { answer: "Our model isn't connected yet. When the RTX 3080 is online, its answer will appear here, followed by what the run used." }, "recorded");
    }
  }

  form.addEventListener("submit", function (e) {
    e.preventDefault();
    var q = input.value.trim();
    if (!q) return;
    if (!cfg.endpoint) return offline(q);

    var btn = form.querySelector("button");
    btn.disabled = true;
    answer.hidden = false;
    qEcho.textContent = q;
    aText.textContent = "Thinking…";
    usage.hidden = true;
    aNotice.hidden = true;

    var ctrl = "AbortController" in window ? new AbortController() : null;
    var timer = ctrl && setTimeout(function () { ctrl.abort(); }, cfg.timeoutMs || 60000);
    fetch(cfg.endpoint, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question: q }),
      signal: ctrl ? ctrl.signal : undefined
    })
      .then(function (r) { if (!r.ok) throw new Error(r.status); return r.json(); })
      .then(function (data) { show(q, data, "live"); })
      .catch(function () { offline(q); })
      .then(function () { btn.disabled = false; if (timer) clearTimeout(timer); });
  });
})();
