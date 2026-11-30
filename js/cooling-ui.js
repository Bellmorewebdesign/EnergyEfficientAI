// Data Center Cooling: part tabs, explanation panel and the no-3D fallback.
// Works without WebGL; the 3D scene (cooling3d.js) plugs into window.CoolingUI.
(function () {
  var cfg = window.COOLING_CONFIG;
  if (!cfg) return;
  var tabs = document.getElementById("part-tabs");
  var body = document.getElementById("part-body");
  var listeners = [];
  var current = null;

  function esc(s) { return String(s).replace(/[&<>"]/g, function (c) { return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]; }); }

  cfg.parts.forEach(function (part) {
    var t = document.createElement("button");
    t.type = "button";
    t.setAttribute("role", "tab");
    t.dataset.part = part.id;
    t.textContent = part.name;
    t.addEventListener("click", function () { select(part.id); });
    tabs.appendChild(t);
  });

  function select(id) {
    var part = cfg.parts.filter(function (p) { return p.id === id; })[0];
    if (!part) return;
    current = id;
    document.querySelectorAll("[data-part]").forEach(function (el) {
      var on = el.dataset.part === id;
      if (el.getAttribute("role") === "tab") el.setAttribute("aria-selected", on ? "true" : "false");
      else el.setAttribute("aria-pressed", on ? "true" : "false");
    });
    var specs = (part.specs || []).map(function (s) { return "<div><dt>" + esc(s[0]) + "</dt><dd>" + esc(s[1]) + "</dd></div>"; }).join("");
    body.innerHTML = '<span class="side-tag ' + part.side + '">' + esc(part.sideLabel) + "</span>" +
      "<h2>" + esc(part.name) + "</h2><p>" + esc(part.text) + "</p>" + (specs ? "<dl>" + specs + "</dl>" : "");
    listeners.forEach(function (fn) { fn(id); });
  }

  window.CoolingUI = {
    select: select,
    current: function () { return current; },
    onSelect: function (fn) { listeners.push(fn); if (current) fn(current); },
    ready: false
  };
  select(cfg.defaultPart || cfg.parts[0].id);

  // If the 3D scene hasn't started after a few seconds (no WebGL, old browser),
  // show the line drawing instead so the page still explains the loop.
  setTimeout(function () {
    if (window.CoolingUI.ready) return;
    var fb = document.getElementById("scene-fallback");
    if (fb) fb.hidden = false;
    var hint = document.getElementById("scene-hint");
    if (hint) hint.textContent = "Line drawing";
    var pause = document.getElementById("flow-toggle");
    if (pause) pause.hidden = true;
  }, 4000);
})();
