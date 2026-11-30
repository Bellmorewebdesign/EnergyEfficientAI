// Cooling page: still image with tappable parts, plus an on-demand 3D viewer.
(function () {
  var cfg = window.COOLING_CONFIG;
  if (!cfg) return;

  var MODEL_VIEWER_SRC = "https://cdn.jsdelivr.net/npm/@google/model-viewer@3.5.0/dist/model-viewer.min.js";
  var stage = document.getElementById("stage");
  var still = document.getElementById("stage-still");
  var stillSpots = document.getElementById("still-hotspots");
  var tabs = document.getElementById("part-tabs");
  var body = document.getElementById("part-body");
  var hint = document.getElementById("stage-hint");
  var loadBtn = document.getElementById("load-3d");
  var current = null;
  var viewer = null;

  function esc(s) { return String(s).replace(/[&<>"]/g, function (c) { return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]; }); }

  function spotButton(part, i) {
    var b = document.createElement("button");
    b.type = "button";
    b.className = "hotspot" + (part.id === "radiator" ? " is-radiator" : "");
    b.dataset.part = part.id;
    b.setAttribute("aria-pressed", "false");
    b.setAttribute("aria-label", part.name);
    b.innerHTML = '<span class="dot">' + (i + 1) + '</span><span class="name">' + esc(part.name) + "</span>";
    b.addEventListener("click", function () { select(part.id); });
    return b;
  }

  // Tabs + still hotspots
  cfg.parts.forEach(function (part, i) {
    var t = document.createElement("button");
    t.type = "button";
    t.setAttribute("role", "tab");
    t.dataset.part = part.id;
    t.textContent = part.name;
    t.addEventListener("click", function () { select(part.id); });
    tabs.appendChild(t);

    var s = spotButton(part, i);
    s.style.left = part.still.x + "%";
    s.style.top = part.still.y + "%";
    stillSpots.appendChild(s);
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
    body.innerHTML =
      '<span class="side-tag ' + part.side + '">' + esc(part.sideLabel) + "</span>" +
      "<h2>" + esc(part.name) + "</h2>" +
      "<p>" + esc(part.text) + "</p>" +
      (specs ? "<dl>" + specs + "</dl>" : "");
  }

  select(cfg.defaultPart || cfg.parts[0].id);

  // Swap the schematic for the poster render once it exists.
  if (cfg.poster) {
    var img = new Image();
    img.onload = function () {
      img.alt = "Render of the complete cooling assembly";
      still.innerHTML = "";
      still.appendChild(img);
      hint.textContent = cfg.model ? "Still render" : "Still render · 3D model coming soon";
    };
    img.src = cfg.poster;
  }

  // 3D viewer, loaded only when asked for.
  if (cfg.model) {
    loadBtn.hidden = false;
    hint.textContent = cfg.poster ? "Still render" : "Schematic";
    loadBtn.addEventListener("click", function () {
      if (viewer) return toggleStill();
      loadBtn.disabled = true;
      loadBtn.textContent = "Loading 3D…";
      var script = document.createElement("script");
      script.type = "module";
      script.src = MODEL_VIEWER_SRC;
      script.onerror = function () { loadBtn.textContent = "3D unavailable"; };
      document.head.appendChild(script);
      customElements.whenDefined("model-viewer").then(buildViewer);
    });
  }

  function buildViewer() {
    viewer = document.createElement("model-viewer");
    viewer.setAttribute("src", cfg.model);
    if (cfg.poster) viewer.setAttribute("poster", cfg.poster);
    viewer.setAttribute("alt", "3D model of the cooling loop. Drag to rotate, pinch or scroll to zoom.");
    viewer.setAttribute("camera-controls", "");
    viewer.setAttribute("touch-action", "pan-y");
    viewer.setAttribute("camera-orbit", cfg.camera);
    viewer.setAttribute("interaction-prompt", "auto");
    viewer.setAttribute("shadow-intensity", "0.6");
    viewer.setAttribute("exposure", "1");
    cfg.parts.forEach(function (part, i) {
      var b = spotButton(part, i);
      b.setAttribute("slot", "hotspot-" + part.id);
      b.setAttribute("data-position", part.model.position);
      b.setAttribute("data-normal", part.model.normal);
      viewer.appendChild(b);
    });
    viewer.addEventListener("load", function () {
      still.hidden = true;
      stillSpots.hidden = true;
      hint.textContent = "Drag to rotate · pinch to zoom";
      loadBtn.disabled = false;
      loadBtn.textContent = "Show still image";
      if (current) select(current);
    });
    viewer.addEventListener("error", function () {
      viewer.remove(); viewer = null;
      loadBtn.disabled = false;
      loadBtn.textContent = "3D unavailable · try again";
    });
    stage.insertBefore(viewer, stage.firstChild);
  }

  function toggleStill() {
    var showStill = still.hidden;
    still.hidden = !showStill;
    stillSpots.hidden = !showStill;
    viewer.style.visibility = showStill ? "hidden" : "visible";
    loadBtn.textContent = showStill ? "Rotate in 3D" : "Show still image";
    hint.textContent = showStill ? "Still render" : "Drag to rotate · pinch to zoom";
    if (current) select(current);
  }
})();
