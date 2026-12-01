// Shared behavior: mobile menu, render swap-in, petition preview.
(function () {
  var btn = document.querySelector(".menu-btn");
  var nav = document.getElementById("nav");
  if (btn && nav) {
    btn.addEventListener("click", function () {
      var open = nav.classList.toggle("open");
      btn.setAttribute("aria-expanded", open ? "true" : "false");
      btn.textContent = open ? "Close" : "Menu";
    });
  }

  // Methods dropdown (desktop). On phones the list is always shown inside the menu.
  var sub = document.querySelector(".sub-toggle");
  if (sub) {
    var li = sub.parentNode;
    var setOpen = function (o) { li.classList.toggle("open", o); sub.setAttribute("aria-expanded", o ? "true" : "false"); };
    sub.addEventListener("click", function (e) { e.stopPropagation(); setOpen(!li.classList.contains("open")); });
    document.addEventListener("click", function (e) { if (!li.contains(e.target)) setOpen(false); });
    document.addEventListener("keydown", function (e) { if (e.key === "Escape") { setOpen(false); } });
    li.addEventListener("focusout", function (e) { if (!li.contains(e.relatedTarget)) setOpen(false); });
  }

  // <figure data-render="path.jpg">: when the render file exists, it replaces the
  // schematic. Until then the schematic stays, so the layout never shows a broken image.
  document.querySelectorAll("figure[data-render]").forEach(function (fig) {
    var img = new Image();
    img.onload = function () {
      img.alt = fig.getAttribute("data-render-alt") || "";
      var frame = fig.querySelector(".frame");
      frame.innerHTML = "";
      frame.appendChild(img);
      var cap = fig.querySelector("[data-caption]");
      if (cap && fig.dataset.renderCaption) cap.textContent = fig.dataset.renderCaption;
    };
    img.src = fig.getAttribute("data-render");
  });

  // Petition: front end only. Nothing is stored or sent.
  var form = document.getElementById("petition-form");
  if (form) {
    form.addEventListener("submit", function (e) {
      e.preventDefault();
      var ok = true;
      form.querySelectorAll("[data-required]").forEach(function (input) {
        var v = input.type === "checkbox" ? input.checked : input.value.trim();
        var valid = !!v && (input.type !== "email" || /^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(input.value.trim()));
        input.closest(".field").classList.toggle("invalid", !valid);
        if (!valid) ok = false;
      });
      if (!ok) return;
      form.hidden = true;
      document.getElementById("thanks").classList.add("show");
    });
    form.addEventListener("input", function (e) {
      var f = e.target.closest(".field");
      if (f) f.classList.remove("invalid");
    });
  }
})();
