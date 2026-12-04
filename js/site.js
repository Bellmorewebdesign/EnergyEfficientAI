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

  // Petition: sends the form to the petition API on Atlas and shows what happened.
  // School-safe petition: a Google Form owned by the school's Workspace account replaces our own form.
  var embedUrl = (window.SITE_CONFIG || {}).petitionFormUrl;
  var embed = document.getElementById("petition-embed");
  if (embedUrl && embed && /^https:\/\/docs\.google\.com\/forms\//.test(embedUrl)) {
    var f0 = document.getElementById("petition-form");
    if (f0) f0.remove();
    var fr = document.createElement("iframe");
    fr.src = embedUrl;
    fr.title = "Petition signature form (Google Forms)";
    fr.loading = "lazy";
    fr.setAttribute("referrerpolicy", "no-referrer");
    embed.appendChild(fr);
    var manual = (window.SITE_CONFIG || {}).petitionCountManual;
    var note = document.createElement("p");
    note.className = "fine";
    note.textContent = (typeof manual === "number" ? manual.toLocaleString("en-US") + " people have signed so far. " : "")
      + "Signing uses a Google Form run by our school's Google account. Our own site doesn't collect your details.";
    embed.appendChild(note);
    embed.hidden = false;
  }

  var form = document.getElementById("petition-form");
  if (form) {
    var url = (window.SITE_CONFIG || {}).petitionUrl;
    var msg = document.getElementById("form-msg");
    var btn = document.getElementById("sign-btn");
    var fine = document.getElementById("petition-fine");
    var fieldFor = { first_name: "p-first", last_name: "p-last", email: "p-email", role: "p-role" };
    if (!url) fine.textContent = "Signing opens soon. This form doesn't save anything yet.";

    var showMsg = function (text, kind) {
      msg.hidden = !text;
      msg.textContent = text || "";
      msg.className = "form-msg" + (kind ? " " + kind : "");
    };
    var markInvalid = function (el, text) {
      var f = el.closest(".field");
      f.classList.add("invalid");
      if (text) f.querySelector(".err").textContent = text;
    };
    var fmt = function (n) { return Number(n).toLocaleString("en-US"); };
    var showMeter = function (count, goal) {
      goal = goal || (window.SITE_CONFIG || {}).petitionGoal || 1000;
      if (typeof count !== "number" || count < 1) return;
      var pct = Math.min(100, (100 * count) / goal);
      var track = document.getElementById("meter-track");
      var fill = document.getElementById("meter-fill");
      document.getElementById("meter-n").textContent = fmt(count) + " / " + fmt(goal) + " signatures";
      document.getElementById("meter-pct").textContent = count >= goal ? "Goal reached!" :
        (pct < 1 ? "<1" : Math.floor(pct)) + "% of our goal";
      track.setAttribute("aria-valuemax", goal);
      track.setAttribute("aria-valuenow", Math.min(count, goal));
      track.setAttribute("aria-valuetext", fmt(count) + " of " + fmt(goal) + " signatures");
      document.getElementById("meter").hidden = false;
      fill.style.width = "0%";
      requestAnimationFrame(function () { requestAnimationFrame(function () {
        fill.style.width = Math.max(pct, 1) + "%";      // at least a sliver, so one signature is visible
      }); });
    };
    // After a confirmation, a reload within a minute shows the same confirmation, not a new form.
    var KEEP_MS = 60000, KEY = "petition-confirmation";
    var remember = function (title, text, count, goal, at) {
      try { localStorage.setItem(KEY, JSON.stringify({ at: at || Date.now(), title: title, text: text, count: count, goal: goal })); } catch (_) {}
    };
    var savedFresh = function () {
      try {
        var v = JSON.parse(localStorage.getItem(KEY) || "null");
        return v && Date.now() - v.at < KEEP_MS ? v : null;
      } catch (_) { return null; }
    };
    var done = function (title, text) {
      form.hidden = true;
      document.getElementById("thanks-title").textContent = title;
      document.getElementById("thanks-text").textContent = text;
      var t = document.getElementById("thanks");
      t.classList.add("show");
      t.focus();
    };

    form.addEventListener("submit", function (e) {
      e.preventDefault();
      var locked = savedFresh();
      if (locked) { restore(locked); return; }
      showMsg("");
      var ok = true;
      form.querySelectorAll("[data-required]").forEach(function (input) {
        var v = input.type === "checkbox" ? input.checked : input.value.trim();
        var valid = !!v && (input.type !== "email" || /^[^\s@]+@[^\s@]+\.[^\s@]{2,}$/.test(input.value.trim()));
        input.closest(".field").classList.toggle("invalid", !valid);
        if (!valid) ok = false;
      });
      if (!ok) { showMsg("Please fix the highlighted fields.", "error"); return; }
      if (!url) { done("Thank you.", "Signing opens soon, so nothing was saved yet. Please come back to sign."); return; }

      var data = {
        first_name: form.first_name.value.trim(),
        last_name: form.last_name.value.trim(),
        email: form.email.value.trim(),
        role: form.role.value,
        consent: form.consent.checked,
        website: form.website.value
      };
      btn.disabled = true;
      btn.textContent = "Signing…";
      var post = function (creds) {
        return fetch(url, { method: "POST", credentials: creds, headers: { "Content-Type": "application/json" }, body: JSON.stringify(data) });
      };
      // With cookies first (for the one-minute cooldown); if the server doesn't accept them, the
      // browser blocks the request before it is sent, so retrying without them can't sign twice.
      post("include").catch(function () { return post("omit"); })
        .then(function (r) { return r.json().catch(function () { return {}; }).then(function (j) { return { status: r.status, body: j }; }); })
        .then(function (res) {
          if (res.status === 201) {
            var n = res.body.count;
            done("Thank you for signing.", "Your signature has been recorded" + (n ? ". " + fmt(n) + (n === 1 ? " person has" : " people have") + " signed so far." : "."));
            showMeter(n, res.body.goal);
            remember("Thank you for signing.", document.getElementById("thanks-text").textContent, n, res.body.goal);
          } else if (res.status === 409) {
            done("You've already signed.", res.body.message || "This email has already signed. Thank you!");
            remember("You've already signed.", res.body.message || "This email has already signed. Thank you!", res.body.count, res.body.goal);
            if (typeof res.body.count === "number") showMeter(res.body.count, res.body.goal);
            else fetch(url.replace(/\/?$/, "/count")).then(function (r) { return r.json(); })
              .then(function (j) { showMeter(j.count, j.goal); }).catch(function () {});
          } else if (res.status === 400 && res.body.errors) {
            Object.keys(res.body.errors).forEach(function (k) {
              var el = k === "consent" ? form.consent : document.getElementById(fieldFor[k] || "");
              if (el) markInvalid(el, res.body.errors[k]);
            });
            showMsg(res.body.errors.form || "Please fix the highlighted fields.", "error");
          } else if (res.status === 429) {
            showMsg(res.body.message || "Too many submissions. Please try again in a few minutes.", "error");
          } else {
            showMsg("Something went wrong saving your signature. Please try again.", "error");
          }
        })
        .catch(function () { showMsg("Couldn't reach the petition server. Check your connection and try again.", "error"); })
        .then(function () { btn.disabled = false; btn.textContent = "Sign the petition"; });
    });
    // For a minute after a confirmation this browser gets the confirmation, never a new form:
    // from this page's memory, from Atlas (its cookie, so clearing page data doesn't help),
    // and in any other tab that was already open.
    var restore = function (v) {
      if (form.hidden) return;
      done(v.title, v.text);
      showMeter(v.count, v.goal);
    };
    var saved = savedFresh();
    if (saved) {
      restore(saved);
      if (url) fetch(url.replace(/\/?$/, "/count"), { cache: "no-store" }).then(function (r) { return r.json(); })
        .then(function (j) { if (typeof j.count === "number") showMeter(j.count, j.goal); }).catch(function () {});
    } else {
      try { localStorage.removeItem(KEY); } catch (_) {}
      if (url) {
        form.style.visibility = "hidden";               // brief check before the form can be used
        var reveal = function () { form.style.visibility = ""; };
        var giveUp = setTimeout(reveal, 2500);
        fetch(url.replace(/\/?$/, "/session"), { credentials: "include", cache: "no-store" })
          .then(function (r) { return r.json(); })
          .then(function (j) {
            if (j && j.signed) {
              var text = "Your signature has been recorded." + (j.count ? " " + fmt(j.count) + (j.count === 1 ? " person has" : " people have") + " signed so far." : "");
              var v = { title: "Thank you for signing.", text: text, count: j.count, goal: j.goal };
              remember(v.title, v.text, v.count, v.goal, Date.now() - Math.max(0, 60 - (j.for_s || 0)) * 1000);
              restore(v);
            }
          })
          .catch(function () {})
          .then(function () { clearTimeout(giveUp); reveal(); });
      }
    }
    window.addEventListener("storage", function (e) {
      if (e.key === KEY) { var v = savedFresh(); if (v) restore(v); }
    });

    form.addEventListener("input", function (e) {
      var f = e.target.closest(".field");
      if (f) f.classList.remove("invalid");
    });
  }
})();
