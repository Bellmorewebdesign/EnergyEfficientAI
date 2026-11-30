// Fills the experiment table from data/experiment.json, but only with measured results.
// File shape:
// { "measured": true, "date": "2027-01-15", "questions": 60, "hardware": "RTX 3080",
//   "accuracy_method": "graded against MedQuAD reference answers",
//   "energy_method": "NVML energy counter",
//   "results": { "quick":    { "accuracy": 0.81, "energy_wh": 0.05, "time_s": 2.1 },
//                "thinking": { ... }, "routed": { ... } } }
(function () {
  fetch("data/experiment.json", { cache: "no-store" })
    .then(function (r) { return r.ok ? r.json() : null; })
    .then(function (d) {
      if (!d || d.measured !== true || !d.results) return;
      var fmt = {
        accuracy: function (v) { return (v * 100).toFixed(1) + "%"; },
        energy_wh: function (v) { return v.toFixed(3) + " Wh"; },
        time_s: function (v) { return v.toFixed(1) + " s"; }
      };
      document.querySelectorAll("#exp-table tr[data-strategy]").forEach(function (tr) {
        var res = d.results[tr.dataset.strategy] || {};
        tr.querySelectorAll("[data-k]").forEach(function (td) {
          var v = res[td.dataset.k];
          if (typeof v === "number") td.textContent = fmt[td.dataset.k](v);
        });
      });
      var meta = [];
      if (d.questions) meta.push(d.questions + " questions");
      if (d.hardware) meta.push(d.hardware);
      if (d.date) meta.push("measured " + d.date);
      if (d.energy_method) meta.push("energy: " + d.energy_method);
      if (d.accuracy_method) meta.push("accuracy: " + d.accuracy_method);
      document.getElementById("exp-meta").textContent = meta.join(" · ");
    })
    .catch(function () {});
})();
