// Fills the Fine-tuning page's training-run table from data/training-runs.json.
(function () {
  var body = document.querySelector("#runs-table tbody");
  if (!body) return;
  fetch("data/training-runs.json", { cache: "no-store" })
    .then(function (r) { return r.ok ? r.json() : []; })
    .then(function (runs) {
      runs.forEach(function (r) {
        var tr = document.createElement("tr");
        var mins = r.time_s >= 120 ? Math.round(r.time_s / 60) + " min" : Math.round(r.time_s) + " s";
        [r.run + (r.deployed ? " · in the demo" : ""), r.examples.toLocaleString(), r.steps, mins,
         r.gpu_wh != null ? r.gpu_wh + " Wh" : "—", r.eval_loss != null ? r.eval_loss : "—"].forEach(function (v, i) {
          var td = document.createElement("td");
          td.textContent = v;
          if (i) td.className = "num";
          tr.appendChild(td);
        });
        body.appendChild(tr);
      });
    })
    .catch(function () {});
})();
