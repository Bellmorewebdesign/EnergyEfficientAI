// Results and Next experiments for MediPredict Lab.
// When a test is complete, add it to data/lab-results.json. It then appears under Results,
// and the same question disappears from Next experiments. Entry shape:
// { "question": "Does thinking mode answer ... than quick mode?",   (same text as in Next experiments)
//   "date": "2027-01-15", "model": "qwen2.5:7b", "sample_size": "60 questions",
//   "outcome": "Thinking was 6 points more accurate and used 3.1x the GPU energy per answer.",
//   "table": { "columns": ["Mode", "Accuracy", "Response time", "GPU energy / question"],
//              "rows": [["Quick answer", "78%", "2.1 s", "0.031 Wh"], ["Thinking", "84%", "7.4 s", "0.097 Wh"]] } }
(function () {
  var section = document.getElementById("results");
  var list = document.getElementById("results-list");
  var next = document.getElementById("next-list");
  if (!section || !list) return;
  fetch("data/lab-results.json", { cache: "no-store" })
    .then(function (r) { return r.ok ? r.json() : []; })
    .then(function (items) {
      if (!Array.isArray(items) || !items.length) return;
      var done = {};
      items.forEach(function (it) {
        if (!it.question || !it.outcome) return;
        done[it.question.trim()] = true;
        var li = document.createElement("li");
        var h = document.createElement("h3"); h.textContent = it.question; li.appendChild(h);
        var meta = document.createElement("div"); meta.className = "meta";
        meta.textContent = [it.date, it.model, it.sample_size].filter(Boolean).join(" · ");
        li.appendChild(meta);
        var p = document.createElement("p"); p.className = "outcome"; p.textContent = it.outcome; li.appendChild(p);
        if (it.table && it.table.columns && it.table.rows) {
          var wrap = document.createElement("div"); wrap.className = "table-scroll";
          var t = document.createElement("table"); t.className = "mtable";
          var tr = document.createElement("tr");
          it.table.columns.forEach(function (c) { var th = document.createElement("th"); th.textContent = c; tr.appendChild(th); });
          var thead = document.createElement("thead"); thead.appendChild(tr); t.appendChild(thead);
          var tb = document.createElement("tbody");
          it.table.rows.forEach(function (row) {
            var r = document.createElement("tr");
            row.forEach(function (v, i) { var td = document.createElement("td"); td.textContent = v; if (i) td.className = "num"; r.appendChild(td); });
            tb.appendChild(r);
          });
          t.appendChild(tb); wrap.appendChild(t); li.appendChild(wrap);
        }
        list.appendChild(li);
      });
      if (list.children.length) section.hidden = false;
      if (next) Array.prototype.slice.call(next.children).forEach(function (li) {
        if (done[li.textContent.trim()]) li.remove();
      });
    })
    .catch(function () {});
})();
