#!/usr/bin/env python3
"""Build the v3 training data by distilling base qwen3:8b's best Thinking-mode answers.

Run on Capo-Bot with the demo bridge stopped (the GPU is needed). Every stage is resumable.

    python scripts/distill.py questions            # ~1 min, no GPU
    python scripts/distill.py synth                # demo-style questions per topic (~30-40 min)
    python scripts/distill.py teach                # base model answers, Thinking mode (overnight, ~5-7 h)
    python scripts/distill.py grade                # judge model checks every answer (~3-5 h)
    python scripts/distill.py build                # writes data/prepared/distill_v3/{train,val}.jsonl
    python scripts/distill.py all                  # everything above, in order

Smoke test first:  python scripts/distill.py all --limit 20 --work data/distill/smoke --out data/prepared/distill_smoke
Settings live in configs/finetune_qwen3_8b_qlora_v3.json under "distill".
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from medipredict.config import load_json, resolve_path  # noqa: E402
from medipredict.finetune import data as D  # noqa: E402
from medipredict.finetune import distill as X  # noqa: E402
from medipredict.thinking.questions import Exclusion  # noqa: E402


def ollama_chat(url, model, messages, think, options, fmt=None, timeout=900):
    body = {"model": model, "messages": messages, "stream": False, "think": think, "keep_alive": "15m",
            "options": options}
    if fmt:
        body["format"] = fmt
    req = urllib.request.Request(url.rstrip("/") + "/api/chat", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        d = json.loads(r.read())
    m = d.get("message") or {}
    return {"content": m.get("content", ""), "thinking": m.get("thinking", ""), "eval_count": d.get("eval_count"),
            "done_reason": d.get("done_reason", ""), "seconds": round(time.monotonic() - t0, 2)}


def unload_all(url):
    try:
        with urllib.request.urlopen(url.rstrip("/") + "/api/ps", timeout=10) as r:
            names = [m.get("name") for m in json.loads(r.read()).get("models", [])]
        for n in names:
            urllib.request.urlopen(urllib.request.Request(url.rstrip("/") + "/api/generate",
                                   data=json.dumps({"model": n, "keep_alive": 0}).encode(),
                                   headers={"Content-Type": "application/json"}), timeout=60).read()
            print(f"unloaded {n}")
    except Exception as ex:
        print(f"(could not unload models: {ex})")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["questions", "synth", "teach", "grade", "build", "all"])
    ap.add_argument("--config", default="configs/finetune_qwen3_8b_qlora_v3.json")
    ap.add_argument("--work", default=None, help="work folder (default from config)")
    ap.add_argument("--out", default=None, help="prepared_dir for train/val (default from config)")
    ap.add_argument("--limit", type=int, default=None, help="smoke test: this many MedQuAD questions and topics")
    ap.add_argument("--ollama", default="http://127.0.0.1:11434")
    a = ap.parse_args(argv)

    ft = load_json(a.config)
    c = ft["distill"]
    work = resolve_path(a.work or c["work_dir"])
    work.mkdir(parents=True, exist_ok=True)
    qpath, tpath, spath, gpath = work / "questions.jsonl", work / "topics.json", work / "samples.jsonl", work / "grades.jsonl"
    stages = ["questions", "synth", "teach", "grade", "build"] if a.stage == "all" else [a.stage]
    excl = Exclusion.from_files([resolve_path(m) for m in c["exclude_holdouts"] if resolve_path(m).exists()],
                                [resolve_path(f) for f in c["exclude_question_files"] if resolve_path(f).exists()],
                                float(c.get("exclusion_jaccard", 0.6)))
    print(f"protected questions excluded from training: {len(excl)}")

    if "questions" in stages:
        rows, _ = D.clean_and_filter(D.load_medquad(ft["data"]["source"]), 3, 8)
        n_mq, n_topics, n_fu = c["n_medquad"], c["n_topics"], c["n_followups"]
        if a.limit:
            n_mq, n_topics, n_fu = a.limit, max(2, a.limit // 4), max(2, a.limit // 4)
        items, topics = X.build_question_pool(rows, excl, n_mq, n_topics, n_fu, int(c.get("seed", 42)))
        qpath.write_text("".join(json.dumps(i, ensure_ascii=False) + "\n" for i in items))
        tpath.write_text(json.dumps(topics, indent=1))
        print(f"questions: {len(items)} ({sum(i['kind'] == 'medquad' for i in items)} MedQuAD, "
              f"{sum(i['kind'] == 'followup' for i in items)} follow-ups); topics for synthesis: {len(topics)}")

    teacher = c["teacher_model"]
    if "synth" in stages:
        unload_all(a.ollama)
        topics = json.loads(tpath.read_text())
        done = {r["focus"] for r in X.read_jsonl(qpath) if r["kind"].startswith("synth_")}
        tried = set(json.loads((work / "synth_tried.json").read_text())) if (work / "synth_tried.json").exists() else set()
        for i, t in enumerate(topics):
            if t in done or t in tried:
                continue
            try:
                r = ollama_chat(a.ollama, teacher, X.synth_messages(t), False,
                                {"temperature": 0.7, "seed": i, "num_predict": 300}, X.SYNTH_SCHEMA)
                new = X.parse_synth(r["content"], t, excl)
            except Exception as ex:
                print(f"  synth {t}: {ex}")
                continue
            for q in new:
                X.append_jsonl(qpath, q)
            tried.add(t)
            (work / "synth_tried.json").write_text(json.dumps(sorted(tried)))
            print(f"  [{i + 1}/{len(topics)}] {t}: +{len(new)}")

    if "teach" in stages:
        unload_all(a.ollama)
        items = X.read_jsonl(qpath)
        have = {(s["qid"], s["k"]) for s in X.read_jsonl(spath) if not s.get("error")}
        n_samples = int(c["samples_per_question"])
        ctx_cache = {}
        for n, it in enumerate(items):
            for k in range(n_samples):
                if (it["qid"], k) in have:
                    continue
                ctx = None
                if it["kind"] == "followup":
                    if it["qid"] not in ctx_cache:
                        r0 = ollama_chat(a.ollama, teacher, [{"role": "system", "content": X.demo_system(False)},
                                                             {"role": "user", "content": it["context_question"]}],
                                         False, {"seed": 7, "num_predict": 700})
                        ctx_cache[it["qid"]] = X.clean_answer(r0["content"])
                    ctx = ctx_cache[it["qid"]]
                seed = int(X.qid_for(it["qid"], str(k))[2:10], 16)
                try:
                    r = ollama_chat(a.ollama, teacher, X.teacher_messages(it, ctx), True,
                                    {"seed": seed, "num_predict": int(c.get("num_predict", 3500))})
                    s = {"sid": f"{it['qid']}:{k}", "qid": it["qid"], "k": k, "answer": X.clean_answer(r["content"]),
                         "reasoning": r["thinking"], "tokens": r["eval_count"], "done_reason": r["done_reason"],
                         "seconds": r["seconds"], "context_answer": ctx}
                except Exception as ex:
                    s = {"sid": f"{it['qid']}:{k}", "qid": it["qid"], "k": k, "error": str(ex)}
                X.append_jsonl(spath, s)
                print(f"  [{n + 1}/{len(items)}] {it['kind']:14} s{k} {s.get('tokens') or 0:5} tok "
                      f"{s.get('seconds', 0):5.1f}s" + (f" ERROR {s['error']}" if s.get("error") else ""))

    if "grade" in stages:
        unload_all(a.ollama)
        items = {i["qid"]: i for i in X.read_jsonl(qpath)}
        graded = {g["sid"] for g in X.read_jsonl(gpath) if g.get("ok")}
        samples = [s for s in X.read_jsonl(spath) if not s.get("error") and s["qid"] in items]
        for n, s in enumerate(samples):
            if s["sid"] in graded or not s["answer"].strip():
                continue
            g = None
            for attempt in range(3):
                try:
                    r = ollama_chat(a.ollama, c["judge_model"], X.grade_messages(items[s["qid"]], s), False,
                                    {"temperature": 0, "seed": attempt, "num_predict": 600}, X.GRADE_SCHEMA)
                    g = X.parse_grade(r["content"])
                except Exception as ex:
                    print(f"  grade {s['sid']}: {ex}")
                if g:
                    break
            X.append_jsonl(gpath, {"sid": s["sid"], "ok": bool(g), **(g or {})})
            print(f"  [{n + 1}/{len(samples)}] {s['sid']}: " + (f"q{g['quality']}" + (" FALSE" if g["false_statements"] else "")
                                                                + (" CONTRA" if g["contradicts_reference"] else "")
                                                                if g else "UNGRADED"))

    if "build" in stages:
        items = X.read_jsonl(qpath)
        samples = [s for s in X.read_jsonl(spath) if not s.get("error")]
        grades = {g["sid"]: g for g in X.read_jsonl(gpath) if g.get("ok")}
        res = X.build_dataset(items, samples, grades, int(c["n_think_examples"]), float(c.get("val_frac", 0.05)),
                              int(c.get("min_quality", 4)), int(c.get("seed", 42)))
        out = resolve_path(a.out or ft["data"]["prepared_dir"])
        out.mkdir(parents=True, exist_ok=True)
        for split in ("train", "val"):
            (out / f"{split}.jsonl").write_text("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in res[split]))
        res["card"].update(teacher=teacher, judge=c["judge_model"], config=a.config,
                           note="Answers distilled from base qwen3:8b (Apache-2.0) in Thinking mode; questions from "
                                "MedQuAD (CC BY 4.0) and model-written study questions. Not clinically validated.")
        (out / "dataset_card.json").write_text(json.dumps(res["card"], indent=2))
        print(json.dumps(res["card"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
