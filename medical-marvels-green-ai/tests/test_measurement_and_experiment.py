import csv

from medipredict.config import load_json
from medipredict.experiment import RESULT_FIELDS, run_experiment
from medipredict.measurement import Meter
from medipredict.models.mock import MockModel


def test_energy_label_never_silent(cfg):
    meter = Meter(cfg["measurement"])
    _, m = meter.measure(sum, range(1000))
    assert m.energy_label in ("measured", "estimated")
    assert m.energy_j is not None and m.latency_s >= 0


def test_unsupported_energy_left_empty(cfg):
    mcfg = dict(cfg["measurement"], energy_backends=[], estimate_when_unmeasured=False)
    _, m = Meter(mcfg).measure(sum, range(10))
    assert m.energy_label == "unsupported" and m.energy_j is None


def test_estimate_is_labeled_with_method(cfg):
    mcfg = dict(cfg["measurement"], energy_backends=[])
    _, m = Meter(mcfg).measure(sum, range(10))
    assert m.energy_label == "estimated" and "cpu_time" in m.energy_method


def test_mock_respects_max_new_tokens(cfg):
    model = MockModel(cfg["model"]["mock"])
    out = model.generate("Compare ACE inhibitors versus beta blockers", max_new_tokens=10, reasoning_budget=300)
    assert out.generated_tokens == 10 and out.finish_reason == "length"


def test_mock_weights_shrink_with_precision(cfg):
    model = MockModel(cfg["model"]["mock"])
    sizes = []
    for p in ("fp32", "fp16", "int8", "int4"):
        model.set_precision(p)
        sizes.append(model.weights_bytes())
    assert sizes == sorted(sizes, reverse=True) and sizes[0] == 8 * sizes[3]


def test_mock_deterministic(cfg):
    a = MockModel(cfg["model"]["mock"]).generate("Which organ produces insulin?", 64, 64)
    b = MockModel(cfg["model"]["mock"]).generate("Which organ produces insulin?", 64, 64)
    assert a.text == b.text and a.generated_tokens == b.generated_tokens


def test_small_experiment_writes_reproducible_outputs(cfg, tmp_path):
    exp = load_json("configs/experiment.json")
    exp["repeats"], exp["run_id"], exp["bootstrap_samples"] = 1, "test", 200
    res = run_experiment(cfg, exp, tmp_path)
    for f in ("results.csv", "summary.csv", "comparisons_vs_A.csv", "summary_by_category.csv",
              "experiment_log.jsonl", "run_metadata.json", "report.md"):
        assert (tmp_path / f).exists(), f
    with open(tmp_path / "results.csv") as fh:
        rows = list(csv.DictReader(fh))
    n_prompts = len(load_json("data/test_prompts.json")["prompts"])
    assert len(rows) == 4 * n_prompts
    assert list(rows[0].keys()) == RESULT_FIELDS
    assert {r["condition"] for r in rows} == {"A", "B", "C", "D"}
    assert all(r["energy_label"] in ("measured", "estimated") for r in rows)
    # D verifies everything; A/B/C verify only conservative (high-risk/uncertain) queries.
    assert all(r["verification_required"] == "True" for r in rows if r["condition"] == "D")
    for r in rows:
        if r["condition"] in "ABC":
            assert (r["verification_required"] == "True") == (r["conservative"] == "True")
    # Mock token behaviour is deterministic, so a re-run yields identical tokens and quality.
    res2 = run_experiment(cfg, exp, tmp_path / "again")
    key = lambda r: (r["condition"], r["prompt_id"])  # noqa: E731
    t1 = {key(r): (r["generated_tokens_total"], r["quality_score"]) for r in res["rows"]}
    t2 = {key(r): (r["generated_tokens_total"], r["quality_score"]) for r in res2["rows"]}
    assert t1 == t2
    report = (tmp_path / "report.md").read_text()
    assert "not clinically validated" in report and "SIMULATED" in report
