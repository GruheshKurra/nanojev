"""Synthetic regression fixtures for the authorised pod test stage."""

import json
import random
from types import SimpleNamespace

import pytest
import torch

from legacy.evals.jevbench_adapter import tier_summary
from mini import baselines, benchmark, evaluate
from mini.metrics import aggregate, comparison, evidence_use, groups, typed, verdict
from nanojev.format import QuestionTokenizer
from nanojev.heads import DecisionModel
from nanojev.model import EncoderConfig
from nanojev.predict import predict_logits
from nanojev.scoring import typed_row, verify_ece
from nanojev.typed_decisions import parse_rows
from nanojev.utils import write_json, write_jsonl
from tests.test_format import FakeTokenizer
from tests.test_mini import config, fixture


def test_reference_mapping_preserves_published_order():
    qs = parse_rows([fixture()])
    q = qs[0]
    assert q.options[0].name == "no"
    assert list(baselines.choices([q], [0.5, 0.5])) == [1]
    row = typed_row(q, [0.5, 0.5])
    assert row["correct"] and row["brier"] == pytest.approx(0.18)
    with pytest.raises(ValueError, match="ECE"):
        verify_ece([row], {"ece": 0})
    score = typed(qs, {q.id: q.target for q in qs}, expected=1)
    assert score["reference_parity"] and score["accuracy_ci"]["low"] == 1
    assert score["auroc"] is None
    q.reference_gold["probabilities"] = {"false": 0.2, "true": 0.8}
    with pytest.raises(ValueError, match="reference labels"):
        typed_row(q, [0.5, 0.5])
    with pytest.raises(ValueError, match="complete"):
        typed(qs[:-1], {}, expected=1)


def test_invalid_actions_count_but_corrupt_seals_fail(tmp_path, monkeypatch):
    rows = benchmark.group("dev", 0, 1, random.Random(42))
    qs = benchmark.questions(rows)
    model = SimpleNamespace(temperature=torch.ones(3))

    def logits(_model, _qtok, items, *_, allow_failures):
        assert allow_failures
        return [None if q.id == qs[0].id else torch.zeros(2) for q in items]

    monkeypatch.setattr(evaluate, "predict_logits", logits)
    args = (tmp_path, "full", qs, model, None, 16, lambda: None)
    prob = evaluate.score_once(*args)["calibrated"]
    assert prob[qs[0].id] is None
    for invalid in (None, [float("nan"), 0.5], [1], []):
        prob[qs[0].id] = invalid
        result = aggregate(groups(rows, prob))
        assert result["n"] == 1 and result["invalid"] == 1 and result["pair"] == 0
        assert result["invalid_cross"] == 1
        assert result["reorder_aligned_n"] == 0
    prob.pop(qs[0].id)
    assert aggregate(groups(rows, prob))["invalid"] == 1
    (tmp_path / "full.jsonl").write_text("")
    with pytest.raises(ValueError, match="changed predictions"):
        evaluate.score_once(*args)


def test_runner_results_reused_without_inference():
    tasks = [SimpleNamespace(id="x", expected="yes", labels=["no", "yes"], provenance={})]
    row = {"task_id": "x", "correct": True, "ok": True, "valid": True, "probs": {"no": 0.1, "yes": 0.9}}
    assert tier_summary(tasks, [row])["accuracy"] == 1
    assert tier_summary(tasks, [dict(row, valid=False)])["accuracy"] == 0
    with pytest.raises(ValueError):
        tier_summary(tasks, [])
    with pytest.raises(ValueError):
        tier_summary(tasks, [dict(row, task_id="y")])


def test_only_locked_prefix_is_eligible_for_partial_report():
    cfg = config()
    both = [("initial", 1234), ("25M", 1234)]
    assert evaluate.evaluation_arms("core", cfg, both) == both
    for selection in (both[:1], both[::-1], both + [("25M", 2345)]):
        with pytest.raises(ValueError):
            evaluate.evaluation_arms("core", cfg, selection)
    with pytest.raises(ValueError):
        evaluate.evaluation_arms("consistency", cfg, both)


def test_paired_brier_resamples_cases_with_float_differences():
    qs = parse_rows([fixture(1), fixture(2)])
    a, b = {}, {}
    typed(qs, {q.id: q.target for q in qs}, expected=2, case_scores=a)
    typed(qs, {q.id: [0.5, 0.5] for q in qs}, expected=2, case_scores=b)
    result = comparison([a], [b], "brier", draws=20)
    assert result["groups"] == 2 and result["ci"] == pytest.approx([0.18, 0.18])


def test_development_pilot_never_requires_final_data(tmp_path, monkeypatch):
    data = tmp_path / "prepare"
    path = tmp_path / "feasibility"
    out = path / "initial-1234"
    out.mkdir(parents=True)
    qs = parse_rows([fixture(i) for i in range(123)])
    write_jsonl(data / "fit.jsonl", (q.to_json() for q in qs[:15]))
    write_jsonl(data / "val.jsonl", (q.to_json() for q in qs[15:]))
    write_jsonl(data / "rules-dev.jsonl", benchmark.generate("dev"))
    write_jsonl(data / "rules-train.jsonl", benchmark.generate("train")[:24])
    baselines.fit(path, data)
    cfg = EncoderConfig(16, 24, 1, 2, vocab_size=4096, pad_token_id=0)
    model = DecisionModel(cfg)
    torch.save({"model": model.state_dict(), "encoder_config": cfg.to_dict()}, out / "latest.pt")
    write_json(out / "history.json", [{"step": 20, "seconds": 1, "sequences": 16, "val": {"accuracy": 0.5}}])
    control = path / "ettin-1234"
    control.mkdir()
    torch.save({"model": model.state_dict(), "encoder_config": cfg.to_dict()}, control / "final.pt")
    write_json(
        control / "history.json", [{"step": 900, "seconds": 1, "sequences": 16, "val": {"accuracy": 0.5}}]
    )
    monkeypatch.setattr(DecisionModel, "cuda", lambda self: self)

    def cpu_logits(model, qtok, items, bs, _dev, **kwargs):
        return predict_logits(model, qtok, items, bs, "cpu", **kwargs)

    monkeypatch.setattr(evaluate, "predict_logits", cpu_logits)
    tok = QuestionTokenizer(FakeTokenizer(), 512, strict=True)
    (out / "typed.opened").write_text("interrupted pilot\n")
    evaluate.development(path, config(), tok, lambda: None)
    report = (path / "report.md").read_text()
    assert "Diagnostic only" in report and "Ranking controls" in report and qs[20].text not in report
    metrics = json.loads((out / "metrics.json").read_text())
    assert metrics["typed"]["raw"]["cases"] == 120
    assert metrics["rules"]["full"]["n"] == 80 and len(metrics["rules"]) == 4
    assert (out / "reliability.png").is_file() and (out / "full.sha256").is_file()
    floor = json.loads((path / "floor.json").read_text())
    assert floor["groups"] == 80 and floor["chance"] == 0.25 and "Chance floor" in report
    assert (control / "full-groups.json").is_file()
    core_report_from_pilot(tmp_path, path, out)


def core_report_from_pilot(tmp_path, feasibility, scored):
    """Build the core report on CPU from real pilot scores copied into every arm."""
    import shutil

    from mini import report
    from mini.supervisor import event, publish

    cfg = config()
    core = tmp_path / "core"
    for label, seed in evaluate.evaluation_arms("core", cfg, None):
        shutil.copytree(scored, core / f"{label}-{seed}")
    for name in ("baselines.json",):
        shutil.copy(feasibility / name, core / name)
    evaluate.analyse(core, cfg, evaluate.evaluation_arms("core", cfg, None))
    effects = json.loads((core / "effects.json").read_text())
    assert effects["floor"]["groups"] == 80 and "floor" not in [
        k for k, v in effects.items() if "per_seed" in v
    ]
    write_json(core / "mlm.json", [{"positions": 8192 * 3052, "validation": 2.0, "targets": 10}])
    publish(core / "cost.json", {"elapsed_s": 1.0, "estimated_gpu_usd": 0.1, "cumulative_estimate_usd": 1.2})
    event(core, status="checkout", spent=1.0)
    report.report(core, cfg)
    text = (core / "report.md").read_text()
    assert "Chance floor" in text and "Billable time in the ledger" in text


def test_partial_effects_exclude_unmatched_seed(tmp_path):
    path = tmp_path / "core"
    cfg = config()
    chosen = evaluate.evaluation_arms("core", cfg, None)[:4]
    for label, seed in chosen:
        for fmt in evaluate.FORMATS:
            good = label == "25M" and fmt == "full"
            write_json(
                path / f"{label}-{seed}" / f"{fmt}-groups.json",
                {"x": {"family": "one", "template": 1, "pair": good, "six": good}},
            )
    evaluate.analyse(path, cfg, chosen)
    effects = json.loads((path / "effects.json").read_text())
    assert effects["pair"]["per_seed"] == [1.0]
    assert effects["six-vs-no_state"]["ci"] == [1.0, 1.0]
    assert "Partial" in effects["interpretation"]
    assert effects["evidence_use"]["status"] == "partial"


def test_pair_support_alone_never_implies_evidence_use():
    good = {"mean": 0.06, "ci": [0.01, 0.10]}
    names = [
        "pair",
        "six",
        "pair-vs-no_state",
        "six-vs-no_state",
        "pair-vs-no_definitions",
        "six-vs-no_definitions",
    ]
    effects = dict.fromkeys(names, good) | {"floor": {"above": True}}
    assert evidence_use(effects, complete=True, valid_responses=True)["status"] == "consistent"
    below = evidence_use(effects | {"floor": {"above": False}}, complete=True, valid_responses=True)
    assert below["status"] == "withheld" and len(below["reasons"]) == 1
    for key in names:
        weaker = effects | {key: {"mean": 0.06, "ci": [0.0, 0.12]}}
        decision = evidence_use(weaker, complete=True, valid_responses=True)
        assert decision["status"] == "withheld" and len(decision["reasons"]) == 1
        if key != "pair":
            assert verdict(weaker["pair"]) == verdict(good)
    assert evidence_use({"pair": good}, complete=True, valid_responses=True)["status"] == "withheld"
    assert (
        evidence_use(
            effects | {"pair": {"mean": 0.04, "ci": [0.01, 0.07]}}, complete=True, valid_responses=True
        )["status"]
        == "withheld"
    )

    assert evidence_use(effects, complete=True, valid_responses=False)["status"] == "withheld"


def test_primary_threshold_uses_exact_binary_counts():
    base = {i: {"family": i // 100, "template": i % 5, "pair": False} for i in range(400)}
    changed = {i: dict(row, pair=i % 100 < 15) for i, row in base.items()}
    result = comparison([base] * 3, [changed, base, base], "pair", draws=100)
    assert result["mean"] == 0.05
    assert verdict(result) == "positive gain with estimate at least five points"
    assert verdict({"mean": 0.05, "ci": [0.0, 0.1]}) == "inconclusive"
    assert verdict({"mean": 0.05, "ci": [0.05, 0.05]}) == "at least five points supported"


def test_complete_report_withholds_claim_for_invalid_control(tmp_path):
    path = tmp_path / "core"
    cfg = config()
    chosen = evaluate.evaluation_arms("core", cfg, None)
    for label, seed in chosen:
        if label not in ("initial", "25M"):
            continue
        for fmt in evaluate.FORMATS:
            good = label == "25M" and fmt == "full"
            row = {"family": "one", "template": 1, "pair": good, "six": good, "invalid_cross": 0}
            write_json(path / f"{label}-{seed}" / f"{fmt}-groups.json", {"x": row})
    evaluate.analyse(path, cfg, chosen)
    valid = json.loads((path / "effects.json").read_text())
    assert valid["evidence_use"]["status"] == "consistent"
    control = path / "25M-1234" / "no_definitions-groups.json"
    changed = json.loads(control.read_text())
    changed["x"]["invalid_cross"] = 1
    write_json(control, changed)
    evaluate.analyse(path, cfg, chosen)
    invalid = json.loads((path / "effects.json").read_text())
    assert invalid["interpretation"] == valid["interpretation"]
    assert invalid["evidence_use"]["status"] == "withheld"
    assert "Invalid" in invalid["evidence_use"]["reasons"][0]
