"""Run only on approved compute. Synthetic cases require no downloads."""

import json
import random
from collections import Counter

import numpy as np
import pytest
import torch

from decision.train import training_step
from mini import benchmark as bench
from mini.baselines import fractional, refund_fixture
from mini.data import normal, spans, split
from mini.metrics import aggregate, comparison, groups, risk, threshold, verdict
from mini.protocol import forecast, outputs, plan, validate, verify
from mini.run import main
from mini.train import restore, save, window
from nanojev.config import load_config
from nanojev.format import Option, Question, QuestionTokenizer, TrainCollator
from nanojev.heads import DecisionModel, load_decision_model
from nanojev.losses import noisy_objective
from nanojev.metrics import auroc, ece, score_one
from nanojev.model import EncoderConfig
from nanojev.predict import decide, predict_probs, validate_request
from nanojev.scoring import typed_row
from nanojev.typed_decisions import parse_rows
from nanojev.utils import set_seed, write_json
from tests.test_format import FakeTokenizer


def config():
    return load_config("configs/mini.yaml")


def test_plan_is_inert(monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["mini.run", "core"])
    monkeypatch.setattr("mini.run.execute", lambda *_: pytest.fail("execution attempted"))
    main()
    job = json.loads(capsys.readouterr().out)
    assert job["decision_updates"] == 9 * 1725
    assert job["mlm_positions"] == 23363584
    assert len(job["arms"]) == 9
    assert forecast(job, 1, 2, 1, 600, 10000, 0.1, 100)["cumulative_usd"] == pytest.approx(
        2 + 1.2 * (1 + (2336.3584 + 1552.5 + 100 + 600) / 3600)
    )
    with pytest.raises(ValueError):
        forecast(job, 1, float("nan"), 1, 600)
    cfg = config()
    assert sum(plan(stage, cfg)["decision_updates"] for stage in cfg["ceilings"]) == 22 * 1725 + 6 * 575
    cfg["model"]["repo"] = "unapproved"
    with pytest.raises(ValueError):
        validate(cfg)


def test_stage_hash_detects_mutation(tmp_path):
    (tmp_path / "result").write_text("original")
    write_json(tmp_path / "complete.json", {"inputs": {}, "outputs": outputs(tmp_path)})
    assert verify(tmp_path, {})
    (tmp_path / "result").write_text("changed")
    with pytest.raises(ValueError):
        verify(tmp_path, {})


def test_crossed_groups_and_shortcuts():
    rows = bench.generate("final")
    assert len(rows) == 4800
    assert len({q["question"]["id"] for q in rows}) == 4800
    for family, _, _ in bench.DOMAINS["final"]:
        subset = [r for r in rows if r["question"]["family"] == family and r["view"] == "original"]
        assert Counter((r["correct"], r["question"]["gold"]) for r in subset) == {
            (a, b): 25 for a in (0, 1) for b in (0, 1)
        }
    perfect = {r["question"]["id"]: r["question"]["gold"] for r in rows}
    wins = groups(rows, perfect, baseline=True)
    constant = groups(rows, dict.fromkeys(perfect, 0), baseline=True)
    assert aggregate(wins)["six"] == 1
    assert aggregate(constant)["pair"] == 0
    assert refund_fixture() == {"reversal": True, "all_six": False}
    assert comparison([constant] * 3, [wins] * 3, "pair", draws=20)["ci"] == [1.0, 1.0]
    assert comparison([constant, wins], [wins, constant], "six", draws=20)["ci"] == [0.0, 0.0]
    assert verdict({"mean": 0.05, "ci": [0, 0.1]}) == "inconclusive"


def test_interventions():
    rows = bench.group("final", 0, 3, random.Random(9))
    q = bench.questions(rows)
    assert q[0].options == q[1].options == q[2].options
    assert q[0].state == q[1].state != q[2].state
    assert q[0].text == q[2].text and q[1].text == q[3].text
    assert q[0].options == q[6].options[::-1]
    assert q[-1].gold is None
    assert all(
        o.name not in n.text() for o, n in zip(q[0].options, bench.questions(rows, "no_names")[0].options)
    )
    del rows[0]
    with pytest.raises(ValueError):
        groups(rows, {})


@pytest.mark.parametrize("op,expected", [("below", 1), ("at most", 0)])
def test_equal_boundary(op, expected):
    q = Question(
        "id",
        "test",
        "s",
        "choice",
        "Amount = 50.",
        f"Amount is {op} 50.",
        [Option("yes", "Eligible."), Option("no", "Ineligible.")],
    )
    assert bench.oracle(q) == expected


def test_diagnostics():
    assert len(bench.compound()) == 7 * 24 * 2
    for split_name, n in [("cal", 80), ("final", 200)]:
        rows = bench.omissions(split_name)
        assert len(rows) == 2 * n
        assert sum(r["question"]["gold"] is None for r in rows) == n
    assert threshold([0.5, 0.6, 0.6, 0.7, 0.9]) == 0.6
    assert risk([(0.6, True), (0.6, False), (0.5, False)], 0.6)["error"] == 0.5
    assert risk([(0.5, None)], 0.6)["error"] is None


def fixture(i=0):
    schema = {
        "type": "noul",
        "instructions": "Is the code present?",
        "criteria": {"true": "present", "false": "absent"},
    }
    return {
        "id": f"case-{i}",
        "workflow": f"workflow-{i % 4}",
        "state": json.dumps({"code": i}),
        "questions": json.dumps({str(j): schema for j in range(5)}),
        "gold": json.dumps(
            {str(j): {"type": "noul", "probabilities": {"true": 0.8, "false": 0.2}} for j in range(5)}
        ),
    }


def test_case_split_and_duplicate_rejection():
    qs = parse_rows([fixture(i) for i in range(1600)])
    for i in range(0, len(qs), 5):
        for j, t in enumerate(("choice", "score")):
            qs[i + j].qtype = t
    parts = split(qs[:6000], qs[6000:], 1234)
    assert [len(v) for v in parts.values()] == [4800, 600, 600, 2000]
    assert sum(len({q.case for q in part}) for part in parts.values()) == 1600
    assert normal("A! b") == normal("a  B")
    assert not spans("A b")
    for q in qs[-5:]:
        q.state = qs[0].state
    with pytest.raises(ValueError):
        split(qs[:6000], qs[6000:], 1234)


def test_reference_tie_and_fractional_weights():
    qs = parse_rows([fixture()])
    assert qs[0].target == [0.2, 0.8] and typed_row(qs[0], [0.5, 0.5])["correct"]
    assert fractional(qs).sum() == pytest.approx(5.0)
    assert auroc([1, 1], [0.7, 0.8]) is None
    with pytest.raises(ValueError):
        ece([], [])
    with pytest.raises(ValueError):
        score_one([float("nan"), 0], [0.5, 0.5])


def tiny():
    return DecisionModel(EncoderConfig(16, 24, 1, 2, vocab_size=1000, pad_token_id=0))


def test_strict_inference_and_replay(tmp_path):
    set_seed(42)
    model = DecisionModel(EncoderConfig(32, 48, 2, 2, vocab_size=1000, pad_token_id=0))
    tok = FakeTokenizer()
    a, b = fixture(), fixture(1)
    for row, value, prob in [(a, "present", 0.95), (b, "absent", 0.05)]:
        row["state"] = json.dumps({"code": " ".join([value] * 4)})
        row["gold"] = json.dumps(
            {str(j): {"type": "noul", "probabilities": {"true": prob, "false": 1 - prob}} for j in range(5)}
        )
    qs = parse_rows([a, b])
    losses = config()["decision"]["losses"]
    qtok = QuestionTokenizer(tok, 64, strict=True)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)

    def update():
        opt.zero_grad()
        batch = TrainCollator(qtok, False, 0)(qs)
        loss, _ = training_step(model, batch, losses, 0.0, {"no_rlcd": True, "no_consistency": True})
        loss.backward()
        opt.step()
        return loss.item()

    before = update()
    for step in range(2, 201):
        after = update()
        if after < 0.24:
            break
    assert after < before
    predictions = predict_probs(model, qtok, qs, 10, "cpu")
    assert all(p[q.target.index(max(q.target))] > 0.8 for q, p in zip(qs, predictions, strict=True))
    path = tmp_path / "saved.pt"
    save(path, model, opt, step, {"test": 1}, [])
    loaded = load_decision_model(path)
    assert predict_probs(loaded, qtok, qs, 2, "cpu") == predict_probs(model, qtok, qs, 2, "cpu")
    # Loading a fresh model initialises temporary weights and consumes RNG. Restore the saved stream.
    restore(path, model, opt, {"test": 1})
    expected = update()
    expected_weights = {k: v.clone() for k, v in model.state_dict().items()}
    rng = random.random(), np.random.random(), torch.rand(2)
    restore(path, loaded, opt := torch.optim.AdamW(loaded.parameters()), {"test": 1})
    model = loaded
    assert update() == expected
    assert all(torch.equal(v, expected_weights[k]) for k, v in model.state_dict().items())
    assert random.random() == rng[0] and np.random.random() == rng[1] and torch.equal(torch.rand(2), rng[2])
    answer = decide(model, tok, "x", {"query": {"type": "noul", "instructions": "Present?"}}, threshold=1.0)
    assert answer["query"]["abstain"] and list(answer["query"]["probabilities"]) == ["no", "yes"]
    with pytest.raises(ValueError):
        QuestionTokenizer(tok, 5, strict=True).encode(qs[0])


def test_window_cursor(tmp_path):
    file = tmp_path / "toy.bin"
    np.arange(5000, dtype=np.uint16).tofile(file)
    args = (file, config()["pretrain"], {"cls": 1, "sep": 2, "pad": 0, "mask": 3}, 1234)
    x, y = window(*args, 201)
    window(*args, 555)
    a, b = window(*args, 201)
    assert torch.equal(x, a) and torch.equal(y, b)


@pytest.mark.parametrize(
    "items",
    [
        {},
        {"q": {"type": "bad", "instructions": "x"}},
        {"q": {"type": "choice", "criteria": {"a": "ok", " A ": "other"}, "instructions": "x"}},
        {"q": {"type": "score", "criteria": ["low", "Low"], "instructions": "x"}},
    ],
)
def test_invalid_request(items):
    with pytest.raises(ValueError):
        validate_request("state", items)


def test_matched_noise_and_direct_difference():
    target = torch.tensor([[0.3, 0.7, 0.0]], dtype=torch.double)
    mask = target > 0
    z = torch.tensor([[0.7, 0.3, 4.0]], dtype=torch.double, requires_grad=True)
    noise = torch.randn(1, 8, 3, dtype=torch.double)

    def objective(x, direct):
        return noisy_objective(x, target, mask, torch.tensor([False]), 1.0, 8, noise, direct)

    assert torch.autograd.gradcheck(lambda x: objective(x, True)[0], z)
    assert torch.allclose(objective(z, False)[1], objective(z, True)[1])
    for direct in (True, False):
        g = torch.autograd.grad(objective(z, direct)[0].sum(), z)[0]
        assert g[0, 2] == 0 and torch.isfinite(g).all()


def test_paired_supervision_preserves_ordinal_weight():
    qs = parse_rows([fixture()])[:2]
    qs[1].qtype = "score"
    qtok = QuestionTokenizer(FakeTokenizer(), 64)
    batch = TrainCollator(qtok, True, 5, rename=False)(qs)
    assert batch["view_index"].tolist() == [0]
    from decision.train import supervised_loss

    logits = torch.tensor([[1.0, -1.0], [0.0, 0.0]])
    view = torch.tensor([[1.0, -1.0]])

    def model(*args):
        return logits if len(args[0]) == 2 else view

    w = config()["decision"]["losses"]
    loss, _ = training_step(model, batch, w, 0.0, {"no_consistency": True})
    original = supervised_loss(logits, batch, w, reduce=False)
    other = supervised_loss(view, batch["view"], w)
    assert torch.allclose(loss, (original[0] + other + 2 * original[1]) / 4)


def test_frozen_baseline_reload(tmp_path):
    from mini.baselines import fit, rank
    from nanojev.utils import write_jsonl

    cases = parse_rows([fixture(i) for i in range(3)])
    write_jsonl(tmp_path / "fit.jsonl", (q.to_json() for q in cases[:10]))
    write_jsonl(tmp_path / "val.jsonl", (q.to_json() for q in cases[10:]))
    write_jsonl(tmp_path / "rules-train.jsonl", bench.generate("train")[:24])
    fit(tmp_path, tmp_path)
    assert rank(tmp_path, cases) == rank(tmp_path, cases)
    assert len(rank(tmp_path, cases)["tfidf"]) == 15


def test_sealed_predictions_cannot_be_rescored(monkeypatch, tmp_path):
    from mini import evaluate

    items = parse_rows([fixture()])
    args = (tmp_path, "suite", items, None, None, 2, lambda: None)
    answers = [{"id": q.id, "raw": q.target, "calibrated": q.target} for q in items]
    monkeypatch.setattr(evaluate, "predict", lambda *_: answers)
    first = evaluate.score_once(*args)
    monkeypatch.setattr(evaluate, "predict", lambda *_: pytest.fail("rescored sealed suite"))
    assert first == evaluate.score_once(*args)
    (tmp_path / "suite.jsonl").write_text("")
    with pytest.raises(ValueError):
        evaluate.score_once(*args)


def test_legacy_gate_reads_the_gate_half_of_validation(monkeypatch):
    from legacy.scripts import check_gates

    def validation(_, name):
        assert name == "decision_control_td.json"
        return {"gate": {"accuracy": 0.63}, "gate_zero_shot": {"accuracy": 0.4}, "gate_cases": 30}

    monkeypatch.setattr(check_gates, "read", validation)
    assert check_gates.gate_c({"gates": {"control_min_accuracy": 0.6}})[0]


def test_missing_tier_or_calibration_blocks_legacy(monkeypatch, tmp_path):
    from legacy.data import calibrate, contamination

    with pytest.raises(ValueError):
        calibrate.fit_temperature([])
    with pytest.raises(ValueError):
        calibrate.softmax([float("nan"), 1.0], 1.0)
    monkeypatch.setattr(contamination, "load_dataset", lambda *_, **kw: [{"state": "a", "questions": "b"}])
    with pytest.raises(FileNotFoundError):
        list(contamination.evaluation_texts({"jevbench": {"repo": tmp_path}}))
