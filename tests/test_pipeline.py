"""Configs, MLM masking, schedules, contamination and one real training step on a tiny model."""

import random
from pathlib import Path

import numpy as np
import pytest
import torch

from decision.train import lr_at as decision_lr
from decision.train import training_step
from legacy.data import recast
from legacy.data.calibrate import fit_temperature as fit_teacher_temperature
from legacy.data.contamination import ngrams
from legacy.data.synth_generate import FAMILIES, build_prompts, parse_all, parse_case
from nanojev.config import load_config
from nanojev.format import Option, Question, QuestionTokenizer, TrainCollator
from nanojev.heads import DecisionModel
from nanojev.model import EncoderConfig
from pretrain.dataset import apply_mlm_mask
from pretrain.tokenize_shards import is_validation, validation_cutoff
from pretrain.train import lr_at as pretrain_lr
from tests.test_format import FakeTokenizer

CONFIGS = sorted([*Path("configs").glob("*.yaml"), *Path("legacy/configs").glob("*.yaml")])


def keys(node, prefix=""):
    if not isinstance(node, dict):
        return set()
    found = set()
    for key, value in node.items():
        found.add(prefix + key)
        found |= keys(value, f"{prefix}{key}.")
    return found


def test_poc_and_full_differ_only_in_values():
    # recast limits and teachers are lists or tables of the same shape, so the key sets must be equal.
    sets = {path.name: keys(load_config(path)) for path in CONFIGS}
    for path in CONFIGS:
        cfg = load_config(path)
        if cfg.get("study") == "mini":
            from mini.protocol import validate

            validate(cfg)
            assert "teachers" not in sets[path.name] and "data.teachers" not in sets[path.name]
        else:
            assert sets[path.name] == sets["poc.yaml"]
    assert sets["poc.yaml"] == sets["full.yaml"] == sets["smoke.yaml"]


def test_poc_encoder_is_the_ettin_68m_shape():
    encoder = load_config("legacy/configs/poc.yaml")["encoder"]
    assert (encoder["hidden_size"], encoder["num_hidden_layers"]) == (512, 19)


def test_mlm_mask_rates_and_specials():
    rng = np.random.default_rng(0)
    windows = rng.integers(10, 50000, size=(200, 512))
    windows[:, 0] = 1
    inputs, labels = apply_mlm_mask(windows, 0.3, 7, np.array([1, 2, 0]), rng)
    chosen = labels != -100
    assert chosen.mean() == pytest.approx(0.3, abs=0.01)
    assert not chosen[:, 0].any()
    assert (inputs[chosen] == 7).mean() == pytest.approx(0.8, abs=0.01)
    assert (labels[chosen] == windows[chosen]).all()
    assert (inputs[~chosen] == windows[~chosen]).all()


def test_pretrain_schedule_shape():
    p = {"lr": 1.0, "warmup_frac": 0.1, "decay_frac": 0.2, "final_lr_frac": 0.02}
    assert pretrain_lr(50, 1000, p) == pytest.approx(0.5)
    assert pretrain_lr(500, 1000, p) == pytest.approx(1.0)
    assert pretrain_lr(1000, 1000, p) == pytest.approx(0.02)


def test_decision_schedule_ends_near_zero():
    assert decision_lr(999, 1000, 1.0) < 0.001


def test_rlcd_stage_gets_a_real_share_of_the_learning_rate():
    distill, rlcd = load_config("legacy/configs/poc.yaml")["decision"]["stages"]
    mass = [
        sum(decision_lr(s, stage["steps"], stage["lr"]) for s in range(stage["steps"]))
        for stage in (distill, rlcd)
    ]
    assert mass[1] / sum(mass) > 0.1


def test_validation_split_is_stable_and_about_the_right_size():
    # 5M validation tokens from a 5B budget reserves 0.2 percent of documents.
    cutoff = validation_cutoff(5_000_000, 5_000_000_000)
    assert cutoff == 20
    docs = [f"document number {i}" for i in range(50_000)]
    share = sum(is_validation(d, cutoff) for d in docs) / len(docs)
    assert share == pytest.approx(0.002, abs=0.001)
    # The same text always lands on the same side, so a restarted source cannot leak validation into training.
    assert all(is_validation(d, cutoff) == is_validation(d, cutoff) for d in docs[:100])


def test_ngrams_ignore_case_and_punctuation():
    words = " ".join(f"w{i}" for i in range(13))
    assert ngrams(words) == ngrams(words.upper().replace(" ", ", "))
    assert len(ngrams(words)) == 1
    assert ngrams(" ".join(f"w{i}" for i in range(12))) == set()


def test_teacher_temperature_recovers_overconfidence():
    rng = np.random.default_rng(0)
    rows = []
    for _ in range(3000):
        true_logits = rng.normal(size=3)
        p = np.exp(true_logits) / np.exp(true_logits).sum()
        # The teacher reports logits three times too sharp.
        rows.append((3.0 * true_logits, int(rng.choice(3, p=p))))
    assert fit_teacher_temperature(rows) == pytest.approx(3.0, abs=0.4)


def test_synthetic_families_exclude_the_eval_workflows():
    joined = " ".join(FAMILIES).lower()
    for banned in ("customer service", "invoice", "agent trace", "security incident"):
        assert banned not in joined


def test_parse_case_keeps_valid_questions_and_drops_bad_ones():
    text = """Here it is: {"state": {"a": 3}, "questions": {
        "good": {"type": "noul", "instructions": "x", "criteria": {"true": "t", "false": "f"}},
        "bad": {"type": "choice", "instructions": "x", "criteria": {"only": "one"}}}}"""
    made = parse_case(text, "family", 9)
    assert [q.id for q in made] == ["synth-9/good"]
    assert parse_case("not json at all", "family", 9) == []


def test_parse_case_survives_criteria_of_the_wrong_shape():
    # A list passes a set check for "true" and "false" but has no .get, which used to crash the whole stage.
    text = """{"state": "s", "questions": {
        "noul_list": {"type": "noul", "instructions": "x", "criteria": ["true", "false"]},
        "nested": {"type": "choice", "instructions": "x", "criteria": {"a": {"b": "c"}, "d": "e"}},
        "no_criteria": {"type": "score", "instructions": "x"},
        "not_a_schema": "hello",
        "bad_text": {"type": "score", "instructions": 3, "criteria": ["low", "high"]},
        "good": {"type": "score", "instructions": "x", "criteria": ["low", "high"]}}}"""
    assert [q.id for q in parse_case(text, "family", 1)] == ["synth-1/good"]


def test_duplicate_states_are_dropped():
    text = '{"state": "%s", "questions": {"q": {"type": "score", "instructions": "x", "criteria": ["low", "high"]}}}'
    states = ["The same state", "the  same STATE", "another state"]
    raw = [{"index": i, "family": "f", "text": text % s} for i, s in enumerate(states)]
    questions, failed, duplicates = parse_all([*raw, {"index": 3, "family": "f", "text": "no json"}])
    assert [q.case for q in questions] == ["synth-0", "synth-2"]
    assert (failed, duplicates) == (1, 1)


def test_synthetic_prompts_rarely_repeat():
    families, prompts = build_prompts(2800, random.Random(1234))
    assert len(families) == len(prompts) == 2800
    assert len(set(prompts)) > 0.98 * len(prompts)


def test_one_training_step_runs_and_changes_weights():
    torch.manual_seed(0)
    cfg = EncoderConfig(32, 48, 3, 2, vocab_size=2000, pad_token_id=0, local_attention=8)
    model = DecisionModel(cfg)
    tokenizer = FakeTokenizer()
    questions = [
        Question(
            "a",
            "f",
            "s",
            "choice",
            "first state here",
            "which one",
            [Option("x", "d1"), Option("y", "d2"), Option("z", "d3")],
            target=[0.2, 0.3, 0.5],
        ),
        Question("b", "f", "s", "noul", "second state", "is it true", [Option("no"), Option("yes")], gold=1),
        Question(
            "c",
            "f",
            "s",
            "score",
            "third",
            "how much",
            [Option("0"), Option("1"), Option("2"), Option("3")],
            target=[0.1, 0.2, 0.3, 0.4],
        ),
    ]
    batch = TrainCollator(QuestionTokenizer(tokenizer, 64), consistency=True, seed=1)(questions)
    losses = {
        "soft_weight": 1.0,
        "hard_weight": 1.0,
        "rps_weight": 1.0,
        "consistency_weight": 0.5,
        "rlcd_sigma": 1.0,
        "rlcd_samples": 4,
    }
    before = model.option_head.weight.detach().clone()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    loss, parts = training_step(model, batch, losses, 0.2, {"no_rlcd": False, "no_consistency": False})
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    assert torch.isfinite(loss)
    assert {"supervised", "rlcd", "consistency"} <= set(parts)
    assert not torch.equal(before, model.option_head.weight)


def test_snli_hypotheses_of_one_premise_share_a_case(monkeypatch):
    class Rows(list):
        def shuffle(self, seed):
            return self

        def select(self, index):
            return Rows(self[i] for i in index)

    rows = Rows(
        [
            {"premise": "A dog runs.", "hypothesis": "An animal moves.", "label": 0},
            {"premise": "A dog runs.", "hypothesis": "A cat sleeps.", "label": 2},
            {"premise": "Rain falls.", "hypothesis": "It is wet.", "label": 1},
            {"premise": "A dog runs.", "hypothesis": "skip", "label": -1},
        ]
    )
    monkeypatch.setattr(recast, "load_dataset", lambda *_, **__: rows)
    made = recast.snli(10, random.Random(0))
    assert [q.case for q in made] == ["snli-0", "snli-0", "snli-1"]
    assert len({q.id for q in made}) == 3
