"""Input format, with a small fake tokenizer so no download is needed."""

import random

import pytest
import torch

from nanojev.format import (
    Option,
    Question,
    QuestionTokenizer,
    TrainCollator,
    collate,
    gold_to_target,
    perturb_options,
    question_from_schema,
)


class FakeTokenizer:
    """One token per whitespace-separated word. Ids 10+ are words; the specials are below 10."""

    cls_token_id, sep_token_id, pad_token_id, opt = 1, 2, 0, 3

    def __init__(self):
        self.vocab = {}

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [self.vocab.setdefault(w, 10 + len(self.vocab)) for w in text.split()]}

    def convert_tokens_to_ids(self, token):
        return self.opt


def make_question(n=3, qtype="choice", **kwargs):
    options = [Option(f"label{i}", f"description {i}") for i in range(n)]
    return Question("q1", "family", "test", qtype, "the state text", "which one", options, **kwargs)


def test_token_layout():
    qtok = QuestionTokenizer(FakeTokenizer(), max_len=64)
    encoded = qtok.encode(make_question(n=2))
    ids, positions = encoded["input_ids"], encoded["opt_pos"]
    assert ids[0] == 1 and ids[-1] == 2
    assert ids.count(2) == 3
    assert [ids[p] for p in positions] == [3, 3]
    assert len(positions) == 2


def test_every_option_keeps_a_marker_when_the_state_is_truncated():
    qtok = QuestionTokenizer(FakeTokenizer(), max_len=64)
    long_state = make_question(n=5)
    long_state.state = " ".join(f"w{i}" for i in range(500))
    encoded = qtok.encode(long_state)
    assert len(encoded["input_ids"]) <= 64
    assert len(encoded["opt_pos"]) == 5


def test_too_many_options_raises():
    qtok = QuestionTokenizer(FakeTokenizer(), max_len=40)
    with pytest.raises(ValueError):
        qtok.encode(make_question(n=30))


def test_shared_budget_truncates_option_text():
    question = make_question(n=2)
    question.options = [Option("a " * 20), Option("b " * 20)]
    qtok = QuestionTokenizer(FakeTokenizer(), max_len=128, option_budget=8)
    encoded = qtok.encode(question)
    assert encoded["opt_pos"][1] - encoded["opt_pos"][0] == 5


def test_noul_gold_true_false_maps_to_no_yes():
    schema = {"type": "noul", "instructions": "x", "criteria": {"true": "holds", "false": "fails"}}
    q = question_from_schema("id", "f", "s", {"a": 3}, schema)
    assert [o.name for o in q.options] == ["no", "yes"]
    assert [o.description for o in q.options] == ["fails", "holds"]
    assert gold_to_target(q, {"false": 0.25, "true": 0.75}) == [0.25, 0.75]


def test_score_options_use_level_indices_in_order():
    schema = {"type": "score", "instructions": "x", "criteria": ["low", "mid", "high"]}
    q = question_from_schema("id", "f", "s", "state", schema)
    assert [o.name for o in q.options] == ["0", "1", "2"]
    assert gold_to_target(q, {"0": 0.5, "1": 0.25, "2": 0.25}) == [0.5, 0.25, 0.25]


def test_perturb_maps_back_to_the_original_option():
    q = make_question(n=4, target=[0.1, 0.2, 0.3, 0.4], gold=3)
    view, perm = perturb_options(q, random.Random(7))
    assert sorted(perm) == [0, 1, 2, 3] and perm != [0, 1, 2, 3]
    for position, original in enumerate(perm):
        assert view.options[position].description == q.options[original].description
        assert view.target[position] == q.target[original]
    assert perm[view.gold] == q.gold
    assert all(o.name.startswith("option ") for o in view.options)


def test_score_questions_are_never_perturbed():
    view, perm = perturb_options(make_question(n=4, qtype="score", target=[0.25] * 4), random.Random(7))
    assert view is None and perm is None


def test_collate_pads_and_masks():
    questions = [make_question(n=2, gold=1), make_question(n=4, target=[0.25] * 4)]
    batch = collate(questions, QuestionTokenizer(FakeTokenizer(), max_len=64))
    assert batch["opt_mask"].tolist() == [[True, True, False, False], [True, True, True, True]]
    assert batch["target"][0].tolist() == [0.0, 1.0, 0.0, 0.0]
    assert batch["gold"].tolist() == [1, -1]
    assert batch["has_soft"].tolist() == [False, True]


def test_inverse_recovers_original_order():
    questions = [make_question(n=3, gold=0), make_question(n=2, gold=1)]
    batch = TrainCollator(QuestionTokenizer(FakeTokenizer(), max_len=64), consistency=True, seed=5)(questions)
    # The view's target, read through `inverse`, must equal the original target.
    recovered = batch["view"]["target"].gather(1, batch["inverse"])
    assert torch.equal(recovered, batch["target"][batch["view_index"]][:, : recovered.shape[1]])
