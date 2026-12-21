"""Offline synthetic regression fixtures for the future approved pod job."""

import json
import random

import numpy as np
import pytest
import torch

from legacy.data.teacher_label import teacher_order
from mini import corpus as source
from mini.data import audit
from nanojev.losses import estimator_variance, hard_cross_entropy, ranked_probability_score
from nanojev.predict import decide
from pretrain.dataset import ShardWindows
from tests.test_format import FakeTokenizer, make_question
from tests.test_mini import tiny


def test_last_window_and_exact_body(tmp_path):
    file = tmp_path / "tiny.bin"
    ids = {"cls": 1, "sep": 2, "pad": 0, "mask": 3}

    def sample(size):
        np.arange(10, 10 + size, dtype=np.uint16).tofile(file)
        return next(iter(ShardWindows([file], 6, 100, 0, ids, 17)))[0]

    assert set(sample(4)[:, 1].tolist()) == {10}
    assert set(sample(5)[:, 1].tolist()) == {10, 11}
    with pytest.raises(ValueError):
        sample(3)


def test_worker_cursor_after_interruption(tmp_path):
    file = tmp_path / "stream.bin"
    np.arange(10, 500, dtype=np.uint16).tofile(file)
    args = ([file], 32, 8, 0.3, {"cls": 1, "sep": 2, "pad": 0, "mask": 3}, 19)
    stream = iter(ShardWindows(*args, start_step=0))
    next(stream)
    expected = next(stream)
    resumed = next(iter(ShardWindows(*args, start_step=1)))
    assert all(torch.equal(a, b) for a, b in zip(expected, resumed, strict=True))


def test_ordinal_order_and_batch():
    assert teacher_order(make_question(4, "score"), random.Random(3)) == list(range(4))
    model = tiny()
    seen = []
    with model.register_forward_pre_hook(lambda _, args: seen.append(args[0].shape[0])):
        answer = decide(
            model,
            FakeTokenizer(),
            "A fact",
            {str(i): {"type": "noul", "instructions": "Present?"} for i in range(50)},
        )
    assert seen == [50] and len(answer) == 50


@pytest.mark.parametrize("direct", [True, False])
def test_repeated_estimates_preserve_policy_stream(direct):
    target = torch.tensor([[0.4, 0.6, 0.0], [0.1, 0.2, 0.7]])
    z = torch.tensor([[0.2, -0.2, -1e4], [0.3, -0.1, 0.2]])
    args = (z, target, target > 0, torch.tensor([False, True]), 1.0, 8, direct, 88)
    before = torch.get_rng_state()
    assert estimator_variance(*args) == estimator_variance(*args) > 0
    assert torch.equal(before, torch.get_rng_state())


def test_deterministic_objectives_match_reference():
    z = torch.tensor([[1.0, 2.0, -1e4], [0.1, 0.3, 0.7]], requires_grad=True)
    target = torch.tensor([1, 2])
    p = z.softmax(-1)
    y = torch.tensor([[0.4, 0.6, 0], [0.1, 0.2, 0.7]])
    actual = hard_cross_entropy(z, target).mean() + ranked_probability_score(p, y, y > 0).mean()
    gap = (p.cumsum(-1) - y.cumsum(-1)).square()
    expected = torch.nn.functional.cross_entropy(z, target) + (gap[0, 0] + gap[1, :2].mean()) / 2
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(
        torch.autograd.grad(actual, z, retain_graph=True)[0], torch.autograd.grad(expected, z)[0]
    )


def test_cross_field_leakage():
    a, b = make_question(2, case="a"), make_question(2, case="b")
    a.text = b.state = " ".join(str(i) for i in range(13))
    a.state = b.text = " ".join(str(i) for i in range(20, 33))
    report, _, _ = audit({"fit": [a], "val": [b]})
    assert report["val"]["state_vs_earlier_schema"]["fit"] == 1
    assert report["val"]["schema_vs_earlier_state"]["fit"] == 1


def test_passage_filter_and_private_recovery(tmp_path, monkeypatch):
    passage = " ".join(str(i) for i in range(13))
    texts = [
        "copy " + passage,
        "validation " + passage,
        "unique document",
        "unique document",
        "another clean example",
    ]

    class Stream:
        def shuffle(self, **kwargs):
            return self

        def __iter__(self):
            return iter([{"text": text} for text in texts])

    monkeypatch.setattr(source, "load_dataset", lambda *a, **kw: Stream())
    monkeypatch.setattr(
        source,
        "fingerprint",
        lambda text: ("00000000" if text.startswith("validation") else "000001ff") + text,
    )
    cfg = {
        "seed": 1,
        "pretrain": {
            "sources": [{"repo": "a", "config": "b", "weight": 1, "revision": "v"}],
            "shuffle_buffer": 5,
            "val_tokens": 5,
            "train_tokens": 6,
        },
    }
    args = (tmp_path, cfg, FakeTokenizer(), set(), set(), lambda: None)
    source.corpus(*args)
    report = json.loads((tmp_path / "corpus.json").read_text())
    stat = report["sources"]["a"]
    assert stat["duplicates_or_blank"] == stat["validation_overlap"] == 1
    assert stat["train_documents"] == 2
    monkeypatch.setattr(source, "load_dataset", lambda *a, **kw: pytest.fail("re-downloaded cached rows"))
    assert source.corpus(*args)["cached_draws"] == 5
    assert json.loads((tmp_path / "corpus.json").read_text()) == report
