"""Metrics, checked against small hand-worked inputs."""

import pytest

from nanojev.metrics import auroc, bootstrap_accuracy, ece, score_mae, score_one, summarise
from nanojev.predict import _confidence


def test_score_one_by_hand():
    row = score_one([0.5, 0.25, 0.25], [0.25, 0.5, 0.25])
    assert row["correct"] is False
    assert row["brier"] == pytest.approx(0.125)
    # 0.25 ln(0.25/0.5) + 0.5 ln(0.5/0.25) + 0 = 0.25 ln 2
    assert row["kl"] == pytest.approx(0.1733, abs=1e-3)
    assert row["confidence"] == 0.5
    assert row["soft"] == pytest.approx(0.75)


def test_ties_go_to_the_first_option_like_the_official_scorer():
    assert score_one([0.5, 0.5], [0.75, 0.25])["correct"] is True
    assert score_one([0.5, 0.5], [0.25, 0.75])["correct"] is False
    # A tied gold also resolves to its first option.
    assert score_one([0.25, 0.75], [0.5, 0.5])["correct"] is False


def test_ece_by_hand():
    # Bin 9: half the rows, accuracy 0.5, confidence 0.95. Bin 5: half the rows, accuracy 1, confidence 0.55.
    assert ece([1, 0, 1, 1], [0.95, 0.95, 0.55, 0.55]) == pytest.approx(0.45)


def test_summarise_empty_and_full():
    assert summarise([]) == {"n": 0}
    result = summarise([score_one([0.75, 0.25], [1.0, 0.0])])
    assert result["accuracy"] == 1.0 and result["n"] == 1


def test_score_mae():
    assert score_mae([0.5, 0.5, 0.0], [0.0, 0.5, 0.5]) == pytest.approx(1.0)


def test_auroc():
    assert auroc([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8]) == pytest.approx(0.75)
    assert auroc([0, 1], [0.5, 0.5]) == pytest.approx(0.5)


def test_bootstrap_interval_contains_the_mean():
    rows = [{"correct": i % 3 != 0} for i in range(300)]
    cases = [i // 5 for i in range(300)]
    interval = bootstrap_accuracy(rows, cases)
    assert interval["low"] < 2 / 3 < interval["high"]


def test_confidence_matches_the_typed_decisions_gold():
    # Values from the gold column of customer_service_000000.
    assert _confidence([0.5, 0.023333, 0.336667, 0.04, 0.1]) == pytest.approx(0.375)
    assert _confidence([0.533333, 0.466667]) == pytest.approx(0.066667, abs=1e-5)
