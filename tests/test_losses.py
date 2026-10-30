"""Losses, checked against numbers worked out by hand in docs/CODEBASE.md."""

import pytest
import torch

from decision.train import supervised_loss
from nanojev.heads import MASKED_LOGIT, fit_temperature
from nanojev.losses import ranked_probability_score, rlcd_loss, soft_cross_entropy, symmetric_kl


def test_rps_by_hand():
    # CDFs: predicted 0.2, 0.7, 1.0 and target 0, 1, 1. Gaps squared: 0.04 + 0.09 + 0, over 2 thresholds.
    probs = torch.tensor([[0.2, 0.5, 0.3]])
    target = torch.tensor([[0.0, 1.0, 0.0]])
    rps = ranked_probability_score(probs, target, torch.ones(1, 3, dtype=torch.bool))
    assert rps.item() == pytest.approx(0.065, abs=1e-6)


def test_rps_ignores_padded_slots():
    probs = torch.tensor([[0.2, 0.5, 0.3, 0.0]])
    target = torch.tensor([[0.0, 1.0, 0.0, 0.0]])
    mask = torch.tensor([[True, True, True, False]])
    assert ranked_probability_score(probs, target, mask).item() == pytest.approx(0.065, abs=1e-6)


def test_rlcd_gradient_by_hand():
    logits = torch.tensor([[0.5, -0.5]], requires_grad=True)
    target = torch.tensor([[1.0, 0.0]])
    mask = torch.ones(1, 2, dtype=torch.bool)
    is_score = torch.tensor([False])
    noise = torch.tensor([[[0.2, -0.2], [-0.2, 0.2]]])
    loss = rlcd_loss(logits, target, mask, is_score, sigma=0.5, samples=2, noise=noise).sum()
    loss.backward()
    # Rewards -0.29865 and -0.68846, advantages +0.19490 and -0.19490. Gradient = -mean(adv * eps) / sigma^2.
    assert logits.grad[0, 0].item() == pytest.approx(-0.15592, abs=1e-4)
    assert logits.grad[0, 1].item() == pytest.approx(0.15592, abs=1e-4)


def test_rlcd_pushes_towards_the_target_on_average():
    logits = torch.zeros(1, 3, requires_grad=True)
    target = torch.tensor([[0.0, 0.0, 1.0]])
    mask = torch.ones(1, 3, dtype=torch.bool)
    torch.manual_seed(5)
    rlcd_loss(logits, target, mask, torch.tensor([False]), sigma=1.0, samples=20000).sum().backward()
    assert logits.grad[0, 2] < 0 < logits.grad[0, 0]


def test_rlcd_ignores_padded_options():
    logits = torch.tensor([[0.5, -0.5, MASKED_LOGIT]], requires_grad=True)
    target = torch.tensor([[1.0, 0.0, 0.0]])
    mask = torch.tensor([[True, True, False]])
    torch.manual_seed(5)
    rlcd_loss(logits, target, mask, torch.tensor([False]), sigma=1.0, samples=16).sum().backward()
    assert logits.grad[0, 2].item() == 0.0
    assert torch.isfinite(logits.grad).all()


def test_symmetric_kl_is_zero_for_equal_and_positive_otherwise():
    mask = torch.ones(1, 2, dtype=torch.bool)
    a = torch.log(torch.tensor([[0.75, 0.25]]))
    b = torch.log(torch.tensor([[0.25, 0.75]]))
    assert symmetric_kl(a, a, mask).item() == pytest.approx(0.0)
    # 0.5 * (0.75 ln 3 + 0.25 ln(1/3)) * 2 = 0.5 ln 3
    assert symmetric_kl(a, b, mask).item() == pytest.approx(0.5493, abs=1e-3)


def test_soft_cross_entropy_with_padding_stays_finite():
    logits = torch.tensor([[1.0, 2.0, MASKED_LOGIT]])
    target = torch.tensor([[0.5, 0.5, 0.0]])
    assert torch.isfinite(soft_cross_entropy(logits, target)).all()


def test_supervised_loss_applies_only_the_labels_each_row_has():
    logits = torch.zeros(2, 2)
    batch = {
        "gold": torch.tensor([0, -1]),
        "has_soft": torch.tensor([False, True]),
        "target": torch.tensor([[1.0, 0.0], [0.5, 0.5]]),
        "type_ids": torch.tensor([1, 1]),
        "opt_mask": torch.ones(2, 2, dtype=torch.bool),
    }
    weights = {"soft_weight": 1.0, "hard_weight": 1.0, "rps_weight": 1.0}
    # Both rows are uniform predictions, so each contributes ln 2 once.
    assert supervised_loss(logits, batch, weights).item() == pytest.approx(0.6931, abs=1e-3)


def test_fit_temperature_recovers_a_known_value():
    torch.manual_seed(3)
    logits = 2.0 * torch.randn(4000, 3)
    probs = torch.softmax(logits / 2.5, dim=-1)
    fitted = fit_temperature(logits, probs, torch.ones(4000, 3, dtype=torch.bool))
    assert fitted == pytest.approx(2.5, abs=0.02)
