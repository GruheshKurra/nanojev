"""Decision losses. Each function returns one value per question, so callers can mask and weight them."""

import torch
import torch.nn.functional as F


def soft_cross_entropy(logits, target):
    return -(target * F.log_softmax(logits, dim=-1)).sum(-1)


def ranked_probability_score(probs, target, opt_mask):
    """RPS: squared gap between the two CDFs, averaged over the K-1 thresholds."""
    gap = (probs.cumsum(-1) - target.cumsum(-1)) ** 2
    thresholds = (opt_mask.sum(-1) - 1).clamp(min=1)
    # The CDF gap is 0 at the last real option and at every padded slot, so a plain sum is correct.
    return gap.sum(-1) / thresholds


def brier(probs, target):
    return ((probs - target) ** 2).sum(-1)


def scoring_reward(logits, target, opt_mask, is_score):
    """Strictly proper reward: log score plus negative Brier, or negative RPS for score questions."""
    log_probs = F.log_softmax(logits, dim=-1)
    probs = log_probs.exp()
    general = (target * log_probs).sum(-1) - brier(probs, target)
    ordinal = -ranked_probability_score(probs, target, opt_mask)
    return torch.where(is_score, ordinal, general)


def rlcd_loss(logits, target, opt_mask, is_score, sigma, samples, noise=None):
    """REINFORCE over a Gaussian policy on logits, with the per-question sample mean as baseline.

    With z' = z + eps and log pi(z') = -||z' - z||^2 / (2 sigma^2), the gradient of this loss with respect to z
    is -(reward - baseline) * eps / sigma^2, averaged over samples.
    `noise` overrides the sampled eps, which lets the unit test check that gradient by hand.
    """
    mask = opt_mask[:, None, :]
    if noise is None:
        noise = sigma * torch.randn(logits.shape[0], samples, logits.shape[1], device=logits.device)
    noise = noise * mask
    mean = logits[:, None, :]
    action = mean.detach() + noise

    def expand(x):
        return x[:, None].expand(-1, action.shape[1], *x.shape[1:])

    with torch.no_grad():
        reward = scoring_reward(action, expand(target), expand(opt_mask), expand(is_score))
        advantage = reward - reward.mean(dim=1, keepdim=True)

    log_pi = -(((action - mean) ** 2) * mask).sum(-1) / (2 * sigma**2)
    return -(advantage * log_pi).mean(dim=1)


def symmetric_kl(log_p, log_q, opt_mask):
    p, q = log_p.exp(), log_q.exp()
    kl_pq = (p * (log_p - log_q)).masked_fill(~opt_mask, 0.0).sum(-1)
    kl_qp = (q * (log_q - log_p)).masked_fill(~opt_mask, 0.0).sum(-1)
    return 0.5 * (kl_pq + kl_qp)
