"""Decision losses. Each function returns one value per question, so callers can mask and weight them."""

import torch
import torch.nn.functional as F


def hard_cross_entropy(logits, target):
    """Per-row cross entropy without the CUDA NLLLoss reduction."""
    return -F.log_softmax(logits, dim=-1).gather(-1, target.unsqueeze(-1)).squeeze(-1)


def soft_cross_entropy(logits, target):
    return -(target * F.log_softmax(logits, dim=-1)).sum(-1)


def ranked_probability_score(probs, target, opt_mask):
    """RPS: squared gap between the two CDFs, averaged over the K-1 thresholds."""
    # Enumerate only the K-1 valid thresholds. This also avoids CUDA float
    # cumsum when deterministic algorithms are required for exact replay.
    diff = probs - target
    thresholds = opt_mask.sum(-1) - 1
    gap = torch.zeros_like(diff[..., 0])
    running = torch.zeros_like(gap)
    for j in range(diff.shape[-1] - 1):
        running = running + diff[..., j]
        gap = gap + running.square() * (j < thresholds)
    return gap / thresholds.clamp(min=1)


def brier(probs, target):
    return ((probs - target) ** 2).sum(-1)


def scoring_reward(logits, target, opt_mask, is_score):
    """Strictly proper reward: log score plus negative Brier, or negative RPS for score questions."""
    log_probs = F.log_softmax(logits, dim=-1)
    probs = log_probs.exp()
    general = (target * log_probs).sum(-1) - brier(probs, target)
    ordinal = -ranked_probability_score(probs, target, opt_mask)
    return torch.where(is_score, ordinal, general)


def noisy_objective(logits, target, opt_mask, is_score, sigma, samples, noise=None, direct=False):
    """REINFORCE over a Gaussian policy on logits, with the leave-one-out mean as baseline.

    With z' = z + eps and log pi(z') = -||z' - z||^2 / (2 sigma^2), the gradient of this loss with respect to z
    is -(reward - baseline) * eps / sigma^2, averaged over samples.
    `noise` overrides the sampled eps, which lets the unit test check that gradient by hand.
    """
    if sigma <= 0 or samples < 2:
        raise ValueError("positive sigma and at least two draws required")
    mask = opt_mask[:, None, :]
    if noise is None:
        noise = sigma * torch.randn(logits.shape[0], samples, logits.shape[1], device=logits.device)
    if noise.shape != (len(logits), samples, logits.shape[1]):
        raise ValueError("wrong noise shape")
    noise = noise.detach() * mask
    mean = logits.masked_fill(~opt_mask, -1e4)[:, None, :]
    action = mean.detach() + noise

    def expand(x):
        return x[:, None].expand(-1, action.shape[1], *x.shape[1:])

    reward = scoring_reward(
        mean + noise if direct else action, expand(target), expand(opt_mask), expand(is_score)
    )
    measured = reward.detach().mean(1)
    if direct:
        return -reward.mean(1), measured
    advantage = reward - (reward.sum(1, keepdim=True) - reward) / (samples - 1)

    log_pi = -(((action - mean) ** 2) * mask).sum(-1) / (2 * sigma**2)
    return -(advantage * log_pi).mean(dim=1), measured


def rlcd_loss(logits, target, opt_mask, is_score, sigma, samples, noise=None):
    return noisy_objective(logits, target, opt_mask, is_score, sigma, samples, noise)[0]


def symmetric_kl(log_p, log_q, opt_mask):
    p, q = log_p.exp(), log_q.exp()
    kl_pq = (p * (log_p - log_q)).masked_fill(~opt_mask, 0.0).sum(-1)
    kl_qp = (q * (log_q - log_p)).masked_fill(~opt_mask, 0.0).sum(-1)
    return 0.5 * (kl_pq + kl_qp)


def estimator_variance(logits, target, opt_mask, is_score, sigma, samples, direct, seed, repeats=32):
    """Variance across independent K-draw estimates conditional on this actual minibatch.

    Measure the unweighted per-question auxiliary gradient with respect to valid logits.
    A private generator keeps the training noise stream unchanged.
    """
    if repeats < 2:
        raise ValueError("need repeated estimates")
    batch, k = logits.shape
    with torch.enable_grad(), torch.autocast(logits.device.type, enabled=False):
        z = logits.detach().float().repeat(repeats, 1).requires_grad_()
        generator = torch.Generator(device=z.device).manual_seed(seed)
        noise = sigma * torch.randn(repeats * batch, samples, k, device=z.device, generator=generator)
        estimates, _ = noisy_objective(
            z,
            target.repeat(repeats, 1),
            opt_mask.repeat(repeats, 1),
            is_score.repeat(repeats),
            sigma,
            samples,
            noise,
            direct,
        )
        g = torch.autograd.grad(estimates.sum(), z)[0].reshape(repeats, batch, k)
        if not torch.isfinite(g).all() or g[:, ~opt_mask].any():
            raise ValueError("invalid auxiliary gradient")
        return g.var(dim=0)[opt_mask].mean().item()
