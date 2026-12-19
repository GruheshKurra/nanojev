"""Decision model: the encoder plus one shared linear layer that scores each [OPT] marker."""

from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from nanojev.model import Encoder, EncoderConfig, load_ettin, load_mlm_checkpoint

# Logit given to padded option slots. Large enough that softmax puts no mass there, small enough to stay finite.
MASKED_LOGIT = -1e4


class DecisionModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.encoder = Encoder(cfg)
        self.option_head = nn.Linear(cfg.hidden_size, 1)
        # One temperature per question type, fitted on held-out data after training.
        self.register_buffer("temperature", torch.ones(3))
        nn.init.trunc_normal_(self.option_head.weight, std=cfg.initializer_range)
        nn.init.zeros_(self.option_head.bias)

    def forward(self, input_ids, attention_mask, opt_pos, opt_mask):
        hidden = self.encoder(input_ids, attention_mask)
        markers = hidden[torch.arange(hidden.shape[0], device=hidden.device)[:, None], opt_pos]
        logits = self.option_head(markers).squeeze(-1).float()
        return logits.masked_fill(~opt_mask, MASKED_LOGIT)

    def calibrated_probs(self, logits, type_ids, opt_mask):
        scaled = logits / self.temperature[type_ids][:, None]
        return F.softmax(scaled.masked_fill(~opt_mask, -torch.inf), dim=-1)


def from_backbone(spec):
    """spec is `ettin:<repo>` or `ettin:<repo>@<revision>` for a control, or a path to my own MLM checkpoint."""
    if spec.startswith("ettin:"):
        repo, _, revision = spec.removeprefix("ettin:").partition("@")
        mlm = load_ettin(repo, revision or None)
    else:
        mlm = load_mlm_checkpoint(spec)
    model = DecisionModel(mlm.cfg)
    model.encoder.load_state_dict(mlm.model.state_dict(), strict=True)
    return model


def save_decision_model(model, path, **extra):
    dest = Path(path)
    temp = dest.with_suffix(".pt.tmp")
    torch.save({"model": model.state_dict(), "encoder_config": model.encoder.cfg.to_dict(), **extra}, temp)
    temp.replace(dest)


def load_decision_model(path):
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = DecisionModel(EncoderConfig(**ckpt["encoder_config"]))
    model.load_state_dict(ckpt["model"], strict=True)
    return model


def fit_temperature(logits, target, opt_mask, steps=100):
    """Fit one temperature by minimising soft cross-entropy on held-out rows. Returns a float."""
    if (
        not logits.numel()
        or not torch.isfinite(logits).all()
        or not torch.isfinite(target).all()
        or (target < 0).any()
        or (target[~opt_mask] != 0).any()
        or not torch.allclose(target.sum(-1), torch.ones_like(target[:, 0]), atol=1e-4)
    ):
        raise ValueError("invalid calibration inputs")
    log_t = torch.zeros(1, requires_grad=True)
    optimizer = torch.optim.LBFGS([log_t], lr=0.5, max_iter=steps, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        scaled = (logits / log_t.clamp(-8, 8).exp()).masked_fill(~opt_mask, torch.finfo(logits.dtype).min)
        loss = -(target * F.log_softmax(scaled, dim=-1)).sum(-1).mean()
        loss.backward()
        return loss

    optimizer.step(closure)
    if not torch.isfinite(log_t).all():
        raise ValueError("invalid fitted temperature")
    return log_t.detach().clamp(-8, 8).exp().item()
