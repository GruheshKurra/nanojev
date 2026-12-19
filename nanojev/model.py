"""ModernBERT-shaped encoder in plain PyTorch.

State-dict keys match transformers' ModernBertForMaskedLM exactly, so Ettin weights load with no key mapping.
That is what makes the control fair: my weights and Ettin's weights run through this same code.
tests/test_model.py checks the logits against the transformers implementation.
"""

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F
from torch import nn

from nanojev.losses import hard_cross_entropy


@dataclass(frozen=True)
class EncoderConfig:
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    vocab_size: int = 50368
    global_attn_every_n_layers: int = 3
    local_attention: int = 128
    rope_theta: float = 160000.0
    pad_token_id: int = 50283
    norm_eps: float = 1e-5
    initializer_range: float = 0.02
    initializer_cutoff_factor: float = 2.0

    def to_dict(self):
        return asdict(self)


def rotate_half(x):
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


class Attention(nn.Module):
    def __init__(self, cfg, layer_id):
        super().__init__()
        self.num_heads = cfg.num_attention_heads
        self.head_dim = cfg.hidden_size // cfg.num_attention_heads
        self.is_local = layer_id % cfg.global_attn_every_n_layers != 0
        self.Wqkv = nn.Linear(cfg.hidden_size, 3 * cfg.hidden_size, bias=False)
        self.Wo = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=False)
        inv_freq = 1.0 / cfg.rope_theta ** (torch.arange(0, self.head_dim, 2).float() / self.head_dim)
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, x, global_mask, local_mask):
        batch, length, _ = x.shape
        qkv = self.Wqkv(x).view(batch, length, 3, self.num_heads, self.head_dim)
        # [batch, heads, length, head_dim] each
        q, k, v = qkv.transpose(1, 3).unbind(dim=2)

        positions = torch.arange(length, device=x.device, dtype=torch.float32)
        with torch.autocast(x.device.type, enabled=False):
            freqs = torch.outer(positions, self.inv_freq.float())
            angles = torch.cat((freqs, freqs), dim=-1)
            cos, sin = angles.cos().to(q.dtype), angles.sin().to(q.dtype)
        q = q * cos + rotate_half(q) * sin
        k = k * cos + rotate_half(k) * sin

        mask = local_mask if self.is_local else global_mask
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.Wo(out.transpose(1, 2).contiguous().view(batch, length, -1))


class MLP(nn.Module):
    """GeGLU: half of Wi's output is passed through GELU and gates the other half."""

    def __init__(self, cfg):
        super().__init__()
        self.Wi = nn.Linear(cfg.hidden_size, 2 * cfg.intermediate_size, bias=False)
        self.Wo = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)

    def forward(self, x):
        values, gate = self.Wi(x).chunk(2, dim=-1)
        return self.Wo(F.gelu(values) * gate)


class Layer(nn.Module):
    def __init__(self, cfg, layer_id):
        super().__init__()
        # The embeddings are already normalised, so layer 0 skips this norm.
        if layer_id == 0:
            self.attn_norm = nn.Identity()
        else:
            self.attn_norm = nn.LayerNorm(cfg.hidden_size, eps=cfg.norm_eps, bias=False)
        self.attn = Attention(cfg, layer_id)
        self.mlp_norm = nn.LayerNorm(cfg.hidden_size, eps=cfg.norm_eps, bias=False)
        self.mlp = MLP(cfg)

    def forward(self, x, global_mask, local_mask):
        x = x + self.attn(self.attn_norm(x), global_mask, local_mask)
        return x + self.mlp(self.mlp_norm(x))


class Embeddings(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.tok_embeddings = nn.Embedding(cfg.vocab_size, cfg.hidden_size, padding_idx=cfg.pad_token_id)
        self.norm = nn.LayerNorm(cfg.hidden_size, eps=cfg.norm_eps, bias=False)

    def forward(self, input_ids):
        return self.norm(self.tok_embeddings(input_ids))


class Encoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.embeddings = Embeddings(cfg)
        self.layers = nn.ModuleList(Layer(cfg, i) for i in range(cfg.num_hidden_layers))
        self.final_norm = nn.LayerNorm(cfg.hidden_size, eps=cfg.norm_eps, bias=False)

    def forward(self, input_ids, attention_mask=None):
        length = input_ids.shape[1]
        positions = torch.arange(length, device=input_ids.device)
        window = (positions[None, :] - positions[:, None]).abs() <= self.cfg.local_attention // 2
        if attention_mask is None:
            global_mask, local_mask = None, window[None, None]
        else:
            # Padding is hidden as a key. Padded positions still produce output, which callers ignore.
            keys = attention_mask.bool()[:, None, None, :]
            # A pad far from any real token would otherwise have nothing to attend to. That row turns NaN and
            # the NaN spreads through later layers, so every position can always see itself.
            own_position = torch.eye(length, dtype=torch.bool, device=input_ids.device)[None, None]
            global_mask, local_mask = keys, (window[None, None] & keys) | own_position

        x = self.embeddings(input_ids)
        for layer in self.layers:
            x = layer(x, global_mask, local_mask)
        return self.final_norm(x)


class PredictionHead(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.dense = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=False)
        self.norm = nn.LayerNorm(cfg.hidden_size, eps=cfg.norm_eps, bias=False)

    def forward(self, x):
        return self.norm(F.gelu(self.dense(x)))


class EncoderForMLM(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.model = Encoder(cfg)
        self.head = PredictionHead(cfg)
        self.decoder = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=True)
        init_weights(self)
        self.decoder.weight = self.model.embeddings.tok_embeddings.weight

    def forward(self, input_ids, attention_mask=None, labels=None):
        hidden = self.model(input_ids, attention_mask)
        if labels is None:
            return self.decoder(self.head(hidden))
        # Only masked positions go through the head, which saves most of the decoder's cost.
        selected = labels != -100
        logits = self.decoder(self.head(hidden[selected]))
        return hard_cross_entropy(logits.float(), labels[selected]).mean()


def init_weights(model):
    cfg = model.cfg
    in_std = cfg.initializer_range
    out_std = cfg.initializer_range / math.sqrt(2.0 * cfg.num_hidden_layers)

    def trunc(weight, std):
        cut = cfg.initializer_cutoff_factor * std
        nn.init.trunc_normal_(weight, mean=0.0, std=std, a=-cut, b=cut)

    for module in model.modules():
        if isinstance(module, Embeddings):
            trunc(module.tok_embeddings.weight, in_std)
        elif isinstance(module, MLP):
            trunc(module.Wi.weight, in_std)
            trunc(module.Wo.weight, out_std)
        elif isinstance(module, Attention):
            trunc(module.Wqkv.weight, in_std)
            trunc(module.Wo.weight, out_std)
        elif isinstance(module, PredictionHead):
            trunc(module.dense.weight, out_std)
    trunc(model.decoder.weight, out_std)
    nn.init.zeros_(model.decoder.bias)


def num_params(model):
    return sum(p.numel() for p in model.parameters())


def load_ettin(repo, revision=None):
    """Load an Ettin checkpoint into this repo's encoder."""
    from transformers import ModernBertForMaskedLM

    hf = ModernBertForMaskedLM.from_pretrained(repo, revision=revision, attn_implementation="sdpa")
    c = hf.config
    # This encoder has one rope_theta. All Ettin configs use one value, and any other backbone must fail loudly.
    if c.local_rope_theta not in (None, c.global_rope_theta):
        raise ValueError(f"{repo}: local and global rope theta differ")
    cfg = EncoderConfig(
        hidden_size=c.hidden_size,
        intermediate_size=c.intermediate_size,
        num_hidden_layers=c.num_hidden_layers,
        num_attention_heads=c.num_attention_heads,
        vocab_size=c.vocab_size,
        global_attn_every_n_layers=c.global_attn_every_n_layers,
        local_attention=c.local_attention,
        rope_theta=c.global_rope_theta,
        pad_token_id=c.pad_token_id,
        norm_eps=c.norm_eps,
        initializer_range=c.initializer_range,
        initializer_cutoff_factor=c.initializer_cutoff_factor,
    )
    model = EncoderForMLM(cfg)
    model.load_state_dict(hf.state_dict(), strict=True)
    return model


def load_mlm_checkpoint(path):
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = EncoderForMLM(EncoderConfig(**ckpt["encoder_config"]))
    model.load_state_dict(ckpt["model"], strict=True)
    return model
