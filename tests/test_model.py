"""The encoder must match transformers' ModernBERT, and the parameter counts must match the Ettin names."""

import pytest
import torch
from transformers import ModernBertConfig, ModernBertForMaskedLM

from nanojev.model import EncoderConfig, EncoderForMLM, load_mlm_checkpoint, num_params

TINY = {"hidden_size": 64, "intermediate_size": 96, "num_hidden_layers": 4, "num_attention_heads": 4, "vocab_size": 1000}


def paired_models():
    hf_config = ModernBertConfig(
        **TINY,
        global_attn_every_n_layers=3,
        local_attention=16,
        global_rope_theta=160000.0,
        local_rope_theta=160000.0,
        pad_token_id=0,
        bos_token_id=1,
        cls_token_id=1,
        eos_token_id=2,
        sep_token_id=2,
        attention_bias=False,
        norm_bias=False,
        mlp_bias=False,
        decoder_bias=True,
        classifier_bias=False,
        reference_compile=False,
        attn_implementation="sdpa",
    )
    hf = ModernBertForMaskedLM(hf_config).eval()
    mine = EncoderForMLM(EncoderConfig(**TINY, local_attention=16, pad_token_id=0)).eval()
    mine.load_state_dict(hf.state_dict(), strict=True)
    return hf, mine


@torch.no_grad()
def test_logits_match_transformers_without_padding():
    hf, mine = paired_models()
    ids = torch.randint(3, 1000, (3, 40))
    assert torch.allclose(hf(input_ids=ids).logits, mine(ids), atol=1e-4)


@torch.no_grad()
def test_logits_match_transformers_at_real_tokens_with_padding():
    hf, mine = paired_models()
    ids = torch.randint(3, 1000, (2, 60))
    mask = torch.ones_like(ids)
    ids[0, 25:] = 0
    mask[0, 25:] = 0
    a = hf(input_ids=ids, attention_mask=mask).logits
    b = mine(ids, mask)
    assert torch.allclose(a[mask.bool()], b[mask.bool()], atol=1e-4)


@torch.no_grad()
def test_long_padding_does_not_produce_nan():
    # Pads further than the local window from any real token have no real key to attend to.
    _, mine = paired_models()
    ids = torch.randint(3, 1000, (2, 80))
    mask = torch.ones_like(ids)
    ids[0, 5:] = 0
    mask[0, 5:] = 0
    assert torch.isfinite(mine(ids, mask)).all()


@pytest.mark.parametrize(
    "hidden,intermediate,layers,heads,expected",
    [
        (256, 384, 7, 4, 16_913_600),
        (512, 768, 19, 8, 68_457_664),
        (768, 1152, 22, 12, 149_655_232),
    ],
)
def test_parameter_counts_match_ettin_sizes(hidden, intermediate, layers, heads, expected):
    cfg = EncoderConfig(hidden, intermediate, layers, heads)
    assert num_params(EncoderForMLM(cfg)) == expected


def test_decoder_is_tied_to_embeddings():
    _, mine = paired_models()
    assert mine.decoder.weight is mine.model.embeddings.tok_embeddings.weight


def test_checkpoint_round_trip_keeps_weights_and_tie(tmp_path):
    _, mine = paired_models()
    path = tmp_path / "ckpt.pt"
    torch.save({"model": mine.state_dict(), "encoder_config": mine.cfg.to_dict()}, path)
    loaded = load_mlm_checkpoint(path)
    assert loaded.decoder.weight is loaded.model.embeddings.tok_embeddings.weight
    assert torch.equal(loaded.head.dense.weight, mine.head.dense.weight)


def test_mlm_loss_uses_only_labelled_positions():
    _, mine = paired_models()
    ids = torch.randint(3, 1000, (2, 20))
    labels = torch.full_like(ids, -100)
    labels[0, 3] = 7
    loss = mine(ids, labels=labels)
    with torch.no_grad():
        logits = mine(ids)
    expected = torch.nn.functional.cross_entropy(logits[0, 3][None], torch.tensor([7]))
    assert loss.item() == pytest.approx(expected.item(), abs=1e-5)
