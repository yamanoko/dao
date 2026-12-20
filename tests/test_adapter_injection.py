from __future__ import annotations

import torch
import torch.nn as nn

from diffusion_ao.model.adapter import ActivationAdapter
from diffusion_ao.model.injection import EPS, Injector, norm_matched, resolve_decoder_layer


def test_adapter_shapes_and_mask():
    ad = ActivationAdapter(d_act=8, d_model=32)
    acts = torch.randn(2, 16, 8)
    mask = torch.ones(2, 16, dtype=torch.bool)
    mask[0, -4:] = False
    v = ad(acts, mask)
    assert v.shape == (2, 16, 32)
    assert torch.all(v[0, -4:] == 0)  # masked positions are zero
    assert not torch.all(v[0, 0] == 0)


def test_adapter_is_linear_only():
    """Has no parameters besides the linear projection (no position/layer/sigma/stream embeddings)."""
    ad = ActivationAdapter(d_act=8, d_model=32)
    names = {n for n, _ in ad.named_parameters()}
    assert names == {"proj.weight", "proj.bias"}


def test_norm_matched_add():
    h = torch.randn(5, 8)
    v = torch.randn(5, 8) * 100  # normalized even when scales differ widely
    out = norm_matched(h, v, "add_norm_matched")
    delta = out - h
    # the added vector's norm matches the norm of h at each position
    assert torch.allclose(delta.norm(dim=-1), h.norm(dim=-1), rtol=1e-3)


def test_norm_matched_replace():
    h = torch.randn(5, 8)
    v = torch.randn(5, 8)
    out = norm_matched(h, v, "replace")
    assert torch.allclose(out.norm(dim=-1), h.norm(dim=-1), rtol=1e-3)
    # direction matches v
    cos = (out * v).sum(-1) / (out.norm(dim=-1) * v.norm(dim=-1) + EPS)
    assert torch.all(cos > 0.99)


def test_norm_matched_returns_h_dtype():
    """Under CUDA autocast (bf16) the norm is promoted to fp32, so norm_matched
    must always return h's dtype for any input dtype combination (needed for index put)."""
    for mode in ("add_norm_matched", "replace"):
        h_bf16 = torch.randn(5, 8).to(torch.bfloat16)
        v_fp32 = torch.randn(5, 8)
        assert norm_matched(h_bf16, v_fp32, mode).dtype == torch.bfloat16
        assert norm_matched(h_bf16.float(), v_fp32, mode).dtype == torch.float32


def test_injector_bf16_hidden_fp32_vectors():
    """Injecting fp32 adapter output into a bf16 hidden state does not fail on dtype mismatch."""
    layer = nn.Linear(8, 8).to(torch.bfloat16)
    inj = Injector(layer, mode="add_norm_matched")
    vectors = torch.randn(1, 2, 8, dtype=torch.float32)
    inj.set(torch.tensor([[1, 3]]), vectors)
    h = torch.randn(1, 6, 8, dtype=torch.bfloat16)
    out = layer(h)
    assert out.dtype == torch.bfloat16
    inj.remove()


def test_injector_modifies_and_backprops():
    layer = nn.Linear(8, 8)
    inj = Injector(layer, mode="add_norm_matched")
    adapter = nn.Linear(4, 8)

    h = torch.randn(2, 6, 8)
    raw = torch.randn(2, 3, 4)
    vectors = adapter(raw)
    positions = torch.tensor([[1, 2, 3], [0, 1, -1]])  # -1 is padding
    inj.set(positions, vectors)
    out = layer(h)

    # output differs from the no-injection case
    inj.clear()
    out_plain = layer(h)
    assert not torch.allclose(out, out_plain)

    # gradients reach the adapter (checks there is no detach)
    inj.set(positions, vectors)
    loss = layer(h).pow(2).sum()
    loss.backward()
    assert adapter.weight.grad is not None
    assert torch.isfinite(adapter.weight.grad).all()
    inj.remove()


def test_injector_skips_decode_step():
    layer = nn.Linear(8, 8)
    inj = Injector(layer, mode="add_norm_matched")
    vectors = torch.randn(1, 2, 8)
    inj.set(torch.tensor([[0, 1]]), vectors)
    h1 = torch.randn(1, 1, 8)  # seq_len=1 (a generation decode step)
    out = layer(h1)
    assert torch.allclose(out, layer.forward(h1))  # not injected
    inj.remove()


def test_resolve_decoder_layer():
    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList([nn.Linear(4, 4) for _ in range(12)])

    class Wrap(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = Block()

    m = Wrap()
    assert resolve_decoder_layer(m, 1) is m.model.layers[1]
    assert resolve_decoder_layer(m, 11) is m.model.layers[11]
