"""FLUX.2 backend (dm/flux2.py, dm/ops.py) on a tiny randomly initialised Flux2Transformer2DModel (CPU, fp32)."""
from __future__ import annotations

import pytest
import torch

pytest.importorskip("diffusers")
from diffusers import Flux2Transformer2DModel  # noqa: E402

from diffusion_ao.dm import flux2, ops  # noqa: E402

N_DOUBLE, N_SINGLE, HEADS, HEAD_DIM, C, TXT_DIM, L = 2, 3, 2, 16, 8, 24, 6


def _tiny():
    torch.manual_seed(0)
    return Flux2Transformer2DModel(
        patch_size=1, in_channels=C, num_layers=N_DOUBLE, num_single_layers=N_SINGLE,
        attention_head_dim=HEAD_DIM, num_attention_heads=HEADS, joint_attention_dim=TXT_DIM,
        timestep_guidance_channels=16, axes_dims_rope=(4, 4, 4, 4), guidance_embeds=False,
    ).eval()


@pytest.fixture(scope="module")
def tr():
    return _tiny()


def _inputs(b=2, h=4, w=4):
    g = torch.Generator().manual_seed(1)
    x = torch.randn(b, C, h, w, generator=g)
    enc = torch.randn(b, L, TXT_DIM, generator=g)
    return x, enc


def test_pack_roundtrip():
    x = torch.randn(2, C, 3, 5)
    assert torch.equal(flux2.unpack(flux2.pack(x), 3, 5), x)


@torch.no_grad()
def test_block_level_forward_matches_transformer(tr):
    x, enc = _inputs()
    t = 700.0
    ref = flux2.transformer_forward(tr, x, t, enc)
    h, e, ctx = flux2.embed_inputs(tr, x, t, enc)
    for i in range(flux2.n_blocks(tr)):
        e, h = flux2.block_call(tr, i, h, e, ctx)
    out = flux2.output_head(tr, h, ctx)
    torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-5)
    # the same through dm.ops (global block list, timestep vector)
    tt, encc, pooled = ops.cond_inputs(type("P", (), {"transformer": tr})(), x, 0.7, (enc, enc, None, None))
    h, e, temb = ops.embed_inputs(tr, x, tt, encc, pooled)
    for blk in ops.blocks(tr):
        e, h = ops.block_call(blk, h, e, temb)
    torch.testing.assert_close(ops.output_head(tr, h, temb, x.shape), ref, rtol=1e-5, atol=1e-5)


@torch.no_grad()
def test_capture_matches_block_outputs(tr):
    x, enc = _inputs(b=1)
    layers = [1, 3]                    # a double and a single block
    cap = flux2.BlockCapture(tr, layers, do_cfg=True)
    cap.n_txt = L
    cap.active = True
    npe = torch.zeros_like(enc)
    flux2.predict_velocity(tr, x, 500.0, enc, npe, 4.0)
    got = cap.take()
    cap.close()
    h, e, ctx = flux2.embed_inputs(tr, x, 500.0, enc)
    for i in range(max(layers) + 1):
        e, h = flux2.block_call(tr, i, h, e, ctx)
        if i in layers:
            torch.testing.assert_close(got[i].float(), h.to(torch.bfloat16).float(), rtol=0, atol=0)


@torch.no_grad()
def test_batched_cfg_equals_two_calls(tr):
    x, enc = _inputs()
    npe = torch.randn(1, L, TXT_DIM)
    a = flux2.predict_velocity(tr, x, 300.0, enc, npe, 3.0, batch_cfg=True)
    b = flux2.predict_velocity(tr, x, 300.0, enc, npe, 3.0, batch_cfg=False)
    torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-5)


@torch.no_grad()
def test_img_hook_on_single_block_inside_full_forward(tr):
    x, enc = _inputs(b=1)
    seen = {}

    def fn(h):
        seen["h"] = h.clone()
        return h * 0                                   # zero the image tokens of block 3

    hd = ops.register_img_hook(tr, 3, fn)
    try:
        out_hooked = flux2.transformer_forward(tr, x, 400.0, enc)
    finally:
        hd.remove()
    h, e, ctx = flux2.embed_inputs(tr, x, 400.0, enc)
    for i in range(4):
        e, h = flux2.block_call(tr, i, h, e, ctx)
    torch.testing.assert_close(seen["h"], h, rtol=1e-5, atol=1e-5)
    h = h * 0
    for i in range(4, flux2.n_blocks(tr)):
        e, h = flux2.block_call(tr, i, h, e, ctx)
    torch.testing.assert_close(out_hooked, flux2.output_head(tr, h, ctx), rtol=1e-5, atol=1e-5)


def test_lora_targets_and_block_names():
    pytest.importorskip("peft")
    tr = _tiny()
    from diffusion_ao.steering.lora import add_steer_lora, remove_steer_lora

    targets = ["to_q", "to_k", "to_v", "to_out.0", "add_q_proj", "add_k_proj", "add_v_proj", "to_add_out"]
    params = add_steer_lora(tr, 2, 2, 0.0, targets, max_block=3)
    try:
        names = {n.split(".lora_")[0] for n, _ in tr.named_parameters() if "lora_" in n}
        blocks = {ops.block_index_from_name(n, tr) for n in names}
        assert blocks == {0, 1, 2, 3}
        assert any(n.startswith("single_transformer_blocks.1.attn.to_qkv_mlp_proj") for n in names)
        assert not any(n.startswith("single_transformer_blocks.2.") for n in names)
        assert sum(n.startswith("transformer_blocks.0.attn.") for n in names) == 8
        assert params
    finally:
        remove_steer_lora(tr)
        for p in tr.parameters():
            p.requires_grad_(False)


# ---- component decomposition (block_roles/flux_components.py) ------------------------------------------------


@torch.no_grad()
def test_flux_block_forward_matches_block_call(tr):
    from diffusion_ao.block_roles.components import block_forward

    x, enc = _inputs()
    h, e, ctx = flux2.embed_inputs(tr, x, 600.0, enc)
    for blk in ops.blocks(tr):
        e1, h1 = ops.block_call(blk, h, e, ctx)
        e2, h2 = block_forward(blk, h, e, ctx)
        assert torch.equal(h1, h2) and torch.equal(e1, e2)
        h, e = h1, e1


@torch.no_grad()
def test_flux_parts_sum_to_block_write(tr):
    from diffusion_ao.block_roles.components import _project, block_dots, block_parts, block_total

    x, enc = _inputs(b=1)
    h, e, ctx = flux2.embed_inputs(tr, x, 650.0, enc)
    for i, blk in enumerate(ops.blocks(tr)):
        e2, h2 = ops.block_call(blk, h, e, ctx)
        p = block_parts(blk, h, e, ctx, h2)
        attn = p.gate.unsqueeze(1) * _project(p.z_img + p.z_txt, blk.attn)
        total = attn + p.resid + p.mlp
        torch.testing.assert_close(total, (h2 - h).float(), rtol=1e-4, atol=1e-5)
        assert float(p.resid.norm()) < 1e-3 * float(attn.norm()) + 1e-6   # fp32 tiny model: decomposition ~ exact
        g = torch.randn(3, *h.shape[1:])
        d = block_dots(p, blk, g, g)
        ref = torch.einsum("bnd,qnd->q", (h2 - h).float(), g)
        torch.testing.assert_close(block_total(d), ref, rtol=1e-4, atol=1e-4)
        h, e = h2, e2


def test_flux_probed_forward_gradients(tr):
    from diffusion_ao.block_roles.trace import Inputs, probed_forward, zero_probe

    x, enc = _inputs(b=1)
    pipe = type("P", (), {"transformer": tr})()
    z = torch.zeros(1, 1)
    inp = Inputs.from_state(pipe, x, 0.6, (enc, enc, z, z))
    like = flux2.embed_inputs(tr, x, 600.0, enc)[0]
    mids = [zero_probe(like, 1) for _ in range(4)]
    outs = [zero_probe(like, 1) for _ in range(4)]
    h = probed_forward(tr, inp, 3, None, mids, outs, use_checkpoint=True)
    g = torch.autograd.grad(h.square().sum(), [*mids, *outs])
    assert all(t is not None and float(t.abs().sum()) > 0 for t in g)
    # single block 3: mid and out sites coincide
    torch.testing.assert_close(g[3], g[7])


# ---- component swap (minimal_pairs/swap.py FluxSwapBlock) ----------------------------------------------------


def _all_names(block: int, heads: int = HEADS, mlp: bool = True) -> list[str]:
    names = [f"b{block:02d}.attn.h{h:02d}.{p}" for h in range(heads) for p in ("txt", "img")]
    return names + ([f"b{block:02d}.mlp"] if mlp else [])


@pytest.mark.parametrize("block", [1, 3])          # double, single
@torch.no_grad()
def test_flux_swap_all_components_copies_source_write(tr, block):
    from diffusion_ao.minimal_pairs.swap import build_specs, make_swap_block

    x, enc = _inputs(b=2)
    h, e, ctx = flux2.embed_inputs(tr, x, 550.0, enc)
    for i in range(block):
        e, h = flux2.block_call(tr, i, h, e, ctx)
    e_ref, h_ref = flux2.block_call(tr, block, h, e, ctx)
    specs = build_specs([(1, (0,), "all", _all_names(block))], HEADS)
    w = make_swap_block(tr, block, specs[block], 2)
    try:
        w.active_modes = frozenset({"all"})
        tr._dao_n_txt = L
        e_sw, h_sw = flux2.block_call(tr, block, h, e, ctx)       # calls the wrapper through the block list
    finally:
        w.close()
    assert flux2.block_module(tr, block) is w.inner
    torch.testing.assert_close(h_sw[0], h_ref[0], rtol=0, atol=0)          # source row untouched
    write_src = h_ref[0] - h[0]
    torch.testing.assert_close(h_sw[1] - h[1], write_src, rtol=1e-3, atol=1e-4)
    assert w.calls == 1


@torch.no_grad()
def test_flux_swap_inside_full_forward_and_partial_selection(tr):
    """Single block inside transformer(...) (concatenated stream); swapping a subset leaves row 0 unchanged and moves
    row 1 by exactly the selected components' write difference."""
    from diffusion_ao.block_roles.components import _project, block_parts
    from diffusion_ao.minimal_pairs.swap import build_specs, make_swap_block

    x, enc = _inputs(b=2)
    blk_i = 4
    names = [f"b{blk_i:02d}.attn.h01.img", f"b{blk_i:02d}.attn.h00.txt"]
    specs = build_specs([(1, (0,), "all", names)], HEADS)
    seen = {}
    hk = ops.register_img_hook(tr, blk_i, lambda h: seen.__setitem__("ref", h.clone()))
    flux2.transformer_forward(tr, x, 450.0, enc)
    hk.remove()
    w = make_swap_block(tr, blk_i, specs[blk_i], 2)
    try:
        w.active_modes = frozenset({"all"})
        w.capture, w.capturing = True, True
        flux2.transformer_forward(tr, x, 450.0, enc)
    finally:
        w.close()
    got = w.captured
    torch.testing.assert_close(got[0], seen["ref"][0], rtol=0, atol=0)
    # expected change of row 1: (selected components of row 0) - (same components of row 1)
    h, e, ctx = flux2.embed_inputs(tr, x, 450.0, enc)
    for i in range(blk_i):
        e, h = flux2.block_call(tr, i, h, e, ctx)
    e2, h2 = flux2.block_call(tr, blk_i, h, e, ctx)
    p = block_parts(flux2.block_module(tr, blk_i), h, e, ctx, h2)
    blk = flux2.block_module(tr, blk_i)
    wr = {}
    for path, hh in (("img", 1), ("txt", 0)):
        z = (p.z_img if path == "img" else p.z_txt).clone()
        keep = torch.zeros_like(z)
        keep[:, hh] = z[:, hh]
        wr[path] = p.gate.unsqueeze(1) * _project(keep, blk.attn)
    comp = wr["img"] + wr["txt"]
    torch.testing.assert_close(got[1] - seen["ref"][1], comp[0] - comp[1], rtol=1e-3, atol=1e-4)
