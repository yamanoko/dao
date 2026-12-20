"""Component decomposition of FLUX.2 blocks (the FLUX.2 counterpart of `components.py`).

Follows diffusers 0.39 `Flux2TransformerBlock` / `Flux2SingleTransformerBlock` / `Flux2AttnProcessor` /
`Flux2ParallelSelfAttnProcessor`. Modulations depend only on the timestep (`dm/flux2.Ctx`), no Linear has a bias.

Double-stream block (separate image / text weights, like SD3):

    n1 = (1 + scale_msa) * norm1(h) + shift_msa ;  ne likewise for the text stream
    q, k, v = [txt; img] projections, qk RMSNorm, RoPE on q and k
    h = h + gate_msa * to_out(attention output of the image queries)
    -- site "mid"
    h = h + gate_mlp * ff((1 + scale_mlp) * norm2(h) + shift_mlp)
    -- site "out"

Single-stream block (one stream [txt; img], attention and MLP in parallel, fused projections):

    x = [e; h];  n = (1 + scale) * norm(x) + shift
    [qkv | mlp_in] = to_qkv_mlp_proj(n);  a = attention(q, k, v);  m = SwiGLU(mlp_in)
    x = x + gate * to_out([a | m])           (to_out columns: first inner_dim = attention, rest = MLP)
    -- sites "mid" and "out" coincide (attention and MLP both write here)

Components are the writes to the *image tokens*: per head h and key path (txt / img tokens)
`gate * W_O^{(h)} z_h^{path}`, and the MLP write. As in `components.py` the decomposition uses an explicit fp32
softmax; the difference to the real write is kept as `attn_resid`.
"""
from __future__ import annotations

import torch

from ..dm.flux2 import Ctx


def _split_mod(mod: torch.Tensor, sets: int):
    from diffusers.models.transformers.transformer_flux2 import Flux2Modulation

    return Flux2Modulation.split(mod, sets)


def is_single(block) -> bool:
    return hasattr(getattr(block, "attn", None), "to_qkv_mlp_proj")


def _linear_weight(mod) -> torch.Tensor:
    lin = mod[0] if isinstance(mod, torch.nn.ModuleList) else mod
    return getattr(lin, "base_layer", lin).weight         # PEFT-wrapped layers keep the base weight


def out_weight(attn) -> torch.Tensor:
    """Out-projection columns of the attention heads [D, H*d] (fp32)."""
    return _linear_weight(attn.to_out)[:, : attn.inner_dim].float()


def mlp_out_weight(attn) -> torch.Tensor:
    """Out-projection columns of the MLP of a single-stream block [D, mlp_hidden] (fp32)."""
    return _linear_weight(attn.to_out)[:, attn.inner_dim:].float()


def _rope(x: torch.Tensor, rotary) -> torch.Tensor:
    from diffusers.models.embeddings import apply_rotary_emb

    return apply_rotary_emb(x, rotary, sequence_dim=1)


# ---- forward with probes -----------------------------------------------------------------------------------


def block_forward(block, h: torch.Tensor, e: torch.Tensor, ctx: Ctx, mid_probe: torch.Tensor | None = None,
                  out_probe: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Same ops in the same order as the diffusers block (bit-identical without probes); returns (e, h)."""
    if is_single(block):
        n_txt = e.shape[1]
        x = torch.cat([e, h], dim=1)
        shift, scale, gate = _split_mod(ctx.mod_single, 1)[0]
        n = (1 + scale) * block.norm(x) + shift
        a = block.attn(hidden_states=n, image_rotary_emb=ctx.rotary)
        x = x + gate * a
        e, h = x[:, :n_txt], x[:, n_txt:]
        if mid_probe is not None:
            h = h + mid_probe.to(h.dtype)
        if out_probe is not None:
            h = h + out_probe.to(h.dtype)
        return e, h
    (shift_msa, scale_msa, gate_msa), (shift_mlp, scale_mlp, gate_mlp) = _split_mod(ctx.mod_img, 2)
    (c_shift_msa, c_scale_msa, c_gate_msa), (c_shift_mlp, c_scale_mlp, c_gate_mlp) = _split_mod(ctx.mod_txt, 2)
    n1 = (1 + scale_msa) * block.norm1(h) + shift_msa
    ne = (1 + c_scale_msa) * block.norm1_context(e) + c_shift_msa
    attn_out, ctx_out = block.attn(hidden_states=n1, encoder_hidden_states=ne, image_rotary_emb=ctx.rotary)
    h = h + gate_msa * attn_out
    if mid_probe is not None:
        h = h + mid_probe.to(h.dtype)
    nh = block.norm2(h) * (1 + scale_mlp) + shift_mlp
    h = h + gate_mlp * block.ff(nh)
    if out_probe is not None:
        h = h + out_probe.to(h.dtype)
    e = e + c_gate_msa * ctx_out
    ne2 = block.norm2_context(e) * (1 + c_scale_mlp) + c_shift_mlp
    e = e + c_gate_mlp * block.ff_context(ne2)
    return e, h


# ---- attention decomposition -------------------------------------------------------------------------------


def attention_inputs(block, h: torch.Tensor, e: torch.Tensor, ctx: Ctx):
    """(attention input(s), gate [B, D]) of a block: double -> ((n1, ne), gate_msa); single -> ((n, None), gate)."""
    if is_single(block):
        shift, scale, gate = _split_mod(ctx.mod_single, 1)[0]
        n = (1 + scale) * block.norm(torch.cat([e, h], dim=1)) + shift
        return (n, None), gate[:, 0] if gate.dim() == 3 else gate
    (shift_msa, scale_msa, gate_msa), _ = _split_mod(ctx.mod_img, 2)
    (c_shift_msa, c_scale_msa, _), _ = _split_mod(ctx.mod_txt, 2)
    n1 = (1 + scale_msa) * block.norm1(h) + shift_msa
    ne = (1 + c_scale_msa) * block.norm1_context(e) + c_shift_msa
    return (n1, ne), gate_msa[:, 0] if gate_msa.dim() == 3 else gate_msa


def attention_parts(attn, x: torch.Tensor, ctx_txt: torch.Tensor | None, rotary, n_txt: int,
                    head_idx: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Attention output of the image-token queries (before out-proj) split by key path (fp32).

    Double block: x = n1 (image tokens), ctx_txt = ne (text tokens). Single block: x = n over [txt; img] and
    ctx_txt None. Returns (z_img, z_txt), each [B, H, N_img, d] (H = len(head_idx) if given). z_img + z_txt
    through the head columns of to_out reproduces the image-token attention write up to SDPA rounding.
    """
    heads = attn.heads
    if ctx_txt is None:                                    # single-stream block (fused projection)
        inner = attn.inner_dim
        qkv = attn.to_qkv_mlp_proj(x)[..., : 3 * inner]
        q, k, v = qkv.chunk(3, dim=-1)
        q, k, v = (t.unflatten(-1, (heads, -1)) for t in (q, k, v))
        q, k = attn.norm_q(q), attn.norm_k(k)
    else:
        q = attn.norm_q(attn.to_q(x).unflatten(-1, (heads, -1)))
        k = attn.norm_k(attn.to_k(x).unflatten(-1, (heads, -1)))
        v = attn.to_v(x).unflatten(-1, (heads, -1))
        eq = attn.norm_added_q(attn.add_q_proj(ctx_txt).unflatten(-1, (heads, -1)))
        ek = attn.norm_added_k(attn.add_k_proj(ctx_txt).unflatten(-1, (heads, -1)))
        ev = attn.add_v_proj(ctx_txt).unflatten(-1, (heads, -1))
        q, k, v = torch.cat([eq, q], dim=1), torch.cat([ek, k], dim=1), torch.cat([ev, v], dim=1)
    q, k = _rope(q, rotary), _rope(k, rotary)
    q = q[:, n_txt:]                                       # image-token queries only
    if head_idx is not None:
        q, k, v = q[:, :, head_idx], k[:, :, head_idx], v[:, :, head_idx]
    qf, kf, vf = (t.transpose(1, 2).float() for t in (q, k, v))      # [B, H, S, d]
    probs = torch.softmax(qf @ kf.transpose(-1, -2) * (qf.shape[-1] ** -0.5), dim=-1)
    z_txt = probs[..., :n_txt] @ vf[:, :, :n_txt]
    z_img = probs[..., n_txt:] @ vf[:, :, n_txt:]
    return z_img, z_txt


def project(z: torch.Tensor, attn) -> torch.Tensor:
    """concat_h z [B, H, N, d] through the head columns of to_out (fp32) -> [B, N, D]."""
    b, hh, n, d = z.shape
    return z.transpose(1, 2).reshape(b, n, hh * d) @ out_weight(attn).t()


def single_mlp_hidden(attn, n: torch.Tensor) -> torch.Tensor:
    """SwiGLU MLP hidden of a single-stream block for all tokens [B, S, mlp_hidden] (input dtype)."""
    inner = attn.inner_dim
    mlp_in = attn.to_qkv_mlp_proj(n)[..., 3 * inner:]
    return attn.mlp_act_fn(mlp_in)


@torch.no_grad()
def block_parts(block, h_in: torch.Tensor, e_in: torch.Tensor, ctx: Ctx, h_out: torch.Tensor):
    """`components.BlockParts` of a FLUX.2 block (gate2 / z2 are None: no dual attention)."""
    from .components import BlockParts

    n_txt = e_in.shape[1]
    (x, xt), gate = attention_inputs(block, h_in, e_in, ctx)
    z_img, z_txt = attention_parts(block.attn, x, xt, ctx.rotary, n_txt)
    decomposed = gate.float().unsqueeze(1) * project(z_img + z_txt, block.attn)
    if is_single(block):
        m = single_mlp_hidden(block.attn, x)[:, n_txt:]
        mlp = gate.float().unsqueeze(1) * (m.float() @ mlp_out_weight(block.attn).t())
        resid = (h_out.float() - h_in.float()) - mlp - decomposed
    else:
        attn_out, _ = block.attn(hidden_states=x, encoder_hidden_states=xt, image_rotary_emb=ctx.rotary)
        (_s, _c, gate_msa), _ = _split_mod(ctx.mod_img, 2)
        h_mid = h_in + gate_msa * attn_out
        resid = (h_mid.float() - h_in.float()) - decomposed
        mlp = h_out.float() - h_mid.float()
    return BlockParts(gate=gate.float(), gate2=None, z_img=z_img, z_txt=z_txt, z2=None, resid=resid, mlp=mlp)


__all__ = ["attention_inputs", "attention_parts", "block_forward", "block_parts", "is_single", "mlp_out_weight",
           "out_weight", "project", "single_mlp_hidden"]
