"""Block component decomposition: a block forward with the same equations as diffusers (probes added at gradient
sites) and per-component dot products of the writes to the image stream.

Verified against diffusers 0.39 `JointTransformerBlock.forward` / `JointAttnProcessor2_0`:

    h = h + gate_msa * attn(n1, ne)[image side]        # q / k / v concatenated as [image, text], qk RMSNorm
    h = h + gate_msa2 * attn2(n2)                      # use_dual_attention (SD3.5 Medium blocks 0-12)
    -- site "mid" (gradients for attn / attn2 components are taken here)
    h = h + gate_mlp * ff(norm2(h)*(1 + scale_mlp) + shift_mlp)
    -- site "out" (mlp component; block output = next block's input)

With attention probabilities fixed, the image-side attention output splits linearly by head h and key path
(image tokens / text tokens):

    gate * (W_O . concat_h z_h + b_O) = sum_h sum_path gate * W_O^{(h)} z_h^{path} + gate * b_O

The dot product <write, G> is computed without materializing writes: multiply `P = (gate * G) . W_O` once and dot with
z (avoids one [N, 1536] tensor per head and path). The decomposition uses an explicit fp32 softmax while the real
forward uses bf16 SDPA; the difference is kept as component `attn_resid` so that components sum to the actual write.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

#: Component sublayers / paths (same order as npz / CSV columns)
OTHER_PARTS = ("attn_bias", "attn2_bias", "attn_resid", "mlp")
PATHS = ("txt", "img")


def _norm1(block, h: torch.Tensor, temb: torch.Tensor):
    if block.use_dual_attention:
        n1, gate_msa, shift_mlp, scale_mlp, gate_mlp, n2, gate_msa2 = block.norm1(h, emb=temb)
    else:
        n1, gate_msa, shift_mlp, scale_mlp, gate_mlp = block.norm1(h, emb=temb)
        n2 = gate_msa2 = None
    return n1, gate_msa, shift_mlp, scale_mlp, gate_mlp, n2, gate_msa2


def _norm1_context(block, e: torch.Tensor, temb: torch.Tensor):
    if block.context_pre_only:
        return block.norm1_context(e, temb), None, None, None, None
    return block.norm1_context(e, emb=temb)


def _is_flux_ctx(temb) -> bool:
    from ..dm.flux2 import Ctx

    return isinstance(temb, Ctx)


def _check_block(block) -> None:
    if getattr(block, "_chunk_size", None) is not None:
        raise ValueError("chunked feed-forward is not supported (block._chunk_size is set)")


def block_forward(block, h: torch.Tensor, e: torch.Tensor, temb: torch.Tensor,
                  mid_probe: torch.Tensor | None = None, out_probe: torch.Tensor | None = None
                  ) -> tuple[torch.Tensor | None, torch.Tensor]:
    """Same ops in the same order as `JointTransformerBlock.forward`. Returns (encoder_hidden_states, hidden_states)
    like diffusers.

    mid_probe / out_probe (zero leaf tensors, may be None) are added at sites mid / out. The gradient on a probe is the
    gradient at that site (passed from outside gradient checkpointing, so no retain_grad inside the block is needed).
    """
    if _is_flux_ctx(temb):
        from . import flux_components

        return flux_components.block_forward(block, h, e, temb, mid_probe, out_probe)
    _check_block(block)
    n1, gate_msa, shift_mlp, scale_mlp, gate_mlp, n2, gate_msa2 = _norm1(block, h, temb)
    ne, c_gate_msa, c_shift_mlp, c_scale_mlp, c_gate_mlp = _norm1_context(block, e, temb)
    attn_out, ctx_out = block.attn(hidden_states=n1, encoder_hidden_states=ne)
    h = h + gate_msa.unsqueeze(1) * attn_out
    if block.use_dual_attention:
        h = h + gate_msa2.unsqueeze(1) * block.attn2(hidden_states=n2)
    if mid_probe is not None:
        h = h + mid_probe.to(h.dtype)
    nh = block.norm2(h)
    nh = nh * (1 + scale_mlp[:, None]) + shift_mlp[:, None]
    h = h + gate_mlp.unsqueeze(1) * block.ff(nh)
    if out_probe is not None:
        h = h + out_probe.to(h.dtype)
    if block.context_pre_only:
        return None, h
    e = e + c_gate_msa.unsqueeze(1) * ctx_out
    ne2 = block.norm2_context(e)
    ne2 = ne2 * (1 + c_scale_mlp[:, None]) + c_shift_mlp[:, None]
    e = e + c_gate_mlp.unsqueeze(1) * block.ff_context(ne2)
    return e, h


def _heads(x: torch.Tensor, heads: int) -> torch.Tensor:
    b, n, _ = x.shape
    return x.view(b, n, heads, -1).transpose(1, 2)


def attention_parts(attn, x: torch.Tensor, ctx: torch.Tensor | None = None, head_idx: torch.Tensor | None = None
                    ) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Split the attention output for image-token queries (before out-proj) by key path (fp32).

    Returns (z_img, z_txt), each [B, H, N_img, d]. Passing z_img + z_txt through out-proj reproduces the image-side
    output of `JointAttnProcessor2_0` (attn2's self-attention output if ctx is None), up to bf16 SDPA rounding.
    If head_idx (head indices) is given, only those heads are computed (H in the output is their count; used for swaps).
    """
    heads = attn.heads
    q = _heads(attn.to_q(x), heads)
    k = _heads(attn.to_k(x), heads)
    v = _heads(attn.to_v(x), heads)
    if attn.norm_q is not None:
        q = attn.norm_q(q)
    if attn.norm_k is not None:
        k = attn.norm_k(k)
    n_img = x.shape[1]
    if ctx is not None:
        kc = _heads(attn.add_k_proj(ctx), heads)
        vc = _heads(attn.add_v_proj(ctx), heads)
        if attn.norm_added_k is not None:
            kc = attn.norm_added_k(kc)
        k = torch.cat([k, kc], dim=2)
        v = torch.cat([v, vc], dim=2)
    if head_idx is not None:
        q, k, v = q[:, head_idx], k[:, head_idx], v[:, head_idx]
    qf, kf, vf = q.float(), k.float(), v.float()
    probs = torch.softmax(qf @ kf.transpose(-1, -2) * (qf.shape[-1] ** -0.5), dim=-1)
    z_img = probs[..., :n_img] @ vf[:, :, :n_img]
    z_txt = probs[..., n_img:] @ vf[:, :, n_img:] if ctx is not None else None
    return z_img, z_txt


def _out_weight(attn) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Out-projection weight of the attention heads [D, H*d] and bias. A FLUX.2 single-stream block fuses the MLP
    output into the same Linear (`to_out`, input [attn | mlp]); only its attention columns are returned."""
    lin = attn.to_out[0] if isinstance(attn.to_out, torch.nn.ModuleList) else attn.to_out
    lin = getattr(lin, "base_layer", lin)                 # PEFT-wrapped layers keep the base weight
    w = lin.weight
    inner = getattr(attn, "inner_dim", w.shape[1])
    if w.shape[1] != inner:
        w = w[:, :inner]
    return w.float(), (lin.bias.float() if lin.bias is not None else None)


def _project(z: torch.Tensor, attn) -> torch.Tensor:
    """Pass concat_h z through out-proj ([B, H, N, d] -> [B, N, D], with bias, fp32)."""
    b, hh, n, d = z.shape
    w, bias = _out_weight(attn)
    y = z.transpose(1, 2).reshape(b, n, hh * d) @ w.t()
    return y + bias if bias is not None else y


@dataclass
class BlockParts:
    """Intermediates for one block and one state (clean / baseline) needed for dot products (mixed fp32 / bf16).

    Batch B is 1 (one prompt) or the number of pairs P (97 batches pairs; gradients then have the same P rows)."""
    gate: torch.Tensor                 # gate_msa [B, D]
    gate2: torch.Tensor | None         # gate_msa2 [B, D]
    z_img: torch.Tensor                # [B, H, N, d]
    z_txt: torch.Tensor                # [B, H, N, d]
    z2: torch.Tensor | None            # attn2 [B, H, N, d]
    resid: torch.Tensor                # [B, N, D] actual attention write - sum of decomposition (rounding)
    mlp: torch.Tensor                  # [B, N, D] gate_mlp * ff(...)


@torch.no_grad()
def block_parts(block, h_in: torch.Tensor, e_in: torch.Tensor, temb: torch.Tensor, h_out: torch.Tensor) -> BlockParts:
    """Image-side write components from block input (h_in, e_in, temb) and block output h_out (batch 1 or P).

    The real attention forward (bf16 SDPA) is also run and the rounding difference stored in `resid`; the MLP write is
    `h_out - h_mid` (MLP is not recomputed; h_mid is reproduced with the same ops, so it is consistent with h_out).
    FLUX.2 blocks (temb is a `dm.flux2.Ctx`) go to `flux_components.block_parts`.
    """
    if _is_flux_ctx(temb):
        from . import flux_components

        return flux_components.block_parts(block, h_in, e_in, temb, h_out)
    _check_block(block)
    n1, gate_msa, _shift, _scale, _gate_mlp, n2, gate_msa2 = _norm1(block, h_in, temb)
    ne = _norm1_context(block, e_in, temb)[0]
    attn_out, _ctx = block.attn(hidden_states=n1, encoder_hidden_states=ne)
    h_mid = h_in + gate_msa.unsqueeze(1) * attn_out
    z_img, z_txt = attention_parts(block.attn, n1, ne)
    decomposed = gate_msa.float().unsqueeze(1) * _project(z_img + z_txt, block.attn)
    z2 = None
    if block.use_dual_attention:
        h_mid = h_mid + gate_msa2.unsqueeze(1) * block.attn2(hidden_states=n2)
        z2, _ = attention_parts(block.attn2, n2, None)
        decomposed = decomposed + gate_msa2.float().unsqueeze(1) * _project(z2, block.attn2)
    resid = (h_mid.float() - h_in.float()) - decomposed
    mlp = h_out.float() - h_mid.float()
    return BlockParts(gate=gate_msa.float(), gate2=None if gate_msa2 is None else gate_msa2.float(),
                      z_img=z_img, z_txt=z_txt, z2=z2, resid=resid, mlp=mlp)


def _head_dots(z: torch.Tensor, gate: torch.Tensor, attn, g: torch.Tensor) -> torch.Tensor:
    """sum_{n,o} (gate * W_O^{(h)} z_h)[n,o] * g[q,n,o] for all heads and questions ([Q, H]).

    If the state has batch 1 (z [1, H, N, d]), dot with every row (question) of g. If state and gradient batches match
    (z [P, H, N, d], g [P, N, D]; pairs batched in 97), dot row by row.
    """
    if z.shape[0] != 1 and z.shape[0] != g.shape[0]:
        raise ValueError(f"state batch {z.shape[0]} does not match gradient batch {g.shape[0]} (must be 1 or equal)")
    w, _ = _out_weight(attn)
    hh, d = z.shape[1], z.shape[-1]
    p = (gate.unsqueeze(1) * g) @ w                     # [Q, N, H*d]
    p = p.view(p.shape[0], p.shape[1], hh, d)           # [Q, N, H, d]
    if z.shape[0] == 1:
        return torch.einsum("hnd,qnhd->qh", z[0], p)
    return torch.einsum("bhnd,bnhd->bh", z, p)


def _bias_dot(gate: torch.Tensor, attn, g: torch.Tensor) -> torch.Tensor:
    _, bias = _out_weight(attn)
    if bias is None:
        return torch.zeros(g.shape[0], device=g.device)
    return (g.sum(dim=1) * (gate * bias)).sum(dim=-1)


@dataclass
class BlockDots:
    """Dot products of one block's components with G ([Q, N, D]; Q = P when pairs are batched), before clean - baseline."""
    attn: torch.Tensor                 # [Q, H, 2] (paths txt, img)
    attn2: torch.Tensor | None         # [Q, H]
    other: torch.Tensor                # [Q, 4] (OTHER_PARTS order)


def block_dots(parts: BlockParts, block, g_mid: torch.Tensor, g_out: torch.Tensor) -> BlockDots:
    """Attention components are dotted with the site-mid gradient, mlp with the site-out gradient (for the direct effect
    both are the readout gradient)."""
    g_mid = g_mid.float()
    g_out = g_out.float()
    txt = _head_dots(parts.z_txt, parts.gate, block.attn, g_mid)
    img = _head_dots(parts.z_img, parts.gate, block.attn, g_mid)
    attn2 = None
    b2 = torch.zeros(g_mid.shape[0], device=g_mid.device)
    if parts.z2 is not None:
        attn2 = _head_dots(parts.z2, parts.gate2, block.attn2, g_mid)
        b2 = _bias_dot(parts.gate2, block.attn2, g_mid)
    other = torch.stack([
        _bias_dot(parts.gate, block.attn, g_mid),
        b2,
        (parts.resid * g_mid).sum(dim=(1, 2)),
        (parts.mlp * g_out).sum(dim=(1, 2)),
    ], dim=-1)
    return BlockDots(attn=torch.stack([txt, img], dim=-1), attn2=attn2, other=other)


@torch.no_grad()
def _head_write_diffnorm(zc: torch.Tensor, zb: torch.Tensor, gc: torch.Tensor, gb: torch.Tensor, attn,
                         chunk: int = 4) -> torch.Tensor:
    """Per-head ||gate_c * W_O^(h) z_c,h - gate_b * W_O^(h) z_b,h|| (Frobenius over tokens x dims), [H].

    z is [1, H, N, d], gate [1, D]. Writes are built `chunk` heads at a time (at most two fp32 [chunk, N, D] tensors)."""
    w, _ = _out_weight(attn)
    hh, d = zc.shape[1], zc.shape[-1]
    wv = w.view(w.shape[0], hh, d)                       # [D, H, d]
    out = []
    for st in range(0, hh, chunk):
        sl = slice(st, min(hh, st + chunk))
        yc = torch.einsum("hnd,ohd->hno", zc[0, sl].float(), wv[:, sl]) * gc[0]
        yb = torch.einsum("hnd,ohd->hno", zb[0, sl].float(), wv[:, sl]) * gb[0]
        out.append((yc - yb).flatten(1).norm(dim=1))
        del yc, yb
    return torch.cat(out)


@torch.no_grad()
def _bias_diffnorm(gc: torch.Tensor, gb: torch.Tensor, attn, n_tokens: int) -> torch.Tensor:
    _, bias = _out_weight(attn)
    if bias is None:
        return torch.zeros((), device=gc.device)
    return ((gc[0] - gb[0]) * bias).norm() * float(n_tokens) ** 0.5


@torch.no_grad()
def block_diffnorms(pc: BlockParts, pb: BlockParts, block) -> BlockDots:
    """Per-component ||w(clean) - w(baseline)|| of one block (the magnitude-based diffnorm baseline). Same layout as
    `block_dots` (attn [1, H, 2] (txt, img), attn2 [1, H], other [1, 4]). Batch 1."""
    if pc.z_img.shape[0] != 1 or pb.z_img.shape[0] != 1:
        raise ValueError("block_diffnorms requires batch-1 states")
    txt = _head_write_diffnorm(pc.z_txt, pb.z_txt, pc.gate, pb.gate, block.attn)
    img = _head_write_diffnorm(pc.z_img, pb.z_img, pc.gate, pb.gate, block.attn)
    n = pc.z_img.shape[2]
    attn2 = None
    b2 = torch.zeros((), device=txt.device)
    if pc.z2 is not None:
        attn2 = _head_write_diffnorm(pc.z2, pb.z2, pc.gate2, pb.gate2, block.attn2)[None]
        b2 = _bias_diffnorm(pc.gate2, pb.gate2, block.attn2, n)
    other = torch.stack([_bias_diffnorm(pc.gate, pb.gate, block.attn, n), b2,
                         (pc.resid - pb.resid).norm(), (pc.mlp - pb.mlp).norm()])[None]
    return BlockDots(attn=torch.stack([txt, img], dim=-1)[None], attn2=attn2, other=other)


def diff_dots(clean: BlockDots, base: BlockDots) -> BlockDots:
    """Component contribution = <clean write - baseline write, G> = clean dot - baseline dot."""
    return BlockDots(attn=clean.attn - base.attn,
                     attn2=None if clean.attn2 is None else clean.attn2 - base.attn2,
                     other=clean.other - base.other)


def block_total(d: BlockDots) -> torch.Tensor:
    """Sum over all components in a block [Q]."""
    tot = d.attn.sum(dim=(1, 2)) + d.other.sum(dim=-1)
    if d.attn2 is not None:
        tot = tot + d.attn2.sum(dim=-1)
    return tot


__all__ = ["BlockDots", "BlockParts", "OTHER_PARTS", "PATHS", "attention_parts", "block_diffnorms", "block_dots",
           "block_forward", "block_parts", "block_total", "diff_dots"]
