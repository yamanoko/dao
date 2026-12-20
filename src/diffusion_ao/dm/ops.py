"""Model-family dispatch for the code that runs the DM block by block (steering, attribution, swapping).

The SD3.5 code paths call the functions below instead of touching `transformer.transformer_blocks` or the SD3
call signature directly; for an SD3 transformer they do exactly what the code did before, for a FLUX.2
transformer they use `dm/flux2.py`. The family is detected from the module itself (a FLUX.2 transformer has
`single_transformer_blocks`, its VAE has a batch-norm `bn`), so no config has to be threaded through.

Conventions shared by both families:
- Prompt embeddings are a 4-tuple `(pe, npe, pooled, neg_pooled)` with batch first. FLUX.2 has no pooled
  embedding; its slots hold zeros of shape [B, 1] so that tuple concatenation / interpolation code works unchanged.
- Latents are spatial ([B,16,H/8,W/8] for SD3.5, [B,128,H/16,W/16] for FLUX.2).
- Blocks have one global index (FLUX.2: double-stream blocks first, then single-stream blocks).
  `block_call(blk, h, e, temb)` returns `(e, h)` like an SD3 joint block for both families; for FLUX.2 `temb` is
  the `flux2.Ctx` built by `embed_inputs`.
"""
from __future__ import annotations

import re

import torch

from . import flux2

_FLUX_BLOCK_RE = re.compile(r"(single_)?transformer_blocks\.(\d+)\.")


def is_flux2(transformer) -> bool:
    return hasattr(transformer, "single_transformer_blocks")


def is_flux2_vae(vae) -> bool:
    return getattr(vae, "bn", None) is not None


def blocks(transformer) -> list:
    if is_flux2(transformer):
        return list(transformer.transformer_blocks) + list(transformer.single_transformer_blocks)
    return list(transformer.transformer_blocks)


def n_blocks(transformer) -> int:
    return len(blocks(transformer))


def hidden_dim(transformer) -> int:
    if is_flux2(transformer):
        return flux2.hidden_dim(transformer)
    return transformer.transformer_blocks[0].attn.to_out[0].out_features


def is_single_block(blk) -> bool:
    return hasattr(getattr(blk, "attn", None), "to_qkv_mlp_proj")


def block_index_from_name(name: str, transformer) -> int | None:
    """Global block index of a parameter / module name (`transformer_blocks.3.` / `single_transformer_blocks.2.`)."""
    m = _FLUX_BLOCK_RE.search(name)
    if m is None:
        return None
    i = int(m.group(2))
    if m.group(1):
        return flux2.n_double(transformer) + i
    return i


def pooled_placeholder(batch: int, device=None, dtype=None) -> torch.Tensor:
    return torch.zeros(batch, 1, device=device, dtype=dtype)


def cond_inputs(pipe, x_t: torch.Tensor, sigma, embeds: tuple):
    """(timestep, encoder_hidden_states, pooled) of the conditional branch (time in the model's x1000 scale)."""
    pe, _npe, ppe, _nppe = embeds
    b = x_t.shape[0]
    t = torch.full((b,), float(sigma) * 1000.0, device=x_t.device, dtype=torch.float32)
    if not is_flux2(pipe.transformer):
        t = torch.full((b,), float(sigma) * pipe.scheduler.config.num_train_timesteps,
                       device=x_t.device, dtype=torch.float32)
    enc = pe.expand(b, *pe.shape[1:]) if pe.shape[0] == 1 and b != 1 else pe
    pooled = None if ppe is None else (ppe.expand(b, *ppe.shape[1:]) if ppe.shape[0] == 1 and b != 1 else ppe)
    return t, enc, pooled


def embed_inputs(transformer, x: torch.Tensor, timestep: torch.Tensor, enc: torch.Tensor, pooled):
    """Everything before the first block -> (h_img, e_txt, temb). FLUX.2: temb is a `flux2.Ctx`."""
    if is_flux2(transformer):
        return flux2.embed_inputs(transformer, x, timestep[0], enc)
    h = transformer.pos_embed(x)
    temb = transformer.time_text_embed(timestep, pooled)
    e = transformer.context_embedder(enc)
    return h, e, temb


def block_call(blk, h: torch.Tensor, e: torch.Tensor, temb):
    """Run one block on separate streams; returns (e, h)."""
    if isinstance(temb, flux2.Ctx):
        if is_single_block(blk):
            return blk(hidden_states=h, encoder_hidden_states=e, temb_mod=temb.mod_single,
                       image_rotary_emb=temb.rotary, split_hidden_states=True)
        return blk(hidden_states=h, encoder_hidden_states=e, temb_mod_img=temb.mod_img,
                   temb_mod_txt=temb.mod_txt, image_rotary_emb=temb.rotary)
    return blk(hidden_states=h, encoder_hidden_states=e, temb=temb)


def output_head(transformer, h: torch.Tensor, temb, x_shape) -> torch.Tensor:
    """Final norm + projection -> velocity in the latent's spatial layout."""
    if is_flux2(transformer):
        return flux2.output_head(transformer, h, temb)
    y = transformer.proj_out(transformer.norm_out(h, temb))
    p = transformer.config.patch_size
    b, _, hh, ww = x_shape
    hp, wp = hh // p, ww // p
    y = y.reshape(b, hp, wp, p, p, transformer.out_channels)
    return torch.einsum("nhwpqc->nchpwq", y).reshape(b, transformer.out_channels, hp * p, wp * p)


def cond_velocity(pipe, x: torch.Tensor, sigma, embeds: tuple) -> torch.Tensor:
    """Velocity of the conditional branch only (differentiable)."""
    tr = pipe.transformer
    if is_flux2(tr):
        pe = embeds[0]
        b = x.shape[0]
        enc = pe if pe.shape[0] == b else pe.expand(b, *pe.shape[1:])
        return flux2.transformer_forward(tr, x, float(sigma) * 1000.0, enc)
    pe, _npe, ppe, _nppe = embeds
    b = x.shape[0]
    st = sigma if isinstance(sigma, torch.Tensor) else torch.tensor(float(sigma))
    t = (st.to(torch.float32) * pipe.scheduler.config.num_train_timesteps).to(x.device).expand(b)
    enc = pe if pe.shape[0] == b else pe.expand(b, *pe.shape[1:])
    pooled = ppe if ppe.shape[0] == b else ppe.expand(b, *ppe.shape[1:])
    return tr(hidden_states=x, timestep=t, encoder_hidden_states=enc, pooled_projections=pooled,
              return_dict=False)[0]


def decode_tensor(vae, latents: torch.Tensor) -> torch.Tensor:
    """Differentiable VAE decoding of x0 latents -> images in [-1, 1]."""
    if is_flux2_vae(vae):
        return flux2.decode_tensor(vae, latents)
    lat = latents.to(vae.dtype) / vae.config.scaling_factor + vae.config.shift_factor
    return vae.decode(lat, return_dict=False)[0]


# ---- LoRA targets ------------------------------------------------------------------------------------

# Attention projections of a FLUX.2 single-stream block: q/k/v are fused with the MLP input
# (`to_qkv_mlp_proj`) and the attention output with the MLP output (`to_out`), so these two cover the
# attention of the block (and, unavoidably, its MLP).
FLUX_SINGLE_TARGETS = ["to_qkv_mlp_proj", "to_out"]
# SD3 joint-attention projection names that exist in a FLUX.2 double-stream block.
_DOUBLE_OK = {"to_q", "to_k", "to_v", "to_out.0", "add_q_proj", "add_k_proj", "add_v_proj", "to_add_out"}


def lora_target_regex(transformer, target_modules: list[str], max_block: int) -> str:
    """PEFT target regex (full match) for the attention linear layers of global blocks 0..max_block."""
    if max_block < 0:
        raise ValueError("max_block must be >= 0")
    mods = "|".join(re.escape(m) for m in target_modules)
    if transformer is None or not is_flux2(transformer):
        idx = "|".join(str(i) for i in range(max_block + 1))
        return rf"transformer_blocks\.({idx})\.attn\.({mods})"
    bad = [m for m in target_modules if m not in _DOUBLE_OK]
    if bad:
        raise ValueError(f"LoRA targets {bad} do not exist in FLUX.2 double-stream blocks")
    nd = flux2.n_double(transformer)
    parts = []
    dbl = [i for i in range(min(max_block, nd - 1) + 1)]
    if dbl:
        parts.append(rf"transformer_blocks\.({'|'.join(map(str, dbl))})\.attn\.({mods})")
    sgl = [i - nd for i in range(nd, max_block + 1)]
    if sgl:
        smods = "|".join(re.escape(m) for m in FLUX_SINGLE_TARGETS)
        parts.append(rf"single_transformer_blocks\.({'|'.join(map(str, sgl))})\.attn\.({smods})")
    return "|".join(f"(?:{p})" for p in parts)


# ---- hooks on block outputs ------------------------------------------------------------------------


def track_text_len(transformer) -> None:
    """Record the text length of each transformer call (needed to split a FLUX.2 single-block output)."""
    if not is_flux2(transformer) or getattr(transformer, "_dao_txt_hook", None) is not None:
        return

    def pre(module, args, kwargs):
        enc = kwargs.get("encoder_hidden_states")
        if enc is not None:
            module._dao_n_txt = enc.shape[1]

    transformer._dao_txt_hook = transformer.register_forward_pre_hook(pre, with_kwargs=True)


def split_block_output(transformer, output):
    """(txt, img, rebuild(new_img) -> output) for the output of any block.

    Tuple outputs (SD3 joint blocks, FLUX.2 double blocks, FLUX.2 single blocks called with
    split_hidden_states=True by `block_call`) are (txt, img, ...). A FLUX.2 single block called inside
    `transformer(...)` returns one [txt; img] tensor, split with the length recorded by `track_text_len`.
    """
    if isinstance(output, tuple):
        return output[0], output[1], (lambda new: (output[0], new, *output[2:]))
    n = getattr(transformer, "_dao_n_txt", None)
    if n is None:
        raise RuntimeError("text length unknown: call dm.ops.track_text_len(transformer) before the forward")
    return output[:, :n], output[:, n:], (lambda new: torch.cat([output[:, :n], new], dim=1))


def register_img_hook(transformer, layer: int, fn):
    """Forward hook on global block `layer`; fn(img [B,N,D]) returns a replacement or None (keep)."""
    track_text_len(transformer)
    blk = blocks(transformer)[layer]

    def hook(module, args, output):
        _e, h, rebuild = split_block_output(transformer, output)
        new = fn(h)
        return None if new is None else rebuild(new)

    return blk.register_forward_hook(hook)


def load_pipeline(cfg, device, dtype=None):
    """The DM pipeline of the config's family on `device` (progress bar off). dtype defaults to diffusion.dtype."""
    dtypes = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
    dtype = dtype or dtypes[cfg.diffusion.dtype]
    if cfg.diffusion.is_flux2:
        return flux2.load_pipeline(cfg.diffusion.model_id, dtype, device)
    from diffusers import StableDiffusion3Pipeline

    pipe = StableDiffusion3Pipeline.from_pretrained(cfg.diffusion.model_id, torch_dtype=dtype)
    pipe.to(device)
    pipe.set_progress_bar_config(disable=True)
    return pipe
