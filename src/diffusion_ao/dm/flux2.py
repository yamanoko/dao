"""FLUX.2 [klein] backend: sampling, block-level forward and activation capture.

Pipeline behaviour this module follows (diffusers 0.39, `pipeline_flux2_klein.py`, `transformer_flux2.py`):
- Latents. The pipeline draws noise of shape [B, 4*C_vae, H/16, W/16] and packs it to tokens
  [B, H/16*W/16, 4*C_vae] in raster order. This module keeps the latent in the
  *spatial* form [B, 128, h, w] everywhere (so x0 = x_t - sigma*v, interpolation and the Euler step
  are elementwise exactly as for SD3) and packs / unpacks only around the transformer call.
- Schedule. FlowMatchEulerDiscreteScheduler with dynamic shifting: sigmas = linspace(1, 1/N, N)
  shifted with mu = compute_empirical_mu(image_seq_len, N). `scheduler.sigmas` has N+1 entries
  (ending in 0); `scheduler.timesteps` = sigmas * 1000.
- Timestep. The pipeline passes `t.expand(B).to(latent dtype) / 1000` and the transformer multiplies
  by 1000 again; `predict_velocity` reproduces this exactly.
- CFG. The pipeline runs cond and uncond as two transformer calls and combines
  `neg + g * (cond - neg)`. Here both halves go through one call as a batch [uncond; cond]
  (same math; only batched-kernel rounding can differ).
- Text. Qwen3 hidden states of layers (9, 18, 27) concatenated, always padded to
  `max_sequence_length` and *not* masked in the DiT, so every prompt has the same length
  and the empty negative prompt is shared.
- Blocks. `transformer_blocks` (double-stream, return (txt, img)) followed by
  `single_transformer_blocks` (one stream [txt; img] after the doubles). One *global* block index
  covers both: 0..n_double-1 are double blocks, n_double.. are single blocks. The "img" activation of
  a block is the image-token part of its output residual stream.
- No Linear in the transformer has a bias.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from PIL import Image

FAMILY = "flux2"


# ---- loading / geometry --------------------------------------------------------------------


def load_pipeline(model_id: str, dtype: torch.dtype, device):
    from diffusers import Flux2KleinPipeline

    pipe = Flux2KleinPipeline.from_pretrained(model_id, torch_dtype=dtype)
    pipe.to(device)
    pipe.set_progress_bar_config(disable=True)
    return pipe


def token_grid(pipe, resolution: int) -> int:
    """Side of the image-token grid (resolution / 16)."""
    return int(resolution) // (pipe.vae_scale_factor * 2)


def n_double(transformer) -> int:
    return len(transformer.transformer_blocks)


def n_blocks(transformer) -> int:
    return len(transformer.transformer_blocks) + len(transformer.single_transformer_blocks)


def is_single(transformer, block: int) -> bool:
    return block >= n_double(transformer)


def block_module(transformer, block: int):
    nd = n_double(transformer)
    if not 0 <= block < n_blocks(transformer):
        raise ValueError(f"nonexistent block index {block} (0..{n_blocks(transformer) - 1})")
    return transformer.transformer_blocks[block] if block < nd else transformer.single_transformer_blocks[block - nd]


def hidden_dim(transformer) -> int:
    return transformer.config.num_attention_heads * transformer.config.attention_head_dim


def pack(x: torch.Tensor) -> torch.Tensor:
    """[B, C, h, w] -> [B, h*w, C] (raster order, = Flux2KleinPipeline._pack_latents)."""
    b, c, h, w = x.shape
    return x.reshape(b, c, h * w).permute(0, 2, 1)


def unpack(t: torch.Tensor, h: int, w: int) -> torch.Tensor:
    """[B, h*w, C] -> [B, C, h, w] (inverse of pack; = _unpack_latents_with_ids for raster ids)."""
    b, n, c = t.shape
    return t.permute(0, 2, 1).reshape(b, c, h, w)


def latent_ids(h: int, w: int, device) -> torch.Tensor:
    """[h*w, 4] position ids (T=0, H, W, L=0) as in `_prepare_latent_ids`."""
    return torch.cartesian_prod(torch.arange(1), torch.arange(h), torch.arange(w), torch.arange(1)).to(device)


def text_ids(length: int, device) -> torch.Tensor:
    """[L, 4] position ids (0, 0, 0, l) as in `_prepare_text_ids`."""
    return torch.cartesian_prod(torch.arange(1), torch.arange(1), torch.arange(1), torch.arange(length)).to(device)


# ---- schedule / latents / prompts ----------------------------------------------------------


def schedule(pipe, num_inference_steps: int, resolution: int, device) -> tuple[torch.Tensor, torch.Tensor]:
    """(sigmas fp32 [N+1], timesteps fp32 [N]) exactly as Flux2KleinPipeline.__call__ sets them."""
    from diffusers.pipelines.flux2.pipeline_flux2_klein import compute_empirical_mu

    n = int(num_inference_steps)
    g = token_grid(pipe, resolution)
    sig = np.linspace(1.0, 1 / n, n)
    mu = compute_empirical_mu(image_seq_len=g * g, num_steps=n)
    pipe.scheduler.set_timesteps(sigmas=sig, device=device, mu=mu)
    return (pipe.scheduler.sigmas.detach().clone().to(torch.float32),
            pipe.scheduler.timesteps.detach().clone().to(torch.float32))


def initial_latents(pipe, seeds: list[int], resolution: int, device, dtype) -> torch.Tensor:
    """Initial noise [B, 128, h, w], bit-identical to the pipeline's (one cuda generator per seed)."""
    from diffusers.utils.torch_utils import randn_tensor

    g = token_grid(pipe, resolution)
    ch = pipe.transformer.config.in_channels
    gens = [torch.Generator(device=device).manual_seed(int(s)) for s in seeds]
    return randn_tensor((len(seeds), ch, g, g), generator=gens, device=torch.device(device), dtype=dtype)


@torch.no_grad()
def encode_prompts(pipe, texts: list[str], device, max_sequence_length: int = 512,
                   batch: int = 16) -> torch.Tensor:
    """Prompt embeddings [B, max_sequence_length, D_txt] (pipe dtype, on device)."""
    out = []
    for i in range(0, len(texts), batch):
        pe, _ = pipe.encode_prompt(prompt=list(texts[i: i + batch]), device=device,
                                   num_images_per_prompt=1, max_sequence_length=max_sequence_length)
        out.append(pe)
    return torch.cat(out, dim=0)


def _expand(t: torch.Tensor, b: int) -> torch.Tensor:
    return t.expand(b, *t.shape[1:]) if t.shape[0] == 1 and b != 1 else t


# ---- transformer calls ---------------------------------------------------------------------


def scaled_timestep(t: torch.Tensor | float, batch: int, dtype, device) -> torch.Tensor:
    """The `timestep` argument the pipeline passes: t.expand(B).to(latent dtype) / 1000."""
    tt = t if isinstance(t, torch.Tensor) else torch.tensor(float(t))
    return tt.to(device=device, dtype=torch.float32).expand(batch).to(dtype) / 1000


def transformer_forward(transformer, x: torch.Tensor, t: torch.Tensor | float,
                        enc: torch.Tensor) -> torch.Tensor:
    """One plain transformer call on spatial latents x [B,128,h,w]; returns v [B,128,h,w]."""
    b, _, h, w = x.shape
    hs = pack(x).to(transformer.dtype)
    out = transformer(
        hidden_states=hs,
        timestep=scaled_timestep(t, b, x.dtype, x.device),
        guidance=None,
        encoder_hidden_states=enc,
        txt_ids=text_ids(enc.shape[1], x.device),
        img_ids=latent_ids(h, w, x.device),
        return_dict=False,
    )[0]
    return unpack(out[:, : h * w], h, w)


def predict_velocity(transformer, x: torch.Tensor, t: torch.Tensor | float, pe: torch.Tensor,
                     npe: torch.Tensor | None, guidance_scale: float,
                     batch_cfg: bool = True) -> torch.Tensor:
    """CFG-combined velocity. Works with or without grad.

    batch_cfg=True runs one batched call [uncond; cond]; False runs cond then uncond as two calls,
    exactly as Flux2KleinPipeline.
    """
    b = x.shape[0]
    if guidance_scale > 1.0 and not batch_cfg:
        c = transformer_forward(transformer, x, t, _expand(pe, b))
        u = transformer_forward(transformer, x, t, _expand(npe, b))
        return u + guidance_scale * (c - u)
    if guidance_scale > 1.0:
        out = transformer_forward(transformer, torch.cat([x, x]), t,
                                  torch.cat([_expand(npe, b), _expand(pe, b)]))
        u, c = out.chunk(2)
        return u + guidance_scale * (c - u)
    return transformer_forward(transformer, x, t, _expand(pe, b))


# ---- block-level forward (for differentiable readouts, attribution and swapping) ------------


@dataclass
class Ctx:
    """Per-call conditioning shared by all blocks (modulations, RoPE, text length)."""

    temb: torch.Tensor
    mod_img: torch.Tensor
    mod_txt: torch.Tensor
    mod_single: torch.Tensor
    rotary: tuple[torch.Tensor, torch.Tensor]
    n_txt: int
    h: int
    w: int


def embed_inputs(transformer, x: torch.Tensor, t: torch.Tensor | float, enc: torch.Tensor):
    """Return (h_img [B,N,D], e_txt [B,L,D], ctx) as at the start of Flux2Transformer2DModel.forward."""
    b, _, hh, ww = x.shape
    ts = scaled_timestep(t, b, x.dtype, x.device).to(transformer.dtype) * 1000
    temb = transformer.time_guidance_embed(ts, None)
    img_rot = transformer.pos_embed(latent_ids(hh, ww, x.device))
    txt_rot = transformer.pos_embed(text_ids(enc.shape[1], x.device))
    rotary = (torch.cat([txt_rot[0], img_rot[0]], dim=0), torch.cat([txt_rot[1], img_rot[1]], dim=0))
    ctx = Ctx(
        temb=temb,
        mod_img=transformer.double_stream_modulation_img(temb),
        mod_txt=transformer.double_stream_modulation_txt(temb),
        mod_single=transformer.single_stream_modulation(temb),
        rotary=rotary, n_txt=enc.shape[1], h=hh, w=ww,
    )
    h = transformer.x_embedder(pack(x).to(transformer.dtype))
    e = transformer.context_embedder(enc)
    return h, e, ctx


def block_call(transformer, block: int, h: torch.Tensor, e: torch.Tensor, ctx: Ctx):
    """Run one block on separate (img, txt) streams; returns (e, h) like a double block."""
    mod = block_module(transformer, block)
    if is_single(transformer, block):
        return mod(hidden_states=h, encoder_hidden_states=e, temb_mod=ctx.mod_single,
                   image_rotary_emb=ctx.rotary, split_hidden_states=True)
    return mod(hidden_states=h, encoder_hidden_states=e, temb_mod_img=ctx.mod_img,
               temb_mod_txt=ctx.mod_txt, image_rotary_emb=ctx.rotary)


def output_head(transformer, h: torch.Tensor, ctx: Ctx) -> torch.Tensor:
    """Final norm + projection of the image tokens -> velocity [B,128,h,w]."""
    y = transformer.proj_out(transformer.norm_out(h, ctx.temb))
    return unpack(y, ctx.h, ctx.w)


# ---- VAE ------------------------------------------------------------------------------------


def unpatchify(latents: torch.Tensor) -> torch.Tensor:
    b, c, h, w = latents.shape
    latents = latents.reshape(b, c // 4, 2, 2, h, w).permute(0, 1, 4, 2, 5, 3)
    return latents.reshape(b, c // 4, h * 2, w * 2)


def decode_tensor(vae, latents: torch.Tensor) -> torch.Tensor:
    """Spatial packed latents [B,128,h,w] -> images in [-1, 1] (differentiable; pipeline's order)."""
    lat = latents.to(device=vae.device, dtype=vae.dtype)
    mean = vae.bn.running_mean.view(1, -1, 1, 1).to(lat.device, lat.dtype)
    std = torch.sqrt(vae.bn.running_var.view(1, -1, 1, 1) + vae.config.batch_norm_eps).to(lat.device, lat.dtype)
    lat = unpatchify(lat * std + mean)
    return vae.decode(lat, return_dict=False)[0]


@torch.no_grad()
def decode_latents_to_images(vae, latents: torch.Tensor, chunk: int = 8) -> list[Image.Image]:
    out: list[Image.Image] = []
    for i in range(0, latents.shape[0], chunk):
        im = decode_tensor(vae, latents[i: i + chunk])
        im = (im / 2 + 0.5).clamp(0, 1)
        arr = (im.float() * 255).round().to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
        out += [Image.fromarray(a) for a in arr]
    return out


# ---- activation capture during sampling -------------------------------------------------------


class BlockCapture:
    """Forward hooks that keep the image-token residual stream after the given global blocks.

    Works with plain `transformer(...)` calls: double blocks return (txt, img), single blocks return
    the concatenated [txt; img] stream (image part = tokens after `n_txt`). With CFG batches
    [uncond; cond] only the cond half is kept. Collects only while `active` is True.
    """

    def __init__(self, transformer, layers: list[int], do_cfg: bool = True) -> None:
        self.transformer = transformer
        self.layers = sorted(set(int(l) for l in layers))
        self.do_cfg = do_cfg
        self.active = False
        self.n_txt: int | None = None
        self._acts: dict[int, torch.Tensor] = {}
        self._handles = [block_module(transformer, l).register_forward_hook(self._hook(l))
                         for l in self.layers]

    def _hook(self, layer: int):
        single = is_single(self.transformer, layer)

        def hook(module, args, output) -> None:
            if not self.active:
                return
            if single:
                if isinstance(output, tuple):
                    img = output[1]
                else:
                    if self.n_txt is None:
                        raise RuntimeError("BlockCapture.n_txt must be set for single-stream blocks")
                    img = output[:, self.n_txt:]
            else:
                img = output[1]
            if self.do_cfg:
                img = img.chunk(2, dim=0)[1]
            self._acts[layer] = img.detach().to(torch.bfloat16)
        return hook

    def take(self) -> dict[int, torch.Tensor]:
        out, self._acts = self._acts, {}
        return out

    def close(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles = []


@torch.no_grad()
def sample_with_capture(pipe, texts: list[str], seeds: list[int], *, resolution: int,
                        num_inference_steps: int, guidance_scale: float, layers: list[int],
                        step_indices: list[int], device, max_sequence_length: int = 512,
                        negative: torch.Tensor | None = None, batch_cfg: bool = True):
    """Generate a batch and capture image-token activations and x0 predictions.

    Returns (final latents [B,128,h,w], acts {(layer, step): [B,N,D] bf16 cpu},
             x0 {step: [B,128,h,w] fp32 cpu}, sigmas list).
    """
    from ..activations.sampler import sampler_step, x0_prediction

    tr = pipe.transformer
    sigmas, timesteps = schedule(pipe, num_inference_steps, resolution, device)
    pe = encode_prompts(pipe, texts, device, max_sequence_length)
    if negative is None:
        negative = encode_prompts(pipe, [""], device, max_sequence_length)
    x = initial_latents(pipe, seeds, resolution, device, pe.dtype)
    if not batch_cfg and layers:
        raise ValueError("capture needs batch_cfg=True (the cond half of a [uncond; cond] batch)")
    cap = BlockCapture(tr, layers, do_cfg=guidance_scale > 1.0)
    cap.n_txt = pe.shape[1]
    acts: dict[tuple[int, int], torch.Tensor] = {}
    x0s: dict[int, torch.Tensor] = {}
    steps = set(int(s) for s in step_indices)
    try:
        for i in range(num_inference_steps):
            cap.active = i in steps
            v = predict_velocity(tr, x, timesteps[i], pe, negative, guidance_scale, batch_cfg)
            if cap.active:
                for l, a in cap.take().items():
                    acts[(l, i)] = a.to("cpu")
                x0s[i] = x0_prediction(x, v, sigmas[i]).to("cpu")
            x = sampler_step(x, v, sigmas[i], sigmas[i + 1], "ode")
    finally:
        cap.close()
    return x, acts, x0s, sigmas.tolist()
