"""Branching samplers and the denoising driver loop (shared by branched generation, diffing
trajectories, and LoRA generation).

One step in the x0 parameterization (sigma_t -> sigma_s, v = velocity after CFG combination):

    x̂0 = x_t - σ_t·v
    ε̂  = (x_t - (1-σ_t)·x̂0) / σ_t        (= v + x̂0)
    x_s = (1-σ_s)·x̂0 + sqrt(σ_s² - η_s²)·ε̂ + η_s·ε_new

| sampler       | η_s                                        | meaning of p_S(x_0 | x_t) |
|---------------|--------------------------------------------|---------------------------|
| ode           | 0                                          | deterministic (matches Euler) |
| ancestral     | σ_s·b/σ_t, a=(1-σ_t)/(1-σ_s), b²=σ_t²-a²σ_s² | exact time reversal of the forward Markov kernel x_t|x_s ~ N(a·x_s, b²I) = Bayes posterior p(x_0|x_t) |
| x0_resample   | σ_s                                        | re-noise x̂0 at σ_s (diffusers `stochastic_sampling`; SDEdit of x̂0) |

Boundaries: σ_t = 1 gives a = 0 -> η = σ_s (x_t carries no information, full re-noising).
σ_s = 0 gives η = 0 and x = x̂0. Computation is in fp32; the state is rounded to v's dtype (bf16)
as in the pipeline. `ode` uses the same formula and operation order as
`FlowMatchEulerDiscreteScheduler.step`, so the prefix up to the branch point matches the
trajectory of 20 (`StableDiffusion3Pipeline`).
"""
from __future__ import annotations

import math
from collections.abc import Callable

import torch

SAMPLERS = ("ancestral", "x0_resample", "ode")

SAMPLER_MEANING = {
    "ode": "deterministic (Euler); the same x_t always gives the same image -> degenerate distribution (N=1 sanity check)",
    "ancestral": "exact time reversal of the forward process (DDPM-style ancestral) -> estimator of the Bayes posterior p(x_0|x_t)",
    "x0_resample": "fully re-noise x̂0 at every step (diffusers stochastic_sampling) -> output distribution of SDEdit on x̂0",
}


def eta_for(sampler: str, sigma_t: float, sigma_s: float) -> float:
    """Noise coefficient eta_s of one step."""
    if sampler == "ode":
        return 0.0
    if sigma_s <= 0.0:
        return 0.0
    if sampler == "x0_resample":
        return float(sigma_s)
    if sampler == "ancestral":
        if sigma_t >= 1.0:
            return float(sigma_s)  # a = 0: x_t is independent of x_s -> full re-noising
        a = (1.0 - sigma_t) / (1.0 - sigma_s)
        b2 = max(sigma_t ** 2 - (a ** 2) * sigma_s ** 2, 0.0)
        return float(sigma_s * math.sqrt(b2) / sigma_t)
    raise ValueError(f"unknown sampler: {sampler!r} ({SAMPLERS})")


def sampler_step(
    x_t: torch.Tensor,
    v: torch.Tensor,
    sigma_t: torch.Tensor | float,
    sigma_s: torch.Tensor | float,
    sampler: str = "ode",
    noise: torch.Tensor | None = None,
) -> torch.Tensor:
    """Advance one step from x_t (sigma_t) to x_s (sigma_s). The result has v's dtype.

    sigma_t / sigma_s are elements of scheduler.sigmas (fp32 tensors) or floats. `ode` computes
    the scheduler's `x + (sigma_s - sigma_t) * v` in fp32 (dt is built with tensor ops for a
    bit-exact match).
    """
    dtype = v.dtype
    x = x_t.to(torch.float32)
    st = sigma_t if isinstance(sigma_t, torch.Tensor) else torch.tensor(float(sigma_t))
    ss = sigma_s if isinstance(sigma_s, torch.Tensor) else torch.tensor(float(sigma_s))
    st = st.to(torch.float32)
    ss = ss.to(torch.float32)
    if sampler == "ode":
        dt = (ss - st).to(x.device)
        out = x + dt * v
        return out.to(dtype)
    s_t, s_s = float(st), float(ss)
    x0 = x - s_t * v.to(torch.float32)
    eps_hat = v.to(torch.float32) + x0
    eta = eta_for(sampler, s_t, s_s)
    coef = math.sqrt(max(s_s ** 2 - eta ** 2, 0.0))
    out = (1.0 - s_s) * x0 + coef * eps_hat
    if eta > 0.0:
        if noise is None:
            raise ValueError(f"sampler={sampler} requires noise (sigma_s={s_s})")
        out = out + eta * noise.to(torch.float32)
    return out.to(dtype)


# ---- schedule / latents / prompt embeds ------------------------------------------------


def _is_flux2(pipe) -> bool:
    return hasattr(getattr(pipe, "transformer", None), "single_transformer_blocks")


def schedule_sigmas(pipe, num_inference_steps: int, device, resolution: int = 512) -> torch.Tensor:
    """Same sigma schedule as 20 (fp32, length num_inference_steps+1, ending in 0).

    FLUX.2: the klein pipeline's dynamic-shift schedule for `resolution` (dm/flux2.schedule)."""
    if _is_flux2(pipe):
        from ..dm import flux2

        return flux2.schedule(pipe, num_inference_steps, resolution, device)[0]
    pipe.scheduler.set_timesteps(num_inference_steps, device=device)
    return pipe.scheduler.sigmas.detach().clone().to(torch.float32)


def refine_sigmas_after(sigmas: torch.Tensor, start: int, pipe, num_inference_steps: int,
                        device) -> torch.Tensor:
    """Replace the sigmas after branch point start with the part of a finer schedule
    (num_inference_steps) where sigma < sigma_start. Returns [sigma_0..sigma_start, finer..., 0]."""
    fine = schedule_sigmas(pipe, num_inference_steps, device)
    head = sigmas[: start + 1]
    tail = fine[fine < sigmas[start]]
    if tail.numel() == 0 or float(tail[-1]) != 0.0:
        tail = torch.cat([tail, torch.zeros(1, dtype=torch.float32, device=tail.device)])
    return torch.cat([head, tail.to(head.device)])


def initial_latents(pipe, seed: int, resolution: int, device, dtype, batch_size: int = 1):
    """Same initial latents as `StableDiffusion3Pipeline.prepare_latents` (bit-exact for the same seed).

    FLUX.2: `Flux2KleinPipeline.prepare_latents` before packing ([B,128,h,w])."""
    from diffusers.utils.torch_utils import randn_tensor

    if _is_flux2(pipe):
        from ..dm import flux2

        return flux2.initial_latents(pipe, [seed] * batch_size, resolution, device, dtype)

    ch = pipe.transformer.config.in_channels
    shape = (batch_size, ch, int(resolution) // pipe.vae_scale_factor,
             int(resolution) // pipe.vae_scale_factor)
    generator = torch.Generator(device=device).manual_seed(int(seed))
    return randn_tensor(shape, generator=generator, device=torch.device(device), dtype=dtype)


@torch.no_grad()
def encode_prompt(pipe, text: str, device, max_seq_len: int, do_cfg: bool = True):
    """Return (prompt_embeds, negative_prompt_embeds, pooled, negative_pooled) with batch size 1.

    FLUX.2: (Qwen3 embeds, empty-prompt embeds, zeros [1,1], zeros [1,1]) (see dm/ops.py)."""
    if _is_flux2(pipe):
        return encode_prompts_cpu(pipe, [text], device, max_seq_len)[0]
    pe, npe, ppe, nppe = pipe.encode_prompt(
        prompt=[text], prompt_2=None, prompt_3=None, device=device,
        num_images_per_prompt=1, do_classifier_free_guidance=do_cfg,
        max_sequence_length=max_seq_len,
    )
    return pe, npe, ppe, nppe


def _expand(t: torch.Tensor | None, batch: int) -> torch.Tensor | None:
    if t is None:
        return None
    return t.expand(batch, *t.shape[1:]) if t.shape[0] == 1 and batch != 1 else t


@torch.no_grad()
def predict_velocity(pipe, x: torch.Tensor, sigma_t: torch.Tensor | float, embeds: tuple,
                     guidance_scale: float, transformer=None) -> torch.Tensor:
    """Call the transformer once, as the pipeline does, and return the CFG-combined velocity (bf16).

    Pass transformer to use a different one (e.g. the finetuned side in diffing).
    """
    transformer = transformer if transformer is not None else pipe.transformer
    pe, npe, ppe, nppe = embeds
    b = x.shape[0]
    if hasattr(transformer, "single_transformer_blocks"):
        from ..dm import flux2

        st = sigma_t if isinstance(sigma_t, torch.Tensor) else torch.tensor(float(sigma_t))
        return flux2.predict_velocity(transformer, x, st.to(torch.float32) * 1000.0, pe, npe, guidance_scale)
    do_cfg = guidance_scale > 1.0
    if do_cfg:
        inp = torch.cat([x] * 2)
        enc = torch.cat([_expand(npe, b), _expand(pe, b)])
        pooled = torch.cat([_expand(nppe, b), _expand(ppe, b)])
    else:
        inp, enc, pooled = x, _expand(pe, b), _expand(ppe, b)
    st = sigma_t if isinstance(sigma_t, torch.Tensor) else torch.tensor(float(sigma_t))
    t = (st.to(torch.float32) * pipe.scheduler.config.num_train_timesteps).to(x.device)
    timestep = t.expand(inp.shape[0])
    out = transformer(
        hidden_states=inp, timestep=timestep, encoder_hidden_states=enc,
        pooled_projections=pooled, return_dict=False,
    )[0]
    if do_cfg:
        u, c = out.chunk(2)
        out = u + guidance_scale * (c - u)
    return out


@torch.no_grad()
def run_denoising(
    pipe,
    latents: torch.Tensor,
    sigmas: torch.Tensor,
    embeds: tuple,
    guidance_scale: float,
    sampler: str = "ode",
    start: int = 0,
    end: int | None = None,
    generators: list[torch.Generator] | torch.Generator | None = None,
    on_step: Callable[[int, torch.Tensor, torch.Tensor], None] | None = None,
) -> torch.Tensor:
    """Advance latents at step index `start` (sigma = sigmas[start]) to `end` (default: last).

    - `on_step(i, x_t, v)` is called right after each transformer call (x_t is the input state),
      giving the same quantities as the pre-hook (x_t) / post-hook (v -> x0 prediction) in 20.
    - Noise for stochastic samplers is drawn from `generators` (a per-sample list or one shared).
    """
    from diffusers.utils.torch_utils import randn_tensor

    if sampler not in SAMPLERS:
        raise ValueError(f"unknown sampler: {sampler!r} ({SAMPLERS})")
    n = sigmas.shape[0] - 1
    end = n if end is None else end
    if not (0 <= start <= end <= n):
        raise ValueError(f"invalid step range: start={start} end={end} n={n}")
    x = latents
    for i in range(start, end):
        sigma_t, sigma_s = sigmas[i], sigmas[i + 1]
        v = predict_velocity(pipe, x, sigma_t, embeds, guidance_scale)
        if on_step is not None:
            on_step(i, x, v)
        noise = None
        if sampler != "ode" and float(sigma_s) > 0.0:
            noise = randn_tensor(x.shape, generator=generators, device=x.device,
                                 dtype=torch.float32)
        x = sampler_step(x, v, sigma_t, sigma_s, sampler, noise)
    return x


def x0_prediction(x_t: torch.Tensor, v: torch.Tensor, sigma_t: torch.Tensor | float) -> torch.Tensor:
    """x0 prediction (fp32, device-agnostic): x0 = x_t - sigma_t * v. Same as the post-hook in 20."""
    return x_t.to(torch.float32) - float(sigma_t) * v.to(torch.float32)


# ---- block output capture (for diffing; same quantities as CaptureSession in 20, taken from the driver loop) ----


class BlockCapture:
    """Hold the transformer_blocks outputs (residual stream, cond half) of the latest forward only.

    Same extraction as `CaptureSession._make_block_hook` in 20 (cond half of `(enc, hid)`, bf16).
    No step tracking: the driver loop decides by when it calls `take()`.
    """

    def __init__(self, transformer, layers: list[int], streams=("img", "txt"),
                 do_cfg: bool = True) -> None:
        self.layers = sorted(set(layers))
        self.streams = list(streams)
        self.do_cfg = do_cfg
        n_blocks = len(transformer.transformer_blocks)
        bad = [l for l in self.layers if not (0 <= l < n_blocks)]
        if bad:
            raise ValueError(f"nonexistent block index: {bad} (0..{n_blocks - 1})")
        self._acts: dict[str, torch.Tensor] = {}
        self._handles = [
            transformer.transformer_blocks[l].register_forward_hook(self._hook(l))
            for l in self.layers
        ]

    def _cond(self, t: torch.Tensor) -> torch.Tensor:
        return t.chunk(2, dim=0)[1] if self.do_cfg else t

    def _hook(self, layer: int):
        def hook(module, args, output) -> None:
            enc, hid = output[0], output[1]
            if "img" in self.streams:
                self._acts[f"img_l{layer}"] = self._cond(hid).detach().to(torch.bfloat16)
            if "txt" in self.streams and enc is not None:
                self._acts[f"txt_l{layer}"] = self._cond(enc).detach().to(torch.bfloat16)
        return hook

    def take(self) -> dict[str, torch.Tensor]:
        """Return {stream_lL: [B, N, D]} of the latest forward and clear the buffer."""
        out, self._acts = self._acts, {}
        return out

    def close(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles = []


# ---- offloading text encoders and precomputing embeddings (same procedure as 20) ---------

TEXT_ENCODER_NAMES = ("text_encoder", "text_encoder_2", "text_encoder_3")


def detach_text_encoders(pipe) -> dict:
    """Detach the text encoders from pipe, move them to CPU, and return references (saves VRAM).

    They must be removed: if left attached after `.to("cpu")`, diffusers' `_execution_device`
    resolves to CPU (same as 20).
    """
    encoders = {}
    for name in TEXT_ENCODER_NAMES:
        mod = getattr(pipe, name, None)
        encoders[name] = mod
        if mod is not None:
            mod.to("cpu")
            setattr(pipe, name, None)
    torch.cuda.empty_cache()
    return encoders


def attach_text_encoders(pipe, encoders: dict, device) -> None:
    for name, mod in encoders.items():
        if mod is not None:
            setattr(pipe, name, mod.to(device))


@torch.no_grad()
def encode_prompts_cpu(pipe, texts: list[str], device, max_seq_len: int,
                       batch: int = 8) -> list[tuple]:
    """Return (pe, npe, ppe, nppe) for each prompt (batch size 1 each, on CPU).

    `max_seq_len` is the padded text length (SD3: T5, FLUX.2: Qwen3). FLUX.2: the empty negative prompt is encoded
    once and the pooled slots hold zero placeholders."""
    out = []
    if _is_flux2(pipe):
        from ..dm import flux2

        neg = flux2.encode_prompts(pipe, [""], device, max_seq_len).to("cpu")
        z = torch.zeros(1, 1, dtype=neg.dtype)
        for i in range(0, len(texts), batch):
            pe = flux2.encode_prompts(pipe, texts[i: i + batch], device, max_seq_len, batch=batch).to("cpu")
            out += [(pe[j: j + 1], neg, z, z) for j in range(pe.shape[0])]
        return out
    for i in range(0, len(texts), batch):
        chunk = texts[i: i + batch]
        pe, npe, ppe, nppe = pipe.encode_prompt(
            prompt=chunk, prompt_2=None, prompt_3=None, device=device,
            num_images_per_prompt=1, do_classifier_free_guidance=True,
            max_sequence_length=max_seq_len,
        )
        for j in range(len(chunk)):
            out.append(tuple(t[j: j + 1].to("cpu") for t in (pe, npe, ppe, nppe)))
    return out


def embeds_to(embeds: tuple, device) -> tuple:
    return tuple(t.to(device) for t in embeds)
