"""Partial forward of the SD3 transformer (with gradients) and inference-time steering.

`SD3Transformer2DModel.forward` (diffusers 0.39) first runs `pos_embed(x)` -> `time_text_embed(t, pooled)` ->
`context_embedder(enc)` and then simply calls `block(hidden_states, encoder_hidden_states, temb)` in order.
Re-running the same steps here gives block outputs that are bit-identical to those captured by forward hooks
(`tests/test_steering.py`).
"""
from __future__ import annotations

from collections.abc import Callable

import torch
from torch.utils.checkpoint import checkpoint

from ..activations.sampler import predict_velocity, sampler_step
from ..dm import ops

READ_MODES = ("none", "lora", "vector")


def norm_preserving_add(h: torch.Tensor, delta: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Add delta ([D], [1, D], [B, D] or [B, 1, D]) to every token of h [B, N, D] and rescale each token back
    to its original norm |h_i|.

    Computed in fp32 and returned in h's dtype. delta = 0 returns h unchanged. Gradients flow to both delta and h.
    """
    hf = h.float()
    d = delta.float()
    if d.dim() == 1:
        d = d[None, None, :]
    elif d.dim() == 2:
        d = d[:, None, :]
    y = hf + d
    scale = hf.norm(dim=-1, keepdim=True) / y.norm(dim=-1, keepdim=True).clamp_min(eps)
    return (y * scale).to(h.dtype)


def _expand(t: torch.Tensor | None, batch: int) -> torch.Tensor | None:
    if t is None:
        return None
    return t.expand(batch, *t.shape[1:]) if t.shape[0] == 1 and batch != 1 else t


def cond_inputs(pipe, x_t: torch.Tensor, sigma: torch.Tensor | float, embeds: tuple
                ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Cond-only (timestep, encoder_hidden_states, pooled), on the same time scale as `predict_velocity`."""
    if ops.is_flux2(pipe.transformer):
        return ops.cond_inputs(pipe, x_t, sigma, embeds)
    pe, _npe, ppe, _nppe = embeds
    b = x_t.shape[0]
    t = torch.full((b,), float(sigma) * pipe.scheduler.config.num_train_timesteps,
                   device=x_t.device, dtype=torch.float32)
    return t, _expand(pe, b), _expand(ppe, b)


def embed_inputs(transformer, x: torch.Tensor, timestep: torch.Tensor,
                 encoder_hidden_states: torch.Tensor, pooled: torch.Tensor):
    """Everything before transformer_blocks (patchify + positional embedding / time + pooled embedding / context
    embedding). FLUX.2: temb is a `dm.flux2.Ctx` (modulations, RoPE)."""
    if ops.is_flux2(transformer):
        return ops.embed_inputs(transformer, x, timestep, encoder_hidden_states, pooled)
    h = transformer.pos_embed(x)
    temb = transformer.time_text_embed(timestep, pooled)
    e = transformer.context_embedder(encoder_hidden_states)
    return h, e, temb


def _block_call(block, h, e, temb):
    e2, h2 = ops.block_call(block, h, e, temb)
    return h2, e2


def run_blocks(transformer, h: torch.Tensor, e: torch.Tensor, temb: torch.Tensor, start: int, end: int,
               use_checkpoint: bool = False,
               after_block: Callable[[int, torch.Tensor, torch.Tensor], tuple] | None = None):
    """Run blocks start..end (inclusive) in order. `after_block(i, h, e) -> (h, e)` is called right after each
    block (to capture activations or add delta). Checkpointing is used only when gradients are enabled."""
    blocks = ops.blocks(transformer)
    for i in range(start, end + 1):
        blk = blocks[i]
        if use_checkpoint and torch.is_grad_enabled():
            h, e = checkpoint(_block_call, blk, h, e, temb, use_reentrant=False)
        else:
            h, e = _block_call(blk, h, e, temb)
        if after_block is not None:
            h, e = after_block(i, h, e)
    return h, e


def read_activations(
    pipe,
    x_t: torch.Tensor,
    sigma: torch.Tensor | float,
    embeds: tuple,
    read_layers: list[int],
    mode: str = "none",
    inject: tuple[int, str, torch.Tensor] | None = None,
    use_checkpoint: bool = True,
    norm_preserve: bool = False,
) -> dict[int, dict[str, torch.Tensor]]:
    """One-step cond-only forward; returns the residual stream outputs {layer: {img, txt}} of read_layers.

    mode:
      none   : fully no_grad (for caching base activations / difference-of-means). Adds inject if given.
      lora   : run all blocks with gradients (gradients flow to LoRA parameters; the caller enables the adapter).
      vector : no_grad up to the inject=(layer, stream, delta) block, gradients for the blocks after delta is
               added (SD3.5 is frozen; gradients flow only to delta).
    norm_preserve: after adding delta, restore each token's norm (`norm_preserving_add`; ao_opt in 107).
    """
    if mode not in READ_MODES:
        raise ValueError(f"mode must be one of {READ_MODES}: {mode!r}")
    if mode == "vector" and inject is None:
        raise ValueError("mode=vector requires inject=(layer, stream, delta)")
    tr = pipe.transformer
    last = max(read_layers)
    acts: dict[int, dict[str, torch.Tensor]] = {}

    def _apply(i: int, h: torch.Tensor, e: torch.Tensor):
        if inject is not None and i == inject[0]:
            layer, stream, delta = inject
            add = norm_preserving_add if norm_preserve else (lambda x, d: x + d.to(x.dtype))
            if stream == "img":
                h = add(h, delta)
            elif e is None:
                raise RuntimeError(f"block {layer} has no txt stream")
            else:
                e = add(e, delta)
        return h, e

    def _after(i: int, h: torch.Tensor, e: torch.Tensor):
        h, e = _apply(i, h, e)
        if i in read_layers:
            acts[i] = {"img": h, "txt": e}
        return h, e

    t, enc, pooled = cond_inputs(pipe, x_t, sigma, embeds)
    if mode == "lora":
        with torch.no_grad():
            h, e, temb = embed_inputs(tr, x_t, t, enc, pooled)
        h, e = run_blocks(tr, h, e, temb, 0, last, use_checkpoint, _after)
        return acts
    if mode == "none":
        with torch.no_grad():
            h, e, temb = embed_inputs(tr, x_t, t, enc, pooled)
            run_blocks(tr, h, e, temb, 0, last, False, _after)
        return acts
    layer = inject[0]
    if layer > last:
        raise ValueError(f"inject block {layer} is after the last read layer {last} (it would not affect the loss)")

    def _after_no_inject(i: int, h: torch.Tensor, e: torch.Tensor):
        if i in read_layers and i < layer:
            acts[i] = {"img": h, "txt": e}
        return h, e

    with torch.no_grad():
        h, e, temb = embed_inputs(tr, x_t, t, enc, pooled)
        h, e = run_blocks(tr, h, e, temb, 0, layer, False, _after_no_inject)
    # Add delta inside the grad region (adding it under no_grad would block gradients to delta)
    h, e = _apply(layer, h, e)
    if layer in read_layers:
        acts[layer] = {"img": h, "txt": e}
    if layer < last:
        h, e = run_blocks(tr, h, e, temb, layer + 1, last, use_checkpoint, _after)
    return acts


# ---- inference-time steering --------------------------------------------------------------------


class VectorInjector:
    """Add delta to a block's residual stream output via a forward hook (for inference).

    For CFG batches (uncond first), delta is added only to the cond half by default, since training uses cond
    activations. Does nothing while `active` is False (`SteerController` toggles it per step).
    """

    def __init__(self, transformer, layer: int, stream: str = "img", do_cfg: bool = True,
                 apply_to_uncond: bool = False) -> None:
        if ops.is_flux2(transformer):
            raise NotImplementedError("VectorInjector is SD3.5-only (FLUX.2 steering uses LoRA)")
        n = len(transformer.transformer_blocks)
        if not (0 <= layer < n):
            raise ValueError(f"no such block index: {layer} (0..{n - 1})")
        if stream not in ("img", "txt"):
            raise ValueError(f"stream must be img | txt: {stream!r}")
        self.layer = layer
        self.stream = stream
        self.do_cfg = do_cfg
        self.apply_to_uncond = apply_to_uncond
        self.delta: torch.Tensor | None = None
        self.active = False
        self.calls = 0
        self._handle = transformer.transformer_blocks[layer].register_forward_hook(self._hook)

    def set(self, delta: torch.Tensor | None) -> None:
        self.delta = None if delta is None else delta.detach()

    def _add(self, t: torch.Tensor) -> torch.Tensor:
        d = self.delta.to(device=t.device, dtype=t.dtype)
        if self.do_cfg and not self.apply_to_uncond and t.shape[0] % 2 == 0:
            u, c = t.chunk(2, dim=0)
            return torch.cat([u, c + d], dim=0)
        return t + d

    def _hook(self, module, args, output):
        if not self.active or self.delta is None:
            return None
        enc, hid = output[0], output[1]
        self.calls += 1
        if self.stream == "img":
            return (enc, self._add(hid), *output[2:])
        if enc is None:
            return None
        return (self._add(enc), hid, *output[2:])

    def close(self) -> None:
        self._handle.remove()


class SteerController:
    """Called by the denoising loop at each step; switches steering on/off according to `apply_steps`.

    - vector: toggles `injector.active`
    - lora  : enables / disables the transformer's adapters
    `before_step(None)` disables everything (always called at the end of generation).
    """

    def __init__(self, apply_steps: list[int] | None = None, injector: VectorInjector | None = None,
                 transformer=None, lora: bool = False) -> None:
        self.apply_steps = None if apply_steps is None else {int(s) for s in apply_steps}
        self.injector = injector
        self.transformer = transformer
        self.lora = lora

    def applies(self, step: int | None) -> bool:
        if step is None:
            return False
        return self.apply_steps is None or step in self.apply_steps

    def before_step(self, step: int | None) -> None:
        on = self.applies(step)
        if self.injector is not None:
            self.injector.active = on
        if self.lora and self.transformer is not None:
            if on:
                self.transformer.enable_adapters()
            else:
                self.transformer.disable_adapters()


@torch.no_grad()
def denoise(pipe, x: torch.Tensor, sigmas: torch.Tensor, embeds: tuple, guidance_scale: float,
            start: int = 0, end: int | None = None, controller: SteerController | None = None,
            on_step: Callable[[int, torch.Tensor, torch.Tensor], None] | None = None) -> torch.Tensor:
    """Advance from step `start` to `end` with the ODE (Euler) sampler. Same update as
    `sampler.run_denoising(ode)`, except the controller is called before each step. `on_step(i, x_t, v)` is
    called right after the transformer call."""
    n = sigmas.shape[0] - 1
    end = n if end is None else end
    if not (0 <= start <= end <= n):
        raise ValueError(f"invalid step range: start={start} end={end} n={n}")
    try:
        for i in range(start, end):
            if controller is not None:
                controller.before_step(i)
            v = predict_velocity(pipe, x, sigmas[i], embeds, guidance_scale)
            if on_step is not None:
                on_step(i, x, v)
            x = sampler_step(x, v, sigmas[i], sigmas[i + 1], "ode")
    finally:
        if controller is not None:
            controller.before_step(None)
    return x


def batch_embeds(embeds_list: list[tuple]) -> tuple:
    """Concatenate batch-1 embedding tuples into [B, ...] (for batches mixing prompts)."""
    if len(embeds_list) == 1:
        return embeds_list[0]
    return tuple(torch.cat([e[k] for e in embeds_list], dim=0) for k in range(4))


__all__ = ["READ_MODES", "SteerController", "VectorInjector", "batch_embeds", "cond_inputs", "denoise",
           "embed_inputs", "norm_preserving_add", "read_activations", "run_blocks"]
