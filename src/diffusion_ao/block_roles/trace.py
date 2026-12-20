"""Block-by-block transformer forward at one denoising step (recording inputs/outputs, probes, patching, removal).

The input stage (patchify + positional embedding / timestep and pooled embedding / context embedding) is the same as
`steering/forward.py: embed_inputs`. Blocks run through `components.block_forward` (same equations as diffusers).
Only the cond branch is run (no CFG), matching the capture in 20 and the AO training data (activations are cond-side).
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.utils.checkpoint import checkpoint

from ..dm import ops
from ..steering.forward import cond_inputs, embed_inputs
from .components import block_forward


@dataclass
class Inputs:
    """Transformer inputs u = (x, enc, pooled) and timestep (cond side; batch 1 per prompt, or P pairs in 97)."""
    x: torch.Tensor
    t: torch.Tensor
    enc: torch.Tensor
    pooled: torch.Tensor

    @classmethod
    def from_state(cls, pipe, x_t: torch.Tensor, sigma, embeds: tuple) -> "Inputs":
        t, enc, pooled = cond_inputs(pipe, x_t, sigma, embeds)
        return cls(x=x_t, t=t, enc=enc, pooled=pooled)

    def lerp(self, other: "Inputs", alpha: float) -> "Inputs":
        """Inputs moved by alpha from self (baseline) toward other (clean). The timestep is shared (same step)."""
        return Inputs(x=self.x + alpha * (other.x - self.x), t=self.t,
                      enc=self.enc + alpha * (other.enc - self.enc),
                      pooled=self.pooled + alpha * (other.pooled - self.pooled))

    def expand(self, b: int) -> "Inputs":
        return Inputs(x=self.x.expand(b, *self.x.shape[1:]), t=self.t.expand(b),
                      enc=self.enc.expand(b, *self.enc.shape[1:]),
                      pooled=self.pooled.expand(b, *self.pooled.shape[1:]))


@dataclass
class Trace:
    """Record of one state's forward (no grad). The input to block l is inputs[l] = (h_{l-1}, e_{l-1}).

    Batch-agnostic (batch 1 per prompt, or P pairs recorded together in 97)."""
    h_emb: torch.Tensor
    temb: torch.Tensor
    inputs: list[tuple[torch.Tensor, torch.Tensor]]
    outputs: list[torch.Tensor]

    def h(self, layer: int) -> torch.Tensor:
        return self.outputs[layer]

    def write(self, layer: int) -> torch.Tensor:
        """Image-stream write of block l: Delta_l = h_l - h_{l-1}."""
        return self.outputs[layer] - self.inputs[layer][0]


@torch.no_grad()
def record_trace(transformer, inp: Inputs, last: int) -> Trace:
    """Run blocks 0..last and store each block's input (h, e) and output h."""
    h, e, temb = embed_inputs(transformer, inp.x, inp.t, inp.enc, inp.pooled)
    h_emb = h
    ins, outs = [], []
    blocks = ops.blocks(transformer)
    for layer in range(last + 1):
        ins.append((h, e))
        e, h = block_forward(blocks[layer], h, e, temb)
        outs.append(h)
    return Trace(h_emb=h_emb, temb=temb, inputs=ins, outputs=outs)


def _block_call(block, h, e, temb, mid, out):
    return block_forward(block, h, e, temb, mid, out)


def probed_forward(transformer, inp: Inputs, last: int, emb_probe: torch.Tensor | None = None,
                   mid_probes: list[torch.Tensor | None] | None = None,
                   out_probes: list[torch.Tensor | None] | None = None,
                   use_checkpoint: bool = True) -> torch.Tensor:
    """Run the input stage and blocks 0..last with grad; return block last's image output (= readout activation).

    Probes (zero-valued leaf tensors with requires_grad) are added at emb (block 0 input) and at each block's mid / out
    sites. If the tensors of u require grad, input-side gradients (for the IG completeness check) are available too.
    """
    h, e, temb = embed_inputs(transformer, inp.x, inp.t, inp.enc, inp.pooled)
    if emb_probe is not None:
        h = h + emb_probe.to(h.dtype)
    blocks = ops.blocks(transformer)
    for layer in range(last + 1):
        mid = mid_probes[layer] if mid_probes is not None else None
        out = out_probes[layer] if out_probes is not None else None
        if use_checkpoint and torch.is_grad_enabled():
            e, h = checkpoint(_block_call, blocks[layer], h, e, temb, mid, out, use_reentrant=False)
        else:
            e, h = block_forward(blocks[layer], h, e, temb, mid, out)
    return h


@torch.no_grad()
def resume_forward(transformer, trace: Trace, start: int, h: torch.Tensor, e: torch.Tensor | None,
                   last: int, keep: list[int]) -> dict[int, torch.Tensor]:
    """Replace block `start`'s output with (h, e), rerun blocks start+1..last, and return outputs of blocks in keep.

    If keep contains start itself, the replaced h is returned as block start's output.
    """
    got: dict[int, torch.Tensor] = {}
    if start in keep:
        got[start] = h
    blocks = ops.blocks(transformer)
    for layer in range(start + 1, last + 1):
        e, h = block_forward(blocks[layer], h, e, trace.temb)
        if layer in keep:
            got[layer] = h
    return got


@torch.no_grad()
def patched_outputs(transformer, clean: Trace, base: Trace, layer: int, last: int,
                    keep: list[int]) -> dict[int, torch.Tensor]:
    """Total-effect check (noising): replace only block l's image write with the baseline's and rerun (text stream stays clean)."""
    h_prev = clean.inputs[layer][0]
    h = h_prev + base.write(layer)
    e = clean.inputs[layer + 1][1] if layer + 1 < len(clean.inputs) else None
    if e is None:
        # the text stream after block last is unused, so e does not matter when no later block exists
        e = clean.inputs[layer][1]
    return resume_forward(transformer, clean, layer, h, e, last, keep)


@torch.no_grad()
def denoised_outputs(transformer, clean: Trace, base: Trace, layer: int, last: int,
                     keep: list[int]) -> dict[int, torch.Tensor]:
    """Total-effect check (denoising): in the baseline state, replace only block l's image write with the clean one
    and rerun (text stream and temb stay baseline). Measures the "creating" contribution that AtP-IG (integrating along
    baseline -> clean) estimates."""
    h = base.inputs[layer][0] + clean.write(layer)
    e = base.inputs[layer + 1][1] if layer + 1 < len(base.inputs) else base.inputs[layer][1]
    return resume_forward(transformer, base, layer, h, e, last, keep)


@torch.no_grad()
def removed_outputs(transformer, clean: Trace, layer: int, last: int, keep: list[int]) -> dict[int, torch.Tensor]:
    """Removal check: bypass block l (h_l = h_{l-1}, e_l = e_{l-1}) and rerun."""
    h_prev, e_prev = clean.inputs[layer]
    return resume_forward(transformer, clean, layer, h_prev, e_prev, last, keep)


def zero_probe(like: torch.Tensor, batch: int) -> torch.Tensor:
    """Zero probe [batch, N, D] (leaf tensor that receives gradients)."""
    p = torch.zeros(batch, *like.shape[1:], device=like.device, dtype=like.dtype)
    return p.requires_grad_(True)


__all__ = ["Inputs", "Trace", "denoised_outputs", "patched_outputs", "probed_forward", "record_trace", "removed_outputs",
           "resume_forward", "zero_probe"]
