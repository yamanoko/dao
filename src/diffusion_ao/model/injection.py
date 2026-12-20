"""Activation injection into the decoder (following Activation Oracles).

- Target: forward pre-hook on decoder layer index `layer` (default 1 = second layer).
- Mode add_norm_matched (AO paper): at each placeholder position
      h' = h + ||h|| * v / (||v|| + eps)
- Mode replace (LatentQA ablation): h' = ||h|| * v / (||v|| + eps)
- **Injection vectors are not detached** (gradients must flow to the adapter; do not copy the
  detach from the public AO code).
- No injection during generate's decode steps (seq_len=1); prefill only.
"""
from __future__ import annotations

import torch
import torch.nn as nn

EPS = 1e-6


def norm_matched(h: torch.Tensor, v: torch.Tensor, mode: str) -> torch.Tensor:
    """Combine injection vector v into hidden state h [K,d] with norm matching.

    Under CUDA autocast (bf16), norm is promoted to fp32; returning that as-is mismatches the
    dtype of the destination (bf16 hidden) and the index put fails. Compute explicitly in fp32
    and always cast the result to h's dtype.
    """
    h32 = h.float()
    v32 = v.float()
    h_norm = h32.norm(dim=-1, keepdim=True)
    v_unit = v32 / (v32.norm(dim=-1, keepdim=True) + EPS)
    steered = h_norm * v_unit
    if mode == "add_norm_matched":
        return (h32 + steered).to(h.dtype)
    if mode == "replace":
        return steered.to(h.dtype)
    raise ValueError(f"unknown injection mode: {mode}")


class Injector:
    """Registers a pre-hook on the target decoder layer and injects only while set()."""

    def __init__(self, layer_module: nn.Module, mode: str = "add_norm_matched") -> None:
        self.mode = mode
        self._positions: torch.Tensor | None = None  # [B, K] (-1=pad)
        self._vectors: torch.Tensor | None = None    # [B, K, d]
        self._handle = layer_module.register_forward_pre_hook(self._hook, with_kwargs=True)

    def set(self, positions: torch.Tensor, vectors: torch.Tensor) -> None:
        """positions: [B,K] placeholder token positions (-1 = padding). vectors: [B,K,d]."""
        self._positions = positions
        self._vectors = vectors

    def clear(self) -> None:
        self._positions = None
        self._vectors = None

    def remove(self) -> None:
        self._handle.remove()

    def _hook(self, module: nn.Module, args: tuple, kwargs: dict):
        if self._positions is None:
            return None
        hidden = kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]
        # no injection during generation decode steps (seq_len=1, using the KV cache)
        if hidden.shape[1] <= 1:
            return None
        if hidden.shape[0] != self._positions.shape[0]:
            raise RuntimeError(
                f"Injector: batch mismatch hidden={hidden.shape[0]} positions={self._positions.shape[0]}"
            )
        new_hidden = hidden.clone()
        for b in range(hidden.shape[0]):
            pos = self._positions[b]
            valid = pos >= 0
            if not bool(valid.any()):
                continue
            p = pos[valid]
            v = self._vectors[b, valid.nonzero(as_tuple=True)[0]]
            new_hidden[b, p] = norm_matched(hidden[b, p], v, self.mode)
        if "hidden_states" in kwargs:
            kwargs = {**kwargs, "hidden_states": new_hidden}
            return args, kwargs
        return (new_hidden, *args[1:]), kwargs


def resolve_decoder_layer(model: nn.Module, layer_index: int) -> nn.Module:
    """Get the decoder layer module `...model.layers.{i}` from a (possibly PEFT-wrapped) model."""
    suffix = f"model.layers.{layer_index}"
    candidates = [
        (name, mod) for name, mod in model.named_modules()
        if name.endswith(suffix)
    ]
    if not candidates:
        raise RuntimeError(f"decoder layer '{suffix}' not found")
    # take the shortest match (the layer under the outermost wrapper)
    name, mod = min(candidates, key=lambda x: len(x[0]))
    return mod
