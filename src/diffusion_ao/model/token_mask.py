"""Mask training (curriculum) on activations / adapter output tokens.

In each example, round(p * U) of the units (see below) are replaced by a single learnable vector
and the model must answer from the rest. This blocks the shortcut of "locally reconstructing the
image from activations to solve VQA" and trains inferring the whole / other details from a few cues.

Where the mask is applied (config `training.token_mask.site`):
- `input`: on **the activations themselves, before the adapter**. For grid adapters (conv), cells
  of the sqrt(N) x sqrt(N) grid are replaced by a learnable d_act vector (`block_size` 1 = per cell,
  1,024 units for 32x32; `block_size` 4 = blocks of 4x4 cells). The conv must then infer the
  missing part from the context of the remaining cells. Per token for point-wise types.
- `output`: per token on the adapter output [B, M, d_model] right before injection into the LLM.

How the mask ratio p is chosen (config `training.token_mask.distribution`):
- `beta` (default): per example, draw p ~ ratio_max * Beta(alpha, beta). (alpha, beta) moves from
  `beta_start` to `beta_end` with a piecewise-linear curriculum over optimizer steps (`mask_schedule_at`).
  The default (1,4) -> (4,1) is skewed toward 0 at the start and toward ratio_max at the end, so
  larger ratios become more likely as the run progresses. Unlike a fixed ratio, smaller ratios
  still appear with some probability late in training, so unmasked eval inputs stay in-distribution.
- `fixed`: the same ratio for all examples. 0 until `ramp_start_step`, reaching `ratio_max` at
  `ramp_end_step` and fixed afterwards (`mask_ratio_at`).
- In both modes there is no masking before `ramp_start_step` (aligned with adapter_warmup).

- The count per example is round(p * number of valid tokens). Padding (ph_positions < 0) is never chosen.
- Active only in training mode (`module.training`); identity in eval. If `eval_ratio` is set for
  diagnostics, it is also applied in eval **at a fixed ratio**, and the mask is derived
  deterministically from the example id (qa_id) and seed (same mask across the per-choice forwards).
- Replacement happens before injection, so with norm-matched injection (direction only) only the
  direction of the mask vector is learned. Zero init is forbidden (gradient blows up as 1/eps), so
  it is initialized randomly.
- For adapters whose receptive field equals the output token's own region (conv with
  `stage_kernels=[[2,1],[2,1]]` + `norm: token`), masking on the output side is equivalent to
  erasing the corresponding 4x4 input block, and masked information does not leak to neighbors.
"""
from __future__ import annotations

import math
import zlib
from dataclasses import dataclass

import torch
import torch.nn as nn

DISTRIBUTIONS = ("beta", "fixed")


def _ramp(step: int, ramp_start_step: int, ramp_end_step: int) -> float:
    """Progress t in [0,1] within the ramp (0 before start, 1 at or after end)."""
    if step < ramp_start_step:
        return 0.0
    if step >= ramp_end_step:
        return 1.0
    return (step - ramp_start_step) / (ramp_end_step - ramp_start_step)


def mask_ratio_at(step: int, ratio_max: float, ramp_start_step: int = 0,
                  ramp_end_step: int = 0, enabled: bool = True, **_ignored) -> float:
    """Mask ratio at a step in fixed-ratio mode (piecewise-linear curriculum).

    0 before `ramp_start_step`, `ratio_max` at or after `ramp_end_step`, linear in between.
    If `ramp_end_step <= ramp_start_step`, jumps to `ratio_max` at start.
    """
    if not enabled or ratio_max <= 0.0:
        return 0.0
    return float(ratio_max) * _ramp(step, ramp_start_step, ramp_end_step)


@dataclass(frozen=True)
class MaskSchedule:
    """Mask-ratio setting given to TokenMasker at a step.

    If alpha/beta are None, a fixed ratio `ratio`. Otherwise draw p ~ ratio_max * Beta(alpha, beta)
    per example, and `ratio` is its expectation (for logs / masked validation).
    """
    ratio: float = 0.0
    ratio_max: float = 0.0
    alpha: float | None = None
    beta: float | None = None

    @property
    def active(self) -> bool:
        return self.ratio > 0.0 or self.alpha is not None

    def describe(self) -> str:
        if self.alpha is None:
            return f"fixed p={self.ratio:.3f}"
        return (f"p~{self.ratio_max:g}*Beta({self.alpha:.2f},{self.beta:.2f}) "
                f"E[p]={self.ratio:.3f}")


def mask_schedule_at(step: int, ratio_max: float, distribution: str = "beta",
                     beta_start=(1.0, 4.0), beta_end=(4.0, 1.0),
                     ramp_start_step: int = 0, ramp_end_step: int = 0,
                     enabled: bool = True, **_ignored) -> MaskSchedule:
    """Build the schedule at a step from the config (`TokenMaskConfig.as_dict()` can be unpacked directly)."""
    if not enabled or ratio_max <= 0.0 or step < ramp_start_step:
        return MaskSchedule()
    if distribution == "fixed":
        return MaskSchedule(ratio=mask_ratio_at(step, ratio_max, ramp_start_step, ramp_end_step),
                            ratio_max=float(ratio_max))
    if distribution != "beta":
        raise ValueError(f"unknown token_mask.distribution: {distribution!r} (choices: {DISTRIBUTIONS})")
    t = _ramp(step, ramp_start_step, ramp_end_step)
    a0, b0 = (float(v) for v in beta_start)
    a1, b1 = (float(v) for v in beta_end)
    alpha = a0 + (a1 - a0) * t
    beta = b0 + (b1 - b0) * t
    return MaskSchedule(ratio=float(ratio_max) * alpha / (alpha + beta),
                        ratio_max=float(ratio_max), alpha=alpha, beta=beta)


SITES = ("input", "output")


class TokenMasker(nn.Module):
    """Replace activations (site=input) or adapter output tokens (site=output) with a learnable
    vector (called by `DiffusionOracle._vectors`).

    `dim` is the replacement vector dimension (d_act for input, d_model for output).
    `schedule` is the training mask-ratio setting (updated every step by the trainer); `eval_ratio`
    is a fixed ratio for eval diagnostics (None = identity in eval).
    """

    def __init__(self, dim: int | None = None, site: str = "output", block_size: int = 4,
                 *, d_model: int | None = None) -> None:
        super().__init__()
        if dim is None:
            dim = d_model  # legacy argument name (output site only)
        if dim is None or dim < 1:
            raise ValueError("TokenMasker: dim (replacement vector dimension) is required")
        if site not in SITES:
            raise ValueError(f"unknown token_mask.site: {site!r} (choices: {SITES})")
        if block_size < 1:
            raise ValueError("token_mask.block_size must be >= 1")
        self.dim = dim
        self.site = site
        self.block_size = block_size
        self.mask_vector = nn.Parameter(torch.randn(dim) / math.sqrt(dim))
        self.schedule = MaskSchedule()
        self.eval_ratio: float | None = None
        self.eval_seed: int = 0
        # number of tokens actually masked in the last forward (used by the trainer's gradient check)
        self.last_masked: int = 0

    # ---- shorthand accessors (fixed ratio, for compatibility) ----------------

    @property
    def ratio(self) -> float:
        """Training mask ratio (expectation in beta mode)."""
        return float(self.schedule.ratio)

    @ratio.setter
    def ratio(self, value: float) -> None:
        self.schedule = MaskSchedule(ratio=float(value), ratio_max=float(value))

    @property
    def d_model(self) -> int:  # legacy name (output site only), for compatibility
        return self.dim

    def extra_repr(self) -> str:
        return (f"dim={self.dim}, site={self.site}, block_size={self.block_size}, "
                f"schedule={self.schedule.describe()}, eval_ratio={self.eval_ratio}")

    def _scores(self, valid: torch.Tensor, keys: list | None) -> torch.Tensor:
        """Random scores [B, M] deciding the mask order. Deterministic per example if keys are given (eval diagnostics)."""
        b, m = valid.shape
        if keys is not None and len(keys) == b:
            rows = []
            for key in keys:
                seed = (zlib.crc32(str(key).encode("utf-8")) ^ (self.eval_seed * 0x9E3779B1)) & 0xFFFFFFFF
                g = torch.Generator().manual_seed(seed)
                rows.append(torch.rand(m, generator=g))
            return torch.stack(rows).to(valid.device)
        return torch.rand(b, m, device=valid.device)

    def sample_ratios(self, batch_size: int, device) -> torch.Tensor:
        """Per-example training mask ratios [B] (sampled from Beta in beta mode, constant if fixed)."""
        s = self.schedule
        if s.alpha is None:
            return torch.full((batch_size,), float(s.ratio), device=device)
        dist = torch.distributions.Beta(torch.tensor(float(s.alpha), device=device),
                                        torch.tensor(float(s.beta), device=device))
        return s.ratio_max * dist.sample((batch_size,))

    def sample_mask(self, valid: torch.Tensor, ratio, keys: list | None = None) -> torch.Tensor:
        """True = masked position [B, M]. Selects round(ratio * n_valid) positions per example without replacement.

        ratio is a float (shared) or a [B] tensor (per example)."""
        n_valid = valid.sum(dim=1).float()
        if not torch.is_tensor(ratio):
            ratio = torch.full_like(n_valid, float(ratio))
        k = torch.round(ratio.to(n_valid.device) * n_valid).long()
        scores = self._scores(valid, keys).masked_fill(~valid, 2.0)  # invalid positions last
        rank = scores.argsort(dim=1).argsort(dim=1)
        return (rank < k[:, None]) & valid

    def _unit_mask(self, valid: torch.Tensor, keys: list | None) -> torch.Tensor | None:
        """Mask [B, U] per unit (token or block). None if not applied."""
        if self.training:
            if not self.schedule.active:
                return None
            # training: per-example ratios (beta mode) and per-batch randomness
            return self.sample_mask(valid, self.sample_ratios(valid.shape[0], valid.device))
        if not self.eval_ratio:
            return None
            # eval (diagnostics): fixed ratio, deterministic from the example id
        return self.sample_mask(valid, float(self.eval_ratio), keys)

    def forward(self, vectors: torch.Tensor, valid: torch.Tensor,
                keys: list | None = None) -> torch.Tensor:
        """Replace the masked positions (per token) of vectors [B, U, d] with mask_vector."""
        mask = self._unit_mask(valid, keys)
        if mask is None:
            self.last_masked = 0
            return vectors
        self.last_masked = int(mask.sum())
        fill = self.mask_vector.to(vectors.dtype)
        return torch.where(mask[:, :, None], fill, vectors)

    def mask_input(self, acts: torch.Tensor, act_mask: torch.Tensor, grid: bool,
                   keys: list | None = None) -> torch.Tensor:
        """site=input: mask the adapter input acts [B, N, d_act].

        With grid=True (conv), split the sqrt(N) x sqrt(N) grid into block_size blocks and replace all
        cells per block. With grid=False (point-wise), per token (valid positions of act_mask only).
        """
        if not grid:
            return self.forward(acts, act_mask, keys)
        b, n, _ = acts.shape
        g = math.isqrt(n)
        bs = self.block_size
        if g * g != n or g % bs != 0:
            raise ValueError(
                f"input token count {n} must form a square grid of side {g} that is a multiple of block_size={bs}"
            )
        gb = g // bs
        units = torch.ones(b, gb * gb, dtype=torch.bool, device=acts.device)
        mask = self._unit_mask(units, keys)
        if mask is None:
            self.last_masked = 0
            return acts
        self.last_masked = int(mask.sum())
        cells = (mask.view(b, gb, gb)
                 .repeat_interleave(bs, dim=1).repeat_interleave(bs, dim=2)
                 .reshape(b, n))
        fill = self.mask_vector.to(acts.dtype)
        return torch.where(cells[:, :, None], fill, acts)
