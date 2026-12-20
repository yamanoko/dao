"""Adapters: modules mapping diffusion-model activations to the decoder hidden dimension.

Types satisfying `forward(acts[B,K,d_act], mask[B,K], cond=None) -> [B,M,d_model]` are
registered in `ADAPTERS` and selected by the config key `training.adapter.type`.

Design assumptions:
- Point-wise types (linear/lowrank/mlp/attn/transformer) map **M = K output tokens 1:1 to the
  inputs** (masked positions are 0) and have no positional embedding. The K tokens are a random
  sample of all patches, so their order is meaningless, and spatial position and sigma are already
  embedded in the activations by the diffusion model (permutation equivariance is the right
  property). Layer and stream are given in natural language by the prompt header.
- The grid type (`conv`) **compresses the full img-stream grid N = g x g into a fixed M tokens**
  (`output_tokens()` returns M; the collator uses it for the number of placeholders). The order is
  fixed (row-major), so it has a 2D positional embedding, and FiLM conditioning on (layer, sigma)
  lets one module serve all (layer, timestep) pairs. It cannot be combined with padding or token
  subsampling. Per-stage conv kernels (`stage_kernels`) and the normalization type (`norm`)
  control the receptive field: with `[[2,1],[2,1]]` + `token`, each output token depends only on
  its own 4x4 block (no mixing across tokens; see `receptive_field()`).
- Injection is `h + ||h|| * v / (||v|| + eps)` (`injection.py`; embed_replace is the analogous
  replace), so **the overall output scale does not matter** (direction only). Zero-initializing the
  output is forbidden since the gradient blows up as 1/eps.
- Each type has an analytic `param_count()`, which `budget.py` uses to solve for the width h /
  LoRA rank r that equalizes the total "module + LoRA" parameter count across types.
  A mismatch with the implementation would break the budget, so `tests/test_adapter_modules.py`
  checks it against the actual count. `conv` is excluded from budget matching (`supports_budget = False`).
"""
from __future__ import annotations

import functools
import math
from dataclasses import asdict, dataclass, fields

import torch
import torch.nn as nn


@dataclass(frozen=True)
class AdapterSpec:
    """Adapter configuration (final values after budget resolution). Saved as-is in checkpoints."""

    type: str = "linear"
    hidden: int | None = None   # hidden width; always None for linear (no width)
    num_heads: int = 8
    ffn_mult: int = 4
    dropout: float = 0.0
    input_norm: bool = False    # input RMSNorm(d_act); off by default (plain linear projection)
    cond_dim: int = 256         # conv: dimension of the FiLM condition (layer, sigma) embedding
    groups: int = 32            # conv: GroupNorm groups (must divide hidden; norm=group only)
    stages: int = 2             # conv: number of stride-2 stages (M = (sqrt(N) / 2^stages)^2)
    # conv: per-stage [stride-2 conv, stride-1 conv] kernels. None = [3,3] for every stage
    stage_kernels: list[list[int]] | None = None
    # conv: FiLM normalization. group = GroupNorm (stats across positions) / token = per position over channels
    norm: str = "group"

    @classmethod
    def from_dict(cls, data: dict | None) -> "AdapterSpec":
        """Build from a dict. Legacy checkpoints without `adapter` are read as linear."""
        if not data:
            return cls()
        known = {f.name for f in fields(cls)}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"unknown keys in adapter config: {sorted(unknown)}")
        return cls(**data)

    def as_dict(self) -> dict:
        return asdict(self)

    def with_hidden(self, hidden: int | None) -> "AdapterSpec":
        return AdapterSpec(**{**asdict(self), "hidden": hidden})


class BaseAdapter(nn.Module):
    """Base class of all adapters. Shares mask handling and dtype casting.

    Subclasses implement `_transform(x[B,K,d_act], mask[B,K]) -> [B,K,d_model]` and the
    classmethod `_body_params()`. Grid types override `forward` entirely.
    """

    #: whether the type has a hidden width h (if False, budget matching solves for LoRA r)
    has_hidden: bool = True
    #: whether param_budget matching applies (a budget on a False type is a config error)
    supports_budget: bool = True
    #: whether the input must be the full grid (True types cannot use padding / token subsampling)
    grid_input: bool = False

    def __init__(self, d_act: int, d_model: int, spec: AdapterSpec | None = None) -> None:
        super().__init__()
        self.d_act = d_act
        self.d_model = d_model
        self.spec = spec or AdapterSpec(type="linear")
        self.norm = nn.RMSNorm(d_act) if self.spec.input_norm else None

    # ---- shared logic ---------------------------------------------------------

    def output_tokens(self, n_input: int) -> int:
        """Number of output tokens M (= placeholders) for n input tokens. Identity by default."""
        return n_input

    def output_tokens_fn(self):
        """Return a picklable function with the same mapping as `output_tokens` that does **not**
        reference the module.

        The collator is pickled to DataLoader workers (the default start method in Python 3.14 is
        forkserver). Passing a bound method pickles the whole adapter (GPU parameters) too, so each
        worker creates a CUDA context and exhausts GPU memory (OOM when workers start). Workers only
        need the integer mapping, so pass a function closing over just the needed settings.
        """
        return _identity_tokens

    def forward(
        self, acts: torch.Tensor, mask: torch.Tensor, cond: dict | None = None
    ) -> torch.Tensor:
        """Return injection vectors [B,M,d_model] (M=K for point-wise types; padding positions are 0).

        cond is {"layer": Long[B], "sigma": Float[B]} (always passed by the collator).
        Unused by point-wise types.
        """
        x = acts.to(self._param_dtype())
        if self.norm is not None:
            x = self.norm(x)
        v = self._transform(x, mask)
        return v * mask[:, :, None].to(v.dtype)

    def _param_dtype(self) -> torch.dtype:
        return next(self.parameters()).dtype

    def _transform(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    # ---- parameter count (analytic, for budget resolution) -------------------

    @classmethod
    def param_count(cls, d_act: int, d_model: int, spec: AdapterSpec) -> int:
        norm = d_act if spec.input_norm else 0
        return norm + cls._body_params(d_act, d_model, spec)

    @classmethod
    def _body_params(cls, d_act: int, d_model: int, spec: AdapterSpec) -> int:
        raise NotImplementedError

    @classmethod
    def hidden_step(cls, spec: AdapterSpec) -> int:
        """Width granularity (`attn` types need the width to be divisible by the head count)."""
        return 1

    @classmethod
    def validate(cls, spec: AdapterSpec) -> None:
        if cls.has_hidden and (spec.hidden is None or spec.hidden < 1):
            raise ValueError(
                f"adapter type={spec.type} needs a hidden width"
                " (set adapter.hidden or let adapter.param_budget resolve it)"
            )
        if not cls.has_hidden and spec.hidden is not None:
            raise ValueError(
                f"adapter type={spec.type} has no hidden width (hidden cannot be set)"
            )


class LinearAdapter(BaseAdapter):
    """AO-style linear projection only. Reference module with no width degree of freedom."""

    has_hidden = False

    def __init__(self, d_act: int = 1536, d_model: int = 4096,
                 spec: AdapterSpec | None = None) -> None:
        super().__init__(d_act, d_model, spec)
        self.proj = nn.Linear(d_act, d_model)

    def _transform(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return self.proj(x)

    @classmethod
    def _body_params(cls, d_act: int, d_model: int, spec: AdapterSpec) -> int:
        return d_act * d_model + d_model


class LowRankAdapter(BaseAdapter):
    """Low-rank linear `d_act->h->d_model` (no nonlinearity).

    Control: the gap to `linear` is the cost of the rank reduction. Since `mlp` has 3 layers,
    the gap to `mlp` combines "nonlinearity + depth".
    """

    def __init__(self, d_act: int, d_model: int, spec: AdapterSpec) -> None:
        super().__init__(d_act, d_model, spec)
        h = spec.hidden
        self.down = nn.Linear(d_act, h, bias=False)
        self.up = nn.Linear(h, d_model)

    def _transform(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return self.up(self.down(x))

    @classmethod
    def _body_params(cls, d_act: int, d_model: int, spec: AdapterSpec) -> int:
        h = spec.hidden
        return d_act * h + h * d_model + d_model


class MlpAdapter(BaseAdapter):
    """3-layer MLP `d_act->h->GELU->h->GELU->d_model` (independent per token).

    Both hidden layers have width h. The parameter count is quadratic in h, so for the same budget
    h is narrower than with 2 layers (budget bisection still works since it is monotonic).
    """

    def __init__(self, d_act: int, d_model: int, spec: AdapterSpec) -> None:
        super().__init__(d_act, d_model, spec)
        h = spec.hidden
        self.fc1 = nn.Linear(d_act, h)
        self.act = nn.GELU()
        self.drop = nn.Dropout(spec.dropout)
        self.fc2 = nn.Linear(h, h)
        self.fc3 = nn.Linear(h, d_model)

    def _transform(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        z = self.drop(self.act(self.fc1(x)))
        z = self.drop(self.act(self.fc2(z)))
        return self.fc3(z)

    @classmethod
    def _body_params(cls, d_act: int, d_model: int, spec: AdapterSpec) -> int:
        h = spec.hidden
        return (d_act * h + h) + (h * h + h) + (h * d_model + d_model)


class AttentionAdapter(BaseAdapter):
    """Self-attention over the K activation tokens, then projection.

    `in_proj` reduces to h dims, one pre-norm residual MHSA is applied, and `out_proj` maps to the
    decoder dim. The key difference from the point-wise types (linear/lowrank/mlp) is that token
    i's injection vector can carry information from other tokens.

    Padding tokens are excluded via `key_padding_mask`, so outputs for valid tokens do not depend
    on the K (amount of padding) of other examples in the batch.
    """

    def __init__(self, d_act: int, d_model: int, spec: AdapterSpec) -> None:
        super().__init__(d_act, d_model, spec)
        h = spec.hidden
        self.in_proj = nn.Linear(d_act, h)
        self.ln_attn = nn.LayerNorm(h)
        self.attn = nn.MultiheadAttention(
            h, spec.num_heads, dropout=spec.dropout, batch_first=True
        )
        self.drop = nn.Dropout(spec.dropout)
        self.out_proj = nn.Linear(h, d_model)

    @staticmethod
    def _key_padding_mask(mask: torch.Tensor) -> torch.Tensor:
        """True = ignored position. Rows with no valid position are unmasked to avoid NaN."""
        kpm = ~mask.bool()
        all_masked = kpm.all(dim=1)
        if bool(all_masked.any()):
            kpm = kpm.clone()
            kpm[all_masked] = False
        return kpm

    def _mix(self, z: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        zn = self.ln_attn(z)
        out, _ = self.attn(
            zn, zn, zn,
            key_padding_mask=self._key_padding_mask(mask),
            need_weights=False,
        )
        return z + self.drop(out)

    def _transform(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return self.out_proj(self._mix(self.in_proj(x), mask))

    @classmethod
    def _body_params(cls, d_act: int, d_model: int, spec: AdapterSpec) -> int:
        h = spec.hidden
        in_proj = d_act * h + h
        ln = 2 * h
        mha = 4 * h * h + 4 * h  # in_proj_weight/bias(3h) + out_proj(h*h+h)
        out = h * d_model + d_model
        return in_proj + ln + mha + out

    @classmethod
    def hidden_step(cls, spec: AdapterSpec) -> int:
        return spec.num_heads

    @classmethod
    def validate(cls, spec: AdapterSpec) -> None:
        super().validate(spec)
        if spec.num_heads < 1:
            raise ValueError("adapter.num_heads must be >= 1")
        if spec.hidden % spec.num_heads != 0:
            raise ValueError(
                f"adapter.hidden={spec.hidden} is not divisible by num_heads={spec.num_heads}"
                " (per-head dimension undefined)"
            )


class TransformerAdapter(AttentionAdapter):
    """One transformer block (MHSA + FFN). Upper bound on expressiveness."""

    def __init__(self, d_act: int, d_model: int, spec: AdapterSpec) -> None:
        super().__init__(d_act, d_model, spec)
        h = spec.hidden
        self.ln_ffn = nn.LayerNorm(h)
        self.ffn = nn.Sequential(
            nn.Linear(h, spec.ffn_mult * h),
            nn.GELU(),
            nn.Dropout(spec.dropout),
            nn.Linear(spec.ffn_mult * h, h),
        )

    def _transform(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        z = self._mix(self.in_proj(x), mask)
        z = z + self.drop(self.ffn(self.ln_ffn(z)))
        return self.out_proj(z)

    @classmethod
    def _body_params(cls, d_act: int, d_model: int, spec: AdapterSpec) -> int:
        h, m = spec.hidden, spec.ffn_mult
        ffn = 2 * h + (h * m * h + m * h) + (m * h * h + h)  # ln_ffn + 2-layer FFN
        return super()._body_params(d_act, d_model, spec) + ffn


#: max block index the conv adapter's layer embedding supports (SD3.5 Medium uses 0..23)
MAX_LAYER_EMBEDDINGS = 64
#: allowed kernel sizes for the conv adapter's stride-2 / stride-1 convs
DOWN_KERNELS = (2, 3)
REFINE_KERNELS = (1, 3)
#: FiLM normalization types for the conv adapter
NORM_MODES = ("group", "token")
#: per-stage kernels when `stage_kernels` is unset
DEFAULT_STAGE_KERNEL = (3, 3)


def resolve_stage_kernels(spec: AdapterSpec) -> list[tuple[int, int]]:
    """Normalize spec `stage_kernels` to (k_down, k_refine) per stage.

    If unset, every stage is (3, 3). If set, checks that its length equals the number of stages
    and each element is two ints [stride-2 conv kernel, stride-1 conv kernel].
    """
    if spec.stage_kernels is None:
        return [DEFAULT_STAGE_KERNEL] * spec.stages
    kernels = [tuple(int(v) for v in k) for k in spec.stage_kernels]
    if len(kernels) != spec.stages:
        raise ValueError(
            f"adapter.stage_kernels length {len(kernels)} does not match stages={spec.stages}"
        )
    for k in kernels:
        if len(k) != 2:
            raise ValueError(f"each adapter.stage_kernels element must be two ints [down, refine]: {list(k)}")
        if k[0] not in DOWN_KERNELS or k[1] not in REFINE_KERNELS:
            raise ValueError(
                f"adapter.stage_kernels={[list(x) for x in kernels]}: stride-2 kernel must be one of {DOWN_KERNELS}, "
                f"stride-1 kernel one of {REFINE_KERNELS}"
            )
    return kernels


def conv_receptive_field(kernels: list[tuple[int, int]]) -> tuple[int, int]:
    """Return (receptive field side, input cells per output token) in input-grid units.

    Computed along the main path stage = [stride-2 conv(k_down) -> stride-1 conv(k_refine)]
    (the skip path AvgPool2 + 1x1 is narrower). (3,3)x2 gives 19, (2,1)x2 gives 4.
    """
    rf, jump = 1, 1
    for k_down, k_refine in kernels:
        rf += (k_down - 1) * jump
        jump *= 2
        rf += (k_refine - 1) * jump
    return rf, jump
#: default side length of the conv adapter's 2D grid (SD3.5 Medium @512px: 32x32 = 1024 tokens)
DEFAULT_GRID_SIZE = 32


def _sinusoidal_embedding(x: torch.Tensor, dim: int) -> torch.Tensor:
    """Sinusoidal embedding [B,dim] of continuous values [B] (same form as diffusion timestep embeddings)."""
    half = dim // 2
    freqs = torch.exp(
        -math.log(10000.0)
        * torch.arange(half, device=x.device, dtype=torch.float32) / half
    )
    args = x.float()[:, None] * freqs[None, :]
    return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class _FiLMGroupNorm(nn.Module):
    """Non-affine normalization + (gamma, beta) from a condition vector: `y = Norm(y) * (1+gamma) + beta`.

    mode="group": GroupNorm (statistics across all positions in a sample; default).
    mode="token": normalize over channels only, per position (LayerNorm-like). It has no
    cross-position statistics, so combined with `stage_kernels=[[2,1],[2,1]]` the output tokens
    are fully independent of each other.
    The gamma/beta Linear is zero-initialized, so it starts as a plain normalization
    (it is not the final layer, so the no-zero-init rule does not apply).
    """

    def __init__(self, h: int, groups: int, cond_dim: int, mode: str = "group") -> None:
        super().__init__()
        if mode not in NORM_MODES:
            raise ValueError(f"unknown normalization: {mode!r} (choices: {', '.join(NORM_MODES)})")
        self.mode = mode
        self.gn = nn.GroupNorm(groups, h, affine=False) if mode == "group" else None
        self.h = h
        self.film = nn.Linear(cond_dim, 2 * h)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)

    def _normalize(self, x: torch.Tensor) -> torch.Tensor:
        if self.gn is not None:
            return self.gn(x)
        # normalize over channels at each position of [B,C,H,W] (same eps as GroupNorm)
        y = torch.nn.functional.layer_norm(
            x.permute(0, 2, 3, 1).contiguous(), (self.h,), eps=1e-5
        )
        return y.permute(0, 3, 1, 2)

    def forward(self, x: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
        gamma, beta = self.film(e)[:, :, None, None].chunk(2, dim=1)
        return self._normalize(x) * (1.0 + gamma) + beta


class _GridResBlock(nn.Module):
    """Stride-2 residual conv block
    (FiLM-Norm -> SiLU -> Conv(k_down, stride 2) -> FiLM-Norm -> SiLU -> Conv(k_refine),
    skip = AvgPool2 + 1x1). Default (3, 3). With (2, 1) it becomes an unpadded 2x2 stride-2 conv
    and a 1x1 conv, so each output position sees only its own non-overlapping 2x2 patch."""

    def __init__(self, h: int, groups: int, cond_dim: int,
                 k_down: int = 3, k_refine: int = 3, norm: str = "group") -> None:
        super().__init__()
        self.norm1 = _FiLMGroupNorm(h, groups, cond_dim, norm)
        self.conv1 = nn.Conv2d(h, h, k_down, stride=2, padding=(k_down - 1) // 2)
        self.norm2 = _FiLMGroupNorm(h, groups, cond_dim, norm)
        self.conv2 = nn.Conv2d(h, h, k_refine, padding=(k_refine - 1) // 2)
        self.skip = nn.Sequential(nn.AvgPool2d(2), nn.Conv2d(h, h, 1))
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
        y = self.conv1(self.act(self.norm1(x, e)))
        y = self.conv2(self.act(self.norm2(y, e)))
        return y + self.skip(x)


def _identity_tokens(n_input: int) -> int:
    return n_input


def _grid_output_tokens(n_input: int, stages: int) -> int:
    """Number of output tokens (g/2^stages)^2 when a square grid N=g^2 is compressed by `stages` stride-2 stages."""
    g = math.isqrt(n_input)
    if g * g != n_input:
        raise ValueError(f"conv adapter input token count {n_input} is not a square grid")
    m_side = g >> stages
    if m_side << stages != g or m_side < 1:
        raise ValueError(
            f"grid side {g} is not divisible by stride-2 x {stages} stages"
        )
    return m_side * m_side


class GridConvAdapter(BaseAdapter):
    """Compress the full img-stream grid [B, g^2, d_act] to M = (g/2^stages)^2 tokens with a conv
    pyramid (similar to C-Abstractor). One module is shared across all (layer, timestep) pairs;
    distribution differences are absorbed by FiLM conditioning on (layer, sigma).

    RMSNorm -> 1x1 Conv(d_act->h) -> +2D positional embedding -> stride-2 ResBlock x stages ->
    FiLM-GN -> SiLU -> flatten -> Linear(h->d_model).

    Unlike the point-wise types, padding (mask=False) and token subsampling are not supported.
    Excluded from `param_budget` matching (`supports_budget = False`).
    """

    has_hidden = True
    supports_budget = False
    grid_input = True

    def __init__(
        self,
        d_act: int,
        d_model: int,
        spec: AdapterSpec,
        grid_size: int = DEFAULT_GRID_SIZE,
    ) -> None:
        super().__init__(d_act, d_model, spec)
        h, c = spec.hidden, spec.cond_dim
        self.grid_size = grid_size
        self.kernels = resolve_stage_kernels(spec)
        self.norm_in = nn.RMSNorm(d_act)
        self.stem = nn.Conv2d(d_act, h, 1)
        # positional embedding is zero-initialized (starts as the stem output; position is learned)
        self.pos_emb = nn.Parameter(torch.zeros(1, h, grid_size, grid_size))
        self.layer_emb = nn.Embedding(MAX_LAYER_EMBEDDINGS, c)
        self.sigma_proj = nn.Linear(c, c)
        self.blocks = nn.ModuleList(
            [_GridResBlock(h, spec.groups, c, k_down, k_refine, spec.norm)
             for k_down, k_refine in self.kernels]
        )
        self.norm_out = _FiLMGroupNorm(h, spec.groups, c, spec.norm)
        self.act = nn.SiLU()
        self.out = nn.Linear(h, d_model)

    # ---- locality -------------------------------------------------------------

    def receptive_field(self) -> int:
        """Side of the input grid one output token sees (main-path value of `conv_receptive_field`).

        With norm=group, GroupNorm statistics weakly couple all positions, so the tokens are
        "fully independent of other tokens" only with norm=token.
        """
        return conv_receptive_field(self.kernels)[0]

    def describe_locality(self) -> str:
        rf, jump = conv_receptive_field(self.kernels)
        overlap = max(0, rf - jump) / rf
        return (f"kernels={[list(k) for k in self.kernels]} norm={self.spec.norm} "
                f"receptive_field={rf}x{rf} own_region={jump}x{jump} neighbor_overlap={overlap:.0%}")

    # ---- contract -------------------------------------------------------------

    def output_tokens(self, n_input: int) -> int:
        return _grid_output_tokens(n_input, self.spec.stages)

    def output_tokens_fn(self):
        # close over stages only (no reference to the module or its parameters)
        return functools.partial(_grid_output_tokens, stages=self.spec.stages)

    def _condition(self, cond: dict, dtype: torch.dtype) -> torch.Tensor:
        layer = cond["layer"]
        sigma = cond["sigma"]
        if int(layer.max()) >= MAX_LAYER_EMBEDDINGS or int(layer.min()) < 0:
            raise ValueError(
                f"layer index {layer.tolist()} is outside the embedding range 0..{MAX_LAYER_EMBEDDINGS - 1}"
            )
        # embed sigma on the same x1000 time scale as the prompt header
        s = _sinusoidal_embedding(sigma.float() * 1000.0, self.spec.cond_dim).to(dtype)
        return torch.nn.functional.silu(self.layer_emb(layer) + self.sigma_proj(s))

    def forward(
        self, acts: torch.Tensor, mask: torch.Tensor, cond: dict | None = None
    ) -> torch.Tensor:
        if cond is None or "layer" not in cond or "sigma" not in cond:
            raise ValueError("conv adapter requires cond={'layer','sigma'}")
        if not bool(mask.all()):
            raise ValueError(
                "conv adapter cannot handle padding (all tokens required for every example;"
                " disable token_sampling and use a cache with store_tokens: null)"
            )
        b, n, d = acts.shape
        g = self.grid_size
        if n != g * g:
            raise ValueError(
                f"input token count {n} does not match grid {g}x{g}"
                " (check the store_tokens/pool_img settings of the cache)"
            )
        dtype = self._param_dtype()
        x = self.norm_in(acts.to(dtype))
        x = x.transpose(1, 2).reshape(b, d, g, g)
        x = self.stem(x) + self.pos_emb
        e = self._condition(cond, dtype)
        for blk in self.blocks:
            x = blk(x, e)
        x = self.act(self.norm_out(x, e))
        return self.out(x.flatten(2).transpose(1, 2))

    # ---- parameter count ------------------------------------------------------

    @classmethod
    def _body_params(cls, d_act: int, d_model: int, spec: AdapterSpec) -> int:
        h, c, g = spec.hidden, spec.cond_dim, DEFAULT_GRID_SIZE
        film_sites = 2 * spec.stages + 1
        norm_in = d_act
        stem = d_act * h + h
        pos = h * g * g
        cond = MAX_LAYER_EMBEDDINGS * c + (c * c + c)
        film = film_sites * (c * 2 * h + 2 * h)
        blocks = sum(
            (k_down * k_down * h * h + h) + (k_refine * k_refine * h * h + h) + (h * h + h)
            for k_down, k_refine in resolve_stage_kernels(spec)
        )
        out = h * d_model + d_model
        return norm_in + stem + pos + cond + film + blocks + out

    @classmethod
    def hidden_step(cls, spec: AdapterSpec) -> int:
        return spec.groups if spec.norm == "group" else 1

    @classmethod
    def validate(cls, spec: AdapterSpec) -> None:
        super().validate(spec)
        if spec.input_norm:
            raise ValueError(
                "conv adapter always has a built-in input RMSNorm (input_norm cannot be set)"
            )
        if spec.stages < 1:
            raise ValueError("adapter.stages must be >= 1")
        if spec.norm not in NORM_MODES:
            raise ValueError(
                f"adapter.norm={spec.norm!r} is unknown (choices: {', '.join(NORM_MODES)})"
            )
        if spec.norm == "group" and (spec.groups < 1 or spec.hidden % spec.groups != 0):
            raise ValueError(
                f"adapter.hidden={spec.hidden} is not divisible by groups={spec.groups}"
            )
        resolve_stage_kernels(spec)  # checks length and allowed kernels
        if spec.cond_dim < 2 or spec.cond_dim % 2 != 0:
            raise ValueError("adapter.cond_dim must be an even number >= 2 (half sin, half cos)")


ADAPTERS: dict[str, type[BaseAdapter]] = {
    "linear": LinearAdapter,
    "lowrank": LowRankAdapter,
    "mlp": MlpAdapter,
    "attn": AttentionAdapter,
    "transformer": TransformerAdapter,
    "conv": GridConvAdapter,
}

#: legacy alias. Linear adapter (compatible with existing checkpoints' `proj.weight`/`proj.bias`)
ActivationAdapter = LinearAdapter


def adapter_class(type_name: str) -> type[BaseAdapter]:
    if type_name not in ADAPTERS:
        raise ValueError(
            f"unknown adapter type: {type_name!r} (choices: {', '.join(ADAPTERS)})"
        )
    return ADAPTERS[type_name]


def adapter_param_count(spec: AdapterSpec, d_act: int, d_model: int) -> int:
    """Parameter count for the spec (analytic; computed without building the module)."""
    cls = adapter_class(spec.type)
    cls.validate(spec)
    return cls.param_count(d_act, d_model, spec)


def build_adapter(spec: AdapterSpec, d_act: int, d_model: int) -> BaseAdapter:
    cls = adapter_class(spec.type)
    cls.validate(spec)
    return cls(d_act, d_model, spec)
