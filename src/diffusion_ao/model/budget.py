"""Parameter-budget resolution (equalize adapter + LoRA totals across adapter types).

When comparing adapter types, **"expressiveness" and "capacity" cannot be separated unless the
total trainable parameter count (module + LoRA) is matched**. This module derives a target total B
from the config's `param_budget` and solves for one of the following to match B:

- `hidden` unset -> solve for the **module hidden width h** (LoRA r stays as in the config)
- `hidden` set, or `linear` (no width) -> solve for the **LoRA r** (alpha keeps the alpha/r ratio)

LoRA parameters per rank are measured on the base model with the same rule as PEFT's
`target_modules="all-linear"` (all `nn.Linear` except the output embedding), so it adapts to a
different decoder without hardcoding.

Which configuration each type resolves to under the config's budget can be checked without
training via `print_budget_table()`.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

import torch
import torch.nn as nn

from .adapter import ADAPTERS, AdapterSpec, adapter_class, adapter_param_count

logger = logging.getLogger(__name__)

DEFAULT_TOL = 0.01  # allowed residual relative to the total (config error if exceeded)


def lora_params_per_r(model: nn.Module) -> int:
    """Trainable LoRA(all-linear) parameters per rank.

    PEFT's `all-linear` targets "all `nn.Linear` except the output embedding" and adds
    `r x (in_features + out_features)` per module (no bias).
    2,621,440 for Llama-3.1-8B (167.77M at r=64).
    """
    output_emb = model.get_output_embeddings() if hasattr(model, "get_output_embeddings") else None
    total = 0
    for _, mod in model.named_modules():
        if isinstance(mod, nn.Linear) and mod is not output_emb:
            total += mod.in_features + mod.out_features
    return total


def trainable_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def lora_param_count(model: nn.Module) -> int:
    """Number of LoRA parameters added by PEFT.

    Not counted via `requires_grad`, so that a checkpoint loaded for evaluation (frozen for
    inference) reports the same value. During training this equals the trainable LoRA count.
    """
    return sum(p.numel() for n, p in model.named_parameters() if "lora_" in n)


@dataclass(frozen=True)
class CapacityPlan:
    """Budget-matching plan (which knob to solve)."""

    target_total: int
    solve: str        # "hidden" | "lora_r"
    reference: str    # description of the reference (for logs / summary)
    tol: float = DEFAULT_TOL


@dataclass(frozen=True)
class CapacityReport:
    """Resolution result. Recorded in the run dir summary / logs."""

    spec: AdapterSpec
    lora_r: int | None
    lora_alpha: int | None
    module_params: int
    lora_params: int
    target_total: int | None = None
    solve: str | None = None
    reference: str = ""

    @property
    def total(self) -> int:
        return self.module_params + self.lora_params

    @property
    def residual(self) -> int:
        return 0 if self.target_total is None else self.total - self.target_total

    @property
    def residual_ratio(self) -> float:
        return 0.0 if not self.target_total else self.residual / self.target_total

    def describe(self) -> str:
        shape = ""
        if self.spec.hidden is not None:
            heads = (f", heads={self.spec.num_heads}"
                     if self.spec.type in ("attn", "transformer") else "")
            shape = f"(h={self.spec.hidden}{heads})"
        head = (
            f"adapter={self.spec.type}{shape}"
            + f" {self.module_params / 1e6:.2f}M"
            f" + LoRA(r={self.lora_r}) {self.lora_params / 1e6:.2f}M"
            f" = {self.total / 1e6:.2f}M"
        )
        if self.target_total is None:
            return head
        return (
            f"{head} / target {self.target_total / 1e6:.2f}M"
            f" ({self.reference}, solved {self.solve}, residual {self.residual:+,d} "
            f"= {self.residual_ratio * 100:+.4f}%)"
        )

    def as_dict(self) -> dict:
        d = {
            "adapter_type": self.spec.type,
            "adapter_hidden": self.spec.hidden,
            "adapter_params": self.module_params,
            "lora_r": self.lora_r,
            "lora_params": self.lora_params,
            "total_params": self.total,
        }
        if self.target_total is not None:
            d.update({
                "target_total_params": self.target_total,
                "budget_reference": self.reference,
                "budget_solved": self.solve,
                "budget_residual": self.residual,
                "budget_residual_ratio": round(self.residual_ratio, 8),
            })
        return d


def _reference_total(budget: dict, per_r: int, d_act: int, d_model: int,
                     default_lora_r: int | None) -> tuple[int, str]:
    """Build the target total parameter count and its description from `param_budget`."""
    total = budget.get("total")
    match = budget.get("match")
    if total is not None and match is not None:
        raise ValueError("param_budget: specify exactly one of total and match")
    if total is not None:
        return int(total), f"explicit total {int(total):,d}"

    if not adapter_class(match).supports_budget:
        raise ValueError(
            f"param_budget.match={match!r} cannot be a budget reference (type excluded from matching)"
        )
    ref = AdapterSpec(
        type=match,
        hidden=budget.get("hidden"),
        num_heads=budget.get("num_heads") or AdapterSpec.num_heads,
        ffn_mult=budget.get("ffn_mult") or AdapterSpec.ffn_mult,
        input_norm=bool(budget.get("input_norm", False)),
    )
    try:
        module = adapter_param_count(ref, d_act, d_model)
    except ValueError as e:
        raise ValueError(f"param_budget.match={match!r}: invalid reference configuration: {e}") from e
    lora_r = budget.get("lora_r")
    if lora_r is None:
        lora_r = default_lora_r
    if lora_r is None:
        raise ValueError("set param_budget.lora_r (the LoRA r of the reference)")
    hidden_txt = f", h={ref.hidden}" if ref.hidden is not None else ""
    return (
        module + per_r * int(lora_r),
        f"reference {match}{hidden_txt} + LoRA(r={lora_r})",
    )


def plan_capacity(budget: dict | None, spec: AdapterSpec, d_act: int, d_model: int,
                  per_r: int, lora_r: int | None) -> CapacityPlan | None:
    """Plan budget matching. Returns None if `budget` is empty (no adjustment)."""
    if not budget or (budget.get("total") is None and budget.get("match") is None):
        return None
    if not adapter_class(spec.type).supports_budget:
        raise ValueError(
            f"adapter type={spec.type!r} does not support param_budget matching"
            " (its input information differs, so matching parameter counts would not make a fair"
            " comparison; set adapter.param_budget: null)"
        )
    target, reference = _reference_total(budget, per_r, d_act, d_model, lora_r)
    cls = adapter_class(spec.type)
    solve = "hidden" if (cls.has_hidden and spec.hidden is None) else "lora_r"
    tol = budget.get("tol")
    return CapacityPlan(target_total=target, solve=solve, reference=reference,
                        tol=DEFAULT_TOL if tol is None else float(tol))


def solve_hidden(spec: AdapterSpec, d_act: int, d_model: int, target_module: int) -> int:
    """Hidden width h whose module parameter count is closest to `target_module`.

    The parameter count is monotonic in h, so bracket it by bisection and return whichever of the
    two neighboring steps (multiples of the head count for `attn` types) has the smaller residual.
    """
    cls = adapter_class(spec.type)
    if not cls.has_hidden:
        raise ValueError(f"adapter type={spec.type} has no hidden width, cannot solve for h")
    step = cls.hidden_step(spec)

    def params(units: int) -> int:
        return adapter_param_count(spec.with_hidden(units * step), d_act, d_model)

    if params(1) > target_module:
        raise ValueError(
            f"parameter budget {target_module:,d} is too small"
            f" (type={spec.type} needs {params(1):,d} even at the minimum h={step}). "
            "Increase param_budget or lower the LoRA r"
        )
    lo, hi = 1, 2
    while params(hi) < target_module:
        lo, hi = hi, hi * 2
        if hi > 1 << 24:
            raise ValueError("hidden-width search diverged (check param_budget)")
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if params(mid) <= target_module:
            lo = mid
        else:
            hi = mid
    best = min((lo, hi), key=lambda u: abs(params(u) - target_module))
    return best * step


def solve_lora_r(target_total: int, module_params: int, per_r: int,
                 lora_r: int | None, lora_alpha: int | None) -> tuple[int, int]:
    """LoRA (r, alpha) matching the total to the budget with the module fixed.

    alpha keeps the config's alpha/r ratio, since the scale `alpha/r` determines how training
    behaves (the conventional 2r if the config has no r).
    """
    r = round((target_total - module_params) / per_r)
    if r < 1:
        raise ValueError(
            f"module too large for parameter budget {target_total:,d}"
            f" (module {module_params:,d}, LoRA per rank {per_r:,d})"
        )
    if lora_r and lora_alpha:
        alpha = max(1, round(lora_alpha * r / lora_r))
    else:
        alpha = 2 * r
    return r, alpha


def decoder_capacity(model_id: str) -> tuple[int, int]:
    """Decoder (LoRA parameters per rank, hidden_size).

    Builds only the structure on the meta device, so no weights are downloaded or allocated
    (fetching the config file needs the HF cache or network access).
    """
    from transformers import AutoConfig, AutoModelForCausalLM

    config = AutoConfig.from_pretrained(model_id)
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(config)
    return lora_params_per_r(model), config.hidden_size


def resolve_for_type(type_name: str, adapter_cfg: dict, budget: dict,
                     d_act: int, d_model: int, per_r: int,
                     lora_r: int, lora_alpha: int) -> CapacityReport:
    """Solve, without training, which configuration type `type_name` resolves to under the budget."""
    spec = AdapterSpec(
        type=type_name,
        hidden=adapter_cfg.get("hidden") if adapter_cfg.get("type") == type_name else None,
        num_heads=adapter_cfg.get("num_heads", AdapterSpec.num_heads),
        ffn_mult=adapter_cfg.get("ffn_mult", AdapterSpec.ffn_mult),
        input_norm=bool(adapter_cfg.get("input_norm", False)),
        cond_dim=adapter_cfg.get("cond_dim", AdapterSpec.cond_dim),
        groups=adapter_cfg.get("groups", AdapterSpec.groups),
        stages=adapter_cfg.get("stages", AdapterSpec.stages),
        stage_kernels=adapter_cfg.get("stage_kernels"),
        norm=adapter_cfg.get("norm", AdapterSpec.norm),
    )
    if not adapter_class(type_name).has_hidden:
        spec = spec.with_hidden(None)
    plan = plan_capacity(budget, spec, d_act, d_model, per_r, lora_r)
    r, alpha = lora_r, lora_alpha
    if plan is not None and plan.solve == "lora_r":
        r, alpha = solve_lora_r(
            plan.target_total, adapter_param_count(spec, d_act, d_model),
            per_r, lora_r, lora_alpha,
        )
    elif plan is not None:
        spec = spec.with_hidden(solve_hidden(spec, d_act, d_model,
                                             plan.target_total - per_r * r))
    return CapacityReport(
        spec=spec, lora_r=r, lora_alpha=alpha,
        module_params=adapter_param_count(spec, d_act, d_model),
        lora_params=per_r * r,
        target_total=plan.target_total if plan else None,
        solve=plan.solve if plan else None,
        reference=plan.reference if plan else "",
    )


def check_residual(report: CapacityReport, tol: float) -> None:
    if report.target_total is None:
        return
    if abs(report.residual_ratio) > tol:
        raise ValueError(
            f"cannot match the parameter budget: {report.describe()}. "
            f"Residual exceeds the tolerance of {tol * 100:.2f}%"
            " (adjust param_budget.hidden or lora_r, or set tol explicitly)"
        )


def print_budget_table(cfg, d_act: int) -> None:
    """Print a table of the configuration each adapter type resolves to under the config's budget."""
    tcfg = cfg.training
    adapter_cfg = tcfg.adapter.as_dict()
    budget = adapter_cfg.pop("param_budget")
    per_r, d_model = decoder_capacity(tcfg.decoder_model_id)
    print(f"decoder={tcfg.decoder_model_id} d_model={d_model} d_act={d_act}")
    print(f"LoRA(all-linear) per rank: {per_r:,d} parameters")
    if not any(budget.get(k) is not None for k in ("total", "match")):
        print("param_budget not set (no budget matching)")
    header = f"{'type':12s} {'hidden':>7s} {'module':>14s} {'lora_r':>7s} " \
             f"{'lora':>14s} {'total':>14s} {'residual':>12s}"
    print(header)
    print("-" * len(header))
    for name in ADAPTERS:
        try:
            rep = resolve_for_type(name, adapter_cfg, budget, d_act, d_model, per_r,
                                   tcfg.lora.r, tcfg.lora.alpha)
        except ValueError as e:
            print(f"{name:12s} cannot resolve: {e}")
            continue
        mark = " <-" if name == adapter_cfg.get("type") else ""
        print(f"{name:12s} {str(rep.spec.hidden or '-'):>7s} {rep.module_params:>14,d} "
              f"{rep.lora_r:>7d} {rep.lora_params:>14,d} {rep.total:>14,d} "
              f"{rep.residual_ratio * 100:>11.4f}%{mark}")
