"""Method A: a block-restricted PEFT LoRA on the SD3.5 transformer, saved and reloaded in diffusers format.

- `add_adapter` does not touch the base model's requires_grad, so the whole transformer is frozen first.
- Saving uses `get_peft_model_state_dict` -> `StableDiffusion3Pipeline.save_lora_weights`
  (`pytorch_lora_weights.safetensors` with the `transformer.` prefix, loadable as a standard diffusers LoRA).
  A `lora_config.json` is written alongside for re-attaching.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import torch

from ..io_retry import retry_mkdir, retry_write

WEIGHT_NAME = "pytorch_lora_weights.safetensors"
CONFIG_NAME = "lora_config.json"
ADAPTER_NAME = "default"


def lora_target_regex(target_modules: list[str], max_block: int, transformer=None) -> str:
    """Regex matching only the attention linear layers of blocks 0..max_block (PEFT full-matches the string).

    With a FLUX.2 transformer, max_block is a global block index and single-stream blocks get their fused
    attention projections (`dm/ops.lora_target_regex`)."""
    from ..dm import ops

    return ops.lora_target_regex(transformer, target_modules, max_block)


def add_steer_lora(transformer, r: int, alpha: int, dropout: float, target_modules: list[str],
                   max_block: int, adapter_name: str = ADAPTER_NAME) -> list[torch.nn.Parameter]:
    """Freeze the transformer, attach the restricted LoRA, and return the trainable (LoRA-only) parameters."""
    from peft import LoraConfig

    for p in transformer.parameters():
        p.requires_grad_(False)
    cfg = LoraConfig(r=int(r), lora_alpha=int(alpha), lora_dropout=float(dropout),
                     init_lora_weights="gaussian",
                     target_modules=lora_target_regex(target_modules, max_block, transformer))
    transformer.add_adapter(cfg, adapter_name=adapter_name)
    transformer.eval()   # modules added by PEFT start in train mode; make them deterministic
    params = [p for n, p in transformer.named_parameters() if "lora_" in n]
    if not params:
        raise RuntimeError("LoRA was not attached to any layer (check target_modules / max_block)")
    for p in params:
        p.requires_grad_(True)
    return params


def lora_param_count(transformer) -> int:
    return sum(p.numel() for n, p in transformer.named_parameters() if "lora_" in n)


def save_steer_lora(transformer, out_dir: str | Path, r: int, alpha: int, dropout: float,
                    target_modules: list[str], max_block: int, meta: dict | None = None,
                    adapter_name: str = ADAPTER_NAME) -> Path:
    from peft.utils import get_peft_model_state_dict
    from safetensors.torch import save_file

    from ..dm import ops

    out_dir = Path(out_dir)
    retry_mkdir(out_dir)
    sd = get_peft_model_state_dict(transformer, adapter_name=adapter_name)
    sd = {k: v.detach().to("cpu", torch.float32).contiguous() for k, v in sd.items()}
    if ops.is_flux2(transformer):
        # plain safetensors with the diffusers `transformer.` prefix (load_steer_lora strips it)
        retry_write(lambda: save_file({f"transformer.{k}": v for k, v in sd.items()},
                                      str(out_dir / WEIGHT_NAME)), out_dir / WEIGHT_NAME)
    else:
        from diffusers import StableDiffusion3Pipeline

        retry_write(lambda: StableDiffusion3Pipeline.save_lora_weights(
            str(out_dir), transformer_lora_layers=sd, weight_name=WEIGHT_NAME), out_dir / WEIGHT_NAME)
    config = {"r": int(r), "alpha": int(alpha), "dropout": float(dropout),
              "target_modules": list(target_modules), "max_block": int(max_block),
              "target_regex": lora_target_regex(target_modules, max_block, transformer),
              "n_tensors": len(sd), **(meta or {})}
    retry_write(lambda: (out_dir / CONFIG_NAME).write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8"), out_dir / CONFIG_NAME)
    return out_dir


def load_steer_lora(transformer, ckpt_dir: str | Path, adapter_name: str = ADAPTER_NAME) -> dict:
    """Re-attach a saved LoRA to the transformer (returned frozen and disabled; enable with enable_adapters)."""
    from peft import LoraConfig
    from peft.utils import set_peft_model_state_dict
    from safetensors.torch import load_file

    ckpt_dir = Path(ckpt_dir)
    with open(ckpt_dir / CONFIG_NAME, encoding="utf-8") as f:
        config = json.load(f)
    for p in transformer.parameters():
        p.requires_grad_(False)
    cfg = LoraConfig(r=config["r"], lora_alpha=config["alpha"], lora_dropout=0.0,
                     init_lora_weights="gaussian", target_modules=config["target_regex"])
    transformer.add_adapter(cfg, adapter_name=adapter_name)
    transformer.eval()
    raw = load_file(str(ckpt_dir / WEIGHT_NAME))
    sd = {}
    for k, v in raw.items():
        key = k[len("transformer."):] if k.startswith("transformer.") else k
        sd[key] = v
    result = set_peft_model_state_dict(transformer, sd, adapter_name=adapter_name)
    unexpected = list(getattr(result, "unexpected_keys", []) or [])
    if unexpected:
        raise RuntimeError(f"unexpected keys while loading LoRA: {unexpected[:5]}")
    n_loaded = sum(1 for n in dict(transformer.named_parameters()) if "lora_" in n)
    if n_loaded != len(sd):
        raise RuntimeError(f"LoRA tensor count mismatch: saved {len(sd)} / attached {n_loaded}")
    for p in transformer.parameters():
        p.requires_grad_(False)
    transformer.disable_adapters()
    return config


def set_steer_lora_scale(transformer, scale: float, adapter_name: str = ADAPTER_NAME) -> None:
    """Inference-time LoRA strength (PEFT adapter weight). 1.0 = as trained, 0.0 = disabled."""
    transformer.set_adapters([adapter_name], weights=[float(scale)])


def remove_steer_lora(transformer, adapter_name: str = ADAPTER_NAME) -> None:
    """Remove the LoRA between tasks (diffusers PeftAdapterMixin)."""
    try:
        transformer.delete_adapters(adapter_name)
    except Exception:  # noqa: BLE001 - fine if not attached
        pass


__all__ = ["ADAPTER_NAME", "CONFIG_NAME", "WEIGHT_NAME", "add_steer_lora", "load_steer_lora",
           "lora_param_count", "lora_target_regex", "remove_steer_lora", "save_steer_lora",
           "set_steer_lora_scale"]
