"""Method B: steering vector delta (a vector added to a block's residual stream output).

The parameter u is stored in relative-norm units (delta = scale * u, scale = mean token norm at the inject
layer) and projected to |u| <= max_rel_norm by `project_` after each update. Either one vector shared by all
tokens ([1, d]) or one per grid position ([N, d]). Also builds control vectors (random direction with the same
norm / difference-of-means).
"""
from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn as nn

from ..io_retry import retry_mkdir, retry_write

EPS = 1e-8


def measure_scale(acts: torch.Tensor) -> float:
    """Mean token norm of [B, N, d] (the scale reference for delta)."""
    return float(acts.float().norm(dim=-1).mean())


class SteeringVector(nn.Module):
    def __init__(self, d: int, n_tokens: int | None = None, scale: float = 1.0,
                 max_rel_norm: float = 0.5, layer: int = 0, stream: str = "img") -> None:
        super().__init__()
        self.u = nn.Parameter(torch.zeros(n_tokens or 1, int(d)))
        self.register_buffer("scale", torch.tensor(float(scale)))
        self.max_rel_norm = float(max_rel_norm)
        self.layer = int(layer)
        self.stream = stream

    @property
    def per_token(self) -> bool:
        return self.u.shape[0] > 1

    def delta(self) -> torch.Tensor:
        """The vector in activation units, [1 or N, d] (fp32, with gradients)."""
        return self.u * self.scale

    def rel_norm(self) -> float:
        return float(self.u.detach().norm(dim=-1).mean())

    @torch.no_grad()
    def project_(self) -> None:
        norms = self.u.norm(dim=-1, keepdim=True)
        factor = torch.clamp(self.max_rel_norm / (norms + EPS), max=1.0)
        self.u.mul_(factor)

    @torch.no_grad()
    def set_direction_(self, direction: torch.Tensor, rel_norm: float | torch.Tensor) -> None:
        """Set the direction and rescale each row to rel_norm (for control vectors)."""
        d = direction.to(self.u.device, torch.float32)
        if d.shape != self.u.shape:
            raise ValueError(f"direction shape {tuple(d.shape)} differs from u {tuple(self.u.shape)}")
        unit = d / (d.norm(dim=-1, keepdim=True) + EPS)
        r = torch.as_tensor(rel_norm, dtype=torch.float32, device=self.u.device)
        if r.dim() == 0:
            r = r.expand(self.u.shape[0], 1)
        self.u.copy_(unit * r.reshape(-1, 1))

    def row_rel_norms(self) -> torch.Tensor:
        return self.u.detach().norm(dim=-1)

    def clone_like(self) -> "SteeringVector":
        v = SteeringVector(self.u.shape[1], self.u.shape[0] if self.per_token else None,
                           float(self.scale), self.max_rel_norm, self.layer, self.stream).to(self.u.device)
        return v

    def random_like(self, seed: int = 0) -> "SteeringVector":
        """Random direction with the same row norms (control)."""
        g = torch.Generator(device="cpu").manual_seed(int(seed))
        direction = torch.randn(self.u.shape, generator=g)
        v = self.clone_like()
        v.set_direction_(direction, self.row_rel_norms())
        return v

    # ---- save / load ----------------------------------------------------------

    def meta(self) -> dict:
        return {"d": int(self.u.shape[1]), "n_tokens": int(self.u.shape[0]) if self.per_token else None,
                "scale": float(self.scale), "max_rel_norm": self.max_rel_norm, "layer": self.layer,
                "stream": self.stream, "rel_norm": self.rel_norm()}

    def save(self, path_prefix: str | Path, extra: dict | None = None) -> Path:
        """Write `<prefix>.safetensors` (u and delta) and `<prefix>.json` (metadata)."""
        from safetensors.torch import save_file

        p = Path(path_prefix)
        retry_mkdir(p.parent)
        tensors = {"u": self.u.detach().to("cpu", torch.float32).contiguous(),
                   "delta": self.delta().detach().to("cpu", torch.float32).contiguous()}
        retry_write(lambda: save_file(tensors, str(p.with_suffix(".safetensors"))), p.with_suffix(".safetensors"))
        meta = {**self.meta(), **(extra or {})}
        retry_write(lambda: p.with_suffix(".json").write_text(json.dumps(meta, ensure_ascii=False, indent=2),
                                                              encoding="utf-8"), p.with_suffix(".json"))
        return p.with_suffix(".safetensors")

    @classmethod
    def load(cls, path_prefix: str | Path, device="cpu") -> tuple["SteeringVector", dict]:
        from safetensors.torch import load_file

        p = Path(path_prefix)
        with open(p.with_suffix(".json"), encoding="utf-8") as f:
            meta = json.load(f)
        tensors = load_file(str(p.with_suffix(".safetensors")))
        v = cls(meta["d"], meta.get("n_tokens"), meta["scale"], meta["max_rel_norm"], meta["layer"],
                meta.get("stream", "img"))
        with torch.no_grad():
            v.u.copy_(tensors["u"])
        return v.to(device), meta


def difference_of_means(positive: list[torch.Tensor], negative: list[torch.Tensor],
                        per_token: bool = False) -> torch.Tensor:
    """SHIFT-style contrast vector: mean(negative) - mean(positive) ([1, d] or [N, d], fp32).

    positive = side showing the attribute (e.g. "a soldier holding a rifle"), negative = side without it. The
    removal direction is negative - positive. Each element is [N, d] (one sample); with per_token=False tokens
    are averaged too.
    """
    if not positive or not negative:
        raise ValueError("difference_of_means needs at least one positive and one negative activation")

    def _mean(xs: list[torch.Tensor]) -> torch.Tensor:
        stacked = torch.stack([x.float() for x in xs])          # [S, N, d]
        m = stacked.mean(dim=0)                                  # [N, d]
        return m if per_token else m.mean(dim=0, keepdim=True)   # [1, d]

    return _mean(negative) - _mean(positive)


__all__ = ["SteeringVector", "difference_of_means", "measure_scale"]
