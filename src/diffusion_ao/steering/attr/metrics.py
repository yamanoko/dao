"""Preservation metrics for 104: LPIPS (AlexNet) and DreamSim against the unsteered image with the same seed, and
CLIP score against the original prompt.

- LPIPS: `lpips` package (net="alex", inputs in -1..1).
- DreamSim: `dreamsim` package (default ensemble). Weights are stored under <hf_home>/dreamsim.
- CLIP score: cos x 100 between openai/clip-vit-large-patch14 image and text embeddings (negatives clipped to 0;
  the w = 1 form of Hessel et al. 2021).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

CLIP_MODEL = "openai/clip-vit-large-patch14"


class PreserveMetrics:
    def __init__(self, device: str = "cuda", cache_dir: str | Path | None = None) -> None:
        import lpips
        from dreamsim import dreamsim
        from transformers import CLIPModel, CLIPProcessor

        self.device = device
        self.lpips = lpips.LPIPS(net="alex", verbose=False).to(device).eval()
        ds_dir = str(Path(cache_dir) / "dreamsim") if cache_dir else "./models"
        self.ds_model, self.ds_pre = dreamsim(pretrained=True, device=device, cache_dir=ds_dir)
        self.clip = CLIPModel.from_pretrained(CLIP_MODEL).to(device).eval()
        self.clip_pre = CLIPProcessor.from_pretrained(CLIP_MODEL)

    @staticmethod
    def _t(img, size: int | None = None) -> torch.Tensor:
        im = img.convert("RGB")
        if size:
            im = im.resize((size, size))
        return torch.from_numpy(np.asarray(im, dtype=np.float32) / 255.0).permute(2, 0, 1)

    @torch.no_grad()
    def pairs(self, imgs: list, refs: list) -> tuple[list[float], list[float]]:
        """(LPIPS, DreamSim) for each image / reference pair."""
        a = torch.stack([self._t(i) for i in imgs]).to(self.device) * 2 - 1
        b = torch.stack([self._t(r) for r in refs]).to(self.device) * 2 - 1
        lp = self.lpips(a, b).flatten().float().cpu().tolist()
        da = torch.cat([self.ds_pre(i.convert("RGB")) for i in imgs]).to(self.device)
        db = torch.cat([self.ds_pre(r.convert("RGB")) for r in refs]).to(self.device)
        ds = self.ds_model(da, db).flatten().float().cpu().tolist()
        return lp, ds

    @torch.no_grad()
    def clip_scores(self, imgs: list, texts: list[str]) -> list[float]:
        inp = self.clip_pre(text=texts, images=[i.convert("RGB") for i in imgs], return_tensors="pt", padding=True,
                            truncation=True).to(self.device)
        out = self.clip(**inp)
        ie = out.image_embeds / out.image_embeds.norm(dim=-1, keepdim=True)
        te = out.text_embeds / out.text_embeds.norm(dim=-1, keepdim=True)
        return (100 * (ie * te).sum(-1)).clamp(min=0).float().cpu().tolist()


__all__ = ["CLIP_MODEL", "PreserveMetrics"]
