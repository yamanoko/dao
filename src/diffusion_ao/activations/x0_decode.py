"""VAE decoding of predicted-x0 latents (preview images for baseline (a))."""
from __future__ import annotations

import torch
from PIL import Image


def predict_x0(x_t: torch.Tensor, v: torch.Tensor, sigma: float) -> torch.Tensor:
    """Rectified Flow x0 prediction: x0 = x_t - sigma_t * v."""
    return x_t - sigma * v


@torch.no_grad()
def decode_latents_to_images(vae, latents: torch.Tensor) -> list[Image.Image]:
    """Decode latents [B,16,H,W] to images with an SD3-family VAE.

    Unscaling before decoding: latents / scaling_factor + shift_factor.
    FLUX.2 VAEs (batch-norm statistics, packed [B,128,h,w] latents) go to `dm/flux2.decode_latents_to_images`.
    """
    if getattr(vae, "bn", None) is not None:
        from ..dm import flux2

        return flux2.decode_latents_to_images(vae, latents)
    latents = latents.to(device=vae.device, dtype=vae.dtype)
    latents = latents / vae.config.scaling_factor + vae.config.shift_factor
    images = vae.decode(latents, return_dict=False)[0]
    images = (images / 2 + 0.5).clamp(0, 1)
    images = (images * 255).round().to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
    return [Image.fromarray(im) for im in images]
