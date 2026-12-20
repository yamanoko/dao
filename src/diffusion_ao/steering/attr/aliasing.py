"""Aliasing check: strength of stripes / blocks at the period of the DiT patch grid.

SD3.5 uses VAE (8 px) x patch 2, i.e. a 16 px grid in the image. In the grayscale 2D FFT, the magnitude at the grid
frequencies (rows / columns at multiples of W/16 for image width W, and their intersections) is compared with the
median magnitude of the surrounding frequencies. It is around 1 for natural images and large for grid stripes or
mosaic-like breakdown. The threshold is set from the distribution on unsteered images.
"""
from __future__ import annotations

import numpy as np

PERIOD = 16


def grid_ratio(img, period: int = PERIOD, ring: int = 3) -> float:
    """Grid-frequency magnitude / median of surrounding magnitudes (mean ratio over grid points). img is PIL or an
    [H, W(, 3)] array."""
    a = np.asarray(img.convert("L") if hasattr(img, "convert") else img, dtype=np.float64)
    if a.ndim == 3:
        a = a.mean(-1)
    h, w = a.shape
    a = (a - a.mean()) * np.outer(np.hanning(h), np.hanning(w))
    mag = np.abs(np.fft.fft2(a))
    fy, fx = h // period, w // period
    ratios = []
    for i in range(0, period // 2 + 1):
        for j in range(0, period // 2 + 1):
            if i == 0 and j == 0:
                continue
            for sy in ((1, -1) if i else (1,)):
                for sx in ((1, -1) if j else (1,)):
                    y, x = (sy * i * fy) % h, (sx * j * fx) % w
                    ys = [(y + d) % h for d in range(-ring, ring + 1)]
                    xs = [(x + d) % w for d in range(-ring, ring + 1)]
                    nb = mag[np.ix_(ys, xs)].copy()
                    nb[ring, ring] = np.nan
                    if i == 0:
                        nb[ring, :] = np.nan        # exclude points on the grid row / column from the neighbourhood
                    if j == 0:
                        nb[:, ring] = np.nan
                    med = np.nanmedian(nb)
                    if med > 0:
                        ratios.append(mag[y, x] / med)
    return float(np.mean(ratios)) if ratios else float("nan")


def threshold_from_base(values, q: float = 99.0) -> float:
    """q-th percentile of grid_ratio on unsteered images (above it = aliasing)."""
    v = np.asarray([x for x in values if np.isfinite(x)], dtype=float)
    if not len(v):
        raise ValueError("no grid_ratio values for unsteered images")
    return float(np.percentile(v, q))


__all__ = ["PERIOD", "grid_ratio", "threshold_from_base"]


# ---- collapse (near-uniform image) check. References: the unsteered image and the image with the attribute
# added (cancelled) by a prompt phrase ----

SMALL = 32
STD_RATIO = 0.6


def small(img) -> np.ndarray:
    from PIL import Image

    im = img if hasattr(img, "convert") else Image.fromarray(np.asarray(img))
    return np.asarray(im.convert("RGB").resize((SMALL, SMALL), Image.BOX), dtype=np.float32) / 255.0


def collapse_check(img, refs: list) -> dict:
    """Collapsed (all black / all white / flat color / fine noise) if the 32x32 intensity std is below 0.6x the
    smaller reference std.

    Adding or cancelling night / darkness / rain changes global brightness, so the image is not compared with the
    larger reference std or with pixel differences (that flags many valid unsteered and prompt-edited images).
    min_dist (the smaller mean pixel difference to a reference) is only recorded.
    """
    x = small(img)
    rs = [small(r) for r in refs]
    ref_std = max(min(float(r.mean(-1).std()) for r in rs), 1e-3)
    std_ratio = float(x.mean(-1).std()) / ref_std
    dist = min(float(np.abs(x - r).mean()) for r in rs)
    return {"std_ratio": std_ratio, "min_dist": dist, "collapsed": bool(std_ratio < STD_RATIO)}


__all__ += ["STD_RATIO", "collapse_check", "small"]
