"""Pixel rule for broken images (outputs that no longer work as a picture).

A changed composition is acceptable as long as the attribute changes; only images that clearly fail as pictures count as
broken. Distance from a/b and intensity ratios against b are not used. An image is broken if either holds (thresholds
chosen by visual inspection):

- Nearly flat: std of the grayscale image downsized to 64x64 < STD_MIN (all white / all black).
- Noise / pattern: the neighbor-pixel correlation of the 128x128 grayscale image drops by more than CORR_DROP relative to
  the unsteered image with the same prompt and seed (ref). The difference to ref is used so that images with naturally
  low correlation (pixel art, grass) are not flagged.
"""
from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

STD_MIN = 0.02
CORR_DROP = 0.25
STD_SIZE = 64
CORR_SIZE = 128
COLUMNS = ["pair_id", "image", "ref", "std64", "corr", "corr_drop", "flat", "noise", "broken"]


def image_features(path: str | Path) -> tuple[float, float]:
    """(std of the 64x64 grayscale, neighbor-pixel correlation of the 128x128 grayscale), with intensities in 0..1."""
    from PIL import Image

    im = Image.open(path).convert("L")
    x = np.asarray(im.resize((STD_SIZE, STD_SIZE), Image.BOX), dtype=np.float32) / 255.0
    y = np.asarray(im.resize((CORR_SIZE, CORR_SIZE), Image.BOX), dtype=np.float32) / 255.0
    return float(x.std()), neighbor_corr(y)


def neighbor_corr(y: np.ndarray) -> float:
    """Mean correlation of horizontally and vertically adjacent pixels (0 for a flat image)."""
    c = y - y.mean()
    var = float((c ** 2).mean())
    if not var > 1e-12:
        return 0.0
    return float(((c[:, 1:] * c[:, :-1]).mean() + (c[1:] * c[:-1]).mean()) / 2 / var)


def judge(std64: float, corr: float, corr_ref: float | None) -> tuple[bool, bool]:
    """(nearly flat, noise/pattern). Noise/pattern is not judged without a ref."""
    flat = std64 < STD_MIN
    noise = corr_ref is not None and corr_ref - corr > CORR_DROP
    return bool(flat), bool(noise)


def default_ref(name: str) -> str:
    """Ref row: a for unsteered rows (a, b, n) and opposite-prompt rows; n for neutral-prompt rows (containing `_neu`)."""
    return "n" if "_neu" in name else "a"


def image_validity(run_dir: str | Path, metas: dict[str, dict], ref_of: Callable[[str], str] = default_ref,
                   workers: int = 16) -> pd.DataFrame:
    """Broken-image judgment per pair x image (COLUMNS), reading meta["images"]. Rows without a ref image skip the noise check."""
    run_dir = Path(run_dir)

    def one(item: tuple[str, dict]) -> list[dict]:
        pid, m = item
        feats = {}
        for n, rel in m["images"].items():
            try:
                feats[n] = image_features(run_dir / rel)
            except OSError as e:
                logger.warning("[%s] cannot read %s: %s", pid, n, e)
        rows = []
        for n, (s, c) in feats.items():
            ref = ref_of(n)
            cr = feats[ref][1] if ref in feats else None
            flat, noise = judge(s, c, cr)
            rows.append({"pair_id": pid, "image": n, "ref": ref if cr is not None else None, "std64": s, "corr": c,
                         "corr_drop": None if cr is None else cr - c, "flat": flat, "noise": noise,
                         "broken": flat or noise})
        return rows

    with ThreadPoolExecutor(workers) as ex:
        rows = [r for rs in ex.map(one, metas.items()) for r in rs]
    return pd.DataFrame(rows, columns=COLUMNS)


def rule_text() -> str:
    return (f"broken = std of the {STD_SIZE}x{STD_SIZE} grayscale < {STD_MIN} (nearly flat), or the neighbor-pixel "
            f"correlation of the {CORR_SIZE}x{CORR_SIZE} grayscale drops by more than {CORR_DROP} relative to the unsteered "
            f"image with the same prompt and seed (noise/pattern)")


__all__ = ["CORR_DROP", "STD_MIN", "default_ref", "image_features", "image_validity", "judge", "neighbor_corr",
           "rule_text"]
