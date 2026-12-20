"""Image quality for 116: FID and KID against real COCO images.

- Features: the standard FID Inception (pytorch-fid pt_inception-2015-12-05, 2048-d pool3). Images are resized to 299
  (same resize_input / normalize_input as pytorch-fid). Weights are downloaded to the torch hub dir (116 sets it to
  <hf_home>/torch_hub).
- Reference: COCO val2017 images (first n by name, default 5,000 = all), center-cropped to a square and resized to 512
  (same size as the generated images). The zip and features (npz) live in the reference dir (116 default:
  <data_root>/fid_ref); later runs only load the features.
- FID: Frechet distance (Heusel et al. 2017; same formula as pytorch-fid's calculate_frechet_distance).
- KID: unbiased MMD^2 estimate with the cubic polynomial kernel k(x, y) = (x.y / d + 1)^3, averaged over 100 subsets of
  size min(1000, n) (Binkowski et al. 2018; same form as torch-fidelity / clean-fid).
"""
from __future__ import annotations

import logging
import urllib.request
import zipfile
from pathlib import Path
from typing import Iterable

import numpy as np
import torch

logger = logging.getLogger(__name__)

COCO_VAL2017_URL = "http://images.cocodataset.org/zips/val2017.zip"
REF_SIZE = 512


def download(url: str, dest: Path) -> Path:
    """Download url to dest (write to .part, then rename; no-op if it already exists)."""
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    logger.info("download %s -> %s", url, dest)
    with urllib.request.urlopen(url) as r, open(part, "wb") as f:
        while chunk := r.read(1 << 22):
            f.write(chunk)
    part.rename(dest)
    return dest


def center_square(im, size: int = REF_SIZE):
    """Center-crop to a square and resize to size (RGB)."""
    from PIL import Image

    im = im.convert("RGB")
    w, h = im.size
    s = min(w, h)
    im = im.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s))
    return im.resize((size, size), Image.BICUBIC)


class InceptionFeatures:
    """List of PIL images -> pool3 features (n x 2048, float64)."""

    def __init__(self, device: str = "cpu", batch_size: int = 50) -> None:
        from pytorch_fid.inception import InceptionV3

        self.device, self.batch_size = device, batch_size
        self.model = InceptionV3([InceptionV3.BLOCK_INDEX_BY_DIM[2048]]).to(device).eval()

    @torch.no_grad()
    def __call__(self, images: Iterable) -> np.ndarray:
        out, buf = [], []

        def flush():
            x = torch.stack([torch.from_numpy(np.asarray(i.convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1)
                             for i in buf]).to(self.device)
            out.append(self.model(x)[0].squeeze(-1).squeeze(-1).double().cpu().numpy())
            buf.clear()

        for im in images:
            buf.append(im)
            if len(buf) == self.batch_size:
                flush()
        if buf:
            flush()
        return np.concatenate(out) if out else np.zeros((0, 2048))


def coco_reference_features(ref_dir: Path, extractor: InceptionFeatures, n: int = 5000,
                            size: int = REF_SIZE) -> np.ndarray:
    """Features of the first n COCO val2017 images (by name). Cached at <ref_dir>/coco_val2017_n<n>_s<size>.npz."""
    cache = ref_dir / f"coco_val2017_n{n}_s{size}.npz"
    if cache.exists():
        return np.load(cache)["features"]
    zpath = download(COCO_VAL2017_URL, ref_dir / "val2017.zip")
    from PIL import Image

    with zipfile.ZipFile(zpath) as z:
        names = sorted(x for x in z.namelist() if x.lower().endswith(".jpg"))[:n]

        def gen():
            for k, name in enumerate(names):
                with z.open(name) as f:
                    yield center_square(Image.open(f), size)
                if (k + 1) % 1000 == 0:
                    logger.info("COCO reference %d/%d images", k + 1, len(names))

        feats = extractor(gen())
    np.savez(cache, features=feats.astype(np.float32), names=np.array(names))
    return feats


def fid(a: np.ndarray, b: np.ndarray, eps: float = 1e-6) -> float:
    """Frechet distance between features a and b (n x d) (same formula as pytorch-fid's calculate_frechet_distance,
    reimplemented because current scipy sqrtm no longer accepts disp). Adds eps to the diagonal if the matrix square
    root is not finite. The imaginary part is discarded."""
    from scipy import linalg

    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    mu1, mu2 = a.mean(0), b.mean(0)
    s1, s2 = np.atleast_2d(np.cov(a, rowvar=False)), np.atleast_2d(np.cov(b, rowvar=False))
    covmean = linalg.sqrtm(s1 @ s2)
    if not np.isfinite(covmean).all():
        off = np.eye(len(s1)) * eps
        covmean = linalg.sqrtm((s1 + off) @ (s2 + off))
    covmean = np.real(covmean)
    diff = mu1 - mu2
    return float(diff @ diff + np.trace(s1) + np.trace(s2) - 2 * np.trace(covmean))


def kid(a: np.ndarray, b: np.ndarray, n_subsets: int = 100, subset_size: int = 1000,
        seed: int = 0) -> tuple[float, float]:
    """KID (mean, std of the unbiased MMD^2 estimate). Subset size is min(subset_size, len(a), len(b))."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    d = a.shape[1]
    m = min(subset_size, len(a), len(b))
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_subsets):
        x = a[rng.choice(len(a), m, replace=False)]
        y = b[rng.choice(len(b), m, replace=False)]
        kxx = (x @ x.T / d + 1) ** 3
        kyy = (y @ y.T / d + 1) ** 3
        kxy = (x @ y.T / d + 1) ** 3
        vals.append((kxx.sum() - np.trace(kxx)) / (m * (m - 1)) + (kyy.sum() - np.trace(kyy)) / (m * (m - 1))
                    - 2 * kxy.mean())
    return float(np.mean(vals)), float(np.std(vals))


__all__ = ["COCO_VAL2017_URL", "InceptionFeatures", "center_square", "coco_reference_features", "download", "fid",
           "kid"]
