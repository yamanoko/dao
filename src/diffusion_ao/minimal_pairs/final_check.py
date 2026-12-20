"""Did the image actually change? Pixel statistics of the final images and a judgment by a matched-size VLM.

Final images are produced by 97 (`attribution.PairJob._final_images`): a = p_a from x_6, b6 = p_b from x_6 (text swapped
at step 6), b0 = p_b from step 0. For each of (a, b6) and (a, b0) we check whether the value moved as intended.

- Pixel stats (ordered values): "moved" if the sign of the stat difference matches the sign of the value-rank difference
  (equal ranks are not judged).
- Pixel stats (hue): "moved" if the value_a hue-band share is higher in a and the value_b share is higher in b.
- VLM: measure l(v | image) for each candidate v by teacher forcing; moved if
  [l(v_a|a) - l(v_a|b)] + [l(v_b|b) - l(v_b|a)] > 0.
"""
from __future__ import annotations

import io
import logging
from pathlib import Path

import numpy as np

from ..block_roles.io import done_ids, save_prompt
from .attributes import Attribute, attribute, question_text
from .attribution import IMAGE_NAMES, image_dir

logger = logging.getLogger(__name__)

FINAL_CHECK = "final_check"
FINAL_VQA_SYSTEM = "You answer visual questions about an image. Answer concisely."
#: hue bands (degrees, [start, end); red wraps around 0)
HUE_BANDS = {"red": (345.0, 15.0), "orange": (15.0, 45.0), "yellow": (45.0, 70.0), "green": (70.0, 170.0),
             "blue": (170.0, 260.0), "purple": (260.0, 345.0)}
PIXEL_STATS = ("brightness", "contrast", "saturation", "warmth", "sharpness", "grain", "complexity", "symmetry")


# ---- pixel statistics -----------------------------------------------------------------------------


def pixel_stats(image) -> dict[str, float]:
    """Statistics of an RGB image (PIL image or path). Luminance in 0..1, saturation is HSV S (0..1)."""
    from PIL import Image
    from scipy import ndimage

    im = Image.open(image) if isinstance(image, (str, Path)) else image
    im = im.convert("RGB")
    rgb = np.asarray(im, dtype=np.float64) / 255.0
    lum = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    hsv = np.asarray(im.convert("HSV"), dtype=np.float64) / 255.0
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=75)
    out = {
        "brightness": float(lum.mean()),
        "contrast": float(lum.std()),
        "saturation": float(hsv[..., 1].mean()),
        "warmth": float((rgb[..., 0] - rgb[..., 2]).mean()),
        "sharpness": float(ndimage.laplace(lum).var()),
        "grain": float((lum - ndimage.median_filter(lum, size=3)).std()),
        "complexity": float(len(buf.getvalue()) / (lum.shape[0] * lum.shape[1])),
        "symmetry": float(-np.abs(lum - lum[:, ::-1]).mean()),
    }
    hue = hsv[..., 0] * 360.0
    colored = (hsv[..., 1] >= 0.25) & (hsv[..., 2] >= 0.2)
    n = lum.size
    for name, (lo, hi) in HUE_BANDS.items():
        band = ((hue >= lo) | (hue < hi)) if lo > hi else ((hue >= lo) & (hue < hi))
        out[f"hue_{name}"] = float((band & colored).sum() / n)
    return out


def _sign(x: float) -> int:
    return 0 if x == 0 else (1 if x > 0 else -1)


def pixel_moved(attr: Attribute, value_a: str, value_b: str, st_a: dict, st_b: dict) -> bool | None:
    """Whether the pixel stat moved as intended; None when it cannot be judged."""
    if attr.pixel_stat == "hue_band":
        ka, kb = f"hue_{value_a}", f"hue_{value_b}"
        if ka not in st_a or kb not in st_a:
            return None
        return bool(st_a[ka] > st_b[ka] and st_b[kb] > st_a[kb])
    if attr.pixel_stat is None:
        return None
    ra, rb = attr.rank(value_a), attr.rank(value_b)
    if ra is None or rb is None or ra == rb:
        return None
    return _sign(st_b[attr.pixel_stat] - st_a[attr.pixel_stat]) == _sign(rb - ra)


def vlm_moved(scores: dict[str, dict[str, float]], value_a: str, value_b: str, other: str) -> float | None:
    """[l(v_a|a) - l(v_a|b)] + [l(v_b|b) - l(v_b|a)] (positive = moved). other is b6 or b0."""
    try:
        a, b = scores["a"], scores[other]
        return (a[value_a] - b[value_a]) + (b[value_b] - a[value_b])
    except (KeyError, TypeError):
        return None


# ---- VLM ------------------------------------------------------------------------------------


def choice_question(attr: Attribute) -> str:
    return f"{question_text(attr)} Answer with exactly one of: {', '.join(attr.value_names)}."


def score_final_images(vlm, pairs: list[dict], image_root: str | Path, run_dir: str | Path) -> int:
    """For pairs with final images, score l(v | image) per candidate value and write to <run_dir>/final_check/.
    Returns the number of newly scored pairs."""
    done = done_ids(run_dir, FINAL_CHECK, "pair_id")
    n = 0
    for p in pairs:
        if p["pair_id"] in done:
            continue
        d = image_dir(image_root, p["pair_id"])
        paths = {name: d / f"{name}.png" for name in IMAGE_NAMES}
        if not all(x.exists() for x in paths.values()):
            logger.warning("[%s] final images missing (not produced by 97 --phase ig)", p["pair_id"])
            continue
        attr = attribute(p["attribute"])
        q = choice_question(attr)
        reqs, answers, keys = [], [], []
        for name, path in paths.items():
            for v in attr.value_names:
                reqs.append({"messages": [{"role": "system", "content": FINAL_VQA_SYSTEM},
                                          {"role": "user", "content": q}], "images": [str(path)]})
                answers.append(v)
                keys.append((name, v))
        got = vlm.score_many(reqs, answers, desc=f"{p['pair_id']} final")
        scores: dict[str, dict[str, float]] = {name: {} for name in IMAGE_NAMES}
        rows = []
        for (name, v), sc in zip(keys, got):
            if sc is not None:
                scores[name][v] = float(sc)
            rows.append({"image": name, "value": v, "score": "" if sc is None else float(sc)})
        meta = {"pair_id": p["pair_id"], "attribute": p["attribute"], "value_a": p["value_a"],
                "value_b": p["value_b"], "question": q, "scores": scores,
                "images": {k: str(v) for k, v in paths.items()}}
        save_prompt(run_dir, p["pair_id"], rows, meta, subdir=FINAL_CHECK, id_key="pair_id")
        n += 1
    return n


__all__ = ["FINAL_CHECK", "HUE_BANDS", "PIXEL_STATS", "choice_question", "pixel_moved", "pixel_stats",
           "score_final_images", "vlm_moved"]
