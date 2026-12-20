"""Compare AO attribution maps at steps 6, 13 and 21 (stage 128).

From per-pair component vectors (AtP-IG / ΔM, `aggregate.pair_vectors`), build attribute maps (means over a set of
pairs) and compute agreement between steps, pair-sampling noise (agreement between maps from two halves of the pairs),
and the share of each component kind and block.
"""
from __future__ import annotations

import numpy as np

from diffusion_ao.minimal_pairs.attr_explore import topk
from diffusion_ao.minimal_pairs.swap import parse_component

STEPS = (6, 13, 21)
COMMON = ("b00.mlp", "b01.mlp", "b03.mlp", "b20.mlp")
#: component kind -> table name (bias merges attn and attn2)
KIND_NAMES = {"mlp": "MLP", "attn.img": "attn img", "attn.txt": "attn txt", "attn2": "attn2", "attn_bias": "bias",
              "attn2_bias": "bias"}
KIND_ORDER = ("MLP", "attn img", "attn txt", "attn2", "bias")


def select_pairs(order: list[str], readable: dict[int, set[str]], n: int, step: int | None = None) -> list[str]:
    """First n readable pairs from `order` (rank order). step=None: pairs readable at every step (common); otherwise
    pairs readable at that step."""
    steps = list(readable) if step is None else [step]
    return [p for p in order if all(p in readable[s] for s in steps)][:n]


def mean_map(vecs: dict[str, np.ndarray], pids: list[str], cand: np.ndarray) -> np.ndarray:
    """Mean of the pair vectors, restricted to the candidate components."""
    return np.mean([vecs[p] for p in pids], axis=0)[cand]


def overlap(a: np.ndarray, b: np.ndarray, k: int) -> float:
    return len(topk(a, k) & topk(b, k)) / k


def similarity(a: np.ndarray, b: np.ndarray, ks=(4, 8, 16, 32)) -> dict[str, float]:
    """Cosine, Spearman rank correlation, and top-k overlap."""
    from scipy.stats import spearmanr

    cos = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
    return {"cos": cos, "spearman": float(spearmanr(a, b)[0]), **{f"top{k}": overlap(a, b, k) for k in ks}}


def composition(vec: np.ndarray, names: list[str]) -> dict[str, float]:
    """Share of the positive total per component kind and per block, plus the share of b00.mlp and of the 4 common MLPs."""
    pos = np.clip(vec, 0, None)
    tot = float(pos.sum())
    out: dict[str, float] = {"positive_total": tot, "negative_total": float(np.clip(vec, None, 0).sum())}
    parsed = [parse_component(n) for n in names]
    for kind in KIND_ORDER:
        out[f"kind:{kind}"] = float(sum(p for p, (_, k, _) in zip(pos, parsed) if KIND_NAMES.get(k) == kind)) / tot if tot else np.nan
    for b in sorted({blk for blk, _, _ in parsed}):
        out[f"block:{b:02d}"] = float(sum(p for p, (blk, _, _) in zip(pos, parsed) if blk == b)) / tot if tot else np.nan
    idx = {n: i for i, n in enumerate(names)}
    out["b00.mlp"] = float(pos[idx["b00.mlp"]]) / tot if tot and "b00.mlp" in idx else np.nan
    out["common4"] = float(sum(pos[idx[c]] for c in COMMON if c in idx)) / tot if tot else np.nan
    return out


def split_half(vecs: dict[int, dict[str, np.ndarray]], pids: list[str], cand: np.ndarray, n_rep: int, seed: int,
               ks=(4, 8, 16, 32)) -> list[dict]:
    """Randomly split the pairs into halves H1/H2 and measure agreement between the H1 map at step s and the H2 map at
    step s' (s = s' measures pair-sampling noise only). For s != s', average (H1 of s, H2 of s') and (H1 of s', H2 of s).
    One row per split."""
    rng = np.random.default_rng(seed)
    steps = sorted(vecs)
    rows = []
    h = len(pids) // 2
    for rep in range(n_rep):
        perm = list(rng.permutation(pids))
        halves = (perm[:h], perm[h:2 * h])
        m = {(s, j): mean_map(vecs[s], halves[j], cand) for s in steps for j in (0, 1)}
        for i, s in enumerate(steps):
            for t in steps[i:]:
                if s == t:
                    sim = similarity(m[(s, 0)], m[(s, 1)], ks)
                else:
                    s1, s2 = similarity(m[(s, 0)], m[(t, 1)], ks), similarity(m[(t, 0)], m[(s, 1)], ks)
                    sim = {k: (s1[k] + s2[k]) / 2 for k in s1}
                rows.append({"rep": rep, "a": s, "b": t, **sim})
    return rows


__all__ = ["COMMON", "KIND_NAMES", "KIND_ORDER", "STEPS", "composition", "mean_map", "overlap", "select_pairs", "similarity",
           "split_half"]
