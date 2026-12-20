"""Attribute exploration.

From the attribute map m_a (mean AtP-IG/dM over the aggregated pairs, swap-candidate components only) and the common
map c (mean of the v1 attribute maps), compute

| index | formula |
|---|---|
| overlap ov_k | \\|top_k(m_a) & top_k(m_a - c)\\| / k |
| uniqueness uniq_k | \\|top_k(m_a) - top_k(mean map of the other attributes)\\| / k (v1 attributes: v1 mean excluding itself; others: v1 mean) |
| stability | top-4 overlap of two m_a built from a random half split of the pairs (mean over `repeats`) |

and pick candidates (readable by the AO, distinct from the common map, stable map) and controls. The summary combines
108 (VLM-decidable pairs) and 110 (top-4 swap) into per-attribute verdicts on 6 conditions and the relation between
the indices and the top-4 success rate.
"""
from __future__ import annotations

import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .attributes import attribute
from .swap import swap_candidates


@dataclass(frozen=True)
class ExploreThresholds:
    """Thresholds of the desired conditions."""
    min_pairs: int = 8             # readable by the AO: pairs aggregated by 97
    min_ov4: float = 0.5           # distinct from common: overlap
    min_uniq4: float = 0.5         # distinct from common: uniqueness
    min_stab: float = 0.5          # stable map: top-4 stability
    max_candidates: int = 12       # max number of swap candidates (largest uniq4 first)
    n_controls: int = 4            # number of controls
    control_min_stab: float = 0.7  # controls: uniq4 = 0 and stability at least this
    min_vlm_pairs: int = 6         # VLM-decidable: pairs meeting the 108 criterion
    min_effect: float = 0.2        # top 4 is effective: success rate ao4 - randm4
    max_broken: float = 0.3        # robust: broken fraction of ao4


def topk(v: np.ndarray, k: int) -> set[int]:
    return {int(i) for i in np.argsort(-v, kind="stable")[:k]}


def attribute_maps(vectors: dict[str, np.ndarray], attr_of: dict[str, str], cand: np.ndarray
                   ) -> tuple[dict[str, np.ndarray], dict[str, list[str]]]:
    """Per-attribute maps (candidate components only) and per-attribute pair ids (sorted)."""
    by: dict[str, list[str]] = {}
    for pid in sorted(vectors):
        by.setdefault(attr_of[pid], []).append(pid)
    return {a: np.mean([vectors[p] for p in ps], axis=0)[cand] for a, ps in by.items()}, by


def split_half_top(vectors: dict[str, np.ndarray], pids: list[str], cand: np.ndarray, k: int, repeats: int,
                   seed: int) -> float:
    """Top-k overlap of two maps from a half split of the pairs (mean over `repeats`; nan if fewer than 4 pairs)."""
    if len(pids) < 4:
        return float("nan")
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(repeats):
        perm = rng.permutation(len(pids))
        h = len(pids) // 2
        m1 = np.mean([vectors[pids[i]] for i in perm[:h]], axis=0)[cand]
        m2 = np.mean([vectors[pids[i]] for i in perm[h:]], axis=0)[cand]
        vals.append(len(topk(m1, k) & topk(m2, k)) / k)
    return float(np.mean(vals))


def split_half_within(vectors: dict[str, np.ndarray], pids: list[str], cand: np.ndarray, k: int, k2: int, repeats: int,
                      seed: int) -> float:
    """Fraction of one half-split map's top k that falls in the other's top k2 (mean of both directions and over `repeats`).

    A relaxed stability that tolerates near-ties swapping ranks k and k + 1. nan if fewer than 4 pairs."""
    if len(pids) < 4:
        return float("nan")
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(repeats):
        perm = rng.permutation(len(pids))
        h = len(pids) // 2
        m1 = np.mean([vectors[pids[i]] for i in perm[:h]], axis=0)[cand]
        m2 = np.mean([vectors[pids[i]] for i in perm[h:]], axis=0)[cand]
        vals.append((len(topk(m1, k) & topk(m2, k2)) + len(topk(m2, k) & topk(m1, k2))) / (2 * k))
    return float(np.mean(vals))


def index_table(vectors: dict[str, np.ndarray], names: list[str], attr_of: dict[str, str],
                common_maps: dict[str, np.ndarray] | None = None, ks: tuple[int, ...] = (4, 16), repeats: int = 50,
                seed: int = 0) -> pd.DataFrame:
    """Attribute x index table. Without common_maps (attribute -> candidate-component map), this run's attribute maps
    form the common map (the v1 run).

    Reference columns ov4_all / uniq4_all use the mean over all attributes of this run as the common map."""
    cand = swap_candidates(names)
    maps, by = attribute_maps(vectors, attr_of, cand)
    base = maps if common_maps is None else common_maps
    common = np.mean(list(base.values()), axis=0)
    common_all = np.mean(list(maps.values()), axis=0)
    cn = [names[i] for i in cand]
    rows = []
    for a in sorted(maps):
        m = maps[a]
        others = [v for b, v in base.items() if b != a]
        o = np.mean(others, axis=0) if others else common
        others_all = [v for b, v in maps.items() if b != a]
        o_all = np.mean(others_all, axis=0) if others_all else common_all
        r = {"attribute": a, "group": attribute(a).group, "tier": attribute(a).tier, "pairs": len(by[a])}
        for k in ks:
            t = topk(m, k)
            r[f"ov{k}"] = len(t & topk(m - common, k)) / k
            r[f"uniq{k}"] = len(t - topk(o, k)) / k
        r["stab4"] = split_half_top(vectors, by[a], cand, 4, repeats, seed + zlib.crc32(a.encode()) % 10_000)
        r["ov4_all"] = len(topk(m, 4) & topk(m - common_all, 4)) / 4
        r["uniq4_all"] = len(topk(m, 4) - topk(o_all, 4)) / 4
        r["top4"] = ",".join(cn[i] for i in np.argsort(-m, kind="stable")[:4])
        r["spec4"] = ",".join(cn[i] for i in np.argsort(-(m - common), kind="stable")[:4])
        rows.append(r)
    return pd.DataFrame(rows)


def mark_candidates(df: pd.DataFrame, th: ExploreThresholds) -> pd.DataFrame:
    """Add the 3 map-only conditions (readable, distinct, stable) and the candidate column."""
    d = df.copy()
    d["readable"] = d["pairs"] >= th.min_pairs
    d["distinct"] = (d["ov4"] >= th.min_ov4) & (d["uniq4"] >= th.min_uniq4)
    d["stable"] = d["stab4"].fillna(-1) >= th.min_stab
    d["candidate"] = d["readable"] & d["distinct"] & d["stable"]
    return d


def choose(df: pd.DataFrame, th: ExploreThresholds, swap_attrs: list[str] | None = None,
           controls: list[str] | None = None) -> dict[str, list[str]]:
    """Candidates (up to max_candidates, ordered by uniq4, ov4, stability) and controls (n_controls among readable
    attributes with uniq4 = 0 and stability >= control_min_stab, by stability, distinct groups first, then any group).
    Explicitly given lists take precedence."""
    d = mark_candidates(df, th)
    cand = d[d["candidate"]].sort_values(["uniq4", "ov4", "stab4", "attribute"], ascending=[False, False, False, True])
    cands = list(cand["attribute"])[:th.max_candidates]
    if controls is None:
        pool = d[d["readable"] & (d["uniq4"] == 0) & (d["stab4"].fillna(-1) >= th.control_min_stab)]
        pool = pool[~pool["attribute"].isin(cands)].sort_values(["stab4", "attribute"], ascending=[False, True])
        controls, groups = [], set()
        for _, r in pool.iterrows():
            if len(controls) < th.n_controls and r["group"] not in groups:
                controls.append(r["attribute"])
                groups.add(r["group"])
        for _, r in pool.iterrows():
            if len(controls) < th.n_controls and r["attribute"] not in controls:
                controls.append(r["attribute"])
    swap = list(swap_attrs) if swap_attrs is not None else cands + [c for c in controls if c not in cands]
    return {"candidates": cands, "controls": list(controls), "swap": swap}


def vlm_judgeable(metas: dict[str, dict], vlms: dict[str, dict], min_gap: float) -> dict[str, int]:
    """Per-attribute number of pairs meeting the 108 criterion (s(a) < 0 < s(b) and s(b) - s(a) >= min_gap)."""
    from .success import select_neutral

    _pids, rows = select_neutral(metas, vlms, 10**9, min_gap)
    return {r["attribute"]: int(r["VLM-decidable pairs"]) for r in rows}


def swap_rates(frame: pd.DataFrame, sels: tuple[str, ...] = ("ao", "x0", "diffnorm", "randm"),
               ks: tuple[int, ...] = (4, 16)) -> pd.DataFrame:
    """110 metrics.csv (lambda = 1, rows with a map) -> attribute x selection x k: success rate, VLM shift, broken fraction, pairs."""
    f = frame[(frame["lam"] == 1.0) & (~frame["missing"].astype(bool))]
    rows = []
    for (a, sel, k), g in f.groupby(["attribute", "sel", "k"]):
        if sel not in sels or int(k) not in ks:
            continue
        den = float((g["s_b"] - g["s_a"]).sum())
        rows.append({"attribute": a, "sel": sel, "k": int(k), "n": len(g), "success": float(g["success"].mean()),
                     "moved": float((g["s"] - g["s_a"]).sum()) / den if den > 0 else float("nan"),
                     "broken": float(g["broken"].astype(bool).mean())})
    return pd.DataFrame(rows, columns=["attribute", "sel", "k", "n", "success", "moved", "broken"])


def judge(index_df: pd.DataFrame, judgeable: dict[str, int], rates: pd.DataFrame,
          th: ExploreThresholds) -> pd.DataFrame:
    """Per-attribute values and verdicts of the 6 conditions. Swap columns are empty for attributes not swapped."""
    d = mark_candidates(index_df, th)
    piv = {}
    for _, r in rates.iterrows():
        piv[(r["attribute"], f"{r['sel']}{r['k']}")] = r
    out = []
    for _, r in d.iterrows():
        a = r["attribute"]
        row = r.to_dict()
        row["vlm_pairs"] = judgeable.get(a)
        row["vlm_ok"] = None if a not in judgeable else judgeable[a] >= th.min_vlm_pairs
        for col in ("ao4", "x04", "diffnorm4", "randm4", "ao16", "x016", "diffnorm16", "randm16"):
            x = piv.get((a, col))
            row[f"{col}_success"] = None if x is None else float(x["success"])
            row[f"{col}_moved"] = None if x is None else float(x["moved"])
            row[f"{col}_broken"] = None if x is None else float(x["broken"])
            if col == "ao4":
                row["swap_pairs"] = None if x is None else int(x["n"])
        swapped = row["ao4_success"] is not None and row["randm4_success"] is not None
        row["effect"] = (row["ao4_success"] - row["randm4_success"]) if swapped else None
        row["effective"] = None if not swapped else bool(row["effect"] >= th.min_effect)
        row["robust"] = None if row["ao4_broken"] is None else bool(row["ao4_broken"] <= th.max_broken)
        row["valid"] = bool(row["candidate"] and row["vlm_ok"] and row["effective"] and row["robust"])
        out.append(row)
    return pd.DataFrame(out)


def rank_correlations(table: pd.DataFrame, xs: tuple[str, ...] = ("ov4", "uniq4", "stab4"),
                      ys: tuple[str, ...] = ("ao4_success", "ao4_broken", "ao4_moved")) -> list[dict]:
    """Spearman rank correlation across swapped attributes (nan if fewer than 3 attributes)."""
    from scipy.stats import spearmanr

    rows = []
    sub = table[table["ao4_success"].notna()]
    for x in xs:
        for y in ys:
            s = sub[[x, y]].dropna()
            rho = float(spearmanr(s[x], s[y])[0]) if len(s) >= 3 and s[x].nunique() > 1 and s[y].nunique() > 1 \
                else float("nan")
            rows.append({"index": x, "swap value": y, "attributes": len(s), "Spearman": rho})
    return rows


def pixel_distances(run_dir: str | Path, frame: pd.DataFrame, k: int = 4, size: int = 64) -> pd.DataFrame:
    """Mean absolute pixel difference of 110 images to a and b (normalized so that |a - b| = 1). Columns
    attribute, sel, to_a, to_b (per pair)."""

    from PIL import Image

    run_dir = Path(run_dir)

    def load(p: Path) -> np.ndarray:
        return np.asarray(Image.open(p).convert("RGB").resize((size, size), Image.BOX), dtype=np.float32) / 255.0

    f = frame[(frame["lam"] == 1.0) & (frame["k"] == k) & (~frame["missing"].astype(bool))]
    rows = []
    for pid, g in f.groupby("pair_id"):
        d = run_dir / "images" / pid
        if not (d / "a.png").exists() or not (d / "b.png").exists():
            continue
        a, b = load(d / "a.png"), load(d / "b.png")
        ab = float(np.abs(a - b).mean())
        if ab <= 0:
            continue
        for _, r in g.iterrows():
            p = d / f"{r['condition']}.png"
            if p.exists():
                x = load(p)
                rows.append({"pair_id": pid, "attribute": r["attribute"], "sel": r["sel"],
                             "to_a": float(np.abs(x - a).mean()) / ab, "to_b": float(np.abs(x - b).mean()) / ab})
    return pd.DataFrame(rows, columns=["pair_id", "attribute", "sel", "to_a", "to_b"])


__all__ = ["ExploreThresholds", "attribute_maps", "choose", "index_table", "judge", "mark_candidates",
           "pixel_distances", "rank_correlations", "split_half_top", "split_half_within", "swap_rates", "topk",
           "vlm_judgeable"]
