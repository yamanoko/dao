"""Aggregation for 108 and 110 (CPU only).

s(I) = ℓ(v_b | I) − ℓ(v_a | I).

- Evaluated pairs: among pairs with s(a) < 0 < s(b) and s(b) − s(a) ≥ min_gap, the first n by rank per attribute
  (independent of both AO and x̂0).
- Success: the swapped image I has s(I) > 0 and is not broken (broken flags come from `image_checks`).
- Main metric: difference in success rate averaged over k, with a 95% interval from a paired bootstrap over pairs
  (or a cluster bootstrap over attributes).
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .attributes import ALL_ATTRIBUTES as ATTRIBUTES

ORDER = {a.id: i for i, a in enumerate(ATTRIBUTES)}


def score_of(scores: dict, name: str, va: str, vb: str) -> float | None:
    """s(name), or None if a value is missing."""
    x = (scores or {}).get(name) or {}
    return float(x[vb]) - float(x[va]) if va in x and vb in x else None


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n <= 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def select_neutral(metas: dict[str, dict], vlms: dict[str, dict], n_per_attr: int, min_gap: float
                   ) -> tuple[list[str], list[dict]]:
    """Pairs to evaluate (ordered by rank, then attribute table order) and a per-attribute table of pass counts."""
    passed: dict[str, list[tuple[int, str]]] = {}
    totals: dict[str, int] = {}
    for pid, m in metas.items():
        aid = m["attribute"]
        totals[aid] = totals.get(aid, 0) + 1
        va, vb = str(m["value_a"]), str(m["value_b"])
        sc = (vlms.get(pid) or {}).get("scores")
        s_a, s_b = score_of(sc, "a", va, vb), score_of(sc, "b", va, vb)
        if s_a is None or s_b is None or not (s_a < 0 < s_b) or s_b - s_a < min_gap:
            continue
        passed.setdefault(aid, []).append((int(m["rank"]), pid))
    chosen: list[tuple[int, int, str]] = []
    rows = []
    for aid in sorted(totals, key=lambda a: ORDER.get(a, len(ORDER))):
        got = sorted(passed.get(aid, []))
        use = got[:n_per_attr]
        chosen += [(rank, ORDER.get(aid, len(ORDER)), pid) for rank, pid in use]
        rows.append({"attribute": aid, "pairs": totals[aid], "VLM-decidable pairs": len(got), "pairs used": len(use)})
    return [pid for _, _, pid in sorted(chosen)], rows


def success_frame(metas: dict[str, dict], vlms: dict[str, dict], checks: pd.DataFrame | None = None) -> pd.DataFrame:
    """Long-format pair x condition frame (broken images count as failures; pairs without s_* get no rows)."""
    broken: set[tuple[str, str]] = set()
    if checks is not None and not checks.empty:
        broken = {(p, i) for p, i, b in zip(checks["pair_id"], checks["image"], checks["broken"]) if b}
    rows = []
    for pid, m in metas.items():
        va, vb = str(m["value_a"]), str(m["value_b"])
        sc = (vlms.get(pid) or {}).get("scores")
        s_a, s_b = score_of(sc, "a", va, vb), score_of(sc, "b", va, vb)
        if s_a is None or s_b is None:
            continue
        missing = set(((m.get("selection") or {}).get("missing")) or [])
        for c in m["conditions"]:
            s_i = score_of(sc, c["name"], va, vb)
            if s_i is None:
                continue
            is_broken = (pid, c["name"]) in broken
            rows.append({"pair_id": pid, "attribute": m["attribute"], "group": m.get("group"), "tier": m.get("tier"),
                         "condition": c["name"], "mode": c["mode"], "sel": c["sel"], "k": c["k"],
                         "lam": float(c.get("lam", 1.0)), "s": s_i,
                         "s_a": s_a, "s_b": s_b, "broken": is_broken, "success": bool(s_i > 0 and not is_broken),
                         "missing": c["sel"] in missing})
    return pd.DataFrame(rows, columns=["pair_id", "attribute", "group", "tier", "condition", "mode", "sel", "k", "lam",
                                       "s", "s_a", "s_b", "broken", "success", "missing"])


def rate_row(sub: pd.DataFrame) -> dict:
    """Success rate, Wilson 95% interval, VLM shift ratio (pooled over pairs), and number of broken images."""
    n = len(sub)
    k = int(sub["success"].sum())
    lo, hi = wilson(k, n)
    den = float((sub["s_b"] - sub["s_a"]).sum())
    moved = float((sub["s"] - sub["s_a"]).sum()) / den if den > 0 else float("nan")
    return {"n": n, "success": k, "rate": k / n if n else float("nan"), "lo": lo, "hi": hi, "moved": moved,
            "broken": int(sub["broken"].sum())}


def paired_difference(frame: pd.DataFrame, sel_a: str, sel_b: str, ks: list[int], n_boot: int, seed: int = 0,
                      cluster: bool = False, include_missing: bool = False, attrs: set[str] | None = None) -> dict:
    """Difference sel_a − sel_b of per-pair success rates averaged over k, with a 95% interval.

    By default only pairs that have both maps. include_missing also keeps pairs without a map (their unswapped rows
    count as failures). cluster resamples attributes instead of pairs (pairs of one attribute share a map, so they are
    not independent). In runs with λ, only λ = 1 rows are used. attrs restricts to pairs of those attributes."""
    sub = frame[frame["sel"].isin([sel_a, sel_b]) & frame["k"].isin(ks)]
    if "lam" in sub:
        sub = sub[sub["lam"] == 1.0]
    if attrs is not None:
        sub = sub[sub["attribute"].isin(attrs)]
    if not include_missing:
        bad = set(sub.loc[sub["missing"], "pair_id"])
        sub = sub[~sub["pair_id"].isin(bad)]
    wide = sub.pivot_table(index=["pair_id", "attribute"], columns=["sel", "k"], values="success", aggfunc="first")
    wide = wide.dropna()
    if wide.empty or sel_a not in wide.columns.get_level_values(0) or sel_b not in wide.columns.get_level_values(0):
        return {"n": 0, "rate_a": float("nan"), "rate_b": float("nan"), "diff": float("nan"), "lo": float("nan"),
                "hi": float("nan")}
    a = wide[sel_a].astype(float).mean(axis=1).to_numpy()
    b = wide[sel_b].astype(float).mean(axis=1).to_numpy()
    d = a - b
    rng = np.random.default_rng(seed)
    if cluster:
        attrs = wide.index.get_level_values("attribute").to_numpy()
        groups = [np.flatnonzero(attrs == x) for x in sorted(set(attrs))]
        boots = []
        for _ in range(n_boot):
            idx = np.concatenate([groups[i] for i in rng.integers(0, len(groups), size=len(groups))])
            boots.append(d[idx].mean())
        boots = np.asarray(boots)
    else:
        boots = d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(axis=1)
    lo, hi = (float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))) if n_boot > 0 and len(d) > 1 \
        else (float("nan"), float("nan"))
    return {"n": len(d), "rate_a": float(a.mean()), "rate_b": float(b.mean()), "diff": float(d.mean()), "lo": lo, "hi": hi}


def overlap_rows(metas: dict[str, dict], sel_a: str, sel_b: str, ks: list[int]) -> list[dict]:
    """Mean overlap of the selected components for each k (pairs that have both maps)."""
    rows = []
    for k in ks:
        vals = []
        for m in metas.values():
            sel = m.get("selection") or {}
            a, b = sel.get(sel_a) or [], sel.get(sel_b) or []
            if len(a) >= k and len(b) >= k:
                vals.append(len(set(a[:k]) & set(b[:k])) / k)
        rows.append({"k": k, "pairs": len(vals), "mean overlap": round(float(np.mean(vals)), 3) if vals else None})
    return rows


def lam_slopes(frame: pd.DataFrame, k: int) -> pd.DataFrame:
    """For rows with this k, slope of the VLM shift (s − s_a) / (s_b − s_a) against λ per pair x selection
    (least squares through the origin; λ = 0 is image a with shift 0). Only selections with at least 2 λ values.
    Columns: pair_id, attribute, sel, slope, missing."""
    sub = frame[(frame["k"] == k) & ((frame["s_b"] - frame["s_a"]) > 0)]
    rows = []
    for (pid, attr, sel), g in sub.groupby(["pair_id", "attribute", "sel"]):
        if g["lam"].nunique() < 2:
            continue
        lam = g["lam"].to_numpy(dtype=float)
        mv = ((g["s"] - g["s_a"]) / (g["s_b"] - g["s_a"])).to_numpy(dtype=float)
        rows.append({"pair_id": pid, "attribute": attr, "sel": sel, "slope": float((lam * mv).sum() / (lam ** 2).sum()),
                     "missing": bool(g["missing"].any())})
    return pd.DataFrame(rows, columns=["pair_id", "attribute", "sel", "slope", "missing"])


def slope_difference(slopes: pd.DataFrame, sel_a: str, sel_b: str, n_boot: int, seed: int = 0) -> dict:
    """Mean within-pair slope difference sel_a − sel_b with a 95% pair-bootstrap interval (pairs with both maps)."""
    s = slopes[~slopes["missing"]]
    wide = s.pivot_table(index="pair_id", columns="sel", values="slope", aggfunc="first")
    if sel_a not in wide or sel_b not in wide:
        return {"n": 0, "a": float("nan"), "b": float("nan"), "diff": float("nan"), "lo": float("nan"), "hi": float("nan")}
    wide = wide[[sel_a, sel_b]].dropna()
    d = (wide[sel_a] - wide[sel_b]).to_numpy(dtype=float)
    if not len(d):
        return {"n": 0, "a": float("nan"), "b": float("nan"), "diff": float("nan"), "lo": float("nan"), "hi": float("nan")}
    boots = d[np.random.default_rng(seed).integers(0, len(d), size=(n_boot, len(d)))].mean(axis=1) if n_boot > 0 else []
    lo, hi = (float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))) if len(d) > 1 and n_boot > 0 \
        else (float("nan"), float("nan"))
    return {"n": len(d), "a": float(wide[sel_a].mean()), "b": float(wide[sel_b].mean()), "diff": float(d.mean()),
            "lo": lo, "hi": hi}


def late_share(vectors: dict[str, np.ndarray], names: list[str], last_block: int) -> dict[str, float]:
    """Per pair, share of the total |AtP-IG/ΔM| in components after block last_block (the part AO cannot measure)."""
    import re

    late = np.array([int(re.match(r"b(\d+)\.", n).group(1)) > last_block for n in names])
    out = {}
    for pid, v in vectors.items():
        tot = float(np.abs(v).sum())
        out[pid] = float(np.abs(v[late]).sum()) / tot if tot > 0 else float("nan")
    return out


__all__ = ["lam_slopes", "late_share", "overlap_rows", "paired_difference", "rate_row", "score_of", "select_neutral",
           "slope_difference", "success_frame", "wilson"]
