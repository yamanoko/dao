#!/usr/bin/env python
"""[CPU] 128: compare component-level AtP-IG maps of AOs trained at steps 6, 13 and 21 on 5 attributes. No swaps.

Inputs are 97 runs (per step and per pair location) and the fixed map pairs (--map-pairs). For each attribute, maps
(mean of per-pair AtP-IG / Delta M) are built from 3 pair sets:
- common: first --n-pairs pairs (rank order) readable at all 3 steps (same pairs, only the step changes)
- own: per step, first --n-pairs pairs (rank order) readable at that step
- fixed: the fixed map pairs that are readable at that step
Outputs: readable pairs and Delta M, map values and ranks, agreement between steps (cosine, Spearman, top-k overlap),
split-half agreement of maps (pair-sampling noise), share by component kind and block, top components, and the txt / img
paths of head b14.attn.h09.

Example:
    python scripts/128_step_map_compare.py --config configs/attribution_v1.yaml \\
        --runs 6:v1=<dir>,6:v2=<dir>,6:v3=<dir>,13:v1=<dir>,... \\
        --map-pairs v1=map_pairs_v1.json,v2=...,v3=...
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from diffusion_ao.block_roles.io import load_meta
from diffusion_ao.config import load_config
from diffusion_ao.minimal_pairs.aggregate import PER_PAIR, pair_vectors
from diffusion_ao.minimal_pairs.step_maps import (COMMON, KIND_ORDER, STEPS, composition, mean_map, select_pairs, similarity,
                                                  split_half)
from diffusion_ao.minimal_pairs.swap import swap_candidates
from diffusion_ao.paths import add_path_args, apply_path_args
from diffusion_ao.reporting import ExperimentRun

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

ATTRS = ("render_style", "saturation", "main_subject", "wetness", "door_color")
PAIR_SETS = ("common", "own", "fixed")
KS = (4, 8, 16, 32)
STEP_COLOR = {6: "#86b6ef", 13: "#2a78d6", 21: "#104281"}
HEADS = ("b14.attn.h09.txt", "b14.attn.h09.img")


def parse_kv(s: str) -> dict[str, str]:
    return dict(x.split("=", 1) for x in s.split(",") if x)


def _r(x, nd=3):
    return None if x is None or not np.isfinite(x) else round(float(x), nd)


def load_steps(runs: dict[str, str], attrs) -> tuple[dict, dict, list[str]]:
    """step -> {pid: meta} (pairs of attrs), step -> {pid: vector} (readable pairs), and component names.
    Keys of runs are "<step>:<location>"."""
    metas: dict[int, dict] = {s: {} for s in STEPS}
    vecs: dict[int, dict] = {s: {} for s in STEPS}
    names = None
    for key, d in runs.items():
        st = int(key.split(":")[0])
        ms = {p: m for p, m in load_meta(d, PER_PAIR, "pair_id").items() if m["attribute"] in attrs}
        metas[st].update(ms)
        v, nm = pair_vectors(d, {p: m for p, m in ms.items() if m["included"]})
        if nm:
            assert names is None or nm == names, f"component order differs: {d}"
            names = nm
        vecs[st].update(v)
    return metas, vecs, names


def build(metas, vecs, names, map_pairs: dict[str, list[str]], attrs, n_pairs: int, n_rep: int, seed: int) -> dict:
    cand = swap_candidates(names)
    cn = [names[i] for i in cand]
    out = {k: [] for k in ("readable", "scores", "similarity", "split", "composition", "top", "heads", "pairs")}
    for attr in attrs:
        ids = {s: {p for p, m in metas[s].items() if m["attribute"] == attr} for s in STEPS}
        cands = sorted(set.intersection(*ids.values()), key=lambda p: metas[6][p]["rank"])
        missing = {s: len(ids[s] - set(cands)) for s in STEPS}
        ok = {s: {p for p in cands if p in vecs[s]} for s in STEPS}
        for s in STEPS:
            dm = [float(metas[s][p]["delta_m"]) for p in cands]
            dr = [float(metas[s][p]["delta_m"]) for p in ok[s]]
            out["readable"].append({"attribute": attr, "step": s, "candidates": len(cands), "only_this_step": missing[s],
                                    "readable": len(ok[s]), "dm_median_all": float(np.median(dm)) if dm else np.nan,
                                    "dm_median_readable": float(np.median(dr)) if dr else np.nan})
        sets = {"common": {s: select_pairs(cands, ok, n_pairs) for s in STEPS},
                "own": {s: select_pairs(cands, ok, n_pairs, step=s) for s in STEPS},
                "fixed": {s: [p for p in map_pairs.get(attr, []) if p in ok[s]] for s in STEPS}}
        maps = {}
        for ps, by in sets.items():
            for s in STEPS:
                out["pairs"].append({"attribute": attr, "pair_set": ps, "step": s, "n": len(by[s]), "pairs": " ".join(by[s])})
                if len(by[s]) < 2:
                    continue
                v = mean_map(vecs[s], by[s], cand)
                maps[(ps, s)] = v
                order = np.argsort(-v, kind="stable")
                rank = np.empty(len(v), dtype=int)
                rank[order] = np.arange(1, len(v) + 1)
                out["scores"] += [{"attribute": attr, "pair_set": ps, "step": s, "n_pairs": len(by[s]), "component": c,
                                   "score": float(v[j]), "rank": int(rank[j])} for j, c in enumerate(cn)]
                out["composition"].append({"attribute": attr, "pair_set": ps, "step": s, "n_pairs": len(by[s]),
                                           **composition(v, cn)})
                out["top"].append({"attribute": attr, "pair_set": ps, "step": s, "n_pairs": len(by[s]),
                                   **{f"top{i + 1}": cn[order[i]] for i in range(8)},
                                   "common4_in_top4": int(sum(cn[i] in COMMON for i in order[:4])),
                                   "common4_in_top8": int(sum(cn[i] in COMMON for i in order[:8]))})
                if ps == "common":
                    out["heads"] += [{"attribute": attr, "step": s, "component": h, "score": float(v[cn.index(h)]),
                                      "rank": int(rank[cn.index(h)])} for h in HEADS]
            for i, a in enumerate(STEPS):
                for b in STEPS[i + 1:]:
                    if (ps, a) in maps and (ps, b) in maps:
                        out["similarity"].append({"attribute": attr, "pair_set": ps, "a": a, "b": b,
                                                  "n_a": len(by[a]), "n_b": len(by[b]), **similarity(maps[(ps, a)], maps[(ps, b)], KS)})
        common = sets["common"][STEPS[0]]
        if len(common) >= 4:
            rows = split_half({s: vecs[s] for s in STEPS}, common, cand, n_rep, seed, KS)
            out["split"] += [{"attribute": attr, "n_pairs": len(common), **r} for r in rows]
    return out


def split_table(split: pd.DataFrame) -> list[dict]:
    """Split-half map agreement within a step (pair noise) and across steps: mean and 95% of cosine and top-8/16 overlap."""
    rows = []
    for (attr, a, b), g in split.groupby(["attribute", "a", "b"], sort=False):
        row = {"attribute": attr, "pair": f"{a}-{b}" if a != b else f"{a} (same step)", "n_pairs": int(g["n_pairs"].iloc[0])}
        for col in ("cos", "top8", "top16"):
            lo, hi = np.percentile(g[col], [2.5, 97.5])
            row[col] = float(g[col].mean())
            row[f"{col}_lo"], row[f"{col}_hi"] = float(lo), float(hi)
        rows.append(row)
    return rows


# ---- figures -------------------------------------------------------------------------------------------


def bar_figure(scores: pd.DataFrame, attr: str, ps: str, per_step: int = 6):
    """Horizontal bars of the union of each step's top per_step components, values for all 3 steps (sorted by mean)."""
    g = scores[(scores["attribute"] == attr) & (scores["pair_set"] == ps)]
    if g.empty:
        return None
    comps = list(dict.fromkeys(c for s in STEPS for c in g[g["step"] == s].nsmallest(per_step, "rank")["component"]))
    piv = g[g["component"].isin(comps)].pivot_table(index="component", columns="step", values="score")
    rk = g[g["component"].isin(comps)].pivot_table(index="component", columns="step", values="rank")
    piv = piv.loc[piv.mean(axis=1).sort_values().index]
    fig, ax = plt.subplots(figsize=(7.6, 0.42 * len(piv) + 1.4))
    ys = np.arange(len(piv))
    h = 0.27
    for j, s in enumerate(STEPS):
        if s not in piv:
            continue
        n = int(g[g["step"] == s]["n_pairs"].iloc[0])
        ax.barh(ys + (1 - j) * h, piv[s], height=h, color=STEP_COLOR[s], label=f"step {s} (n={n})")
    labels = [f"{c}{' *' if c in COMMON else ''}   [{', '.join(str(int(rk.loc[c, s])) if s in rk else '-' for s in STEPS)}]"
              for c in piv.index]
    ax.set_yticks(ys, labels, fontsize=8)
    ax.axvline(0, color="#999999", linewidth=0.8)
    ax.set_xlabel("map value (mean AtP-IG / ΔM over pairs)", fontsize=8.5)
    ax.legend(loc="lower right", fontsize=8, frameon=False)
    ax.set_title(f"{attr} ({ps} pairs): top {per_step} components of each step; [rank at step 6, 13, 21], * = common 4 MLPs",
                 loc="left", fontsize=9)
    fig.tight_layout()
    return fig


def profile_figure(comp: pd.DataFrame, ps: str, attrs):
    """Per-block share (of the positive map mass) by step; one small panel per attribute."""
    g0 = comp[comp["pair_set"] == ps]
    bcols = sorted(c for c in g0.columns if c.startswith("block:"))
    fig, axes = plt.subplots(1, len(attrs), figsize=(3.4 * len(attrs), 3.2), sharey=True, squeeze=False)
    for ax, attr in zip(axes[0], attrs):
        for s in STEPS:
            g = g0[(g0["attribute"] == attr) & (g0["step"] == s)]
            if len(g):
                ax.plot([int(c.split(":")[1]) for c in bcols], g[bcols].iloc[0].to_numpy(), "o-", color=STEP_COLOR[s],
                        markersize=3, linewidth=1.6, label=f"step {s}")
        ax.set_title(attr, loc="left", fontsize=9)
        ax.set_xlabel("block", fontsize=8)
    axes[0, 0].set_ylabel("share of positive map mass", fontsize=8.5)
    axes[0, 0].legend(fontsize=8, frameon=False)
    fig.suptitle(f"Where the map puts its mass, by block ({ps} pairs)", x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    return fig


def kind_figure(comp: pd.DataFrame, ps: str, attrs):
    """Share by component kind (stacked bars) and of the common 4 MLPs, per attribute x step."""
    g0 = comp[comp["pair_set"] == ps]
    rows = [(a, s) for a in attrs for s in STEPS if len(g0[(g0["attribute"] == a) & (g0["step"] == s)])]
    colors = {"MLP": "#3b3a37", "attn img": "#2a78d6", "attn txt": "#eb6834", "attn2": "#1baf7a", "bias": "#bbbbbb"}
    fig, ax = plt.subplots(figsize=(8.4, 0.3 * len(rows) + 1.4))
    for i, (a, s) in enumerate(rows):
        g = g0[(g0["attribute"] == a) & (g0["step"] == s)].iloc[0]
        left = 0.0
        for k in KIND_ORDER:
            w = float(g[f"kind:{k}"])
            ax.barh(i, w, left=left, color=colors[k], label=k if i == 0 else None, height=0.8)
            left += w
        ax.plot([g["common4"]], [i], "|", color="white", markersize=10, markeredgewidth=2)
    ax.set_yticks(range(len(rows)), [f"{a}, step {s}" for a, s in rows], fontsize=7.5)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("share of positive map mass (white tick = common 4 MLPs)", fontsize=8.5)
    ax.legend(loc="upper left", bbox_to_anchor=(0, 1.08), ncol=5, fontsize=8, frameon=False)
    fig.tight_layout()
    return fig


def agree_figure(sim: pd.DataFrame, split: pd.DataFrame, attrs, col: str = "top16"):
    """3 x 3 agreement per attribute (common pairs). Diagonal: split-half agreement; off-diagonal: agreement between steps."""
    fig, axes = plt.subplots(1, len(attrs), figsize=(2.7 * len(attrs), 2.9), squeeze=False)
    for ax, attr in zip(axes[0], attrs):
        mat = np.full((3, 3), np.nan)
        for i, a in enumerate(STEPS):
            g = split[(split["attribute"] == attr) & (split["a"] == a) & (split["b"] == a)]
            if len(g):
                mat[i, i] = g[col].mean()
            for j, b in enumerate(STEPS):
                h = sim[(sim["attribute"] == attr) & (sim["pair_set"] == "common") & (sim["a"] == min(a, b)) & (sim["b"] == max(a, b))]
                if a != b and len(h):
                    mat[i, j] = h[col].iloc[0]
        ax.imshow(mat, vmin=0, vmax=1, cmap="Blues")
        for i in range(3):
            for j in range(3):
                if np.isfinite(mat[i, j]):
                    ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", fontsize=8,
                            color="white" if mat[i, j] > 0.6 else "black")
        ax.set_xticks(range(3), [f"s{s}" for s in STEPS], fontsize=8)
        ax.set_yticks(range(3), [f"s{s}" for s in STEPS], fontsize=8)
        ax.set_title(attr, fontsize=9, loc="left")
    fig.suptitle(f"Map agreement ({col}; common pairs). Diagonal = split-half within the step (8 vs 8 pairs, mean of resamples)",
                 x=0.01, ha="left", fontsize=9.5)
    fig.tight_layout()
    return fig


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--runs", required=True, help="comma-separated <step>:<location>=<97 run dir>")
    ap.add_argument("--map-pairs", required=True, help="comma-separated <location>=<map_pairs json>")
    ap.add_argument("--attributes", default=",".join(ATTRS))
    ap.add_argument("--n-pairs", type=int, default=16)
    ap.add_argument("--split-reps", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--emit-run-dir", default=None)
    add_path_args(ap)
    args = ap.parse_args()
    apply_path_args(args)
    cfg = load_config(args.config)
    attrs = tuple(args.attributes.split(","))
    runs = parse_kv(args.runs)
    map_pairs = {}
    for f in parse_kv(args.map_pairs).values():
        map_pairs.update(json.loads(Path(f).read_text(encoding="utf-8")))

    run = ExperimentRun(name=f"step_map_compare_{args.run_name or 'step_maps'}", config=cfg.to_dict(), results_root=cfg.results_root,
                        description="component-level AtP-IG maps of AOs trained at steps 6, 13, 21 on 5 attributes (no swaps)")
    if args.emit_run_dir:
        Path(args.emit_run_dir).write_text(f"{run.dir}\n", encoding="utf-8")
    run.add_note("97 runs", ", ".join(f"{k} `{v}`" for k, v in runs.items()))
    run.add_note("pair sets", f"common = first {args.n_pairs} pairs (rank order) readable at all 3 steps. own = first "
                 f"{args.n_pairs} pairs readable at that step. fixed = fixed map pairs readable at that step. "
                 "map = mean of per-pair AtP-IG / ΔM")

    metas, vecs, names = load_steps(runs, attrs)
    out = build(metas, vecs, names, map_pairs, attrs, args.n_pairs, args.split_reps, args.seed)
    frames = {k: pd.DataFrame(v) for k, v in out.items()}
    for k, f in frames.items():
        f.to_csv(run.dir / f"{k}.csv", index=False)
    for r in out["similarity"]:
        run.log_metric({k: r[k] for k in ("attribute", "pair_set", "a", "b", "n_a", "n_b", "cos", "spearman",
                                          *[f"top{k}" for k in KS])})

    run.add_result_table("candidate and readable pairs (ΔM >= 0.1 and different answers)", [
        {"attribute": r["attribute"], "step": r["step"], "candidates": r["candidates"], "this step only": r["only_this_step"],
         "readable": r["readable"], "median ΔM (all)": _r(r["dm_median_all"], 2),
         "median ΔM (readable)": _r(r["dm_median_readable"], 2)}
        for r in out["readable"]])
    run.add_result_table("pair set sizes", [
        {"attribute": a, **{f"{ps} step {s}": int(frames["pairs"][(frames["pairs"]["attribute"] == a) & (frames["pairs"]["pair_set"] == ps)
                                                             & (frames["pairs"]["step"] == s)]["n"].iloc[0])
                      for ps in PAIR_SETS for s in STEPS}} for a in attrs])
    run.add_result_table("map agreement between steps", [
        {"attribute": r["attribute"], "pair set": r["pair_set"], "step": f"{r['a']}-{r['b']}",
         "pairs": f"{r['n_a']} / {r['n_b']}", "cosine": _r(r["cos"]), "Spearman": _r(r["spearman"]), **{f"top {k}": _r(r[f"top{k}"], 2) for k in KS}}
        for r in out["similarity"]])
    if out["split"]:
        st = split_table(frames["split"])
        pd.DataFrame(st).to_csv(run.dir / "split_half_summary.csv", index=False)
        run.add_result_table(f"split-half map agreement (common pairs; mean and 95% over {args.split_reps} resamples)", [
            {"attribute": r["attribute"], "compared": r["pair"], "pairs": r["n_pairs"],
             **{c: f"{r[c]:.2f} [{r[c + '_lo']:.2f}, {r[c + '_hi']:.2f}]" for c in ("cos", "top8", "top16")}} for r in st])
    run.add_result_table("top 8 components (common pairs)", [
        {"attribute": r["attribute"], "step": r["step"], "pairs": r["n_pairs"],
         "top 8": ", ".join(r[f"top{i}"] for i in range(1, 9)), "common MLPs in top 4": r["common4_in_top4"]} for r in out["top"] if r["pair_set"] == "common"])
    run.add_result_table("share by component kind (of positive map mass, common pairs)", [
        {"attribute": r["attribute"], "step": r["step"], **{k: _r(r[f"kind:{k}"], 3) for k in KIND_ORDER},
         "b00.mlp": _r(r["b00.mlp"], 3), "common 4 MLPs": _r(r["common4"], 3)} for r in out["composition"] if r["pair_set"] == "common"])
    run.add_result_table("head b14.attn.h09 (common pairs)", [
        {"attribute": r["attribute"], "step": r["step"], "component": r["component"], "value": _r(r["score"], 4),
         "rank": r["rank"]}
        for r in out["heads"]])

    for ps in PAIR_SETS:
        for attr in attrs:
            fig = bar_figure(frames["scores"], attr, ps)
            if fig is not None:
                run.save_plot(fig, f"map_{ps}_{attr}", caption=f"{attr} ({ps} pairs): values of the top 6 components of each step")
        run.save_plot(profile_figure(frames["composition"], ps, attrs), f"blocks_{ps}", caption=f"share by block ({ps} pairs)")
        run.save_plot(kind_figure(frames["composition"], ps, attrs), f"kinds_{ps}", caption=f"share by component kind ({ps} pairs)")
    if out["split"]:
        for col in ("top16", "cos"):
            run.save_plot(agree_figure(frames["similarity"], frames["split"], attrs, col), f"agree_{col}",
                          caption=f"agreement between steps ({col}, common pairs; diagonal = split-half agreement)")
    run.finalize(settings={"runs": runs, "map_pairs": args.map_pairs, "attributes": list(attrs), "n_pairs": args.n_pairs,
                           "split_reps": args.split_reps, "seed": args.seed, "candidates": int(len(swap_candidates(names)))})
    logger.info("done -> %s", run.dir / "summary.md")


if __name__ == "__main__":
    main()
