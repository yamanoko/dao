"""Aggregation of per-prompt block-role results into maps, readout (A), lifetime (C), reliability and agreement tables/figures.

All values are oriented "clean - baseline" (positive = pushes toward the prompt's answer for that question). Maps (MAPS):
- AtP-IG (CSV kind te): interpolate inputs baseline -> clean; gradient averaged at the component output x output
  difference (summed over components within a block)
- activation patching, denoising (patch_denoise): insert one clean block write into the baseline state
- activation patching, noising (patch_total): replace one block write in the clean state with the baseline's
- direct-path attribution (de): IG at the AO input split into component writes (sum over all incl. emb = Delta m)
All are ratios over Delta m_R. Items with Delta m_R < min_delta_m are excluded from that R (exclusion rate is reported).
AtP-IG runs on template questions only (exploratory questions have no te rows and drop out naturally).
"""
from __future__ import annotations

import json
import logging
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from .io import load_arrays, load_meta, load_rows
from .selection import T1_PREFIX, question_group, question_kind, questions

logger = logging.getLogger(__name__)

#: Map types: (CSV kind, table label, figure label). R = main_readout, per block
MAPS = (("te", "AtP-IG/Δm", "AtP-IG / Δm"),
        ("patch_denoise", "activation patching, denoising (insert one into baseline)/Δm", "activation patching, denoising / Δm"),
        ("patch_total", "activation patching, noising (remove one from clean)/Δm", "activation patching, noising / Δm"),
        ("de", "direct-path attribution/Δm", "direct-path attribution / Δm"))

#: Sublayer groups for the breakdown (CSV part -> display name)
PART_GROUPS = {"attn.txt": "attn.txt", "attn.img": "attn.img", "attn2": "attn2", "attn2.bias": "attn2",
               "attn.bias": "bias+resid", "attn.resid": "bias+resid", "mlp": "mlp", "emb": "emb"}
GROUP_ORDER = ["attn.txt", "attn.img", "attn2", "mlp", "emb", "bias+resid"]
BLOCK_GROUPS = [(0, 4), (5, 8), (9, 14), (15, 20)]

# Figure colors (diverging blue <-> red with gray midpoint; text in ink color)
INK = "#0b0b0b"
INK_2 = "#52514e"
SURFACE = "#fcfcfb"
GRID = "#e6e5e0"
DIVERGING = ["#8f1f1f", "#e34948", "#f3b3b1", "#f0efec", "#9ec5f4", "#2a78d6", "#104281"]
SERIES_1 = "#2a78d6"


# ---- loading -------------------------------------------------------------------------------


def load_frame(run_dir: str | Path) -> pd.DataFrame:
    """Concatenate per_prompt CSVs (numeric columns converted)."""
    rows = load_rows(run_dir)
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    for col in ("R", "block", "value", "score"):
        if col in df:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def delta_table(df: pd.DataFrame) -> pd.DataFrame:
    """m in the 4 states and Delta m (= cc - bb) per (prompt_id, q_id, R)."""
    rd = df[df["kind"] == "readout"]
    piv = rd.pivot_table(index=["prompt_id", "q_id", "R"], columns="state", values="value", aggfunc="mean")
    piv = piv.reset_index()
    piv["dm"] = piv["cc"] - piv["bb"]
    return piv


def block_matrix(df: pd.DataFrame, kind: str, readout: int) -> pd.DataFrame:
    """Sum of components within each block; index (prompt_id, q_id), columns block (-1 = emb, 0..R)."""
    sub = df[(df["kind"] == kind) & (df["R"] == readout)]
    if sub.empty:
        return pd.DataFrame()
    return sub.groupby(["prompt_id", "q_id", "block"])["value"].sum().unstack("block").sort_index(axis=1)


def ratio_matrix(mat: pd.DataFrame, dm: pd.DataFrame, readout: int, min_dm: float) -> pd.DataFrame:
    """Divide block values by Delta m_R and drop items with Delta m_R < min_dm."""
    if mat.empty:
        return mat
    d = dm[dm["R"] == readout].set_index(["prompt_id", "q_id"])["dm"]
    d = d.reindex(mat.index)
    keep = d >= min_dm
    return mat[keep.values].div(d[keep.values], axis=0)


# ---- stats ---------------------------------------------------------------------------------


def bootstrap_ci(mat: np.ndarray, n_boot: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-column mean and 95% CI, bootstrapping rows (prompts)."""
    mat = np.asarray(mat, dtype=float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)   # all-NaN columns (components absent for the item) stay NaN
        mean = np.nanmean(mat, axis=0) if len(mat) else np.full(mat.shape[1], np.nan)
    if len(mat) < 2 or n_boot <= 0:
        return mean, np.full_like(mean, np.nan), np.full_like(mean, np.nan)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(mat), size=(n_boot, len(mat)))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        boots = np.nanmean(mat[idx], axis=1)
        return mean, np.nanpercentile(boots, 2.5, axis=0), np.nanpercentile(boots, 97.5, axis=0)


def spearman(a, b) -> float:
    """Rank correlation (ties get mean ranks). NaN if either side is constant or has fewer than 3 points."""
    a = pd.Series(np.asarray(a, dtype=float))
    b = pd.Series(np.asarray(b, dtype=float))
    ok = a.notna() & b.notna()
    if ok.sum() < 3:
        return float("nan")
    ra, rb = a[ok].rank(), b[ok].rank()
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def depth_centroid(values: np.ndarray, blocks: np.ndarray) -> float:
    """Contribution-weighted mean block index (positive contributions only)."""
    w = np.clip(np.nan_to_num(values, nan=0.0), 0, None)
    if w.sum() <= 0:
        return float("nan")
    return float((w * blocks).sum() / w.sum())


def split_half(mat: pd.DataFrame, repeats: int, seed: int = 0) -> float:
    """Mean Spearman between the mean block profiles of two random prompt halves."""
    vals = mat.to_numpy(dtype=float)
    n = len(vals)
    if n < 4:
        return float("nan")
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(repeats):
        perm = rng.permutation(n)
        a, b = vals[perm[: n // 2]], vals[perm[n // 2:]]
        out.append(spearman(np.nanmean(a, axis=0), np.nanmean(b, axis=0)))
    return float(np.nanmean(out)) if out else float("nan")


# ---- figures -----------------------------------------------------------------------------------


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    plt.rcParams.update({"figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "axes.edgecolor": GRID,
                         "axes.labelcolor": INK_2, "xtick.color": INK_2, "ytick.color": INK_2,
                         "text.color": INK, "font.size": 9})
    return plt, LinearSegmentedColormap.from_list("ao_diverging", DIVERGING)


def heatmap(values: np.ndarray, row_labels: list[str], col_labels: list[str], title: str, cbar_label: str,
            annotate: bool = False, ax=None, lim: float | None = None):
    """Diverging heatmap (0 = gray, positive = blue, negative = red). NaN is blank. lim fixes the color range to +-lim."""
    plt, cmap = _plt()
    from matplotlib.colors import TwoSlopeNorm
    vals = np.asarray(values, dtype=float)
    if lim is None:
        lim = np.nanmax(np.abs(vals)) if np.isfinite(vals).any() else 1.0
    lim = lim if lim and lim > 0 else 1.0
    fig = None
    if ax is None:
        fig, ax = plt.subplots(figsize=(max(5.0, 0.32 * len(col_labels) + 2.5), max(2.2, 0.32 * len(row_labels) + 1.2)))
    im = ax.imshow(np.ma.masked_invalid(vals), cmap=cmap, norm=TwoSlopeNorm(0.0, -lim, lim), aspect="auto")
    ax.set_xticks(range(len(col_labels)))
    ax.set_xticklabels(col_labels, rotation=0 if len(col_labels) <= 12 else 90)
    ax.set_yticks(range(len(row_labels)))
    ax.set_yticklabels(row_labels)
    ax.set_title(title, color=INK, fontsize=10, loc="left")
    for s in ax.spines.values():
        s.set_visible(False)
    if annotate:
        for i in range(vals.shape[0]):
            for j in range(vals.shape[1]):
                if np.isfinite(vals[i, j]):
                    ax.text(j, i, f"{vals[i, j]:.2f}", ha="center", va="center", fontsize=7, color=INK)
    if fig is not None:
        cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
        cb.set_label(cbar_label, color=INK_2)
        cb.outline.set_visible(False)
    return fig if fig is not None else im


def dot_ci_plot(labels: list[str], mean: np.ndarray, lo: np.ndarray, hi: np.ndarray, title: str, xlabel: str):
    """Dot plot of per-type mean and 95% CI (single series, no legend)."""
    plt, _ = _plt()
    fig, ax = plt.subplots(figsize=(6.0, max(2.2, 0.35 * len(labels) + 1.0)))
    y = np.arange(len(labels))
    ax.hlines(y, lo, hi, color=SERIES_1, linewidth=2)
    ax.plot(mean, y, "o", color=SERIES_1, markersize=8, markeredgecolor=SURFACE, markeredgewidth=2)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel(xlabel)
    ax.set_title(title, color=INK, fontsize=10, loc="left")
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    return fig


# ---- summary ---------------------------------------------------------------------------------


def _fmt(x: float, nd: int = 3):
    return None if x is None or not np.isfinite(x) else round(float(x), nd)


class BlockRolesSummary:
    """Block-role summary. Each method returns a summary.md table (list of dicts); figures go to self.figures as (name, caption, fig)."""

    def __init__(self, cfg, ig_run: str | Path, untrained_run: str | Path | None = None,
                 ref_run: str | Path | None = None, precheck_runs: list[str] | None = None,
                 main_readout: int | None = None) -> None:
        self.brc = cfg.block_roles
        self.ig_run = Path(ig_run)
        self.df = load_frame(ig_run)
        if self.df.empty:
            raise ValueError(f"no completed prompts in {ig_run}/per_prompt")
        self.meta = load_meta(ig_run)
        self.dm = delta_table(self.df)
        self.untrained = load_frame(untrained_run) if untrained_run else pd.DataFrame()
        self.ref = load_frame(ref_run) if ref_run else pd.DataFrame()
        self.precheck_runs = [Path(p) for p in (precheck_runs or [])]
        present = set(self.df["q_id"])
        self.qids = [q for q in [*self.brc.questions, *self.brc.explore_questions] if q in present]
        self.main = int(self.brc.main_readout if main_readout is None else main_readout)
        self.readouts = sorted({int(r) for r in self.dm["R"].unique()})
        self.figures: list[tuple[str, str, object]] = []

    # type x block means (AtP-IG / direct-path attribution / patching)
    def _profile(self, kind: str, readout: int, frame: pd.DataFrame | None = None,
                 dm: pd.DataFrame | None = None) -> dict[str, tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]]:
        frame = self.df if frame is None else frame
        dm = self.dm if dm is None else dm
        ratio = ratio_matrix(block_matrix(frame, kind, readout), dm, readout, self.brc.min_delta_m)
        out = {}
        for qid in self.qids:
            if ratio.empty or qid not in ratio.index.get_level_values("q_id"):
                continue
            sub = ratio.xs(qid, level="q_id")
            mean, lo, hi = bootstrap_ci(sub.to_numpy(dtype=float), self.brc.bootstrap)
            out[qid] = (sub, mean, lo, hi)
        return out

    def coverage(self) -> list[dict]:
        rows = []
        for qid in self.qids:
            r = {"question": qid, "group": question_group(qid)}
            for readout in self.readouts:
                d = self.dm[(self.dm["q_id"] == qid) & (self.dm["R"] == readout)]["dm"]
                r[f"n R={readout}"] = int(len(d))
                r[f"excluded R={readout}"] = _fmt((d < self.brc.min_delta_m).mean() if len(d) else float("nan"))
            rows.append(r)
        return rows

    def question_table(self) -> list[dict]:
        """Question list (id, group, kind, whether AtP-IG ran, text, count)."""
        texts = dict(questions(self.brc))
        has_te = set(self.df.loc[self.df["kind"] == "te", "q_id"])
        rows = []
        for qid in self.qids:
            rows.append({"question": qid, "group": question_group(qid), "kind": question_kind(self.brc, qid),
                         "AtP-IG": "yes" if qid in has_te else "no", "text": texts.get(qid, ""),
                         "n": int(self.df.loc[self.df["q_id"] == qid, "prompt_id"].nunique())})
        return rows

    def main_map(self) -> list[dict]:
        """Main maps (R = main; MAPS entries with rows at R = main) and depth centroids."""
        rows = []
        for kind, label, en in MAPS:
            prof = self._profile(kind, self.main)
            if not prof:
                continue
            cols = list(next(iter(prof.values()))[0].columns)
            mat = np.array([prof[q][1] for q in prof])
            col_labels = ["emb" if c == -1 else str(int(c)) for c in cols]
            fig = heatmap(mat, list(prof), col_labels, f"{en} (readout block {self.main})", en)
            self.figures.append((f"map_{kind}_R{self.main}", f"type x block {label} (R={self.main})", fig))
            blocks = np.array([c for c in cols if c >= 0], dtype=float)
            cents_mean, cents_lo, cents_hi, labels = [], [], [], []
            for qid, (sub, _m, _lo, _hi) in prof.items():
                vals = sub[[c for c in cols if c >= 0]].to_numpy(dtype=float)
                cents = np.array([depth_centroid(v, blocks) for v in vals])
                cents = cents[np.isfinite(cents)]
                m, lo, hi = bootstrap_ci(cents[:, None], self.brc.bootstrap) if len(cents) else (
                    np.array([np.nan]), np.array([np.nan]), np.array([np.nan]))
                labels.append(qid)
                cents_mean.append(m[0])
                cents_lo.append(lo[0])
                cents_hi.append(hi[0])
                top = np.argsort(-np.nan_to_num(prof[qid][1], nan=-1e9))[:3]
                rows.append({"map": label, "question": qid, "n": int(len(sub)),
                             "depth centroid": _fmt(m[0], 2), "95% CI": f"[{_fmt(lo[0], 2)}, {_fmt(hi[0], 2)}]",
                             "top blocks": ", ".join(col_labels[i] for i in top),
                             "emb ratio": _fmt(prof[qid][1][cols.index(-1)]) if -1 in cols else None,
                             "block sum": _fmt(np.nansum(prof[qid][1]))})
            fig = dot_ci_plot(labels, np.array(cents_mean), np.array(cents_lo), np.array(cents_hi),
                              f"depth centroid, {en} (R={self.main})", "block index (weighted by positive contribution)")
            self.figures.append((f"centroid_{kind}_R{self.main}", f"depth centroid per type ({label})", fig))
        return rows

    def breakdown(self) -> list[dict]:
        """Sublayer x path breakdown over blocks 0..R (AtP-IG, R = main)."""
        sub = self.df[(self.df["kind"] == "te") & (self.df["R"] == self.main)].copy()
        sub["group"] = sub["part"].map(PART_GROUPS)
        mat = sub.groupby(["prompt_id", "q_id", "group"])["value"].sum().unstack("group")
        ratio = ratio_matrix(mat, self.dm, self.main, self.brc.min_delta_m)
        rows, grid = [], []
        for qid in self.qids:
            if ratio.empty or qid not in ratio.index.get_level_values("q_id"):
                continue
            s = ratio.xs(qid, level="q_id").reindex(columns=GROUP_ORDER)
            mean, _lo, _hi = bootstrap_ci(s.to_numpy(dtype=float), 0)
            grid.append(mean)
            rows.append({"question": qid, **{g: _fmt(v) for g, v in zip(GROUP_ORDER, mean)}})
        if grid:
            fig = heatmap(np.array(grid), [r["question"] for r in rows], GROUP_ORDER,
                          f"breakdown: AtP-IG/Δm summed over blocks 0-{self.main}", "AtP-IG/Δm", annotate=True)
            self.figures.append((f"breakdown_R{self.main}", "type x sublayer/path breakdown", fig))
        return rows

    def head_concentration(self) -> tuple[list[dict], list[dict]]:
        """Per-item share of |AtP-IG| in the top-k heads (attn and attn2 heads, paths summed) and heads with the largest mean."""
        k = int(self.brc.top_k_heads)
        shares: dict[str, list[float]] = {q: [] for q in self.qids}
        head_sum: dict[str, dict[str, list[float]]] = {q: {} for q in self.qids}
        valid = self.dm[(self.dm["R"] == self.main) & (self.dm["dm"] >= self.brc.min_delta_m)]
        te_rows = self.df[(self.df["kind"] == "te") & (self.df["R"] == self.main)]
        valid_set = set(zip(valid["prompt_id"], valid["q_id"])) & set(zip(te_rows["prompt_id"], te_rows["q_id"]))
        dm_of = {(p, q): d for p, q, d in zip(valid["prompt_id"], valid["q_id"], valid["dm"])}
        default_q = [q for q, _ in questions(self.brc)]
        for pid in self.meta:
            all_q = self.meta[pid].get("questions") or default_q    # row order of the arrays
            arr = load_arrays(self.ig_run, pid)
            if arr is None or f"te_R{self.main}_attn" not in arr:
                continue
            attn = arr[f"te_R{self.main}_attn"].sum(-1)            # [Q, L, H]
            attn2 = arr.get(f"te_R{self.main}_attn2")               # [Q, L2, H]
            for qi, qid in enumerate(all_q):
                if (pid, qid) not in valid_set or qid not in shares:
                    continue
                names, vals = [], []
                for layer in range(attn.shape[1]):
                    for h in range(attn.shape[2]):
                        names.append(f"b{layer:02d}.attn.h{h:02d}")
                        vals.append(attn[qi, layer, h])
                if attn2 is not None:
                    for layer in range(attn2.shape[1]):
                        for h in range(attn2.shape[2]):
                            names.append(f"b{layer:02d}.attn2.h{h:02d}")
                            vals.append(attn2[qi, layer, h])
                v = np.abs(np.array(vals, dtype=float))
                if not np.isfinite(v).all():
                    continue
                if v.sum() > 0:
                    shares[qid].append(float(np.sort(v)[::-1][:k].sum() / v.sum()))
                d = dm_of[(pid, qid)]
                for n_, x in zip(names, vals):
                    head_sum[qid].setdefault(n_, []).append(float(x) / d)
        rows, tops, labels, means, los, his = [], [], [], [], [], []
        for qid in self.qids:
            s = np.array(shares[qid])
            if not len(s):
                continue
            m, lo, hi = bootstrap_ci(s[:, None], self.brc.bootstrap)
            labels.append(qid)
            means.append(m[0])
            los.append(lo[0])
            his.append(hi[0])
            rows.append({"question": qid, f"top-{k} head share": _fmt(m[0]), "95% CI": f"[{_fmt(lo[0])}, {_fmt(hi[0])}]",
                         "n": int(len(s))})
            avg = sorted(((np.mean(v), n_) for n_, v in head_sum[qid].items()), reverse=True)[:5]
            tops.append({"question": qid, "heads with largest mean AtP-IG/Δm": ", ".join(f"{n_} ({_fmt(a)})" for a, n_ in avg)})
        if labels:
            fig = dot_ci_plot(labels, np.array(means), np.array(los), np.array(his),
                              f"head concentration: share of |AtP-IG| in top {k} heads (R={self.main})", "share")
            self.figures.append((f"head_concentration_R{self.main}", "head concentration", fig))
        return rows, tops

    def depth_readout(self) -> tuple[list[dict], list[dict]]:
        """A: readout amount Delta m_R by depth, and the 2x2 decomposition."""
        rows, grid = [], []
        for qid in self.qids:
            r = {"question": qid}
            line = []
            for readout in self.readouts:
                d = self.dm[(self.dm["q_id"] == qid) & (self.dm["R"] == readout)]["dm"].to_numpy(dtype=float)
                m, lo, hi = bootstrap_ci(d[:, None], self.brc.bootstrap) if len(d) else (
                    np.array([np.nan]), np.array([np.nan]), np.array([np.nan]))
                r[f"Δm R={readout}"] = _fmt(m[0])
                r[f"95% CI R={readout}"] = f"[{_fmt(lo[0])}, {_fmt(hi[0])}]"
                line.append(m[0])
            rows.append(r)
            grid.append(line)
        if grid:
            fig = heatmap(np.array(grid), [r["question"] for r in rows], [f"block {r}" for r in self.readouts],
                          "A: readout amount Δm_R by depth (mean)", "Δm_R", annotate=True)
            self.figures.append(("A_depth_readout", "A: readout amount by depth", fig))
        eff = []
        for qid in self.qids:
            for readout in self.readouts:
                d = self.dm[(self.dm["q_id"] == qid) & (self.dm["R"] == readout)]
                if d.empty or not {"cb", "bc"} <= set(d.columns):
                    continue
                cond = 0.5 * ((d["cc"] - d["bc"]) + (d["cb"] - d["bb"]))
                lat = 0.5 * ((d["cc"] - d["cb"]) + (d["bc"] - d["bb"]))
                inter = d["cc"] - d["bc"] - d["cb"] + d["bb"]
                eff.append({"question": qid, "R": readout, "condition effect": _fmt(cond.mean()), "latent effect": _fmt(lat.mean()),
                            "interaction": _fmt(inter.mean()), "Δm": _fmt(d["dm"].mean())})
        return rows, eff

    def precheck(self) -> list[dict]:
        """Precheck: AO (oracle) accuracy per layer x question from 61's predictions_judged.jsonl."""
        recs = []
        for run in self.precheck_runs:
            path = run / "predictions_judged.jsonl"
            if not path.exists():
                logger.warning("precheck file %s not found", path)
                continue
            with open(path, encoding="utf-8") as f:
                for line in f:
                    r = json.loads(line)
                    if r.get("variant") != "oracle" or r.get("judge_correct") in (None, ""):
                        continue
                    q = r.get("q_id") or r.get("method")
                    if r.get("task") == "t1" and r.get("q_id"):
                        q = T1_PREFIX + q
                    recs.append({"layer": int(r["layer"]), "q_id": q,
                                 "correct": str(r["judge_correct"]).lower() == "true"})
        if not recs:
            return []
        p = pd.DataFrame(recs)
        # "all questions" averages only questions present at every block (prechecked question sets differ per block)
        layers = p["layer"].nunique()
        common = [q for q, g in p.groupby("q_id") if g["layer"].nunique() == layers]
        rows = []
        for qid in [*self.qids, "(all questions)"]:
            sub = p[p["q_id"].isin(common)] if qid == "(all questions)" else p[p["q_id"] == qid]
            if sub.empty:
                continue
            r = {"question": qid}
            for layer, g in sorted(sub.groupby("layer")):
                r[f"block {layer}"] = f"{g['correct'].mean():.3f} (n={len(g)})"
            rows.append(r)
        return rows

    def lifetime(self) -> tuple[list[dict], list[dict]]:
        """C: influence ratio r(R) = AtP-IG_block(R)/Delta m_R across readout points."""
        per_r = {r: self._profile("te", r) for r in self.readouts}
        qids = [q for q in self.qids if any(q in per_r[r] for r in self.readouts)]
        rows = []
        plt, _ = _plt()
        n = len(qids)
        ncols = 3
        nrows = int(np.ceil(n / ncols))
        fig, axes = plt.subplots(nrows, ncols, figsize=(3.2 * ncols, 3.6 * nrows), squeeze=False)
        max_block = max(self.readouts)
        grids: dict[str, np.ndarray] = {}
        for qid in qids:
            grid = np.full((max_block + 1, len(self.readouts)), np.nan)
            for j, r in enumerate(self.readouts):
                if qid not in per_r[r]:
                    continue
                sub, mean, _lo, _hi = per_r[r][qid]
                for c, v in zip(sub.columns, mean):
                    if c >= 0:
                        grid[int(c), j] = v
            grids[qid] = grid
        finite = [np.nanmax(np.abs(g)) for g in grids.values() if np.isfinite(g).any()]
        lim = float(max(finite)) if finite else 1.0
        im = None
        for i, qid in enumerate(qids):
            grid = grids[qid]
            ax = axes[i // ncols][i % ncols]
            im = heatmap(grid, [str(b) for b in range(max_block + 1)], [str(r) for r in self.readouts], qid, "",
                         ax=ax, lim=lim)
            ax.set_xlabel("readout block")
            ax.set_ylabel("block")
            for lo_b, hi_b in BLOCK_GROUPS:
                rec = {"question": qid, "block group": f"{lo_b}-{hi_b}"}
                for j, r in enumerate(self.readouts):
                    rec[f"r(R={r})"] = _fmt(np.nansum(grid[lo_b:hi_b + 1, j])) if r >= hi_b else None
                rows.append(rec)
        for k in range(n, nrows * ncols):
            axes[k // ncols][k % ncols].axis("off")
        fig.suptitle("C: influence ratio AtP-IG_block(R)/Δm_R (columns = readout block; shared color scale)", color=INK,
                     fontsize=10)
        fig.tight_layout()
        if im is not None:
            cb = fig.colorbar(im, ax=axes.ravel().tolist(), fraction=0.02, pad=0.02)
            cb.set_label("AtP-IG_block(R) / Δm_R", color=INK_2)
            cb.outline.set_visible(False)
        self.figures.append(("C_lifetime", "C: influence lifetime (block x readout point)", fig))
        parts = []
        for r in self.readouts:
            # include emb (block -1 = contribution of latent x_t, i.e. what earlier steps carried in)
            sub = self.df[(self.df["kind"] == "te") & (self.df["R"] == r)
                          & (self.df["block"] <= min(self.readouts))].copy()
            sub["group"] = sub["part"].map(PART_GROUPS)
            mat = sub.groupby(["prompt_id", "q_id", "group"])["value"].sum().unstack("group")
            ratio = ratio_matrix(mat, self.dm, r, self.brc.min_delta_m)
            for qid in qids:
                if ratio.empty or qid not in ratio.index.get_level_values("q_id"):
                    continue
                s = ratio.xs(qid, level="q_id").reindex(columns=GROUP_ORDER)
                mean = bootstrap_ci(s.to_numpy(dtype=float), 0)[0]
                parts.append({"question": qid, "R": r, **{g: _fmt(v) for g, v in zip(GROUP_ORDER, mean)}})
        return rows, parts

    def reliability(self) -> list[dict]:
        rows = []
        for kind, label, _en in MAPS:
            for qid, (sub, *_rest) in self._profile(kind, self.main).items():
                rows.append({"item": f"split-half agreement ({label}, R={self.main})", "question": qid,
                             "value": _fmt(split_half(sub, self.brc.split_half_repeats))})
        half = self.df[self.df["kind"] == "te_half"]
        if not half.empty:
            for r in self.readouts:
                full = block_matrix(self.df, "te", r)
                hm = block_matrix(self.df, "te_half", r)
                common = full.index.intersection(hm.index)
                if not len(common):
                    continue
                f_, h_ = full.loc[common], hm.loc[common].reindex(columns=full.columns)
                rel = (f_ - h_).abs().sum(axis=1) / f_.abs().sum(axis=1).replace(0, np.nan)
                rows.append({"item": f"AtP-IG relative diff N vs N/2 (block sum, R={r})", "question": "(all)",
                             "value": _fmt(float(np.nanmedian(rel)))})
        dir_err, comp_err, inp_err = [], [], {}
        for m in self.meta.values():
            for qid, c in m.get("checks", {}).get("direct", {}).items():
                if abs(c["delta_m"]) >= self.brc.min_delta_m:
                    dir_err.append(abs(c["ig_dot"] - c["delta_m"]) / abs(c["delta_m"]))
                    comp_err.append(abs(c["components"] - c["ig_dot"]) / max(abs(c["ig_dot"]), 1e-8))
            for r, per_q in m.get("checks", {}).get("eap_input", {}).items():
                for qid, c in per_q.items():
                    if abs(c["delta_m"]) >= self.brc.min_delta_m:
                        tot = c["x"] + c["enc"] + c["pooled"]
                        inp_err.setdefault(r, []).append(abs(tot - c["delta_m"]) / abs(c["delta_m"]))
        if dir_err:
            rows.append({"item": "direct-path attribution: median |<Δh, ḡ> - Δm| / Δm", "question": "(all)", "value": _fmt(float(np.median(dir_err)), 4)})
            rows.append({"item": "direct-path attribution: median relative diff of component sum vs <Δh, ḡ>", "question": "(all)",
                         "value": _fmt(float(np.median(comp_err)), 4)})
        for r, errs in sorted(inp_err.items(), key=lambda kv: int(kv[0])):
            rows.append({"item": f"AtP-IG: median relative input completeness error (R={r})", "question": "(all)",
                         "value": _fmt(float(np.median(errs)), 4)})
        return rows

    def _type_profile(self, frame: pd.DataFrame, kind: str, readout: int, value_col: str = "value"
                      ) -> dict[str, pd.Series]:
        """Per-type mean block values (raw, not divided by Delta m; for rank comparison)."""
        sub = frame[(frame["kind"] == kind) & (frame["R"] == readout) & (frame["block"] >= 0)]
        out = {}
        for qid, g in sub.groupby("q_id"):
            out[qid] = g.groupby("block")[value_col].mean()
        return out

    def agreement(self) -> list[dict]:
        rows = []
        te = {r: {q: v[1] for q, v in self._profile("te", r).items()} for r in self.readouts}
        cols = {r: [c for c in block_matrix(self.df, "te", r).columns] for r in self.readouts}

        def te_series(r: int, qid: str) -> pd.Series | None:
            if qid not in te[r]:
                return None
            s = pd.Series(te[r][qid], index=cols[r])
            return s[s.index >= 0]

        names = {"patch_total": "activation patching (noising)", "patch_denoise": "activation patching (denoising)",
                 "patch_direct": "direct-path patching", "te": "AtP-IG", "de": "direct-path attribution"}
        for kind, ref in (("patch_total", "te"), ("patch_denoise", "te"), ("patch_direct", "de")):
            pr = self._type_profile(self.df, kind, self.main)
            if not pr:
                continue
            ao = self._profile(ref, self.main)
            for qid in self.qids:
                if qid not in pr or qid not in ao:
                    continue
                a = pd.Series(ao[qid][1], index=ao[qid][0].columns)
                a = a[a.index >= 0]
                rows.append({"comparison": f"{names[kind]} vs {names[ref]}", "R": self.main, "question": qid,
                             "Spearman": _fmt(spearman(a.reindex(pr[qid].index), pr[qid]))})
        for r in self.readouts:
            rm = self._type_profile(self.df, "removal", r)
            for qid in self.qids:
                s = te_series(r, qid)
                if s is None or qid not in rm:
                    continue
                rows.append({"comparison": "block removal vs AtP-IG (C check)", "R": r, "question": qid,
                             "Spearman": _fmt(spearman(s.reindex(rm[qid].index), rm[qid]))})
        if not self.ref.empty:
            ref = self.ref[self.ref["kind"] == "ref"].copy()
            ref["cond"] = ref["intervention"].astype(str) + "/" + ref["step_range"].astype(str)
            for cond, g in ref[ref["block"] >= 0].groupby("cond"):
                for r in self.readouts:
                    for qid in self.qids:
                        s = te_series(r, qid)
                        gq = g[g["q_id"] == qid]
                        if s is None or gq.empty:
                            continue
                        conv = gq.groupby("block")["value"].mean()
                        conv = conv[conv.index <= r]
                        rows.append({"comparison": f"AtP-IG vs conventional ({cond})", "R": r, "question": qid,
                                     "Spearman": _fmt(spearman(s.reindex(conv.index), conv))})
            # noising (remove one from clean) has the same orientation as the conventional "break" intervention
            need = {q: v[1] for q, v in self._profile("patch_total", self.main).items()}
            need_cols = list(block_matrix(self.df, "patch_total", self.main).columns)
            for cond, g in ref[ref["block"] >= 0].groupby("cond"):
                for qid in self.qids:
                    gq = g[g["q_id"] == qid]
                    if qid not in need or gq.empty:
                        continue
                    a = pd.Series(need[qid], index=need_cols)
                    conv = gq.groupby("block")["value"].mean()
                    conv = conv[conv.index <= self.main]
                    rows.append({"comparison": f"activation patching (noising) vs conventional ({cond})", "R": self.main, "question": qid,
                                 "Spearman": _fmt(spearman(a.reindex(conv.index), conv))})
        return rows

    def ao_check(self) -> list[dict]:
        """AO answer fit: mean VLM log-likelihood on the own final image minus on other prompts' final images."""
        if self.ref.empty or "ao_check" not in set(self.ref["kind"]):
            return []
        sub = self.ref[self.ref["kind"] == "ao_check"].copy()
        sub["score"] = pd.to_numeric(sub["score"], errors="coerce")
        sub["own"] = sub["variant"].astype(str) == "own"
        per = sub.groupby(["prompt_id", "q_id", "own"])["score"].mean().unstack("own")
        if True not in per.columns or False not in per.columns:
            return []
        per["gap"] = per[True] - per[False]
        rows, labels, means, los, his = [], [], [], [], []
        for qid in self.qids:
            if qid not in per.index.get_level_values("q_id"):
                continue
            g = per.xs(qid, level="q_id")["gap"].dropna().to_numpy(dtype=float)
            if not len(g):
                continue
            m, lo, hi = bootstrap_ci(g[:, None], self.brc.bootstrap)
            labels.append(qid)
            means.append(m[0])
            los.append(lo[0])
            his.append(hi[0])
            rows.append({"question": qid, "group": question_group(qid), "own - other (mean)": _fmt(m[0]),
                         "95% CI": f"[{_fmt(lo[0])}, {_fmt(hi[0])}]", "frac own > other": _fmt((g > 0).mean()),
                         "n": int(len(g))})
        if labels:
            fig = dot_ci_plot(labels, np.array(means), np.array(los), np.array(his),
                              "AO answer fit to the final image (VLM log-lik: own − other prompts)", "nats per token")
            self.figures.append(("ao_answer_fit", "AO answer fit (final image, VLM)", fig))
        return rows

    def untrained_comparison(self) -> list[dict]:
        """Trained vs untrained AO. The untrained AO has Delta m near 0, making AtP-IG/Delta m unstable, so no threshold or
        ratio is used: compare ranks of raw per-type mean AtP-IG (block sum) and mean Delta m."""
        if self.untrained.empty:
            return []
        udm = delta_table(self.untrained)
        rows = []
        for r in sorted({int(x) for x in udm["R"].unique()}):
            tp = self._type_profile(self.df, "te", r)
            up = self._type_profile(self.untrained, "te", r)
            for qid in self.qids:
                if qid not in tp or qid not in up:
                    continue
                pids = set(self.untrained["prompt_id"])
                t_sub = self.df[(self.df["kind"] == "te") & (self.df["R"] == r) & (self.df["block"] >= 0)
                                & (self.df["q_id"] == qid) & (self.df["prompt_id"].isin(pids))]
                t_prof = t_sub.groupby("block")["value"].mean()
                tr_dm = self.dm[(self.dm["q_id"] == qid) & (self.dm["R"] == r) & (self.dm["prompt_id"].isin(pids))]["dm"]
                un_dm = udm[(udm["q_id"] == qid) & (udm["R"] == r)]["dm"]
                rows.append({"R": r, "question": qid, "n": int(un_dm.size),
                             "mean Δm (trained)": _fmt(tr_dm.mean()), "mean Δm (untrained)": _fmt(un_dm.mean()),
                             "Spearman of AtP-IG ranks": _fmt(spearman(t_prof.reindex(up[qid].index), up[qid]))})
        return rows

    def reference_map(self) -> list[dict]:
        """Conventional maps (type x block importance per intervention x step range) and depth centroids."""
        if self.ref.empty:
            return []
        ref = self.ref[(self.ref["kind"] == "ref") & (self.ref["block"] >= 0)].copy()
        ref["cond"] = ref["intervention"].astype(str) + "/" + ref["step_range"].astype(str)
        rows = []
        for cond, g in ref.groupby("cond"):
            grid, labels = [], []
            blocks = sorted(g["block"].dropna().unique())
            for qid in self.qids:
                gq = g[g["q_id"] == qid]
                if gq.empty:
                    continue
                piv = gq.pivot_table(index="prompt_id", columns="block", values="value", aggfunc="mean")
                piv = piv.reindex(columns=blocks)
                mean, _lo, _hi = bootstrap_ci(piv.to_numpy(dtype=float), 0)
                grid.append(mean)
                labels.append(qid)
                cents = [depth_centroid(v, np.array(blocks, dtype=float)) for v in piv.to_numpy(dtype=float)]
                rows.append({"condition": cond, "question": qid, "n": int(len(piv)),
                             "depth centroid": _fmt(np.nanmean(cents), 2),
                             "top blocks": ", ".join(str(int(blocks[i])) for i in np.argsort(-np.nan_to_num(mean))[:3])})
            if grid:
                fig = heatmap(np.array(grid), labels, [str(int(b)) for b in blocks],
                              f"conventional importance ({cond})", "drop in VLM log-likelihood")
                self.figures.append((f"reference_{cond.replace('/', '_')}", f"conventional map ({cond})", fig))
        return rows


__all__ = ["BlockRolesSummary", "MAPS", "block_matrix", "bootstrap_ci", "delta_table", "depth_centroid", "heatmap",
           "load_frame", "ratio_matrix", "spearman", "split_half"]
