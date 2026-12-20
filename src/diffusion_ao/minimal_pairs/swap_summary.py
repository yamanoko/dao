"""Aggregation of component-swap runs: shift-ratio tables and figures from per-pair results (per_pair/, vlm/).

Every metric is a shift fraction with baseline a = 0 and counterpart b = 1, reported per attribute and condition as a
pooled ratio (Σ numerator / Σ denominator) with a 95% pair-bootstrap interval (a mean of per-pair ratios is avoided
because pairs with small denominators make it unstable).

| metric | numerator | denominator |
|---|---|---|
| vlm | s(I) − s(a), s = ℓ(v_b \\| I) − ℓ(v_a \\| I) | s(b) − s(a) (only pairs with ≥ vlm_min_gap) |
| vlm_a | p_a(a) − p_a(I), p_a = softmax over ℓ of all candidate values, at v_a (runs where the VLM scored all values) | p_a(a) − p_a(b) (same pairs as vlm) |
| pixel | mean\\|I − a\\| | mean\\|b − a\\| |
| stat | sgn(d) * (stat(I) − stat(a)) | \\|d\\|, d = stat(b) − stat(a) (attributes with a pixel statistic; for hue, difference of the v_b and v_a band shares) |
| ao | sgn(d) * (M[a] − M[I]) | \\|d\\|, d = M[a] − M[b] (fraction of AO's M lost) |
| linear | sum of AtP-IG over the selected components (= linear prediction x 97's ΔM; half of that for ab, none for data) | 97's ΔM |

Broken images: only images that are not valid images (`validity`: nearly uniform, or noise/texture relative to a with
the same text and seed) count as broken. The legacy heuristic (on 32x32 downscaled images: grayscale std below
BROKEN_STD times the larger of a's and b's, or mean absolute pixel difference above BROKEN_DIST from both a and b) also
flags composition changes; it is kept as `broken_old`.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from ..block_roles.aggregate import GRID, INK, INK_2, SURFACE, _fmt, _plt, heatmap
from ..block_roles.io import load_meta
from .attributes import ALL_ATTRIBUTES as ATTRIBUTES, attribute
from .swap import BASE_ROWS, PER_PAIR, VLM

logger = logging.getLogger(__name__)

METRICS = ("vlm", "vlm_a", "pixel", "stat", "ao", "linear")
METRIC_LABELS = {"vlm": "VLM shift", "vlm_a": "fraction of a lost (VLM)", "pixel": "pixel change ratio",
                 "stat": "pixel-stat shift", "ao": "fraction of AO M lost", "linear": "linear prediction (sum of AtP-IG)"}
#: selection colors (reference palette 1-5); mode and replacement value are shown by line style and marker
SEL_COLORS = {"top": "#2a78d6", "rand": "#eb6834", "spec": "#1baf7a", "randm": "#eda100", "speco": "#e87ba4"}
MODE_STYLES = {("single", "b"): ("--", "o", "none"), ("all", "b"): ("-", "o", "full"),
               ("single", "ab"): (":", "s", "none"), ("all", "ab"): ("-.", "s", "full"),
               ("single", "data"): (":", "D", "none"), ("all", "data"): ("-.", "D", "full")}
#: thresholds and downscale size of the legacy heuristic (broken_old; see module docstring)
BROKEN_STD = 0.6
BROKEN_DIST = 0.15
BROKEN_SIZE = 32


def ratio_ci(num: np.ndarray, den: np.ndarray, n_boot: int, seed: int = 0) -> tuple[float, float, float]:
    """Σnum / Σden with a 95% interval from resampling pairs (NaN interval for < 2 pairs or n_boot ≤ 0)."""
    num = np.asarray(num, dtype=float)
    den = np.asarray(den, dtype=float)
    if len(num) == 0 or den.sum() == 0:
        return float("nan"), float("nan"), float("nan")
    total = float(num.sum() / den.sum())
    if len(num) < 2 or n_boot <= 0:
        return total, float("nan"), float("nan")
    idx = np.random.default_rng(seed).integers(0, len(num), size=(n_boot, len(num)))
    d = den[idx].sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        boots = num[idx].sum(axis=1) / d
    boots = boots[np.isfinite(boots)]
    if not len(boots):
        return total, float("nan"), float("nan")
    return total, float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def _stat_value(stats: dict, attr_id: str, value_a: str, value_b: str) -> float | None:
    attr = attribute(attr_id)
    if attr.pixel_stat is None:
        return None
    if attr.pixel_stat == "hue_band":
        ka, kb = f"hue_{value_a}", f"hue_{value_b}"
        if ka not in stats or kb not in stats:
            return None
        return float(stats[kb] - stats[ka])
    return float(stats[attr.pixel_stat])


def metric_frame(metas: dict[str, dict], vlms: dict[str, dict], min_gap: float) -> pd.DataFrame:
    """Long-format pair x condition x metric frame (numerator, denominator, whether the pair is used)."""
    rows = []
    for pid, m in metas.items():
        base = {"pair_id": pid, "attribute": m["attribute"], "tier": m["tier"], "group": m["group"]}
        va, vb = str(m["value_a"]), str(m["value_b"])
        sc = (vlms.get(pid) or {}).get("scores") or {}

        def s_of(name: str) -> float | None:
            x = sc.get(name) or {}
            return x[vb] - x[va] if va in x and vb in x else None

        values = (vlms.get(pid) or {}).get("values")

        def pa_of(name: str) -> float | None:
            """Probability of v_a under a softmax over ℓ of all candidate values (only runs that scored all values)."""
            x = sc.get(name) or {}
            if not values or len(values) < 2 or any(v not in x for v in values):
                return None
            lv = np.array([x[v] for v in values], dtype=float)
            p = np.exp(lv - lv.max())
            return float(p[values.index(va)] / p.sum())

        stats = {n: _stat_value(st, m["attribute"], va, vb) for n, st in m["pixel_stats"].items()}
        mm = m.get("m") or {}
        dm97 = float(m["ref"]["delta_m"])
        for c in m["conditions"]:
            n = c["name"]
            cond = {**base, "condition": n, "mode": c["mode"], "sel": c["sel"], "k": c["k"], "repl": c.get("repl", "b")}
            s_a, s_b, s_i = s_of("a"), s_of("b"), s_of(n)
            if None not in (s_a, s_b, s_i):
                den = s_b - s_a
                rows.append({**cond, "metric": "vlm", "num": s_i - s_a, "den": den, "valid": den >= min_gap})
                p_a, p_b, p_i = pa_of("a"), pa_of("b"), pa_of(n)
                if None not in (p_a, p_b, p_i):
                    rows.append({**cond, "metric": "vlm_a", "num": p_a - p_i, "den": p_a - p_b,
                                 "valid": den >= min_gap and p_a - p_b > 0})
            rows.append({**cond, "metric": "pixel", "num": m["pixel_diff"][n], "den": m["pixel_diff"]["b"],
                         "valid": m["pixel_diff"]["b"] > 0})
            if stats.get("a") is not None:
                d = stats["b"] - stats["a"]
                rows.append({**cond, "metric": "stat", "num": np.sign(d) * (stats[n] - stats["a"]), "den": abs(d),
                             "valid": abs(d) > 0})
            if mm:
                d = mm["a"] - mm["b"]
                rows.append({**cond, "metric": "ao", "num": np.sign(d) * (mm["a"] - mm[n]), "den": abs(d),
                             "valid": abs(d) > 0})
            if m["linear"].get(n) is not None:
                rows.append({**cond, "metric": "linear", "num": float(m["linear"][n]) * dm97, "den": dm97,
                             "valid": dm97 > 0})
    df = pd.DataFrame(rows)
    if not df.empty:
        with np.errstate(divide="ignore", invalid="ignore"):
            df["ratio"] = df["num"] / df["den"]
    return df


#: image_checks columns (legacy heuristic columns std_ratio, min_dist, broken_old, plus the validity columns)
CHECK_COLUMNS = ["pair_id", "image", "std_ratio", "min_dist", "std64", "corr", "corr_drop", "flat", "noise", "broken",
                 "broken_old"]


def _features(path: Path) -> tuple[np.ndarray, float, float]:
    """(RGB downscaled to BROKEN_SIZE, validity's 64x64 grayscale std, 128x128 grayscale neighbor correlation).
    Reads the image once."""
    from PIL import Image

    from .validity import CORR_SIZE, STD_SIZE, neighbor_corr

    im = Image.open(path).convert("RGB")
    small = np.asarray(im.resize((BROKEN_SIZE, BROKEN_SIZE), Image.BOX), dtype=np.float32) / 255.0
    g = im.convert("L")
    x = np.asarray(g.resize((STD_SIZE, STD_SIZE), Image.BOX), dtype=np.float32) / 255.0
    y = np.asarray(g.resize((CORR_SIZE, CORR_SIZE), Image.BOX), dtype=np.float32) / 255.0
    return small, float(x.std()), neighbor_corr(y)


def image_checks(run_dir: str | Path, metas: dict[str, dict], workers: int = 16) -> pd.DataFrame:
    """Broken-image checks per pair x image (CHECK_COLUMNS). broken is the validity judgment (ref is the unsteered row
    with the same text and seed); broken_old is the legacy heuristic. Unreadable pairs are skipped."""
    from concurrent.futures import ThreadPoolExecutor

    from .validity import default_ref, judge

    run_dir = Path(run_dir)

    def one(item: tuple[str, dict]) -> list[dict]:
        pid, m = item
        try:
            feats = {n: _features(run_dir / rel) for n, rel in m["images"].items()}
        except (OSError, KeyError) as e:
            logger.warning("[%s] cannot read images for the broken check: %s", pid, e)
            return []
        a, b = feats["a"][0], feats["b"][0]
        ref = max(float(a.mean(-1).std()), float(b.mean(-1).std()), 1e-3)
        rows = []
        for n, (x, std64, corr) in feats.items():
            std_ratio = float(x.mean(-1).std()) / ref
            dist = min(float(np.abs(x - a).mean()), float(np.abs(x - b).mean()))
            r = default_ref(n)
            corr_ref = feats[r][2] if r in feats else None
            flat, noise = judge(std64, corr, corr_ref)
            rows.append({"pair_id": pid, "image": n, "std_ratio": std_ratio, "min_dist": dist, "std64": std64,
                         "corr": corr, "corr_drop": None if corr_ref is None else corr_ref - corr, "flat": flat,
                         "noise": noise, "broken": flat or noise,
                         "broken_old": bool(std_ratio < BROKEN_STD or dist > BROKEN_DIST)})
        return rows

    with ThreadPoolExecutor(workers) as ex:
        rows = [r for rs in ex.map(one, metas.items()) for r in rs]
    return pd.DataFrame(rows, columns=CHECK_COLUMNS)


class SwapSummary:
    """Swap-run aggregation. Each method returns a summary.md table (list of dicts); figures accumulate in self.figures
    as (name, caption, fig)."""

    def __init__(self, run_dir: str | Path, min_gap: float, n_boot: int, examples: int = 6) -> None:
        self.run_dir = Path(run_dir)
        self.meta = load_meta(self.run_dir, PER_PAIR, "pair_id")
        if not self.meta:
            raise ValueError(f"no completed pairs in {self.run_dir}/{PER_PAIR}")
        self.vlm = load_meta(self.run_dir, VLM, "pair_id")
        self.min_gap = float(min_gap)
        self.n_boot = int(n_boot)
        self.examples = int(examples)
        self.df = metric_frame(self.meta, self.vlm, self.min_gap)
        first = next(iter(self.meta.values()))
        self.conds = [{**c, "repl": c.get("repl", "b")} for c in first["conditions"]]
        self.multi_repl = any(c["repl"] != "b" for c in self.conds)
        present_metrics = set(self.df["metric"]) if not self.df.empty else set()
        self.metrics = [m for m in METRICS if m in present_metrics or m != "vlm_a"]
        self.checks: pd.DataFrame | None = None
        self.step = int(first["settings"]["step"])
        present = {m["attribute"] for m in self.meta.values()}
        self.attrs = [a for a in ATTRIBUTES if a.id in present]
        self.figures: list[tuple[str, str, object]] = []

    def _pooled(self, sub: pd.DataFrame) -> tuple[float, float, float, int]:
        sub = sub[sub["valid"]]
        r, lo, hi = ratio_ci(sub["num"].to_numpy(), sub["den"].to_numpy(), self.n_boot)
        return r, lo, hi, len(sub)

    def _cell(self, sub: pd.DataFrame) -> str | None:
        r, lo, hi, n = self._pooled(sub)
        if n == 0 or not np.isfinite(r):
            return None
        ci = f" [{lo:.2f}, {hi:.2f}]" if np.isfinite(lo) else ""
        return f"{r:.3f}{ci}"

    # ---- tables ---------------------------------------------------------------------------------

    def pair_table(self) -> list[dict]:
        out = []
        for a in self.attrs:
            ms = {pid: m for pid, m in self.meta.items() if m["attribute"] == a.id}
            gaps = []
            for pid, m in ms.items():
                sc = (self.vlm.get(pid) or {}).get("scores") or {}
                va, vb = str(m["value_a"]), str(m["value_b"])
                try:
                    gaps.append((sc["b"][vb] - sc["b"][va]) - (sc["a"][vb] - sc["a"][va]))
                except KeyError:
                    continue
            mm = [m["m"]["a"] - m["m"]["b"] for m in ms.values() if m.get("m")]
            out.append({"attribute": a.id, "tier": a.tier, "pairs": len(ms), "VLM-scored": len(gaps),
                        f"VLM-valid pairs (s(b)−s(a) ≥ {self.min_gap})": sum(g >= self.min_gap for g in gaps),
                        "median s(b)−s(a)": _fmt(float(np.median(gaps))) if gaps else None,
                        "mean of mean|b−a|": _fmt(float(np.mean([m["pixel_diff"]["b"] for m in ms.values()])), 4),
                        "mean M[a]−M[b]": _fmt(float(np.mean(mm))) if mm else None,
                        "mean 97 ΔM": _fmt(float(np.mean([m["ref"]["delta_m"] for m in ms.values()])))})
        return out

    def baseline_check(self) -> list[dict]:
        """Compare baseline images a, b with 97's a, b0, and this batch's M with 97's M."""
        from PIL import Image

        def mean_abs(p1: Path, p2: Path) -> float | None:
            try:
                x = np.asarray(Image.open(p1).convert("RGB"), dtype=np.float32) / 255.0
                y = np.asarray(Image.open(p2).convert("RGB"), dtype=np.float32) / 255.0
            except OSError:
                return None
            return float(np.abs(x - y).mean()) if x.shape == y.shape else None

        img = {"a": [], "b": [], "a_rel": [], "b_rel": []}
        for m in self.meta.values():
            ref = (m["ref"] or {}).get("images") or {}
            if not ref:
                continue
            gap = m["pixel_diff"]["b"]
            for ours, theirs in (("a", "a"), ("b", "b0")):
                if theirs not in ref:
                    continue
                d = mean_abs(self.run_dir / m["images"][ours], Path(ref[theirs]))
                if d is not None:
                    img[ours].append(d)
                    if gap > 0:
                        img[f"{ours}_rel"].append(d / gap)
        out = []
        for key, label in (("a", "a vs 97's a (mean abs pixel diff)"), ("b", "b vs 97's b0 (mean abs pixel diff)")):
            v, rel = img[key], img[f"{key}_rel"]
            out.append({"check": label, "pairs": len(v), "median": _fmt(float(np.median(v)), 4) if v else None,
                        "max": _fmt(float(np.max(v)), 4) if v else None,
                        "median ratio to mean|b−a|": _fmt(float(np.median(rel))) if rel else None})
        ms = [m for m in self.meta.values() if m.get("m")]
        if ms:
            rel = [abs((m["m"]["a"] - m["m"]["b"]) - m["ref"]["delta_m"]) / abs(m["ref"]["delta_m"]) for m in ms]
            da = [abs(m["m"]["a"] - m["ref"]["m_c"]) for m in ms]
            db = [abs(m["m"]["b"] - m["ref"]["m_b"]) for m in ms]
            for label, v in (("M[a]−M[b] vs 97's ΔM (relative diff)", rel), ("M[a] vs 97's m_c (abs diff)", da),
                             ("M[b] vs 97's m_b (abs diff)", db)):
                out.append({"check": label, "pairs": len(v), "median": _fmt(float(np.median(v)), 4),
                            "max": _fmt(float(np.max(v)), 4), "median ratio to mean|b−a|": None})
        return out

    def _cond_keys(self, c: dict) -> dict:
        row = {"mode": c["mode"], "selection": c["sel"], "k": c["k"]}
        if self.multi_repl:
            row["replacement"] = c["repl"]
        return row

    def conditions_table(self, sub: pd.DataFrame | None = None) -> list[dict]:
        sub = self.df if sub is None else sub
        out = []
        for c in self.conds:
            d = sub[sub["condition"] == c["name"]]
            row = self._cond_keys(c)
            for metric in self.metrics:
                dm = d[d["metric"] == metric]
                row[METRIC_LABELS[metric]] = self._cell(dm)
                if metric in ("vlm", "stat"):
                    row[f"{metric} pairs"] = int(dm["valid"].sum())
            out.append(row)
        return out

    def tier_table(self) -> list[dict]:
        out = []
        for tier in ("A", "B"):
            sub = self.df[self.df["tier"] == tier]
            if sub.empty:
                continue
            for r in self.conditions_table(sub):
                out.append({"tier": tier, **{k: v for k, v in r.items() if k in ("mode", "selection", "k", "replacement",
                                                                                 METRIC_LABELS["vlm"], "vlm pairs",
                                                                                 METRIC_LABELS["vlm_a"],
                                                                                 METRIC_LABELS["pixel"],
                                                                                 METRIC_LABELS["ao"])}})
        return out

    def attr_matrix(self, metric: str) -> pd.DataFrame:
        """Pooled ratio per attribute x condition (no interval)."""
        sub = self.df[(self.df["metric"] == metric) & self.df["valid"]]
        mat = pd.DataFrame(index=[a.id for a in self.attrs], columns=[c["name"] for c in self.conds], dtype=float)
        for (aid, cond), d in sub.groupby(["attribute", "condition"]):
            if d["den"].sum() != 0:
                mat.loc[aid, cond] = d["num"].sum() / d["den"].sum()
        return mat

    def attr_table(self, metric: str) -> list[dict]:
        mat = self.attr_matrix(metric)
        n = self.df[(self.df["metric"] == metric) & self.df["valid"]].groupby("attribute")["pair_id"].nunique()
        return [{"attribute": aid, "tier": attribute(aid).tier, "pairs": int(n.get(aid, 0)),
                 **{c: _fmt(row[c]) for c in mat.columns}} for aid, row in mat.iterrows()]

    # ---- broken images ----------------------------------------------------------------

    def run_checks(self, workers: int = 16) -> pd.DataFrame:
        if self.checks is None:
            self.checks = image_checks(self.run_dir, self.meta, workers)
        return self.checks

    def broken_table(self) -> list[dict]:
        """Number of images judged broken per condition (and for baselines a, b)."""
        ch = self.run_checks()
        if ch.empty:
            return []
        out = []
        blank = {key: None for key in self._cond_keys(self.conds[0])}
        for name, keys in [("a", {**blank, "mode": "(baseline a)"}), ("b", {**blank, "mode": "(counterpart b)"})] + \
                [(c["name"], self._cond_keys(c)) for c in self.conds]:
            d = ch[ch["image"] == name]
            if d.empty:
                continue
            out.append({**keys, "images": len(d), "broken": int(d["broken"].sum()),
                        "rate": _fmt(float(d["broken"].mean())),
                        "broken (legacy heuristic)": int(d["broken_old"].sum()) if "broken_old" in d else None,
                        "median grayscale std ratio": _fmt(float(d["std_ratio"].median())),
                        "median diff to nearer of a, b": _fmt(float(d["min_dist"].median()), 4)})
        return out

    def unbroken_frame(self) -> pd.DataFrame:
        """Long-format metrics excluding (pair, condition) judged broken."""
        ch = self.run_checks()
        bad = set(zip(ch.loc[ch["broken"], "pair_id"], ch.loc[ch["broken"], "image"]))
        keep = [(p, c) not in bad for p, c in zip(self.df["pair_id"], self.df["condition"])]
        return self.df[keep]

    # ---- figures ---------------------------------------------------------------------------------

    def plot_k(self) -> None:
        plt, _ = _plt()
        metrics = [m for m in ("vlm", "vlm_a", "pixel", "ao") if (self.df["metric"] == m).any()]
        if not metrics:
            return
        fig, axes = plt.subplots(1, len(metrics), figsize=(4.2 * len(metrics), 3.6), squeeze=False)
        ks = sorted({c["k"] for c in self.conds})
        lines = list(dict.fromkeys((c["repl"], c["mode"], c["sel"]) for c in self.conds))
        for ax, metric in zip(axes[0], metrics):
            sub = self.df[self.df["metric"] == metric]
            for repl, mode, sel in lines:
                by_k = {c["k"]: c["name"] for c in self.conds if (c["repl"], c["mode"], c["sel"]) == (repl, mode, sel)}
                vals = [self._pooled(sub[sub["condition"] == by_k[k]]) if k in by_k else (np.nan,) * 3 for k in ks]
                r = np.array([v[0] for v in vals])
                lo = np.array([v[1] for v in vals])
                hi = np.array([v[2] for v in vals])
                ls, marker, fill = MODE_STYLES[(mode, repl)]
                col = SEL_COLORS[sel]
                label = f"{mode} / {sel}" + (f" / {repl}" if self.multi_repl else "")
                ax.errorbar(ks, r, yerr=[np.nan_to_num(r - lo), np.nan_to_num(hi - r)], color=col, linestyle=ls,
                            linewidth=2, marker=marker, markersize=8, fillstyle=fill, markeredgewidth=2,
                            markerfacecolor=col if fill == "full" else SURFACE, capsize=0, elinewidth=1.2,
                            label=label)
            ax.axhline(0.0, color=INK_2, linewidth=0.8)
            ax.axhline(1.0, color=INK_2, linewidth=0.8, linestyle=":")
            ax.set_xscale("log", base=2)
            ax.set_xticks(ks)
            ax.set_xticklabels([str(k) for k in ks])
            ax.set_xlabel("k (swapped components)")
            ax.set_title({"vlm": "VLM shift (a = 0, b = 1)", "vlm_a": "VLM: fraction of a lost",
                          "pixel": "pixel change / |b − a|", "ao": "AO: fraction of ΔM lost"}[metric],
                         color=INK, fontsize=10, loc="left")
            ax.grid(axis="y", color=GRID, linewidth=0.8)
            ax.set_axisbelow(True)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
        axes[0][-1].legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1.0, 1.0))
        fig.tight_layout()
        self.figures.append(("k_curves", "Shift vs k (pooled ratio and 95% interval; color = selection, line = mode"
                                          + (", replacement (square = ab, diamond = data)" if self.multi_repl else "")
                                          + "; dotted = same as counterpart b)", fig))

    def plot_attr(self) -> None:
        mat = self.attr_matrix("vlm")
        if mat.isna().all().all():
            return
        fig = heatmap(mat.to_numpy(dtype=float), list(mat.index), list(mat.columns),
                      "VLM shift by attribute (a = 0, b = 1)", "VLM shift", annotate=True, lim=1.0)
        self.figures.append(("attr_vlm", "VLM shift per attribute x condition (pooled ratio; blank = no valid pairs)", fig))

    def plot_ao_linear(self) -> None:
        plt, _ = _plt()
        ao = self.df[(self.df["metric"] == "ao") & (self.df["mode"] == "single") & self.df["valid"]]
        lin = self.df[(self.df["metric"] == "linear") & (self.df["mode"] == "single")]
        if ao.empty:
            return
        m = ao.merge(lin[["pair_id", "condition", "ratio"]], on=["pair_id", "condition"], suffixes=("", "_lin"))
        fig, ax = plt.subplots(figsize=(4.8, 4.2))
        for sel in dict.fromkeys(m["sel"]):
            d = m[m["sel"] == sel]
            ax.scatter(d["ratio_lin"], d["ratio"], s=24, color=SEL_COLORS.get(sel, INK), edgecolor=SURFACE,
                       linewidth=0.8, label=sel, alpha=0.85)
        vals = np.abs(np.concatenate([m["ratio"], m["ratio_lin"]]))
        lim = max(1.0, 1.05 * float(np.nanmax(vals))) if np.isfinite(vals).any() else 1.0
        ax.plot([-lim, lim], [-lim, lim], color=INK_2, linewidth=0.8, linestyle=":")
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_xlabel("linear prediction (sum of AtP-IG / ΔM)")
        ax.set_ylabel("measured fraction of ΔM lost")
        ax.set_title("single step: AtP-IG vs patching", color=INK, fontsize=10, loc="left")
        ax.grid(color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.legend(frameon=False, fontsize=8)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        self.figures.append(("ao_linear", f"Fraction of AO's M lost (per pair) for rows swapped only at step {self.step}, vs "
                                          "the linear prediction from summed AtP-IG; dotted = agreement", fig))

    def example_pairs(self) -> list[str]:
        """`examples` pairs with distinct attributes, by descending VLM s(b)−s(a) (rank order without VLM scores)."""
        gaps = []
        for pid, m in self.meta.items():
            sc = (self.vlm.get(pid) or {}).get("scores") or {}
            va, vb = str(m["value_a"]), str(m["value_b"])
            try:
                g = (sc["b"][vb] - sc["b"][va]) - (sc["a"][vb] - sc["a"][va])
            except KeyError:
                g = float("-inf")
            gaps.append((-g, m["rank"], pid))
        out, seen = [], set()
        for _, _, pid in sorted(gaps):
            aid = self.meta[pid]["attribute"]
            if aid in seen:
                continue
            out.append(pid)
            seen.add(aid)
            if len(out) >= self.examples:
                break
        return out

    def plot_examples(self) -> list[str]:
        from PIL import Image

        pids = self.example_pairs()
        if not pids:
            return []
        plt, _ = _plt()
        ks = sorted({c["k"] for c in self.conds})
        names = {c["name"] for c in self.conds}
        cols = ["a"]
        for suf in ("", "_ab"):
            cols += [*[f"single_top{k}{suf}" for k in ks], *[f"all_top{k}{suf}" for k in ks],
                     *[f"all_{sel}{ks[-1]}{suf}" for sel in ("spec", "rand", "randm")]]
        cols += [f"all_spec{k}" for k in ks[:-1]] if any(c["repl"] == "data" for c in self.conds) else []
        cols += [f"all_{sel}{k}_data" for sel in ("spec", "speco") for k in ks]
        cols = [c for c in [*cols, "b"] if c in BASE_ROWS or c in names]
        fig, axes = plt.subplots(len(pids), len(cols), figsize=(1.45 * len(cols), 1.6 * len(pids)), squeeze=False)
        for i, pid in enumerate(pids):
            m = self.meta[pid]
            for j, c in enumerate(cols):
                ax = axes[i][j]
                try:
                    im = Image.open(self.run_dir / m["images"][c]).convert("RGB")
                    im.thumbnail((192, 192))
                    ax.imshow(im)
                except (OSError, KeyError):
                    pass
                ax.set_xticks([])
                ax.set_yticks([])
                for s in ax.spines.values():
                    s.set_visible(False)
                if i == 0:
                    ax.set_title(c, fontsize=7, color=INK)
            axes[i][0].set_ylabel(f"{m['attribute']}\n{m['value_a']} → {m['value_b']}", fontsize=7, color=INK)
        fig.tight_layout()
        self.figures.append(("examples", "Example images (left = a, right = counterpart b; pairs with distinct attributes "
                                         "chosen by descending VLM s(b)−s(a))", fig))
        return pids


__all__ = ["METRICS", "METRIC_LABELS", "SwapSummary", "metric_frame", "ratio_ci"]
