"""Aggregation for 98: tables and figures from the per-pair results of 97 (maps, breakdowns, heads, group
separation, approximating A by B, checks).

All values are oriented as "original - contrast" (positive = makes the original answer a_c more likely than the
contrast answer a_b). Map values are per-pair ratios divided by dM, using only aggregated pairs (different answers,
dM >= min_delta_m).

- Component-level map: vector of AtP-IG over heads x paths (attn txt / img), attn2 heads, and per-block attn.bias /
  attn2.bias / attn.resid / mlp (emb excluded; 1,404 dims for blocks 0..20 of SD3.5 Medium).
- Block-level map: sum of all components within a block (emb is column -1).
- emb (the image-stream input to block 0) is not a component but the share of dM coming from the latent x difference
  (the same quantity as the x term of the input-side IG), so it is excluded from map figures, top blocks, breakdowns and
  reliability, and reported separately as the input-path breakdown.
"""
from __future__ import annotations

import json
import logging
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from ..block_roles.aggregate import (
    GROUP_ORDER as PART_GROUP_ORDER, PART_GROUPS, _fmt, _plt, bootstrap_ci, depth_centroid, dot_ci_plot, heatmap,
    spearman, split_half,
)
from ..block_roles.components import OTHER_PARTS
from ..block_roles.io import load_arrays, load_meta, load_rows
from .attributes import ALL_ATTRIBUTES, ATTRIBUTES, B_GROUPS, GROUP_EN, attribute, all_questions
from .final_check import FINAL_CHECK, pixel_moved, pixel_stats, vlm_moved

logger = logging.getLogger(__name__)

PER_PAIR = "per_pair"
MAP_KINDS = (("atp_ig", "AtP-IG/ΔM", "AtP-IG / ΔM"),
             ("patch_denoise", "activation patching, denoising (one original block patched into the contrast state) / ΔM",
              "activation patching, denoising / ΔM"),
             ("patch_noise", "activation patching, noising (one block of the original state replaced by the contrast's) / ΔM",
              "activation patching, noising / ΔM"))


# ---- loading -------------------------------------------------------------------------------


def load_frame(run_dir: str | Path) -> pd.DataFrame:
    df = pd.DataFrame(load_rows(run_dir, subdir=PER_PAIR, id_key="pair_id"))
    if df.empty:
        return df
    for col in ("block", "value"):
        if col in df:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def component_names(n_blocks: int, heads: int, n_dual: int) -> list[str]:
    names = [f"b{l:02d}.attn.h{h:02d}.{p}" for l in range(n_blocks) for h in range(heads) for p in ("txt", "img")]
    names += [f"b{l:02d}.attn2.h{h:02d}" for l in range(n_dual) for h in range(heads)]
    names += [f"b{l:02d}.{o}" for l in range(n_blocks) for o in OTHER_PARTS]
    return names


def component_vector(arr: dict[str, np.ndarray], prefix: str = "atp") -> np.ndarray:
    """npz (<prefix>_attn [L, H, 2], _attn2 [L2, H], _other [L, 4]) -> component-level vector (component_names order).
    prefix atp = AtP-IG, dn = write-difference norm (109)."""
    return np.concatenate([arr[f"{prefix}_attn"].reshape(-1), arr[f"{prefix}_attn2"].reshape(-1),
                           arr[f"{prefix}_other"].reshape(-1)])


def pair_vectors(ig_run: str | Path, metas: dict[str, dict]) -> tuple[dict[str, np.ndarray], list[str]]:
    """Per-pair component-level vector / dM (pairs in metas with an npz and finite values) and component names."""
    vecs: dict[str, np.ndarray] = {}
    names = None
    for pid, m in metas.items():
        arr = load_arrays(ig_run, pid, PER_PAIR)
        if arr is None or "atp_attn" not in arr:
            continue
        v = component_vector(arr) / m["delta_m"]
        if not np.isfinite(v).all():
            continue
        vecs[pid] = v
        if names is None:
            L, H, _ = arr["atp_attn"].shape
            names = component_names(L, H, arr["atp_attn2"].shape[0])
    return vecs, names or []


def pair_diffnorms(run: str | Path, pair_ids) -> tuple[dict[str, np.ndarray], list[str]]:
    """Component-level write-difference norms (dn_*, not divided by dM) from 109 npz files, and component names
    (pairs with arrays only)."""
    vecs: dict[str, np.ndarray] = {}
    names = None
    for pid in pair_ids:
        arr = load_arrays(run, pid, PER_PAIR)
        if arr is None or "dn_attn" not in arr:
            continue
        v = component_vector(arr, "dn")
        if not np.isfinite(v).all():
            continue
        vecs[pid] = v
        if names is None:
            L, H, _ = arr["dn_attn"].shape
            names = component_names(L, H, arr["dn_attn2"].shape[0])
    return vecs, names or []


def nnls_fit(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    from scipy.optimize import nnls

    w, _ = nnls(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
    return w


def explained(y: np.ndarray, pred: np.ndarray) -> float:
    """1 - ||y - pred||^2 / ||y||^2."""
    den = float((y ** 2).sum())
    return float("nan") if den <= 0 else 1.0 - float(((y - pred) ** 2).sum()) / den


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float("nan") if na == 0 or nb == 0 else float(a @ b / (na * nb))


def group_separation(sim: np.ndarray, groups: list[str], n_perm: int, seed: int = 0) -> tuple[float, float]:
    """Mean within-group minus mean between-group similarity, and the one-sided (greater) p-value of a permutation
    test over group labels."""
    groups = np.asarray(groups)
    n = len(groups)
    iu = np.triu_indices(n, 1)
    vals = sim[iu]
    ok = np.isfinite(vals)

    def stat(g: np.ndarray) -> float:
        same = (g[:, None] == g[None, :])[iu]
        a, b = vals[ok & same], vals[ok & ~same]
        return float(a.mean() - b.mean()) if len(a) and len(b) else float("nan")

    obs = stat(groups)
    if not np.isfinite(obs) or n_perm <= 0:
        return obs, float("nan")
    rng = np.random.default_rng(seed)
    ge = sum(stat(rng.permutation(groups)) >= obs for _ in range(n_perm))
    return obs, float((1 + ge) / (1 + n_perm))


# ---- LLM judge (does the answer name the value) ------------------------------------------------


def judge_request(meta: dict) -> tuple[dict, bool]:
    """generate() kwargs asking whether each of a_c and a_b indicates value X / value Y / neither, and whether
    X = value_b (swapped deterministically per pair)."""
    import hashlib

    swap = int(hashlib.sha256(meta["pair_id"].encode()).hexdigest(), 16) % 2 == 1
    vx, vy = (meta["value_b"], meta["value_a"]) if swap else (meta["value_a"], meta["value_b"])
    attr = attribute(meta["attribute"])
    user = (f'A model was asked about an image: "{meta["question"]}"\n'
            f"The image was generated from a prompt that states {attr.description} as one of two values.\n"
            f'Value X: "{vx}"\nValue Y: "{vy}"\n\n'
            f'Answer 1: "{meta["answers"]["c"]}"\nAnswer 2: "{meta["answers"]["b"]}"\n\n'
            "For each answer, decide whether it indicates value X, value Y, or neither (if it fits both, is unrelated, "
            "or is too vague to tell). Judge each answer on its own.\n"
            'Return JSON {"answer_1": "X" | "Y" | "neither", "answer_2": "X" | "Y" | "neither"}.')
    schema = {"type": "object",
              "properties": {"answer_1": {"type": "string", "enum": ["X", "Y", "neither"]},
                             "answer_2": {"type": "string", "enum": ["X", "Y", "neither"]}},
              "required": ["answer_1", "answer_2"]}
    return {"messages": [{"role": "system", "content": "You judge short answers about images. Answer in JSON."},
                         {"role": "user", "content": user}], "schema": schema}, swap


def judge_pairs(client, metas: list[dict], concurrency: int) -> list[dict]:
    """Per-pair verdicts {pair_id, c, b, hit_c, hit_b} (c / b is "a" = value_a, "b" = value_b, or "neither")."""
    reqs, swaps = [], []
    for m in metas:
        r, s = judge_request(m)
        reqs.append(r)
        swaps.append(s)
    got = client.generate_many(reqs, max_concurrency=concurrency, desc="98 judge")
    out = []
    for m, s, r in zip(metas, swaps, got):
        if r is None or not isinstance(r.parsed, dict):
            continue
        lab = {"X": "b" if s else "a", "Y": "a" if s else "b", "neither": "neither"}
        c, b = lab.get(r.parsed.get("answer_1"), "neither"), lab.get(r.parsed.get("answer_2"), "neither")
        out.append({"pair_id": m["pair_id"], "attribute": m["attribute"], "c": c, "b": b,
                    "hit_c": c == "a", "hit_b": b == "b", "both": c == "a" and b == "b"})
    return out


# ---- main ----------------------------------------------------------------------------------


class PairSummary:
    """Aggregation for 98. Each method returns a summary.md table (list of dicts); figures accumulate in
    self.figures as (name, caption, fig)."""

    def __init__(self, cfg, ig_run: str | Path, untrained_run: str | Path | None = None,
                 compare_run: str | Path | None = None, pairs: list[dict] | None = None,
                 rejected: list[dict] | None = None, judge: list[dict] | None = None,
                 image_stats: pd.DataFrame | None = None) -> None:
        self.mpc = cfg.minimal_pairs
        self.ig_run = Path(ig_run)
        self.meta = load_meta(ig_run, PER_PAIR, "pair_id")
        if not self.meta:
            raise ValueError(f"no completed pairs in {ig_run}/{PER_PAIR}")
        self.df = load_frame(ig_run)
        self.untrained_run = Path(untrained_run) if untrained_run else None
        self.compare_run = Path(compare_run) if compare_run else None
        self.pairs = pairs or []
        self.rejected = rejected or []
        self.judge = pd.DataFrame(judge or [])
        self.image_stats = image_stats
        present = {m["attribute"] for m in self.meta.values()}
        self.attrs = [a for a in ALL_ATTRIBUTES if a.id in present]
        self.min_dm = float(self.mpc.min_delta_m)
        self.inc = {pid: m for pid, m in self.meta.items() if m["included"]}
        #: AO step (legacy runs without it in the per_pair settings: step 6)
        self.step = int((next(iter(self.meta.values())).get("settings") or {}).get("step", 6))
        self.figures: list[tuple[str, str, object]] = []
        self._vectors: dict[str, np.ndarray] | None = None
        self._names: list[str] | None = None

    # ---- common ------------------------------------------------------------------------------

    def _by_attr(self, metas: dict[str, dict] | None = None) -> dict[str, list[str]]:
        metas = self.inc if metas is None else metas
        out: dict[str, list[str]] = {a.id: [] for a in self.attrs}
        for pid, m in sorted(metas.items(), key=lambda kv: (kv[1]["rank"], kv[0])):
            if m["attribute"] in out:
                out[m["attribute"]].append(pid)
        return out

    def block_matrix(self, kind: str, frame: pd.DataFrame | None = None, metas: dict | None = None,
                     normalize: bool = True) -> pd.DataFrame:
        """Per-block sums, index pair_id, columns block (-1 = emb, 0..R); divided by dM if normalize. Aggregated pairs only."""
        frame = self.df if frame is None else frame
        metas = self.inc if metas is None else metas
        sub = frame[(frame["kind"] == kind) & frame["pair_id"].isin(metas)]
        if sub.empty:
            return pd.DataFrame()
        mat = sub.groupby(["pair_id", "block"])["value"].sum().unstack("block").sort_index(axis=1)
        if normalize:
            dm = pd.Series({pid: metas[pid]["delta_m"] for pid in mat.index})
            mat = mat.div(dm, axis=0)
        return mat

    def vectors(self) -> tuple[dict[str, np.ndarray], list[str]]:
        """Per-pair component-level vector / dM (aggregated pairs)."""
        if self._vectors is None:
            self._vectors, self._names = pair_vectors(self.ig_run, self.inc)
        return self._vectors, self._names

    def attr_vectors(self, pids: dict[str, list[str]] | None = None) -> dict[str, np.ndarray]:
        vecs, _ = self.vectors()
        pids = pids or self._by_attr()
        out = {}
        for aid, ids in pids.items():
            rows = [vecs[p] for p in ids if p in vecs]
            if rows:
                out[aid] = np.mean(rows, axis=0)
        return out

    # ---- pairs and readout ---------------------------------------------------------------------

    def pair_table(self) -> list[dict]:
        made: dict[str, dict] = {}
        for p in self.pairs:
            d = made.setdefault(p["attribute"], {"replace": 0, "insert": 0})
            d[p["method"]] += 1
        rej: dict[str, dict[str, int]] = {}
        for r in self.rejected:
            a = r.get("candidate", {}).get("attribute")
            rej.setdefault(a, {}).setdefault(r["reason"], 0)
            rej[a][r["reason"]] += 1
        rows = []
        for a in self.attrs:
            ms = [m for m in self.meta.values() if m["attribute"] == a.id]
            n = len(ms)
            same = sum(m["same_answer"] for m in ms)
            small = sum(m["excluded_reason"] == "small_delta_m" for m in ms)
            inc = sum(m["included"] for m in ms)
            rows.append({"attribute": a.id, "tier": a.tier, "group": a.group,
                         "96 pairs (replace / insert)": f"{made.get(a.id, {}).get('replace', 0)} / {made.get(a.id, {}).get('insert', 0)}",
                         "dropped by 96": sum(rej.get(a.id, {}).values()),
                         "dropped beyond 77 CLIP tokens": rej.get(a.id, {}).get("beyond_clip_77", 0),
                         "measured by 97": n, "same answer": same, "ΔM < threshold": small, "aggregated": inc,
                         "exclusion rate": _fmt((n - inc) / n if n else float("nan"))})
        return rows

    def readout(self) -> list[dict]:
        rows, labels, means, los, his = [], [], [], [], []
        jd = self.judge.set_index("pair_id") if not self.judge.empty else None
        for a in self.attrs:
            ms = [m for m in self.meta.values() if m["attribute"] == a.id]
            dm = np.array([m["delta_m"] for m in ms], dtype=float)
            m_, lo, hi = bootstrap_ci(dm[:, None], self.mpc.bootstrap)
            r = {"attribute": a.id, "tier": a.tier, "pairs": len(ms),
                 "answer changed": _fmt(1 - np.mean([m["same_answer"] for m in ms])),
                 "mean ΔM": _fmt(m_[0]), "95% CI": f"[{_fmt(lo[0])}, {_fmt(hi[0])}]",
                 "median ΔM": _fmt(float(np.median(dm)))}
            if jd is not None:
                j = jd[jd.index.isin([m["pair_id"] for m in ms])]
                if len(j):
                    r.update({"a_c names value_a": _fmt(j["hit_c"].mean()),
                              "a_b names value_b": _fmt(j["hit_b"].mean()),
                              "both": _fmt(j["both"].mean()), "judged pairs": int(len(j))})
            rows.append(r)
            labels.append(a.id)
            means.append(m_[0])
            los.append(lo[0])
            his.append(hi[0])
        if labels:
            fig = dot_ci_plot(labels, np.array(means), np.array(los), np.array(his),
                              f"readout ΔM = M(h_c) − M(h_b) at block {self.mpc.readout} (all measured pairs)", "ΔM (nats per token)")
            self.figures.append(("readout_delta_m", "ΔM per attribute (mean and 95% CI)", fig))
        return rows

    # ---- maps ----------------------------------------------------------------------------------

    def _profiles(self, kind: str) -> dict[str, tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]]:
        mat = self.block_matrix(kind)
        out = {}
        if mat.empty:
            return out
        for aid, ids in self._by_attr().items():
            sub = mat.loc[[p for p in ids if p in mat.index]]
            if len(sub):
                mean, lo, hi = bootstrap_ci(sub.to_numpy(dtype=float), self.mpc.bootstrap)
                out[aid] = (sub, mean, lo, hi)
        return out

    def maps(self) -> list[dict]:
        rows = []
        for kind, label, en in MAP_KINDS:
            prof = self._profiles(kind)
            if not prof:
                continue
            cols = list(next(iter(prof.values()))[0].columns)
            keep = [i for i, c in enumerate(cols) if c >= 0]          # emb (column -1) is not part of the map
            blocks = np.array([cols[i] for i in keep], dtype=float)
            col_labels = [str(int(c)) for c in blocks]
            mat = np.array([prof[a][1][keep] for a in prof])
            ylabels = [f"{a} ({attribute(a).tier})" for a in prof]
            fig = heatmap(mat, ylabels, col_labels, f"{en} (readout block {self.mpc.readout}, emb excluded)", en)
            self.figures.append((f"map_{kind}", f"attribute x block {label} (emb excluded)", fig))
            if kind != "atp_ig":
                continue
            for aid, (sub, mean, _lo, _hi) in prof.items():
                vals = sub[[cols[i] for i in keep]].to_numpy(dtype=float)
                cents = np.array([depth_centroid(v, blocks) for v in vals])
                cents = cents[np.isfinite(cents)]
                cm, clo, chi = (bootstrap_ci(cents[:, None], self.mpc.bootstrap) if len(cents)
                                else (np.array([np.nan]),) * 3)
                top = np.argsort(-np.nan_to_num(mean[keep], nan=-1e9))[:3]
                rows.append({"attribute": aid, "tier": attribute(aid).tier, "group": attribute(aid).group, "pairs": int(len(sub)),
                             "depth centroid": _fmt(cm[0], 2), "95% CI": f"[{_fmt(clo[0], 2)}, {_fmt(chi[0], 2)}]",
                             "top blocks": ", ".join(col_labels[i] for i in top),
                             "block sum": _fmt(np.nansum(mean[keep]))})
        return rows

    def input_paths(self) -> list[dict]:
        """Input-path breakdown: shares of dM from the latent x, text enc and pooled differences (input-side IG divided
        by dM), and the emb AtP-IG.

        The emb value equals the latent x term (the patch embedding is linear); it is 0 for shared, where x is identical.
        """
        mat = self.block_matrix("atp_ig")
        emb = mat[-1] if -1 in mat else pd.Series(dtype=float)
        rows, labels, ms, los, his = [], [], [], [], []
        for aid, ids in self._by_attr().items():
            per = []
            for p in ids:
                c = self.inc[p].get("checks", {}).get("input")
                if c and abs(c["delta_m"]) > 0 and p in emb.index:
                    per.append([emb[p], c["x"] / c["delta_m"], c["enc"] / c["delta_m"], c["pooled"] / c["delta_m"]])
            if not per:
                continue
            arr = np.array(per, dtype=float)
            mean, lo, hi = bootstrap_ci(arr, self.mpc.bootstrap)
            rows.append({"attribute": aid, "tier": attribute(aid).tier, "pairs": len(per), "emb AtP-IG/ΔM": _fmt(mean[0]),
                         "95% CI": f"[{_fmt(lo[0])}, {_fmt(hi[0])}]", "latent x": _fmt(mean[1]), "text enc": _fmt(mean[2]),
                         "pooled": _fmt(mean[3]), "sum of 3": _fmt(mean[1:].sum())})
            labels.append(aid)
            ms.append(mean[0])
            los.append(lo[0])
            his.append(hi[0])
        if labels and np.nanmax(np.abs(ms)) > 0:
            fig = dot_ci_plot(labels, np.array(ms), np.array(los), np.array(his),
                              "share of ΔM through the latent input (emb AtP-IG / ΔM)", "emb AtP-IG / ΔM")
            self.figures.append(("input_paths", "share through the latent path (emb AtP-IG/ΔM, mean and 95% CI)", fig))
        return rows

    def breakdown(self) -> list[dict]:
        sub = self.df[(self.df["kind"] == "atp_ig") & self.df["pair_id"].isin(self.inc)].copy()
        if sub.empty:
            return []
        sub["group"] = sub["part"].map(PART_GROUPS)
        groups = [g for g in PART_GROUP_ORDER if g != "emb"]          # emb is reported separately by input_paths
        mat = sub.groupby(["pair_id", "group"])["value"].sum().unstack("group").reindex(columns=groups)
        mat = mat.div(pd.Series({p: self.inc[p]["delta_m"] for p in mat.index}), axis=0)
        rows, grid, labels = [], [], []
        for aid, ids in self._by_attr().items():
            s = mat.loc[[p for p in ids if p in mat.index]]
            if not len(s):
                continue
            mean = bootstrap_ci(s.to_numpy(dtype=float), 0)[0]
            grid.append(mean)
            labels.append(aid)
            rows.append({"attribute": aid, "tier": attribute(aid).tier, **{g: _fmt(v) for g, v in zip(groups, mean)}})
        if grid:
            fig = heatmap(np.array(grid), labels, groups, "breakdown: AtP-IG/ΔM summed over blocks",
                          "AtP-IG/ΔM", annotate=True)
            self.figures.append(("breakdown", "attribute x sublayer / path breakdown (sum over blocks)", fig))
        return rows

    def heads(self) -> tuple[list[dict], list[dict]]:
        vecs, names = self.vectors()
        k = int(self.mpc.top_k_heads)
        head_idx = [i for i, n in enumerate(names) if ".attn" in n and ".h" in n]
        head_names = sorted({n.rsplit(".", 1)[0] if n.endswith((".txt", ".img")) else n
                             for n in (names[i] for i in head_idx)})
        pos = {h: [] for h in head_names}
        for i in head_idx:
            n = names[i]
            pos[n.rsplit(".", 1)[0] if n.endswith((".txt", ".img")) else n].append(i)
        rows, tops = [], []
        for aid, ids in self._by_attr().items():
            mats = [vecs[p] for p in ids if p in vecs]
            if not mats:
                continue
            per = np.array([[v[pos[h]].sum() for h in head_names] for v in mats])     # [n, heads]
            shares = []
            for row in np.abs(per):
                if row.sum() > 0:
                    shares.append(np.sort(row)[::-1][:k].sum() / row.sum())
            m, lo, hi = bootstrap_ci(np.array(shares)[:, None], self.mpc.bootstrap)
            rows.append({"attribute": aid, f"top-{k} head share": _fmt(m[0]), "95% CI": f"[{_fmt(lo[0])}, {_fmt(hi[0])}]",
                         "pairs": len(shares)})
            avg = per.mean(0)
            order = np.argsort(-avg)[:5]
            tops.append({"attribute": aid, "heads with largest mean AtP-IG/ΔM": ", ".join(
                f"{head_names[i]} ({_fmt(avg[i])})" for i in order)})
        return rows, tops

    # ---- group separation and A ≈ B -----------------------------------------------------------

    def similarity(self) -> tuple[list[dict], dict]:
        prof = self._profiles("atp_ig")
        av = self.attr_vectors()
        ids = [a.id for a in self.attrs if a.id in prof and a.id in av]
        n = len(ids)
        sp = np.full((n, n), np.nan)
        co = np.full((n, n), np.nan)
        for i in range(n):
            for j in range(n):
                pi, pj = prof[ids[i]], prof[ids[j]]
                ci = [c for c in pi[0].columns if c >= 0]
                a = pd.Series(pi[1], index=pi[0].columns)[ci]
                b = pd.Series(pj[1], index=pj[0].columns).reindex(ci)
                sp[i, j] = spearman(a, b)
                co[i, j] = cosine(av[ids[i]], av[ids[j]])
        labels = [f"{a} ({attribute(a).tier}: {GROUP_EN.get(attribute(a).group, attribute(a).group)})" for a in ids]
        for name, mat, en in (("spearman", sp, "block-level Spearman"), ("cosine", co, "component-level cosine")):
            fig = heatmap(mat, labels, ids, f"similarity of AtP-IG maps ({en})", en, lim=1.0)
            self.figures.append((f"similarity_{name}", f"similarity between attribute maps ({en})", fig))
        rows = []
        b_idx = [i for i, a in enumerate(ids) if attribute(a).tier == "B"]
        groups = [attribute(ids[i]).group for i in b_idx]
        for name, mat in (("block-level Spearman", sp), ("component-level cos", co)):
            sub = mat[np.ix_(b_idx, b_idx)] if b_idx else np.zeros((0, 0))
            if len(b_idx) >= 3 and len(set(groups)) >= 2:
                obs, p = group_separation(sub, groups, self.mpc.permutations)
                iu = np.triu_indices(len(b_idx), 1)
                same = (np.array(groups)[:, None] == np.array(groups)[None, :])[iu]
                rows.append({"similarity": name, "mean within B groups": _fmt(np.nanmean(sub[iu][same])),
                             "mean between B groups": _fmt(np.nanmean(sub[iu][~same])), "difference": _fmt(obs),
                             f"permutation p ({self.mpc.permutations} perms)": _fmt(p, 4), "B attributes": len(b_idx)})
            for g in B_GROUPS:
                gi = [k for k, gg in enumerate(groups) if gg == g]
                if len(gi) >= 2:
                    iu = np.triu_indices(len(gi), 1)
                    rows.append({"similarity": f"{name} (within group {g})", "mean within B groups": _fmt(np.nanmean(sub[np.ix_(gi, gi)][iu])),
                                 "mean between B groups": None, "difference": None, f"permutation p ({self.mpc.permutations} perms)": None,
                                 "B attributes": len(gi)})
        return rows, {"ids": ids, "spearman": sp, "cosine": co}

    def approximate_a_by_b(self) -> tuple[list[dict], list[dict], list[dict]]:
        """Approximate each A component-level map by a non-negative weighted sum of B maps (split-half cross-validation)."""
        vecs, names = self.vectors()
        by = {aid: [p for p in ids if p in vecs] for aid, ids in self._by_attr().items()}
        a_ids = [a.id for a in self.attrs if a.tier == "A" and len(by.get(a.id, [])) >= 2]
        b_ids = [a.id for a in self.attrs if a.tier == "B" and len(by.get(a.id, [])) >= 2]
        if not a_ids or len(b_ids) < 2:
            return [], [], []
        rng = np.random.default_rng(0)
        reps = int(self.mpc.split_half_repeats)
        scores: dict[str, list[float]] = {a: [] for a in a_ids + b_ids}
        ceiling: dict[str, list[float]] = {a: [] for a in a_ids + b_ids}
        common: dict[str, list[float]] = {a: [] for a in a_ids + b_ids}
        specific: dict[str, list[float]] = {a: [] for a in a_ids + b_ids}
        for _ in range(reps):
            h1, h2 = {}, {}
            for aid in a_ids + b_ids:
                ids = by[aid]
                perm = rng.permutation(len(ids))
                k = len(ids) // 2
                h1[aid] = np.mean([vecs[ids[i]] for i in perm[:k]], axis=0)
                h2[aid] = np.mean([vecs[ids[i]] for i in perm[k:]], axis=0)
            m1 = np.mean([h1[a] for a in a_ids + b_ids], axis=0)
            m2 = np.mean([h2[a] for a in a_ids + b_ids], axis=0)
            for aid in a_ids + b_ids:
                basis = [b for b in b_ids if b != aid]
                x1 = np.stack([h1[b] for b in basis], 1)
                x2 = np.stack([h2[b] for b in basis], 1)
                w = nnls_fit(x1, h1[aid])
                scores[aid].append(explained(h2[aid], x2 @ w))
                # noise ceiling: cos between the half maps. If y = mu + noise this is ~ ||mu||^2 / (||mu||^2 + sigma^2),
                # the expected fraction (1 - ||y - mu||^2 / ||y||^2) a noise-free prediction mu explains on the other half
                ceiling[aid].append(cosine(h1[aid], h2[aid]))
                # common shape only: fraction explained by the mean B map (a single non-negative scale), the baseline
                # that the B combination should exceed
                c1, c2 = x1.mean(axis=1, keepdims=True), x2.mean(axis=1, keepdims=True)
                common[aid].append(explained(h2[aid], c2 @ nnls_fit(c1, h1[aid])))
                # cos between the halves of the attribute-specific part (map minus the all-attribute mean); small = noise-dominated
                specific[aid].append(cosine(h1[aid] - m1, h2[aid] - m2))
        full = {aid: np.mean([vecs[p] for p in by[aid]], axis=0) for aid in a_ids + b_ids}
        rows, weights_rows, resid_rows = [], [], []
        wmat = np.zeros((len(a_ids), len(b_ids)))
        for aid in a_ids + b_ids:
            basis = [b for b in b_ids if b != aid]
            x = np.stack([full[b] for b in basis], 1)
            w = nnls_fit(x, full[aid])
            s = np.array(scores[aid])
            c = np.array(ceiling[aid])
            top = np.argsort(-w)[:3]
            rows.append({"attribute": aid, "tier": attribute(aid).tier, "pairs": len(by[aid]),
                         "explained (split-half mean)": _fmt(float(np.mean(s))),
                         "2.5–97.5%": f"[{_fmt(float(np.percentile(s, 2.5)))}, {_fmt(float(np.percentile(s, 97.5)))}]",
                         "noise ceiling (cos between halves)": _fmt(float(np.mean(c))),
                         "explained by common shape only": _fmt(float(np.mean(common[aid]))),
                         "cos of specific part between halves": _fmt(float(np.mean(specific[aid]))),
                         "fit on all pairs": _fmt(explained(full[aid], x @ w)),
                         "largest-weight B": ", ".join(f"{basis[i]} ({_fmt(w[i], 2)})" for i in top if w[i] > 0)})
            if aid in a_ids:
                for i, b in enumerate(basis):
                    wmat[a_ids.index(aid), b_ids.index(b)] = w[i]
                resid = full[aid] - x @ w
                for i in np.argsort(-np.abs(resid))[:10]:
                    resid_rows.append({"attribute": aid, "component": names[i], "y": _fmt(full[aid][i], 4),
                                       "Xw": _fmt(float((x @ w)[i]), 4), "difference": _fmt(float(resid[i]), 4)})
        fig = heatmap(wmat, a_ids, b_ids, "NNLS weights: A map ≈ Σ w * B maps (all pairs)", "weight", annotate=False)
        self.figures.append(("nnls_weights", "weights approximating A by B (all pairs)", fig))
        weights_rows = [{"A attribute": a, **{b: _fmt(wmat[i, j], 3) for j, b in enumerate(b_ids)}}
                        for i, a in enumerate(a_ids)]
        return rows, weights_rows, resid_rows

    # ---- checks --------------------------------------------------------------------------------

    def integration(self) -> list[dict]:
        errs, rel = [], {}
        for m in self.inc.values():
            c = m.get("checks", {}).get("input")
            if c and abs(c["delta_m"]) > 0:
                errs.append(abs(c["x"] + c["enc"] + c["pooled"] - c["delta_m"]) / abs(c["delta_m"]))
        rows = [{"check": "input completeness relative error |Σ<Δu, mean g_u> - ΔM| / ΔM", "median": _fmt(float(np.median(errs)), 4) if errs else None,
                 "90th percentile": _fmt(float(np.percentile(errs, 90)), 4) if errs else None, "pairs": len(errs)}]
        full = self.block_matrix("atp_ig", normalize=False)
        half = self.block_matrix("atp_ig_half", normalize=False)
        common = full.index.intersection(half.index)
        if len(common):
            f_, h_ = full.loc[common], half.loc[common].reindex(columns=full.columns)
            d = (f_ - h_).abs().sum(axis=1) / f_.abs().sum(axis=1).replace(0, np.nan)
            rows.append({"check": "relative difference N vs N/2 points (sum of absolute block values)", "median": _fmt(float(np.nanmedian(d)), 4),
                         "90th percentile": _fmt(float(np.nanpercentile(d, 90)), 4), "pairs": int(len(common))})
        for aid in [a.id for a in self.attrs]:
            e = [abs(m["checks"]["input"]["x"] + m["checks"]["input"]["enc"] + m["checks"]["input"]["pooled"]
                     - m["delta_m"]) / abs(m["delta_m"]) for m in self.inc.values()
                 if m["attribute"] == aid and m.get("checks", {}).get("input")]
            rel[aid] = float(np.median(e)) if e else float("nan")
        rows.append({"check": "per-attribute median completeness relative error (worst attribute)",
                     "median": _fmt(max(rel.values()), 4) if rel else None,
                     "90th percentile": max(rel, key=lambda k: np.nan_to_num(rel[k])) if rel else None, "pairs": None})
        return rows

    def reliability(self) -> list[dict]:
        rows = []
        for kind, label, _en in MAP_KINDS:
            for aid, (sub, *_r) in self._profiles(kind).items():
                sub = sub[[c for c in sub.columns if c >= 0]]           # emb ranks at the top for every pair, so it is left out of the ranking
                rows.append({"map": label, "attribute": aid, "pairs": int(len(sub)),
                             "split-half agreement (Spearman of block ranks)": _fmt(split_half(sub, self.mpc.split_half_repeats))})
        return rows

    def specificity(self) -> list[dict]:
        qs = [q for q, _ in all_questions()]
        q_of = {a.id: a.question_id for a in ALL_ATTRIBUTES}
        grid, labels = [], []
        off: list[float] = []
        rows = []
        for a in self.attrs:
            ratios = []
            for m in self.meta.values():
                if m["attribute"] != a.id or not m.get("spec"):
                    continue
                own = m["spec"].get(q_of[a.id], {}).get("d")
                if own is None or own < self.min_dm:
                    continue
                ratios.append([m["spec"][q]["d"] / own if q in m["spec"] else np.nan for q in qs])
            if not ratios:
                continue
            mean = np.nanmean(np.array(ratios), axis=0)
            grid.append(mean)
            labels.append(a.id)
            others = [abs(v) for q, v in zip(qs, mean) if q != q_of[a.id] and np.isfinite(v)]
            off += others
            top = sorted(((abs(v), q) for q, v in zip(qs, mean) if q != q_of[a.id] and np.isfinite(v)), reverse=True)[:3]
            rows.append({"changed attribute": a.id, "pairs": len(ratios), "median |d_q / d| of other questions": _fmt(float(np.median(others))),
                         "largest other questions": ", ".join(f"{q} ({_fmt(v, 2)})" for v, q in top)})
        if grid:
            fig = heatmap(np.array(grid), labels, qs, "specificity: d_q / d_own (mean over pairs)", "d_q / d_own", lim=1.0)
            self.figures.append(("specificity", "specificity: changed attribute x question (d_q / d of the changed attribute)", fig))
            rows.append({"changed attribute": "(all)", "pairs": None, "median |d_q / d| of other questions": _fmt(float(np.median(off))),
                         "largest other questions": ""})
        return rows

    def patch_agreement(self) -> list[dict]:
        atp = self._profiles("atp_ig")
        rows = []
        for kind, label in (("patch_denoise", "denoising"), ("patch_noise", "noising")):
            pr = self._profiles(kind)
            for aid in atp:
                if aid not in pr:
                    continue
                a = pd.Series(atp[aid][1], index=atp[aid][0].columns)
                b = pd.Series(pr[aid][1], index=pr[aid][0].columns)
                a = a[a.index >= 0]
                rows.append({"comparison": f"AtP-IG vs activation patching, {label}", "attribute": aid,
                             "Spearman (ranks of block means)": _fmt(spearman(a, b.reindex(a.index)))})
        return rows

    def untrained(self) -> list[dict]:
        if self.untrained_run is None:
            return []
        um = load_meta(self.untrained_run, PER_PAIR, "pair_id")
        uf = load_frame(self.untrained_run)
        if not um or uf.empty:
            return []
        u_inc = {p: m for p, m in um.items() if m["included"]}
        rows = []
        for a in self.attrs:
            ids = [p for p, m in u_inc.items() if m["attribute"] == a.id]
            if not ids:
                continue
            sub = {p: u_inc[p] for p in ids}
            t = self.block_matrix("atp_ig", metas={p: self.inc[p] for p in ids if p in self.inc}, normalize=False)
            u = self.block_matrix("atp_ig", frame=uf, metas=sub, normalize=False)
            tp, up = t.mean(), u.mean()
            tp, up = tp[tp.index >= 0], up[up.index >= 0]
            rows.append({"attribute": a.id, "pairs": len(ids),
                         "ΔM (trained)": _fmt(float(np.mean([self.meta[p]["delta_m"] for p in ids if p in self.meta]))),
                         "ΔM (untrained, same answers)": _fmt(float(np.mean([um[p]["delta_m"] for p in ids]))),
                         "Spearman of AtP-IG block ranks": _fmt(spearman(tp, up.reindex(tp.index)))})
        return rows

    def compare(self) -> list[dict]:
        """Compare with another run (e.g. own) on the same pairs: answer-change rate, dM and maps."""
        if self.compare_run is None:
            return []
        cm = load_meta(self.compare_run, PER_PAIR, "pair_id")
        cf = load_frame(self.compare_run)
        if not cm:
            return []
        c_inc = {p: m for p, m in cm.items() if m["included"]}
        mine = self._profiles("atp_ig")
        rows = []
        contrast = next(iter(cm.values())).get("contrast")
        for a in self.attrs:
            ms = [m for m in self.meta.values() if m["attribute"] == a.id]
            os_ = [m for m in cm.values() if m["attribute"] == a.id]
            if not os_:
                continue
            ids = [p for p, m in c_inc.items() if m["attribute"] == a.id]
            other = self.block_matrix("atp_ig", frame=cf, metas={p: c_inc[p] for p in ids}) if ids else pd.DataFrame()
            sp = float("nan")
            if not other.empty and a.id in mine:
                x = pd.Series(mine[a.id][1], index=mine[a.id][0].columns)
                x = x[x.index >= 0]
                sp = spearman(x, other.mean().reindex(x.index))
            errs = [abs(m["checks"]["input"]["x"] + m["checks"]["input"]["enc"] + m["checks"]["input"]["pooled"]
                        - m["delta_m"]) / abs(m["delta_m"]) for m in os_ if m["included"] and m.get("checks", {}).get("input")]
            rows.append({"attribute": a.id, "tier": a.tier,
                         "answer changed (this run)": _fmt(1 - np.mean([m["same_answer"] for m in ms])),
                         f"answer changed ({contrast})": _fmt(1 - np.mean([m["same_answer"] for m in os_])),
                         "aggregated (this run)": _fmt(np.mean([m["included"] for m in ms])),
                         f"aggregated ({contrast})": _fmt(np.mean([m["included"] for m in os_])),
                         "mean ΔM (this run)": _fmt(np.mean([m["delta_m"] for m in ms])),
                         f"mean ΔM ({contrast})": _fmt(np.mean([m["delta_m"] for m in os_])),
                         f"mean emb ratio ({contrast})": _fmt(float(other[-1].mean())) if not other.empty and -1 in other else None,
                         f"median completeness error ({contrast})": _fmt(float(np.median(errs)), 4) if errs else None,
                         "Spearman of AtP-IG block ranks": _fmt(sp)})
        return rows

    def image_change(self) -> list[dict]:
        """For B attributes, whether the final images moved toward the target value (pixel statistics and VLM)."""
        fc = {pid: m for pid, m in load_meta(self.ig_run, FINAL_CHECK, "pair_id").items()}
        st = self.image_stats
        rows = []
        for a in [x for x in self.attrs if x.tier == "B"]:
            ms = [m for m in self.meta.values() if m["attribute"] == a.id and m.get("images")]
            if not ms:
                continue
            r = {"attribute": a.id, "group": a.group, "pairs": len(ms), "pixel statistic": a.pixel_stat or "(VLM only)"}
            for other in ("b6", "b0"):
                px, vl = [], []
                for m in ms:
                    if st is not None and a.pixel_stat:
                        try:
                            sa = st.loc[(m["pair_id"], "a")].to_dict()
                            sb = st.loc[(m["pair_id"], other)].to_dict()
                        except KeyError:
                            sa = sb = None
                        if sa is not None:
                            mv = pixel_moved(a, m["value_a"], m["value_b"], sa, sb)
                            if mv is not None:
                                px.append(mv)
                    if m["pair_id"] in fc:
                        v = vlm_moved(fc[m["pair_id"]]["scores"], m["value_a"], m["value_b"], other)
                        if v is not None:
                            vl.append(v)
                tag = (f"switched at step {self.step} (a vs b{self.step})" if other == "b6"
                       else "switched from step 0 (a vs b0)")
                r[f"pixels: moved {tag}"] = f"{_fmt(np.mean(px))} (n={len(px)})" if px else None
                r[f"VLM: moved {tag}"] = f"{_fmt(np.mean(np.array(vl) > 0))} (n={len(vl)})" if vl else None
                r[f"VLM: mean difference {tag}"] = _fmt(float(np.mean(vl))) if vl else None
            rows.append(r)
        return rows


def compute_image_stats(metas: dict[str, dict]) -> pd.DataFrame:
    """Pixel statistics of pairs with final images (index (pair_id, image))."""
    recs = []
    for pid, m in metas.items():
        for name, path in (m.get("images") or {}).items():
            if Path(path).exists():
                try:
                    recs.append({"pair_id": pid, "image": name, **pixel_stats(path)})
                except OSError as e:
                    logger.warning("[%s] cannot read image %s: %s", pid, path, e)

    if not recs:
        return pd.DataFrame()
    return pd.DataFrame(recs).set_index(["pair_id", "image"])


__all__ = ["MAP_KINDS", "PairSummary", "component_names", "component_vector", "compute_image_stats", "cosine",
           "explained", "group_separation", "judge_pairs", "judge_request", "load_frame", "nnls_fit", "pair_diffnorms",
           "pair_vectors"]
