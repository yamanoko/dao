"""Steering of components found by AtP-IG.

As in ITI (Li et al., 2023), add alpha * sigma_c * theta_hat_c to the output of each selected component c, at every step,
on the conditional CFG branch, for every image token.

- Component output: head paths (attn img / txt, attn2) use z before the out-proj (same decomposition as
  `attention_parts`, [N, d]); MLP uses the ff output before the gate is applied ([N, D]).
- theta_c: run the two texts of a pair (same seed) in one batch from step 0 to `step`, take the difference of the mean
  over image tokens on the conditional branch (target side - opposite side), averaged over steps and pairs.
  theta_hat_c is its unit vector. Components with zero norm are dropped.
- sigma_c: standard deviation, at step `step` on the conditional branch, of the projections onto theta_hat_c of the
  outputs of all image tokens of both texts of the pairs.
- Injection: head paths add alpha sigma_c W_O[:, head columns] theta_hat_c to the image-side attention output; MLP adds
  alpha sigma_c theta_hat_c to the ff output (the gate is applied inside the block; components of the same block and
  module are summed).

Component sets: ao_top (top-k of the AO map), rand (random, kind-matched to ao_top; `swap.matched_random`), other_top
(top-k of another attribute with the least overlap with our own top-k; ties go to the attribute with the more stable
map). Candidates are `swap_candidates` minus bias components (a bias is determined by the gate alone and has no
direction).
"""
from __future__ import annotations

import logging
import time
import zlib
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ...block_roles.components import _out_weight, attention_parts
from ...io_retry import retry_mkdir, retry_write
from ...minimal_pairs.attribution import image_dir
from ...minimal_pairs.data_mean import needed_parts
from ...minimal_pairs.final_check import pixel_stats
from ...minimal_pairs.swap import IMAGES, matched_random, parse_component, swap_candidates
from ..forward import denoise

logger = logging.getLogger(__name__)

#: component sets (table order)
SETS = ("ao_top", "rand", "other_top")
#: rows without steering (a = opposite-side text, b = target-side text)
BASE_ROWS = ("a", "b")
DECODE_BATCH = 8


# ---- component sets ---------------------------------------------------------------------------


def steer_candidates(names: list[str]) -> np.ndarray:
    """Indices of steering candidates (`swap_candidates` without attn_bias / attn2_bias)."""
    return np.asarray([i for i in swap_candidates(names) if parse_component(names[i])[1] not in
                       ("attn_bias", "attn2_bias")], dtype=int)


def attr_maps(vectors: dict[str, np.ndarray], attr_of: dict[str, str], pids=None) -> dict[str, np.ndarray]:
    """Per-attribute map (mean of pair vectors). If pids is given, only those pairs are used."""
    by: dict[str, list[np.ndarray]] = {}
    for pid, v in vectors.items():
        if pids is None or pid in pids:
            by.setdefault(attr_of[pid], []).append(v)
    return {a: np.mean(vs, axis=0) for a, vs in by.items()}


def select_sets(maps: dict[str, np.ndarray], names: list[str], attr: str, ks: list[int], stab: dict[str, float],
                seed: int, fold: int = 0, need_other: bool = True) -> dict:
    """{"ao_top": {k: names}, "rand": {k: names}, "other_top": {k: names}, "other_attr": {k: attr}, "overlap": {k: n}}.

    ao_top and rand are nested in k (rand has the same kind as the i-th element of ao_top). For each k, other_top is the
    top-k of another attribute with the least overlap with our own top-k (ties: higher stab, then attribute name). If
    need_other is False and there is no other attribute's map, other_top / other_attr / overlap stay empty (e.g. a
    reduced run with a single-attribute map)."""
    if attr not in maps:
        raise KeyError(f"attribute {attr} not in maps")
    cand = steer_candidates(names)
    cand_kinds = {int(i): parse_component(names[i])[1] for i in cand}
    max_k = max(ks)
    top = [int(cand[i]) for i in np.argsort(-maps[attr][cand], kind="stable")[:max_k]]
    rng = np.random.default_rng([int(seed), zlib.crc32(attr.encode("utf-8")), int(fold)])
    rand = matched_random(top, [cand_kinds[i] for i in top], cand_kinds, rng)
    others = sorted(a for a in maps if a != attr)
    if not others and need_other:
        raise ValueError(f"[{attr}] no other attribute maps; cannot choose other_top")
    tops = {a: [int(cand[i]) for i in np.argsort(-maps[a][cand], kind="stable")[:max_k]] for a in others}
    out: dict = {"ao_top": {}, "rand": {}, "other_top": {}, "other_attr": {}, "overlap": {}}
    for k in sorted(ks):
        mine = set(top[:k])
        out["ao_top"][k] = [names[i] for i in top[:k]]
        out["rand"][k] = [names[i] for i in rand[:k]]
        if not others:
            continue
        y = min(others, key=lambda a: (len(mine & set(tops[a][:k])), -stab.get(a, float("-inf")), a))
        out["other_top"][k] = [names[i] for i in tops[y][:k]]
        out["other_attr"][k] = y
        out["overlap"][k] = len(mine & set(tops[y][:k]))
    return out


# ---- target value and folds -------------------------------------------------------------------


def target_value(pairs: list[dict], value_order: list[str] | None = None) -> tuple[str, list[dict]]:
    """Target value of the attribute and the pairs containing it (pairs whose value_a is the target get a/b swapped
    in the meta, flipped = True).

    With only two values, the one appearing more often as b (binary); otherwise the value appearing in the most pairs
    (ties: more often as b, then value_order)."""
    if not pairs:
        raise ValueError("no pairs")
    order = {v: i for i, v in enumerate(value_order or [])}
    n_b: dict[str, int] = {}
    n_any: dict[str, int] = {}
    for p in pairs:
        n_b[str(p["value_b"])] = n_b.get(str(p["value_b"]), 0) + 1
        for v in {str(p["value_a"]), str(p["value_b"])}:
            n_any[v] = n_any.get(v, 0) + 1
    rank = (lambda v: (-n_b.get(v, 0), order.get(v, len(order)), v)) if len(n_any) == 2 else \
        (lambda v: (-n_any[v], -n_b.get(v, 0), order.get(v, len(order)), v))
    target = min(n_any, key=rank)
    out = []
    for p in pairs:
        va, vb = str(p["value_a"]), str(p["value_b"])
        if vb == target:
            out.append({**p, "flipped": False})
        elif va == target:
            out.append({**p, "flipped": True, "text_a": p["text_b"], "text_b": p["text_a"], "value_a": vb, "value_b": va,
                        **({"phrase_a": p.get("phrase_b"), "phrase_b": p.get("phrase_a")} if "phrase_a" in p else {})})
    return target, out


def split_folds(pids: list[str], n_folds: int, seed: int, attr: str) -> list[list[str]]:
    """Order pairs by a permutation determined by seed and attribute, and split into n_folds folds (original order within each fold)."""
    if n_folds < 2:
        raise ValueError(f"number of folds must be >= 2: {n_folds}")
    perm = np.random.default_rng([int(seed), zlib.crc32(attr.encode("utf-8"))]).permutation(len(pids))
    fold_of = {pids[int(j)]: i % n_folds for i, j in enumerate(perm)}
    return [[p for p in pids if fold_of[p] == f] for f in range(n_folds)]


# ---- direction statistics ---------------------------------------------------------------------


def _head_name(block: int, path: str, head: int) -> str:
    return f"b{block:02d}.attn2.h{head:02d}" if path == "attn2" else f"b{block:02d}.attn.h{head:02d}.{path}"


class DirectionCollector:
    """Forward hooks on attn / attn2 / ff that accumulate component outputs on the conditional branch (also serves as
    the `denoise` controller).

    Set signs (per row: +1 = target side, -1 = opposite side) before generating. Accumulates sum_row sign * token mean
    over all steps, and first/second moments over all tokens (float64) at step `step`."""

    def __init__(self, transformer, parts: dict[int, dict], step: int, head_chunk: int = 8, row_chunk: int = 2) -> None:
        self.parts = parts
        self.step = int(step)
        self.head_chunk = int(head_chunk)
        self.row_chunk = int(row_chunk)
        self.cur: int | None = None
        self.signs: torch.Tensor | None = None
        self.diff: dict[str, torch.Tensor] = {}
        self.s1: dict[str, torch.Tensor] = {}
        self.s2: dict[str, torch.Tensor] = {}
        self.n: dict[str, int] = {}
        self.steps_seen: set[int] = set()
        self._handles = []
        for block, p in parts.items():
            blk = transformer.transformer_blocks[block]
            if p["img"] or p["txt"]:
                self._handles.append(blk.attn.register_forward_hook(partial(self._attn_hook, block, ("img", "txt")),
                                                                    with_kwargs=True))
            if p["attn2"]:
                if not getattr(blk, "use_dual_attention", False):
                    raise ValueError(f"block {block} has no attn2")
                self._handles.append(blk.attn2.register_forward_hook(partial(self._attn_hook, block, ("attn2",)),
                                                                     with_kwargs=True))
            if p["mlp"]:
                self._handles.append(blk.ff.register_forward_hook(partial(self._ff_hook, block)))

    def before_step(self, step: int | None) -> None:
        self.cur = step
        if step is not None:
            self.steps_seen.add(int(step))

    def _cond(self, x: torch.Tensor) -> torch.Tensor:
        r, n = self.signs.shape[0], x.shape[0]
        if n == 2 * r:
            return x[r:]
        if n == r:
            return x
        raise ValueError(f"batch {n} does not match the number of rows {r} (or twice that with CFG)")

    def _acc(self, name: str, vals: torch.Tensor, signs: torch.Tensor) -> None:
        """vals [R, N, d] (conditional-branch rows)."""
        v = vals.double()
        add = (signs.to(v.device, v.dtype)[:, None] * v.mean(1)).sum(0)
        self.diff[name] = add if name not in self.diff else self.diff[name] + add
        if self.cur == self.step:
            flat = v.reshape(-1, v.shape[-1])
            s1, s2 = flat.sum(0), flat.t() @ flat
            if name in self.s1:
                self.s1[name] += s1
                self.s2[name] += s2
                self.n[name] += flat.shape[0]
            else:
                self.s1[name], self.s2[name], self.n[name] = s1, s2, flat.shape[0]

    def _attn_hook(self, block: int, paths: tuple[str, ...], module, args, kwargs, output):
        if self.cur is None:
            return None
        x = kwargs.get("hidden_states", args[0] if args else None)
        ctx = kwargs.get("encoder_hidden_states") if paths != ("attn2",) else None
        x = self._cond(x)
        ctx = None if ctx is None else self._cond(ctx)
        part = self.parts[block]
        heads = sorted(set().union(*(part[p] for p in paths)))
        with torch.no_grad():
            for h0 in range(0, len(heads), self.head_chunk):
                hs = heads[h0:h0 + self.head_chunk]
                hidx = torch.as_tensor(hs, device=x.device)
                for r0 in range(0, x.shape[0], self.row_chunk):
                    rows = slice(r0, r0 + self.row_chunk)
                    z_img, z_txt = attention_parts(module, x[rows], None if ctx is None else ctx[rows], head_idx=hidx)
                    for path, z in zip(paths, (z_img, z_txt)):
                        for j, h in enumerate(hs):
                            if h in part[path]:
                                self._acc(_head_name(block, path, h), z[:, j], self.signs[rows])
                    del z_img, z_txt
        return None

    def _ff_hook(self, block: int, module, args, output):
        if self.cur is None:
            return None
        with torch.no_grad():
            self._acc(f"b{block:02d}.mlp", self._cond(output).float(), self.signs)
        return None

    def close(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles = []


@torch.no_grad()
def direction_stats(backend, pairs: list[dict], comps: list[str], step: int, batch: int = 8, head_chunk: int = 8,
                    row_chunk: int = 2) -> tuple[dict[str, dict], list[str]]:
    """Per-component theta_hat, sigma and ||theta|| from direction pairs (text_b = target side, text_a = opposite side, seed).

    Returns ({component: {"theta": [d] float32 CPU (unit length), "sigma", "norm"}}, components dropped for zero norm).
    Bias components are ignored."""
    if not pairs:
        raise ValueError("no pairs for directions")
    comps = list(dict.fromkeys(c for c in comps if parse_component(c)[1] not in ("attn_bias", "attn2_bias")))
    parts = needed_parts([comps])
    tr = backend.transformer
    dt = tr.dtype
    coll = DirectionCollector(tr, parts, step, head_chunk, row_chunk)
    t0 = time.time()
    try:
        for i in range(0, len(pairs), batch):
            chunk = pairs[i:i + batch]
            texts = [t for p in chunk for t in (p["text_b"], p["text_a"])]
            coll.signs = torch.tensor([1.0, -1.0] * len(chunk))
            emb = tuple(t.to(dt) for t in backend.embeds_for(texts))
            x0 = torch.cat([backend.initial([int(p["seed"])]).expand(2, -1, -1, -1) for p in chunk]).to(dt)
            denoise(backend.pipe, x0, backend.sigmas, emb, backend.guidance_scale, 0, step + 1, controller=coll)
    finally:
        coll.close()
    n_steps = len(coll.steps_seen)
    out: dict[str, dict] = {}
    dropped = []
    for name in comps:
        if name not in coll.diff or name not in coll.s1:
            raise RuntimeError(f"could not collect outputs of {name}")
        theta = coll.diff[name] / (len(pairs) * n_steps)
        norm = float(theta.norm())
        if not norm > 1e-12:
            dropped.append(name)
            continue
        u = theta / norm
        n = coll.n[name]
        mu = coll.s1[name] / n
        var = float(u @ (coll.s2[name] / n) @ u - (u @ mu) ** 2)
        out[name] = {"theta": u.float().cpu(), "sigma": float(np.sqrt(max(var, 0.0))), "norm": norm}
    logger.info("[directions] %d pairs, %d components (%d dropped), steps 0-%d, %.0f s", len(pairs), len(out), len(dropped), step,
                time.time() - t0)
    return out, dropped


# ---- per-row deltas and steering --------------------------------------------------------------


def component_delta(transformer, name: str, st: dict, alpha: float) -> tuple[tuple[int, str], torch.Tensor]:
    """((block, module), delta [D], fp32 CPU) for one component. module is attn / attn2 / ff."""
    block, kind, head = parse_component(name)
    blk = transformer.transformer_blocks[block]
    vec = float(alpha) * float(st["sigma"]) * st["theta"].float()
    if kind == "mlp":
        return (block, "ff"), vec
    if kind not in ("attn.img", "attn.txt", "attn2"):
        raise ValueError(f"component cannot be steered: {name}")
    attn = blk.attn2 if kind == "attn2" else blk.attn
    w, _ = _out_weight(attn)
    dh = w.shape[1] // attn.heads
    d = w[:, head * dh:(head + 1) * dh].cpu() @ vec
    return (block, "attn2" if kind == "attn2" else "attn"), d


def row_deltas(transformer, rows: list[tuple[list[str], float, dict] | None]) -> dict[tuple[int, str], torch.Tensor]:
    """Per-row (component names, alpha, directions) -> {(block, module): [R, D]} (rows without a delta are 0;
    components missing from the directions are skipped)."""
    acc: dict[tuple[int, str], dict[int, torch.Tensor]] = {}
    for r, row in enumerate(rows):
        if row is None:
            continue
        comps, alpha, stats = row
        for name in comps:
            if name not in stats:
                continue
            key, d = component_delta(transformer, name, stats[name], alpha)
            slot = acc.setdefault(key, {})
            slot[r] = d if r not in slot else slot[r] + d
    out = {}
    for key, slot in acc.items():
        dim = next(iter(slot.values())).shape[0]
        t = torch.zeros(len(rows), dim)
        for r, d in slot.items():
            t[r] = d
        out[key] = t
    return out


class ComponentSteerer:
    """Forward hooks on attn / attn2 / ff that add per-row deltas [R, D] to the image-side output on the conditional CFG
    branch (same convention as `vectors.RowDeltaInjector`; remove with `close()`)."""

    def __init__(self, transformer, deltas: dict[tuple[int, str], torch.Tensor]) -> None:
        self.calls = 0
        self._handles = []
        for (block, mod), d in sorted(deltas.items()):
            m = getattr(transformer.transformer_blocks[block], mod, None)
            if m is None:
                raise ValueError(f"block {block} has no {mod}")
            self._handles.append(m.register_forward_hook(partial(self._hook, d, mod == "attn")))

    def _hook(self, delta: torch.Tensor, joint: bool, module, args, output):
        img = output[0] if joint else output
        r, n = delta.shape[0], img.shape[0]
        d = delta.to(device=img.device, dtype=img.dtype)[:, None, :]
        if n == 2 * r:
            img = torch.cat([img[:r], img[r:] + d], dim=0)
        elif n == r:
            img = img + d
        else:
            raise ValueError(f"batch {n} does not match delta rows {r} (or twice that with CFG)")
        self.calls += 1
        return (img, *output[1:]) if joint else img

    def close(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles = []


# ---- batched generation of pairs ---------------------------------------------------------------


@dataclass(frozen=True)
class SteerCondition:
    sel: str       # SETS
    k: int
    alpha: float

    @property
    def name(self) -> str:
        return f"{self.sel}{self.k}_a{self.alpha:g}"


def steer_conditions(sets: list[str], ks: list[int], alphas: list[float],
                     grids: dict[str, list[float]] | None = None) -> list[SteerCondition]:
    """Order: set -> k -> alpha. If grids (`choose_alphas` grids, {"<set><k>": list of alpha}) is given, alpha comes
    from that list."""
    bad = [s for s in sets if s not in SETS]
    if bad or not sets or not ks or not alphas:
        raise ValueError(f"sets, k and alpha must be non-empty (unknown sets {bad}, {SETS})")
    out = []
    for s in SETS:
        if s not in sets:
            continue
        for k in sorted(set(ks)):
            if grids is not None and f"{s}{k}" not in grids:
                raise KeyError(f"{s}{k} not in alpha grid: {sorted(grids)}")
            al = grids[f"{s}{k}"] if grids is not None else alphas
            if not al or any(not float(a) > 0 for a in al):
                raise ValueError(f"alpha must be positive: {al}")
            out += [SteerCondition(s, int(k), float(a)) for a in sorted({float(x) for x in al})]
    return out


@dataclass
class SteerItem:
    pair: dict                         # direction-aligned pair meta (text_a = opposite side, text_b = target side)
    components: dict[str, list[str]]   # condition name -> component names
    stats: dict[str, dict]             # directions for this pair's fold
    fold: int
    selection: dict | None = None      # select_sets result (kept in meta)

    @property
    def pair_id(self) -> str:
        return str(self.pair["pair_id"])


def _arr(im) -> np.ndarray:
    return np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0


class SteerJob:
    """Turn each pair into rows [a, b, condition rows ...], generate from step 0 with the same seed, and write images to
    `<run_dir>/images/<pair_id>/<row>.png`."""

    def __init__(self, backend, conds: list[SteerCondition], run_dir: str | Path, settings: dict | None = None) -> None:
        self.backend = backend
        self.conds = list(conds)
        self.run_dir = Path(run_dir)
        self.settings = settings or {}

    @property
    def row_names(self) -> list[str]:
        return [*BASE_ROWS, *[c.name for c in self.conds]]

    @torch.no_grad()
    def generate(self, items: list[SteerItem]) -> tuple[torch.Tensor, int]:
        b = self.backend
        tr = b.transformer
        names = self.row_names
        k = len(names)
        texts, rows = [], []
        for it in items:
            texts += [it.pair["text_b"] if n == "b" else it.pair["text_a"] for n in names]
            rows += [None, None] + [(it.components[c.name], c.alpha, it.stats) for c in self.conds]
        emb = tuple(t.to(tr.dtype) for t in b.embeds_for(texts))
        x0 = torch.cat([b.initial([int(it.pair["seed"])]).expand(k, -1, -1, -1) for it in items]).to(tr.dtype)
        steerer = ComponentSteerer(tr, row_deltas(tr, rows))
        try:
            x_end = denoise(b.pipe, x0, b.sigmas, emb, b.guidance_scale)
        finally:
            steerer.close()
        return x_end, steerer.calls

    def run(self, items: list[SteerItem]) -> list[tuple[dict, list[dict]]]:
        """Generate a batch of pairs, save images, and return (meta, rows) per pair (the caller saves them)."""
        from ...activations.x0_decode import decode_latents_to_images

        t0 = time.time()
        names = self.row_names
        k = len(names)
        x_end, calls = self.generate(items)
        images = []
        for i in range(0, x_end.shape[0], DECODE_BATCH):
            images += decode_latents_to_images(self.backend.pipe.vae, x_end[i:i + DECODE_BATCH])
        sec = round(time.time() - t0, 2)
        out = []
        for j, it in enumerate(items):
            d = image_dir(self.run_dir / IMAGES, it.pair_id)
            retry_mkdir(d)
            ims = dict(zip(names, images[j * k:(j + 1) * k]))
            rel = {}
            for n, im in ims.items():
                path = d / f"{n}.png"
                retry_write(lambda im=im, path=path: im.save(path), path)
                rel[n] = str(path.relative_to(self.run_dir))
            arrs = {n: _arr(im) for n, im in ims.items()}
            diff_a = {n: float(np.abs(x - arrs["a"]).mean()) for n, x in arrs.items()}
            diff_b = {n: float(np.abs(x - arrs["b"]).mean()) for n, x in arrs.items()}
            stats = {n: pixel_stats(im) for n, im in ims.items()}
            p = it.pair
            meta = {
                "pair_id": it.pair_id,
                **{key: p.get(key) for key in ("attribute", "tier", "group", "method", "rank", "seed", "text_a", "text_b",
                                                "value_a", "value_b", "flipped", "question_id", "question")},
                "fold": it.fold,
                "conditions": [{"name": c.name, "mode": "all", "sel": c.sel, "k": c.k, "alpha": c.alpha, "lam": 1.0}
                               for c in self.conds],
                "components": it.components,
                "used": {c.name: [x for x in it.components[c.name] if x in it.stats] for c in self.conds},
                "selection": it.selection, "images": rel, "pixel_diff": diff_a, "pixel_diff_b": diff_b,
                "pixel_stats": stats, "steer_calls": calls, "seconds": sec, "batch_size": len(items),
                "settings": self.settings,
            }
            rows = [{"image": n, "metric": "pixel_diff", "value": diff_a[n]} for n in names]
            rows += [{"image": n, "metric": "pixel_diff_b", "value": diff_b[n]} for n in names]
            rows += [{"image": n, "metric": key, "value": v} for n in names for key, v in stats[n].items()]
            out.append((meta, rows))
        return out


# ---- aggregation (CPU) ------------------------------------------------------------------------


def steer_frame(metas: dict[str, dict], vlms: dict[str, dict], checks: pd.DataFrame | None) -> pd.DataFrame:
    """Long format of pair x condition (`success.success_frame` plus alpha, fold and pixel differences)."""
    from ...minimal_pairs.success import success_frame

    fr = success_frame(metas, vlms, checks)
    alpha = {(pid, c["name"]): float(c["alpha"]) for pid, m in metas.items() for c in m["conditions"]}
    fr["alpha"] = [alpha.get((p, c), np.nan) for p, c in zip(fr["pair_id"], fr["condition"])]
    fr["fold"] = [metas[p].get("fold") for p in fr["pair_id"]]
    fr["pixel_diff_a"] = [metas[p]["pixel_diff"].get(c) for p, c in zip(fr["pair_id"], fr["condition"])]
    fr["pixel_diff_b"] = [metas[p]["pixel_diff_b"].get(c) for p, c in zip(fr["pair_id"], fr["condition"])]
    return fr


def base_frame(metas: dict[str, dict], vlms: dict[str, dict]) -> pd.DataFrame:
    """s for the non-steered rows (a, b) (pair x row)."""
    from ...minimal_pairs.success import score_of

    rows = []
    for pid, m in metas.items():
        sc = (vlms.get(pid) or {}).get("scores")
        va, vb = str(m["value_a"]), str(m["value_b"])
        for name in BASE_ROWS:
            s = score_of(sc, name, va, vb)
            if s is not None:
                rows.append({"pair_id": pid, "attribute": m["attribute"], "image": name, "s": s, "positive": s > 0})
    return pd.DataFrame(rows, columns=["pair_id", "attribute", "image", "s", "positive"])


def alpha_rows(frame: pd.DataFrame) -> pd.DataFrame:
    """Success rate, broken rate and mean pixel difference per attribute x set x k x alpha."""
    g = frame.groupby(["attribute", "sel", "k", "alpha"], sort=False)
    out = g.agg(n=("success", "size"), success=("success", "sum"), broken=("broken", "sum"),
                pixel_diff_a=("pixel_diff_a", "mean"), pixel_diff_b=("pixel_diff_b", "mean")).reset_index()
    out["rate"] = out["success"] / out["n"]
    out["broken_rate"] = out["broken"] / out["n"]
    return out


def best_rows(table: pd.DataFrame) -> pd.DataFrame:
    """Per attribute x set x k, the alpha row with the highest success rate (ties: smaller alpha)."""
    t = table.sort_values(["attribute", "sel", "k", "rate", "alpha"], ascending=[True, True, True, False, True])
    return t.groupby(["attribute", "sel", "k"], sort=False).head(1).reset_index(drop=True)


def verdict(best: pd.DataFrame, min_diff: float = 0.2, max_broken: float = 0.3, min_attrs: int = 2) -> dict:
    """Stage A verdict (fixed before running): an attribute passes if for some k, ao_top - rand >= min_diff and the
    ao_top broken rate <= max_broken. Effective if at least min_attrs attributes pass."""
    idx = {(r.attribute, r.sel, int(r.k)): r for r in best.itertuples()}
    rows, passed = [], []
    for attr in sorted({a for a, _, _ in idx}):
        ok_any = False
        for k in sorted({k for a, _, k in idx if a == attr}):
            top, rnd, oth = idx.get((attr, "ao_top", k)), idx.get((attr, "rand", k)), idx.get((attr, "other_top", k))
            if top is None or rnd is None:
                continue
            diff = float(top.rate - rnd.rate)
            ok = diff >= min_diff - 1e-9 and float(top.broken_rate) <= max_broken + 1e-9
            ok_any |= ok
            rows.append({"attribute": attr, "k": k, "ao_top": float(top.rate), "alpha_ao_top": float(top.alpha),
                         "rand": float(rnd.rate), "alpha_rand": float(rnd.alpha),
                         "other_top": None if oth is None else float(oth.rate),
                         "ao_top_minus_rand": diff,
                         "ao_top_minus_other": None if oth is None else float(top.rate - oth.rate),
                         "ao_top_broken": float(top.broken_rate), "pass": ok})
        if ok_any:
            passed.append(attr)
    return {"rows": rows, "passed": passed, "n_attrs": len({r["attribute"] for r in rows}),
            "effective": len(passed) >= min_attrs,
            "rule": f"An attribute passes if for some k, ao_top - rand >= {min_diff} (best alpha per set) and the ao_top "
                    f"broken rate <= {max_broken:.0%}. Effective with >= {min_attrs} attributes"}


def stage_b_choice(table: pd.DataFrame, res: dict, prefer_k: int = 16, n_alphas: int = 2) -> dict:
    """k and alpha for stage B (fixed before the main run): k is the one with more attributes passing stage A (ties:
    prefer_k); alpha is, per set, the n_alphas values with the highest success rate averaged over attributes at that k
    (ties: smaller alpha). The returned grids are in `steer_conditions` format."""
    ks = sorted({int(r["k"]) for r in res["rows"]})
    if not ks:
        raise ValueError("no stage A verdict rows")
    n_pass = {k: sum(bool(r["pass"]) for r in res["rows"] if int(r["k"]) == k) for k in ks}
    best = max(n_pass.values())
    tied = [k for k in ks if n_pass[k] == best]
    k = prefer_k if prefer_k in tied else max(tied)
    grids = {}
    for sel in SETS:
        sub = table[(table["sel"] == sel) & (table["k"] == k)]
        if sub.empty:
            continue
        m = sub.groupby("alpha")["rate"].mean()
        grids[f"{sel}{k}"] = sorted(float(a) for a, _ in sorted(m.items(), key=lambda x: (-x[1], x[0]))[:n_alphas])
    return {"k": k, "n_pass": n_pass, "grids": grids,
            "rule": f"k with more attributes passing stage A (ties: {prefer_k}); alpha per set: the {n_alphas} values "
                    f"with the highest success rate averaged over attributes at that k (ties: smaller alpha)"}


def choose_alphas(checks: pd.DataFrame, metas: dict[str, dict], max_broken: float = 0.3) -> dict:
    """alpha sweep: per set x k, scan alpha in increasing order and take alpha_hi as the last alpha before the broken
    rate first exceeds max_broken (or the smallest alpha if it already exceeds); the main-run alphas are
    [alpha_hi/4, alpha_hi/2, alpha_hi]. The returned grids are {"<set><k>": list of alpha}."""
    cond = {(pid, c["name"]): c for pid, m in metas.items() for c in m["conditions"]}
    rates: dict[str, dict[float, list[bool]]] = {}
    for pid, img, broken in zip(checks["pair_id"], checks["image"], checks["broken"]):
        c = cond.get((pid, img))
        if c is not None:
            rates.setdefault(f"{c['sel']}{int(c['k'])}", {}).setdefault(float(c["alpha"]), []).append(bool(broken))
    if not rates:
        raise ValueError("no steered images in the sweep")
    tables, his, grids = {}, {}, {}
    for key, by_alpha in rates.items():
        table = {a: float(np.mean(v)) for a, v in sorted(by_alpha.items())}
        hi = None
        for a, r in table.items():
            if r > max_broken + 1e-9:
                break
            hi = a
        hi = min(table) if hi is None else hi
        tables[key], his[key], grids[key] = table, hi, [hi / 4, hi / 2, hi]
    return {"broken_rate": tables, "alpha_hi": his, "grids": grids,
            "rule": f"per set x k, scan alpha in increasing order; alpha_hi = last alpha before the broken rate first "
                    f"exceeds {max_broken:.0%} (the smallest alpha if it already exceeds) -> alpha_hi/4, alpha_hi/2, alpha_hi"}


__all__ = ["BASE_ROWS", "ComponentSteerer", "DirectionCollector", "SETS", "SteerCondition", "SteerItem", "SteerJob",
           "alpha_rows", "attr_maps", "base_frame", "best_rows", "choose_alphas", "component_delta", "direction_stats",
           "row_deltas", "select_sets", "split_folds", "stage_b_choice", "steer_candidates", "steer_conditions",
           "steer_frame", "target_value", "verdict"]
