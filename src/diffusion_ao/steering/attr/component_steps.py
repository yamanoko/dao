"""Variants of component steering (extends `component.py`).

Three differences from `component.py` (compared in combination):

- Generation text: in addition to the opposite-side text (opp, as in `component.py`), a neutral text with only the
  attribute words (the phrase, for pairs made by inserting a phrase) removed (neu; `pair_neutral`).
- Direction: in addition to the direction averaged over steps 0-6 (avg, as in `component.py`; the same delta at every
  step), per-step directions (step; theta_t and sigma_t are built for all 28 steps and added only at that step;
  `step_direction_stats`).
- Broken: only images that do not hold together as images (`minimal_pairs.validity`). The alpha sweep uses the same rule
  as `component.choose_alphas`, per set x k x direction type.

Component sets, folds and injection (alpha sigma theta_hat, conditional CFG branch, all image tokens) are as in
`component.py`.
"""
from __future__ import annotations

import difflib
import logging
import os
import re
import time
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ...block_roles.components import _out_weight
from ...io_retry import retry_mkdir, retry_write
from ...minimal_pairs.attribution import image_dir
from ...minimal_pairs.data_mean import needed_parts
from ...minimal_pairs.final_check import pixel_stats
from ...minimal_pairs.swap import IMAGES, parse_component
from ..forward import denoise
from .component import DECODE_BATCH, SETS, DirectionCollector, _arr

logger = logging.getLogger(__name__)

#: generation texts (opp = opposite-side text, neu = neutral text) and direction types (avg = mean over steps 0-step, step = per step)
PROMPTS = ("opp", "neu")
DIRS = ("avg", "step")
#: rows without steering (a = opposite-side text, b = target-side text, n = neutral text)
BASE_ROWS = ("a", "b", "n")
#: replacements whose two sides share a prefix of at least this length are treated as noun-form changes (singular / plural, ...) and get no neutral text
STEM = 4


# ---- neutral texts -----------------------------------------------------------------------------


def _norm(w: str) -> str:
    return re.sub(r"[^0-9a-z]", "", w.lower())


def neutral_text(text_a: str, text_b: str) -> str | None:
    """Text with every differing span (word-level diff) removed. None if it cannot be built (a difference is not a
    replacement, both sides share a word or a common prefix, no difference, or nothing remains)."""
    wa, wb = text_a.split(), text_b.split()
    keep, changed = [], False
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(a=wa, b=wb, autojunk=False).get_opcodes():
        if tag == "equal":
            keep += wa[i1:i2]
            continue
        if tag != "replace":
            return None
        xa = [_norm(w) for w in wa[i1:i2]]
        xb = [_norm(w) for w in wb[j1:j2]]
        if any((u and u == v) or len(os.path.commonprefix([u, v])) >= STEM for u in xa for v in xb):
            return None   # same word (differing only in punctuation) or shared prefix on both sides = the replacement mixes in added words / form changes
        changed = True
    text = re.sub(r"\s+([,.;:!?])", r"\1", " ".join(keep))
    text = re.sub(r"^[\s,.;:!?]+", "", text).strip()
    if not changed or not text:
        return None
    return _cap(text, text_a)


def _cap(text: str, like: str) -> str:
    return text[0].upper() + text[1:] if like[:1].isupper() and text[:1].islower() else text


def _strip_phrase(text: str, phrase: str | None) -> str | None:
    if not phrase or phrase not in text:
        return None
    s = re.sub(r"\s+", " ", text.replace(phrase, " ", 1))
    s = re.sub(r"\s+([,.;:!?])", r"\1", s)
    s = re.sub(r"([,;:])(?:\s*[,;:])+", r"\1", s)
    return s.strip(" ,;:")


def phrase_neutral(text_a: str, text_b: str, phrase_a: str | None, phrase_b: str | None) -> str | None:
    """Neutral text for phrase-inserted pairs (method insert): the text with the phrase removed if both sides agree, otherwise None."""
    na, nb = _strip_phrase(text_a, phrase_a), _strip_phrase(text_b, phrase_b)
    if not na or na != nb:
        return None
    return _cap(na, text_a)


def pair_neutral(p: dict) -> str | None:
    """Neutral text of a pair. Phrase-inserted pairs (method insert) drop the phrase (`phrase_neutral`); others use the word diff (`neutral_text`)."""
    if p.get("method") == "insert":
        return phrase_neutral(p["text_a"], p["text_b"], p.get("phrase_a"), p.get("phrase_b"))
    return neutral_text(p["text_a"], p["text_b"])


# ---- per-step directions ----------------------------------------------------------------------


class StepDirectionCollector(DirectionCollector):
    """Collects per step with the `DirectionCollector` hooks. If units is None, sum sign * token mean (diff [T, d]);
    with units ({component: [T, d] unit vectors}), (count, sum, sum of squares) of the projection onto that step's
    direction (proj [T, 3])."""

    def __init__(self, transformer, parts: dict[int, dict], n_steps: int, head_chunk: int = 8, row_chunk: int = 2,
                 units: dict[str, torch.Tensor] | None = None) -> None:
        super().__init__(transformer, parts, -1, head_chunk, row_chunk)
        self.n_steps = int(n_steps)
        self.units = units
        self.proj: dict[str, torch.Tensor] = {}

    def _acc(self, name: str, vals: torch.Tensor, signs: torch.Tensor) -> None:
        t = int(self.cur)
        v = vals.double()
        if self.units is None:
            if name not in self.diff:
                self.diff[name] = torch.zeros(self.n_steps, v.shape[-1], dtype=v.dtype, device=v.device)
            self.diff[name][t] += (signs.to(v.device, v.dtype)[:, None] * v.mean(1)).sum(0)
            return
        p = v @ self.units[name][t].to(v.device, v.dtype)
        if name not in self.proj:
            self.proj[name] = torch.zeros(self.n_steps, 3, dtype=v.dtype, device=v.device)
        self.proj[name][t] += torch.stack([v.new_tensor(float(p.numel())), p.sum(), (p * p).sum()])


@torch.no_grad()
def step_direction_stats(backend, pairs: list[dict], comps: list[str], batch: int = 8, head_chunk: int = 8,
                         row_chunk: int = 2) -> tuple[dict[str, dict], list[str]]:
    """Per-component per-step directions from direction pairs (text_b = target side, text_a = opposite side, seed)
    run over all steps.

    Returns ({component: {"theta": [T, d] (unit length per row, 0 for zero-norm steps), "sigma": [T], "norm": [T]}
    (float32 CPU)}, components with zero norm at every step). The first pass gives theta_t (mean pair difference), the
    second sigma_t (std of the projections of all image tokens at that step onto theta_hat_t)."""
    if not pairs:
        raise ValueError("no pairs for directions")
    comps = list(dict.fromkeys(c for c in comps if parse_component(c)[1] not in ("attn_bias", "attn2_bias")))
    parts = needed_parts([comps])
    tr = backend.transformer
    dt = tr.dtype
    n_steps = int(backend.sigmas.shape[0]) - 1

    def run(coll: StepDirectionCollector) -> None:
        try:
            for i in range(0, len(pairs), batch):
                chunk = pairs[i:i + batch]
                coll.signs = torch.tensor([1.0, -1.0] * len(chunk))
                emb = tuple(t.to(dt) for t in backend.embeds_for([t for p in chunk for t in (p["text_b"], p["text_a"])]))
                x0 = torch.cat([backend.initial([int(p["seed"])]).expand(2, -1, -1, -1) for p in chunk]).to(dt)
                denoise(backend.pipe, x0, backend.sigmas, emb, backend.guidance_scale, controller=coll)
        finally:
            coll.close()

    t0 = time.time()
    first = StepDirectionCollector(tr, parts, n_steps, head_chunk, row_chunk)
    run(first)
    units, norms = {}, {}
    for name in comps:
        if name not in first.diff:
            raise RuntimeError(f"could not collect outputs of {name}")
        theta = first.diff[name] / len(pairs)
        nrm = theta.norm(dim=1)
        ok = nrm > 1e-12
        units[name] = torch.where(ok[:, None], theta / nrm.clamp_min(1e-12)[:, None], torch.zeros_like(theta))
        norms[name] = nrm
    second = StepDirectionCollector(tr, parts, n_steps, head_chunk, row_chunk, units=units)
    run(second)
    out, dropped = {}, []
    for name in comps:
        ok = norms[name] > 1e-12
        if not bool(ok.any()):
            dropped.append(name)
            continue
        m = second.proj[name]
        mean = m[:, 1] / m[:, 0]
        sigma = torch.where(ok, (m[:, 2] / m[:, 0] - mean ** 2).clamp_min(0).sqrt(), torch.zeros_like(mean))
        out[name] = {"theta": units[name].float().cpu(), "sigma": sigma.float().cpu(), "norm": norms[name].float().cpu()}
    logger.info("[per-step directions] %d pairs, %d components (%d dropped), %d steps, %.0f s", len(pairs), len(out), len(dropped),
                n_steps, time.time() - t0)
    return out, dropped


# ---- per-step deltas and steering -------------------------------------------------------------


def component_delta_steps(transformer, name: str, st: dict, alpha: float, n_steps: int
                          ) -> tuple[tuple[int, str], torch.Tensor]:
    """((block, module), per-step delta [T, D], fp32 CPU) for one component. If st's theta is [d] (direction averaged
    over steps 0-6; sigma is a scalar), the same delta at every step; if [T, d] (per-step direction; sigma is [T]),
    a per-step delta."""
    block, kind, head = parse_component(name)
    theta = st["theta"].float()
    if theta.dim() == 1:
        vec = (float(alpha) * float(st["sigma"]) * theta)[None].expand(n_steps, -1)
    else:
        if theta.shape[0] != n_steps:
            raise ValueError(f"{name}: number of direction steps {theta.shape[0]} does not match {n_steps}")
        vec = float(alpha) * torch.as_tensor(st["sigma"]).float()[:, None] * theta
    if kind == "mlp":
        return (block, "ff"), vec.contiguous()
    if kind not in ("attn.img", "attn.txt", "attn2"):
        raise ValueError(f"component cannot be steered: {name}")
    blk = transformer.transformer_blocks[block]
    attn = blk.attn2 if kind == "attn2" else blk.attn
    w, _ = _out_weight(attn)
    dh = w.shape[1] // attn.heads
    return (block, "attn2" if kind == "attn2" else "attn"), vec @ w[:, head * dh:(head + 1) * dh].cpu().t()


def step_row_deltas(transformer, rows: list[tuple[list[str], float, dict] | None], n_steps: int
                    ) -> dict[tuple[int, str], torch.Tensor]:
    """Per-row (component names, alpha, directions) -> {(block, module): [T, R, D]} (rows without a delta are 0;
    components missing from the directions are skipped)."""
    acc: dict[tuple[int, str], dict[int, torch.Tensor]] = {}
    for r, row in enumerate(rows):
        if row is None:
            continue
        comps, alpha, stats = row
        for name in comps:
            if name not in stats:
                continue
            key, d = component_delta_steps(transformer, name, stats[name], alpha, n_steps)
            slot = acc.setdefault(key, {})
            slot[r] = d if r not in slot else slot[r] + d
    out = {}
    for key, slot in acc.items():
        t = torch.zeros(n_steps, len(rows), next(iter(slot.values())).shape[1])
        for r, d in slot.items():
            t[:, r] = d
        out[key] = t
    return out


class StepSteerer:
    """Forward hooks on attn / attn2 / ff that add the current step's per-row deltas [R, D] to the image-side output on
    the conditional CFG branch (also the `denoise` controller; learns the step via `before_step`; adds nothing outside
    steps; remove with `close()`)."""

    def __init__(self, transformer, deltas: dict[tuple[int, str], torch.Tensor], device=None) -> None:
        self.calls = 0
        self.cur: int | None = None
        self._handles = []
        for (block, mod), d in sorted(deltas.items()):
            m = getattr(transformer.transformer_blocks[block], mod, None)
            if m is None:
                raise ValueError(f"block {block} has no {mod}")
            d = d.to(device) if device is not None else d
            self._handles.append(m.register_forward_hook(partial(self._hook, d, mod == "attn")))

    def before_step(self, step: int | None) -> None:
        self.cur = step

    def _hook(self, delta: torch.Tensor, joint: bool, module, args, output):
        if self.cur is None:
            return None
        img = output[0] if joint else output
        r, n = delta.shape[1], img.shape[0]
        d = delta[self.cur].to(device=img.device, dtype=img.dtype)[:, None, :]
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


# ---- conditions and generation ----------------------------------------------------------------


@dataclass(frozen=True)
class StepCondition:
    sel: str       # SETS
    k: int
    alpha: float
    prompt: str    # PROMPTS
    dir: str       # DIRS

    @property
    def name(self) -> str:
        return f"{self.sel}{self.k}_a{self.alpha:g}_{self.prompt}_{self.dir}"

    @property
    def grid_key(self) -> str:
        return f"{self.sel}{self.k}_{self.dir}"


def step_conditions(sets: list[str], ks: list[int], alphas: list[float], prompts: list[str], dirs: list[str],
                    grids: dict[str, list[float]] | None = None) -> list[StepCondition]:
    """Order: text -> direction -> set -> k -> alpha. If grids (`choose_alphas_by` grids,
    {"<set><k>_<direction>": list of alpha}) is given, alpha comes from it."""
    bad = [s for s in sets if s not in SETS] + [p for p in prompts if p not in PROMPTS] + [d for d in dirs if d not in DIRS]
    if bad or not sets or not ks or not prompts or not dirs or (grids is None and not alphas):
        raise ValueError(f"sets, k, alpha, texts and directions must be non-empty (unknown {bad})")
    out = []
    for p in PROMPTS:
        if p not in prompts:
            continue
        for d in DIRS:
            if d not in dirs:
                continue
            for s in SETS:
                if s not in sets:
                    continue
                for k in sorted(set(ks)):
                    key = f"{s}{k}_{d}"
                    if grids is not None and key not in grids:
                        raise KeyError(f"{key} not in alpha grid: {sorted(grids)}")
                    al = grids[key] if grids is not None else alphas
                    if not al or any(not float(a) > 0 for a in al):
                        raise ValueError(f"alpha must be positive: {al}")
                    out += [StepCondition(s, int(k), float(a), p, d) for a in sorted({float(x) for x in al})]
    return out


@dataclass
class StepItem:
    pair: dict                         # direction-aligned pair meta (text_a = opposite side, text_b = target side, text_n = neutral text or None)
    components: dict[str, list[str]]   # set and k ("<set><k>") -> component names
    stats: dict[str, dict]             # direction type -> directions for this pair's fold
    fold: int
    selection: dict | None = None

    @property
    def pair_id(self) -> str:
        return str(self.pair["pair_id"])


class StepSteerJob:
    """For each pair, generate [a, b, n, condition rows ...] in chunks of row_batch rows from step 0 with the same seed
    and write images to `<run_dir>/images/<pair_id>/<row>.png`. Pairs without a neutral text get no n or neu rows."""

    def __init__(self, backend, conds: list[StepCondition], run_dir: str | Path, row_batch: int = 8,
                 settings: dict | None = None) -> None:
        self.backend = backend
        self.conds = list(conds)
        self.run_dir = Path(run_dir)
        self.row_batch = int(row_batch)
        self.settings = settings or {}

    def rows_for(self, it: StepItem) -> list[tuple[str, str, tuple | None]]:
        """(row name, text, (components, alpha, directions) or None)."""
        p = it.pair
        neu = p.get("text_n")
        rows = [("a", p["text_a"], None), ("b", p["text_b"], None)] + ([("n", neu, None)] if neu else [])
        for c in self.conds:
            if c.prompt == "neu" and not neu:
                continue
            rows.append((c.name, neu if c.prompt == "neu" else p["text_a"],
                         (it.components[f"{c.sel}{c.k}"], c.alpha, it.stats[c.dir])))
        return rows

    @torch.no_grad()
    def generate(self, it: StepItem) -> tuple[list[str], torch.Tensor, int]:
        b = self.backend
        tr = b.transformer
        n_steps = int(b.sigmas.shape[0]) - 1
        rows = self.rows_for(it)
        outs, calls = [], 0
        for i in range(0, len(rows), self.row_batch):
            chunk = rows[i:i + self.row_batch]
            emb = tuple(t.to(tr.dtype) for t in b.embeds_for([t for _, t, _ in chunk]))
            x0 = b.initial([int(it.pair["seed"])]).expand(len(chunk), -1, -1, -1).to(tr.dtype)
            steerer = StepSteerer(tr, step_row_deltas(tr, [r for _, _, r in chunk], n_steps), device=x0.device)
            try:
                outs.append(denoise(b.pipe, x0, b.sigmas, emb, b.guidance_scale, controller=steerer))
            finally:
                steerer.close()
            calls += steerer.calls
        return [n for n, _, _ in rows], torch.cat(outs), calls

    def run(self, it: StepItem) -> tuple[dict, list[dict]]:
        """Generate one pair, save images, and return (meta, rows) (the caller saves them)."""
        from ...activations.x0_decode import decode_latents_to_images

        t0 = time.time()
        names, x_end, calls = self.generate(it)
        images = []
        for i in range(0, x_end.shape[0], DECODE_BATCH):
            images += decode_latents_to_images(self.backend.pipe.vae, x_end[i:i + DECODE_BATCH])
        d = image_dir(self.run_dir / IMAGES, it.pair_id)
        retry_mkdir(d)
        ims = dict(zip(names, images))
        rel = {}
        for n, im in ims.items():
            path = d / f"{n}.png"
            retry_write(lambda im=im, path=path: im.save(path), path)
            rel[n] = str(path.relative_to(self.run_dir))
        arrs = {n: _arr(im) for n, im in ims.items()}
        diffs = {ref: {n: float(np.abs(x - arrs[ref]).mean()) for n, x in arrs.items()} for ref in BASE_ROWS
                 if ref in arrs}
        stats = {n: pixel_stats(im) for n, im in ims.items()}
        p = it.pair
        made = set(names)
        meta = {
            "pair_id": it.pair_id,
            **{key: p.get(key) for key in ("attribute", "tier", "group", "method", "rank", "seed", "text_a", "text_b",
                                            "text_n", "value_a", "value_b", "flipped", "question_id", "question")},
            "fold": it.fold,
            "conditions": [{"name": c.name, "mode": "all", "sel": c.sel, "k": c.k, "alpha": c.alpha, "lam": 1.0,
                            "prompt": c.prompt, "dir": c.dir} for c in self.conds if c.name in made],
            "components": it.components,
            "used": {key: {dr: [x for x in comps if x in st] for dr, st in it.stats.items()}
                     for key, comps in it.components.items()},
            "selection": it.selection, "images": rel, "pixel_diff": diffs.get("a", {}), "pixel_diff_b": diffs.get("b", {}),
            "pixel_diff_n": diffs.get("n", {}), "pixel_stats": stats, "steer_calls": calls,
            "seconds": round(time.time() - t0, 2), "settings": self.settings,
        }
        rows = [{"image": n, "metric": f"pixel_diff_{ref}", "value": v} for ref, dd in diffs.items() for n, v in dd.items()]
        rows += [{"image": n, "metric": key, "value": v} for n in names for key, v in stats[n].items()]
        return meta, rows


# ---- alpha selection and aggregation (CPU) ----------------------------------------------------


def choose_alphas_by(checks: pd.DataFrame, metas: dict[str, dict], max_broken: float = 0.3) -> dict:
    """alpha sweep: per set x k x direction type (texts pooled), scan alpha in increasing order and take alpha_hi as the
    last alpha before the broken rate first exceeds max_broken (or the smallest alpha if it already exceeds); the
    main-run alphas are [alpha_hi/4, alpha_hi/2, alpha_hi] (same rule as `component.choose_alphas`)."""
    cond = {(pid, c["name"]): c for pid, m in metas.items() for c in m["conditions"]}
    rates: dict[str, dict[float, list[bool]]] = {}
    for pid, img, broken in zip(checks["pair_id"], checks["image"], checks["broken"]):
        c = cond.get((pid, img))
        if c is not None:
            key = f"{c['sel']}{int(c['k'])}_{c['dir']}"
            rates.setdefault(key, {}).setdefault(float(c["alpha"]), []).append(bool(broken))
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
            "rule": f"per set x k x direction type (texts pooled), scan alpha in increasing order; alpha_hi = last alpha "
                    f"before the broken rate first exceeds {max_broken:.0%} (the smallest alpha if it already exceeds) "
                    "-> alpha_hi/4, alpha_hi/2, alpha_hi"}


def steps_frame(metas: dict[str, dict], vlms: dict[str, dict], checks: pd.DataFrame | None) -> pd.DataFrame:
    """Long format of pair x condition. s_ref is s of the non-steered row with the same text (a for opp, n for neu).
    Success = s > 0 and not broken."""
    from ...minimal_pairs.success import score_of

    broken = set()
    if checks is not None and not checks.empty:
        broken = {(p, i) for p, i, b in zip(checks["pair_id"], checks["image"], checks["broken"]) if b}
    rows = []
    for pid, m in metas.items():
        va, vb = str(m["value_a"]), str(m["value_b"])
        sc = (vlms.get(pid) or {}).get("scores")
        base = {n: score_of(sc, n, va, vb) for n in BASE_ROWS}
        if base["a"] is None or base["b"] is None:
            continue
        for c in m["conditions"]:
            s = score_of(sc, c["name"], va, vb)
            ref = base["n"] if c["prompt"] == "neu" else base["a"]
            if s is None or ref is None:
                continue
            is_broken = (pid, c["name"]) in broken
            rows.append({"pair_id": pid, "attribute": m["attribute"], "condition": c["name"], "sel": c["sel"],
                         "k": int(c["k"]), "alpha": float(c["alpha"]), "prompt": c["prompt"], "dir": c["dir"],
                         "fold": m.get("fold"), "s": s, "s_ref": ref, "s_a": base["a"], "s_b": base["b"],
                         "s_n": base["n"], "broken": is_broken, "success": bool(s > 0 and not is_broken),
                         "ref_positive": bool(ref > 0), "pixel_diff_ref": (m.get("pixel_diff_n") if c["prompt"] == "neu"
                                                                           else m.get("pixel_diff", {})).get(c["name"])})
    return pd.DataFrame(rows, columns=["pair_id", "attribute", "condition", "sel", "k", "alpha", "prompt", "dir", "fold",
                                       "s", "s_ref", "s_a", "s_b", "s_n", "broken", "success", "ref_positive",
                                       "pixel_diff_ref"])


VARIANT = ["prompt", "dir"]


def steps_alpha_rows(frame: pd.DataFrame) -> pd.DataFrame:
    """Per attribute x text x direction x set x k x alpha: success rate, broken, fraction with s > 0 for the non-steered
    same text, and mean shift of s."""
    g = frame.assign(shift=frame["s"] - frame["s_ref"]).groupby(["attribute", *VARIANT, "sel", "k", "alpha"], sort=False)
    out = g.agg(n=("success", "size"), success=("success", "sum"), broken=("broken", "sum"),
                ref_rate=("ref_positive", "mean"), shift=("shift", "mean"),
                pixel_diff_ref=("pixel_diff_ref", "mean")).reset_index()
    out["rate"] = out["success"] / out["n"]
    out["broken_rate"] = out["broken"] / out["n"]
    return out


def steps_best_rows(table: pd.DataFrame) -> pd.DataFrame:
    """Per attribute x text x direction x set x k, the alpha row with the highest success rate (ties: smaller alpha)."""
    keys = ["attribute", *VARIANT, "sel", "k"]
    t = table.sort_values([*keys, "rate", "alpha"], ascending=[True] * len(keys) + [False, True])
    return t.groupby(keys, sort=False).head(1).reset_index(drop=True)


def attr_bootstrap(diffs: dict[str, float], n_boot: int = 5000, seed: int = 0) -> dict:
    """Mean of per-attribute differences and a 95% bootstrap interval with attributes as the unit."""
    vals = np.asarray([v for v in diffs.values() if v is not None and np.isfinite(v)], dtype=float)
    if not len(vals):
        return {"mean": float("nan"), "lo": float("nan"), "hi": float("nan"), "n": 0}
    rng = np.random.default_rng(seed)
    bs = vals[rng.integers(0, len(vals), (n_boot, len(vals)))].mean(1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return {"mean": float(vals.mean()), "lo": float(lo), "hi": float(hi), "n": int(len(vals))}


def variant_summary(best: pd.DataFrame, k: int, n_boot: int = 5000, seed: int = 0) -> list[dict]:
    """Per text x direction: attribute mean and 95% interval of ao_top - rand and ao_top - other_top (best alpha per
    set), and the mean ao_top success rate."""
    out = []
    for (p, d), sub in best[best["k"] == k].groupby(VARIANT, sort=False):
        rate = {(r.attribute, r.sel): float(r.rate) for r in sub.itertuples()}
        attrs = sorted({a for a, _ in rate})
        row = {"prompt": p, "dir": d, "attrs": len(attrs),
               "ao_top": float(np.mean([rate[(a, "ao_top")] for a in attrs if (a, "ao_top") in rate]))}
        for other in ("rand", "other_top"):
            diffs = {a: rate[(a, "ao_top")] - rate[(a, other)] for a in attrs
                     if (a, "ao_top") in rate and (a, other) in rate}
            row[f"minus_{other}"] = attr_bootstrap(diffs, n_boot, seed)
        out.append(row)
    return out


def variant_contrasts(best: pd.DataFrame, k: int, sel: str = "ao_top", n_boot: int = 5000, seed: int = 0) -> list[dict]:
    """For the same attribute, differences of set sel's success rate (best alpha) between texts (neu - opp, per
    direction) and between direction types (step - avg, per text)."""
    sub = best[(best["k"] == k) & (best["sel"] == sel)]
    rate = {(r.attribute, r.prompt, r.dir): float(r.rate) for r in sub.itertuples()}
    attrs = sorted({a for a, _, _ in rate})
    out = []
    for d in DIRS:
        diffs = {a: rate[(a, "neu", d)] - rate[(a, "opp", d)] for a in attrs
                 if (a, "neu", d) in rate and (a, "opp", d) in rate}
        out.append({"contrast": f"neu - opp ({d})", **attr_bootstrap(diffs, n_boot, seed)})
    for p in PROMPTS:
        diffs = {a: rate[(a, p, "step")] - rate[(a, p, "avg")] for a in attrs
                 if (a, p, "step") in rate and (a, p, "avg") in rate}
        out.append({"contrast": f"step - avg ({p})", **attr_bootstrap(diffs, n_boot, seed)})
    return out


# ---- API VLM judge (same format as 104 for LoRA steering) ---------------------------------------


JUDGE_SYSTEM = """You annotate ONE generated image. Answer strictly from what is visible.
Return JSON with:
- "target": the answer to the user's question, exactly one of the options it lists.
- "subject": the kind of the main subject.
- "style": the rendering style of the whole image.
- "setting": whether the scene is indoor or outdoor.
- "shot": the camera framing of the main subject."""


def judge_values(attr_id: str, value_a: str, value_b: str) -> list[str]:
    """Options for "target" (in the order of the attribute value table; for attributes not in the table, the two values of the pair)."""
    from ...minimal_pairs.attributes import attribute

    names = list(attribute(attr_id).value_names)
    return list(dict.fromkeys([*names, value_a, value_b])) if names else [value_a, value_b]


def choice_judge_request(image_path: str | Path, attr_id: str, value_a: str, value_b: str) -> dict:
    """Ask in one call the attribute's multiple-choice question (`swap_question`, as for the local VLM) and the
    classification of the four unchanged attributes (104's `OFF_TARGET`)."""
    from ...minimal_pairs.swap import swap_question
    from .judge import OFF_TARGET

    values = judge_values(attr_id, value_a, value_b)
    lines = "\n".join(f"- {k}: one of {', '.join(v)}" for k, v in OFF_TARGET.items())
    schema = {"type": "object",
              "properties": {"target": {"type": "string", "enum": values},
                             **{k: {"type": "string", "enum": v} for k, v in OFF_TARGET.items()}},
              "required": ["target", *OFF_TARGET]}
    user = f"Question for \"target\": {swap_question(attr_id, value_a, value_b)}\n\nAlso classify:\n{lines}"
    return {"messages": [{"role": "system", "content": JUDGE_SYSTEM}, {"role": "user", "content": user}],
            "images": [str(image_path)], "schema": schema}


def ab_judge_request(image_path: str | Path, attr_id: str, value_a: str, value_b: str, key: str = "") -> dict:
    """Two-way question between v_a and v_b. Same format as `choice_judge_request` (104's system prompt and
    four-attribute classification) with the options narrowed to two. The option order is determined by key (e.g. pair
    and image) to avoid position bias."""
    import zlib

    from ...minimal_pairs.attributes import attribute, question_text
    from .judge import OFF_TARGET

    opts = [value_a, value_b] if zlib.crc32(key.encode("utf-8")) % 2 == 0 else [value_b, value_a]
    q = f"{question_text(attribute(attr_id))} Answer with exactly one of: {opts[0]}; {opts[1]}."
    lines = "\n".join(f"- {k}: one of {', '.join(v)}" for k, v in OFF_TARGET.items())
    schema = {"type": "object",
              "properties": {"target": {"type": "string", "enum": opts},
                             **{k: {"type": "string", "enum": v} for k, v in OFF_TARGET.items()}},
              "required": ["target", *OFF_TARGET]}
    user = f"Question for \"target\": {q}\n\nAlso classify:\n{lines}"
    return {"messages": [{"role": "system", "content": JUDGE_SYSTEM}, {"role": "user", "content": user}],
            "images": [str(image_path)], "schema": schema}


def parse_choice_judge(resp, values: list[str]) -> dict | None:
    """Response -> {target, subject, style, setting, shot} (None if target is not an option; each of the four attributes
    is None if it does not match)."""
    from ...t3.label import coerce_parsed
    from .judge import OFF_TARGET

    resp = coerce_parsed(resp)
    if resp is None or not isinstance(resp.parsed, dict):
        return None
    p = resp.parsed
    t = str(p.get("target", "")).strip().lower()
    target = next((v for v in values if v.lower() == t), None)
    if target is None:
        return None
    out = {"target": target}
    for k, vals in OFF_TARGET.items():
        v = str(p.get(k, "")).strip().lower()
        out[k] = next((x for x in vals if x.lower() == v), None)
    return out


def judge_frame(metas: dict[str, dict], labels: dict[tuple[str, str], dict], checks: pd.DataFrame | None
                ) -> pd.DataFrame:
    """Long format of API judgments per pair x condition. hit = answered the target value (value_b). ref = the
    non-steered row with the same text (a for opp, n for neu). Success = hit and not broken. Emergence = hit on pairs
    whose ref is not the target value. Spillover = fraction of the four unchanged attributes that changed from ref."""
    from .judge import changed_fraction

    broken = set()
    if checks is not None and not checks.empty:
        broken = {(p, i) for p, i, b in zip(checks["pair_id"], checks["image"], checks["broken"]) if b}
    rows = []
    for pid, m in metas.items():
        target = str(m["value_b"])
        for c in m["conditions"]:
            lab = labels.get((pid, c["name"]))
            ref = labels.get((pid, "n" if c["prompt"] == "neu" else "a"))
            if lab is None or ref is None:
                continue
            hit = lab["target"] == target
            is_broken = (pid, c["name"]) in broken
            rows.append({"pair_id": pid, "attribute": m["attribute"], "condition": c["name"], "sel": c["sel"],
                         "k": int(c["k"]), "alpha": float(c["alpha"]), "prompt": c["prompt"], "dir": c["dir"],
                         "answer": lab["target"], "hit": hit, "ref_hit": ref["target"] == target, "broken": is_broken,
                         "success": bool(hit and not is_broken), "changed": changed_fraction(lab, ref)})
    return pd.DataFrame(rows, columns=["pair_id", "attribute", "condition", "sel", "k", "alpha", "prompt", "dir",
                                       "answer", "hit", "ref_hit", "broken", "success", "changed"])


def judge_alpha_rows(frame: pd.DataFrame) -> pd.DataFrame:
    """Per attribute x text x direction x set x k x alpha: API success rate, emergence rate, spillover and broken
    (format accepted by `steps_best_rows`; rate = success rate)."""
    f = frame.assign(emerge=frame["hit"].astype(float).where(~frame["ref_hit"].astype(bool)),
                     changed=frame["changed"].astype(float))
    g = f.groupby(["attribute", *VARIANT, "sel", "k", "alpha"], sort=False)
    out = g.agg(n=("success", "size"), success=("success", "sum"), broken=("broken", "sum"),
                ref_rate=("ref_hit", "mean"), emerge=("emerge", "mean"), n_emerge=("emerge", "count"),
                changed=("changed", "mean")).reset_index()
    out["rate"] = out["success"] / out["n"]
    out["broken_rate"] = out["broken"] / out["n"]
    return out


__all__ = ["BASE_ROWS", "DIRS", "JUDGE_SYSTEM", "PROMPTS", "StepCondition", "StepDirectionCollector", "StepItem",
           "StepSteerJob", "StepSteerer", "attr_bootstrap", "choice_judge_request", "choose_alphas_by",
           "component_delta_steps", "judge_alpha_rows", "judge_frame", "judge_values", "neutral_text",
           "pair_neutral", "parse_choice_judge", "phrase_neutral", "step_conditions", "step_direction_stats", "step_row_deltas", "steps_alpha_rows",
           "steps_best_rows", "steps_frame", "variant_contrasts", "variant_summary"]
