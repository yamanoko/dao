"""Component swap: replace the image-side writes of the components with the largest AtP-IG attribution by those from
the counterpart prompt p_b's generation, and render the final image.

Each pair becomes rows [b (p_b unchanged; swap source), a (p_a unchanged), swapped rows ...], generated from step 0 in
one batch with the same seed. For a swapped row r, source row s and the selected component set S in block l:

    attention: h_mid[r] += Σ_{c∈S} (w_c[s] − w_c[r])      w_c = gate ⊙ W_O^(h) z_h^path (fp32 decomposition; same
                                                           components as the 98 maps)
    MLP      : mlp_write[r] <- mlp_write[s]

With a per-row ratio λ (default 1), the attention delta is scaled by λ and the MLP write becomes
mlp[r] + λ (mlp[s] − mlp[r]) (interpolating between the row's own write and the source's).
w is computed from each row's current state (swaps in earlier blocks propagate to later blocks' inputs as usual). The
text stream is never swapped. With a CFG batch [uncond; cond], both halves take the counterpart's write from the same
half (cfg_both). Modes: single (only the AO step) and all (every step). Components: the top k of the map from the other
pairs of the same attribute (97 own, leave-one-out) (top), and the same number of random components (rand).

Replacement value (repl): b (p_b's write), ab (mean of the a and b writes), data (dataset mean). For ab, s is the two
rows {a, b}: w_c[s] above becomes (w_c[a] + w_c[b]) / 2 and the MLP write is the mean of the two rows. For data, the
mean z̄ and mean ff from reference generations (`data_mean.DataMeanStore`) at the same step, CFG half and position are
used, multiplied by the row's own gate:

    attention: h_mid[r] += Σ_{c∈S} gate[r] ⊙ W_O^(c) (z̄_c − z_c[r])
    MLP      : mlp_write[r] <- gate_mlp[r] ⊙ mean(ff)
"""
from __future__ import annotations

import logging
import re
import time
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from ..block_roles.components import _check_block, _norm1, _norm1_context, _out_weight, attention_parts
from ..block_roles.io import done_ids, save_prompt
from ..io_retry import retry_mkdir, retry_write
from .attributes import attribute, question_text
from .attribution import image_dir
from .final_check import FINAL_VQA_SYSTEM, choice_question, pixel_stats

logger = logging.getLogger(__name__)

PER_PAIR = "per_pair"
VLM = "vlm"
IMAGES = "images"
#: rows that are not swapped (b = swap source, a = baseline)
BASE_ROWS = ("b", "a")
#: spec = attribute-specific, randm = random with the same kind mix as top, speco = spec of an attribute from another
#: group (excluding own spec), randms = random with the same kind mix as spec (from candidates not in top or spec)
SELECTIONS = ("top", "spec", "rand", "randm", "speco", "randms")
#: replacement values: b = p_b's write, ab = mean of the a and b writes, data = dataset mean
REPLS = ("b", "ab", "data")
DECODE_BATCH = 8

_NAME = re.compile(r"^b(\d+)\.(?:attn\.h(\d+)\.(txt|img)|attn2\.h(\d+)|(attn_bias|attn2_bias|attn_resid|mlp))$")


# ---- components and conditions -----------------------------------------------------------------------------


def parse_component(name: str) -> tuple[int, str, int | None]:
    """Component name (98 `component_names`) -> (block, kind, head).

    kind is one of attn.txt / attn.img / attn2 / attn_bias / attn2_bias / attn_resid / mlp."""
    m = _NAME.match(name)
    if not m:
        raise ValueError(f"not a component name: {name!r}")
    block = int(m.group(1))
    if m.group(2) is not None:
        return block, f"attn.{m.group(3)}", int(m.group(2))
    if m.group(4) is not None:
        return block, "attn2", int(m.group(4))
    return block, m.group(5), None


def swap_candidates(names: list[str]) -> np.ndarray:
    """Indices of swap candidates. Excludes attn_resid (decomposition residual) and attn2_bias in blocks without attn2
    (always 0)."""
    parsed = [parse_component(n) for n in names]
    dual = {b for b, kind, _ in parsed if kind == "attn2"}
    return np.asarray([i for i, (b, kind, _) in enumerate(parsed)
                       if kind != "attn_resid" and not (kind == "attn2_bias" and b not in dual)], dtype=int)


@dataclass(frozen=True)
class SwapCondition:
    mode: str      # single = AO step only / all = every step
    sel: str       # SELECTIONS
    k: int
    repl: str = "b"   # replacement value (REPLS)
    lam: float = 1.0  # interpolation ratio (1 = full swap)

    @property
    def name(self) -> str:
        base = f"{self.mode}_{self.sel}{self.k}"
        base = base if self.repl == "b" else f"{base}_{self.repl}"
        return base if self.lam == 1.0 else f"{base}_l{self.lam:g}"


def conditions(modes: list[str], ks: list[int], random: bool = True, specific: bool = False, matched: bool = False,
               repls: list[str] | tuple[str, ...] = ("b",), data_sels: list[str] | tuple[str, ...] = (),
               lams: list[float] | tuple[float, ...] = (1.0,), selections: list[str] | None = None
               ) -> list[SwapCondition]:
    """Conditions ordered by repl -> mode -> selection -> k -> λ. repls (b / ab) apply to top and the flag-enabled
    selections; data applies to data_sels.

    If selections is given, it replaces top and the flags as the selections for repls (in SELECTIONS order)."""
    if selections is None:
        used = {"top": True, "spec": specific, "rand": random, "randm": matched, "speco": False, "randms": False}
        sels = [s for s in SELECTIONS if used[s]]
    else:
        sels = [s for s in SELECTIONS if s in selections]
    bad = [r for r in repls if r not in REPLS or r == "data"] + [x for x in data_sels if x not in SELECTIONS]
    bad += [x for x in selections or () if x not in SELECTIONS]
    if bad or not repls or not sels:
        raise ValueError(f"unknown replacement value or selection {bad} (repls and selections must be non-empty): {REPLS} / {SELECTIONS}")
    if not lams or any(not float(x) > 0 for x in lams):
        raise ValueError(f"λ must be a list of numbers > 0: {lams}")
    ls = sorted({float(x) for x in lams})
    out = [SwapCondition(m, s, int(k), r, lam) for r in repls for m in modes for s in sels for k in sorted(ks)
           for lam in ls]
    return out + [SwapCondition(m, s, int(k), "data", lam) for m in modes for s in SELECTIONS if s in data_sels
                  for k in sorted(ks) for lam in ls]


def matched_random(top: list[int], kinds: list[str], cand_kinds: dict[int, str], rng: np.random.Generator
                   ) -> list[int]:
    """For each i, a random candidate not in top with the same kind as top[i] (candidate indices).

    The first k entries have the same kind mix as the first k of top. When a kind runs out, pick from the rest."""
    used = set(top)
    pool: dict[str, list[int]] = {}
    for i in rng.permutation(sorted(cand_kinds)):
        if int(i) not in used:
            pool.setdefault(cand_kinds[int(i)], []).append(int(i))
    rest = [i for kind in sorted(pool) for i in pool[kind]]
    taken: set[int] = set()
    out = []
    for kind in kinds:
        bucket = pool.get(kind, [])
        while bucket and bucket[0] in taken:
            bucket.pop(0)
        if bucket:
            pick = bucket.pop(0)
        else:
            pick = next(i for i in rest if i not in taken)
            logger.debug("no candidates left of kind %s; picking from other kinds", kind)
        taken.add(pick)
        out.append(pick)
    return out


def select_components(vectors: dict[str, np.ndarray], names: list[str], attr_of: dict[str, str], pids: list[str],
                      max_k: int, seed: int, random: bool = True, specific: bool = False,
                      matched: bool = False, other: bool = False, group_of: dict[str, str] | None = None,
                      matched_spec: bool = False, exclude_kinds: tuple[str, ...] = ()) -> dict[str, dict]:
    """Per-pair component lists of length max_k (the first k are the k-selection, so selections are nested in k).

    top: descending mean AtP-IG/ΔM over the other pairs of the same attribute (pairs in vectors). rand: order fixed by
    seed and the pair id (crc32). spec: descending top map minus the all-attribute mean map (equal-weight mean of
    per-attribute means, using the leave-one-out map for the own attribute). randm: for each i, a component of the same
    kind (`parse_component`) as top[i] from candidates outside top's max_k (seed, pair id, 1). speco (other): pick one
    attribute Y from another group (group_of) (seed, pair id, 2) and order by Y's map minus the all-attribute mean,
    excluding the own spec's max_k (Y is stored as speco_attr). randms (matched_spec): for each i, a component of the
    same kind as spec[i] from candidates outside top's and spec's max_k (seed, pair id, 3).
    Pairs with no other pair of the same attribute are skipped. Kinds in exclude_kinds (e.g. mlp) are removed from the
    candidates (map means still use all components)."""
    cand = swap_candidates(names)
    if exclude_kinds:
        cand = np.asarray([i for i in cand if parse_component(names[i])[1] not in exclude_kinds], dtype=int)
    cand_kinds = {int(i): parse_component(names[i])[1] for i in cand}
    by_attr: dict[str, list[str]] = {}
    for pid in vectors:
        by_attr.setdefault(attr_of[pid], []).append(pid)
    attr_mean = {a: np.mean([vectors[q] for q in qs], axis=0) for a, qs in by_attr.items()}
    out: dict[str, dict] = {}
    for pid in pids:
        others = [q for q in by_attr.get(attr_of[pid], []) if q != pid]
        if not others:
            logger.warning("[%s] no other pair of the same attribute; cannot select components", pid)
            continue
        own_map = np.mean([vectors[q] for q in others], axis=0)
        vals = own_map[cand]
        order_top = np.argsort(-vals, kind="stable")[:max_k]
        res = {"top": [names[cand[i]] for i in order_top], "top_values": [float(vals[i]) for i in order_top],
               "loo_pairs": len(others)}
        if specific or other or matched_spec:
            common = np.mean([own_map if a == attr_of[pid] else m for a, m in attr_mean.items()], axis=0)
            spec = (own_map - common)[cand]
            order = np.argsort(-spec, kind="stable")[:max_k]
            res["spec"] = [names[cand[i]] for i in order]
            res["spec_values"] = [float(spec[i]) for i in order]
        if other:
            groups = group_of or {}
            mine = groups.get(attr_of[pid])
            pool = sorted(a for a in attr_mean if a != attr_of[pid] and groups.get(a) != mine)
            if not pool:
                raise ValueError(f"[{pid}] no attribute from another group; cannot select speco")
            y = pool[int(np.random.default_rng([int(seed), zlib.crc32(pid.encode("utf-8")), 2]).integers(len(pool)))]
            vals_y = (attr_mean[y] - common)[cand]
            mine_set = set(order.tolist())
            order_y = [i for i in np.argsort(-vals_y, kind="stable") if int(i) not in mine_set][:max_k]
            res["speco"] = [names[cand[i]] for i in order_y]
            res["speco_values"] = [float(vals_y[i]) for i in order_y]
            res["speco_attr"] = y
        if random:
            perm = np.random.default_rng([int(seed), zlib.crc32(pid.encode("utf-8"))]).permutation(len(cand))[:max_k]
            res["rand"] = [names[cand[i]] for i in perm]
        if matched:
            top = [int(cand[i]) for i in order_top]
            rng = np.random.default_rng([int(seed), zlib.crc32(pid.encode("utf-8")), 1])
            res["randm"] = [names[i] for i in matched_random(top, [cand_kinds[i] for i in top], cand_kinds, rng)]
        if matched_spec:
            sp = [int(cand[i]) for i in order]
            used = sp + [int(cand[i]) for i in order_top]
            rng = np.random.default_rng([int(seed), zlib.crc32(pid.encode("utf-8")), 3])
            pool_kinds = {i: kind for i, kind in cand_kinds.items() if i not in set(used)}
            res["randms"] = [names[i] for i in matched_random([], [cand_kinds[i] for i in sp], pool_kinds, rng)]
        out[pid] = res
    return out


# ---- per-block swap specs ---------------------------------------------------------------


@dataclass
class BlockSpec:
    """Rows to swap in one block (indices within one CFG half), each row's source (one row, or several rows to average;
    data rows use the dataset mean, so their source is the row itself), and the component selection."""
    rows: list[int]
    srcs: list[tuple[int, ...]]
    modes: list[str]
    txt: torch.Tensor          # [R, H] bool (attn head x txt path)
    img: torch.Tensor          # [R, H] bool
    attn2: torch.Tensor        # [R, H] bool
    attn_bias: torch.Tensor    # [R] bool
    attn2_bias: torch.Tensor   # [R] bool
    mlp: torch.Tensor          # [R] bool
    data: list[bool] | None = None   # whether each row is replaced by the dataset mean (None = none)
    lams: list[float] | None = None  # per-row interpolation ratio (None = all 1)

    def is_data(self, j: int) -> bool:
        return bool(self.data and self.data[j])

    def lam(self, j: int) -> float:
        return 1.0 if self.lams is None else float(self.lams[j])


def build_specs(entries: list[tuple], heads: int) -> dict[int, BlockSpec]:
    """entries (row, source row (tuple of rows to average, or None for the dataset mean), mode, component names[, λ])
    -> BlockSpec for each block that has components. λ defaults to 1 (full swap)."""
    acc: dict[int, list] = {}
    for entry in entries:
        row, src, mode, comps = entry[:4]
        lam = float(entry[4]) if len(entry) > 4 else 1.0
        if not lam > 0:
            raise ValueError(f"λ of row {row} must be > 0: {lam}")
        is_data = src is None
        src = (int(row),) if is_data else (int(src),) if isinstance(src, (int, np.integer)) else tuple(int(x) for x in src)
        if not src:
            raise ValueError(f"empty swap source for row {row}")
        per: dict[int, dict] = {}
        for name in comps:
            block, kind, head = parse_component(name)
            if kind == "attn_resid":
                raise ValueError(f"attn_resid is not a component and cannot be swapped: {name}")
            if head is not None and not (0 <= head < heads):
                raise ValueError(f"head {head} outside 0..{heads - 1}: {name}")
            m = per.setdefault(block, {"txt": set(), "img": set(), "attn2": set(), "flags": set()})
            if kind in ("attn.txt", "attn.img"):
                m[kind.split(".")[1]].add(head)
            elif kind == "attn2":
                m["attn2"].add(head)
            else:
                m["flags"].add(kind)
        for block, m in per.items():
            acc.setdefault(block, []).append((row, src, mode, m, is_data, lam))
    specs: dict[int, BlockSpec] = {}
    for block, items in sorted(acc.items()):
        r = len(items)
        masks = {k: torch.zeros(r, heads, dtype=torch.bool) for k in ("txt", "img", "attn2")}
        flags = {k: torch.zeros(r, dtype=torch.bool) for k in ("attn_bias", "attn2_bias", "mlp")}
        for i, (_row, _src, _mode, m, _d, _lam) in enumerate(items):
            for k in masks:
                if m[k]:
                    masks[k][i, sorted(m[k])] = True
            for k in m["flags"]:
                flags[k][i] = True
        data = [x[4] for x in items]
        lams = [x[5] for x in items]
        specs[block] = BlockSpec(rows=[x[0] for x in items], srcs=[x[1] for x in items], modes=[x[2] for x in items],
                                 **masks, **flags, data=data if any(data) else None,
                                 lams=None if all(x == 1.0 for x in lams) else lams)
    return specs


def _project_heads(z: torch.Tensor, attn, head_idx: torch.Tensor) -> torch.Tensor:
    """Project z [B, H', N, d] of the selected heads through the matching out-proj columns (no bias, fp32) -> [B, N, D]."""
    w, _ = _out_weight(attn)
    d = z.shape[-1]
    w_sel = w.view(w.shape[0], attn.heads, d)[:, head_idx].reshape(w.shape[0], -1)
    b, hh, n, _ = z.shape
    return z.transpose(1, 2).reshape(b, n, hh * d) @ w_sel.t()


def write_delta(attn, x: torch.Tensor, ctx: torch.Tensor | None, gate: torch.Tensor, rows: torch.Tensor,
                srcs: torch.Tensor, m_txt: torch.Tensor | None, m_img: torch.Tensor, m_bias: torch.Tensor
                ) -> torch.Tensor | None:
    """Σ_{selected c} (mean_j w_c[srcs[i, j]] − w_c[rows[i]]) ([R, N, D], fp32), or None if nothing is selected.

    srcs is [R] (one row) or [R, J] (mean of J rows). x / ctx are the attention inputs (after norm; ctx None means
    attn2). m_txt / m_img are [R, H] head selections (attn2: m_txt = None, z is the image path only); m_bias is [R].
    Source and own writes are computed in the same matmul (rows = srcs gives exactly 0)."""
    sel = m_img if m_txt is None else (m_img | m_txt)
    head_idx = sel.any(0).nonzero().flatten()
    has_bias = bool(m_bias.any())
    if head_idx.numel() == 0 and not has_bias:
        return None
    dev = x.device
    rows, srcs = rows.to(dev), srcs.to(dev)
    if srcs.dim() == 1:
        srcs = srcs[:, None]
    nj = srcs.shape[1]
    g = gate.float()
    g_r = g[rows]
    g_s = g[srcs]                                               # [R, J, D]
    r = rows.shape[0]
    out = torch.zeros(r, x.shape[1], g.shape[-1], device=dev)
    if head_idx.numel():
        flat = srcs.t().reshape(-1)                             # R rows per j-th source
        uniq, inv = torch.unique(torch.cat([rows, flat]), return_inverse=True)
        z_img, z_txt = attention_parts(attn, x[uniq], None if ctx is None else ctx[uniq], head_idx=head_idx.to(dev))
        mi = m_img[:, head_idx].to(dev).float()[..., None, None]
        z = z_img[inv] * torch.cat([mi] * (1 + nj))
        if m_txt is not None:
            mt = m_txt[:, head_idx].to(dev).float()[..., None, None]
            z = z + z_txt[inv] * torch.cat([mt] * (1 + nj))
        del z_img, z_txt
        y = _project_heads(z, attn, head_idx.to(dev))          # [(1+J)R, N, D]: first R rows are own, then sources
        if nj == 1:
            out = g_s[:, 0, None] * y[r:] - g_r[:, None] * y[:r]
        else:
            ys = sum(g_s[:, j, None] * y[r * (1 + j):r * (2 + j)] for j in range(nj)) / nj
            out = ys - g_r[:, None] * y[:r]
    if has_bias:
        _, bias = _out_weight(attn)
        if bias is not None:
            out = out + (m_bias.to(dev).float()[:, None] * (g_s.mean(1) - g_r) * bias)[:, None, :]
    return out


def data_write_delta(attn, x: torch.Tensor, ctx: torch.Tensor | None, gate: torch.Tensor, rows: torch.Tensor,
                     sides: torch.Tensor, m_txt: torch.Tensor | None, m_img: torch.Tensor, means: dict,
                     img_key: str = "img") -> torch.Tensor | None:
    """Σ_{selected head paths c} gate[r] ⊙ W_O^(c) (z̄_c − z_c[r]) ([R, N, D], fp32), or None if nothing is selected.

    means is the block entry from `DataMeanStore.fetch` (heads [2, K, N, d], index {(path, head): k}); sides is each
    row's CFG half (0 = uncond, 1 = cond). Path names are img / txt for attn and img_key = "attn2" for attn2. The bias
    depends only on the gate, so it is not replaced."""
    sel = m_img if m_txt is None else (m_img | m_txt)
    head_idx = sel.any(0).nonzero().flatten()
    if head_idx.numel() == 0:
        return None
    dev = x.device
    rows, sides = rows.to(dev), sides.to(dev)
    zbar, index = means["heads"], means["index"]
    if zbar is None:
        raise KeyError("dataset mean has no heads for this block (outside the collected components)")
    hl = head_idx.tolist()

    def kidx(mask: torch.Tensor, key: str) -> torch.Tensor:
        out = torch.full(mask[:, head_idx].shape, -1, dtype=torch.long)
        for i, j in zip(*mask[:, head_idx].nonzero(as_tuple=True)):
            k = index.get((key, hl[int(j)]))
            if k is None:
                raise KeyError(f"dataset mean has no ({key}, h{hl[int(j)]:02d}) (outside the collected components)")
            out[i, j] = k
        return out.to(dev)

    def gather(k: torch.Tensor) -> torch.Tensor:
        z = zbar[sides[:, None], k.clamp(min=0)].float()                       # [R, H', N, d]
        return z * (k >= 0).float()[..., None, None]

    z_img, z_txt = attention_parts(attn, x[rows], None if ctx is None else ctx[rows], head_idx=head_idx.to(dev))
    mi = m_img[:, head_idx].to(dev).float()[..., None, None]
    diff = mi * (gather(kidx(m_img, img_key)) - z_img)
    if m_txt is not None:
        mt = m_txt[:, head_idx].to(dev).float()[..., None, None]
        diff = diff + mt * (gather(kidx(m_txt, "txt")) - z_txt)
    del z_img, z_txt
    y = _project_heads(diff, attn, head_idx.to(dev))
    return gate.float()[rows][:, None] * y


def _src_tensor(srcs: list[tuple[int, ...]]) -> torch.Tensor:
    """List of source tuples -> [R, J] (J = longest tuple). Single-row tuples are repeated J times (the mean of one
    row is that row). Lengths other than 1 and J are rejected."""
    nj = max(len(t) for t in srcs)
    bad = [t for t in srcs if len(t) not in (1, nj)]
    if bad:
        raise ValueError(f"inconsistent number of source rows: {sorted({len(t) for t in srcs})}")
    return torch.as_tensor([list(t) if len(t) == nj else list(t) * nj for t in srcs])


class SwapBlock(nn.Module):
    """Wrapper that replaces `transformer_blocks[layer]`; `close()` restores the original block.

    Only rows whose mode is in `active_modes` are swapped (`SwapController` switches it per step). With no rows to swap
    the original block is called directly. While `capturing`, the last n_rows of the image-side output (the cond half
    under CFG) are saved.
    """

    def __init__(self, transformer, layer: int, spec: BlockSpec | None, n_rows: int, cfg_both: bool = True,
                 attn_chunk: int = 8, capture: bool = False) -> None:
        super().__init__()
        n = len(transformer.transformer_blocks)
        if not (0 <= layer < n):
            raise ValueError(f"block index out of range: {layer} (0..{n - 1})")
        self.transformer = [transformer]   # not registered as a submodule (avoids a reference cycle)
        self.layer = int(layer)
        self.inner = transformer.transformer_blocks[layer]
        _check_block(self.inner)
        self.spec = spec
        self.n_rows = int(n_rows)
        self.cfg_both = cfg_both
        self.attn_chunk = int(attn_chunk)
        self.capture = capture
        self.active_modes: frozenset[str] = frozenset()
        self.capturing = False
        self.captured: torch.Tensor | None = None
        self.calls = 0
        self.means: dict | None = None     # dataset mean (blocks with data rows; set per step by SwapController)
        if spec is not None and spec.attn2.any() and not self.inner.use_dual_attention:
            raise ValueError(f"block {layer} has no attn2")
        transformer.transformer_blocks[layer] = self

    @property
    def context_pre_only(self) -> bool:
        return self.inner.context_pre_only

    @property
    def has_data(self) -> bool:
        return self.spec is not None and bool(self.spec.data)

    def _entries(self, n: int) -> tuple[list[int], list[int], list[tuple[int, ...]], list[int]] | None:
        sp = self.spec
        if sp is None or not self.active_modes:
            return None
        idx = [j for j, m in enumerate(sp.modes) if m in self.active_modes]
        if not idx:
            return None
        b = self.n_rows
        if n == b:
            offsets = [0]
        elif n == 2 * b:
            offsets = [0, b] if self.cfg_both else [b]
        else:
            raise ValueError(f"batch {n} does not match row count {b} (or twice that under CFG)")
        ent = [j for _ in offsets for j in idx]
        rows = [sp.rows[j] + off for off in offsets for j in idx]
        srcs = [tuple(x + off for x in sp.srcs[j]) for off in offsets for j in idx]
        sides = [int(n == b or off > 0) for off in offsets for _ in idx]      # CFG half (0 = uncond, 1 = cond)
        return ent, rows, srcs, sides

    def forward(self, hidden_states, encoder_hidden_states, temb, joint_attention_kwargs=None):
        sel = self._entries(hidden_states.shape[0])
        if sel is None:
            e, h = self.inner(hidden_states=hidden_states, encoder_hidden_states=encoder_hidden_states, temb=temb,
                              joint_attention_kwargs=joint_attention_kwargs)
        else:
            self.calls += 1
            e, h = self._swapped(hidden_states, encoder_hidden_states, temb, *sel)
        if self.capturing:
            self.captured = h[-self.n_rows:].detach().clone()
        return e, h

    def _attn_delta(self, n1, ne, n2, gate, gate2, ent: list[int], rows: list[int], srcs: list[tuple[int, ...]],
                    sides: list[int] | None = None):
        """Attention write delta for the swapped rows ([R, N, D]). With sides, replace by the dataset mean."""
        sp = self.spec
        blk = self.inner
        ent_t = torch.as_tensor(ent)
        rows_t = torch.as_tensor(rows)
        srcs_t = _src_tensor(srcs) if sides is None else None
        sides_t = torch.as_tensor(sides) if sides is not None else None
        if sides is not None and self.means is None:
            raise RuntimeError(f"block {self.layer}: data rows present but no dataset mean is set")
        delta = None
        for st in range(0, len(rows), self.attn_chunk):
            sl = slice(st, st + self.attn_chunk)
            e = ent_t[sl]
            if sides is None:
                d = write_delta(blk.attn, n1, ne, gate, rows_t[sl], srcs_t[sl], sp.txt[e], sp.img[e], sp.attn_bias[e])
            else:
                d = data_write_delta(blk.attn, n1, ne, gate, rows_t[sl], sides_t[sl], sp.txt[e], sp.img[e], self.means)
            if blk.use_dual_attention:
                if sides is None:
                    d2 = write_delta(blk.attn2, n2, None, gate2, rows_t[sl], srcs_t[sl], None, sp.attn2[e],
                                     sp.attn2_bias[e])
                else:
                    d2 = data_write_delta(blk.attn2, n2, None, gate2, rows_t[sl], sides_t[sl], None, sp.attn2[e],
                                          self.means, img_key="attn2")
                d = d2 if d is None else (d if d2 is None else d + d2)
            if d is None:
                continue
            if delta is None:
                delta = torch.zeros(len(rows), *d.shape[1:], device=d.device)
            delta[sl] = d
        return delta

    def _swapped(self, h, e, temb, ent: list[int], rows: list[int], srcs: list[tuple[int, ...]], sides: list[int]):
        """Same ops in the same order as `block_forward`, plus adding the attention write delta and replacing the MLP write."""
        blk = self.inner
        sp = self.spec
        n1, gate_msa, shift_mlp, scale_mlp, gate_mlp, n2, gate_msa2 = _norm1(blk, h, temb)
        ne, c_gate_msa, c_shift_mlp, c_scale_mlp, c_gate_mlp = _norm1_context(blk, e, temb)
        attn_out, ctx_out = blk.attn(hidden_states=n1, encoder_hidden_states=ne)
        h = h + gate_msa.unsqueeze(1) * attn_out
        if blk.use_dual_attention:
            h = h + gate_msa2.unsqueeze(1) * blk.attn2(hidden_states=n2)
        groups = {False: [i for i, j in enumerate(ent) if not sp.is_data(j)],
                  True: [i for i, j in enumerate(ent) if sp.is_data(j)]}
        for is_data, idx in groups.items():
            if not idx:
                continue
            delta = self._attn_delta(n1, ne, n2, gate_msa, gate_msa2, [ent[i] for i in idx], [rows[i] for i in idx],
                                     [srcs[i] for i in idx], [sides[i] for i in idx] if is_data else None)
            if delta is not None:
                if sp.lams is not None:
                    lam = torch.as_tensor([sp.lam(ent[i]) for i in idx], device=delta.device, dtype=delta.dtype)
                    delta = delta * lam[:, None, None]
                r = torch.as_tensor([rows[i] for i in idx], device=h.device)
                h = h.index_copy(0, r, (h[r].float() + delta).to(h.dtype))
        nh = blk.norm2(h)
        nh = nh * (1 + scale_mlp[:, None]) + shift_mlp[:, None]
        mlp = gate_mlp.unsqueeze(1) * blk.ff(nh)
        pick = [i for i in groups[False] if bool(sp.mlp[ent[i]])]
        if pick:
            rr = torch.as_tensor([rows[i] for i in pick], device=h.device)
            ss = _src_tensor([srcs[i] for i in pick]).to(h.device)       # [P, J]
            new = mlp[ss[:, 0]] if ss.shape[1] == 1 else mlp[ss].float().mean(1).to(mlp.dtype)
            new = self._mix(mlp[rr], new, [ent[i] for i in pick])
            mlp = mlp.index_copy(0, rr, new)
        pick = [i for i in groups[True] if bool(sp.mlp[ent[i]])]
        if pick:
            if self.means is None or self.means.get("mlp") is None:
                raise RuntimeError(f"block {self.layer}: no dataset mean for the MLP is set")
            rr = torch.as_tensor([rows[i] for i in pick], device=h.device)
            sd = torch.as_tensor([sides[i] for i in pick], device=h.device)
            new = gate_mlp[rr].float()[:, None] * self.means["mlp"][sd].float()
            new = self._mix(mlp[rr], new.to(mlp.dtype), [ent[i] for i in pick])
            mlp = mlp.index_copy(0, rr, new)
        h = h + mlp
        if blk.context_pre_only:
            return None, h
        e = e + c_gate_msa.unsqueeze(1) * ctx_out
        ne2 = blk.norm2_context(e)
        ne2 = ne2 * (1 + c_scale_mlp[:, None]) + c_shift_mlp[:, None]
        e = e + c_gate_mlp.unsqueeze(1) * blk.ff_context(ne2)
        return e, h

    def _mix(self, own: torch.Tensor, new: torch.Tensor, ent: list[int]) -> torch.Tensor:
        """MLP write = own + λ (new − own) (rows with λ = 1 keep new exactly, identical to a plain swap)."""
        sp = self.spec
        if sp.lams is None:
            return new
        lam = torch.as_tensor([sp.lam(j) for j in ent], device=own.device, dtype=torch.float32)[:, None, None]
        mixed = (own.float() + lam * (new.float() - own.float())).to(new.dtype)
        keep = (lam == 1.0).expand_as(mixed)
        return torch.where(keep, new, mixed)

    def close(self) -> None:
        tr = self.transformer[0]
        if tr.transformer_blocks[self.layer] is self:
            tr.transformer_blocks[self.layer] = self.inner


class SwapController:
    """Called by the denoising loop every step: rows with mode all are swapped at every step, single only at `step`.

    At `step`, capturing blocks (`capture`) also record. Same convention as the `steering.forward.denoise` controller
    (`before_step(None)` disables). Blocks with data rows receive the dataset mean (means) each step. Rows whose mode is
    in step_modes (mode name -> set of steps) are swapped only at those steps (used by 110)."""

    def __init__(self, blocks: list[SwapBlock], step: int, means=None,
                 step_modes: dict[str, set[int]] | None = None) -> None:
        self.blocks = blocks
        self.step = int(step)
        self.store = means
        self.step_modes = {m: frozenset(int(x) for x in steps) for m, steps in (step_modes or {}).items()}
        if means is None and any(b.has_data for b in blocks):
            raise ValueError("data rows present but no dataset mean (DataMeanStore) given")

    def modes(self, step: int | None) -> frozenset[str]:
        if step is None:
            return frozenset()
        extra = {m for m, steps in self.step_modes.items() if step in steps}
        return frozenset(({"all", "single"} if step == self.step else {"all"}) | extra)

    def before_step(self, step: int | None) -> None:
        modes = self.modes(step)
        for b in self.blocks:
            b.active_modes = modes
            b.capturing = b.capture and step is not None and step == self.step
            if b.has_data:
                b.means = None if step is None else self.store.fetch(step, b.layer, next(b.inner.parameters()).device)


# ---- batched generation and measurement -------------------------------------------------------------------


@dataclass
class SwapItem:
    pair: dict                         # pair meta from 97 own (texts, seed, question, answers, ΔM, m_c, m_b)
    components: dict[str, list[str]]   # condition name -> component names to swap
    linear: dict[str, float | None]    # condition name -> sum of the pair's AtP-IG/ΔM over the selection (linear prediction; None for data)
    selection: dict | None = None      # select_components output (kept in meta)

    @property
    def pair_id(self) -> str:
        return str(self.pair["pair_id"])


def _arr(im) -> np.ndarray:
    return np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0


class SwapJob:
    """Batched generation and measurement. backend is `steering.train.DiffusionBackend` (embeddings for both texts of
    each pair are precomputed).

    reader (`block_roles.ao.AoReader`; None disables AO reading) measures M on the readout block output at `step`.
    Images go to `<run_dir>/images/<pair_id>/<row name>.png`."""

    def __init__(self, backend, reader, step: int, readout: int, conds: list[SwapCondition], run_dir: str | Path,
                 cfg_both: bool = True, attn_chunk: int = 8, ao_batch: int = 32, data_means=None,
                 step_modes: dict[str, set[int]] | None = None) -> None:
        self.backend = backend
        self.reader = reader
        self.step = int(step)
        self.readout = int(readout)
        self.conds = list(conds)
        self.run_dir = Path(run_dir)
        self.cfg_both = cfg_both
        self.attn_chunk = int(attn_chunk)
        self.ao_batch = int(ao_batch)
        self.data_means = data_means        # DataMeanStore for data conditions (set before generation)
        self.step_modes = step_modes        # mode name -> steps at which those rows are swapped (`SwapController`)
        self.tr = backend.transformer
        from ..dm import ops

        n = ops.n_blocks(self.tr)
        if self.readout >= n:
            raise ValueError(f"readout block {self.readout} exceeds block count {n}")

    @property
    def row_names(self) -> list[str]:
        return [*BASE_ROWS, *[c.name for c in self.conds]]

    @torch.no_grad()
    def generate(self, items: list[SwapItem]) -> tuple[torch.Tensor, torch.Tensor | None, dict[str, int]]:
        """Generate all rows from step 0. Returns (final latents [B, ...], captured readout [B, N, D] or None, number of
        swapped forwards per block). Rows are ordered by row_names within each pair."""
        if self.data_means is None and any(c.repl == "data" for c in self.conds):
            raise ValueError("conditions with repl data require data_means (DataMeanStore)")
        b = self.backend
        names = self.row_names
        k = len(names)
        texts: list[str] = []
        entries: list[tuple[int, int | tuple[int, ...] | None, str, list[str]]] = []
        for j, it in enumerate(items):
            base = j * k
            texts += [it.pair["text_b"] if n == "b" else it.pair["text_a"] for n in names]
            for ci, c in enumerate(self.conds):
                # ab = mean of b and a (BASE_ROWS order), data = dataset mean (no source row)
                src = {"b": base, "ab": (base, base + 1), "data": None}[c.repl]
                entries.append((base + 2 + ci, src, c.mode, it.components[c.name], c.lam))
        dt = self.tr.dtype
        emb = tuple(t.to(dt) for t in b.embeds_for(texts))
        x0 = torch.cat([b.initial([int(it.pair["seed"])]).expand(k, -1, -1, -1) for it in items]).to(dt)
        heads = self.tr.transformer_blocks[0].attn.heads       # same head count in every block (SD3.5 / FLUX.2)
        specs = build_specs(entries, heads)
        layers = sorted(set(specs) | ({self.readout} if self.reader is not None else set()))
        wrappers: list[SwapBlock] = []
        try:
            for layer in layers:
                wrappers.append(make_swap_block(self.tr, layer, specs.get(layer), len(texts), cfg_both=self.cfg_both,
                                                attn_chunk=self.attn_chunk,
                                                capture=self.reader is not None and layer == self.readout))
            from ..steering.forward import denoise

            ctrl = SwapController(wrappers, self.step, self.data_means, self.step_modes)
            x_end = denoise(b.pipe, x0, b.sigmas, emb, b.guidance_scale, controller=ctrl)
        finally:
            for w in reversed(wrappers):
                w.close()
        captured = next((w.captured for w in wrappers if w.capture), None)
        return x_end, captured, {str(w.layer): w.calls for w in wrappers}

    @torch.no_grad()
    def _metric(self, acts: torch.Tensor, questions: list[str], ac: list[str], ab: list[str]) -> torch.Tensor:
        """M(acts[i]) = ℓ(ac[i] | acts[i]) − ℓ(ab[i] | acts[i]) (same as 97 `PairJob._metric`, ao_batch at a time)."""
        n = acts.shape[0]
        acts2, qs, ans = torch.cat([acts, acts]), questions + questions, ac + ab
        out = []
        for i in range(0, 2 * n, self.ao_batch):
            sl = slice(i, i + self.ao_batch)
            m = acts2[sl].shape[0]
            out.append(self.reader.logprob(acts2[sl], [self.readout] * m, qs[sl], ans[sl]).float())
        lp = torch.cat(out)
        return lp[:n] - lp[n:]

    def run(self, items: list[SwapItem]) -> list[tuple[dict, list[dict]]]:
        """Generate a batch of pairs, save images, and return (meta, rows) per pair (the caller saves results)."""
        from ..activations.x0_decode import decode_latents_to_images

        t0 = time.time()
        timing: dict[str, float] = {}

        def tick(name: str) -> None:
            nonlocal t0
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            timing[name] = round(time.time() - t0, 3)
            t0 = time.time()

        names = self.row_names
        k = len(names)
        x_end, captured, calls = self.generate(items)
        tick("generate")
        images = []
        for i in range(0, x_end.shape[0], DECODE_BATCH):
            images += decode_latents_to_images(self.backend.pipe.vae, x_end[i:i + DECODE_BATCH])
        tick("decode")
        m_all = None
        if captured is not None:
            qs = [str(it.pair["question"]) for it in items for _ in names]
            ac = [str(it.pair["answers"]["c"]) for it in items for _ in names]
            ab = [str(it.pair["answers"]["b"]) for it in items for _ in names]
            m_all = self._metric(captured, qs, ac, ab).cpu().numpy()
            del captured
        tick("ao")

        out = []
        for j, it in enumerate(items):
            pid = it.pair_id
            d = image_dir(self.run_dir / IMAGES, pid)
            retry_mkdir(d)
            ims = dict(zip(names, images[j * k:(j + 1) * k]))
            rel = {}
            for n, im in ims.items():
                path = d / f"{n}.png"
                retry_write(lambda im=im, path=path: im.save(path), path)
                rel[n] = str(path.relative_to(self.run_dir))
            arrs = {n: _arr(im) for n, im in ims.items()}
            diff = {n: float(np.abs(a - arrs["a"]).mean()) for n, a in arrs.items()}
            stats = {n: pixel_stats(im) for n, im in ims.items()}
            m = None if m_all is None else {n: float(m_all[j * k + i]) for i, n in enumerate(names)}
            p = it.pair
            meta = {
                "pair_id": pid, **{key: p.get(key) for key in ("attribute", "tier", "group", "method", "rank", "seed",
                                                                "text_a", "text_b", "value_a", "value_b", "question_id",
                                                                "question", "answers")},
                "ref": {key: p.get(key) for key in ("delta_m", "m_c", "m_b", "contrast", "images")},
                "conditions": [{"name": c.name, "mode": c.mode, "sel": c.sel, "k": c.k, "repl": c.repl, "lam": c.lam}
                               for c in self.conds],
                "components": it.components, "linear": it.linear, "selection": it.selection,
                "m": m, "pixel_diff": diff, "pixel_stats": stats, "images": rel,
                "swap_calls": calls, "timing_sec": timing, "batch_size": len(items),
                "settings": {"step": self.step, "readout": self.readout, "cfg_both": self.cfg_both,
                             "attn_chunk": self.attn_chunk},
            }
            rows = [{"image": n, "metric": "pixel_diff", "value": diff[n]} for n in names]
            if m is not None:
                rows += [{"image": n, "metric": "m", "value": m[n]} for n in names]
            rows += [{"image": n, "metric": key, "value": v} for n in names for key, v in stats[n].items()]
            out.append((meta, rows))
        tick("save")
        for meta, _ in out:
            meta["timing_sec"] = timing
        return out


def save_result(run_dir: str | Path, meta: dict, rows: list[dict]) -> None:
    save_prompt(run_dir, meta["pair_id"], rows, meta, subdir=PER_PAIR, id_key="pair_id")


# ---- VLM ------------------------------------------------------------------------------------


def swap_question(attr_id: str, value_a: str, value_b: str) -> str:
    """Attributes with a value table use the same question as 97's final-image check; others (main_subject) list the
    pair's two values."""
    attr = attribute(attr_id)
    if attr.value_names:
        return choice_question(attr)
    return f"{question_text(attr)} Answer with exactly one of: {value_a}, {value_b}."


def score_values(attr_id: str, value_a: str, value_b: str, all_values: bool) -> list[str]:
    """Values to score with the VLM: all attribute values if all_values (v_a and v_b first); otherwise, or for
    attributes without a value table, (v_a, v_b)."""
    names = attribute(attr_id).value_names if all_values else []
    return list(dict.fromkeys([value_a, value_b, *names]))


def score_swap_images(vlm, metas: dict[str, dict], run_dir: str | Path, all_values: bool = False) -> int:
    """Score ℓ(v | image) for every image x value (`score_values`) per pair and write to vlm/ in the run dir. Returns the
    number of newly scored pairs."""
    run_dir = Path(run_dir)
    done = done_ids(run_dir, VLM, "pair_id")
    n = 0
    for pid, m in metas.items():
        if pid in done:
            continue
        va, vb = str(m["value_a"]), str(m["value_b"])
        q = swap_question(m["attribute"], va, vb)
        values = score_values(m["attribute"], va, vb, all_values)
        reqs, answers, keys = [], [], []
        for name, rel in m["images"].items():
            for v in values:
                reqs.append({"messages": [{"role": "system", "content": FINAL_VQA_SYSTEM},
                                          {"role": "user", "content": q}], "images": [str(run_dir / rel)]})
                answers.append(v)
                keys.append((name, v))
        got = vlm.score_many(reqs, answers, desc=f"{pid} swap")
        scores: dict[str, dict[str, float]] = {name: {} for name in m["images"]}
        rows = []
        for (name, v), sc in zip(keys, got):
            if sc is not None:
                scores[name][v] = float(sc)
            rows.append({"image": name, "value": v, "score": "" if sc is None else float(sc)})
        save_prompt(run_dir, pid, rows, {"pair_id": pid, "attribute": m["attribute"], "value_a": va, "value_b": vb,
                                         "question": q, "values": values, "scores": scores}, subdir=VLM,
                    id_key="pair_id")
        n += 1
    return n


__all__ = ["BASE_ROWS", "BlockSpec", "IMAGES", "PER_PAIR", "REPLS", "SELECTIONS", "SwapBlock", "SwapCondition",
           "SwapController", "SwapItem", "SwapJob", "VLM", "build_specs", "conditions", "data_write_delta",
           "matched_random", "parse_component", "save_result", "score_swap_images", "score_values",
           "select_components", "swap_candidates", "swap_question", "write_delta"]


# ---- FLUX.2 ------------------------------------------------------------------------------------------------------

#: component kinds that do not exist in FLUX.2 (no Linear biases, no dual attention); pass as exclude_kinds
FLUX2_ABSENT_KINDS = ("attn_bias", "attn2_bias")


def flux_write_delta(attn, x: torch.Tensor, xt: torch.Tensor | None, rotary, n_txt: int, gate: torch.Tensor,
                     rows: torch.Tensor, srcs: torch.Tensor, m_txt: torch.Tensor, m_img: torch.Tensor
                     ) -> torch.Tensor | None:
    """`write_delta` for a FLUX.2 block: Σ_{selected head paths} (mean_j w_c[srcs[i, j]] − w_c[rows[i]]) on the image
    tokens ([R, N, D], fp32). x / xt are the attention inputs (double: n1, ne; single: n over [txt; img], None)."""
    from ..block_roles import flux_components as fc

    head_idx = (m_img | m_txt).any(0).nonzero().flatten()
    if head_idx.numel() == 0:
        return None
    dev = x.device
    rows, srcs = rows.to(dev), srcs.to(dev)
    if srcs.dim() == 1:
        srcs = srcs[:, None]
    nj = srcs.shape[1]
    g = gate.float()
    g_r, g_s = g[rows], g[srcs]
    r = rows.shape[0]
    flat = srcs.t().reshape(-1)
    uniq, inv = torch.unique(torch.cat([rows, flat]), return_inverse=True)
    z_img, z_txt = fc.attention_parts(attn, x[uniq], None if xt is None else xt[uniq], rotary, n_txt,
                                      head_idx=head_idx.to(dev))
    mi = m_img[:, head_idx].to(dev).float()[..., None, None]
    mt = m_txt[:, head_idx].to(dev).float()[..., None, None]
    z = z_img[inv] * torch.cat([mi] * (1 + nj)) + z_txt[inv] * torch.cat([mt] * (1 + nj))
    del z_img, z_txt
    y = _project_heads(z, attn, head_idx.to(dev))
    if nj == 1:
        return g_s[:, 0, None] * y[r:] - g_r[:, None] * y[:r]
    ys = sum(g_s[:, j, None] * y[r * (1 + j):r * (2 + j)] for j in range(nj)) / nj
    return ys - g_r[:, None] * y[:r]


class FluxSwapBlock(SwapBlock):
    """`SwapBlock` for a FLUX.2 block (global index `layer`): same specs, controller and capture.

    Double-stream blocks are re-run with the diffusers ops in the same order (attention write delta added to h_mid,
    MLP write replaced). Single-stream blocks (attention and MLP in parallel from the same input) run the original
    block and add, on the image tokens of the swapped rows, the attention write delta and the MLP write difference
    (to_out is linear, so this equals swapping the writes). Rows that are not swapped are bit-identical to the
    original block. Dataset-mean replacement (repl data) and attn2 / bias components are not supported.
    """

    def __init__(self, transformer, layer: int, spec: "BlockSpec | None", n_rows: int, cfg_both: bool = True,
                 attn_chunk: int = 8, capture: bool = False) -> None:
        from ..dm import ops

        nn.Module.__init__(self)
        nb = ops.n_blocks(transformer)
        if not (0 <= layer < nb):
            raise ValueError(f"block index out of range: {layer} (0..{nb - 1})")
        ops.track_text_len(transformer)
        self.transformer = [transformer]
        self.layer = int(layer)
        nd = len(transformer.transformer_blocks)
        self._list, self._idx = ((transformer.transformer_blocks, layer) if layer < nd
                                 else (transformer.single_transformer_blocks, layer - nd))
        self.inner = self._list[self._idx]
        self.single = layer >= nd
        self.spec = spec
        self.n_rows = int(n_rows)
        self.cfg_both = cfg_both
        self.attn_chunk = int(attn_chunk)
        self.capture = capture
        self.active_modes = frozenset()
        self.capturing = False
        self.captured = None
        self.calls = 0
        self.means = None
        if spec is not None and (spec.attn2.any() or spec.data):
            raise ValueError(f"block {layer}: attn2 / dataset-mean swaps do not exist for FLUX.2")
        self._list[self._idx] = self

    @property
    def context_pre_only(self) -> bool:
        return False

    def forward(self, hidden_states, encoder_hidden_states=None, temb_mod_img=None, temb_mod_txt=None,
                image_rotary_emb=None, joint_attention_kwargs=None, temb_mod=None, split_hidden_states=False,
                text_seq_len=None):
        if self.single:
            return self._forward_single(hidden_states, encoder_hidden_states, temb_mod, image_rotary_emb,
                                        joint_attention_kwargs, split_hidden_states, text_seq_len)
        sel = self._entries(hidden_states.shape[0])
        if sel is None:
            e, h = self.inner(hidden_states=hidden_states, encoder_hidden_states=encoder_hidden_states,
                              temb_mod_img=temb_mod_img, temb_mod_txt=temb_mod_txt,
                              image_rotary_emb=image_rotary_emb, joint_attention_kwargs=joint_attention_kwargs)
        else:
            self.calls += 1
            e, h = self._swapped_double(hidden_states, encoder_hidden_states, temb_mod_img, temb_mod_txt,
                                        image_rotary_emb, *sel)
        if self.capturing:
            self.captured = h[-self.n_rows:].detach().clone()
        return e, h

    def _attn_delta_flux(self, x, xt, rotary, n_txt, gate, ent, rows, srcs):
        sp = self.spec
        ent_t, rows_t, srcs_t = torch.as_tensor(ent), torch.as_tensor(rows), _src_tensor(srcs)
        delta = None
        for st in range(0, len(rows), self.attn_chunk):
            sl = slice(st, st + self.attn_chunk)
            e = ent_t[sl]
            d = flux_write_delta(self.inner.attn, x, xt, rotary, n_txt, gate, rows_t[sl], srcs_t[sl],
                                 sp.txt[e], sp.img[e])
            if d is None:
                continue
            if delta is None:
                delta = torch.zeros(len(rows), *d.shape[1:], device=d.device)
            delta[sl] = d
        if delta is not None and sp.lams is not None:
            lam = torch.as_tensor([sp.lam(j) for j in ent], device=delta.device, dtype=delta.dtype)
            delta = delta * lam[:, None, None]
        return delta

    def _swapped_double(self, h, e, mod_img, mod_txt, rotary, ent, rows, srcs, sides):
        from ..block_roles.flux_components import _split_mod

        blk, sp = self.inner, self.spec
        (shift_msa, scale_msa, gate_msa), (shift_mlp, scale_mlp, gate_mlp) = _split_mod(mod_img, 2)
        (c_shift_msa, c_scale_msa, c_gate_msa), (c_shift_mlp, c_scale_mlp, c_gate_mlp) = _split_mod(mod_txt, 2)
        n1 = (1 + scale_msa) * blk.norm1(h) + shift_msa
        ne = (1 + c_scale_msa) * blk.norm1_context(e) + c_shift_msa
        attn_out, ctx_out = blk.attn(hidden_states=n1, encoder_hidden_states=ne, image_rotary_emb=rotary)
        h = h + gate_msa * attn_out
        delta = self._attn_delta_flux(n1, ne, rotary, e.shape[1], gate_msa[:, 0], ent, rows, srcs)
        if delta is not None:
            r = torch.as_tensor(rows, device=h.device)
            h = h.index_copy(0, r, (h[r].float() + delta).to(h.dtype))
        nh = blk.norm2(h) * (1 + scale_mlp) + shift_mlp
        mlp = gate_mlp * blk.ff(nh)
        pick = [i for i in range(len(ent)) if bool(sp.mlp[ent[i]])]
        if pick:
            rr = torch.as_tensor([rows[i] for i in pick], device=h.device)
            ss = _src_tensor([srcs[i] for i in pick]).to(h.device)
            new = mlp[ss[:, 0]] if ss.shape[1] == 1 else mlp[ss].float().mean(1).to(mlp.dtype)
            mlp = mlp.index_copy(0, rr, self._mix(mlp[rr], new, [ent[i] for i in pick]))
        h = h + mlp
        e = e + c_gate_msa * ctx_out
        ne2 = blk.norm2_context(e) * (1 + c_scale_mlp) + c_shift_mlp
        e = e + c_gate_mlp * blk.ff_context(ne2)
        return e, h

    def _forward_single(self, hidden_states, encoder_hidden_states, temb_mod, rotary, jak, split, text_seq_len):
        from ..block_roles.flux_components import _split_mod, mlp_out_weight, single_mlp_hidden

        if encoder_hidden_states is not None:
            n_txt = encoder_hidden_states.shape[1]
            x = torch.cat([encoder_hidden_states, hidden_states], dim=1)
        else:
            n_txt = text_seq_len if text_seq_len is not None else self.transformer[0]._dao_n_txt
            x = hidden_states
        out = self.inner(hidden_states=x, encoder_hidden_states=None, temb_mod=temb_mod, image_rotary_emb=rotary,
                         joint_attention_kwargs=jak)
        sel = self._entries(x.shape[0])
        if sel is not None:
            self.calls += 1
            ent, rows, srcs, _sides = sel
            sp = self.spec
            shift, scale, gate = _split_mod(temb_mod, 1)[0]
            g = gate[:, 0]
            n = (1 + scale) * self.inner.norm(x) + shift
            delta = self._attn_delta_flux(n, None, rotary, n_txt, g, ent, rows, srcs)
            pick = [i for i in range(len(ent)) if bool(sp.mlp[ent[i]])]
            if pick:
                rr = torch.as_tensor([rows[i] for i in pick], device=x.device)
                ss = _src_tensor([srcs[i] for i in pick]).to(x.device)
                w = mlp_out_weight(self.inner.attn)
                allr = torch.unique(torch.cat([rr, ss.flatten()]))
                m = single_mlp_hidden(self.inner.attn, n[allr])[:, n_txt:].float() @ w.t()
                write = torch.zeros(x.shape[0], *m.shape[1:], device=m.device)
                write[allr] = g.float()[allr][:, None] * m
                new = write[ss[:, 0]] if ss.shape[1] == 1 else write[ss].mean(1)
                lam = torch.as_tensor([sp.lam(ent[i]) if sp.lams is not None else 1.0 for i in pick],
                                      device=m.device)[:, None, None]
                dm = lam * (new - write[rr])
                if delta is None:
                    delta = torch.zeros(len(rows), *dm.shape[1:], device=dm.device)
                delta = delta.index_add(0, torch.as_tensor(pick, device=dm.device), dm)
            if delta is not None:
                r = torch.as_tensor(rows, device=out.device)
                img = out[:, n_txt:]
                img = img.index_copy(0, r, (img[r].float() + delta).to(img.dtype))
                out = torch.cat([out[:, :n_txt], img], dim=1)
        if self.capturing:
            self.captured = out[-self.n_rows:, n_txt:].detach().clone()
        if split:
            return out[:, :n_txt], out[:, n_txt:]
        return out

    def close(self) -> None:
        if self._list[self._idx] is self:
            self._list[self._idx] = self.inner


def make_swap_block(transformer, layer: int, spec, n_rows: int, **kw) -> SwapBlock:
    """`SwapBlock` or `FluxSwapBlock` for the transformer's family."""
    from ..dm import ops

    cls = FluxSwapBlock if ops.is_flux2(transformer) else SwapBlock
    return cls(transformer, layer, spec, n_rows, **kw)
