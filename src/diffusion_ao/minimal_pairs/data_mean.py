"""Replacement value `data`: per-component means over reference generations, at the same step, CFG side and position.

The averaged value is the pre-out-proj z ([position, d], same decomposition as `attention_parts`) for head paths
(attn img / txt, attn2), and the ff output before the gate ([position, D]) for MLPs. The gate is taken from the row
being replaced, so it is not stored here. Bias components depend only on the gate and need no mean.

All reference prompts advance from step 0 in lockstep (step-major); sums are taken in fp32 on the GPU per step and the
means are kept on the CPU in bf16 (the GPU holds only one step of sums). Decomposition matmuls use TF32.
"""
from __future__ import annotations

import logging
import time
from contextlib import contextmanager

import torch
import torch.nn as nn

from ..activations.sampler import predict_velocity, sampler_step
from ..block_roles.components import _check_block, _norm1, _norm1_context, attention_parts
from .swap import parse_component

logger = logging.getLogger(__name__)

#: head path names (same as the index keys of `swap.data_write_delta`)
HEAD_PATHS = ("img", "txt", "attn2")


def needed_parts(component_lists) -> dict[int, dict]:
    """Collection of component-name lists -> block -> {"img": head set, "txt": ..., "attn2": ..., "mlp": bool}. Biases excluded."""
    out: dict[int, dict] = {}
    for comps in component_lists:
        for name in comps:
            block, kind, head = parse_component(name)
            if kind in ("attn_bias", "attn2_bias"):
                continue
            if kind == "attn_resid":
                raise ValueError(f"attn_resid is not a component: {name}")
            p = out.setdefault(block, {"img": set(), "txt": set(), "attn2": set(), "mlp": False})
            if kind == "mlp":
                p["mlp"] = True
            else:
                p["attn2" if kind == "attn2" else kind.split(".")[1]].add(int(head))
    return out


def head_keys(part: dict) -> list[tuple[str, int]]:
    return [(path, h) for path in HEAD_PATHS for h in sorted(part[path])]


class DataMeanStore:
    """Per-(step, block) means (CPU, bf16 by default). heads: [2, K, N, d] (side x `head_keys` order); mlp: [2, N, D]."""

    def __init__(self, parts: dict[int, dict], n_steps: int, dtype: torch.dtype = torch.bfloat16) -> None:
        self.parts = parts
        self.n_steps = int(n_steps)
        self.dtype = dtype
        self.index = {layer: {key: k for k, key in enumerate(head_keys(p))} for layer, p in parts.items()}
        self.heads: dict[tuple[int, int], torch.Tensor] = {}
        self.mlp: dict[tuple[int, int], torch.Tensor] = {}
        self.n_ref = 0

    def put(self, step: int, layer: int, heads: torch.Tensor | None, mlp: torch.Tensor | None) -> None:
        if heads is not None:
            self.heads[(step, layer)] = heads.to("cpu", self.dtype)
        if mlp is not None:
            self.mlp[(step, layer)] = mlp.to("cpu", self.dtype)

    def fetch(self, step: int, layer: int, device) -> dict:
        """Value for `swap.SwapBlock.means` (the means of this step and block, moved to device)."""
        if layer not in self.parts:
            raise KeyError(f"no means collected for block {layer} (collected blocks: {sorted(self.parts)})")
        h = self.heads.get((step, layer))
        m = self.mlp.get((step, layer))
        return {"heads": None if h is None else h.to(device, non_blocking=True), "index": self.index[layer],
                "mlp": None if m is None else m.to(device, non_blocking=True)}

    @property
    def nbytes(self) -> int:
        return sum(t.numel() * t.element_size() for d in (self.heads, self.mlp) for t in d.values())


class CollectBlock(nn.Module):
    """Replaces `transformer_blocks[layer]`; computes the same ops as `block_forward` and, while active, accumulates
    the selected heads' z and the ff output per CFG side. `close()` restores the original block."""

    def __init__(self, transformer, layer: int, part: dict, head_chunk: int = 8, row_chunk: int = 2) -> None:
        super().__init__()
        self.transformer = [transformer]
        self.layer = int(layer)
        self.inner = transformer.transformer_blocks[layer]
        _check_block(self.inner)
        if part["attn2"] and not self.inner.use_dual_attention:
            raise ValueError(f"block {layer} has no attn2")
        self.part = part
        self.keys = head_keys(part)
        self.head_chunk = int(head_chunk)
        self.row_chunk = int(row_chunk)
        self.active = False
        self.n_prompts = 0
        self.acc_heads: torch.Tensor | None = None
        self.acc_mlp: torch.Tensor | None = None
        transformer.transformer_blocks[layer] = self

    @property
    def context_pre_only(self) -> bool:
        return self.inner.context_pre_only

    def reset(self, n_tokens: int, d_head: int, d_model: int, device) -> None:
        self.acc_heads = (torch.zeros(2, len(self.keys), n_tokens, d_head, device=device) if self.keys else None)
        self.acc_mlp = torch.zeros(2, n_tokens, d_model, device=device) if self.part["mlp"] else None

    def _sides(self, n: int) -> list[int]:
        b = self.n_prompts
        if n == 2 * b:
            return [0] * b + [1] * b
        if n == b:
            return [1] * b
        raise ValueError(f"batch {n} does not match the number of reference prompts {b} (or twice that with CFG)")

    def _add(self, sides: list[int], rows: slice, vals: torch.Tensor, ks: list[int]) -> None:
        """Sum rows of vals [R, H', N, d] per side and add to acc_heads[side, ks]."""
        side_t = torch.as_tensor(sides[rows], device=vals.device)
        for s in (0, 1):
            m = side_t == s
            if m.any():
                self.acc_heads[s, ks] += vals[m].sum(0)

    def _collect_attn(self, attn, x: torch.Tensor, ctx: torch.Tensor | None, paths: tuple[str, ...]) -> None:
        heads = sorted(set().union(*(self.part[p] for p in paths)))
        if not heads:
            return
        sides = self._sides(x.shape[0])
        index = {key: k for k, key in enumerate(self.keys)}
        for h0 in range(0, len(heads), self.head_chunk):
            hs = heads[h0:h0 + self.head_chunk]
            hidx = torch.as_tensor(hs, device=x.device)
            for r0 in range(0, x.shape[0], self.row_chunk):
                rows = slice(r0, r0 + self.row_chunk)
                z_img, z_txt = attention_parts(attn, x[rows], None if ctx is None else ctx[rows], head_idx=hidx)
                for path, z in zip(paths, (z_img, z_txt)):
                    js = [j for j, h in enumerate(hs) if h in self.part[path]]
                    if js:
                        self._add(sides, rows, z[:, js], [index[(path, hs[j])] for j in js])
                del z_img, z_txt

    def forward(self, hidden_states, encoder_hidden_states, temb, joint_attention_kwargs=None):
        blk = self.inner
        h, e = hidden_states, encoder_hidden_states
        n1, gate_msa, shift_mlp, scale_mlp, gate_mlp, n2, gate_msa2 = _norm1(blk, h, temb)
        ne, c_gate_msa, c_shift_mlp, c_scale_mlp, c_gate_mlp = _norm1_context(blk, e, temb)
        if self.active:
            with torch.no_grad():
                self._collect_attn(blk.attn, n1, ne, ("img", "txt"))
                if blk.use_dual_attention:
                    self._collect_attn(blk.attn2, n2, None, ("attn2",))
        attn_out, ctx_out = blk.attn(hidden_states=n1, encoder_hidden_states=ne)
        h = h + gate_msa.unsqueeze(1) * attn_out
        if blk.use_dual_attention:
            h = h + gate_msa2.unsqueeze(1) * blk.attn2(hidden_states=n2)
        nh = blk.norm2(h)
        nh = nh * (1 + scale_mlp[:, None]) + shift_mlp[:, None]
        ff = blk.ff(nh)
        if self.active and self.acc_mlp is not None:
            side_t = torch.as_tensor(self._sides(ff.shape[0]), device=ff.device)
            for s in (0, 1):
                m = side_t == s
                if m.any():
                    self.acc_mlp[s] += ff[m].float().sum(0)
        h = h + gate_mlp.unsqueeze(1) * ff
        if blk.context_pre_only:
            return None, h
        e = e + c_gate_msa.unsqueeze(1) * ctx_out
        ne2 = blk.norm2_context(e)
        ne2 = ne2 * (1 + c_scale_mlp[:, None]) + c_shift_mlp[:, None]
        e = e + c_gate_mlp.unsqueeze(1) * blk.ff_context(ne2)
        return e, h

    def close(self) -> None:
        tr = self.transformer[0]
        if tr.transformer_blocks[self.layer] is self:
            tr.transformer_blocks[self.layer] = self.inner


@contextmanager
def _tf32():
    old = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = True
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old


@torch.no_grad()
def collect_data_means(backend, texts: list[str], seeds: list[int], parts: dict[int, dict], batch: int = 8,
                       head_chunk: int = 8, row_chunk: int = 2, store_dtype: torch.dtype = torch.bfloat16
                       ) -> DataMeanStore:
    """Generate the reference prompts (texts, seeds) from step 0 and collect per-step means of the components in parts.

    backend is a `steering.train.DiffusionBackend` (with the text embeddings precomputed). The unconditional CFG side
    is not collected (stays 0) when guidance_scale <= 1."""
    if len(texts) != len(seeds) or not texts:
        raise ValueError(f"number of reference prompts and seeds differ (or empty): {len(texts)} / {len(seeds)}")
    tr = backend.transformer
    dt = tr.dtype
    n_steps = backend.sigmas.shape[0] - 1
    store = DataMeanStore(parts, n_steps, store_dtype)
    store.n_ref = len(texts)
    groups = [list(range(i, min(i + batch, len(texts)))) for i in range(0, len(texts), batch)]
    xs = [backend.initial([int(seeds[i]) for i in g]).to(dt) for g in groups]
    embs = [tuple(t.to(dt) for t in backend.embeds_for([texts[i] for i in g])) for g in groups]   # kept on the GPU
    blk0 = tr.transformer_blocks[0]
    n_tok = xs[0].shape[-1] * xs[0].shape[-2] // (tr.config.patch_size ** 2)
    d_head = blk0.attn.inner_dim // blk0.attn.heads if hasattr(blk0.attn, "inner_dim") else \
        blk0.attn.to_q.out_features // blk0.attn.heads
    d_model = blk0.attn.to_out[0].out_features
    wrappers: list[CollectBlock] = []
    t0 = time.time()
    try:
        for layer in sorted(parts):
            wrappers.append(CollectBlock(tr, layer, parts[layer], head_chunk, row_chunk))
        with _tf32():
            for step in range(n_steps):
                for w in wrappers:
                    w.reset(n_tok, d_head, d_model, xs[0].device)
                for gi, g in enumerate(groups):
                    for w in wrappers:
                        w.active, w.n_prompts = True, len(g)
                    v = predict_velocity(backend.pipe, xs[gi], backend.sigmas[step], embs[gi], backend.guidance_scale)
                    xs[gi] = sampler_step(xs[gi], v, backend.sigmas[step], backend.sigmas[step + 1], "ode")
                n = float(len(texts))
                for w in wrappers:
                    w.active = False
                    store.put(step, w.layer, None if w.acc_heads is None else w.acc_heads / n,
                              None if w.acc_mlp is None else w.acc_mlp / n)
                logger.info("[data mean] step %d/%d (%d references, %.0f s)", step + 1, n_steps, len(texts),
                            time.time() - t0)
    finally:
        for w in reversed(wrappers):
            w.close()
    logger.info("[data mean] done: %d blocks, %d head paths, %d MLPs, %.1f GiB (CPU), %.0f s",

                len(parts), sum(len(head_keys(p)) for p in parts.values()), sum(p["mlp"] for p in parts.values()),
                store.nbytes / 2**30, time.time() - t0)
    return store


__all__ = ["CollectBlock", "DataMeanStore", "HEAD_PATHS", "collect_data_means", "head_keys", "needed_parts"]
