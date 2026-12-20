"""109: AtP-IG with an x̂0 -> same-size VLM readout.

Same states, integration path and component decomposition as `PairJob` in 97; only the readout differs.

    input u(alpha) (line from contrast to original) -> all blocks (probes at the sites of blocks 0..R)
    -> conditional velocity v_c(u) -> unconditional velocity v_u(x) (no grad)
    -> x̂0 = x - sigma * (v_u + g * (v_c - v_u)) -> VAE -> image -> VLM
    M = l(a_c | image) - l(a_b | image)  (a_c, a_b: the VLM's greedy answers on the x̂0 images)

Blocks after R, the output layer and the x term of the x̂0 formula are not attributed to components (candidates are
blocks 0..R, as for the AO). The unconditional side carries no gradient, so its contribution remains in the
completeness error (the AO is also measured on the conditional side only).

Backprop needs a single SD3.5 forward: x̂0 is detached, the VAE + VLM gradient is computed up to x̂0 (the VLM graph is
then freed), and that gradient is backpropagated through the SD3.5 graph (blocks checkpointed). One pair at a time.

For every pair (aggregated or not), the per-component write-difference norm ||w(orig) - w(contrast)|| is also stored
in the npz as `dn_attn` / `dn_attn2` / `dn_other` (for the magnitude-based control selection, diffnorm).
"""
from __future__ import annotations

import logging
import time

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint

from ..block_roles.attribution import adaptive_points, uniform_points
from ..block_roles.components import block_diffnorms, block_forward, block_parts
from ..dm import ops
from ..block_roles.trace import Inputs, _block_call, record_trace, zero_probe
from ..steering.attr.vectors import cond_velocity
from ..steering.attr.vlm_grad import _decode
from ..steering.forward import embed_inputs
from .attribution import PairJob, PairResult, PairTask, same_answer

logger = logging.getLogger(__name__)


def velocity_head(transformer, h: torch.Tensor, temb: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """Image-stream output of the last block -> velocity [B, C, H, W] (same as the tail of `SD3Transformer2DModel.forward`;
    FLUX.2: `dm.flux2.output_head`)."""
    if ops.is_flux2(transformer):
        return ops.output_head(transformer, h, temb, None)
    y = transformer.proj_out(transformer.norm_out(h, temb))
    p = transformer.config.patch_size
    hh, ww = height // p, width // p
    y = y.reshape(y.shape[0], hh, ww, p, p, transformer.out_channels)
    y = torch.einsum("nhwpqc->nchpwq", y)
    return y.reshape(y.shape[0], transformer.out_channels, hh * p, ww * p)


def probed_velocity(transformer, inp: Inputs, emb_probe: torch.Tensor | None = None,
                    mid_probes: list[torch.Tensor] | None = None, out_probes: list[torch.Tensor] | None = None,
                    use_checkpoint: bool = True) -> torch.Tensor:
    """Velocity through all blocks, with grad. Probes as in `probed_forward` (sites of blocks 0..len(probes)-1)."""
    h, e, temb = embed_inputs(transformer, inp.x, inp.t, inp.enc, inp.pooled)
    if emb_probe is not None:
        h = h + emb_probe.to(h.dtype)
    n_mid = len(mid_probes) if mid_probes is not None else 0
    n_out = len(out_probes) if out_probes is not None else 0
    for layer, block in enumerate(ops.blocks(transformer)):
        mid = mid_probes[layer] if layer < n_mid else None
        out = out_probes[layer] if layer < n_out else None
        if use_checkpoint and torch.is_grad_enabled():
            e, h = checkpoint(_block_call, block, h, e, temb, mid, out, use_reentrant=False)
        else:
            e, h = block_forward(block, h, e, temb, mid, out)
    return velocity_head(transformer, h, temb, inp.x.shape[-2], inp.x.shape[-1])


class X0PairJob(PairJob):
    """Processes one pair at a time with the x̂0 -> VLM readout. scorer has the `steering.attr.vlm_grad.VlmScorer` API
    (encode / row_logprobs / image_grad / generate)."""

    def __init__(self, backend, scorer, step: int, settings) -> None:
        super().__init__(backend, None, step, settings)
        self.scorer = scorer
        self.sigma = float(backend.sigmas[self.step])
        self.g = float(backend.guidance_scale)
        self.vae = backend.pipe.vae
        if hasattr(self.vae, "requires_grad_"):
            self.vae.requires_grad_(False)
        if hasattr(self.vae, "enable_gradient_checkpointing"):
            self.vae.enable_gradient_checkpointing()

    # ---- readout -----------------------------------------------------------------------------

    @torch.no_grad()
    def _uncond(self, x: torch.Tensor, neg: tuple) -> torch.Tensor:
        return cond_velocity(self.backend.pipe, x, self.sigma, neg).float()

    def _latent(self, x: torch.Tensor, v_c: torch.Tensor, v_u: torch.Tensor) -> torch.Tensor:
        return x.float() - self.sigma * (v_u + self.g * (v_c.float() - v_u))

    @torch.no_grad()
    def _image_at(self, inp: Inputs, neg: tuple) -> torch.Tensor:
        v_c = probed_velocity(self.tr, inp, use_checkpoint=False)
        return _decode(self.vae, self._latent(inp.x, v_c, self._uncond(inp.x, neg)))

    @torch.no_grad()
    def _lp(self, img: torch.Tensor, question: str, answers: list[str]) -> torch.Tensor:
        return self.scorer.row_logprobs(self.scorer.encode(img), question, answers).float()

    # ---- AtP-IG -----------------------------------------------------------------------------

    @torch.no_grad()
    def _scan(self, inp_c: Inputs, inp_b: Inputs, neg: tuple, q: str, ac: str, ab: str, k: int) -> torch.Tensor:
        """M(alpha) along the input path, alpha = i/k. Returns [k+1, 1]."""
        out = []
        for i in range(k + 1):
            lp = self._lp(self._image_at(inp_b.lerp(inp_c, i / k), neg), q, [ac, ab])
            out.append(lp[0] - lp[1])
        return torch.stack(out)[:, None]

    def _point_grads(self, u: Inputs, neg: tuple, q: str, ac: str, ab: str, like: torch.Tensor) -> tuple:
        """Gradients at one integration point (emb, mid.., out.., x, enc, pooled). The VLM graph is cut before x̂0."""
        r = self.s.readout
        x = u.x.clone().requires_grad_(True)
        enc = u.enc.clone().requires_grad_(True)
        pooled = u.pooled.clone().requires_grad_(True)
        uq = Inputs(x=x, t=u.t, enc=enc, pooled=pooled)
        emb_p = zero_probe(like, 1)
        mids = [zero_probe(like, 1) for _ in range(r + 1)]
        outs = [zero_probe(like, 1) for _ in range(r + 1)]
        v_c = probed_velocity(self.tr, uq, emb_p, mids, outs, use_checkpoint=self.s.use_checkpoint)
        lat = self._latent(x, v_c, self._uncond(u.x, neg))
        z = lat.detach().requires_grad_(True)
        img = _decode(self.vae, z)
        g_img, _ = self.scorer.image_grad(img.detach(), [(q, [ac, ab], lambda lp: (lp[0] - lp[1], {}))])
        (g_z,) = torch.autograd.grad(img, z, grad_outputs=g_img.to(device=img.device, dtype=img.dtype))
        del img
        leaves = [emb_p, *mids, *outs, x, enc, pooled]
        grads = torch.autograd.grad(lat, leaves, grad_outputs=g_z.to(device=lat.device, dtype=lat.dtype),
                                    allow_unused=True)          # FLUX.2: the pooled placeholder is unused
        return tuple(torch.zeros_like(lf) if g is None else g for lf, g in zip(leaves, grads))

    def _grads_x0(self, inp_c: Inputs, inp_b: Inputs, neg: tuple, q: str, ac: str, ab: str, like: torch.Tensor,
                  points: list[tuple[float, float, float]]) -> dict:
        """Interpolate the inputs and average gradients (same shape as `_grads` in 97; one pair)."""
        r = self.s.readout
        sites = ["emb"] + [f"mid{l}" for l in range(r + 1)] + [f"out{l}" for l in range(r + 1)]
        acc: dict[str, torch.Tensor | None] = {s: None for s in sites}
        inp_acc = torch.zeros(1, 3, device=like.device)
        d_x = (inp_c.x - inp_b.x).float()
        d_enc = (inp_c.enc - inp_b.enc).float()
        d_pool = (inp_c.pooled - inp_b.pooled).float()
        for a, w, _w_half in points:
            grads = self._point_grads(inp_b.lerp(inp_c, a), neg, q, ac, ab, like)
            for s, g in zip(sites, grads[:len(sites)]):
                g = g.float()
                acc[s] = g * w if acc[s] is None else acc[s] + g * w
            gx, genc, gpool = grads[len(sites):]
            inp_acc[:, 0] += w * (gx.float() * d_x).flatten(1).sum(1)
            inp_acc[:, 1] += w * (genc.float() * d_enc).flatten(1).sum(1)
            inp_acc[:, 2] += w * (gpool.float() * d_pool).flatten(1).sum(1)
            del grads
        return {"emb": acc["emb"], "mid": [acc[f"mid{l}"] for l in range(r + 1)],
                "out": [acc[f"out{l}"] for l in range(r + 1)], "input": inp_acc}

    @torch.no_grad()
    def _diffnorms(self, tr_c, tr_b) -> dict[str, np.ndarray]:
        """Per-component ||w(orig) - w(contrast)|| for blocks 0..R (npz dn_*; same order as the AtP-IG atp_*)."""
        dots = []
        for layer in range(self.s.readout + 1):
            blk = self.blocks[layer]
            pc = block_parts(blk, *tr_c.inputs[layer], tr_c.temb, tr_c.outputs[layer])
            pb = block_parts(blk, *tr_b.inputs[layer], tr_b.temb, tr_b.outputs[layer])
            dots.append(block_diffnorms(pc, pb, blk))
            del pc, pb
        heads = dots[0].attn.shape[1]
        a2 = [d.attn2[0].cpu().numpy() for d in dots if d.attn2 is not None]
        return {"dn_attn": np.stack([d.attn[0].cpu().numpy() for d in dots]).astype(np.float32),
                "dn_attn2": np.stack(a2).astype(np.float32) if a2 else np.zeros((0, heads), np.float32),
                "dn_other": np.stack([d.other[0].cpu().numpy() for d in dots]).astype(np.float32)}

    # ---- one pair ----------------------------------------------------------------------------

    def run(self, tasks: list[PairTask]) -> list[PairResult]:
        if len(tasks) != 1:
            raise ValueError(f"X0PairJob processes one pair at a time: got {len(tasks)}")

        t = tasks[0]
        s = self.s
        r = s.readout
        timing: dict[str, float] = {}
        t0 = time.time()

        def tick(name: str) -> None:
            nonlocal t0
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            timing[name] = round(time.time() - t0, 3)
            t0 = time.time()

        inp_c, inp_b, (_x0, _xa, emb_a, _emb_b) = self._states([t])
        neg = (emb_a[1], emb_a[1], emb_a[3], emb_a[3])
        tr_c = record_trace(self.tr, inp_c, r)
        tr_b = record_trace(self.tr, inp_b, r)
        img_c, img_b = self._image_at(inp_c, neg), self._image_at(inp_b, neg)
        tick("states")

        q = t.question
        if t.answers is not None:
            ac, ab = t.answers
            source = "reference"
        else:
            ac = self.scorer.generate(img_c, [q], s.answer_max_new_tokens)[0].strip() or "?"
            ab = self.scorer.generate(img_b, [q], s.answer_max_new_tokens)[0].strip() or "?"
            source = "self"
        tick("answers")

        lp_c, lp_b = self._lp(img_c, q, [ac, ab]), self._lp(img_b, q, [ac, ab])
        m_c, m_b = float(lp_c[0] - lp_c[1]), float(lp_b[0] - lp_b[1])
        dm = m_c - m_b
        same = same_answer(ac, ab)
        reason = "same_answer" if same else ("small_delta_m" if dm < s.min_delta_m else None)
        include = reason is None
        tick("readout")

        qid = t.pair["question_id"]
        rows = [{"kind": "readout", "q_id": qid, "state": st, "answer": an, "block": "", "part": "", "value": float(v)}
                for st, lp in (("c", lp_c), ("b", lp_b)) for an, v in zip(("c", "b"), lp)]
        arrays: dict[str, np.ndarray] = self._diffnorms(tr_c, tr_b)
        tick("diffnorm")
        checks: dict = {}
        if include and t.attribution:
            points = uniform_points(s.ig_steps)
            if s.scan_points > 0:
                curve = self._scan(inp_c, inp_b, neg, q, ac, ab, s.scan_points)
                points = adaptive_points(curve, s.ig_steps)
                checks["scan"] = [round(float(v), 4) for v in curve[:, 0]]
            tick("scan")
            g = self._grads_x0(inp_c, inp_b, neg, q, ac, ab, tr_c.h_emb, points)
            dots, emb = self._contract(tr_c, tr_b, g["mid"], g["out"], g["emb"])
            one_rows, one_arrays = [rows], [arrays]
            self._add_atp(one_rows, one_arrays, [0], dots, emb, [qid])
            checks["input"] = {"x": float(g["input"][0, 0]), "enc": float(g["input"][0, 1]),
                               "pooled": float(g["input"][0, 2]), "delta_m": dm}
            del g, dots
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            tick("atp_ig")

        pr = t.pair
        meta = {
            "pair_id": t.pair_id, **{k: pr.get(k) for k in ("attribute", "tier", "group", "method", "rank", "source_id",
                                                             "seed", "text_a", "text_b", "value_a", "value_b",
                                                             "phrase_a", "phrase_b", "question_id")},
            "question": q, "answers": {"c": ac, "b": ab}, "answers_from": source,
            "lp": {"c|a_c": float(lp_c[0]), "c|a_b": float(lp_c[1]), "b|a_c": float(lp_b[0]), "b|a_b": float(lp_b[1])},
            "m_c": m_c, "m_b": m_b, "delta_m": dm, "same_answer": bool(same), "included": bool(include),
            "excluded_reason": reason, "checks": checks, "convergence": False,
            "attributed": bool(include and t.attribution), "contrast": s.contrast, "spec": None, "images": None,
            "timing_sec": timing, "batch_size": 1,
            "settings": {"step": self.step, "readout": r, "ig_steps": s.ig_steps, "scan_points": s.scan_points,
                         "min_delta_m": s.min_delta_m, "patch": False, "reader": "x0_vlm"},
        }
        return [PairResult(t.pair_id, rows, arrays, meta)]


__all__ = ["X0PairJob", "probed_velocity", "velocity_head"]
