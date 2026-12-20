"""Block-role attribution for one prompt.

    trajectories (clean / empty prompt, same seed) -> record the forward at the attribution step -> reference answer
    (the AO's greedy answer at the clean main readout) -> readout (A) and 2x2 (m over {clean, baseline, 2 crosses} x
    readout points) -> direct-effect IG (main readout, through the AO only) -> total-effect AtP-IG (per readout point,
    interpolating inputs through blocks 0..R and the AO) -> per-component dot products -> checks (actual activation
    patching, block removal)

m is the mean log-likelihood of the reference answer, Delta m_R = m_R(clean) - m_R(baseline). All component
contributions are oriented "clean - baseline" (positive = makes the clean answer more likely).
"""
from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass, field

import numpy as np
import torch

from .ao import AoReader
from .components import OTHER_PARTS, BlockDots, block_dots, block_parts, block_total, diff_dots
from .selection import PromptItem
from .trace import (
    Inputs, Trace, denoised_outputs, patched_outputs, probed_forward, record_trace, removed_outputs, zero_probe,
)

logger = logging.getLogger(__name__)

#: CSV part column (granularity of per-block aggregation)
PARTS = ("attn.txt", "attn.img", "attn.bias", "attn2", "attn2.bias", "attn.resid", "mlp")
#: 2x2 states (condition, latent): cc = clean, bb = baseline, cb = clean condition x baseline latent,
#: bc = baseline condition x clean latent
STATES = ("cc", "bb", "cb", "bc")


@dataclass
class JobSettings:
    readouts: list[int]                 # readout points for AtP-IG and A
    main_readout: int                   # for direct IG and patching checks
    ig_steps: int                       # direct-effect IG steps (path at the readout, uniform)
    question_batch: int
    answer_max_new_tokens: int
    direct: bool = True
    patch: bool = True
    removal: bool = False
    convergence: bool = False           # also output TE with N/2 points (coarse estimate from even-indexed points)
    scan_points: int = 8                # pre-scan intervals for adaptive AtP-IG points (0 = uniform midpoint rule)
    eap_steps: int = 32                 # number of AtP-IG integration points (total effect)
    use_checkpoint: bool = True
    ao_batch: int = 32                  # batch size for no-grad AO readouts

    @property
    def last(self) -> int:
        return max([*self.readouts, self.main_readout])


@dataclass
class PromptResult:
    rows: list[dict] = field(default_factory=list)
    arrays: dict[str, np.ndarray] = field(default_factory=dict)
    meta: dict = field(default_factory=dict)


def _alphas(n: int) -> list[float]:
    return [(k + 0.5) / n for k in range(n)]


def uniform_points(n: int) -> list[tuple[float, float, float]]:
    """Uniform midpoint rule (alpha, weight, weight for the N/2 estimate). The N/2 estimate uses even points at double weight."""
    return [((k + 0.5) / n, 1.0 / n, (2.0 / n if k % 2 == 0 else 0.0)) for k in range(n)]


def adaptive_points(curve: torch.Tensor, n: int) -> list[tuple[float, float, float]]:
    """Integration points (alpha, weight, weight for the N/2 estimate) concentrated where a pre-scan m(alpha)
    ([K+1, Q], alpha = i/K) changes most.

    Along the input path (empty prompt -> clean prompt), m can jump like a switch partway. A uniform midpoint rule misses
    such intervals and the IG sum deviates from Delta m, so each interval gets at least one point and the rest are
    allocated proportionally to the per-question-normalized |Delta m| of the interval, averaged over questions
    (largest-remainder method). Within an interval: uniform midpoints, weight = width / count. The N/2 estimate uses
    only even-indexed points within each interval.
    """
    k = curve.shape[0] - 1
    if n < k:
        raise ValueError(f"{n} integration points is fewer than {k} scan intervals (each interval needs at least one)")
    var = (curve[1:] - curve[:-1]).abs().float()                  # [K, Q]
    share = (var / var.sum(0).clamp_min(1e-8)).mean(1)            # [K] (sums to 1)
    extra = n - k
    raw = share * extra
    counts = torch.floor(raw).long() + 1
    rest = n - int(counts.sum())
    if rest > 0:
        order = torch.argsort(raw - torch.floor(raw), descending=True)[:rest]
        counts[order] += 1
    pts: list[tuple[float, float, float]] = []
    width = 1.0 / k
    for i in range(k):
        c = int(counts[i])
        half = (c + 1) // 2
        for j in range(c):
            pts.append((i * width + (j + 0.5) * width / c, width / c, (width / half if j % 2 == 0 else 0.0)))
    return pts


def _chunks(n: int, size: int) -> list[slice]:
    return [slice(i, min(n, i + size)) for i in range(0, n, max(1, size))]


def length_batches(idx: list[int], lengths: list[int], size: int) -> list[list[int]]:
    """Sort question indices idx by length (chars of question + answer) and split into chunks of size. AO inputs are
    padded to the batch maximum, so long answers (e.g. detailed_description) are kept apart from short ones."""
    order = sorted(idx, key=lambda j: (lengths[j], j))
    size = max(1, size)
    return [order[i:i + size] for i in range(0, len(order), size)]


class PromptJob:
    """Per-prompt job. backend is `steering.train.DiffusionBackend` (embeddings of the empty baseline prompt are precomputed too)."""

    def __init__(self, backend, reader: AoReader, questions: list[tuple[str, str]], step: int,
                 settings: JobSettings, baseline_prompt: str = "", eap_qids: set[str] | None = None) -> None:
        self.backend = backend
        self.reader = reader
        self.qids = [q for q, _ in questions]
        self.qtexts = [t for _, t in questions]
        # questions that get AtP-IG (total effect; None = all). Exploratory questions get only A, direct effect and patching
        self.eap_idx = [j for j, q in enumerate(self.qids) if eap_qids is None or q in eap_qids]
        self.step = int(step)
        self.s = settings
        self.baseline_prompt = baseline_prompt
        self.tr = backend.transformer
        self.blocks = self.tr.transformer_blocks
        if self.s.last >= len(self.blocks):
            raise ValueError(f"readout {self.s.last} exceeds the number of blocks {len(self.blocks)}")

    # ---- states ------------------------------------------------------------------------

    def _states(self, item: PromptItem) -> tuple[Inputs, Inputs]:
        b = self.backend
        emb_c = b.embeds_for([item.text])
        emb_b = b.embeds_for([self.baseline_prompt])
        x0 = b.initial([int(item.seed)])
        xc = b.prefix(x0, emb_c, self.step)
        xb = b.prefix(x0, emb_b, self.step)
        sigma = b.sigmas[self.step]
        return Inputs.from_state(b.pipe, xc, sigma, emb_c), Inputs.from_state(b.pipe, xb, sigma, emb_b)

    # ---- AO readout (no grad) -------------------------------------------------------------

    @torch.no_grad()
    def _read_many(self, acts: list[torch.Tensor], layers: list[int], answers: list[str]) -> torch.Tensor:
        """Read acts[i] ([1, N, D]) with all questions. Returns [len(acts), Q]."""
        q = len(self.qids)
        flat_acts, flat_layers, flat_q, flat_a = [], [], [], []
        for a, layer in zip(acts, layers):
            for j in range(q):
                flat_acts.append(a)
                flat_layers.append(layer)
                flat_q.append(self.qtexts[j])
                flat_a.append(answers[j])
        out = []
        for sl in _chunks(len(flat_acts), self.s.ao_batch):
            stacked = torch.cat(flat_acts[sl], dim=0)
            out.append(self.reader.logprob(stacked, flat_layers[sl], flat_q[sl], flat_a[sl]).detach())
        return torch.cat(out).view(len(acts), q)

    # ---- direct-effect IG -----------------------------------------------------------------------

    def _direct_grad(self, h_c: torch.Tensor, h_b: torch.Tensor, layer: int, answers: list[str],
                     idx: list[int]) -> torch.Tensor:
        """Gradient ḡ averaged along the straight path at the readout [Qc, N, D] (fp32; rows are questions in idx)."""
        qn = len(idx)
        qt, qa = [self.qtexts[j] for j in idx], [answers[j] for j in idx]
        acc = None
        for a in _alphas(self.s.ig_steps):
            acts = (h_b + a * (h_c - h_b)).expand(qn, -1, -1).clone().requires_grad_(True)
            m = self.reader.logprob(acts, [layer] * qn, qt, qa)
            (g,) = torch.autograd.grad(m.sum(), acts)
            acc = g.float() if acc is None else acc + g.float()
        return acc / self.s.ig_steps

    # ---- total-effect AtP-IG --------------------------------------------------------------------

    @torch.no_grad()
    def _scan(self, inp_c: Inputs, inp_b: Inputs, readout: int, answers: list[str], idx: list[int], k: int
              ) -> torch.Tensor:
        """m(alpha) along the input path, alpha = i/k (no-grad forward). Returns [k+1, Qc]."""
        qn = len(idx)
        qt, qa = [self.qtexts[j] for j in idx], [answers[j] for j in idx]
        out = []
        for i in range(k + 1):
            u = inp_b.lerp(inp_c, i / k).expand(qn)
            h = probed_forward(self.tr, u, readout, use_checkpoint=False)
            out.append(self.reader.logprob(h, [readout] * qn, qt, qa).float())
        return torch.stack(out)

    def _eap_grads(self, inp_c: Inputs, inp_b: Inputs, readout: int, answers: list[str], idx: list[int],
                   like: torch.Tensor, points: list[tuple[float, float, float]] | None = None) -> dict:
        """Interpolate inputs, run blocks 0..R and the AO, and average the gradients at the sites.

        Returns {"emb": [Qc,N,D], "mid": [..]*(R+1), "out": [..]*(R+1), "input": [Qc, 3]} (plus "half_*" if
        convergence). "input" holds <u^c - u^b, ḡ_u> for (x, enc, pooled), used to check IG completeness.
        """
        qn = len(idx)
        qt, qa = [self.qtexts[j] for j in idx], [answers[j] for j in idx]
        points = points if points is not None else uniform_points(self.s.eap_steps)
        conv = self.s.convergence
        sites = ["emb"] + [f"mid{l}" for l in range(readout + 1)] + [f"out{l}" for l in range(readout + 1)]
        acc = {s: None for s in sites}
        acc_half = {s: None for s in sites} if conv else None
        inp_acc = torch.zeros(qn, 3, device=like.device)
        d_x = (inp_c.x - inp_b.x).float()
        d_enc = (inp_c.enc - inp_b.enc).float()
        d_pool = (inp_c.pooled - inp_b.pooled).float()
        for a, w, w_half in points:
            u = inp_b.lerp(inp_c, a)
            x = u.x.expand(qn, *u.x.shape[1:]).clone().requires_grad_(True)
            enc = u.enc.expand(qn, *u.enc.shape[1:]).clone().requires_grad_(True)
            pooled = u.pooled.expand(qn, *u.pooled.shape[1:]).clone().requires_grad_(True)
            uq = Inputs(x=x, t=u.t.expand(qn), enc=enc, pooled=pooled)
            emb_p = zero_probe(like, qn)
            mids = [zero_probe(like, qn) for _ in range(readout + 1)]
            outs = [zero_probe(like, qn) for _ in range(readout + 1)]
            h_r = probed_forward(self.tr, uq, readout, emb_p, mids, outs, use_checkpoint=self.s.use_checkpoint)
            m = self.reader.logprob(h_r, [readout] * qn, qt, qa)
            leaves = [emb_p, *mids, *outs, x, enc, pooled]
            grads = torch.autograd.grad(m.sum(), leaves)
            g_sites = grads[:len(sites)]
            gx, genc, gpool = grads[len(sites):]
            for s, g in zip(sites, g_sites):
                g = g.float()
                acc[s] = g * w if acc[s] is None else acc[s] + g * w
                if conv and w_half > 0:
                    acc_half[s] = g * w_half if acc_half[s] is None else acc_half[s] + g * w_half
            inp_acc[:, 0] += w * (gx.float() * d_x).flatten(1).sum(1)
            inp_acc[:, 1] += w * (genc.float() * d_enc).flatten(1).sum(1)
            inp_acc[:, 2] += w * (gpool.float() * d_pool).flatten(1).sum(1)
            del grads, g_sites, leaves, h_r, m
        out: dict = {"emb": acc["emb"],
                     "mid": [acc[f"mid{l}"] for l in range(readout + 1)],
                     "out": [acc[f"out{l}"] for l in range(readout + 1)],
                     "input": inp_acc}
        if conv:
            out["half_emb"] = acc_half["emb"]
            out["half_mid"] = [acc_half[f"mid{l}"] for l in range(readout + 1)]
            out["half_out"] = [acc_half[f"out{l}"] for l in range(readout + 1)]
        return out

    # ---- component dot products -------------------------------------------------------------------------

    def _contract(self, tr_c: Trace, tr_b: Trace, readout: int, g_mid: list[torch.Tensor],
                  g_out: list[torch.Tensor], g_emb: torch.Tensor) -> tuple[list[BlockDots], torch.Tensor]:
        """Component contributions (clean - baseline) of blocks 0..R and the emb contribution [Qc]."""
        dots: list[BlockDots] = []
        for layer in range(readout + 1):
            blk = self.blocks[layer]
            pc = block_parts(blk, *tr_c.inputs[layer], tr_c.temb, tr_c.outputs[layer])
            pb = block_parts(blk, *tr_b.inputs[layer], tr_b.temb, tr_b.outputs[layer])
            dots.append(diff_dots(block_dots(pc, blk, g_mid[layer], g_out[layer]),
                                  block_dots(pb, blk, g_mid[layer], g_out[layer])))
            del pc, pb
        emb = ((tr_c.h_emb.float() - tr_b.h_emb.float()) * g_emb.float()).sum(dim=(1, 2))
        return dots, emb

    # ---- one prompt ------------------------------------------------------------------------

    def run(self, item: PromptItem, answers: dict[str, str] | None = None) -> PromptResult:
        s = self.s
        t0 = time.time()
        timing: dict[str, float] = {}

        def tick(name: str) -> None:
            nonlocal t0
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            timing[name] = round(time.time() - t0, 3)
            t0 = time.time()

        inp_c, inp_b = self._states(item)
        tr_c = record_trace(self.tr, inp_c, s.last)
        tr_b = record_trace(self.tr, inp_b, s.last)
        cross_cb = record_trace(self.tr, Inputs(x=inp_b.x, t=inp_c.t, enc=inp_c.enc, pooled=inp_c.pooled),
                                max(s.readouts))
        cross_bc = record_trace(self.tr, Inputs(x=inp_c.x, t=inp_b.t, enc=inp_b.enc, pooled=inp_b.pooled),
                                max(s.readouts))
        tick("trajectory")

        q = len(self.qids)
        main = s.main_readout
        if answers is None:
            got = self.reader.answers(tr_c.h(main).expand(q, -1, -1), main, self.qtexts, s.answer_max_new_tokens)
            answers = dict(zip(self.qids, got))
        ans = [answers[qid] for qid in self.qids]
        tick("answers")

        # A and 2x2: m over {state} x readout points
        traces = {"cc": tr_c, "bb": tr_b, "cb": cross_cb, "bc": cross_bc}
        keys = [(st, r) for st in STATES for r in s.readouts]
        m_tab = self._read_many([traces[st].h(r) for st, r in keys], [r for _, r in keys], ans)
        m_of = {key: m_tab[i] for i, key in enumerate(keys)}
        del cross_cb, cross_bc, traces
        rows: list[dict] = []
        for (st, r), vals in m_of.items():
            for j, qid in enumerate(self.qids):
                rows.append({"kind": "readout", "q_id": qid, "R": r, "state": st, "block": "", "part": "",
                             "value": float(vals[j])})
        dm = {r: (m_of[("cc", r)] - m_of[("bb", r)]) for r in s.readouts}
        if main not in dm:
            m_main = self._read_many([tr_c.h(main), tr_b.h(main)], [main, main], ans)
            dm[main] = m_main[0] - m_main[1]
            m_of[("cc", main)] = m_main[0]
        tick("readout")

        arrays: dict[str, np.ndarray] = {}
        checks: dict = {"direct": {}, "eap_input": {}}
        like = tr_c.h_emb

        def add_block_rows(kind: str, r: int, dots: list[BlockDots], emb: torch.Tensor, idx: list[int]) -> None:
            for layer, d in enumerate(dots):
                attn_txt = d.attn[..., 0].sum(-1)
                attn_img = d.attn[..., 1].sum(-1)
                attn2 = d.attn2.sum(-1) if d.attn2 is not None else torch.zeros_like(attn_txt)
                vals = {"attn.txt": attn_txt, "attn.img": attn_img, "attn.bias": d.other[:, 0],
                        "attn2": attn2, "attn2.bias": d.other[:, 1], "attn.resid": d.other[:, 2],
                        "mlp": d.other[:, 3]}
                for part in PARTS:
                    v = vals[part]
                    for jj, j in enumerate(idx):
                        rows.append({"kind": kind, "q_id": self.qids[j], "R": r, "state": "", "block": layer,
                                     "part": part, "value": float(v[jj])})
            for jj, j in enumerate(idx):
                rows.append({"kind": kind, "q_id": self.qids[j], "R": r, "state": "", "block": -1, "part": "emb",
                             "value": float(emb[jj])})

        def fill_arrays(prefix: str, r: int, dots: list[BlockDots], emb: torch.Tensor, idx: list[int]) -> None:
            # rows of questions not computed (exploratory questions without AtP-IG) stay NaN
            n_blocks = r + 1
            heads = dots[0].attn.shape[1]
            n2 = sum(1 for d in dots if d.attn2 is not None)
            k_attn, k_attn2, k_other, k_emb = (f"{prefix}_attn", f"{prefix}_attn2", f"{prefix}_other", f"{prefix}_emb")
            if k_attn not in arrays:
                arrays[k_attn] = np.full((q, n_blocks, heads, 2), np.nan, dtype=np.float32)
                arrays[k_attn2] = np.full((q, n2, heads), np.nan, dtype=np.float32)
                arrays[k_other] = np.full((q, n_blocks, len(OTHER_PARTS)), np.nan, dtype=np.float32)
                arrays[k_emb] = np.full((q,), np.nan, dtype=np.float32)
            for layer, d in enumerate(dots):
                arrays[k_attn][idx, layer] = d.attn.cpu().numpy()
                if d.attn2 is not None:
                    arrays[k_attn2][idx, layer] = d.attn2.cpu().numpy()
                arrays[k_other][idx, layer] = d.other.cpu().numpy()
            arrays[k_emb][idx] = emb.cpu().numpy()

        lengths = [len(self.qtexts[j]) + len(ans[j]) for j in range(q)]

        # direct effect (main readout, through the AO only)
        if s.direct:
            h_c, h_b = tr_c.h(main), tr_b.h(main)
            for idx in length_batches(list(range(q)), lengths, s.question_batch):
                g = self._direct_grad(h_c, h_b, main, ans, idx)
                g_list = [g] * (main + 1)
                dots, emb = self._contract(tr_c, tr_b, main, g_list, g_list, g)
                add_block_rows("de", main, dots, emb, idx)
                fill_arrays(f"de_R{main}", main, dots, emb, idx)
                ig_dot = ((h_c.float() - h_b.float()) * g).sum(dim=(1, 2))
                comp_sum = torch.stack([block_total(d) for d in dots]).sum(0) + emb
                for jj, j in enumerate(idx):
                    checks["direct"][self.qids[j]] = {"ig_dot": float(ig_dot[jj]), "components": float(comp_sum[jj]),
                                                      "delta_m": float(dm[main][j])}
                del g, g_list
            tick("direct_ig")

        # total effect (AtP-IG per readout point, deepest first)
        checks["eap_scan"] = {}
        for r in sorted(s.readouts, reverse=True):
            checks["eap_input"][str(r)] = {}
            checks["eap_scan"][str(r)] = {}
            for idx in length_batches(self.eap_idx, lengths, s.question_batch):
                points = None
                if s.scan_points > 0:
                    curve = self._scan(inp_c, inp_b, r, ans, idx, s.scan_points)
                    points = adaptive_points(curve, s.eap_steps)
                    for jj, j in enumerate(idx):
                        checks["eap_scan"][str(r)][self.qids[j]] = [round(float(v), 4) for v in curve[:, jj]]
                g = self._eap_grads(inp_c, inp_b, r, ans, idx, like, points)
                dots, emb = self._contract(tr_c, tr_b, r, g["mid"], g["out"], g["emb"])
                add_block_rows("te", r, dots, emb, idx)
                fill_arrays(f"te_R{r}", r, dots, emb, idx)
                if s.convergence:
                    hd, he = self._contract(tr_c, tr_b, r, g["half_mid"], g["half_out"], g["half_emb"])
                    for layer, d in enumerate(hd):
                        tot = block_total(d)
                        for jj, j in enumerate(idx):
                            rows.append({"kind": "te_half", "q_id": self.qids[j], "R": r, "state": "",
                                         "block": layer, "part": "block", "value": float(tot[jj])})
                    for jj, j in enumerate(idx):
                        rows.append({"kind": "te_half", "q_id": self.qids[j], "R": r, "state": "", "block": -1,
                                     "part": "emb", "value": float(he[jj])})
                for jj, j in enumerate(idx):
                    checks["eap_input"][str(r)][self.qids[j]] = {
                        "x": float(g["input"][jj, 0]), "enc": float(g["input"][jj, 1]),
                        "pooled": float(g["input"][jj, 2]), "delta_m": float(dm[r][j])}
                del g
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            tick(f"eap_R{r}")

        # check: actual activation patching (main readout)
        if s.patch:
            # both directions: noising (replace block l's write with the baseline's in the clean state: necessity) and
            # denoising (insert the clean write into the baseline state: creating contribution, matching AtP-IG).
            # Both are oriented "clean - baseline" (positive = supports the clean answer)
            acts_d, acts_t, acts_n, layers = [], [], [], []
            for layer in range(main + 1):
                acts_d.append(tr_c.h(main) - tr_c.write(layer) + tr_b.write(layer))
                acts_t.append(patched_outputs(self.tr, tr_c, tr_b, layer, main, [main])[main])
                acts_n.append(denoised_outputs(self.tr, tr_c, tr_b, layer, main, [main])[main])
                layers.append(main)
            md = self._read_many(acts_d, layers, ans)
            mt = self._read_many(acts_t, layers, ans)
            mn = self._read_many(acts_n, layers, ans)
            clean_m = m_of[("cc", main)]
            base_m = m_of[("bb", main)] if ("bb", main) in m_of else clean_m - dm[main]
            for layer in range(main + 1):
                for j, qid in enumerate(self.qids):
                    rows.append({"kind": "patch_direct", "q_id": qid, "R": main, "state": "", "block": layer,
                                 "part": "block", "value": float(clean_m[j] - md[layer, j])})
                    rows.append({"kind": "patch_total", "q_id": qid, "R": main, "state": "", "block": layer,
                                 "part": "block", "value": float(clean_m[j] - mt[layer, j])})
                    rows.append({"kind": "patch_denoise", "q_id": qid, "R": main, "state": "", "block": layer,
                                 "part": "block", "value": float(mn[layer, j] - base_m[j])})
            tick("patch")

        # removal check: block removal
        if s.removal:
            acts, layers, keys2 = [], [], []
            for layer in range(max(s.readouts) + 1):
                keep = [r for r in s.readouts if r >= layer]
                got = removed_outputs(self.tr, tr_c, layer, max(s.readouts), keep)
                for r in keep:
                    acts.append(got[r])
                    layers.append(r)
                    keys2.append((layer, r))
            mr = self._read_many(acts, layers, ans)
            for i, (layer, r) in enumerate(keys2):
                for j, qid in enumerate(self.qids):
                    rows.append({"kind": "removal", "q_id": qid, "R": r, "state": "", "block": layer,
                                 "part": "block", "value": float(m_of[("cc", r)][j] - mr[i, j])})
            tick("removal")

        meta = {
            "prompt_id": item.id, "text": item.text, "seed": int(item.seed), "answers": answers,
            "questions": list(self.qids),                      # row order of the npz arrays
            "delta_m": {str(r): {qid: float(dm[r][j]) for j, qid in enumerate(self.qids)} for r in dm},
            "checks": checks, "timing_sec": timing,
            "settings": {"readouts": s.readouts, "main_readout": main, "ig_steps": s.ig_steps,
                         "scan_points": s.scan_points, "eap_steps": s.eap_steps,
                         "eap_questions": [self.qids[j] for j in self.eap_idx],
                         "direct": s.direct, "patch": s.patch, "removal": s.removal, "convergence": s.convergence},
        }
        if any(not math.isfinite(float(r["value"])) for r in rows):
            logger.warning("[%s] contains non-finite values", item.id)
        return PromptResult(rows=rows, arrays=arrays, meta=meta)


__all__ = ["JobSettings", "PARTS", "PromptJob", "PromptResult", "STATES", "length_batches"]
