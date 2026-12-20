"""Per-pair processing for 97. Pairs are processed in batches of `pair_batch`.

97 runs in two passes (`scripts/97_pair_attribution.py`). Pass 1 computes only answers, dM, exclusion, specificity
and final images for every pair (`PairTask.attribution=False`); once `pair_batch` aggregated pairs have accumulated,
pass 2 reruns them with the same answers for AtP-IG and patching (states are rebuilt, so AtP-IG batches stay full
even when many pairs are excluded).

    state (x_6 from p_a over steps 0-5; shared: the contrast uses the same x_6 / own: the contrast's x_6 comes from p_b)
    -> record the step-6 forward up to block R -> answers a_c, a_b (the AO's greedy answers at block R)
    -> measure l for 2 states x 2 answers: M(h) = l(a_c | h) - l(a_b | h), dM = M(h_c) - M(h_b)
    -> exclusion (same answer / dM < min_delta_m) -> AtP-IG (per component; interpolate the text condition, and x
       for own, from contrast to original)
    -> activation patching (per block, denoising / noising) -> specificity (all questions) -> final images (subset)

Component split, gradient sites and the AtP-IG computation follow `block_roles`. All values are oriented as
"original - contrast" (positive = makes the original answer a_c more likely than the contrast answer a_b).
"""
from __future__ import annotations

import logging
import math
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from ..block_roles.ao import AoReader
from ..block_roles.attribution import PARTS, adaptive_points, uniform_points
from ..dm import ops
from ..block_roles.components import OTHER_PARTS, BlockDots, block_dots, block_parts, block_total, diff_dots
from ..block_roles.trace import (
    Inputs, Trace, denoised_outputs, patched_outputs, probed_forward, record_trace, zero_probe,
)
from ..config import MINIMAL_PAIRS_CONTRASTS
from ..io_retry import retry_mkdir, retry_write

logger = logging.getLogger(__name__)

#: final image names: a = p_a from x_6 / b6 = p_b from x_6 (text switched at step 6) / b0 = p_b from step 0.
#: For AO steps other than 6 the name stays b6 (= text switched at the AO step); the directory differs (`final_image_root`)
IMAGE_NAMES = ("a", "b6", "b0")
#: legacy layout: step-6 AO final images live in `<subdir>/<pairs_name>/`. Other steps change b6, so they go to
#: `<subdir>/<pairs_name>_t<step>/` to avoid mixing them up with the step-6 images
LEGACY_IMAGE_STEP = 6


def normalize_answer(s: str) -> str:
    """Normalize for answer comparison (lowercase, strip punctuation and whitespace)."""
    return re.sub(r"[\W_]+", "", str(s).lower())


def same_answer(a: str, b: str) -> bool:
    return normalize_answer(a) == normalize_answer(b)


@dataclass
class PairSettings:
    readout: int
    ig_steps: int
    scan_points: int
    answer_max_new_tokens: int
    min_delta_m: float
    contrast: str = "shared"
    patch: bool = True
    use_checkpoint: bool = True
    ao_batch: int = 32

    def __post_init__(self) -> None:
        if self.contrast not in MINIMAL_PAIRS_CONTRASTS:
            raise ValueError(f"contrast must be one of {MINIMAL_PAIRS_CONTRASTS}: {self.contrast!r}")


@dataclass
class PairTask:
    pair: dict                                # one line of pairs.jsonl
    question: str                             # attribute question
    convergence: bool = False                 # also output the N/2-point estimate
    specificity: bool = False                 # measure likelihood differences on all questions
    final: bool = False                       # generate final images
    answers: tuple[str, str] | None = None    # reference answers (a_c, a_b) (untrained / pass 2; None = generate)
    include: bool | None = None               # aggregated or not (None = decided by the exclusion rule)
    attribution: bool = True                  # run AtP-IG and patching on aggregated pairs (False = pass-1 screening)

    @property
    def pair_id(self) -> str:
        return str(self.pair["pair_id"])


@dataclass
class PairResult:
    pair_id: str
    rows: list[dict] = field(default_factory=list)
    arrays: dict[str, np.ndarray] = field(default_factory=dict)
    meta: dict = field(default_factory=dict)


# ---- row selection --------------------------------------------------------------------------


def _rows(t: torch.Tensor | None, idx: list[int]) -> torch.Tensor | None:
    if t is None:
        return None
    return t[torch.as_tensor(idx, device=t.device)]


def take_inputs(inp: Inputs, idx: list[int]) -> Inputs:
    return Inputs(x=_rows(inp.x, idx), t=_rows(inp.t, idx), enc=_rows(inp.enc, idx), pooled=_rows(inp.pooled, idx))


def take_trace(tr: Trace, idx: list[int]) -> Trace:
    return Trace(h_emb=_rows(tr.h_emb, idx), temb=_rows(tr.temb, idx),
                 inputs=[(_rows(h, idx), _rows(e, idx)) for h, e in tr.inputs],
                 outputs=[_rows(h, idx) for h in tr.outputs])


def take_embeds(emb: tuple, idx: list[int]) -> tuple:
    return tuple(_rows(t, idx) for t in emb)


def final_image_root(data_root: str | Path, subdir: str, pairs_name: str, step: int) -> Path:
    base = Path(data_root) / subdir
    return base / (pairs_name if int(step) == LEGACY_IMAGE_STEP else f"{pairs_name}_t{int(step)}")


def image_dir(root: str | Path, pair_id: str) -> Path:
    return Path(root) / pair_id.replace("/", "_").replace(":", "_")


def images_done(root: str | Path, pair_id: str) -> bool:
    d = image_dir(root, pair_id)
    return all((d / f"{n}.png").exists() for n in IMAGE_NAMES)


class PairJob:
    """Processes a batch of pairs. backend is a `steering.train.DiffusionBackend` (with embeddings of both prompts of
    each pair precomputed).

    spec_questions: (question id, question text) used for specificity. image_root: directory for final images
    (`<data_root>/<final_check.subdir>/<pairs_name>/`; None = no final images).
    """

    def __init__(self, backend, reader: AoReader, step: int, settings: PairSettings,
                 spec_questions: list[tuple[str, str]] | None = None, image_root: str | Path | None = None) -> None:
        self.backend = backend
        self.reader = reader
        self.step = int(step)
        self.s = settings
        self.spec_questions = list(spec_questions or [])
        self.image_root = Path(image_root) if image_root is not None else None
        self.tr = backend.transformer
        self.blocks = ops.blocks(self.tr)
        if self.s.readout >= len(self.blocks):
            raise ValueError(f"readout block {self.s.readout} exceeds the number of blocks {len(self.blocks)}")

    # ---- states ----------------------------------------------------------------------------

    def _states(self, tasks: list[PairTask]):
        b = self.backend
        dt = self.tr.dtype                     # embeddings come in the text-encoder dtype; match the transformer (e.g. fp32)
        emb_a = tuple(t.to(dt) for t in b.embeds_for([t.pair["text_a"] for t in tasks]))
        emb_b = tuple(t.to(dt) for t in b.embeds_for([t.pair["text_b"] for t in tasks]))
        x0 = b.initial([int(t.pair["seed"]) for t in tasks]).to(dt)
        xa = b.prefix(x0, emb_a, self.step)
        xb = b.prefix(x0, emb_b, self.step) if self.s.contrast == "own" else xa
        sigma = b.sigmas[self.step]
        inp_c = Inputs.from_state(b.pipe, xa, sigma, emb_a)
        inp_b = Inputs.from_state(b.pipe, xb, sigma, emb_b)
        return inp_c, inp_b, (x0, xa, emb_a, emb_b)

    # ---- AO readout (no grad) ------------------------------------------------------------------

    @torch.no_grad()
    def _lp(self, acts: torch.Tensor, questions: list[str], answers: list[str]) -> torch.Tensor:
        """l(answers[i] | acts[i]) [B] (in chunks of ao_batch)."""
        out = []
        r = self.s.readout
        for i in range(0, acts.shape[0], self.s.ao_batch):
            sl = slice(i, i + self.s.ao_batch)
            n = acts[sl].shape[0]
            out.append(self.reader.logprob(acts[sl], [r] * n, questions[sl], answers[sl]).float())
        return torch.cat(out)

    @torch.no_grad()
    def _metric(self, acts: torch.Tensor, questions: list[str], ac: list[str], ab: list[str]) -> torch.Tensor:
        """M(acts[i]) = l(ac[i] | acts[i]) - l(ab[i] | acts[i]) ([K])."""
        k = acts.shape[0]
        lp = self._lp(torch.cat([acts, acts]), questions + questions, ac + ab)
        return lp[:k] - lp[k:]

    def _metric_grad(self, h: torch.Tensor, questions: list[str], ac: list[str], ab: list[str]) -> torch.Tensor:
        """M [K] with grad (AO batch is 2K)."""
        k = h.shape[0]
        r = self.s.readout
        lp = self.reader.logprob(torch.cat([h, h]), [r] * (2 * k), questions + questions, ac + ab)
        return lp[:k] - lp[k:]

    # ---- AtP-IG ----------------------------------------------------------------------------

    @torch.no_grad()
    def _scan(self, inp_c: Inputs, inp_b: Inputs, qs: list[str], ac: list[str], ab: list[str], k: int) -> torch.Tensor:
        """M(alpha) along the input path, alpha = i/k. Returns [k+1, P]."""
        out = []
        for i in range(k + 1):
            h = probed_forward(self.tr, inp_b.lerp(inp_c, i / k), self.s.readout, use_checkpoint=False)
            out.append(self._metric(h, qs, ac, ab))
        return torch.stack(out)

    def _grads(self, inp_c: Inputs, inp_b: Inputs, qs: list[str], ac: list[str], ab: list[str], like: torch.Tensor,
               points: list[tuple[float, float, float]], half: bool) -> dict:
        """Interpolate the inputs, run blocks 0..R and the AO, and average the site gradients (as in `block_roles`,
        with M as the metric).

        Returns {"emb", "mid": [..], "out": [..], "input": [P, 3] (<du, mean g_u> for x, enc, pooled), plus "half_*" if half}."""
        r = self.s.readout
        p = inp_c.x.shape[0]
        sites = ["emb"] + [f"mid{l}" for l in range(r + 1)] + [f"out{l}" for l in range(r + 1)]
        acc = {s: None for s in sites}
        acc_half = {s: None for s in sites} if half else None
        inp_acc = torch.zeros(p, 3, device=like.device)
        d_x = (inp_c.x - inp_b.x).float()
        d_enc = (inp_c.enc - inp_b.enc).float()
        d_pool = (inp_c.pooled - inp_b.pooled).float()
        for a, w, w_half in points:
            u = inp_b.lerp(inp_c, a)
            x = u.x.clone().requires_grad_(True)
            enc = u.enc.clone().requires_grad_(True)
            pooled = u.pooled.clone().requires_grad_(True)
            uq = Inputs(x=x, t=u.t, enc=enc, pooled=pooled)
            emb_p = zero_probe(like, p)
            mids = [zero_probe(like, p) for _ in range(r + 1)]
            outs = [zero_probe(like, p) for _ in range(r + 1)]
            h_r = probed_forward(self.tr, uq, r, emb_p, mids, outs, use_checkpoint=self.s.use_checkpoint)
            m = self._metric_grad(h_r, qs, ac, ab)
            leaves = [emb_p, *mids, *outs, x, enc, pooled]
            # allow_unused: FLUX.2 has no pooled embedding (its zero placeholder is not in the graph)
            grads = [torch.zeros_like(lf) if g is None else g
                     for lf, g in zip(leaves, torch.autograd.grad(m.sum(), leaves, allow_unused=True))]
            for s, g in zip(sites, grads[:len(sites)]):
                g = g.float()
                acc[s] = g * w if acc[s] is None else acc[s] + g * w
                if half and w_half > 0:
                    acc_half[s] = g * w_half if acc_half[s] is None else acc_half[s] + g * w_half
            gx, genc, gpool = grads[len(sites):]
            inp_acc[:, 0] += w * (gx.float() * d_x).flatten(1).sum(1)
            inp_acc[:, 1] += w * (genc.float() * d_enc).flatten(1).sum(1)
            inp_acc[:, 2] += w * (gpool.float() * d_pool).flatten(1).sum(1)
            del grads, leaves, h_r, m
        out: dict = {"emb": acc["emb"], "mid": [acc[f"mid{l}"] for l in range(r + 1)],
                     "out": [acc[f"out{l}"] for l in range(r + 1)], "input": inp_acc}
        if half:
            out["half_emb"] = acc_half["emb"]
            out["half_mid"] = [acc_half[f"mid{l}"] for l in range(r + 1)]
            out["half_out"] = [acc_half[f"out{l}"] for l in range(r + 1)]
        return out

    def _contract(self, tr_c: Trace, tr_b: Trace, g_mid: list[torch.Tensor], g_out: list[torch.Tensor],
                  g_emb: torch.Tensor) -> tuple[list[BlockDots], torch.Tensor]:
        """AtP-IG of the components of blocks 0..R ((original - contrast) write x averaged gradient; rows are pairs)
        and the emb contribution [P]."""
        dots: list[BlockDots] = []
        for layer in range(self.s.readout + 1):
            blk = self.blocks[layer]
            pc = block_parts(blk, *tr_c.inputs[layer], tr_c.temb, tr_c.outputs[layer])
            pb = block_parts(blk, *tr_b.inputs[layer], tr_b.temb, tr_b.outputs[layer])
            dots.append(diff_dots(block_dots(pc, blk, g_mid[layer], g_out[layer]),
                                  block_dots(pb, blk, g_mid[layer], g_out[layer])))
            del pc, pb
        emb = ((tr_c.h_emb.float() - tr_b.h_emb.float()) * g_emb.float()).sum(dim=(1, 2))
        return dots, emb

    # ---- final images ----------------------------------------------------------------------

    @torch.no_grad()
    def _final_images(self, tasks: list[PairTask], idx: list[int], x0: torch.Tensor, xa: torch.Tensor,
                      emb_a: tuple, emb_b: tuple) -> dict[str, dict[str, str]]:
        from ..activations.x0_decode import decode_latents_to_images
        from ..steering.forward import denoise

        b = self.backend
        todo = [i for i in idx if not images_done(self.image_root, tasks[i].pair_id)]
        made: dict[str, dict[str, str]] = {}
        if todo:
            ea, eb = take_embeds(emb_a, todo), take_embeds(emb_b, todo)
            starts = {"a": (_rows(xa, todo), ea, self.step), "b6": (_rows(xa, todo), eb, self.step),
                      "b0": (_rows(x0, todo), eb, 0)}
            for name, (x, emb, start) in starts.items():
                x_end = denoise(b.pipe, x, b.sigmas, emb, b.guidance_scale, start=start)
                for i, im in zip(todo, decode_latents_to_images(b.pipe.vae, x_end)):
                    d = image_dir(self.image_root, tasks[i].pair_id)
                    path = d / f"{name}.png"
                    retry_mkdir(d)
                    retry_write(lambda im=im, path=path: im.save(path), path)
        for i in idx:
            d = image_dir(self.image_root, tasks[i].pair_id)
            made[tasks[i].pair_id] = {n: str(d / f"{n}.png") for n in IMAGE_NAMES}
        return made

    # ---- one batch -------------------------------------------------------------------------

    def run(self, tasks: list[PairTask]) -> list[PairResult]:
        s = self.s
        r = s.readout
        p = len(tasks)
        t0 = time.time()
        timing: dict[str, float] = {}

        def tick(name: str) -> None:
            nonlocal t0
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            timing[name] = round(time.time() - t0, 3)
            t0 = time.time()

        inp_c, inp_b, (x0, xa, emb_a, emb_b) = self._states(tasks)
        tr_c = record_trace(self.tr, inp_c, r)
        tr_b = record_trace(self.tr, inp_b, r)
        h_c, h_b = tr_c.h(r), tr_b.h(r)
        tick("states")

        qs = [t.question for t in tasks]
        if all(t.answers is not None for t in tasks):
            ac = [t.answers[0] for t in tasks]
            ab = [t.answers[1] for t in tasks]
            source = "reference"
        else:
            got = self.reader.answers(torch.cat([h_c, h_b]), r, qs + qs, s.answer_max_new_tokens)
            ac, ab = got[:p], got[p:]
            source = "self"
        tick("answers")

        # l for 2 states x 2 answers, ordered (c, a_c), (c, a_b), (b, a_c), (b, a_b)
        lp = self._lp(torch.cat([h_c, h_c, h_b, h_b]), qs * 4, ac + ab + ac + ab).view(4, p)
        m_c, m_b = lp[0] - lp[1], lp[2] - lp[3]
        dm = m_c - m_b
        same = [same_answer(a, b) for a, b in zip(ac, ab)]
        include, reasons = [], []
        for i, t in enumerate(tasks):
            if t.include is not None:
                include.append(bool(t.include))
                reasons.append(None if t.include else "reference_excluded")
            elif same[i]:
                include.append(False)
                reasons.append("same_answer")
            elif float(dm[i]) < s.min_delta_m:
                include.append(False)
                reasons.append("small_delta_m")
            else:
                include.append(True)
                reasons.append(None)
        tick("readout")

        rows: list[list[dict]] = [[] for _ in tasks]
        arrays: list[dict[str, np.ndarray]] = [{} for _ in tasks]
        checks: list[dict] = [{} for _ in tasks]
        for i in range(p):
            for si, st in enumerate(("c", "b")):
                for ai, an in enumerate(("c", "b")):
                    rows[i].append({"kind": "readout", "q_id": tasks[i].pair["question_id"], "state": st, "answer": an,
                                    "block": "", "part": "", "value": float(lp[2 * si + ai, i])})

        idx = [i for i in range(p) if include[i] and tasks[i].attribution]
        if idx:
            sub_c, sub_b = take_inputs(inp_c, idx), take_inputs(inp_b, idx)
            tc, tb = (tr_c, tr_b) if len(idx) == p else (take_trace(tr_c, idx), take_trace(tr_b, idx))
            q_s, ac_s, ab_s = [qs[i] for i in idx], [ac[i] for i in idx], [ab[i] for i in idx]
            points = uniform_points(s.ig_steps)
            if s.scan_points > 0:
                curve = self._scan(sub_c, sub_b, q_s, ac_s, ab_s, s.scan_points)
                points = adaptive_points(curve, s.ig_steps)
                for jj, i in enumerate(idx):
                    checks[i]["scan"] = [round(float(v), 4) for v in curve[:, jj]]
            half = any(tasks[i].convergence for i in idx)
            g = self._grads(sub_c, sub_b, q_s, ac_s, ab_s, tc.h_emb, points, half)
            dots, emb = self._contract(tc, tb, g["mid"], g["out"], g["emb"])
            self._add_atp(rows, arrays, idx, dots, emb, [tasks[i].pair["question_id"] for i in idx])
            for jj, i in enumerate(idx):
                checks[i]["input"] = {"x": float(g["input"][jj, 0]), "enc": float(g["input"][jj, 1]),
                                      "pooled": float(g["input"][jj, 2]), "delta_m": float(dm[i])}
            if half:
                hd, he = self._contract(tc, tb, g["half_mid"], g["half_out"], g["half_emb"])
                for layer, d in enumerate(hd):
                    tot = block_total(d)
                    for jj, i in enumerate(idx):
                        if tasks[i].convergence:
                            rows[i].append({"kind": "atp_ig_half", "q_id": tasks[i].pair["question_id"], "state": "",
                                            "answer": "", "block": layer, "part": "block", "value": float(tot[jj])})
                for jj, i in enumerate(idx):
                    if tasks[i].convergence:
                        rows[i].append({"kind": "atp_ig_half", "q_id": tasks[i].pair["question_id"], "state": "",
                                        "answer": "", "block": -1, "part": "emb", "value": float(he[jj])})
            del g, dots
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            tick("atp_ig")

            if s.patch:
                acts_d, acts_n = [], []
                for layer in range(r + 1):
                    acts_d.append(denoised_outputs(self.tr, tc, tb, layer, r, [r])[r])
                    acts_n.append(patched_outputs(self.tr, tc, tb, layer, r, [r])[r])
                k = len(idx)
                stacked = torch.cat(acts_d + acts_n)
                mm = self._metric(stacked, q_s * (2 * (r + 1)), ac_s * (2 * (r + 1)), ab_s * (2 * (r + 1)))
                mm = mm.view(2, r + 1, k)
                del stacked, acts_d, acts_n
                for jj, i in enumerate(idx):
                    for layer in range(r + 1):
                        qid = tasks[i].pair["question_id"]
                        rows[i].append({"kind": "patch_denoise", "q_id": qid, "state": "", "answer": "", "block": layer,
                                        "part": "block", "value": float(mm[0, layer, jj] - m_b[i])})
                        rows[i].append({"kind": "patch_noise", "q_id": qid, "state": "", "answer": "", "block": layer,
                                        "part": "block", "value": float(m_c[i] - mm[1, layer, jj])})
                tick("patch")

        spec: dict[int, dict] = {}
        sidx = [i for i in range(p) if tasks[i].specificity and self.spec_questions]
        if sidx:
            nq = len(self.spec_questions)
            q_texts = [qt for _, qt in self.spec_questions]
            acts = torch.cat([h_c[i:i + 1].expand(nq, -1, -1) for i in sidx])
            qs_all = q_texts * len(sidx)
            answers: list[str] = []
            for st in range(0, acts.shape[0], s.ao_batch):
                answers += self.reader.answers(acts[st:st + s.ao_batch], r, qs_all[st:st + s.ao_batch],
                                               s.answer_max_new_tokens)
            acts_b = torch.cat([h_b[i:i + 1].expand(nq, -1, -1) for i in sidx])
            lp_c = self._lp(acts, qs_all, answers)
            lp_b = self._lp(acts_b, qs_all, answers)
            del acts, acts_b
            for jj, i in enumerate(sidx):
                spec[i] = {}
                for qi, (qid, _qt) in enumerate(self.spec_questions):
                    k = jj * nq + qi
                    d = float(lp_c[k] - lp_b[k])
                    spec[i][qid] = {"answer": answers[k], "lp_c": float(lp_c[k]), "lp_b": float(lp_b[k]), "d": d}
                    rows[i].append({"kind": "spec", "q_id": qid, "state": "", "answer": "", "block": "", "part": "",
                                    "value": d})
            tick("specificity")

        images: dict[str, dict[str, str]] = {}
        fidx = [i for i in range(p) if tasks[i].final and self.image_root is not None]
        if fidx:
            images = self._final_images(tasks, fidx, x0, xa, emb_a, emb_b)
            tick("final_images")

        out = []
        for i, t in enumerate(tasks):
            pr = t.pair
            meta = {
                "pair_id": t.pair_id, **{k: pr.get(k) for k in ("attribute", "tier", "group", "method", "rank",
                                                                 "source_id", "seed", "text_a", "text_b", "value_a",
                                                                 "value_b", "phrase_a", "phrase_b", "question_id")},
                "question": t.question, "answers": {"c": ac[i], "b": ab[i]}, "answers_from": source,
                "lp": {"c|a_c": float(lp[0, i]), "c|a_b": float(lp[1, i]), "b|a_c": float(lp[2, i]),
                       "b|a_b": float(lp[3, i])},
                "m_c": float(m_c[i]), "m_b": float(m_b[i]), "delta_m": float(dm[i]), "same_answer": bool(same[i]),
                "included": bool(include[i]), "excluded_reason": reasons[i], "checks": checks[i],
                "convergence": bool(t.convergence and i in idx), "attributed": i in idx, "contrast": s.contrast,
                "spec": spec.get(i), "images": images.get(t.pair_id),
                "timing_sec": timing, "batch_size": p,
                "settings": {"step": self.step, "readout": r, "ig_steps": s.ig_steps, "scan_points": s.scan_points,
                             "min_delta_m": s.min_delta_m, "patch": s.patch},
            }
            if any(not math.isfinite(float(x["value"])) for x in rows[i]):
                logger.warning("[%s] contains non-finite values", t.pair_id)

            out.append(PairResult(t.pair_id, rows[i], arrays[i], meta))
        return out

    def _add_atp(self, rows: list[list[dict]], arrays: list[dict], idx: list[int], dots: list[BlockDots],
                 emb: torch.Tensor, qids: list[str]) -> None:
        heads = dots[0].attn.shape[1]
        n2 = sum(1 for d in dots if d.attn2 is not None)
        for jj, i in enumerate(idx):
            arrays[i]["atp_attn"] = np.stack([d.attn[jj].cpu().numpy() for d in dots]).astype(np.float32)
            arrays[i]["atp_attn2"] = (np.stack([d.attn2[jj].cpu().numpy() for d in dots if d.attn2 is not None])
                                      .astype(np.float32) if n2 else np.zeros((0, heads), np.float32))
            arrays[i]["atp_other"] = np.stack([d.other[jj].cpu().numpy() for d in dots]).astype(np.float32)
            arrays[i]["atp_emb"] = np.array([float(emb[jj])], dtype=np.float32)
        for layer, d in enumerate(dots):
            attn_txt = d.attn[..., 0].sum(-1)
            attn_img = d.attn[..., 1].sum(-1)
            attn2 = d.attn2.sum(-1) if d.attn2 is not None else torch.zeros_like(attn_txt)
            vals = {"attn.txt": attn_txt, "attn.img": attn_img, "attn.bias": d.other[:, 0], "attn2": attn2,
                    "attn2.bias": d.other[:, 1], "attn.resid": d.other[:, 2], "mlp": d.other[:, 3]}
            for part in PARTS:
                v = vals[part]
                for jj, i in enumerate(idx):
                    rows[i].append({"kind": "atp_ig", "q_id": qids[jj], "state": "", "answer": "", "block": layer,
                                    "part": part, "value": float(v[jj])})
        for jj, i in enumerate(idx):
            rows[i].append({"kind": "atp_ig", "q_id": qids[jj], "state": "", "answer": "", "block": -1, "part": "emb",
                            "value": float(emb[jj])})


__all__ = ["IMAGE_NAMES", "OTHER_PARTS", "PairJob", "PairResult", "PairSettings", "PairTask", "image_dir",
           "images_done", "normalize_answer", "same_answer", "take_embeds", "take_inputs", "take_trace"]
