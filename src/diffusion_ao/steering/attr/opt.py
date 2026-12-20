"""107: optimize delta with the AO (or size-matched VLM) loss.

delta = s * u (u in R^D, initialized to 0, projected to ||u|| <= rho) is added norm-preservingly to the image tokens of
block inject_layer's output (`forward.norm_preserving_add`). One step:
  for each of micro_batch main items (build prompt x fresh seed):
    denoise steps 0..(read step - 1) with the current delta (prefix: live, no grad) -> x_t
    -> reader loss (per task question, softplus of the mean log-likelihood difference between short answers a+ and
       a-; logsumexp over multiple a-)
    -> backward per item
  + one keep item: negative log-likelihood of answers y0 computed beforehand without delta (one-sample KL
    approximation) -> backward
  -> Adam -> remove the mean component -> project to ||u|| <= rho
Readers (objective): `AoObjective` (the AO reads the step's block) and `vlm_grad.VlmObjective` (x0_hat -> VAE -> VLM).
Both provide main_backward / keep_backward / base_answers; gradients accumulate in u through delta (= u * s).
"""
from __future__ import annotations

import logging
import math
import random
import time

import torch
import torch.nn.functional as F

from ..forward import read_activations
from ..tasks import steer_seed
from .vectors import RowDeltaInjector

logger = logging.getLogger(__name__)


def negatives(neg) -> list[str]:
    """Task a- (a string, or a list / tuple of contrasts) -> list."""
    return [neg] if isinstance(neg, str) else list(neg)


def contrast(lp: torch.Tensor, sizes: list[int]) -> torch.Tensor:
    """Split lp into [a+, a-...] groups and return lp(a+) - logsumexp lp(a-) (lp(a+) - lp(a-) for a single a-)."""
    out, i = [], 0
    for n in sizes:
        out.append(lp[i] - torch.logsumexp(lp[i + 1:i + n], dim=0))
        i += n
    return torch.stack(out)


class AoObjective:
    """Loss from the AO reading block `read_layer` at the step (mean log-likelihood of `block_roles.ao.AoReader`)."""

    name = "ao"

    def __init__(self, reader, step: int, read_layer: int, inject_layer: int) -> None:
        self.reader = reader
        self.step = int(step)
        self.read_layer = int(read_layer)
        self.inject_layer = int(inject_layer)

    def _acts(self, backend, x_t: torch.Tensor, emb: tuple, delta: torch.Tensor | None) -> torch.Tensor:
        sigma = backend.sigmas[self.step]
        if delta is None:
            acts = read_activations(backend.pipe, x_t, sigma, emb, [self.read_layer], mode="none")
        else:
            acts = read_activations(backend.pipe, x_t, sigma, emb, [self.read_layer], mode="vector",
                                    inject=(self.inject_layer, "img", delta), use_checkpoint=True,
                                    norm_preserve=True)
        return acts[self.read_layer]["img"]

    def _logprob(self, acts: torch.Tensor, questions: list[str], answers: list[str]) -> torch.Tensor:
        n = len(questions)
        return self.reader.logprob(acts.expand(n, -1, -1), [self.read_layer] * n, questions, answers)

    def main_backward(self, backend, x_t, emb, delta, questions, pos, neg, sign: float, weight: float) -> dict:
        acts = self._acts(backend, x_t, emb, delta)
        groups = [[p, *negatives(n)] for p, n in zip(pos, neg)]
        qs = [q for q, g in zip(questions, groups) for _ in g]
        lp = self._logprob(acts, qs, [a for g in groups for a in g])
        diff = sign * contrast(lp, [len(g) for g in groups])
        loss = F.softplus(-diff).mean()
        (loss * weight).backward()
        return {"loss": float(loss.detach()), "p": float(torch.sigmoid(diff.detach()).mean())}

    def keep_backward(self, backend, x_t, emb, delta, questions, answers, weight: float) -> dict:
        acts = self._acts(backend, x_t, emb, delta)
        lp = self._logprob(acts, list(questions), list(answers))
        (-lp.mean() * weight).backward()
        return {"keep_lp": float(lp.detach().mean())}

    @torch.no_grad()
    def base_answers(self, backend, x_t, emb, questions: list[str], max_new_tokens: int
                     ) -> tuple[list[str], list[float]]:
        acts = self._acts(backend, x_t, emb, None)
        n = len(questions)
        ans = self.reader.answers(acts.expand(n, -1, -1), self.read_layer, list(questions), max_new_tokens)
        ans = [a if a.strip() else "?" for a in ans]
        lp = self._logprob(acts, list(questions), ans)
        return ans, [float(x) for x in lp]


@torch.no_grad()
def live_prefix(backend, injector: RowDeltaInjector | None, emb: tuple, seed: int, step: int,
                delta: torch.Tensor | None) -> torch.Tensor:
    """x_step from denoising steps 0..step with delta ([1, D]; None: not added) on the conditional branch."""
    x0 = backend.initial([int(seed)])
    if injector is None:
        if delta is not None:
            raise ValueError("an injector is required to add delta")
        return backend.prefix(x0, emb, step)
    injector.set(None if delta is None else delta.detach().reshape(1, -1))
    try:
        return backend.prefix(x0, emb, step)
    finally:
        injector.set(None)


def keep_pool(backend, objective, injector: RowDeltaInjector | None, items: list[dict], questions: list[str],
              step: int, max_new_tokens: int) -> list[dict]:
    """For each keep item (text, seed), the reader's answers y0 on x_step without delta and their mean log-likelihood."""
    out = []
    for it in items:
        emb = backend.embeds_for([it["text"]])
        x_t = live_prefix(backend, injector, emb, it["seed"], step, None)
        ans, lp = objective.base_answers(backend, x_t, emb, questions, max_new_tokens)
        out.append({**it, "answers": ans, "base_lp": lp})
    return out


def _warmup(warm: int):
    return lambda s: min(1.0, (s + 1) / warm) if warm > 0 else 1.0


def train_delta(backend, objective, *, items: list[dict], keep: list[dict], keep_questions: list[str],
                questions: list[str], pos: list[str], neg: list[str], sign: float, scale: float, step: int,
                inject_layer: int, ocfg, seed_key: str, max_steps: int | None = None,
                log_every: int = 10, tag: str = "") -> tuple[torch.Tensor, list[dict], dict]:
    """Training loop. Returns (u [D] (raw parameter), per-step rows, summary).

    items / keep are {text, seed} (keep is the keep_pool output with answers and base_lp). sign is +1 for add and -1
    for remove (the loss increases sign * (lp(pos) - lp(neg))). For the same seed_key (task/direction), the order of
    prompts, seeds and keep items is identical regardless of the reader (so ao_opt, ao_opt_untrained and vlm_opt are
    compared under the same conditions).
    """
    tr = backend.transformer
    dim = tr.transformer_blocks[inject_layer].attn.to_out[0].out_features
    steps = int(max_steps or ocfg.steps)
    u = torch.zeros(1, dim, device=backend.device, dtype=torch.float32, requires_grad=True)
    opt = torch.optim.Adam([u], lr=ocfg.lr)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, _warmup(int(steps * ocfg.warmup_ratio)))
    injector = RowDeltaInjector(tr, inject_layer, norm_preserve=True)
    rng = random.Random(f"attr-opt/{seed_key}")
    rows: list[dict] = []
    t0 = time.time()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    try:
        for it in range(steps):
            opt.zero_grad(set_to_none=True)
            batch = [items[rng.randrange(len(items))] for _ in range(ocfg.micro_batch)]
            mains = []
            for k, x in enumerate(batch):
                emb = backend.embeds_for([x["text"]])
                seed = steer_seed(seed_key, "train", it, k)
                x_t = live_prefix(backend, injector, emb, seed, step, u * scale if ocfg.prefix_live else None)
                mains.append(objective.main_backward(backend, x_t, emb, u * scale, questions, pos, neg, sign,
                                                     1.0 / len(batch)))
            kinfo = {}
            if ocfg.keep_weight > 0 and keep:
                kp = keep[rng.randrange(len(keep))]
                qi = sorted(rng.sample(range(len(keep_questions)), min(ocfg.keep_per_step, len(keep_questions))))
                emb = backend.embeds_for([kp["text"]])
                x_t = live_prefix(backend, injector, emb, kp["seed"], step, u * scale if ocfg.prefix_live else None)
                kinfo = objective.keep_backward(backend, x_t, emb, u * scale, [keep_questions[j] for j in qi],
                                                [kp["answers"][j] for j in qi], ocfg.keep_weight)
                kinfo["keep_drop"] = float(sum(kp["base_lp"][j] for j in qi) / len(qi) - kinfo["keep_lp"])
            if u.grad is None or not torch.isfinite(u.grad).all():
                raise FloatingPointError(f"step {it + 1}: gradient of u is missing or non-finite")
            gnorm = float(u.grad.norm())
            opt.step()
            sched.step()
            with torch.no_grad():
                # The mean component is cancelled by SD3.5's next LayerNorm and has no effect on the image (also
                # removed by center_unit at generation). The AO reads through RMSNorm and would see it, so remove it
                # during training too, keeping delta identical between training and generation.
                u.sub_(u.mean())
                n = u.norm()
                if n > ocfg.rho:
                    u.mul_(ocfg.rho / n)
            row = {"step": it + 1, "loss": round(sum(m["loss"] for m in mains) / len(mains), 5),
                   "p_target": round(sum(m["p"] for m in mains) / len(mains), 5),
                   "keep_drop": round(kinfo["keep_drop"], 5) if "keep_drop" in kinfo else "",
                   "u_norm": round(float(u.detach().norm()), 6), "grad_norm": round(gnorm, 6),
                   "lr": sched.get_last_lr()[0], "seconds": round(time.time() - t0, 1)}
            rows.append(row)
            if (it + 1) % log_every == 0 or it + 1 == steps:
                logger.info("[opt %s] step %d/%d loss %.4f p %.3f keep_drop %s |u| %.4f (%.0f s)", tag or seed_key, it + 1,
                            steps, row["loss"], row["p_target"], row["keep_drop"], row["u_norm"], row["seconds"])
    finally:
        injector.close()
    k = max(1, len(rows) // 10)
    first, last = rows[:k], rows[-k:]

    def mean(rs, key):
        v = [r[key] for r in rs if r[key] != ""]
        return round(sum(v) / len(v), 4) if v else None

    info = {"steps": steps, "loss_first": mean(first, "loss"), "loss_last": mean(last, "loss"),
            "p_first": mean(first, "p_target"), "p_last": mean(last, "p_target"),
            "keep_drop_last": mean(last, "keep_drop"), "u_norm": rows[-1]["u_norm"] if rows else 0.0,
            "seconds": round(time.time() - t0, 1),
            "peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 1) if torch.cuda.is_available() else None}
    if not math.isfinite(info["u_norm"]):
        raise FloatingPointError("u is non-finite")
    return u.detach().flatten().cpu(), rows, info


__all__ = ["AoObjective", "keep_pool", "live_prefix", "train_delta"]
