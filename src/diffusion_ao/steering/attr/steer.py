"""Steering methods: an SD3.5 LoRA and per-block deltas over multiple blocks.

A steerer acts on SD3.5 through hooks. It holds a per-row scale r (`set_rows`) and a CFG mode (cond = conditional
branch only, both = both branches). For a CFG batch [uncond; cond] (2B rows), cond sets the scale of the unconditional
rows to 0. A B-row batch (conditional-only forward) uses r as is. `set_rows(None)` disables the effect.

| steerer | effect |
|---|---|
| `DeltaSteerer` | adds r * s_b * u_b to the image tokens of block b's output and restores the token norm (ao_opt's delta, per block) |
| `LoraSteerer` | multiplies the output of the PEFT LoRA (the lora_B output) by r |

Readers: `AoSteerObjective` (runs the step's conditional forward from block 0 with gradients and lets the AO read the
read points; with exclude_same, the read-point block's own effect is disabled and the block is re-run to produce the
read output) and `VlmSteerObjective` (x0_hat -> VAE -> VLM, two-stage backprop).
Training is `train_steer` (same procedure and RNG as `opt.train_delta`).
"""
from __future__ import annotations

import contextlib
import json
import logging
import math
import random
import re
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from ...io_retry import retry_mkdir, retry_write
from ...dm import ops
from ..forward import cond_inputs, embed_inputs, norm_preserving_add
from ..tasks import steer_seed
from .opt import _warmup, contrast, negatives

logger = logging.getLogger(__name__)

CFG_MODES = ("cond", "both")
STEER_ADAPTER = "steer"
_BLOCK_RE = re.compile(r"transformer_blocks\.(\d+)\.")


class Steerer:
    """Base hook holding the per-row scale, the CFG mode, and the set of disabled blocks (off)."""

    kind = ""

    def __init__(self, blocks: list[int], cfg: str = "cond") -> None:
        if cfg not in CFG_MODES:
            raise ValueError(f"cfg must be one of {CFG_MODES}: {cfg!r}")
        self.blocks = sorted(int(b) for b in blocks)
        self.cfg = cfg
        self.scale: torch.Tensor | None = None
        self._off: frozenset[int] = frozenset()
        self.handles: list = []

    @property
    def first_block(self) -> int:
        return self.blocks[0]

    def set_rows(self, scale) -> None:
        """Per-row scale (float, [B] tensor, or None)."""
        if scale is None:
            self.scale = None
        else:
            self.scale = torch.as_tensor(scale, dtype=torch.float32).reshape(-1)

    @contextlib.contextmanager
    def rows(self, scale):
        prev = self.scale
        self.set_rows(scale)
        try:
            yield
        finally:
            self.scale = prev

    @contextlib.contextmanager
    def off(self, blocks):
        prev = self._off
        self._off = prev | frozenset(int(b) for b in blocks)
        try:
            yield
        finally:
            self._off = prev

    def mask(self, n: int, device) -> torch.Tensor | None:
        """Scale [n] for an n-row batch (None if inactive)."""
        if self.scale is None:
            return None
        s = self.scale.to(device)
        b = s.shape[0]
        if n == b:
            return s
        if n == 2 * b:
            return torch.cat([s if self.cfg == "both" else torch.zeros_like(s), s])
        if b == 1:
            return s.expand(n)
        raise ValueError(f"batch size {n} does not match row scale size {b} (or twice that under CFG)")

    def parameters(self) -> list[torch.nn.Parameter]:
        raise NotImplementedError

    def project_(self) -> None:
        """Projection after each training step (no-op by default)."""

    def norm(self) -> float:
        return float(torch.sqrt(sum((p.detach().float() ** 2).sum() for p in self.parameters())))

    def close(self) -> None:
        for h in self.handles:
            h.remove()
        self.handles = []


class DeltaSteerer(Steerer):
    """Per-block delta_b = r * s_b * u_b (u in R^{L x D}), added norm-preservingly to the image tokens of the block output."""

    kind = "delta"

    def __init__(self, transformer, blocks: list[int], scales: list[float], rho: float, u: torch.Tensor | None = None,
                 device=None) -> None:
        super().__init__(blocks, "cond")
        n = len(transformer.transformer_blocks)
        if any(not 0 <= b < n for b in self.blocks) or len(scales) != len(self.blocks):
            raise ValueError(f"blocks {self.blocks} outside 0..{n - 1}, or scales length mismatch")
        dim = transformer.transformer_blocks[self.blocks[0]].attn.to_out[0].out_features
        dev = device if device is not None else next(transformer.parameters()).device
        self.scales = [float(s) for s in scales]
        self.rho = float(rho)
        init = torch.zeros(len(self.blocks), dim) if u is None else u.detach().float().reshape(len(self.blocks), dim)
        self.u = torch.nn.Parameter(init.to(dev), requires_grad=u is None)
        self._scale_t = torch.tensor(self.scales, dtype=torch.float32, device=dev)
        for i, b in enumerate(self.blocks):
            self.handles.append(transformer.transformer_blocks[b].register_forward_hook(self._hook(i, b)))

    def _hook(self, i: int, b: int):
        def hook(module, args, output):
            if b in self._off:
                return None
            m = self.mask(output[1].shape[0], output[1].device)
            if m is None:
                return None
            delta = m[:, None] * (self._scale_t[i] * self.u[i])[None, :]            # [n, D]
            return (output[0], norm_preserving_add(output[1], delta), *output[2:])
        return hook

    def parameters(self) -> list[torch.nn.Parameter]:
        return [self.u]

    @torch.no_grad()
    def project_(self) -> None:
        # Remove the mean component (cancelled by the next LayerNorm, as in ao_opt), then clip ||u_b|| <= rho per block
        self.u.sub_(self.u.mean(dim=1, keepdim=True))
        n = self.u.norm(dim=1, keepdim=True)
        self.u.mul_(torch.where(n > self.rho, self.rho / n.clamp_min(1e-12), torch.ones_like(n)))

    def norm(self) -> float:
        return float(self.u.detach().norm(dim=1).max())

    def gen_scale(self, gamma: float) -> float:
        """Generation strength gamma -> row scale (gamma = rho gives the training strength)."""
        return float(gamma) / self.rho

    def save(self, path: str | Path, info: dict | None = None) -> None:
        obj = {"u": self.u.detach().cpu(), "blocks": self.blocks, "scales": self.scales, "rho": self.rho,
               "info": info or {}}
        retry_write(lambda: torch.save(obj, path), Path(path))

    @classmethod
    def load(cls, transformer, path: str | Path) -> "DeltaSteerer":
        obj = torch.load(path)
        return cls(transformer, obj["blocks"], obj["scales"], obj["rho"], u=obj["u"])


class LoraSteerer(Steerer):
    """LoRA on SD3.5 attention linear layers (PEFT, blocks 0..max_block). Multiplies the lora_B output by the row scale."""

    kind = "lora"

    def __init__(self, transformer, max_block: int, cfg: str = "cond", rank: int = 16, alpha: int = 16,
                 targets: list[str] | None = None, ckpt_dir: str | Path | None = None, seed: int = 0) -> None:
        from ..lora import add_steer_lora, load_steer_lora

        super().__init__(list(range(int(max_block) + 1)), cfg)
        self.transformer = [transformer]          # not registered as an nn.Module
        self.rank, self.alpha = int(rank), int(alpha)
        self.targets = list(targets or [])
        self.max_block = int(max_block)
        if ckpt_dir is None:
            if not self.targets:
                raise ValueError("LoRA targets are empty")
            torch.manual_seed(int(seed))                  # same LoRA A init across methods and tasks
            self.params = add_steer_lora(transformer, self.rank, self.alpha, 0.0, self.targets, self.max_block,
                                         adapter_name=STEER_ADAPTER)
        else:
            conf = load_steer_lora(transformer, ckpt_dir, adapter_name=STEER_ADAPTER)
            transformer.enable_adapters()
            self.rank, self.alpha, self.targets, self.max_block = conf["r"], conf["alpha"], conf["target_modules"], \
                conf["max_block"]
            self.blocks = list(range(self.max_block + 1))
            self.params = [p for n, p in transformer.named_parameters() if "lora_" in n]
        self.b_params = [p for n, p in transformer.named_parameters() if "lora_B" in n]
        n_hooks = 0
        for name, mod in transformer.named_modules():
            lb = getattr(mod, "lora_B", None)
            if lb is None or STEER_ADAPTER not in lb:
                continue
            b = ops.block_index_from_name(name, transformer)
            if b is None:
                raise RuntimeError(f"cannot parse block index of LoRA layer: {name}")
            self.handles.append(lb[STEER_ADAPTER].register_forward_hook(self._hook(b)))
            n_hooks += 1
        if n_hooks == 0:
            raise RuntimeError("no LoRA layers found")
        self.n_layers = n_hooks

    def _hook(self, b: int):
        def hook(module, args, output):
            if b in self._off:
                return output * 0
            m = self.mask(output.shape[0], output.device)
            if m is None:
                return output * 0
            return output * m.to(output.dtype).view(-1, *([1] * (output.dim() - 1)))
        return hook

    def parameters(self) -> list[torch.nn.Parameter]:
        return list(self.params)

    def gen_scale(self, gamma: float) -> float:
        return float(gamma)

    def norm(self) -> float:
        """Norm of lora_B (initialized to 0), i.e. how far training moved it."""
        return float(torch.sqrt(sum((p.detach().float() ** 2).sum() for p in self.b_params)))

    def save(self, out_dir: str | Path, info: dict | None = None) -> None:
        from ..lora import save_steer_lora

        save_steer_lora(self.transformer[0], out_dir, self.rank, self.alpha, 0.0, self.targets, self.max_block,
                        meta={"cfg": self.cfg, "info": info or {}}, adapter_name=STEER_ADAPTER)

    def close(self) -> None:
        from ..lora import remove_steer_lora

        super().close()
        remove_steer_lora(self.transformer[0], adapter_name=STEER_ADAPTER)


# ---- readers ----------------------------------------------------------------------------------------


class AoSteerObjective:
    """Loss from the AO reading read_layers at the step. The steerer acts via hooks; `off` is set inside the block
    function so that checkpoint recomputation sees the same state."""

    name = "ao"

    def __init__(self, reader, step: int, read_layers: list[int], exclude_same: bool = True,
                 use_checkpoint: bool = True) -> None:
        self.reader = reader
        self.step = int(step)
        self.read_layers = sorted(int(x) for x in read_layers)
        self.exclude_same = bool(exclude_same)
        self.use_checkpoint = use_checkpoint

    def _call(self, steerer, blk, h, e, temb, off: tuple[int, ...]):
        def f(h, e, temb):
            with steerer.off(off):
                e2, h2 = ops.block_call(blk, h, e, temb)
            return h2, e2
        if self.use_checkpoint and torch.is_grad_enabled():
            return checkpoint(f, h, e, temb, use_reentrant=False)
        return f(h, e, temb)

    def acts(self, backend, steerer, x_t: torch.Tensor, emb: tuple) -> dict[int, torch.Tensor]:
        """Image-stream activations at read_layers {block: [B, N, D]} under the steerer's current row scale."""
        tr = backend.transformer
        t, enc, pooled = cond_inputs(backend.pipe, x_t, backend.sigmas[self.step], emb)
        last = self.read_layers[-1]
        first = min(steerer.first_block, last + 1) if steerer is not None else last + 1
        acts: dict[int, torch.Tensor] = {}
        with torch.no_grad():
            h, e, temb = embed_inputs(tr, x_t, t, enc, pooled)
        all_blocks = ops.blocks(tr)
        for i in range(last + 1):
            blk = all_blocks[i]
            ctx = torch.no_grad() if i < first else contextlib.nullcontext()
            with ctx:
                if steerer is not None and self.exclude_same and i in self.read_layers:
                    acts[i] = self._call(steerer, blk, h, e, temb, (i,))[0]
                h, e = self._call(steerer, blk, h, e, temb, ()) if steerer is not None else \
                    self._plain(blk, h, e, temb)
            if i in self.read_layers and i not in acts:
                acts[i] = h
        return acts

    @staticmethod
    def _plain(blk, h, e, temb):
        e2, h2 = ops.block_call(blk, h, e, temb)
        return h2, e2

    def _logprob(self, a: torch.Tensor, layer: int, questions: list[str], answers: list[str]) -> torch.Tensor:
        n = len(questions)
        return self.reader.logprob(a.expand(n, -1, -1), [layer] * n, questions, answers)

    def main_backward(self, backend, steerer, x_t, emb, questions, pos, neg, sign: float, weight: float) -> dict:
        with steerer.rows(1.0):
            acts = self.acts(backend, steerer, x_t, emb)
            groups = [[p, *negatives(n)] for p, n in zip(pos, neg)]
            qs = [q for q, g in zip(questions, groups) for _ in g]
            ans = [a for g in groups for a in g]
            sizes = [len(g) for g in groups]
            diff = torch.stack([sign * contrast(self._logprob(acts[r], r, qs, ans), sizes) for r in self.read_layers])
            loss = F.softplus(-diff).mean()
            (loss * weight).backward()
        return {"loss": float(loss.detach()), "p": float(torch.sigmoid(diff.detach()).mean())}

    def keep_backward(self, backend, steerer, x_t, emb, questions, answers, weight: float) -> dict:
        r = self.read_layers[-1]
        with steerer.rows(1.0):
            acts = self.acts(backend, steerer, x_t, emb)
            lp = self._logprob(acts[r], r, list(questions), list(answers))
            (-lp.mean() * weight).backward()
        return {"keep_lp": float(lp.detach().mean())}

    @torch.no_grad()
    def base_answers(self, backend, steerer, x_t, emb, questions: list[str], max_new_tokens: int
                     ) -> tuple[list[str], list[float]]:
        r = self.read_layers[-1]
        with (steerer.rows(None) if steerer is not None else contextlib.nullcontext()):
            acts = self.acts(backend, steerer, x_t, emb)
        n = len(questions)
        ans = self.reader.answers(acts[r].expand(n, -1, -1), r, list(questions), max_new_tokens)
        ans = [a if a.strip() else "?" for a in ans]
        lp = self._logprob(acts[r], r, list(questions), ans)
        return ans, [float(x) for x in lp]


class VlmSteerObjective:
    """Loss from x0_hat -> VAE -> size-matched VLM (the two-stage backprop of `vlm_grad.VlmObjective`, via steerer hooks).
    The unconditional branch (no grad) has the steerer disabled for cfg = cond and enabled for both."""

    name = "vlm"

    def __init__(self, scorer, step: int, guidance_scale: float, checkpointing: bool = True) -> None:
        self.scorer = scorer
        self.step = int(step)
        self.guidance_scale = float(guidance_scale)
        self.checkpointing = checkpointing

    def _prepare(self, backend) -> None:
        if hasattr(backend.pipe.vae, "requires_grad_"):
            backend.pipe.vae.requires_grad_(False)
        if self.checkpointing:
            for m in (backend.transformer, backend.pipe.vae):
                if hasattr(m, "enable_gradient_checkpointing") and not getattr(m, "_dao_ckpt", False):
                    m.enable_gradient_checkpointing()
                    m._dao_ckpt = True

    def _v_uncond(self, backend, steerer, x, emb) -> torch.Tensor:
        from .vectors import cond_velocity

        pe, npe, ppe, nppe = emb
        with torch.no_grad(), steerer.rows(1.0 if steerer.cfg == "both" else None):
            return cond_velocity(backend.pipe, x, backend.sigmas[self.step], (npe, npe, nppe, nppe)).float()

    def _image(self, backend, x_t, emb, v_u) -> torch.Tensor:
        from .vectors import cond_velocity
        from .vlm_grad import _decode

        sigma = backend.sigmas[self.step]
        x = x_t.to(backend.transformer.dtype)
        v_c = cond_velocity(backend.pipe, x, sigma, emb).float()
        v = v_u + self.guidance_scale * (v_c - v_u)
        x0 = x.float() - float(sigma) * v
        return _decode(backend.pipe.vae, x0)

    def _two_stage(self, backend, steerer, x_t, emb, groups) -> list[dict]:
        self._prepare(backend)
        emb = tuple(t.to(backend.transformer.dtype) for t in emb)
        x = x_t.to(backend.transformer.dtype)
        v_u = self._v_uncond(backend, steerer, x, emb)
        with steerer.rows(1.0):
            with torch.no_grad():
                img0 = self._image(backend, x, emb, v_u)
            g, infos = self.scorer.image_grad(img0, groups)
            del img0
            img = self._image(backend, x, emb, v_u)
            (img * g.to(img.dtype)).sum().backward()
        return infos

    def main_backward(self, backend, steerer, x_t, emb, questions, pos, neg, sign: float, weight: float) -> dict:
        nq = len(questions)

        def fn(lp):
            diff = sign * (lp[0] - torch.logsumexp(lp[1:], dim=0))
            loss = F.softplus(-diff)
            return loss * weight / nq, {"loss": float(loss.detach()), "p": float(torch.sigmoid(diff.detach()))}

        infos = self._two_stage(backend, steerer, x_t, emb,
                                [(q, [p, *negatives(n)], fn) for q, p, n in zip(questions, pos, neg)])
        return {"loss": sum(i["loss"] for i in infos) / nq, "p": sum(i["p"] for i in infos) / nq}

    def keep_backward(self, backend, steerer, x_t, emb, questions, answers, weight: float) -> dict:
        nq = len(questions)

        def fn(lp):
            return -lp[0] * weight / nq, {"lp": float(lp.detach()[0])}

        infos = self._two_stage(backend, steerer, x_t, emb, [(q, [a], fn) for q, a in zip(questions, answers)])
        return {"keep_lp": sum(i["lp"] for i in infos) / nq}

    @torch.no_grad()
    def base_answers(self, backend, steerer, x_t, emb, questions: list[str], max_new_tokens: int
                     ) -> tuple[list[str], list[float]]:
        self._prepare(backend)
        emb = tuple(t.to(backend.transformer.dtype) for t in emb)
        x = x_t.to(backend.transformer.dtype)
        with (steerer.rows(None) if steerer is not None else contextlib.nullcontext()):
            pe, npe, ppe, nppe = emb
            from .vectors import cond_velocity

            v_u = cond_velocity(backend.pipe, x, backend.sigmas[self.step], (npe, npe, nppe, nppe)).float()
            img = self._image(backend, x, emb, v_u)
        ans = [a if a.strip() else "?" for a in self.scorer.generate(img, list(questions), max_new_tokens)]
        cas = self.scorer.encode(img)
        lp = [float(self.scorer.row_logprobs(cas, q, [a])[0]) for q, a in zip(questions, ans)]
        return ans, lp


# ---- training -----------------------------------------------------------------------------------------


@torch.no_grad()
def live_prefix_steer(backend, steerer, emb: tuple, seed: int, step: int, active: bool) -> torch.Tensor:
    """x_step obtained by denoising steps 0..step with the steerer on (active) or off."""
    x0 = backend.initial([int(seed)])
    with steerer.rows(1.0 if active else None):
        return backend.prefix(x0, emb, step)


def keep_pool_steer(backend, objective, steerer, items: list[dict], questions: list[str], step: int,
                    max_new_tokens: int) -> list[dict]:
    """For each keep item (text, seed), the reader's answers y0 on the unsteered x_step and their mean log-likelihood."""
    out = []
    for it in items:
        emb = backend.embeds_for([it["text"]])
        x_t = live_prefix_steer(backend, steerer, emb, it["seed"], step, False)
        ans, lp = objective.base_answers(backend, steerer, x_t, emb, questions, max_new_tokens)
        out.append({**it, "answers": ans, "base_lp": lp})
    return out


def train_steer(backend, objective, steerer, *, items: list[dict], keep: list[dict], keep_questions: list[str],
                questions: list[str], pos: list[str], neg: list[str], sign: float, step: int, lr: float, steps: int,
                warmup_ratio: float, micro_batch: int, keep_weight: float, keep_per_step: int, prefix_live: bool,
                seed_key: str, log_every: int = 10, tag: str = "") -> tuple[list[dict], dict]:
    """Train steerer parameters with the same procedure and RNG as `opt.train_delta`. Returns (per-step rows, summary)."""
    params = steerer.parameters()
    opt = torch.optim.Adam(params, lr=lr)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, _warmup(int(steps * warmup_ratio)))
    rng = random.Random(f"attr-opt/{seed_key}")
    rows: list[dict] = []
    t0 = time.time()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    for it in range(steps):
        opt.zero_grad(set_to_none=True)
        batch = [items[rng.randrange(len(items))] for _ in range(micro_batch)]
        mains = []
        for k, x in enumerate(batch):
            emb = backend.embeds_for([x["text"]])
            seed = steer_seed(seed_key, "train", it, k)
            x_t = live_prefix_steer(backend, steerer, emb, seed, step, prefix_live)
            mains.append(objective.main_backward(backend, steerer, x_t, emb, questions, pos, neg, sign, 1.0 / len(batch)))
        kinfo = {}
        if keep_weight > 0 and keep:
            kp = keep[rng.randrange(len(keep))]
            qi = sorted(rng.sample(range(len(keep_questions)), min(keep_per_step, len(keep_questions))))
            emb = backend.embeds_for([kp["text"]])
            x_t = live_prefix_steer(backend, steerer, emb, kp["seed"], step, prefix_live)
            kinfo = objective.keep_backward(backend, steerer, x_t, emb, [keep_questions[j] for j in qi],
                                            [kp["answers"][j] for j in qi], keep_weight)
            kinfo["keep_drop"] = float(sum(kp["base_lp"][j] for j in qi) / len(qi) - kinfo["keep_lp"])
        grads = [p.grad for p in params if p.grad is not None]
        if not grads or not all(torch.isfinite(g).all() for g in grads):
            raise FloatingPointError(f"step {it + 1}: missing or non-finite gradient")
        gnorm = float(torch.sqrt(sum((g.float() ** 2).sum() for g in grads)))
        opt.step()
        sched.step()
        steerer.project_()
        row = {"step": it + 1, "loss": round(sum(m["loss"] for m in mains) / len(mains), 5),
               "p_target": round(sum(m["p"] for m in mains) / len(mains), 5),
               "keep_drop": round(kinfo["keep_drop"], 5) if "keep_drop" in kinfo else "",
               "u_norm": round(steerer.norm(), 6), "grad_norm": round(gnorm, 6),
               "lr": sched.get_last_lr()[0], "seconds": round(time.time() - t0, 1)}
        rows.append(row)
        if (it + 1) % log_every == 0 or it + 1 == steps:
            logger.info("[steer %s] step %d/%d loss %.4f p %.3f keep_drop %s |theta| %.4f (%.0f s)", tag or seed_key, it + 1,
                        steps, row["loss"], row["p_target"], row["keep_drop"], row["u_norm"], row["seconds"])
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
        raise FloatingPointError("steerer parameters are non-finite")
    return rows, info


# ---- save / load / generate ---------------------------------------------------------------------------


def steerer_entry(steerer, rel_path: str, info: dict | None = None) -> dict:
    """One entry of steerers.json."""
    out = {"kind": steerer.kind, "path": rel_path, "cfg": steerer.cfg, "blocks": steerer.blocks}
    if steerer.kind == "delta":
        out.update({"scales": steerer.scales, "rho": steerer.rho})
    if info:
        out["info"] = info
    return out


def load_steerer(transformer, entry: dict, run_dir: str | Path):
    """steerers.json entry -> steerer (for generation; parameters are not trained)."""
    path = Path(run_dir) / entry["path"]
    if entry["kind"] == "delta":
        return DeltaSteerer.load(transformer, path)
    if entry["kind"] == "lora":
        return LoraSteerer(transformer, 0, cfg=entry.get("cfg", "cond"), ckpt_dir=path)
    raise ValueError(f"unknown steerer kind: {entry['kind']}")


def read_steerers(run_dirs: list[str | Path]) -> dict[str, dict[str, dict]]:
    """checkpoints/steerers.json of one or more 107 runs -> {task: {"<method>@<direction>": entry (with run_dir)}}."""
    out: dict[str, dict[str, dict]] = {}
    for d in run_dirs:
        p = Path(d) / "checkpoints" / "steerers.json"
        if not p.exists():
            continue
        for task, ents in json.loads(p.read_text(encoding="utf-8")).items():
            for key, e in ents.items():
                out.setdefault(task, {})[key] = {**e, "run_dir": str(d)}
    return out


@torch.no_grad()
def generate_with_steerer(backend, steerer, texts: list[str], seeds: list[int], row_scales: list[float],
                          neg_texts: list[str | None] | None = None) -> list:
    """Full generation with the steerer applied at per-row scales (scale 0 rows equal unsteered generation)."""
    from .vectors import generate_images

    with steerer.rows(torch.tensor(row_scales, dtype=torch.float32)):
        return generate_images(backend, None, texts, seeds, None, neg_texts)


__all__ = ["AoSteerObjective", "CFG_MODES", "DeltaSteerer", "LoraSteerer", "STEER_ADAPTER", "Steerer",
           "VlmSteerObjective", "generate_with_steerer", "keep_pool_steer", "live_prefix_steer", "load_steerer",
           "read_steerers", "steerer_entry", "train_steer"]
