"""GPU parts of 101-103: target answers, vector construction, and generation with per-row deltas.

Every vector is a single direction ([D], unit length) added to the image stream of block `inject_layer`'s output,
with strength delta = alpha * s * u (s = mean image-token norm of that block at step `step`, measured on the build
prompts). At inference it is added at every step, to the CFG conditional branch only.

- ao: for each (build prompt p without the phrase, question q) pair, differentiate
  L = l_AO(target | a, q) - l_AO(contrast | a, q) w.r.t. a delta = 0 added at the block (a is the readout at block
  `read_layer` at the step; x_t is the prefix without the phrase). Gradients are normalized, averaged over all pairs,
  and normalized again. Target/contrast are the AO's own answers on readouts of p with the positive / negative phrase.
- diffmean: generate the positive- and negative-phrase prompts with the same seed for steps 0..step, average the
  difference of the block's image-stream activations over tokens and steps, then over prompts (unit length).
- random: unit-length Gaussian vector from a seed.
"""
from __future__ import annotations

import logging
import time
import zlib

import numpy as np
import torch

from ...dm import ops
from ..forward import denoise, norm_preserving_add, read_activations

logger = logging.getLogger(__name__)


def cond_velocity(pipe, x: torch.Tensor, sigma, embeds: tuple) -> torch.Tensor:
    """Velocity of the conditional branch only (differentiable; `activations.sampler.predict_velocity` is no_grad)."""
    if ops.is_flux2(pipe.transformer):
        return ops.cond_velocity(pipe, x, sigma, embeds)
    pe, _npe, ppe, _nppe = embeds
    b = x.shape[0]
    st = sigma if isinstance(sigma, torch.Tensor) else torch.tensor(float(sigma))
    t = (st.to(torch.float32) * pipe.scheduler.config.num_train_timesteps).to(x.device).expand(b)
    enc = pe if pe.shape[0] == b else pe.expand(b, *pe.shape[1:])
    pooled = ppe if ppe.shape[0] == b else ppe.expand(b, *ppe.shape[1:])
    return pipe.transformer(hidden_states=x, timestep=t, encoder_hidden_states=enc, pooled_projections=pooled,
                            return_dict=False)[0]


class RowDeltaInjector:
    """Adds per-row deltas [B, D] to the image stream of a block output, CFG conditional branch only (a zero row is a
    no-op).

    With norm_preserve, each token's norm is restored after adding (`norm_preserving_add`; rows with delta = 0 are
    unchanged).
    """

    def __init__(self, transformer, layer: int, norm_preserve: bool = False) -> None:
        n = ops.n_blocks(transformer)
        if not (0 <= layer < n):
            raise ValueError(f"block index does not exist: {layer} (0..{n - 1})")
        self.layer = int(layer)
        self.norm_preserve = bool(norm_preserve)
        self.deltas: torch.Tensor | None = None
        self.calls = 0
        self._handle = ops.register_img_hook(transformer, layer, self._add_img)

    def set(self, deltas: torch.Tensor | None) -> None:
        self.deltas = None if deltas is None else deltas.detach()

    def _add_img(self, hid):
        if self.deltas is None:
            return None
        b = self.deltas.shape[0]
        if self.norm_preserve:
            d = self.deltas.to(device=hid.device)
            add = norm_preserving_add
        else:
            d = self.deltas.to(device=hid.device, dtype=hid.dtype)[:, None, :]
            add = torch.add
        if hid.shape[0] == 2 * b:
            hid = torch.cat([hid[:b], add(hid[b:], d)], dim=0)
        elif hid.shape[0] == b:
            hid = add(hid, d)
        else:
            raise ValueError(f"batch size {hid.shape[0]} does not match delta rows {b} (or twice that under CFG)")
        self.calls += 1
        return hid

    def close(self) -> None:
        self._handle.remove()


def _with_negative(backend, emb: tuple, neg_texts: list[str | None]) -> tuple:
    """For rows with a negative prompt, replace the unconditional embeddings with that prompt's."""
    if not any(neg_texts):
        return emb
    pe, npe, ppe, nppe = emb
    npe, nppe = npe.clone(), nppe.clone()
    for i, t in enumerate(neg_texts):
        if t:
            e = backend.embeds_for([t])
            npe[i:i + 1] = e[0].to(npe.dtype)
            nppe[i:i + 1] = e[2].to(nppe.dtype)
    return pe, npe, ppe, nppe


@torch.no_grad()
def generate_images(backend, injector: RowDeltaInjector | None, texts: list[str], seeds: list[int],
                    deltas: torch.Tensor | None = None, neg_texts: list[str | None] | None = None,
                    decode_batch: int = 8, controller=None) -> list:
    """Full generation. deltas is [B, D] (None: nothing added); neg_texts are per-row negative prompts.
    controller (`SteerController`) switches LoRA etc. per step (delayed start in 106)."""
    from ...activations.x0_decode import decode_latents_to_images

    tr = backend.transformer
    emb = tuple(t.to(tr.dtype) for t in backend.embeds_for(texts))
    emb = _with_negative(backend, emb, neg_texts or [None] * len(texts))
    x0 = backend.initial([int(s) for s in seeds]).to(tr.dtype)
    if injector is not None:
        injector.set(deltas)
    try:
        x_end = denoise(backend.pipe, x0, backend.sigmas, emb, backend.guidance_scale, controller=controller)
    finally:
        if injector is not None:
            injector.set(None)
    images = []
    for i in range(0, x_end.shape[0], decode_batch):
        images += decode_latents_to_images(backend.pipe.vae, x_end[i:i + decode_batch])
    return images


@torch.no_grad()
def step_acts(backend, texts: list[str], seeds: list[int], step: int, layers: list[int]) -> dict[int, torch.Tensor]:
    """Image-stream activations of the step's conditional forward {layer: [B, N, D]} (x_t is the prefix of the given text)."""
    emb = backend.embeds_for(texts)
    x_t = backend.prefix(backend.initial([int(s) for s in seeds]), emb, step)
    acts = read_activations(backend.pipe, x_t, backend.sigmas[step], emb, layers, mode="none")
    return {l: acts[l]["img"] for l in layers}


@torch.no_grad()
def block_scales(backend, texts: list[str], seeds: list[int], step: int, layers: list[int], batch: int = 8
                 ) -> dict[int, float]:
    """Mean image-token norm per block (same formula as `block_scale`, for several blocks in one forward)."""
    norms: dict[int, list] = {l: [] for l in layers}
    for i in range(0, len(texts), batch):
        acts = step_acts(backend, texts[i:i + batch], seeds[i:i + batch], step, list(layers))
        for l in layers:
            norms[l].append(acts[l].float().norm(dim=-1).mean(dim=-1).cpu())
    return {l: float(torch.cat(v).mean()) for l, v in norms.items()}


@torch.no_grad()
def block_scale(backend, texts: list[str], seeds: list[int], step: int, layer: int, batch: int = 8) -> float:
    """Mean image-token norm of the block (the unit of delta strength)."""
    norms = []
    for i in range(0, len(texts), batch):
        a = step_acts(backend, texts[i:i + batch], seeds[i:i + batch], step, [layer])[layer]
        norms.append(a.float().norm(dim=-1).mean(dim=-1).cpu())
    return float(torch.cat(norms).mean())


@torch.no_grad()
def target_answers(backend, reader, task, items: list[dict], step: int, layer: int, max_new_tokens: int
                   ) -> list[dict]:
    """Per build prompt, the AO's answers (per question) on readouts of the positive- and negative-phrase prompts."""
    qs = list(task.questions)
    out = []
    for it in items:
        texts = [task.pos_of(it), task.neg_of(it)]
        acts = step_acts(backend, texts, [it["seed"]] * 2, step, [layer])[layer]
        rep = torch.cat([acts[0:1].expand(len(qs), -1, -1), acts[1:2].expand(len(qs), -1, -1)])
        ans = reader.answers(rep, layer, qs + qs, max_new_tokens)
        out.append({**it, "qa": [{"question": q, "target": ans[j], "contrast": ans[len(qs) + j]}
                                 for j, q in enumerate(qs)]})
    return out


def _auc(pos: np.ndarray, neg: np.ndarray) -> float:
    """P(pos > neg) + 0.5 P(pos = neg) (Mann-Whitney)."""
    gt = (pos[:, None] > neg[None, :]).mean()
    eq = (pos[:, None] == neg[None, :]).mean()
    return float(gt + 0.5 * eq)


@torch.no_grad()
def answer_auc(backend, reader, task, items: list[dict], step: int, layer: int) -> dict:
    """Gate 0: whether the AO distinguishes presence vs absence of the attribute.

    For each build prompt, on the step activations of the attribute prompt (pos_of) and the opposite prompt (neg_of),
    compute m = log p(a+) - logsumexp log p(a-) per question and return the AUC of pos m vs neg m (per question, mean).
    """
    from .opt import contrast, negatives

    qs = list(task.questions)
    groups = [[p, *negatives(n)] for p, n in task.answers]
    if len(groups) != len(qs):
        raise ValueError(f"[{task.name}] missing per-question short answers (answers)")
    sizes = [len(g) for g in groups]
    flat_q = [q for q, g in zip(qs, groups) for _ in g]
    flat_a = [a for g in groups for a in g]
    m_pos, m_neg = [], []
    for it in items:
        acts = step_acts(backend, [task.pos_of(it), task.neg_of(it)], [int(it["seed"])] * 2, step, [layer])[layer]
        for k, store in ((0, m_pos), (1, m_neg)):
            lp = reader.logprob(acts[k:k + 1].expand(len(flat_q), -1, -1), [layer] * len(flat_q), flat_q, flat_a)
            store.append(contrast(lp.float(), sizes).cpu().numpy())
    mp, mn = np.stack(m_pos), np.stack(m_neg)            # [prompt, question]
    auc = [_auc(mp[:, j], mn[:, j]) for j in range(len(qs))]
    return {"questions": qs, "auc": [round(a, 4) for a in auc], "auc_mean": round(float(np.mean(auc)), 4),
            "n": len(items), "margin_pos": [round(float(x), 3) for x in mp.mean(0)],
            "margin_neg": [round(float(x), 3) for x in mn.mean(0)]}


def ao_gradient_vector(backend, reader, items: list[dict], step: int, inject_layer: int, read_layer: int
                       ) -> tuple[torch.Tensor, dict]:
    """The ao vector. items is the output of target_answers (pairs with identical target and contrast are skipped)."""
    tr = backend.transformer
    d = ops.hidden_dim(tr)
    sigma = backend.sigmas[step]
    grads, norms, skipped = [], [], 0
    t0 = time.time()
    for it in items:
        pairs = [qa for qa in it["qa"] if qa["target"].strip() and qa["target"].strip() != qa["contrast"].strip()]
        skipped += len(it["qa"]) - len(pairs)
        if not pairs:
            continue
        emb = backend.embeds_for([it["text"]])
        with torch.no_grad():
            x_t = backend.prefix(backend.initial([int(it["seed"])]), emb, step)
        delta = torch.zeros(1, d, device=x_t.device, dtype=torch.float32, requires_grad=True)
        acts = read_activations(backend.pipe, x_t, sigma, emb, [read_layer], mode="vector",
                                inject=(inject_layer, "img", delta), use_checkpoint=False)[read_layer]["img"]
        for qa in pairs:
            lp = reader.logprob(torch.cat([acts, acts]), [read_layer, read_layer], [qa["question"]] * 2,
                                [qa["target"], qa["contrast"]])
            (g,) = torch.autograd.grad(lp[0] - lp[1], delta, retain_graph=True)
            g = g.flatten().float()
            n = float(g.norm())
            if n > 0 and np.isfinite(n):
                grads.append((g / n).cpu())
                norms.append(n)
        del acts, delta
    if not grads:
        raise RuntimeError("no gradient was obtained (target and contrast answers are all identical)")
    g = torch.stack(grads)
    v = g.mean(0)
    v = v / v.norm()
    cos = (g @ v).numpy()
    info = {"pairs": len(grads), "skipped_same_answer": skipped, "grad_norm_median": float(np.median(norms)),
            "cos_to_mean_median": float(np.median(cos)), "cos_to_mean_q10": float(np.percentile(cos, 10)),
            "seconds": round(time.time() - t0, 1)}
    logger.info("[ao vector] %s", info)
    return v, info


@torch.no_grad()
def diffmean_vector(backend, task, items: list[dict], step: int, layer: int) -> tuple[torch.Tensor, dict]:
    """The diffmean vector (token-mean of the block's image stream over steps 0..step, conditional branch)."""
    tr = backend.transformer
    caught: list[torch.Tensor] = []

    def hook(hid):
        half = hid.shape[0] // 2 if backend.do_cfg else 0
        caught.append(hid[half:].float().mean(dim=1).cpu())

    h = ops.register_img_hook(tr, layer, hook)
    diffs = []
    try:
        for it in items:
            texts = [task.pos_of(it), task.neg_of(it)]
            emb = backend.embeds_for(texts)
            caught.clear()
            backend.prefix(backend.initial([int(it["seed"])] * 2), emb, step + 1)
            m = torch.stack(caught).mean(0)           # [2, D]
            diffs.append(m[0] - m[1])
    finally:
        h.remove()
    v = torch.stack(diffs).mean(0)
    norm = float(v.norm())
    cos = (torch.stack(diffs) @ (v / norm)) / torch.stack(diffs).norm(dim=-1)
    return v / norm, {"prompts": len(diffs), "mean_diff_norm": norm, "cos_to_mean_median": float(cos.median())}


def center_unit(v: torch.Tensor) -> torch.Tensor:
    """Remove the constant component (mean over dimensions) and normalize. The next block's LayerNorm subtracts the
    per-token mean, so that component has no effect (keeps the norm-based strength alpha comparable across methods)."""
    v = v.float().flatten()
    v = v - v.mean()
    return v / v.norm()


def pick_vector(task_vecs: dict, method: str, direction: str) -> tuple[torch.Tensor, float] | None:
    """(vector, sign) to use for a direction from the task's vectors. Prefers `<method>@<direction>` (107, trained for
    that direction); otherwise uses `<method>` with + for add and - for remove. None if neither exists."""
    v = task_vecs.get(f"{method}@{direction}")
    if v is not None:
        return v, 1.0
    v = task_vecs.get(method)
    if v is not None:
        return v, (1.0 if direction == "add" else -1.0)
    return None


def random_vector(dim: int, seed: int, name: str) -> torch.Tensor:
    g = torch.Generator().manual_seed(int(seed) * 1_000_003 + zlib.crc32(name.encode("utf-8")))
    v = torch.randn(dim, generator=g)
    return v / v.norm()


__all__ = ["RowDeltaInjector", "block_scales", "ao_gradient_vector", "cond_velocity", "block_scale", "center_unit", "diffmean_vector",
           "generate_images", "pick_vector", "random_vector", "step_acts", "target_answers"]
