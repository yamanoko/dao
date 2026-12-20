"""Reader that lets a size-matched VLM read the x0 prediction.

- vlm_opt (107): `VlmObjective`. Same training as ao_opt; only the loss is replaced by the answer likelihood of
  x0_hat -> VAE -> VLM. To save memory: (1) build the image without grad, backprop the VLM loss to the image, drop the
  VLM graph, then rebuild the image with grad and backprop (img * g) (two stages); (2) run the vision encoder once and
  reuse its output (cross_attention_states) across question/answer rows; (3) gradient checkpointing on the VAE decoder
  and the SD3.5 blocks.
- Baseline vlm_grad: aggregates the gradient of the VLM answer likelihood on the x0 prediction into a vector at the
  same site as the AO.

For each (prompt x question) pair, at the prefix x_t (step `step`) of the prompt without the phrase, add delta = 0 to
the image stream of block `inject_layer` (CFG conditional branch; unconditional branch without grad), compute the
velocity, decode x0_hat = x_t - sigma * v with the VAE, and show it to the VLM.
L = l_VLM(target | image, q) - l_VLM(contrast | image, q) is differentiated w.r.t. delta, normalized to unit length,
and averaged (same procedure as ao; only the judge differs).
The VLM input pixels are a differentiable re-implementation of the Mllama preprocessing (a square image is bilinearly
resized to a single 560x560 tile and normalized with CLIP mean/std). The difference from the processor output is
logged for the first pair.
"""
from __future__ import annotations

import contextlib
import logging
import time

import numpy as np
import torch
import torch.nn.functional as F

from ...activations.sampler import predict_velocity
from ...dm import ops
from ..forward import norm_preserving_add
from .opt import negatives
from .vectors import cond_velocity

logger = logging.getLogger(__name__)


class VlmScorer:
    """Mean log-likelihood of answers from an Mllama-family VLM (differentiable w.r.t. an image [1, 3, H, W] in 0..1)."""

    def __init__(self, model_id: str, device: str = "cuda", dtype: torch.dtype = torch.bfloat16) -> None:
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.device = device
        self.dtype = dtype
        self.processor = AutoProcessor.from_pretrained(model_id)
        tok = self.processor.tokenizer
        tok.padding_side = "left"          # answer tokens at the end of each row (as in LocalVlm)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        self.model = AutoModelForImageTextToText.from_pretrained(model_id, dtype=dtype).to(device)
        self.model.requires_grad_(False)
        if hasattr(self.model, "gradient_checkpointing_enable"):
            self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        self.model.train()            # enables gradient checkpointing (dropout is 0)
        ip = self.processor.image_processor
        self.size = int(ip.size["height"])
        self.mean = torch.tensor(ip.image_mean, device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(ip.image_std, device=device).view(1, 3, 1, 1)
        self.checked = False

    def _inputs(self, question: str, answers: list[str], dummy) -> tuple[dict, list[int]]:
        from ...eval.local_vlm import build_conversation

        conv = build_conversation([{"role": "user", "content": question}], 1)
        prompt = self.processor.apply_chat_template(conv, add_generation_prompt=True, tokenize=False)
        tok = self.processor.tokenizer
        n_p = len(tok(prompt, add_special_tokens=False)["input_ids"])
        fulls = [prompt + a for a in answers]
        n_ans = [len(tok(f, add_special_tokens=False)["input_ids"]) - n_p for f in fulls]
        if min(n_ans) < 1:
            raise ValueError(f"answer has no tokens: {answers}")
        inputs = self.processor(text=fulls, images=[[dummy]] * len(fulls), return_tensors="pt", padding=True)
        return {k: v.to(self.device) for k, v in inputs.items()}, n_ans

    def pixels(self, img: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
        """img [1, 3, H, W] (0..1) -> pixel_values shaped like the processor output (first tile filled, the rest 0)."""
        x = F.interpolate(img.float(), size=(self.size, self.size), mode="bilinear", align_corners=False,
                          antialias=True)
        x = (x - self.mean) / self.std
        out = torch.zeros_like(like, dtype=torch.float32)
        out[:, 0, 0] = x[0]
        return out.to(self.dtype)

    def margin(self, img: torch.Tensor, question: str, target: str, contrast: str) -> torch.Tensor:
        from PIL import Image

        with torch.no_grad():
            arr = (img[0].detach().float().clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)
            pil = Image.fromarray(arr)
        inputs, n_ans = self._inputs(question, [target, contrast], pil)
        pv = self.pixels(img, inputs["pixel_values"])
        if not self.checked:
            ref = inputs["pixel_values"].float()
            diff = float((pv[0, 0, 0].float() - ref[0, 0, 0]).abs().mean())
            logger.info("[vlm_grad] preprocessing diff (mean abs diff vs processor) %.4f, tiles %s", diff,
                        tuple(inputs["pixel_values"].shape))
            self.checked = True
        inputs = {**inputs, "pixel_values": pv}
        logits = self.model(**inputs).logits
        ids = inputs["input_ids"]
        t = ids.shape[1]
        lps = []
        for row, n in enumerate(n_ans):        # left padding: the answer is the last n tokens of each row
            pred = logits[row, t - n - 1:t - 1].float().log_softmax(-1)
            lps.append(pred.gather(-1, ids[row, t - n:].unsqueeze(-1)).mean())
        return lps[0] - lps[1]

    # ---- vlm_opt (107): shared image encoding and per-row backprop ----

    def _dummy(self):
        if getattr(self, "_dummy_img", None) is None:
            from PIL import Image

            self._dummy_img = Image.new("RGB", (512, 512), (128, 128, 128))
        return self._dummy_img

    def _vision_args(self) -> dict:
        """aspect_ratio_ids, mask and pixel_values shape for a 512x512 image (built with the processor once)."""
        if getattr(self, "_vargs", None) is None:
            inputs, _ = self._inputs("?", ["?"], self._dummy())
            self._vargs = {"aspect_ratio_ids": inputs["aspect_ratio_ids"], "aspect_ratio_mask": inputs["aspect_ratio_mask"],
                           "like": inputs["pixel_values"]}
        return self._vargs

    def encode(self, img: torch.Tensor) -> torch.Tensor:
        """img [1, 3, H, W] (0..1, differentiable) -> cross_attention_states [tiles, patches, hidden] (same computation as
        MllamaModel.forward, for one image. The text-side cross-attention reshapes [rows x tiles, ...] to
        [rows, tiles x patches, ...])."""
        va = self._vision_args()
        pv = self.pixels(img, va["like"])
        inner = self.model.model
        vo = inner.vision_model(pixel_values=pv, aspect_ratio_ids=va["aspect_ratio_ids"],
                                aspect_ratio_mask=va["aspect_ratio_mask"])
        cas = vo.last_hidden_state
        return inner.multi_modal_projector(cas).reshape(-1, cas.shape[-2], inner.hidden_size)

    def row_logprobs(self, cas: torch.Tensor, question: str, answers: list[str]) -> torch.Tensor:
        """Mean log-likelihood of each answer to the question for the same image (cas) [len(answers)] (differentiable in cas)."""
        cache = self.__dict__.setdefault("_text_cache", {})
        ck = (question, tuple(answers))
        if ck not in cache:            # the same question/answer rows recur every step; reuse the processor output
            full, n_ans = self._inputs(question, list(answers), self._dummy())
            # keep only the needed keys (the dummy pixel_values is 14 MiB per row and would grow to several GiB)
            cache[ck] = ({k: full[k] for k in ("input_ids", "attention_mask", "cross_attention_mask")}, n_ans)
            del full
        inputs, n_ans = cache[ck]
        n = len(answers)
        rows = cas.unsqueeze(0).expand(n, *cas.shape).reshape(n * cas.shape[0], *cas.shape[1:])   # one block of tiles per row
        logits = self.model(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"],
                            cross_attention_mask=inputs["cross_attention_mask"], cross_attention_states=rows).logits
        ids = inputs["input_ids"]
        t = ids.shape[1]
        lps = []
        for row, k in enumerate(n_ans):        # left padding: the answer is the last k tokens of each row
            pred = logits[row, t - k - 1:t - 1].float().log_softmax(-1)
            lps.append(pred.gather(-1, ids[row, t - k:].unsqueeze(-1)).mean())
        return torch.stack(lps)

    def image_grad(self, img: torch.Tensor, groups: list[tuple]) -> tuple[torch.Tensor, list[dict]]:
        """groups = [(question, answers, fn)], fn(lp) -> (loss to backprop, info). Returns the gradient of the summed loss
        w.r.t. img and the list of infos.

        The vision encoder runs once; each question is backpropagated to accumulate the cross_attention_states gradient,
        which is then pushed through the vision side.
        """
        img = img.detach().float().requires_grad_(True)
        cas = self.encode(img)
        cas_d = cas.detach().requires_grad_(True)
        infos = []
        for question, answers, fn in groups:
            lp = self.row_logprobs(cas_d, question, answers)
            loss, info = fn(lp)
            loss.backward()
            infos.append(info)
        cas.backward(cas_d.grad)
        return img.grad.detach(), infos

    @torch.no_grad()
    def generate(self, img: torch.Tensor, questions: list[str], max_new_tokens: int) -> list[str]:
        """Greedy answers for img [1, 3, H, W] (y0 for the keep term; eval mode only during generation)."""
        from PIL import Image

        from ...eval.local_vlm import build_conversation

        arr = (img[0].detach().float().clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)
        pil = Image.fromarray(arr)
        tok = self.processor.tokenizer
        prompts = [self.processor.apply_chat_template(build_conversation([{"role": "user", "content": q}], 1),
                                                      add_generation_prompt=True, tokenize=False) for q in questions]
        inputs = self.processor(text=prompts, images=[[pil]] * len(prompts), return_tensors="pt", padding=True)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        was = self.model.training
        self.model.eval()
        try:
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        finally:
            if was:
                self.model.train()
        new = out[:, inputs["input_ids"].shape[1]:]
        return [tok.decode(r, skip_special_tokens=True).strip() for r in new]


class VlmObjective:
    """vlm_opt reader. x_t -> [uncond (no grad), cond (delta added norm-preservingly at the block)] -> CFG ->
    x0_hat = x_t - sigma * v -> VAE -> VLM. Same main_backward / keep_backward / base_answers as `opt.AoObjective`."""

    name = "vlm"

    def __init__(self, scorer: VlmScorer, step: int, inject_layer: int, guidance_scale: float,
                 checkpointing: bool = True) -> None:
        self.scorer = scorer
        self.step = int(step)
        self.inject_layer = int(inject_layer)
        self.guidance_scale = float(guidance_scale)
        self.checkpointing = checkpointing
        self._delta: torch.Tensor | None = None

    @contextlib.contextmanager
    def injecting(self, backend, delta: torch.Tensor | None):
        """Context in which a hook adds delta norm-preservingly to the output of block inject_layer.

        The SD3.5 blocks use gradient checkpointing, so the hook is also needed during backward recomputation. When
        taking gradients, stay inside this context until backward finishes (otherwise the number of saved tensors
        changes on recomputation and raises CheckpointError). Replacing `self._delta` changes delta with the same hook.
        """
        self._delta = delta

        def hook(hid):
            if self._delta is None:
                return None
            return norm_preserving_add(hid, self._delta)

        h = ops.register_img_hook(backend.transformer, self.inject_layer, hook)
        try:
            yield
        finally:
            h.remove()
            self._delta = None

    def _prepare(self, backend) -> None:
        if hasattr(backend.pipe.vae, "requires_grad_"):
            backend.pipe.vae.requires_grad_(False)      # no grad for VAE weights (only for delta)
        if self.checkpointing:
            for m in (backend.transformer, backend.pipe.vae):
                if hasattr(m, "enable_gradient_checkpointing") and not getattr(m, "_dao_ckpt", False):
                    m.enable_gradient_checkpointing()
                    m._dao_ckpt = True

    def _image(self, backend, x_t: torch.Tensor, emb: tuple, v_u: torch.Tensor | None = None
               ) -> tuple[torch.Tensor, torch.Tensor]:
        """x_t -> x0_hat image. delta is added by the `injecting` hook (none outside the context)."""
        tr = backend.transformer
        self._prepare(backend)
        sigma = backend.sigmas[self.step]
        emb = tuple(t.to(tr.dtype) for t in emb)
        pe, npe, ppe, nppe = emb
        x = x_t.to(tr.dtype)
        if v_u is None:
            saved, self._delta = getattr(self, "_delta", None), None        # not added to the unconditional branch
            try:
                with torch.no_grad():
                    v_u = cond_velocity(backend.pipe, x, sigma, (npe, npe, nppe, nppe)).float()
            finally:
                self._delta = saved
        v_c = cond_velocity(backend.pipe, x, sigma, emb).float()
        v = v_u + self.guidance_scale * (v_c - v_u)
        x0 = x.float() - float(sigma) * v
        return _decode(backend.pipe.vae, x0), v_u

    def _two_stage(self, backend, x_t, emb, delta, groups) -> list[dict]:
        with self.injecting(backend, delta.detach()):
            with torch.no_grad():
                img0, v_u = self._image(backend, x_t, emb)
            g, infos = self.scorer.image_grad(img0, groups)
            del img0
            self._delta = delta                      # swap in the grad-enabled delta; keep the hook until backward ends
            img, _ = self._image(backend, x_t, emb, v_u)
            (img * g.to(img.dtype)).sum().backward()
        return infos

    def main_backward(self, backend, x_t, emb, delta, questions, pos, neg, sign: float, weight: float) -> dict:
        nq = len(questions)

        def fn(lp):
            diff = sign * (lp[0] - torch.logsumexp(lp[1:], dim=0))     # with a single a-, this is lp[0] - lp[1]
            loss = F.softplus(-diff)
            return loss * weight / nq, {"loss": float(loss.detach()), "p": float(torch.sigmoid(diff.detach()))}

        infos = self._two_stage(backend, x_t, emb, delta,
                                [(q, [p, *negatives(n)], fn) for q, p, n in zip(questions, pos, neg)])
        return {"loss": sum(i["loss"] for i in infos) / nq, "p": sum(i["p"] for i in infos) / nq}

    def keep_backward(self, backend, x_t, emb, delta, questions, answers, weight: float) -> dict:
        nq = len(questions)

        def fn(lp):
            return -lp[0] * weight / nq, {"lp": float(lp.detach()[0])}

        infos = self._two_stage(backend, x_t, emb, delta, [(q, [a], fn) for q, a in zip(questions, answers)])
        return {"keep_lp": sum(i["lp"] for i in infos) / nq}

    @torch.no_grad()
    def base_answers(self, backend, x_t, emb, questions: list[str], max_new_tokens: int
                     ) -> tuple[list[str], list[float]]:
        img, _ = self._image(backend, x_t, emb)
        ans = [a if a.strip() else "?" for a in self.scorer.generate(img, list(questions), max_new_tokens)]
        cas = self.scorer.encode(img)
        lp = [float(self.scorer.row_logprobs(cas, q, [a])[0]) for q, a in zip(questions, ans)]
        return ans, lp


@torch.no_grad()
def x0_image(backend, x_t: torch.Tensor, emb: tuple, step: int) -> torch.Tensor:
    """x0_hat image [1, 3, H, W] from the CFG velocity at x_t (no steering)."""
    tr = backend.transformer
    sigma = backend.sigmas[step]
    emb = tuple(t.to(tr.dtype) for t in emb)
    pe, npe, ppe, nppe = emb
    x = x_t.to(tr.dtype)
    v_u = cond_velocity(backend.pipe, x, sigma, (npe, npe, nppe, nppe)).float()
    v_c = cond_velocity(backend.pipe, x, sigma, emb).float()
    v = v_u + backend.guidance_scale * (v_c - v_u)
    return _decode(backend.pipe.vae, x.float() - float(sigma) * v)


@torch.no_grad()
def vlm_answer_auc(backend, scorer: VlmScorer, task, items: list[dict], step: int) -> dict:
    """Same AUC as the AO's `vectors.answer_auc`, but with a size-matched VLM reading the step's x0_hat. On x0_hat of
    the attribute prompt and the opposite prompt, m = l(a+) - logsumexp l(a-) per question."""
    import numpy as np

    from .vectors import _auc

    qs = list(task.questions)
    groups = [[p, *negatives(n)] for p, n in task.answers]
    if len(groups) != len(qs):
        raise ValueError(f"[{task.name}] missing per-question short answers (answers)")
    m_pos, m_neg = [], []
    for it in items:
        for text, store in ((task.pos_of(it), m_pos), (task.neg_of(it), m_neg)):
            emb = backend.embeds_for([text])
            x_t = backend.prefix(backend.initial([int(it["seed"])]), emb, step)
            cas = scorer.encode(x0_image(backend, x_t, emb, step))
            row = []
            for q, g in zip(qs, groups):
                lp = scorer.row_logprobs(cas, q, g).float()
                row.append(float(lp[0] - torch.logsumexp(lp[1:], dim=0)))
            store.append(row)
    mp, mn = np.asarray(m_pos), np.asarray(m_neg)
    auc = [_auc(mp[:, j], mn[:, j]) for j in range(len(qs))]
    return {"auc": [round(a, 4) for a in auc], "auc_mean": round(float(np.mean(auc)), 4), "n": len(items),
            "margin_pos": [round(float(x), 3) for x in mp.mean(0)], "margin_neg": [round(float(x), 3) for x in mn.mean(0)]}


def _decode(vae, latents: torch.Tensor) -> torch.Tensor:
    """x0_hat latents -> image [B, 3, H, W] (0..1, differentiable)."""
    if ops.is_flux2_vae(vae):
        img = ops.decode_tensor(vae, latents)
        return ((img.float() + 1) / 2).clamp(0, 1)
    z = latents / vae.config.scaling_factor + getattr(vae.config, "shift_factor", 0.0)
    img = vae.decode(z.to(vae.dtype), return_dict=False)[0]
    return ((img.float() + 1) / 2).clamp(0, 1)


def vlm_gradient_vector(backend, scorer: VlmScorer, items: list[dict], step: int, inject_layer: int
                        ) -> tuple[torch.Tensor, dict]:
    """The vlm_grad baseline. items are the 101 targets (same pairs, targets and contrasts as ao)."""
    tr = backend.transformer
    d = ops.hidden_dim(tr)
    sigma = backend.sigmas[step]
    holder: dict = {"delta": None}

    def hook(hid):
        if holder["delta"] is None:
            return None
        return hid + holder["delta"].to(hid.dtype)[:, None, :]

    h = ops.register_img_hook(tr, inject_layer, hook)
    grads, norms, skipped = [], [], 0
    t0 = time.time()
    try:
        for it in items:
            pairs = [qa for qa in it["qa"] if qa["target"].strip() and qa["target"].strip() != qa["contrast"].strip()]
            skipped += len(it["qa"]) - len(pairs)
            if not pairs:
                continue
            emb = tuple(t.to(tr.dtype) for t in backend.embeds_for([it["text"]]))
            pe, npe, ppe, nppe = emb
            with torch.no_grad():
                x_t = backend.prefix(backend.initial([int(it["seed"])]), emb, step).to(tr.dtype)
                holder["delta"] = None
                v_u = predict_velocity(backend.pipe, x_t, sigma, (npe, npe, nppe, nppe), 1.0).float()
            for qa in pairs:
                delta = torch.zeros(1, d, device=x_t.device, dtype=torch.float32, requires_grad=True)
                holder["delta"] = delta
                v_c = cond_velocity(backend.pipe, x_t, sigma, emb).float()
                v = v_u + backend.guidance_scale * (v_c - v_u)
                x0 = x_t.float() - float(sigma) * v
                img = _decode(backend.pipe.vae, x0)
                m = scorer.margin(img, qa["question"], qa["target"], qa["contrast"])
                (g,) = torch.autograd.grad(m, delta)
                holder["delta"] = None
                g = g.flatten().float()
                n = float(g.norm())
                if n > 0 and np.isfinite(n):
                    grads.append((g / n).cpu())
                    norms.append(n)
                del v_c, v, x0, img, m
    finally:
        h.remove()
    if not grads:
        raise RuntimeError("no VLM gradient was obtained")
    g = torch.stack(grads)
    v = g.mean(0)
    v = v / v.norm()
    cos = (g @ v).numpy()
    info = {"pairs": len(grads), "skipped_same_answer": skipped, "grad_norm_median": float(np.median(norms)),
            "cos_to_mean_median": float(np.median(cos)), "seconds": round(time.time() - t0, 1),
            "peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 1) if torch.cuda.is_available() else None}
    logger.info("[vlm_grad vector] %s", info)
    return v, info


__all__ = ["VlmObjective", "VlmScorer", "vlm_answer_auc", "vlm_gradient_vector", "x0_image"]
