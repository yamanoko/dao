"""Cache SD3.5 MMDiT residual-stream activations with forward hooks.

Key facts (verified against the implementation):
- `JointTransformerBlock` returns (encoder_hidden_states, hidden_states) =
  (text side, image side), i.e. **the residual-stream state after the block output is added**.
  The final block (23) returns None on the text side.
- Under CFG the batch is concatenated uncond-first, so the cond half is `chunk(2, dim=0)[1]`.
- The step index is tracked by counting transformer calls (one call per step without SLG;
  `skip_guidance_layers` changes the call count and must not be used).
- x0 prediction = x_t - sigma_t * v (v after CFG combination); sigma is scheduler.sigmas[i].
- With store_tokens set, at most store_tokens token positions are stored per stream
  (matching token_sampling.k_max in training). The positions are shared by all keys of a
  sample so positions correspond across layers and steps. txt positions are sampled after
  restricting to begin_sample's txt_keep (non-padding positions).
"""
from __future__ import annotations

import logging
import random
import zlib

import torch

logger = logging.getLogger(__name__)


class CaptureSession:
    """Attach hooks to a pipeline and collect activations and x0-prediction latents per sample.

    Example:
        cap = CaptureSession(pipe, layers=[8, 14], step_indices=[1, 6], streams=["img", "txt"],
                             guidance_scale=4.5)
        cap.begin_sample()
        image = pipe(..., guidance_scale=4.5).images[0]
        acts, x0_latents, sigmas = cap.end_sample()
        cap.close()
    """

    def __init__(
        self,
        pipe,
        layers: list[int],
        step_indices: list[int],
        streams: list[str] = ("img", "txt"),
        pool_img: int = 1,
        guidance_scale: float = 4.5,
        store_tokens: int | None = None,
    ) -> None:
        self.pipe = pipe
        self.layers = sorted(set(layers))
        self.step_indices = sorted(set(step_indices))
        self.streams = list(streams)
        self.pool_img = pool_img
        self.do_cfg = guidance_scale > 1.0
        self.guidance_scale = guidance_scale
        self.store_tokens = store_tokens if store_tokens and store_tokens > 0 else None

        n_blocks = len(pipe.transformer.transformer_blocks)
        bad = [l for l in self.layers if not (0 <= l < n_blocks)]
        if bad:
            raise ValueError(f"nonexistent block index: {bad} (0..{n_blocks - 1})")

        self._handles = []
        self._step = -1
        self._acts: dict[str, torch.Tensor] = {}
        self._x_t: dict[int, torch.Tensor] = {}
        self._x0: dict[int, torch.Tensor] = {}
        self._txt_keep: list[int] | None = None
        self._token_seed = 0
        self._tok_idx: dict[str, torch.Tensor | None] = {}

        # step tracking + x_t capture (pre-hook on the transformer)
        self._handles.append(
            pipe.transformer.register_forward_pre_hook(self._pre_hook, with_kwargs=True)
        )
        # v capture -> x0 prediction (post-hook on the transformer)
        self._handles.append(
            pipe.transformer.register_forward_hook(self._post_hook, with_kwargs=True)
        )
        for layer_idx in self.layers:
            block = pipe.transformer.transformer_blocks[layer_idx]
            self._handles.append(
                block.register_forward_hook(self._make_block_hook(layer_idx))
            )

    # ---- sample boundaries ---------------------------------------------------

    def begin_sample(self, txt_keep: list[int] | None = None, token_seed: int = 0) -> None:
        """Start a sample. txt_keep = non-padding positions of the txt stream (None = all),
        token_seed = deterministic seed for sampling stored token positions (e.g. from the prompt ID)."""
        self._step = -1
        self._acts = {}
        self._x_t = {}
        self._x0 = {}
        self._txt_keep = txt_keep
        self._token_seed = token_seed
        # stream -> LongTensor of stored positions (None = all); absent = not decided yet (set by the first hook)
        self._tok_idx: dict[str, torch.Tensor | None] = {}

    def end_sample(self) -> tuple[dict[str, torch.Tensor], dict[int, torch.Tensor], list[float]]:
        """Return (activations, x0-prediction latents {step: [16,H,W]}, all sigmas)."""
        n_steps = self._step + 1
        expected = len(self.pipe.scheduler.timesteps)
        if n_steps != expected:
            logger.warning("transformer call count %d does not match step count %d (SLG in use?)",
                           n_steps, expected)
        sigmas = [float(s) for s in self.pipe.scheduler.sigmas]
        return self._acts, self._x0, sigmas

    def close(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles = []

    # ---- hooks --------------------------------------------------------------

    def _cond_half(self, t: torch.Tensor) -> torch.Tensor:
        if not self.do_cfg:
            return t
        if t.shape[0] % 2 != 0:
            raise RuntimeError(f"batch {t.shape[0]} is not even under CFG (SLG in use?)")
        return t.chunk(2, dim=0)[1]

    def _pre_hook(self, module, args, kwargs) -> None:
        self._step += 1
        if self._step not in self.step_indices:
            return
        x = kwargs.get("hidden_states", args[0] if args else None)
        # x_t: cond-half latent [B,16,H/8,W/8] (identical for uncond/cond under CFG; cond used for consistency)
        self._x_t[self._step] = self._cond_half(x).detach().to("cpu", torch.float32)

    def _post_hook(self, module, args, kwargs, output) -> None:
        step = self._step
        if step not in self.step_indices:
            return
        v = output[0] if isinstance(output, tuple) else output.sample
        v = v.detach()
        if self.do_cfg:
            v_uncond, v_cond = v.chunk(2, dim=0)
            v = v_uncond + self.guidance_scale * (v_cond - v_uncond)
        v = v.to("cpu", torch.float32)
        sigma = float(self.pipe.scheduler.sigmas[step])
        self._x0[step] = self._x_t[step] - sigma * v  # x0 = x_t - sigma_t * v

    def _indices_for(self, stream: str, n: int) -> torch.Tensor | None:
        """Token positions stored for this sample (shared across keys). None = all positions."""
        if stream not in self._tok_idx:
            keep = self._txt_keep if stream == "txt" else None
            self._tok_idx[stream] = _select_store_indices(
                n, keep, self.store_tokens, seed_key=f"{self._token_seed}/{stream}"
            )
        return self._tok_idx[stream]

    def token_indices(self) -> dict[str, list[int] | None]:
        """Stored token positions (for meta). None = all positions. Call after end_sample."""
        return {
            s: (idx.tolist() if (idx := self._tok_idx.get(s)) is not None else None)
            for s in self.streams
        }

    def _make_block_hook(self, layer_idx: int):
        def hook(module, args, output) -> None:
            step = self._step
            if step not in self.step_indices:
                return
            enc, hid = output[0], output[1]
            if "img" in self.streams:
                img = self._cond_half(hid).detach()
                if self.pool_img > 1:
                    img = _avg_pool_tokens(img, self.pool_img)
                img = img.squeeze(0).to("cpu", torch.bfloat16)
                idx = self._indices_for("img", img.shape[0])
                if idx is not None:
                    img = img[idx]
                self._acts[f"img_l{layer_idx}_t{step}"] = img.contiguous()
            if "txt" in self.streams and enc is not None:
                txt = self._cond_half(enc).detach().squeeze(0).to("cpu", torch.bfloat16)
                idx = self._indices_for("txt", txt.shape[0])
                if idx is not None:
                    txt = txt[idx]
                self._acts[f"txt_l{layer_idx}_t{step}"] = txt.contiguous()
        return hook


class BatchCaptureSession(CaptureSession):
    """Batched `CaptureSession`: generate B images per pipe call and collect them per sample.

    Hook positions, cond-half selection, and token subsampling (`_select_store_indices`,
    seeded by each sample's `token_seed`) are the same as the single version. All B images
    advance through the same denoising steps, so one step counter serves the whole batch.

    Example:
        cap = BatchCaptureSession(pipe, layers=[8, 14, 20], step_indices=[6, 13, 21], streams=["img"])
        cap.begin_batch(txt_keeps=[None] * B, token_seeds=seeds)
        images = pipe(prompt_embeds=..., generator=[g_0, ..., g_B-1]).images
        for acts, x0_latents, sigmas in cap.end_batch(): ...
    """

    def begin_batch(self, txt_keeps: list[list[int] | None], token_seeds: list[int]) -> None:
        if len(txt_keeps) != len(token_seeds):
            raise ValueError("txt_keeps and token_seeds have different lengths")
        self._step = -1
        self._x_t = {}
        self._x0 = {}
        self._n = len(token_seeds)
        self._txt_keeps = list(txt_keeps)
        self._token_seeds = list(token_seeds)
        self._acts_b: list[dict[str, torch.Tensor]] = [{} for _ in range(self._n)]
        self._tok_idx_b: list[dict[str, torch.Tensor | None]] = [{} for _ in range(self._n)]

    def end_batch(self) -> list[tuple[dict[str, torch.Tensor], dict[int, torch.Tensor], list[float]]]:
        """List of per-sample (activations, x0-prediction latents {step: [1,16,H,W]}, all sigmas)."""
        _, _, sigmas = self.end_sample()
        return [
            (self._acts_b[i], {s: x0[i : i + 1] for s, x0 in self._x0.items()}, sigmas)
            for i in range(self._n)
        ]

    def batch_token_indices(self, i: int) -> dict[str, list[int] | None]:
        """Stored positions of sample i (for meta; call after end_batch)."""
        return {
            s: (idx.tolist() if (idx := self._tok_idx_b[i].get(s)) is not None else None)
            for s in self.streams
        }

    def _batch_indices_for(self, i: int, stream: str, n: int) -> torch.Tensor | None:
        cache = self._tok_idx_b[i]
        if stream not in cache:
            keep = self._txt_keeps[i] if stream == "txt" else None
            cache[stream] = _select_store_indices(
                n, keep, self.store_tokens, seed_key=f"{self._token_seeds[i]}/{stream}"
            )
        return cache[stream]

    def _make_block_hook(self, layer_idx: int):
        def hook(module, args, output) -> None:
            step = self._step
            if step not in self.step_indices:
                return
            enc, hid = output[0], output[1]
            parts = []
            if "img" in self.streams:
                img = self._cond_half(hid).detach()
                if self.pool_img > 1:
                    img = _avg_pool_tokens(img, self.pool_img)
                parts.append(("img", img.to("cpu", torch.bfloat16)))
            if "txt" in self.streams and enc is not None:
                parts.append(("txt", self._cond_half(enc).detach().to("cpu", torch.bfloat16)))
            for stream, t in parts:
                if t.shape[0] != self._n:
                    raise RuntimeError(f"cond-half batch {t.shape[0]} does not match sample count {self._n}")
                for i in range(self._n):
                    a = t[i]
                    idx = self._batch_indices_for(i, stream, a.shape[0])
                    if idx is not None:
                        a = a[idx]
                    self._acts_b[i][f"{stream}_l{layer_idx}_t{step}"] = a.contiguous()
        return hook


class SingleForwardCapture:
    """Collect block outputs from a **single** transformer call (e.g. x_t obtained by forward-noising a real image).

    Uses the same hook positions as `CaptureSession` in 20 (output of `transformer_blocks[l]` = residual
    stream), the same cond-half selection (`chunk(2)[1]` under CFG), and the same token subsampling
    (`_select_store_indices` with `store_tokens` / txt_keep / `pool_img`, seeded from `crc32(f"{id}/tokens")`),
    applied **per sample within a batch of B**. No step tracking: the caller passes the step via `take(step)`.

    Example:
        cap = SingleForwardCapture(pipe.transformer, layers=[8, 14, 20], streams=["img"], store_tokens=None)
        cap.begin(ids, txt_keeps)                 # sample ids and txt non-padding positions
        v = predict_velocity(pipe, x_t, sigma, embeds, guidance)   # one transformer call
        per_sample = cap.take(step=6)             # [{ "img_l8_t6": [K,1536] bf16 (cpu), ... } x B]
        cap.close()
    """

    def __init__(
        self,
        transformer,
        layers: list[int],
        streams: list[str] = ("img", "txt"),
        pool_img: int = 1,
        store_tokens: int | None = None,
        do_cfg: bool = True,
    ) -> None:
        self.layers = sorted(set(int(l) for l in layers))
        self.streams = list(streams)
        self.pool_img = int(pool_img)
        self.store_tokens = store_tokens if store_tokens and store_tokens > 0 else None
        self.do_cfg = do_cfg
        n_blocks = len(transformer.transformer_blocks)
        bad = [l for l in self.layers if not (0 <= l < n_blocks)]
        if bad:
            raise ValueError(f"nonexistent block index: {bad} (0..{n_blocks - 1})")
        self._raw: dict[str, torch.Tensor] = {}
        self._ids: list[str] = []
        self._txt_keeps: list[list[int] | None] = []
        self._tok_idx: list[dict[str, torch.Tensor | None]] = []
        self._handles = [
            transformer.transformer_blocks[l].register_forward_hook(self._hook(l)) for l in self.layers
        ]

    def _cond(self, t: torch.Tensor) -> torch.Tensor:
        if not self.do_cfg:
            return t
        if t.shape[0] % 2 != 0:
            raise RuntimeError(f"batch {t.shape[0]} is not even under CFG")
        return t.chunk(2, dim=0)[1]

    def _hook(self, layer: int):
        def hook(module, args, output) -> None:
            enc, hid = output[0], output[1]
            if "img" in self.streams:
                img = self._cond(hid).detach()
                if self.pool_img > 1:
                    img = _avg_pool_tokens(img, self.pool_img)
                self._raw[f"img_l{layer}"] = img.to(torch.bfloat16)
            if "txt" in self.streams and enc is not None:
                self._raw[f"txt_l{layer}"] = self._cond(enc).detach().to(torch.bfloat16)
        return hook

    def begin(self, sample_ids: list[str], txt_keeps: list[list[int] | None] | None = None) -> None:
        """Register the sample ids (in batch order) and txt non-padding positions for the next forward."""
        self._ids = list(sample_ids)
        self._txt_keeps = list(txt_keeps) if txt_keeps is not None else [None] * len(self._ids)
        if len(self._txt_keeps) != len(self._ids):
            raise ValueError("length of txt_keeps does not match sample_ids")
        self._tok_idx = [{} for _ in self._ids]
        self._raw = {}

    def _indices_for(self, i: int, stream: str, n: int) -> torch.Tensor | None:
        cache = self._tok_idx[i]
        if stream not in cache:
            keep = self._txt_keeps[i] if stream == "txt" else None
            seed = zlib.crc32(f"{self._ids[i]}/tokens".encode())   # same seeding rule as 20
            cache[stream] = _select_store_indices(n, keep, self.store_tokens, seed_key=f"{seed}/{stream}")
        return cache[stream]

    def token_indices(self, i: int) -> dict[str, list[int] | None]:
        """Stored positions of sample i (for meta; call after take)."""
        return {s: (idx.tolist() if (idx := self._tok_idx[i].get(s)) is not None else None) for s in self.streams}

    def take(self, step: int) -> list[dict[str, torch.Tensor]]:
        """Split the last forward's block outputs into per-sample {stream_l{L}_t{step}: [K, D] bf16 (cpu)}."""
        if not self._ids:
            raise RuntimeError("call begin() before the forward pass")
        out: list[dict[str, torch.Tensor]] = [{} for _ in self._ids]
        for key, t in self._raw.items():
            stream = key.split("_", 1)[0]
            if t.shape[0] != len(self._ids):
                raise RuntimeError(f"{key}: cond-half batch {t.shape[0]} does not match sample count {len(self._ids)}")
            cpu = t.to("cpu")
            for i in range(len(self._ids)):
                a = cpu[i]
                idx = self._indices_for(i, stream, a.shape[0])
                if idx is not None:
                    a = a[idx]
                out[i][f"{key}_t{int(step)}"] = a.contiguous()
        self._raw = {}
        return out

    def close(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles = []


def _select_store_indices(
    n: int,
    keep: list[int] | None,
    k_max: int | None,
    seed_key: str,
) -> torch.Tensor | None:
    """Choose stored positions among n tokens. None = all positions (avoids copies and meta bloat).

    Candidates are restricted to keep (out-of-range ignored; falls back to all positions if none
    remain), and sampled without replacement only if they exceed k_max. Random with a str seed is
    deterministic across runs (independent of PYTHONHASHSEED). Positions are returned in ascending order.
    """
    if keep is not None:
        pos = sorted({i for i in keep if 0 <= i < n})
        if not pos:
            pos = list(range(n))
    else:
        pos = list(range(n))
    if k_max is not None and len(pos) > k_max:
        pos = sorted(random.Random(seed_key).sample(pos, k_max))
    if len(pos) == n:
        return None
    return torch.tensor(pos, dtype=torch.long)


def txt_nonpad_indices(
    clip_tokenizers: list,
    t5_tokenizer,
    text: str,
    max_t5_len: int,
    clip_len_total: int = 77,
) -> list[int] | None:
    """Non-padding positions of the joint txt stream (CLIP clip_len_total + T5 max_t5_len positions).

    Real positions are the CLIP token length including BOS/EOS (max over tokenizers) and the T5
    token length including EOS. Returns None (all positions) if there are no tokenizers.
    """
    clip_len = 0
    for tok in clip_tokenizers:
        if tok is None:
            continue
        ids = tok(text, truncation=True, max_length=clip_len_total).input_ids
        clip_len = max(clip_len, len(ids))
    clip_len = min(clip_len, clip_len_total)
    t5_len = 0
    if t5_tokenizer is not None:
        ids = t5_tokenizer(text, truncation=True, max_length=max_t5_len).input_ids
        t5_len = min(len(ids), max_t5_len)
    if clip_len == 0 and t5_len == 0:
        return None
    return list(range(clip_len)) + [clip_len_total + i for i in range(t5_len)]


def _avg_pool_tokens(x: torch.Tensor, pool: int) -> torch.Tensor:
    """Average-pool spatial tokens [B, N, D] (N = g*g) over pool x pool windows."""
    b, n, d = x.shape
    g = int(n**0.5)
    if g * g != n:
        raise ValueError(f"token count {n} is not a square grid")
    x = x.reshape(b, g, g, d).permute(0, 3, 1, 2)
    x = torch.nn.functional.avg_pool2d(x, pool)
    return x.flatten(2).transpose(1, 2)
