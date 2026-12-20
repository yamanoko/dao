"""Baseline (a), x0-prediction image -> VQA, run locally with a VLM of the same scale as the AO decoder.

API VLMs (GPT family) are orders of magnitude larger than the Oracle's decoder (e.g. Llama-3.1-8B-Instruct),
so the comparison would not be fair. Here a VLM of **the same scale and family** as
`training.decoder_model_id` (table `MATCHED_VLM`) is loaded on the GPU and answers with the same calling
convention as the API clients (`generate_many(requests, desc=...)` -> list of `ChatResponse | None` /
`usage_summary()`). 61 depends only on this convention, so swapping the answerer does not change the wiring.

- Request format is shared with the API clients: `{"messages": [...], "images": [path|bytes]}`.
  The system message goes to the HF chat template's system role, and images are passed as
  `{"type": "image"}` at the start of the user message (the common path for `AutoModelForImageTextToText`
  models such as Llama-3.2-Vision / Qwen2.5-VL / Qwen3-VL / LLaVA / SmolVLM).
- Results are cached in `<cache_dir>/local_vlm/<sha256>.json`, so reruns and merged runs
  (61 `--eval-run runA,runB`) do not re-infer the same image x question.
- torch / transformers are imported inside functions (`checks.py` only uses the table, lightly).
"""
from __future__ import annotations

import hashlib
import io
import json
import logging
import threading
from pathlib import Path
from typing import Any

from ..api.clients import ChatResponse

logger = logging.getLogger(__name__)

# decoder (training.decoder_model_id) -> VLM of the same scale and family.
# Chosen so that the language part has the same scale and generation. Decoders not in the table must be
# set explicitly via `eval.x0_vlm.local.model_id` (never silently fall back to a different scale).
MATCHED_VLM: dict[str, str] = {
    # Llama-3.2-Vision adds a vision adapter (cross-attention) to the frozen Llama-3.1 text model;
    # its language part is exactly the AO decoder
    "meta-llama/Llama-3.1-8B-Instruct": "meta-llama/Llama-3.2-11B-Vision-Instruct",
    "meta-llama/Llama-3.1-70B-Instruct": "meta-llama/Llama-3.2-90B-Vision-Instruct",
    # Qwen2.5 / Qwen3 have VL versions of the same generation and scale
    "Qwen/Qwen2.5-3B-Instruct": "Qwen/Qwen2.5-VL-3B-Instruct",
    "Qwen/Qwen2.5-7B-Instruct": "Qwen/Qwen2.5-VL-7B-Instruct",
    "Qwen/Qwen2.5-32B-Instruct": "Qwen/Qwen2.5-VL-32B-Instruct",
    "Qwen/Qwen2.5-72B-Instruct": "Qwen/Qwen2.5-VL-72B-Instruct",
    "Qwen/Qwen3-4B": "Qwen/Qwen3-VL-4B-Instruct",
    "Qwen/Qwen3-8B": "Qwen/Qwen3-VL-8B-Instruct",
    "Qwen/Qwen3-32B": "Qwen/Qwen3-VL-32B-Instruct",
}

_DTYPES = {"bfloat16": "bfloat16", "bf16": "bfloat16", "float16": "float16", "fp16": "float16",
           "float32": "float32", "fp32": "float32"}


def matched_vlm_for(decoder_model_id: str, override: str | None = None) -> str:
    """Model ID of the local VLM matching the AO decoder.

    Uses the override (config `eval.x0_vlm.local.model_id` / CLI `--vlm-model`) if given. Otherwise resolves
    via the table; decoders not in the table raise ValueError (asking for an explicit setting).
    """
    if override:
        return override
    vlm = MATCHED_VLM.get(decoder_model_id)
    if vlm is None:
        table = "\n".join(f"  {k} -> {v}" for k, v in MATCHED_VLM.items())
        raise ValueError(
            f"no local VLM for decoder {decoder_model_id!r} in the table. "
            f"Set a VLM of the same scale via config `eval.x0_vlm.local.model_id` (or --vlm-model), "
            f"or add it to MATCHED_VLM in `eval/local_vlm.py`. Current table:\n{table}"
        )
    return vlm


def _image_bytes(image: Any) -> bytes:
    if isinstance(image, bytes):
        return image
    return Path(image).read_bytes()


def build_conversation(messages: list[dict[str, str]], n_images: int) -> list[dict[str, Any]]:
    """Convert API-style messages to the HF chat-template conversation format.

    - system: system role as is (text only)
    - user / assistant: text. Images go at the start of **the last user message** as n_images
      `{"type": "image"}` entries (same convention as the API clients: images attach to the last user)
    """
    last_user = max((i for i, m in enumerate(messages) if m["role"] == "user"), default=None)
    conv: list[dict[str, Any]] = []
    for i, m in enumerate(messages):
        content: list[dict[str, Any]] = []
        if i == last_user:
            content += [{"type": "image"} for _ in range(n_images)]
        content.append({"type": "text", "text": m["content"]})
        conv.append({"role": m["role"], "content": content})
    return conv


class LocalVlm:
    """Local VLM answerer (API-client-compatible generate_many / usage_summary).

    The model is loaded lazily on first inference (not loaded if everything hits the cache).
    """

    provider = "local"

    def __init__(
        self,
        model_id: str,
        device: str = "cuda",
        dtype: str = "bfloat16",
        batch_size: int = 8,
        max_new_tokens: int = 64,
        cache_dir: str | Path | None = None,
    ) -> None:
        if dtype not in _DTYPES:
            raise ValueError(f"unknown dtype: {dtype!r} ({sorted(_DTYPES)})")
        self.model_id = model_id
        self.model = model_id  # same attribute name as the API clients, for 61's summary / logs
        self.device = device
        self.dtype = _DTYPES[dtype]
        self.batch_size = max(1, batch_size)
        self.max_new_tokens = max_new_tokens
        self.cache_dir = Path(cache_dir) / "local_vlm" if cache_dir else None
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._model = None
        self._processor = None
        self._lock = threading.Lock()
        self.total_usage = {"requests": 0, "cache_hits": 0, "generated_tokens": 0,
                            "batches": 0, "failed": 0}

    # ---- model load / release ---------------------------------------------------

    def load(self) -> None:
        """Load AutoModelForImageTextToText + AutoProcessor onto the device."""
        if self._model is not None:
            return
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        logger.info("loading local VLM: %s (dtype=%s, device=%s)", self.model_id, self.dtype,
                    self.device)
        self._processor = AutoProcessor.from_pretrained(self.model_id)
        # batched generation needs left padding (with right padding the generation start differs per sample)
        tok = getattr(self._processor, "tokenizer", None)
        if tok is not None:
            tok.padding_side = "left"
            if tok.pad_token is None:
                tok.pad_token = tok.eos_token
        model = AutoModelForImageTextToText.from_pretrained(
            self.model_id, dtype=getattr(torch, self.dtype))
        model.to(self.device)
        model.eval()
        self._model = model

    def close(self) -> None:
        """Free GPU memory (not needed by later API stages)."""
        self._model = None
        self._processor = None
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001 - failure to free is not fatal
            pass

    # ---- public API (ChatClient-compatible) --------------------------------------

    def generate_many(
        self,
        requests: list[dict[str, Any]],
        max_concurrency: int = 8,  # noqa: ARG002 - accepted for API compatibility; unused on a single GPU
        desc: str = "local vlm",
    ) -> list[ChatResponse | None]:
        """requests: list of `{"messages": [...], "images": [...]}`. Failed items are None."""
        from tqdm import tqdm

        results: list[ChatResponse | None] = [None] * len(requests)
        pending: list[int] = []
        blobs: dict[int, list[bytes]] = {}
        keys: dict[int, str] = {}
        for i, req in enumerate(requests):
            blobs[i] = [_image_bytes(im) for im in (req.get("images") or [])]
            keys[i] = self._cache_key(req["messages"], blobs[i])
            cached = self._cache_get(keys[i])
            if cached is not None:
                results[i] = cached
                self.total_usage["cache_hits"] += 1
            else:
                pending.append(i)
        logger.info("%s: %d requests, %d cached, running inference on %d",
                    desc, len(requests), len(requests) - len(pending), len(pending))
        if not pending:
            return results

        self.load()
        with tqdm(total=len(pending), desc=desc) as bar:
            for start in range(0, len(pending), self.batch_size):
                idxs = pending[start:start + self.batch_size]
                batch = [(requests[i]["messages"], blobs[i]) for i in idxs]
                try:
                    texts = self._generate_batch(batch)
                except Exception as e:  # noqa: BLE001 - on batch failure, retry one by one
                    logger.warning("%s: batch inference failed (retrying %d items one by one): %s",
                                   desc, len(idxs), e)
                    texts = []
                    for item in batch:
                        try:
                            texts += self._generate_batch([item])
                        except Exception as e2:  # noqa: BLE001
                            logger.error("%s: inference failed: %s", desc, e2)
                            texts.append(None)
                for i, text in zip(idxs, texts):
                    if text is None:
                        self.total_usage["failed"] += 1
                        continue
                    resp = ChatResponse(text=text, usage={"output_tokens": self._n_tokens(text)})
                    self._cache_put(keys[i], resp)
                    results[i] = resp
                self.total_usage["requests"] += len(idxs)
                self.total_usage["batches"] += 1
                bar.update(len(idxs))
        return results

    def usage_summary(self) -> dict[str, int]:
        return dict(self.total_usage)

    def score_many(
        self,
        requests: list[dict[str, Any]],
        answers: list[str],
        desc: str = "local vlm score",
    ) -> list[float | None]:
        """Mean log-likelihood of the answer tokens when answers[i] is teacher-forced (None for failed items).

        Measures how much harder the original image's answer becomes to say on an intervened image.
        Cached under a key separate from generation (including the answer text) in `<cache_dir>/local_vlm/`.
        """
        from tqdm import tqdm

        if len(requests) != len(answers):
            raise ValueError(f"requests {len(requests)} and answers {len(answers)} differ in length")
        results: list[float | None] = [None] * len(requests)
        pending: list[int] = []
        blobs: dict[int, list[bytes]] = {}
        keys: dict[int, str] = {}
        for i, (req, ans) in enumerate(zip(requests, answers)):
            blobs[i] = [_image_bytes(im) for im in (req.get("images") or [])]
            keys[i] = self._score_key(req["messages"], blobs[i], ans)
            cached = self._score_cache_get(keys[i])
            if cached is not None:
                results[i] = cached
                self.total_usage["cache_hits"] += 1
            else:
                pending.append(i)
        logger.info("%s: %d requests, %d cached, computing %d",
                    desc, len(requests), len(requests) - len(pending), len(pending))
        if not pending:
            return results
        self.load()
        with tqdm(total=len(pending), desc=desc) as bar:
            for start in range(0, len(pending), self.batch_size):
                idxs = pending[start:start + self.batch_size]
                batch = [(requests[i]["messages"], blobs[i], answers[i]) for i in idxs]
                try:
                    scores = self._score_batch(batch)
                except Exception as e:  # noqa: BLE001 - on batch failure, retry one by one
                    logger.warning("%s: batch failed (retrying %d items one by one): %s", desc, len(idxs), e)
                    scores = []
                    for item in batch:
                        try:
                            scores += self._score_batch([item])
                        except Exception as e2:  # noqa: BLE001
                            logger.error("%s: failed: %s", desc, e2)
                            scores.append(None)
                for i, sc in zip(idxs, scores):
                    if sc is None:
                        self.total_usage["failed"] += 1
                        continue
                    self._score_cache_put(keys[i], sc)
                    results[i] = sc
                self.total_usage["requests"] += len(idxs)
                self.total_usage["batches"] += 1
                bar.update(len(idxs))
        return results

    def _score_batch(self, batch: list[tuple[list[dict[str, str]], list[bytes], str]]) -> list[float]:
        """Mean log-likelihood of the answers for one batch. With left padding the answer tokens are the last n of each row."""
        import torch
        from PIL import Image

        tok = self._processor.tokenizer
        fulls, images, n_answer = [], [], []
        for messages, image_blobs, answer in batch:
            conv = build_conversation(messages, len(image_blobs))
            prompt = self._processor.apply_chat_template(conv, add_generation_prompt=True, tokenize=False)
            full = prompt + answer
            n_p = len(tok(prompt, add_special_tokens=False)["input_ids"])
            n_f = len(tok(full, add_special_tokens=False)["input_ids"])
            if n_f <= n_p:
                raise ValueError(f"answer has no tokens: {answer!r}")
            fulls.append(full)
            n_answer.append(n_f - n_p)
            images.append([Image.open(io.BytesIO(b)).convert("RGB") for b in image_blobs])
        inputs = self._processor(text=fulls, images=images, return_tensors="pt", padding=True)
        inputs = inputs.to(self.device, dtype=getattr(torch, self.dtype))
        with torch.inference_mode():
            logits = self._model(**inputs).logits
        ids = inputs["input_ids"]
        t = ids.shape[1]
        out = []
        for row, n in enumerate(n_answer):
            pred = logits[row, t - n - 1: t - 1].float().log_softmax(dim=-1)
            target = ids[row, t - n:]
            out.append(float(pred.gather(-1, target.unsqueeze(-1)).mean()))
        return out

    def _score_key(self, messages: list[dict[str, str]], image_blobs: list[bytes], answer: str) -> str:
        payload = json.dumps({
            "provider": self.provider,
            "model": self.model_id,
            "kind": "score",
            "messages": messages,
            "images": [hashlib.sha256(b).hexdigest() for b in image_blobs],
            "answer": answer,
        }, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(payload.encode()).hexdigest()

    def _score_cache_get(self, key: str) -> float | None:
        if not self.cache_dir:
            return None
        path = self.cache_dir / f"{key}.json"
        if not path.exists():
            return None
        try:
            return float(json.loads(path.read_text(encoding="utf-8"))["score"])
        except Exception:  # noqa: BLE001 - a corrupt cache entry counts as a miss
            return None

    def _score_cache_put(self, key: str, score: float) -> None:
        if not self.cache_dir:
            return
        with self._lock:
            (self.cache_dir / f"{key}.json").write_text(json.dumps({"score": score}), encoding="utf-8")

    # ---- inference ----------------------------------------------------------------

    def _generate_batch(self, batch: list[tuple[list[dict[str, str]], list[bytes]]]) -> list[str]:
        """Text responses for one batch (input order)."""
        import torch
        from PIL import Image

        prompts, images = [], []
        for messages, image_blobs in batch:
            conv = build_conversation(messages, len(image_blobs))
            prompts.append(self._processor.apply_chat_template(
                conv, add_generation_prompt=True, tokenize=False))
            images.append([Image.open(io.BytesIO(b)).convert("RGB") for b in image_blobs])
        inputs = self._processor(text=prompts, images=images, return_tensors="pt", padding=True)
        inputs = inputs.to(self.device, dtype=getattr(torch, self.dtype))
        with torch.inference_mode():
            out = self._model.generate(**inputs, max_new_tokens=self.max_new_tokens,
                                       do_sample=False)
        gen = out[:, inputs["input_ids"].shape[1]:]   # left padding, so the start is the same for all rows
        texts = self._processor.batch_decode(gen, skip_special_tokens=True)
        self.total_usage["generated_tokens"] += int(gen.numel())
        return [t.strip() for t in texts]

    @staticmethod
    def _n_tokens(text: str) -> int:
        return len(text.split())

    # ---- cache (same {"text","usage"} format as the API clients) --------------------

    def _cache_key(self, messages: list[dict[str, str]], image_blobs: list[bytes]) -> str:
        payload = json.dumps({
            "provider": self.provider,
            "model": self.model_id,
            "messages": messages,
            "images": [hashlib.sha256(b).hexdigest() for b in image_blobs],
            "max_new_tokens": self.max_new_tokens,
        }, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(payload.encode()).hexdigest()

    def _cache_get(self, key: str) -> ChatResponse | None:
        if not self.cache_dir:
            return None
        path = self.cache_dir / f"{key}.json"
        if not path.exists():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return ChatResponse(text=data["text"], usage=data.get("usage", {}), cached=True)
        except Exception:  # noqa: BLE001 - a corrupt cache entry counts as a miss (re-inferred and overwritten)
            return None

    def _cache_put(self, key: str, resp: ChatResponse) -> None:
        if not self.cache_dir:
            return
        with self._lock:
            (self.cache_dir / f"{key}.json").write_text(
                json.dumps({"text": resp.text, "usage": resp.usage}, ensure_ascii=False),
                encoding="utf-8")


class LocalLlm(LocalVlm):
    """Text-only answerer (local LLM without images; API-client compatible).

    For the "LLM of the same scale given only the generation prompt" baseline (variant `prompt_llm` in 129).
    The default model is the AO decoder itself (`training.decoder_model_id`, without LoRA).
    Request format, cache and failure handling are the same as `LocalVlm`; the cache key's provider is
    `local_llm` so results do not mix with VLM inference.
    """

    provider = "local_llm"

    def load(self) -> None:
        """Load AutoModelForCausalLM + AutoTokenizer onto the device."""
        if self._model is not None:
            return
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        logger.info("loading local LLM: %s (dtype=%s, device=%s)", self.model_id, self.dtype,
                    self.device)
        tok = AutoTokenizer.from_pretrained(self.model_id)
        tok.padding_side = "left"   # batched generation uses left padding (aligns the generation start)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        self._processor = tok
        model = AutoModelForCausalLM.from_pretrained(self.model_id, dtype=getattr(torch, self.dtype))
        model.to(self.device)
        model.eval()
        self._model = model

    def _generate_batch(self, batch: list[tuple[list[dict[str, str]], list[bytes]]]) -> list[str]:
        import torch

        tok = self._processor
        prompts = []
        for messages, image_blobs in batch:
            if image_blobs:
                raise ValueError("LocalLlm does not accept images (send image requests to LocalVlm)")
            prompts.append(tok.apply_chat_template(messages, add_generation_prompt=True,
                                                   tokenize=False))
        # the chat template already includes BOS, so do not add it again when tokenizing
        inputs = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False)
        inputs = inputs.to(self.device)
        with torch.inference_mode():
            out = self._model.generate(**inputs, max_new_tokens=self.max_new_tokens,
                                       do_sample=False, pad_token_id=tok.pad_token_id)
        gen = out[:, inputs["input_ids"].shape[1]:]
        texts = tok.batch_decode(gen, skip_special_tokens=True)
        self.total_usage["generated_tokens"] += int(gen.numel())
        return [t.strip() for t in texts]
