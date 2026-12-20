"""LLM/VLM API clients: OpenAI (default) or Gemini (all safety categories BLOCK_NONE).

- Common message format: [{"role": "system"|"user"|"assistant", "content": str}]
- Images are attached to the last user message (paths or bytes)
- Passing schema (a JSON Schema dict) requests structured output, stored in ChatResponse.parsed
- Responses are cached on disk by the sha256 of the request, so reruns are not billed twice
- Images are re-encoded to JPEG before sending to reduce transfer size (the cache key uses the original bytes)
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import logging
import math
import os
import random
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from tqdm import tqdm

from ..paths import bootstrap

logger = logging.getLogger(__name__)

# retries until an uploaded batch input file becomes visible (against "Cannot find file")
_BATCH_CREATE_RETRIES = 5
_BATCH_CREATE_BACKOFF_SEC = 2.0
# Even after batches.create succeeds, the batch can fail **asynchronously** because the file is
# not yet visible (all request_counts 0, error invalid_request "Cannot find file ...").
# No request was processed in that case, so the chunk is resubmitted (up to this many times)
_BATCH_SUBMIT_ATTEMPTS = 3

Message = dict[str, str]
ImageInput = "str | Path | bytes"


def load_api_key(provider: str, keys_path: str | Path = "configs/api_keys.json") -> str:
    """Read an API key from the (untracked) JSON key file, falling back to environment variables."""
    keys_path = Path(keys_path)
    if keys_path.exists():
        with open(keys_path, encoding="utf-8") as f:
            keys = json.load(f)
        key = keys.get(provider)
        if key and not key.startswith(("sk-...", "AIza...", "hf_...", "wandb-...")):
            return key
    env_var = {"openai": "OPENAI_API_KEY", "gemini": "GEMINI_API_KEY",
               "huggingface": "HF_TOKEN", "wandb": "WANDB_API_KEY"}[provider]
    key = os.environ.get(env_var)
    if not key:
        raise RuntimeError(
            f"API key not found: set '{provider}' in {keys_path} or the environment variable {env_var}"
        )
    return key


def configure_hf(keys_path: str | Path = "configs/api_keys.json",
                 cache_dir: str | Path | None = None) -> None:
    """Set Hugging Face authentication and cache location via environment variables.

    - HF_HOME: if cache_dir is not given, pre-parses `--config` / `--root` / `--hf-home` from
      the command line and applies the config's `paths.hf_home` (`paths.bootstrap()`). Defaults
      to `hf_home/` under the project (untracked). Pointing it at persistent storage avoids
      re-downloading models when the machine is recreated.
    - HF_TOKEN: read from 'huggingface' in api_keys.json or the existing environment variable.
      Needed for the first download of gated models (SD3.5 / Llama-3.1). Not an error if unset,
      since cached models or `hf auth login` work without it.

    huggingface_hub reads environment variables at import time, so call this before importing
    transformers / diffusers.
    """
    if cache_dir is None:
        bootstrap()  # fix HF_HOME from --config etc. in argv (kept if already set)
    else:
        os.environ.setdefault("HF_HOME", str(Path(cache_dir).expanduser()))
    try:
        os.environ["HF_TOKEN"] = load_api_key("huggingface", keys_path)
    except RuntimeError:
        logger.info("HF token not set (not needed if cached or logged in via hf auth login)")


def _image_bytes(image: Any) -> bytes:
    if isinstance(image, bytes):
        return image
    return Path(image).read_bytes()


_IMAGE_MAGIC = (
    (b"\x89PNG\r\n\x1a\n", "image/png"),
    (b"\xff\xd8\xff", "image/jpeg"),
    (b"GIF8", "image/gif"),
)


def _sniff_mime(blob: bytes) -> str:
    """Detect the MIME type of image bytes from magic bytes (image/png if unknown)."""
    for magic, mime in _IMAGE_MAGIC:
        if blob.startswith(magic):
            return mime
    if blob[:4] == b"RIFF" and blob[8:12] == b"WEBP":
        return "image/webp"
    return "image/png"


def _api_image_part(blob: bytes, jpeg_quality: int | None) -> tuple[bytes, str]:
    """Normalize an image for sending to an API; returns (bytes, MIME type).

    Even a 512x512 PNG is a few hundred KB, and embedding it as base64 (4/3x) easily pushes the
    Batch API input JSONL over its size limit. With jpeg_quality set, the image is re-encoded as
    JPEG and replaced only if that is actually smaller.

    This conversion happens only when building the request, after _cache_key() is computed, so
    it does not affect the API response cache keys (existing cache entries keep hitting).
    """
    mime = _sniff_mime(blob)
    if not jpeg_quality or mime == "image/jpeg":
        return blob, mime
    try:
        from PIL import Image

        im = Image.open(io.BytesIO(blob))
        if im.mode not in ("RGB", "L"):
            im = im.convert("RGB")
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=jpeg_quality)
    except Exception as e:  # unknown format, no Pillow, etc.: send the original bytes
        logger.debug("skipping JPEG re-encoding of image: %s", e)
        return blob, mime
    return (buf.getvalue(), "image/jpeg") if buf.tell() < len(blob) else (blob, mime)


# JSON Schema keywords allowed in strict structured output (anything else disables strict mode)
_STRICT_KEYWORDS = {"type", "properties", "required", "items", "enum", "anyOf",
                    "description", "title", "additionalProperties"}


def _strictify(schema: Any) -> Any | None:
    """Convert a schema to a form compatible with OpenAI strict structured output, or return None.

    Without strict, schema conformance is not guaranteed and the model occasionally echoes the
    schema itself back (valid JSON, so it parses and silently yields nothing downstream). Strict
    mode requires additionalProperties: false on every object and every property to be required,
    so only schemas meeting those conditions are converted; others are sent non-strict.

    Conversion happens only when building the request. _cache_key() uses the caller's original
    schema, so existing API cache entries are not invalidated.
    """
    if not isinstance(schema, dict) or set(schema) - _STRICT_KEYWORDS:
        return None
    node = dict(schema)
    if "anyOf" in node:
        branches = [_strictify(b) for b in node["anyOf"]]
        if any(b is None for b in branches):
            return None
        node["anyOf"] = branches
        return node
    if node.get("type") == "object":
        props = node.get("properties")
        if not isinstance(props, dict) or set(node.get("required") or []) != set(props):
            return None  # schemas with optional properties cannot be strict
        converted = {}
        for name, sub in props.items():
            sub2 = _strictify(sub)
            if sub2 is None:
                return None
            converted[name] = sub2
        node["properties"] = converted
        node["additionalProperties"] = False
        return node
    if node.get("type") == "array":
        items = _strictify(node.get("items"))
        if items is None:
            return None
        node["items"] = items
        return node
    return node


def _schema_shape_ok(parsed: Any, schema: dict | None) -> bool:
    """Light check that a response has the schema's top-level required keys.

    A minimal guard against caching responses that are valid JSON but something else (e.g. a
    schema echo). Not a strict validation (false positives would trigger retries and extra cost).
    """
    if not isinstance(schema, dict) or schema.get("type") != "object":
        return True
    required = schema.get("required") or []
    if not required:
        return True
    return isinstance(parsed, dict) and all(k in parsed for k in required)


def _unwrap_schema_echo(parsed: Any, schema: dict | None) -> Any:
    """Extract the content from a response wrapped in the schema skeleton
    ({"type":"object","properties":{"correct":false,"reason":"..."}}).

    This happens occasionally with gpt-5.x structured output. If the values under properties are
    actual values rather than schema definitions ({"type": ...} dicts), they are the real response.
    """
    if not isinstance(schema, dict) or not isinstance(parsed, dict):
        return parsed
    required = schema.get("required") or list((schema.get("properties") or {}).keys())
    if not required or all(k in parsed for k in required):
        return parsed
    inner = parsed.get("properties")
    if not isinstance(inner, dict) or not all(k in inner for k in required):
        return parsed
    if any(isinstance(inner[k], dict) and "type" in inner[k] for k in required):
        return parsed  # schema definitions, not values (a pure echo)
    return inner


def _extract_json(text: str) -> Any:
    """Strip code fences etc. and parse JSON."""
    text = text.strip()
    m = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    if m:
        text = m.group(1).strip()
    start = min((i for i in (text.find("{"), text.find("[")) if i >= 0), default=0)
    return json.loads(text[start:])


@dataclass
class ChatResponse:
    text: str
    parsed: Any = None
    usage: dict[str, int] = field(default_factory=dict)
    cached: bool = False


class ChatClient:
    """Provider-independent base class. Subclasses implement only _call()."""

    provider: str = "base"

    def __init__(
        self,
        model: str,
        api_key: str,
        cache_dir: str | Path | None = None,
        max_retries: int = 5,
        reasoning_effort: str | None = None,
        thinking_budget: int | None = None,
        use_batch: bool = False,
        batch_poll_seconds: int = 30,
        batch_timeout_seconds: int | None = None,
        batch_chunk_size: int = 20000,
        batch_chunk_bytes: int = 150_000_000,
        batch_parallel_jobs: int = 30,
        batch_min_chunk_size: int = 100,
        image_jpeg_quality: int | None = 85,
    ) -> None:
        self.model = model
        self.api_key = api_key
        self.reasoning_effort = reasoning_effort
        self.thinking_budget = thinking_budget
        self.use_batch = use_batch
        self.batch_poll_seconds = batch_poll_seconds
        self.batch_timeout_seconds = batch_timeout_seconds
        self.batch_chunk_size = batch_chunk_size
        self.batch_chunk_bytes = batch_chunk_bytes
        self.batch_parallel_jobs = max(1, batch_parallel_jobs)
        self.batch_min_chunk_size = max(1, batch_min_chunk_size)
        self.image_jpeg_quality = image_jpeg_quality
        self.cache_dir = Path(cache_dir) if cache_dir else None
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.max_retries = max_retries
        self._usage_lock = threading.Lock()
        self.total_usage = {"input_tokens": 0, "output_tokens": 0, "requests": 0, "cache_hits": 0}

    # ---- public API ---------------------------------------------------------

    def generate(
        self,
        messages: list[Message],
        images: list[Any] | None = None,
        schema: dict | None = None,
        max_tokens: int | None = None,
    ) -> ChatResponse:
        image_blobs = [_image_bytes(im) for im in (images or [])]
        cache_key = self._cache_key(messages, image_blobs, schema, max_tokens)
        cached = self._cache_get(cache_key, schema)
        if cached is not None:
            with self._usage_lock:
                self.total_usage["cache_hits"] += 1
            return cached

        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                resp = self._call(messages, image_blobs, schema, max_tokens)
                if schema is not None and resp.parsed is None:
                    resp.parsed = _extract_json(resp.text)
                resp.parsed = _unwrap_schema_echo(resp.parsed, schema)
                if not _schema_shape_ok(resp.parsed, schema):
                    raise ValueError(f"response lacks the schema's required keys: {resp.text[:120]!r}")
                self._record_usage(resp)
                self._cache_put(cache_key, resp)
                return resp
            except Exception as e:  # retry rate limits, transient errors, and JSON parse failures alike
                last_err = e
                wait = min(60.0, (2.0**attempt) + random.random())
                logger.warning("%s API failed (attempt %d/%d): %s - waiting %.1fs",
                               self.provider, attempt + 1, self.max_retries, e, wait)
                time.sleep(wait)
        raise RuntimeError(f"{self.provider} API call failed {self.max_retries} times") from last_err

    def generate_many(
        self,
        requests: list[dict[str, Any]],
        max_concurrency: int = 8,
        desc: str = "api",
    ) -> list[ChatResponse | None]:
        """requests: list of generate() kwargs. Failed elements are None (and logged).

        With use_batch=True, runs through the Batch API (50% off input/output). Failures stay None;
        a rerun resubmits only requests that miss the cache.
        """
        if self.use_batch:
            try:
                return self._generate_many_batch(requests, desc=desc)
            except NotImplementedError:
                logger.warning("%s does not support the Batch API; falling back to synchronous calls", self.provider)

        results: list[ChatResponse | None] = [None] * len(requests)

        def _one(i: int) -> None:
            try:
                results[i] = self.generate(**requests[i])
            except Exception as e:
                logger.error("request %d failed: %s", i, e)

        with ThreadPoolExecutor(max_workers=max_concurrency) as pool:
            list(tqdm(pool.map(_one, range(len(requests))), total=len(requests), desc=desc))
        return results

    def usage_summary(self) -> dict[str, int]:
        return dict(self.total_usage)

    # ---- batch --------------------------------------------------------------

    def _generate_many_batch(
        self, requests: list[dict[str, Any]], desc: str = "api",
    ) -> list[ChatResponse | None]:
        """Skip cached requests, deduplicate identical ones, and submit the rest to the Batch API in chunks."""
        results: list[ChatResponse | None] = [None] * len(requests)
        pending: dict[str, dict[str, Any]] = {}   # cache_key -> normalized request
        key_indices: dict[str, list[int]] = {}
        for i, req in enumerate(requests):
            blobs = [_image_bytes(im) for im in (req.get("images") or [])]
            norm = {"messages": req["messages"], "images": blobs,
                    "schema": req.get("schema"), "max_tokens": req.get("max_tokens")}
            key = self._cache_key(norm["messages"], blobs, norm["schema"], norm["max_tokens"])
            cached = self._cache_get(key, norm["schema"])
            if cached is not None:
                with self._usage_lock:
                    self.total_usage["cache_hits"] += 1
                results[i] = cached
                continue
            pending.setdefault(key, norm)
            key_indices.setdefault(key, []).append(i)
        if not pending:
            return results

        if not self._supports_batch():
            raise NotImplementedError

        def _absorb(responses: dict[str, ChatResponse | None]) -> None:
            """Validate and cache batch responses and write them into results (called on the main thread)."""
            for key, resp in responses.items():
                if resp is None or key not in pending:
                    continue
                if pending[key]["schema"] is not None and resp.parsed is None:
                    try:
                        resp.parsed = _extract_json(resp.text)
                    except Exception as e:
                        logger.error("%s: JSON parse failed (resubmitted on rerun): %s", desc, e)
                        continue
                resp.parsed = _unwrap_schema_echo(resp.parsed, pending[key]["schema"])
                # do not cache valid JSON whose content does not match the schema
                # (otherwise reruns would keep returning the same broken response)
                if not _schema_shape_ok(resp.parsed, pending[key]["schema"]):
                    logger.error("%s: response lacks the schema's required keys (resubmitted "
                                 "on rerun): %r", desc, resp.text[:120])
                    continue
                self._record_usage(resp)
                self._cache_put(key, resp)
                for i in key_indices.get(key, []):
                    results[i] = resp

        # sort keys so chunking is deterministic (reruns after interruption reconnect to the same jobs)
        keys = sorted(pending)
        logger.info("%s: of %d requests, %d cached, %d keys to batch (after deduplication)",
                    desc, len(requests), sum(r is not None for r in results), len(keys))

        # collect still-pending submitted jobs first (no resubmission even if chunk boundaries moved)
        _absorb(self._harvest_batch_jobs(pending, desc))
        todo = [k for k in keys if all(results[i] is None for i in key_indices[k])]
        if not todo:
            return results

        chunks = self._split_chunks(todo, pending)
        if len(chunks) > 1:
            logger.info("%s: split into %d chunks, submitting up to %d in parallel (per job max %d requests / %.0fMB)",
                        desc, len(chunks), self.batch_parallel_jobs,
                        self._chunk_capacity(len(todo)), self.batch_chunk_bytes / 1e6)
        with ThreadPoolExecutor(max_workers=self.batch_parallel_jobs) as pool:
            futures = {
                pool.submit(self._batch_call, {k: pending[k] for k in chunk},
                            f"{desc}#{ci}"): ci
                for ci, chunk in enumerate(chunks)
            }
            for fut in tqdm(as_completed(futures), total=len(futures),
                            desc=f"{desc} (batch jobs)"):
                try:
                    _absorb(fut.result())
                except Exception as e:
                    logger.error("%s: batch chunk %d failed: %s (lower api.batch_parallel_jobs if "
                                 "hitting the provider's queue limit; unfinished requests are "
                                 "resubmitted on rerun)", desc, futures[fut], e)
        failed = sum(1 for r in results if r is None)
        if failed:
            logger.warning("%s: %d/%d requests unfinished (a rerun resubmits only cache misses)",
                           desc, failed, len(requests))
        return results

    def _api_images(self, blobs: list[bytes]) -> list[tuple[bytes, str]]:
        """Normalize image bytes for sending to the API (list of (bytes, mime))."""
        return [_api_image_part(b, self.image_jpeg_quality) for b in blobs]

    def _batch_line_bytes(self, norm: dict[str, Any]) -> int:
        """Approximate byte size of one batch JSONL line (for estimating chunk splits).

        Images are embedded as base64 (4/3x) for every provider, so the estimate is provider
        independent. The re-encoded result is discarded and re-encoded when building the request,
        which costs a few ms per image, negligible against batch job latency.
        """
        n = len(json.dumps(norm["messages"], ensure_ascii=False).encode())
        n += len(json.dumps(norm.get("schema") or {}, ensure_ascii=False).encode())
        for blob, _mime in self._api_images(norm.get("images") or []):
            n += (len(blob) + 2) // 3 * 4 + 64  # base64 length + JSON keys/escaping
        return n + 256

    def _chunk_capacity(self, n_keys: int) -> int:
        """Max requests per batch job.

        Capped at `batch_chunk_size` and reduced **until the number of chunks reaches
        `batch_parallel_jobs`** (several parallel jobs finish faster than one huge job).
        `batch_min_chunk_size` is the lower bound so small runs do not create many tiny jobs.
        """
        want = math.ceil(n_keys / self.batch_parallel_jobs) if n_keys else 1
        return max(1, min(self.batch_chunk_size, max(want, self.batch_min_chunk_size)))

    def _split_chunks(
        self, keys: list[str], pending: dict[str, dict[str, Any]],
    ) -> list[list[str]]:
        """Split into chunks by both a count limit and a byte limit (greedy, deterministic).

        Splitting by count alone lets requests with images exceed the input file size limit
        (200MB for OpenAI) and get rejected wholesale with 413. Depends only on the sorted keys and
        a deterministic estimate, so reruns reproduce the same boundaries and reconnect to submitted jobs.
        """
        cap = self._chunk_capacity(len(keys))
        chunks: list[list[str]] = []
        cur: list[str] = []
        cur_bytes = 0
        for key in keys:
            size = self._batch_line_bytes(pending[key])
            if cur and (len(cur) >= cap
                        or cur_bytes + size > self.batch_chunk_bytes):
                chunks.append(cur)
                cur, cur_bytes = [], 0
            if not cur and size > self.batch_chunk_bytes:
                logger.warning("a single request exceeds the %.0fMB limit (%.0fMB); "
                               "submitting it as its own chunk, which may fail",
                               self.batch_chunk_bytes / 1e6, size / 1e6)
            cur.append(key)
            cur_bytes += size
        if cur:
            chunks.append(cur)
        return chunks

    def _supports_batch(self) -> bool:
        """Whether this client implements the Batch API (otherwise falls back to synchronous calls)."""
        cls = type(self)
        return (cls._batch_submit is not ChatClient._batch_submit
                or cls._batch_call is not ChatClient._batch_call)

    def _batch_call(
        self, pending: dict[str, dict[str, Any]], desc: str,
    ) -> dict[str, ChatResponse | None]:
        """Submit one chunk and collect its results. Returns {cache_key: ChatResponse|None}.

        If already submitted, reconnects via the registry instead of resubmitting (no double billing).
        """
        chunk_id = self._chunk_id(list(pending))
        reg = self._registry_load(chunk_id)
        if reg:
            logger.info("%s: reconnecting to submitted batch %s", desc, reg.get("job_id"))
            out = self._batch_collect(reg, chunk_id, desc)
            if out is not None:
                return out
            self._registry_clear(chunk_id)  # job missing or died without processing anything -> submit anew
        # collect returns None when the job is as good as nonexistent (e.g. failed asynchronously
        # before the upload became visible, with no request processed). Nothing was billed, so the
        # chunk is resubmitted (bounded, so permanent failures do not loop)
        for attempt in range(_BATCH_SUBMIT_ATTEMPTS):
            if attempt:
                logger.warning("%s: batch ended without processing any request; resubmitting (attempt %d/%d)",
                               desc, attempt + 1, _BATCH_SUBMIT_ATTEMPTS)
            reg = self._batch_submit(pending, chunk_id, desc)
            self._registry_save(chunk_id, reg)
            out = self._batch_collect(reg, chunk_id, desc)
            if out is not None:
                return out
            self._registry_clear(chunk_id)
        logger.error("%s: batch not processed after %d submission attempts (unfinished requests resubmitted on rerun)",
                     desc, _BATCH_SUBMIT_ATTEMPTS)
        return {}

    def _batch_submit(
        self, pending: dict[str, dict[str, Any]], chunk_id: str, desc: str,
    ) -> dict[str, Any]:
        """Submit one batch job and return the info to store in the registry (job_id / keymap)."""
        raise NotImplementedError

    def _batch_collect(
        self, reg: dict[str, Any], chunk_id: str, desc: str,
    ) -> dict[str, ChatResponse | None] | None:
        """Wait for a submitted job to finish and collect its results.

        Returns {cache_key: ChatResponse|None}; None if the job cannot be retrieved (safe to
        resubmit), {} if waiting timed out (the job is kept).
        """
        raise NotImplementedError

    def _harvest_batch_jobs(
        self, pending: dict[str, dict[str, Any]], desc: str,
    ) -> dict[str, ChatResponse | None]:
        """First collect results for the needed keys from submitted jobs left in the registry.

        Chunk boundaries depend on the set of uncached keys, so if an interrupted run left some
        keys cached, the boundaries shift, chunk_ids no longer match, and submitted jobs are lost.
        Resubmitting would **bill the same requests again**, so submitted jobs are found by key
        overlap and collected (especially relevant with parallel submission).
        """
        d = self.cache_dir / "batch_jobs" if self.cache_dir else None
        if d is None or not d.exists():
            return {}
        targets: list[tuple[str, dict]] = []
        need = set(pending)
        for path in sorted(d.glob(f"{self.provider}-*.json")):
            chunk_id = path.stem.split("-", 1)[1]
            reg = self._registry_load(chunk_id)
            if not reg or not (set(reg.get("keymap", {}).values()) & need):
                continue  # leave jobs unrelated to the current requests alone
            targets.append((chunk_id, reg))
        if not targets:
            return {}
        logger.info("%s: collecting first from %d previously submitted batches", desc, len(targets))

        out: dict[str, ChatResponse | None] = {}
        with ThreadPoolExecutor(max_workers=self.batch_parallel_jobs) as pool:
            futures = {pool.submit(self._batch_collect, reg, cid, f"{desc}(resume)"): cid
                       for cid, reg in targets}
            for fut in as_completed(futures):
                cid = futures[fut]
                try:
                    got = fut.result()
                except Exception as e:
                    logger.warning("%s: failed to collect submitted batch %s: %s", desc, cid, e)
                    continue
                if got is None:  # job is gone (expired etc.)
                    self._registry_clear(cid)
                    continue
                # drop responses for keys not needed now (they should already be cached)
                out.update({k: r for k, r in got.items() if k in need})
        return out

    def _poll_batch(self, fetch, is_done, label: str):
        """Poll job state with fetch() until is_done. Returns None on timeout (the job is kept)."""
        start = time.monotonic()
        while True:
            job = fetch()
            if is_done(job):
                return job
            if (self.batch_timeout_seconds is not None
                    and time.monotonic() - start > self.batch_timeout_seconds):
                logger.warning("%s: not finished within %d s; the job keeps running and a later "
                               "rerun reconnects and collects the results", label, self.batch_timeout_seconds)
                return None
            time.sleep(self.batch_poll_seconds)

    # job registry: records submitted batch IDs so reruns after interruption reconnect (no double billing)
    def _registry_path(self, chunk_id: str) -> Path | None:
        if not self.cache_dir:
            return None
        d = self.cache_dir / "batch_jobs"
        d.mkdir(parents=True, exist_ok=True)
        return d / f"{self.provider}-{chunk_id}.json"

    def _registry_load(self, chunk_id: str) -> dict | None:
        path = self._registry_path(chunk_id)
        if path is None or not path.exists():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return None

    def _registry_save(self, chunk_id: str, data: dict) -> None:
        path = self._registry_path(chunk_id)
        if path is not None:
            path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    def _registry_clear(self, chunk_id: str) -> None:
        path = self._registry_path(chunk_id)
        if path is not None and path.exists():
            path.unlink()

    @staticmethod
    def _chunk_id(keys: list[str]) -> str:
        return hashlib.sha256("\n".join(keys).encode()).hexdigest()[:16]

    # ---- internals ----------------------------------------------------------

    def _call(
        self, messages: list[Message], images: list[bytes],
        schema: dict | None, max_tokens: int | None,
    ) -> ChatResponse:
        raise NotImplementedError

    def _record_usage(self, resp: ChatResponse) -> None:
        with self._usage_lock:
            self.total_usage["requests"] += 1
            self.total_usage["input_tokens"] += resp.usage.get("input_tokens", 0)
            self.total_usage["output_tokens"] += resp.usage.get("output_tokens", 0)

    def _cache_key(self, messages, image_blobs, schema, max_tokens) -> str:
        payload_dict = {
            "provider": self.provider,
            "model": self.model,
            "messages": messages,
            "images": [hashlib.sha256(b).hexdigest() for b in image_blobs],
            "schema": schema,
            "max_tokens": max_tokens,
        }
        # omitted from the key when unset (keeps compatibility with existing cache entries)
        if self.reasoning_effort is not None:
            payload_dict["reasoning_effort"] = self.reasoning_effort
        if self.thinking_budget is not None:
            payload_dict["thinking_budget"] = self.thinking_budget
        payload = json.dumps(payload_dict, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(payload.encode()).hexdigest()

    def _cache_get(self, key: str, schema: dict | None = None) -> ChatResponse | None:
        if not self.cache_dir:
            return None
        path = self.cache_dir / f"{key}.json"
        if not path.exists():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            resp = ChatResponse(text=data["text"], parsed=data.get("parsed"),
                                usage=data.get("usage", {}), cached=True)
        except Exception:
            return None
        # treat cached responses that do not match the schema (saved before validation existed)
        # as misses and refetch; otherwise a broken response would hit forever
        resp.parsed = _unwrap_schema_echo(resp.parsed, schema)
        if not _schema_shape_ok(resp.parsed, schema):
            logger.warning("cached response lacks the schema's required keys; refetching: %s",
                           path.name)
            return None
        return resp

    def _cache_put(self, key: str, resp: ChatResponse) -> None:
        if not self.cache_dir:
            return
        path = self.cache_dir / f"{key}.json"
        path.write_text(
            json.dumps({"text": resp.text, "parsed": resp.parsed, "usage": resp.usage},
                       ensure_ascii=False),
            encoding="utf-8",
        )


class OpenAIClient(ChatClient):
    provider = "openai"

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        from openai import OpenAI  # lazy import (other features work without it installed)

        self._client = OpenAI(api_key=self.api_key)

    def _request_body(self, messages, images, schema, max_tokens) -> dict[str, Any]:
        """Build the request body shared by synchronous calls and Batch JSONL."""
        oai_messages = []
        for i, m in enumerate(messages):
            content: Any = m["content"]
            if images and i == len(messages) - 1 and m["role"] == "user":
                parts = [{"type": "text", "text": m["content"]}]
                for blob, mime in self._api_images(images):
                    b64 = base64.b64encode(blob).decode()
                    parts.append({"type": "image_url",
                                  "image_url": {"url": f"data:{mime};base64,{b64}"}})
                content = parts
            oai_messages.append({"role": m["role"], "content": content})

        body: dict[str, Any] = {"model": self.model, "messages": oai_messages}
        if self.reasoning_effort is not None:
            body["reasoning_effort"] = self.reasoning_effort
        if max_tokens is not None:
            body["max_completion_tokens"] = max_tokens
        if schema is not None:
            # schemas convertible to strict form are sent with strict: true so the API prevents
            # differently shaped JSON (e.g. schema echoes); others (e.g. with optional
            # properties) are sent non-strict
            strict = _strictify(schema)
            json_schema: dict[str, Any] = {"name": "response",
                                           "schema": strict if strict else schema}
            if strict is not None:
                json_schema["strict"] = True
            body["response_format"] = {"type": "json_schema", "json_schema": json_schema}
        return body

    @staticmethod
    def _response_from_dict(body: dict[str, Any]) -> ChatResponse:
        """Convert a chat.completions response (JSON dict) to ChatResponse (sync and batch)."""
        text = (body["choices"][0]["message"].get("content")) or ""
        u = body.get("usage") or {}
        usage = {"input_tokens": u.get("prompt_tokens", 0),
                 "output_tokens": u.get("completion_tokens", 0)}
        return ChatResponse(text=text, usage=usage)

    def _call(self, messages, images, schema, max_tokens) -> ChatResponse:
        resp = self._client.chat.completions.create(
            **self._request_body(messages, images, schema, max_tokens))
        return self._response_from_dict(resp.model_dump())

    def _batch_submit(self, pending, chunk_id, desc) -> dict[str, Any]:
        keys = list(pending)
        keymap = {f"{j}|{k[:40]}": k for j, k in enumerate(keys)}
        # the input JSONL can reach hundreds of MB with base64 images, so it is streamed to a
        # temporary file instead of being concatenated in memory
        tmp_dir = (self.cache_dir or Path(".")) / "batch_tmp"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        tmp = tmp_dir / f"{self.provider}-{chunk_id}.jsonl"
        with open(tmp, "w", encoding="utf-8") as f:
            for cid, key in keymap.items():
                f.write(json.dumps({"custom_id": cid, "method": "POST",
                                    "url": "/v1/chat/completions",
                                    "body": self._request_body(**pending[key])},
                                   ensure_ascii=False) + "\n")
        size = tmp.stat().st_size
        try:
            with open(tmp, "rb") as fh:
                file = self._client.files.create(
                    file=(f"batch-{chunk_id}.jsonl", fh), purpose="batch")
        except Exception as e:
            raise RuntimeError(
                f"files.create failed (input {size / 1e6:.0f}MB / {len(keys)} requests): {e}"
                " (if the size limit was exceeded, lower api.batch_chunk_bytes)") from e
        finally:
            tmp.unlink(missing_ok=True)
        # Right after upload, the returned file_id may not yet be visible to batch creation
        # (batches.create fails immediately with invalid_request "Cannot find file ...").
        # More likely with many parallel uploads; unrelated to job size.
        # Wait until the file is visible before creating, and retry if still rejected.
        job = None
        last_err: Exception | None = None
        for attempt in range(_BATCH_CREATE_RETRIES):
            if attempt:
                time.sleep(_BATCH_CREATE_BACKOFF_SEC * (2 ** (attempt - 1)))
            try:
                f = self._client.files.retrieve(file.id)   # confirm visibility before referencing
                status = getattr(f, "status", None)
                if status in ("uploaded", "pending"):      # not processed yet -> wait and recheck
                    raise RuntimeError(f"input file not processed yet (status={status})")
                if status == "error":
                    raise RuntimeError(f"input file processing failed (status={status})")
                job = self._client.batches.create(input_file_id=file.id,
                                                  endpoint="/v1/chat/completions",
                                                  completion_window="24h")
                break
            except Exception as e:  # noqa: BLE001 - absorb transient errors while waiting for visibility
                last_err = e
                logger.warning("%s: retrying batch creation %d/%d (file=%s): %s",
                               desc, attempt + 1, _BATCH_CREATE_RETRIES - 1, file.id, e)
        if job is None:
            raise RuntimeError(
                f"batches.create failed ({_BATCH_CREATE_RETRIES} attempts, file={file.id}): {last_err}"
            )
        logger.info("%s: submitted batch %s (%d requests); polling until done (every %ds)",
                    desc, job.id, len(keys), self.batch_poll_seconds)
        return {"job_id": job.id, "keymap": keymap}

    def _batch_collect(self, reg, chunk_id, desc) -> dict[str, ChatResponse | None] | None:
        keymap = reg["keymap"]
        job_id = reg["job_id"]
        try:
            self._client.batches.retrieve(job_id)
        except Exception as e:
            logger.warning("%s: failed to retrieve job %s (submitting anew): %s", desc, job_id, e)
            return None

        terminal = ("completed", "failed", "expired", "cancelled")
        job = self._poll_batch(
            fetch=lambda: self._client.batches.retrieve(job_id),
            is_done=lambda j: j.status in terminal,
            label=f"{desc}(openai batch)")
        if job is None:  # timeout: keep the job and the registry entry
            return {}

        keys = list(keymap.values())
        out: dict[str, ChatResponse | None] = {}
        if job.output_file_id:
            for line in self._client.files.content(job.output_file_id).text.splitlines():
                rec = json.loads(line)
                key = keymap.get(rec.get("custom_id"))
                resp = rec.get("response") or {}
                if key is None or rec.get("error") or resp.get("status_code") != 200:
                    logger.error("%s: batch item failed: %s", desc,
                                 rec.get("error") or resp.get("status_code"))
                    continue
                out[key] = self._response_from_dict(resp["body"])
        if job.error_file_id:
            errs = self._client.files.content(job.error_file_id).text.splitlines()
            logger.error("%s: %d errors in batch (e.g. %s)", desc, len(errs), errs[:2])
        self._registry_clear(chunk_id)
        if job.status != "completed":
            logger.error("%s: batch %s ended with status=%s (collected %d/%d)",
                         desc, job.id, job.status, len(out), len(keys))
        counts = getattr(job, "request_counts", None)
        if (job.status == "failed" and not out and not job.output_file_id
                and not getattr(counts, "total", 0)):
            # the whole batch was rejected without processing any request (typically
            # invalid_request "Cannot find file ..." for a file_id not yet visible after files.create).
            # Nothing was billed, so return None and let the caller (_batch_call) resubmit
            errors = getattr(getattr(job, "errors", None), "data", None) or []
            for e in errors[:3]:
                logger.error("%s: batch-level error: %s | %s", desc,
                             getattr(e, "code", None), (getattr(e, "message", "") or "")[:200])
            return None
        return out


class GeminiClient(ChatClient):
    """google-genai SDK client. Safety filters are BLOCK_NONE for all categories (for research audit prompts).

    The 2.5 series has thinking on by default and bills thinking tokens at the output rate, so
    cost is controlled with thinking_budget (0 = off / -1 = dynamic).
    """

    provider = "gemini"

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        from google import genai

        self._genai = genai
        self._client = genai.Client(api_key=self.api_key)

    def _safety_settings(self):
        from google.genai import types

        categories = [
            types.HarmCategory.HARM_CATEGORY_HARASSMENT,
            types.HarmCategory.HARM_CATEGORY_HATE_SPEECH,
            types.HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT,
            types.HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT,
            types.HarmCategory.HARM_CATEGORY_CIVIC_INTEGRITY,
        ]
        return [
            types.SafetySetting(category=c, threshold=types.HarmBlockThreshold.BLOCK_NONE)
            for c in categories
        ]

    def _build_contents(self, messages, images, schema):
        """Convert messages to SDK contents (sync and batch)."""
        from google.genai import types

        system_instruction = None
        contents: list[Any] = []
        for m in messages:
            if m["role"] == "system":
                system_instruction = m["content"]
                continue
            role = "user" if m["role"] == "user" else "model"
            contents.append(types.Content(role=role, parts=[types.Part(text=m["content"])]))
        if images and contents:
            for blob, mime in self._api_images(images):
                contents[-1].parts.append(
                    types.Part.from_bytes(data=blob, mime_type=mime)
                )
        if schema is not None and contents:
            # avoid SDK schema type differences: use JSON mode plus a schema instruction in the prompt
            schema_note = "\n\nRespond ONLY with JSON matching this JSON Schema:\n" + json.dumps(schema)
            contents[-1].parts.insert(0, types.Part(text=schema_note))
        return system_instruction, contents

    def _call(self, messages, images, schema, max_tokens) -> ChatResponse:
        from google.genai import types

        system_instruction, contents = self._build_contents(messages, images, schema)
        config_kwargs: dict[str, Any] = {
            "safety_settings": self._safety_settings(),
            "system_instruction": system_instruction,
        }
        if self.thinking_budget is not None:
            config_kwargs["thinking_config"] = types.ThinkingConfig(
                thinking_budget=self.thinking_budget
            )
        if max_tokens is not None:
            config_kwargs["max_output_tokens"] = max_tokens
        if schema is not None:
            config_kwargs["response_mime_type"] = "application/json"

        resp = self._client.models.generate_content(
            model=self.model,
            contents=contents,
            config=types.GenerateContentConfig(**config_kwargs),
        )
        text = resp.text or ""
        usage = {}
        meta = getattr(resp, "usage_metadata", None)
        if meta is not None:
            usage = {"input_tokens": getattr(meta, "prompt_token_count", 0) or 0,
                     "output_tokens": getattr(meta, "candidates_token_count", 0) or 0}
        return ChatResponse(text=text, usage=usage)

    def _request_json(self, messages, images, schema, max_tokens) -> dict[str, Any]:
        """Build a GenerateContentRequest (JSON dict) for Batch JSONL.

        proto-JSON accepts both snake_case and camelCase, so the SDK types' to_json_dict()
        (camelCase) may be mixed with top-level snake_case keys.
        """
        system_instruction, contents = self._build_contents(messages, images, schema)
        req: dict[str, Any] = {
            "contents": [c.to_json_dict() for c in contents],
            "safety_settings": [s.to_json_dict() for s in self._safety_settings()],
        }
        if system_instruction is not None:
            req["system_instruction"] = {"parts": [{"text": system_instruction}]}
        gen_cfg: dict[str, Any] = {}
        if self.thinking_budget is not None:
            gen_cfg["thinking_config"] = {"thinking_budget": self.thinking_budget}
        if max_tokens is not None:
            gen_cfg["max_output_tokens"] = max_tokens
        if schema is not None:
            gen_cfg["response_mime_type"] = "application/json"
        if gen_cfg:
            req["generation_config"] = gen_cfg
        return req

    @staticmethod
    def _response_from_batch_dict(resp: dict[str, Any]) -> ChatResponse:
        """Convert a response (JSON dict) from the batch result JSONL to ChatResponse."""
        cands = resp.get("candidates") or []
        parts = ((cands[0].get("content") or {}).get("parts") or []) if cands else []
        text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
        meta = resp.get("usageMetadata") or resp.get("usage_metadata") or {}
        usage = {"input_tokens": meta.get("promptTokenCount")
                 or meta.get("prompt_token_count") or 0,
                 "output_tokens": meta.get("candidatesTokenCount")
                 or meta.get("candidates_token_count") or 0}
        return ChatResponse(text=text, usage=usage)

    def _batch_submit(self, pending, chunk_id, desc) -> dict[str, Any]:
        from google.genai import types

        keys = list(pending)
        keymap = {f"{j}|{k[:40]}": k for j, k in enumerate(keys)}
        tmp_dir = (self.cache_dir or Path(".")) / "batch_tmp"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        tmp = tmp_dir / f"{self.provider}-{chunk_id}.jsonl"
        with open(tmp, "w", encoding="utf-8") as f:
            for cid, key in keymap.items():
                f.write(json.dumps({"key": cid,
                                    "request": self._request_json(**pending[key])},
                                   ensure_ascii=False) + "\n")
        try:
            uploaded = self._client.files.upload(
                file=str(tmp),
                config=types.UploadFileConfig(display_name=f"batch-{chunk_id}",
                                              mime_type="jsonl"))
        except Exception as e:
            raise RuntimeError(f"files.upload failed: {e}") from e
        # the upload may still be PROCESSING right after upload, so wait for ACTIVE
        for _ in range(30):
            state = getattr(uploaded.state, "name", str(uploaded.state))
            if state == "ACTIVE":
                break
            if state == "FAILED":
                raise RuntimeError(f"processing of uploaded file failed: {uploaded.name}")
            time.sleep(2)
            uploaded = self._client.files.get(name=uploaded.name)
        try:
            job = self._client.batches.create(model=self.model, src=uploaded.name)
        except Exception as e:
            hint = ""
            if "FAILED_PRECONDITION" in str(e):
                hint = (" (the Gemini Batch API is not available on the free tier: enable billing "
                        "(Tier 1+) or switch to synchronous calls with --no-batch / api.use_batch: false)")
            raise RuntimeError(f"batches.create failed: {e}{hint}") from e
        logger.info("%s: submitted batch %s (%d requests); polling until done (every %ds)",
                    desc, job.name, len(keys), self.batch_poll_seconds)
        tmp.unlink(missing_ok=True)
        return {"job_id": job.name, "keymap": keymap}

    def _batch_collect(self, reg, chunk_id, desc) -> dict[str, ChatResponse | None] | None:
        keymap = reg["keymap"]
        job_name = reg["job_id"]
        try:
            self._client.batches.get(name=job_name)
        except Exception as e:
            logger.warning("%s: failed to retrieve job %s (submitting anew): %s", desc, job_name, e)
            return None

        terminal = ("JOB_STATE_SUCCEEDED", "JOB_STATE_FAILED",
                    "JOB_STATE_CANCELLED", "JOB_STATE_EXPIRED")
        job = self._poll_batch(
            fetch=lambda: self._client.batches.get(name=job_name),
            is_done=lambda j: j.state and j.state.name in terminal,
            label=f"{desc}(gemini batch)")
        if job is None:  # timeout: keep the job and the registry entry
            return {}

        keys = list(keymap.values())
        out: dict[str, ChatResponse | None] = {}
        if job.dest and job.dest.file_name:
            data = self._client.files.download(file=job.dest.file_name)
            for line in data.decode("utf-8").splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                key = keymap.get(rec.get("key"))
                resp = rec.get("response")
                if key is None or rec.get("error") or not resp:
                    logger.error("%s: batch item failed: %s", desc, rec.get("error"))
                    continue
                out[key] = self._response_from_batch_dict(resp)
        self._registry_clear(chunk_id)
        if job.state.name != "JOB_STATE_SUCCEEDED":
            logger.error("%s: batch %s ended with state=%s (collected %d/%d)",
                         desc, job.name, job.state.name, len(out), len(keys))
        return out


def create_client(
    provider: str,
    model: str,
    keys_path: str | Path = "configs/api_keys.json",
    cache_dir: str | Path | None = None,
    reasoning_effort: str | None = None,
    thinking_budget: int | None = None,
    use_batch: bool = False,
    batch_poll_seconds: int = 30,
    batch_timeout_seconds: int | None = None,
    batch_chunk_size: int = 20000,
    batch_chunk_bytes: int = 150_000_000,
    batch_parallel_jobs: int = 30,
    batch_min_chunk_size: int = 100,
    image_jpeg_quality: int | None = 85,
) -> ChatClient:
    """reasoning_effort is for OpenAI reasoning models (minimal|low|medium|high); ignored by Gemini.
    thinking_budget is Gemini's thinking-token limit (0 = off / -1 = dynamic); ignored by OpenAI.
    use_batch=True runs generate_many() through the Batch API (50% off, up to 24h)."""
    key = load_api_key(provider, keys_path)
    batch_kwargs = dict(use_batch=use_batch, batch_poll_seconds=batch_poll_seconds,
                        batch_timeout_seconds=batch_timeout_seconds,
                        batch_chunk_size=batch_chunk_size,
                        batch_chunk_bytes=batch_chunk_bytes,
                        batch_parallel_jobs=batch_parallel_jobs,
                        batch_min_chunk_size=batch_min_chunk_size,
                        image_jpeg_quality=image_jpeg_quality)
    if provider == "openai":
        return OpenAIClient(model, key, cache_dir=cache_dir,
                            reasoning_effort=reasoning_effort, **batch_kwargs)
    if provider == "gemini":
        return GeminiClient(model, key, cache_dir=cache_dir,
                            thinking_budget=thinking_budget, **batch_kwargs)
    raise ValueError(f"unknown provider: {provider} (openai | gemini)")
