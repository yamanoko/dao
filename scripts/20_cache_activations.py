#!/usr/bin/env python
"""[GPU] Generate images with SD3.5 Medium while caching residual-stream activations.

Saved per sample: activation safetensors (img/txt x layer x step, bf16), final image PNG,
decoded x0-prediction JPEGs for each captured step (for baseline (a); `capture.x0_previews`
can restrict them to heldout or disable them), and metadata (sigmas, seed, ...).

When `capture.batch_size` (or `--batch-size`) > 1, B images are generated per pipe call and
saving (storage writes) runs in background threads in parallel with the next batch.
Each sample's initial noise comes from a generator seeded with its own seed (same initial
latent as one-at-a-time generation).

Examples:
    python scripts/20_cache_activations.py --config configs/reading.yaml --limit 8   # debug test
    python scripts/20_cache_activations.py --config configs/reading.yaml --shard 0/8 # production shard
    python scripts/20_cache_activations.py --config ... --batch-size 32   # batched generation
"""
from __future__ import annotations

import argparse
import logging
import socket
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from diffusion_ao.api.clients import configure_hf

configure_hf()  # HF_TOKEN / HF_HOME must be set before huggingface_hub is imported

import torch

from diffusion_ao.activations.capture import (
    BatchCaptureSession,
    CaptureSession,
    txt_nonpad_indices,
)
from diffusion_ao.activations.x0_decode import decode_latents_to_images
from diffusion_ao.config import load_config
from diffusion_ao.dataset.cache_io import (
    append_manifest,
    append_manifest_many,
    read_jsonl,
    read_manifest,
    retry_write,
    save_sample,
)
from diffusion_ao.io_retry import retry_mkdir
from diffusion_ao.paths import add_path_args, apply_path_args
from diffusion_ao.reporting import ExperimentRun

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}


def parse_shard(s: str) -> tuple[int, int]:
    i, n = s.split("/")
    i, n = int(i), int(n)
    if not (0 <= i < n):
        raise ValueError(f"invalid shard spec: {s}")
    return i, n


# Number of prompts whose embeddings are computed at once. Each takes about 5.5MB of CPU RAM
# (prompt_embeds [1,333,4096] plus the negative), so computing all of them up front runs out
# of memory at tens of thousands of prompts.
EMBED_CHUNK = 2000

TEXT_ENCODER_NAMES = ("text_encoder", "text_encoder_2", "text_encoder_3")


def detach_text_encoders(pipe) -> dict:
    """Detach the text encoders from pipe, move them to CPU, and return references to them.

    This frees VRAM (T5-XXL alone is about 9.5GB). If they stay attached after `.to("cpu")`,
    diffusers' `_execution_device` resolves to CPU and prepare_latents requests cpu latents,
    which conflicts with a cuda generator, so they must be removed from pipe.
    """
    encoders = {}
    for name in TEXT_ENCODER_NAMES:
        mod = getattr(pipe, name, None)
        encoders[name] = mod
        if mod is not None:
            mod.to("cpu")
            setattr(pipe, name, None)
    torch.cuda.empty_cache()
    return encoders


@torch.no_grad()
def iter_prompt_embeds(pipe, texts: list[str], device: str, max_seq_len: int,
                       encoders: dict, chunk: int = EMBED_CHUNK):
    """Yield embeddings while computing them chunk by chunk (never holds all of them in RAM).

    The text encoders stay on CPU and are moved to GPU only while a chunk is computed
    (faster than reloading from disk, and they do not occupy VRAM during generation).
    """
    for i in range(0, len(texts), chunk):
        for name, mod in encoders.items():
            if mod is not None:
                setattr(pipe, name, mod.to(device))
        embeds = encode_all_prompts(pipe, texts[i : i + chunk], device, max_seq_len)
        detach_text_encoders(pipe)
        logger.info("embedding chunk %d-%d/%d done (the rest are computed during generation)",
                    i, min(i + chunk, len(texts)), len(texts))
        yield from embeds


@torch.no_grad()
def encode_all_prompts(pipe, texts: list[str], device: str, max_seq_len: int, batch: int = 8):
    """Compute embeddings for the given prompts and move them to CPU."""
    embeds = []
    for i in range(0, len(texts), batch):
        chunk = texts[i : i + batch]
        pe, npe, ppe, nppe = pipe.encode_prompt(
            prompt=chunk, prompt_2=None, prompt_3=None,
            device=device, num_images_per_prompt=1,
            do_classifier_free_guidance=True,
            max_sequence_length=max_seq_len,
        )
        for j in range(len(chunk)):
            embeds.append(tuple(t[j : j + 1].to("cpu") for t in (pe, npe, ppe, nppe)))
        logger.info("prompt embeddings %d/%d", min(i + batch, len(texts)), len(texts))
    return embeds


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--prompts", default=None, help="default: <data_root>/prompts.jsonl")
    ap.add_argument("--shard", default="0/1", help="i/N: split prompts into N parts and process only the i-th")
    ap.add_argument("--limit", type=int, default=None, help="max number of samples to process (for debugging)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--recompute", action="store_true", help="recompute already cached samples too")
    ap.add_argument("--batch-size", type=int, default=None,
                    help="number of images generated per batch (default: config capture.batch_size)")
    add_path_args(ap)
    args = ap.parse_args()
    apply_path_args(args)

    cfg = load_config(args.config)
    data_root = Path(cfg.data_root)
    prompts_path = Path(args.prompts) if args.prompts else data_root / "prompts.jsonl"
    shard_i, shard_n = parse_shard(args.shard)

    prompts = read_jsonl(prompts_path)
    prompts = [p for i, p in enumerate(prompts) if i % shard_n == shard_i]
    # With sharding, each writer gets its own manifest: on shared FUSE storage, parallel appends
    # to one file overwrite each other and lose records (across machines or GPUs on one machine).
    # A single shard has one writer, so it writes manifest.jsonl directly.
    # The hostname guards against assigning the same shard number on two machines.
    manifest_writer = (
        None if shard_n == 1 else f"shard{shard_i}of{shard_n}.{socket.gethostname()}"
    )
    if not args.recompute:
        done = read_manifest(data_root)
        prompts = [p for p in prompts if p["id"] not in done]
    if args.limit:
        prompts = prompts[: args.limit]
    logger.info("to process: %d samples (shard %s)", len(prompts), args.shard)
    if not prompts:
        logger.info("nothing to process; exiting")
        return

    run = ExperimentRun(
        name=f"cache_{cfg.run_name}_shard{shard_i}of{shard_n}",
        config=cfg.to_dict(),
        results_root=cfg.results_root,
        description=(f"{cfg.diffusion.model_id} activation caching (residual stream)"
                     if cfg.diffusion.is_flux2 else
                     "SD3.5 Medium activation caching (residual stream, both img/txt streams)"),
    )

    if cfg.diffusion.is_flux2:
        main_flux2(args, cfg, prompts, data_root, manifest_writer, run)
        return

    from diffusers import StableDiffusion3Pipeline

    dtype = DTYPES[cfg.diffusion.dtype]
    logger.info("loading pipeline: %s", cfg.diffusion.model_id)
    pipe = StableDiffusion3Pipeline.from_pretrained(cfg.diffusion.model_id, torch_dtype=dtype)
    pipe.to(args.device)
    pipe.set_progress_bar_config(disable=True)

    # Move the text encoders (incl. T5-XXL) to CPU to free VRAM and bring them back only to
    # compute embeddings; embeddings are computed lazily per chunk to bound RAM use
    encoders = detach_text_encoders(pipe)
    embeds = iter_prompt_embeds(
        pipe, [p["text"] for p in prompts], args.device,
        cfg.diffusion.max_t5_sequence_length, encoders,
    )

    batch_size = args.batch_size or cfg.capture.batch_size
    if batch_size > 1:
        # decode final images one at a time (decoding B at once can fail to allocate even on 40GB)
        pipe.vae.enable_slicing()
    cap = (BatchCaptureSession if batch_size > 1 else CaptureSession)(
        pipe,
        layers=cfg.capture.layers,
        step_indices=cfg.capture.step_indices,
        streams=cfg.capture.streams,
        pool_img=cfg.capture.pool_img,
        guidance_scale=cfg.diffusion.guidance_scale,
        store_tokens=cfg.capture.store_tokens,
    )

    images_dir = data_root / "images"
    x0_dir = data_root / "x0_previews"
    retry_mkdir(images_dir)
    retry_mkdir(x0_dir)

    total_bytes = 0
    durations = []
    if batch_size > 1:
        total_bytes, durations, n_keys = run_batched(
            pipe, cap, cfg, prompts, embeds, batch_size, args.device, data_root,
            images_dir, x0_dir, manifest_writer, run)
        acts = {f"k{i}": None for i in range(n_keys)}  # for keys_per_sample in the stats table
    for idx, (p, emb) in enumerate(zip(prompts, embeds) if batch_size == 1 else []):
        t0 = time.time()
        pe, npe, ppe, nppe = (t.to(args.device) for t in emb)
        generator = torch.Generator(device=args.device).manual_seed(p["seed"])
        txt_keep = None
        if cfg.capture.txt_drop_padding and "txt" in cfg.capture.streams:
            # tokenizers remain on pipe after the text encoders are detached
            txt_keep = txt_nonpad_indices(
                [pipe.tokenizer, pipe.tokenizer_2], pipe.tokenizer_3,
                p["text"], cfg.diffusion.max_t5_sequence_length,
            )
        cap.begin_sample(
            txt_keep=txt_keep,
            token_seed=zlib.crc32(f"{p['id']}/tokens".encode()),
        )
        image = pipe(
            prompt_embeds=pe,
            negative_prompt_embeds=npe,
            pooled_prompt_embeds=ppe,
            negative_pooled_prompt_embeds=nppe,
            height=cfg.diffusion.resolution,
            width=cfg.diffusion.resolution,
            num_inference_steps=cfg.diffusion.num_inference_steps,
            guidance_scale=cfg.diffusion.guidance_scale,
            generator=generator,
        ).images[0]
        acts, x0_latents, sigmas = cap.end_sample()

        image_path = images_dir / f"{p['id']}.png"
        retry_write(lambda: image.save(image_path), image_path)
        x0_paths = {}
        if x0_latents and cfg.capture.wants_x0_preview(p):
            steps = sorted(x0_latents.keys())
            batch = torch.cat([x0_latents[s] for s in steps], dim=0)
            for s, im in zip(steps, decode_latents_to_images(pipe.vae, batch)):
                path = x0_dir / f"{p['id']}_t{s}.jpg"
                retry_write(lambda im=im, path=path: im.save(path, quality=85), path)
                x0_paths[str(s)] = str(path.relative_to(data_root))

        meta = {
            "id": p["id"], "prompt": p["text"], "seed": p["seed"],
            "sigmas": sigmas,
            "captured_steps": cfg.capture.step_indices,
            "captured_layers": cfg.capture.layers,
            "streams": cfg.capture.streams,
            "pool_img": cfg.capture.pool_img,
            "store_tokens": cfg.capture.store_tokens,
            "txt_drop_padding": cfg.capture.txt_drop_padding,
            "token_indices": cap.token_indices(),
            "resolution": cfg.diffusion.resolution,
            "num_inference_steps": cfg.diffusion.num_inference_steps,
            "guidance_scale": cfg.diffusion.guidance_scale,
            "model_id": cfg.diffusion.model_id,
        }
        act_path = save_sample(data_root, p["id"], acts, meta)
        nbytes = act_path.stat().st_size
        total_bytes += nbytes
        dt = time.time() - t0
        durations.append(dt)
        append_manifest(data_root, {
            "id": p["id"],
            "act_file": str(act_path.relative_to(data_root)),
            "image": f"images/{p['id']}.png",
            "x0_previews": x0_paths,
            "keys": sorted(acts.keys()),
            "seed": p["seed"],
        }, writer=manifest_writer)
        run.log_metric({"idx": idx, "id": p["id"], "seconds": round(dt, 2),
                        "act_bytes": nbytes, "n_keys": len(acts)})
        if idx % 10 == 0:
            logger.info("[%d/%d] %s %.1fs %.1fMB", idx + 1, len(prompts), p["id"],
                        dt, nbytes / 1e6)

    cap.close()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 3))
    ax.plot(durations)
    ax.set_xlabel("sample")
    ax.set_ylabel("seconds")
    ax.set_title("generation+capture time per sample")
    run.save_plot(fig, "duration_per_sample", "Generation + caching time per sample")

    run.add_note("Samples processed", str(len(prompts)))
    run.add_note("Total activation size", f"{total_bytes / 1e9:.2f} GB")
    run.add_result_table("Cache statistics", [{
        "samples": len(prompts),
        "avg_seconds": sum(durations) / max(1, len(durations)),
        "total_act_GB": total_bytes / 1e9,
        "avg_act_MB_per_sample": total_bytes / 1e6 / max(1, len(prompts)),
        "keys_per_sample": len(acts) if prompts else 0,
    }])
    run.finalize(settings={
        "model": cfg.diffusion.model_id,
        "resolution": cfg.diffusion.resolution,
        "steps": cfg.diffusion.num_inference_steps,
        "guidance": cfg.diffusion.guidance_scale,
        "layers": cfg.capture.layers,
        "step_indices": cfg.capture.step_indices,
        "streams": cfg.capture.streams,
        "store_tokens": cfg.capture.store_tokens,
        "txt_drop_padding": cfg.capture.txt_drop_padding,
        "shard": args.shard,
        "batch_size": batch_size,
    })
    logger.info("done: %d samples, %.2f GB -> summary: %s",
                len(prompts), total_bytes / 1e9, run.dir / "summary.md")


def main_flux2(args, cfg, prompts, data_root, manifest_writer, run) -> None:
    """FLUX.2 [klein] caching: own batched-CFG sampler (dm/flux2.py) + the same storage as SD3.5.

    Only the image stream of whole grids is supported (streams [img], pool_img 1, store_tokens null).
    Keys are `img_l{global block}_t{step}`; meta["sigmas"] are the klein scheduler sigmas.
    """
    from diffusion_ao.dm import flux2

    if list(cfg.capture.streams) != ["img"] or cfg.capture.pool_img != 1 or cfg.capture.store_tokens:
        raise ValueError("FLUX.2 caching supports capture.streams [img], pool_img 1, store_tokens null only")
    dtype = DTYPES[cfg.diffusion.dtype]
    logger.info("loading FLUX.2 pipeline: %s", cfg.diffusion.model_id)
    pipe = flux2.load_pipeline(cfg.diffusion.model_id, dtype, args.device)
    nb = flux2.n_blocks(pipe.transformer)
    bad = [l for l in cfg.capture.layers if not 0 <= l < nb]
    if bad:
        raise ValueError(f"capture.layers {bad} out of range 0..{nb - 1}")
    bad = [s for s in cfg.capture.step_indices if not 0 <= s < cfg.diffusion.num_inference_steps]
    if bad:
        raise ValueError(f"capture.step_indices {bad} out of range 0..{cfg.diffusion.num_inference_steps - 1}")
    if cfg.capture.compile_blocks:
        tr = pipe.transformer
        for b in list(tr.transformer_blocks) + list(tr.single_transformer_blocks):
            b.forward = torch.compile(b.forward, dynamic=False)  # hooks stay outside the compiled forward
    negative = flux2.encode_prompts(pipe, [""], args.device, cfg.diffusion.max_text_sequence_length)

    def generate(chunk):
        x, acts, x0s, sigmas = flux2.sample_with_capture(
            pipe, [p["text"] for p in chunk], [p["seed"] for p in chunk],
            resolution=cfg.diffusion.resolution,
            num_inference_steps=cfg.diffusion.num_inference_steps,
            guidance_scale=cfg.diffusion.guidance_scale,
            layers=cfg.capture.layers, step_indices=cfg.capture.step_indices,
            device=args.device, max_sequence_length=cfg.diffusion.max_text_sequence_length,
            negative=negative,
        )
        images = flux2.decode_latents_to_images(pipe.vae, x)
        per_sample = []
        for i in range(len(chunk)):
            a = {f"img_l{l}_t{s}": t[i].contiguous() for (l, s), t in sorted(acts.items())}
            per_sample.append((a, {s: x0[i: i + 1] for s, x0 in x0s.items()}, sigmas))
        return images, per_sample, (lambda i: {"img": None})

    images_dir = data_root / "images"
    x0_dir = data_root / "x0_previews"
    retry_mkdir(images_dir)
    retry_mkdir(x0_dir)
    batch_size = args.batch_size or cfg.capture.batch_size
    total_bytes, durations, n_keys = run_batched(
        pipe, None, cfg, prompts, [], batch_size, args.device, data_root, images_dir, x0_dir,
        manifest_writer, run, generate=generate,
        decode_x0=lambda lat: flux2.decode_latents_to_images(pipe.vae, lat))
    _finalize(run, cfg, prompts, durations, total_bytes, n_keys, args.shard, batch_size)


def _finalize(run, cfg, prompts, durations, total_bytes, n_keys, shard, batch_size) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 3))
    ax.plot(durations)
    ax.set_xlabel("sample")
    ax.set_ylabel("seconds")
    ax.set_title("generation+capture time per sample")
    run.save_plot(fig, "duration_per_sample", "Generation + caching time per sample")
    run.add_note("Samples processed", str(len(prompts)))
    run.add_note("Total activation size", f"{total_bytes / 1e9:.2f} GB")
    run.add_result_table("Cache statistics", [{
        "samples": len(prompts),
        "avg_seconds": sum(durations) / max(1, len(durations)),
        "total_act_GB": total_bytes / 1e9,
        "avg_act_MB_per_sample": total_bytes / 1e6 / max(1, len(prompts)),
        "keys_per_sample": n_keys,
    }])
    run.finalize(settings={
        "model": cfg.diffusion.model_id,
        "family": cfg.diffusion.resolved_family,
        "resolution": cfg.diffusion.resolution,
        "steps": cfg.diffusion.num_inference_steps,
        "guidance": cfg.diffusion.guidance_scale,
        "layers": cfg.capture.layers,
        "step_indices": cfg.capture.step_indices,
        "streams": cfg.capture.streams,
        "shard": shard,
        "batch_size": batch_size,
    })
    logger.info("done: %d samples, %.2f GB -> summary: %s",
                len(prompts), total_bytes / 1e9, run.dir / "summary.md")


def _meta(cfg, p: dict, sigmas: list[float], token_indices: dict) -> dict:
    return {
        "id": p["id"], "prompt": p["text"], "seed": p["seed"],
        "sigmas": sigmas,
        "captured_steps": cfg.capture.step_indices,
        "captured_layers": cfg.capture.layers,
        "streams": cfg.capture.streams,
        "pool_img": cfg.capture.pool_img,
        "store_tokens": cfg.capture.store_tokens,
        "txt_drop_padding": cfg.capture.txt_drop_padding,
        "token_indices": token_indices,
        "resolution": cfg.diffusion.resolution,
        "num_inference_steps": cfg.diffusion.num_inference_steps,
        "guidance_scale": cfg.diffusion.guidance_scale,
        "model_id": cfg.diffusion.model_id,
        "family": cfg.diffusion.resolved_family,
    }


# number of x0 predictions VAE-decoded at once (avoids putting B x captured steps on GPU at once)
X0_DECODE_CHUNK = 16
# max rows per manifest file in the batched path (switches to a new file when exceeded)
MANIFEST_SEGMENT_ROWS = 2048


def run_batched(pipe, cap, cfg, prompts, embeds, batch_size, device, data_root,
                images_dir, x0_dir, manifest_writer, run, generate=None, decode_x0=None):
    """Generate B images at a time and save them in background threads.

    Returns (total bytes, list of seconds per image, number of keys).
    Manifest rows are appended on the main thread after saving completes (unsaved samples never
    appear in the manifest, so an interrupted run regenerates them on rerun).

    `generate(chunk) -> (images, per_sample, token_indices(i))` and `decode_x0(latents) -> images`
    replace the SD3.5 pipeline call and VAE decoding (used for FLUX.2; None = SD3.5).
    """
    total_bytes = 0
    durations: list[float] = []
    n_keys = 0
    pool = ThreadPoolExecutor(max_workers=8)
    pending: list = []  # (p, future) of the previous batch
    # Manifest rows are appended once per batch, switching to a new file every MANIFEST_SEGMENT_ROWS
    # rows: on FUSE object storage each append re-uploads the whole file, so appending row by row
    # to one file slows down linearly with its size (read_manifest reads all manifest*.jsonl)
    seg_stamp = time.strftime("%Y%m%dT%H%M%S")
    seg_state = {"rows": 0}

    def seg_writer() -> str:
        seg = seg_state["rows"] // MANIFEST_SEGMENT_ROWS
        return f"{manifest_writer + '.' if manifest_writer else ''}{seg_stamp}-{seg:03d}"

    def write_one(p, image, x0_imgs, acts, meta):
        image_path = images_dir / f"{p['id']}.png"
        retry_write(lambda: image.save(image_path), image_path)
        x0_paths = {}
        for s, im in x0_imgs:
            path = x0_dir / f"{p['id']}_t{s}.jpg"
            retry_write(lambda im=im, path=path: im.save(path, quality=85), path)
            x0_paths[str(s)] = str(path.relative_to(data_root))
        act_path = save_sample(data_root, p["id"], acts, meta)
        return {
            "id": p["id"],
            "act_file": str(act_path.relative_to(data_root)),
            "image": f"images/{p['id']}.png",
            "x0_previews": x0_paths,
            "keys": sorted(acts.keys()),
            "seed": p["seed"],
        }, act_path.stat().st_size

    def drain() -> None:
        nonlocal total_bytes
        recs = []
        for p, fut in pending:
            rec, nbytes = fut.result()
            total_bytes += nbytes
            recs.append(rec)
        append_manifest_many(data_root, recs, writer=seg_writer())
        seg_state["rows"] += len(recs)
        pending.clear()

    emb_iter = iter(embeds)
    for start in range(0, len(prompts), batch_size):
        t0 = time.time()
        chunk = prompts[start : start + batch_size]
        if generate is not None:
            images, per_sample, token_indices = generate(chunk)
        else:
            images, per_sample, token_indices = _generate_sd3(pipe, cap, cfg, chunk, emb_iter, device)
        decode = decode_x0 or (lambda lat: decode_latents_to_images(pipe.vae, lat))

        # decode x0 predictions for all samples x captured steps together
        # (samples excluded by capture.x0_previews are skipped)
        flat = [(i, s, x0[s]) for i, (_, x0, _) in enumerate(per_sample) for s in sorted(x0)
                if cfg.capture.wants_x0_preview(chunk[i])]
        decoded: list = []
        for k in range(0, len(flat), X0_DECODE_CHUNK):
            part = flat[k : k + X0_DECODE_CHUNK]
            decoded += decode(torch.cat([t for _, _, t in part]))
        x0_by_sample: list[list] = [[] for _ in chunk]
        for (i, s, _), im in zip(flat, decoded):
            x0_by_sample[i].append((s, im))

        drain()  # collect the previous batch's saves before submitting this batch's
        for i, (p, image) in enumerate(zip(chunk, images)):
            acts, _, sigmas = per_sample[i]
            n_keys = len(acts)
            meta = _meta(cfg, p, sigmas, token_indices(i))
            pending.append((p, pool.submit(write_one, p, image, x0_by_sample[i], acts, meta)))
        dt = time.time() - t0
        durations += [dt / len(chunk)] * len(chunk)
        run.log_metric({"idx": start, "id": chunk[0]["id"], "batch": len(chunk),
                        "seconds": round(dt, 2), "seconds_per_sample": round(dt / len(chunk), 3)})
        logger.info("[%d/%d] batch of %d %.1fs (%.2f s/image)", min(start + len(chunk), len(prompts)),
                    len(prompts), len(chunk), dt, dt / len(chunk))
    drain()
    pool.shutdown()
    return total_bytes, durations, n_keys


def _generate_sd3(pipe, cap, cfg, chunk, emb_iter, device):
    """One SD3.5 pipeline call for a batch; returns (images, per_sample, token_indices(i))."""
    embs = [next(emb_iter) for _ in chunk]
    pe, npe, ppe, nppe = (torch.cat([e[j] for e in embs], dim=0).to(device) for j in range(4))
    txt_keeps = [
        txt_nonpad_indices([pipe.tokenizer, pipe.tokenizer_2], pipe.tokenizer_3,
                           p["text"], cfg.diffusion.max_t5_sequence_length)
        if cfg.capture.txt_drop_padding and "txt" in cfg.capture.streams else None
        for p in chunk
    ]
    cap.begin_batch(txt_keeps=txt_keeps,
                    token_seeds=[zlib.crc32(f"{p['id']}/tokens".encode()) for p in chunk])
    images = pipe(
        prompt_embeds=pe,
        negative_prompt_embeds=npe,
        pooled_prompt_embeds=ppe,
        negative_pooled_prompt_embeds=nppe,
        height=cfg.diffusion.resolution,
        width=cfg.diffusion.resolution,
        num_inference_steps=cfg.diffusion.num_inference_steps,
        guidance_scale=cfg.diffusion.guidance_scale,
        generator=[torch.Generator(device=device).manual_seed(p["seed"]) for p in chunk],
    ).images
    per_sample = cap.end_batch()
    return images, per_sample, cap.batch_token_indices


if __name__ == "__main__":
    main()
