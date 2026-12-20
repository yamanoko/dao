#!/usr/bin/env python
"""[GPU] 108: select the pairs used to evaluate swap success, independently of both the AO and x̂0.

--phase gen: for every pair in the 96 pairs.jsonl, generate a (p_a) and b (p_b) from step 0 with the same seed.
  Images go to images/<pair_id>/{a,b}.png in the run dir, rows to per_pair/<pair_id>.json (completion marker;
  --resume continues).
--phase vlm: without loading SD3.5, measure l(v_a | image) and l(v_b | image) with a same-size local VLM
  (same scoring as the swap images; vlm/).
--phase select: among pairs with s(a) < 0 < s(b) and s(b) - s(a) >= swap.vlm_min_gap, pick the first --n-per-attr
  pairs by rank per attribute and write selected_pairs.json (CPU; numbers only).
--phase all: gen -> vlm -> select.

Examples:
    python scripts/108_neutral_pairs.py --config configs/attribution_v1.yaml
    python scripts/108_neutral_pairs.py --config ... --attributes hue,location --pairs-per-attr 2 --n-per-attr 2 # reduced run
"""
from __future__ import annotations

import argparse
import gc
import json
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from diffusion_ao.api.clients import configure_hf

configure_hf()

import torch

from diffusion_ao.block_roles.io import done_ids, load_meta, save_prompt
from diffusion_ao.config import load_config
from diffusion_ao.minimal_pairs.attributes import select
from diffusion_ao.minimal_pairs.build import load_pairs, pairs_dir
from diffusion_ao.minimal_pairs.ranks import add_rank_args, floor_from_args, in_window
from diffusion_ao.paths import add_path_args, apply_path_args
from diffusion_ao.reporting import ExperimentRun

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
PER_PAIR = "per_pair"
IMAGES = "images"
SELECTED = "selected_pairs.json"
KEEP = ("pair_id", "attribute", "tier", "group", "method", "rank", "seed", "text_a", "text_b", "value_a", "value_b",
        "question_id")


def select_pairs(cfg, pairs_per_attr: int | None, attrs_arg: str | None, floor=lambda attr: 0) -> list[dict]:
    """The first pairs by rank per attribute, ordered by rank, then attribute table order (as in 97)."""
    attrs = select(attrs_arg.split(",") if attrs_arg else cfg.minimal_pairs.attributes)
    order = {a.id: i for i, a in enumerate(attrs)}
    pairs = [p for p in load_pairs(pairs_dir(cfg) / "pairs.jsonl") if p["attribute"] in order
             and in_window(p, pairs_per_attr, floor)]
    pairs.sort(key=lambda p: (p["rank"], order[p["attribute"]]))
    return pairs


def run_gen(args, cfg, run: ExperimentRun, pairs: list[dict]) -> dict:
    from diffusion_ao.activations.x0_decode import decode_latents_to_images
    from diffusion_ao.io_retry import retry_mkdir, retry_write
    from diffusion_ao.minimal_pairs.attribution import image_dir
    from diffusion_ao.steering.forward import denoise
    from diffusion_ao.steering.train import DiffusionBackend

    done = done_ids(run.dir, PER_PAIR, "pair_id")
    todo = [p for p in pairs if p["pair_id"] not in done]
    logger.info("run dir %s (%d pairs done, %d remaining)", run.dir, len(pairs) - len(todo), len(todo))
    if not todo:
        return {"new": 0, "seconds": 0.0}
    from diffusion_ao.dm.ops import load_pipeline

    pipe = load_pipeline(cfg, args.device, DTYPES[cfg.diffusion.dtype])
    texts = list(dict.fromkeys(t for p in todo for t in (p["text_a"], p["text_b"])))
    backend = DiffusionBackend.from_pipe(pipe, cfg, texts, args.device)
    pipe.transformer.requires_grad_(False)
    pipe.transformer.eval()
    torch.cuda.empty_cache()
    t_start = time.time()
    batch = args.pair_batch
    n_new = 0
    for start in range(0, len(todo), batch):
        chunk = todo[start:start + batch]
        rows_t = [t for p in chunk for t in (p["text_a"], p["text_b"])]
        dt = backend.transformer.dtype
        emb = tuple(t.to(dt) for t in backend.embeds_for(rows_t))
        x0 = torch.cat([backend.initial([int(p["seed"])]).expand(2, -1, -1, -1) for p in chunk]).to(dt)
        x_end = denoise(backend.pipe, x0, backend.sigmas, emb, backend.guidance_scale)
        images = decode_latents_to_images(backend.pipe.vae, x_end)
        for i, p in enumerate(chunk):
            d = image_dir(run.dir / IMAGES, p["pair_id"])
            retry_mkdir(d)
            rel = {}
            for j, name in enumerate(("a", "b")):
                path = d / f"{name}.png"
                im = images[2 * i + j]
                retry_write(lambda im=im, path=path: im.save(path), path)
                rel[name] = str(path.relative_to(run.dir))
            meta = {k: p.get(k) for k in KEEP}
            meta["images"] = rel
            save_prompt(run.dir, p["pair_id"], [], meta, subdir=PER_PAIR, id_key="pair_id")
            n_new += 1
        logger.info("[108 gen] %d/%d pairs %.0f s", start + len(chunk), len(todo), time.time() - t_start)
    del backend, pipe
    gc.collect()
    torch.cuda.empty_cache()
    return {"new": n_new, "seconds": time.time() - t_start}


def run_vlm(args, cfg, run: ExperimentRun) -> int:
    from diffusion_ao.eval.local_vlm import LocalVlm, matched_vlm_for
    from diffusion_ao.minimal_pairs.swap import score_swap_images

    mpc = cfg.minimal_pairs
    local = cfg.eval.x0_vlm.local
    model_id = matched_vlm_for(cfg.training.decoder_model_id, args.vlm_model or mpc.final_check.vlm_model
                               or local.model_id)
    metas = load_meta(run.dir, PER_PAIR, "pair_id")
    vlm = LocalVlm(model_id, device=args.device, dtype=local.dtype, batch_size=mpc.swap.vlm_batch_size,
                   max_new_tokens=16, cache_dir=cfg.api_cache_dir)
    try:
        n = score_swap_images(vlm, metas, run.dir, all_values=False)
    finally:
        vlm.close()
    run.add_note("local VLM", model_id)
    return n


def write_selection(args, cfg, run: ExperimentRun) -> dict:
    from diffusion_ao.minimal_pairs.success import select_neutral
    from diffusion_ao.minimal_pairs.swap import VLM

    metas = load_meta(run.dir, PER_PAIR, "pair_id")
    vlms = load_meta(run.dir, VLM, "pair_id")
    gap = cfg.minimal_pairs.swap.vlm_min_gap
    pids, rows = select_neutral(metas, vlms, args.n_per_attr, gap)
    run.save_json({"pair_ids": pids, "n_per_attr": args.n_per_attr, "min_gap": gap}, SELECTED)
    run.add_result_table("Pairs per attribute", rows)
    run.add_note("evaluation pairs", f"first {args.n_per_attr} pairs by rank per attribute among pairs with "
                 f"s(a) < 0 < s(b) and s(b) - s(a) >= {gap} ({len(pids)} pairs; {SELECTED}). s(I) = l(v_b | I) - l(v_a | I)")
    logger.info("%d evaluation pairs -> %s", len(pids), run.dir / SELECTED)
    return {"selected": len(pids), "pairs": len(metas)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--attributes", default=None, help="comma-separated (default: minimal_pairs.attributes)")
    ap.add_argument("--pairs-per-attr", type=int, default=None, help="limit generated pairs per attribute (default: all; for reduced runs)")
    ap.add_argument("--n-per-attr", type=int, default=12, help="max pairs used per attribute")
    ap.add_argument("--phase", choices=["gen", "vlm", "select", "all"], default="all")
    ap.add_argument("--pair-batch", type=int, default=4, help="pairs generated per batch (2 rows per pair)")
    ap.add_argument("--vlm-model", default=None)
    ap.add_argument("--resume", default=None, help="interrupted run dir (completed pairs are skipped)")
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--emit-run-dir", default=None, help="file to write the created run dir to")
    ap.add_argument("--device", default="cuda")
    add_rank_args(ap)
    add_path_args(ap)
    args = ap.parse_args()
    apply_path_args(args)

    cfg = load_config(args.config)
    if args.phase in ("vlm", "select") and not args.resume:
        raise SystemExit(f"--phase {args.phase} requires --resume <108 run dir>")
    pairs = select_pairs(cfg, args.pairs_per_attr, args.attributes, floor_from_args(args))
    run = ExperimentRun(
        name=f"neutral_pairs_{args.run_name or cfg.run_name}", config=cfg.to_dict(), results_root=cfg.results_root,
        description=f"Select the pairs for evaluating swap success using only a VLM on the final images (a and b generated for {len(pairs)} pairs)",
        existing_dir=args.resume)
    if args.emit_run_dir:
        Path(args.emit_run_dir).write_text(f"{run.dir}\n", encoding="utf-8")

    gen = {"new": 0, "seconds": 0.0}
    if args.phase in ("gen", "all"):
        gen = run_gen(args, cfg, run, pairs)
    n_vlm = run_vlm(args, cfg, run) if args.phase in ("vlm", "all") else 0
    sel = {}
    if args.phase in ("select", "all"):
        sel = write_selection(args, cfg, run)
    run.add_note("generation", f"{gen['new']} pairs this run, {gen['seconds']:.0f} s (a = p_a, b = p_b, same seed, from step 0)")
    if n_vlm:
        run.add_note("VLM judge", f"{n_vlm} pairs this run (vlm/)")
    run.finalize(settings={"pairs": len(pairs), "min_rank": args.min_rank, "min_rank_attrs": args.min_rank_attrs, "n_per_attr": args.n_per_attr, "phase": args.phase,
                           "pair_batch": args.pair_batch, **sel})
    logger.info("done -> %s", run.dir / "summary.md")



if __name__ == "__main__":
    main()
