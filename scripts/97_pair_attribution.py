#!/usr/bin/env python
"""[GPU] 97: measure component roles at step 6 with AtP-IG (component level) on minimal pairs.

--phase ig (first half of the default `all`): pick the first n_per_attr pairs by rank per attribute from the 96
  pairs.jsonl and run two passes. Pass 1 (screening) processes pairs in batches of pair_batch and computes the AO
  answers, M for 2 states x 2 answers, exclusion, specificity (first n_specificity pairs) and final images (first
  final_check.n_per_attr pairs of final_check.tiers). Pass 2 accumulates pair_batch aggregated pairs and runs AtP-IG
  and activation patching (denoising / noising) with the same answers. Results go to per_pair/ in the run dir
  (`<pair_id>.json` marks completion; `--resume <run dir>` continues).
--phase vlm: without loading SD3.5 or the AO, judge the final images (a / b6 / b0) with a same-size local VLM and
  write to final_check/ in the run dir (teacher-forcing likelihood per candidate value).
`--ao-variant untrained --reference-run <trained run dir>`: with an untrained AO (initial adapter, no LoRA), reuse the
  trained answers and exclusion decisions and measure only readout and AtP-IG (first n_untrained pairs). Aggregated by 98.

Examples:
    python scripts/97_pair_attribution.py --config configs/attribution_v1.yaml
    python scripts/97_pair_attribution.py --config ... --n-per-attr 5 --contrast-latent own        # pilot
    python scripts/97_pair_attribution.py --config ... --phase vlm --resume <run dir>
"""
from __future__ import annotations

import argparse
import gc
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from diffusion_ao.api.clients import configure_hf

configure_hf()

import numpy as np
import torch

from diffusion_ao.block_roles.io import done_ids, load_meta, save_prompt
from diffusion_ao.config import load_config
from diffusion_ao.minimal_pairs.attributes import all_questions, attribute, question_text, select
from diffusion_ao.minimal_pairs.build import load_pairs, pairs_dir
from diffusion_ao.minimal_pairs.ranks import add_rank_args, floor_from_args, in_window
from diffusion_ao.paths import add_path_args, apply_path_args
from diffusion_ao.reporting import ExperimentRun

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
PER_PAIR = "per_pair"


def resolve_step(cfg, ckpt: str, ood: bool = False) -> int:
    from diffusion_ao.steering.objective import selector_from_checkpoint

    mpc = cfg.minimal_pairs
    selector = selector_from_checkpoint(ckpt)
    layers = [int(x) for x in selector.get("layers", [])]
    if mpc.readout not in layers and not ood:
        raise SystemExit(f"readout block {mpc.readout} is not in the checkpoint's selector.layers {layers} (outside the "
                         "training distribution; pass --ood for an OOD readout)")
    if selector.get("stream_mode", "img") != "img":
        raise SystemExit("expects an img-stream checkpoint")
    if mpc.step is not None:
        return int(mpc.step)
    steps = [int(s) for s in selector.get("step_indices", [])]
    if len(steps) != 1:
        raise SystemExit(f"checkpoint step_indices {steps} is not a single step; set minimal_pairs.step")
    return steps[0]


def select_pairs(cfg, n_per_attr: int, attrs_arg: str | None, floor=lambda attr: 0) -> list[dict]:
    """The first n_per_attr pairs by rank per attribute (floor(attr) <= rank < floor(attr) + n_per_attr;
    `minimal_pairs.ranks`). Ordered by rank, then attribute table order (so attributes stay balanced if cut short)."""
    mpc = cfg.minimal_pairs
    attrs = select(attrs_arg.split(",") if attrs_arg else mpc.attributes)
    order = {a.id: i for i, a in enumerate(attrs)}
    pairs = [p for p in load_pairs(pairs_dir(cfg) / "pairs.jsonl")
             if p["attribute"] in order and in_window(p, n_per_attr, floor)]
    pairs.sort(key=lambda p: (p["rank"], order[p["attribute"]]))
    short = [a.id for a in attrs if sum(p["attribute"] == a.id for p in pairs) < n_per_attr]
    if short:
        logger.warning("attributes with fewer than %d pairs: %s", n_per_attr, short)
    return pairs


def run_ig(args, cfg, run: ExperimentRun, pairs: list[dict], step: int, ckpt: str, contrast: str) -> dict:
    from diffusion_ao.block_roles.ao import AoReader
    from diffusion_ao.minimal_pairs.attribution import PairJob, PairSettings, PairTask, final_image_root
    from diffusion_ao.steering.objective import AoScorer, load_oracle
    from diffusion_ao.steering.train import DiffusionBackend

    mpc = cfg.minimal_pairs
    untrained = args.ao_variant == "untrained"
    ref: dict[str, dict] = {}
    if untrained:
        ref = load_meta(args.reference_run, PER_PAIR, "pair_id")
        missing = [p["pair_id"] for p in pairs if p["pair_id"] not in ref]
        if missing:
            logger.warning("skipping %d pairs without reference answers (e.g. %s)", len(missing), missing[:3])
        pairs = [p for p in pairs if p["pair_id"] in ref]
    done = done_ids(run.dir, PER_PAIR, "pair_id")
    todo = [p for p in pairs if p["pair_id"] not in done]
    logger.info("run dir %s (%d pairs done, %d remaining)", run.dir, len(pairs) - len(todo), len(todo))
    if not todo:
        return {"new": 0, "stopped": None, "timing": []}

    final_tiers = set(mpc.final_check.tiers)
    n_final = 0 if untrained else mpc.final_check.n_per_attr
    image_root = final_image_root(cfg.data_root, mpc.final_check.subdir, mpc.pairs_name, step)
    need_vae = any(p["tier"] in final_tiers and p["rank"] < n_final for p in todo)

    dtype = DTYPES[cfg.diffusion.dtype]
    from diffusion_ao.dm.ops import load_pipeline

    pipe = load_pipeline(cfg, args.device, dtype)
    texts = list(dict.fromkeys(t for p in todo for t in (p["text_a"], p["text_b"])))
    t_emb = time.time()
    backend = DiffusionBackend.from_pipe(pipe, cfg, texts, args.device)
    logger.info("embedded %d prompts in %.0f s", len(texts), time.time() - t_emb)
    if not need_vae:
        pipe.vae.to("cpu")
    if args.sd_dtype:
        pipe.transformer.to(DTYPES[args.sd_dtype])
        backend.dtype = pipe.transformer.dtype
    pipe.transformer.requires_grad_(False)
    pipe.transformer.eval()
    torch.cuda.empty_cache()

    oracle = load_oracle(ckpt, cfg.training.decoder_model_id, args.ao_variant, dtype, args.device,
                         ao_checkpointing=True)
    scorer = AoScorer(oracle, device=args.device, stream="img")
    reader = AoReader(scorer, float(backend.sigmas[step]), step, told_layer=args.told_layer)
    settings = PairSettings(readout=mpc.readout, ig_steps=args.ig_steps or mpc.ig_steps,
                            scan_points=mpc.ig_scan_points, answer_max_new_tokens=mpc.answer_max_new_tokens,
                            min_delta_m=mpc.min_delta_m, contrast=contrast, patch=mpc.patch and not untrained,
                            ao_batch=mpc.ao_batch)
    job = PairJob(backend, reader, step, settings, spec_questions=[] if untrained else all_questions(),
                  image_root=None if untrained else image_root)

    def screen_task(p: dict) -> PairTask:
        q = question_text(attribute(p["attribute"]))
        if untrained:
            m = ref[p["pair_id"]]
            return PairTask(p, q, answers=(m["answers"]["c"], m["answers"]["b"]), include=bool(m["included"]),
                            attribution=False)
        return PairTask(p, q, specificity=p["rank"] < mpc.n_specificity,
                        final=p["tier"] in final_tiers and p["rank"] < n_final, attribution=False)

    def ig_task(p: dict, screened) -> PairTask:
        a = screened.meta["answers"]
        return PairTask(p, screened.meta["question"], convergence=not untrained and p["rank"] < mpc.convergence_pairs,
                        answers=(a["c"], a["b"]), include=True)

    def save(res, screened=None) -> None:
        if screened is not None:            # merge pass-1 specificity, final images, answer source and timing
            res.rows += [r for r in screened.rows if r["kind"] == "spec"]
            for k in ("spec", "images", "answers_from"):
                res.meta[k] = screened.meta[k]
            res.meta["timing_sec"] = {"screen": screened.meta["timing_sec"], "attribution": res.meta["timing_sec"],
                                      "screen_batch": screened.meta["batch_size"], "attribution_batch": res.meta["batch_size"]}
        res.meta["ao_variant"] = args.ao_variant
        save_prompt(run.dir, res.pair_id, res.rows, res.meta, res.arrays, subdir=PER_PAIR, id_key="pair_id")

    batch = args.pair_batch or mpc.pair_batch
    t_start = time.time()
    n_new, stopped, timing_rows = 0, None, []
    queue: list[tuple[dict, object]] = []
    by_id = {p["pair_id"]: p for p in todo}

    def flush(force: bool) -> None:
        nonlocal n_new
        while len(queue) >= batch or (force and queue):
            items, queue[:] = queue[:batch], queue[batch:]
            t0 = time.time()
            results = job.run([ig_task(p, sc) for p, sc in items])
            for res, (_p, sc) in zip(results, items):
                save(res, sc)
            n_new += len(results)
            sec = time.time() - t0
            timing_rows.append({"stage": "AtP-IG", "pairs": len(results), "seconds": round(sec, 1),
                                **{f"t_{k}": v for k, v in results[0].meta["timing_sec"]["attribution"].items()}})
            peak = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0.0
            logger.info("[97 %s/%s AtP-IG] %d pairs %.0f s (peak %.1f GiB) done %d/%d", args.ao_variant, contrast,
                        len(results), sec, peak, n_new, len(todo))
            torch.cuda.empty_cache()

    for start in range(0, len(todo), batch):
        if args.max_hours is not None and time.time() - t_start > args.max_hours * 3600:
            stopped = f"stopped {len(todo) - start} pairs after exceeding {args.max_hours} h"
            logger.warning("[97] %s", stopped)
            break
        chunk = todo[start:start + batch]
        t0 = time.time()
        screened = job.run([screen_task(p) for p in chunk])
        sec = time.time() - t0
        timing_rows.append({"stage": "screening", "pairs": len(screened), "seconds": round(sec, 1),
                            **{f"t_{k}": v for k, v in screened[0].meta["timing_sec"].items()}})
        for sc in screened:
            if sc.meta["included"]:
                queue.append((by_id[sc.pair_id], sc))
            else:
                save(sc)
                n_new += 1
        logger.info("[97 %s/%s screening] %d/%d pairs %.0f s ΔM=%s (%d pairs queued for AtP-IG)", args.ao_variant, contrast,
                    start + len(chunk), len(todo), sec, {r.pair_id: round(r.meta["delta_m"], 3) for r in screened},
                    len(queue))
        flush(force=False)
    flush(force=True)
    torch.cuda.empty_cache()
    del job, reader, scorer, oracle, backend, pipe
    gc.collect()
    torch.cuda.empty_cache()
    return {"new": n_new, "stopped": stopped, "timing": timing_rows, "seconds": time.time() - t_start}


def run_vlm(args, cfg, run: ExperimentRun, pairs: list[dict], step: int) -> int:
    from diffusion_ao.eval.local_vlm import LocalVlm, matched_vlm_for
    from diffusion_ao.minimal_pairs.attribution import final_image_root
    from diffusion_ao.minimal_pairs.final_check import score_final_images

    mpc = cfg.minimal_pairs
    fc = mpc.final_check
    local = cfg.eval.x0_vlm.local
    model_id = matched_vlm_for(cfg.training.decoder_model_id, args.vlm_model or fc.vlm_model or local.model_id)
    vlm = LocalVlm(model_id, device=args.device, dtype=local.dtype, batch_size=fc.vlm_batch_size,
                   max_new_tokens=16, cache_dir=cfg.api_cache_dir)
    image_root = final_image_root(cfg.data_root, fc.subdir, mpc.pairs_name, step)
    targets = [p for p in pairs if p["tier"] in set(fc.tiers) and p["rank"] < fc.n_per_attr]
    try:
        n = score_final_images(vlm, targets, image_root, run.dir)
    finally:
        vlm.close()
    run.add_note("local VLM (final image judge)", model_id)
    return n


def main() -> None:
    from diffusion_ao.steering.objective import AO_VARIANTS

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", default=None, help="AO checkpoint (default: minimal_pairs.checkpoint)")
    ap.add_argument("--ao-variant", choices=list(AO_VARIANTS), default="trained")
    ap.add_argument("--reference-run", default=None, help="untrained: run dir of the trained 97 run to read reference answers from")
    ap.add_argument("--n-per-attr", type=int, default=None,
                    help="pairs per attribute (default: n_per_attr; n_untrained for untrained)")
    ap.add_argument("--attributes", default=None, help="comma-separated (default: minimal_pairs.attributes)")
    ap.add_argument("--contrast-latent", choices=["shared", "own"], default=None,
                    help="contrast latent (default: minimal_pairs.contrast_latent)")
    ap.add_argument("--phase", choices=["ig", "vlm", "all"], default="all")
    ap.add_argument("--ig-steps", type=int, default=None, help="number of AtP-IG integration points (default: minimal_pairs.ig_steps)")
    ap.add_argument("--pair-batch", type=int, default=None)
    ap.add_argument("--sd-dtype", choices=list(DTYPES), default=None,
                    help="SD3.5 transformer dtype (default: diffusion.dtype; float32 to check gradient precision)")
    ap.add_argument("--vlm-model", default=None)
    ap.add_argument("--max-hours", type=float, default=None,
                    help="stop starting new batches after this many hours (the completed prefix can be aggregated)")
    ap.add_argument("--ood", action="store_true", help="read out a block not in the checkpoint's selector.layers")
    ap.add_argument("--told-layer", type=int, default=None,
                    help="block reported to the AO (header and FiLM embedding; default: the readout block)")
    ap.add_argument("--resume", default=None, help="interrupted run dir (completed pairs are skipped)")
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--emit-run-dir", default=None, help="file to write the created run dir to")
    ap.add_argument("--device", default="cuda")
    add_rank_args(ap)
    add_path_args(ap)
    args = ap.parse_args()
    apply_path_args(args)

    cfg = load_config(args.config)
    mpc = cfg.minimal_pairs
    untrained = args.ao_variant == "untrained"
    if untrained and not args.reference_run:
        raise SystemExit("--ao-variant untrained requires --reference-run (a trained 97 run dir)")
    if untrained and args.phase != "ig":
        args.phase = "ig"
    contrast = args.contrast_latent or mpc.contrast_latent
    if untrained:
        ref_contrast = {m.get("contrast") for m in load_meta(args.reference_run, PER_PAIR, "pair_id").values()}
        if len(ref_contrast) == 1 and contrast not in ref_contrast:
            contrast = next(iter(ref_contrast))
            logger.info("contrast latent set to match the reference run: %s", contrast)
    n = args.n_per_attr if args.n_per_attr is not None else (mpc.n_untrained if untrained else mpc.n_per_attr)
    pairs = select_pairs(cfg, n, args.attributes, floor_from_args(args))
    ckpt = args.checkpoint or mpc.checkpoint
    if args.phase in ("ig", "all") and not ckpt:
        raise SystemExit("specify the AO checkpoint via --checkpoint or config minimal_pairs.checkpoint")
    step = resolve_step(cfg, ckpt, ood=args.ood) if ckpt else None

    suffix = args.run_name or cfg.run_name
    run = ExperimentRun(
        name=f"pair_atp_{args.ao_variant}_{contrast}_{suffix}", config=cfg.to_dict(), results_root=cfg.results_root,
        description=(f"AtP-IG on minimal pairs (AO={ckpt}, {args.ao_variant}, contrast latent {contrast}, "
                     f"step {step}, readout block {mpc.readout}, {n} pairs per attribute, {len(pairs)} pairs total)"),
        existing_dir=args.resume)
    if args.emit_run_dir:
        Path(args.emit_run_dir).write_text(f"{run.dir}\n", encoding="utf-8")
    logger.info("AO=%s (%s) contrast=%s step=%s R=%d pairs %d (%d per attribute)", ckpt, args.ao_variant, contrast, step,
                mpc.readout, len(pairs), n)

    ig = {"new": 0, "stopped": None, "timing": []}
    if args.phase in ("ig", "all"):
        ig = run_ig(args, cfg, run, pairs, step, ckpt, contrast)
    n_vlm = 0
    if args.phase in ("vlm", "all") and not untrained:
        if step is None:
            raise SystemExit("--phase vlm also needs the AO checkpoint (--checkpoint) to locate the final images")
        n_vlm = run_vlm(args, cfg, run, pairs, step)

    meta = load_meta(run.dir, PER_PAIR, "pair_id")
    run.add_note("AO checkpoint", f"{ckpt} ({args.ao_variant})")
    floor_note = (f", rank floor {args.min_rank}" + (f" ({args.min_rank_attrs})" if args.min_rank_attrs else "")
                  if args.min_rank or args.min_rank_attrs else "")
    run.add_note("pairs", f"first {n} pairs by rank per attribute from `{pairs_dir(cfg) / 'pairs.jsonl'}`{floor_note} ({len(pairs)} pairs)")
    sec = f", {ig['seconds']:.0f} s" if ig.get("seconds") else ""
    run.add_note("completed pairs", f"{len(meta)} pairs ({ig['new']} this run{sec})")
    if n_vlm:
        run.add_note("VLM judge of final images", f"{n_vlm} pairs this run (final_check/)")
    if ig["stopped"]:
        run.add_note("stopped early", f"{ig['stopped']} (--max-hours)")
    run.add_note("per_pair", "`per_pair/<pair_id>.csv` (long format) / `.npz` (per-head AtP-IG) / `.json` (answers, ΔM, checks). Aggregated by 98")
    if ig["timing"]:
        trows = []
        for stage in ("screening", "AtP-IG"):
            rs = [r for r in ig["timing"] if r["stage"] == stage]
            keys = [k for k in dict.fromkeys(k for r in rs for k in r) if k != "stage"]
            trows += [{"stage": stage, "item": k, "mean per batch": round(float(np.mean([r.get(k, 0) for r in rs])), 2),
                       "batches": len(rs)} for k in keys]
        run.add_result_table("Time per batch (s, this run)", trows)
    if meta:
        rows = []
        for a in select(args.attributes.split(",") if args.attributes else mpc.attributes):
            ms = [m for m in meta.values() if m["attribute"] == a.id]
            if not ms:
                continue
            rows.append({"attribute": a.id, "tier": a.tier, "pairs": len(ms),
                         "same answer": sum(m["same_answer"] for m in ms),
                         "aggregated": sum(m["included"] for m in ms),
                         "mean ΔM": round(float(np.mean([m["delta_m"] for m in ms])), 3)})
        run.add_result_table("Pairs and ΔM per attribute", rows)
    run.finalize(settings={"step": step, "readout": mpc.readout, "contrast_latent": contrast,
                           "ig_steps": args.ig_steps or mpc.ig_steps, "ig_scan_points": mpc.ig_scan_points,
                           "pair_batch": args.pair_batch or mpc.pair_batch, "n_per_attr": n, "min_rank": args.min_rank, "min_rank_attrs": args.min_rank_attrs, "pairs": len(pairs),
                           "ao_variant": args.ao_variant, "max_hours": args.max_hours, "phase": args.phase,
                           "ood": args.ood, "told_layer": args.told_layer,
                           "sd_dtype": args.sd_dtype or cfg.diffusion.dtype})
    logger.info("done -> %s", run.dir / "summary.md")



if __name__ == "__main__":
    main()
