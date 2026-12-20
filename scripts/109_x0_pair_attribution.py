#!/usr/bin/env python
"""[GPU] 109: AtP-IG with an x̂0 -> same-size VLM readout.

Same pairs, integration path and exclusion rule as 97 own; only the readout changes from the AO to the answer
log-likelihood difference of a VLM reading the x̂0 image. Results go to per_pair/ in the same format as 97
(`<pair_id>.json` marks completion; `--resume <run dir>` continues), so maps can be read with
`minimal_pairs.aggregate.pair_vectors` and component selection with `swap.select_components` as is.

Examples:
    python scripts/109_x0_pair_attribution.py --config configs/attribution_v1.yaml --step 6 --max-hours 24
    python scripts/109_x0_pair_attribution.py --config ... --step 6 --n-per-attr 2 --attributes hue,location  # reduced run
    python scripts/109_x0_pair_attribution.py --config ... --step 6 --pair-plan plan.json   # candidates in order until `need` pairs are aggregated

--pair-plan: JSON {attribute: {"candidates": [pair_id, ...], "need": n}}. Candidates are processed in order per
attribute (interleaved across attributes); once an attribute has `need` aggregated pairs in this run, its remaining
candidates are skipped.
"""
from __future__ import annotations

import argparse
import json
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
from diffusion_ao.minimal_pairs.attributes import attribute, question_text, select
from diffusion_ao.minimal_pairs.build import load_pairs, pairs_dir
from diffusion_ao.minimal_pairs.ranks import add_rank_args, floor_from_args, in_window
from diffusion_ao.paths import add_path_args, apply_path_args
from diffusion_ao.reporting import ExperimentRun

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
PER_PAIR = "per_pair"


def select_pairs(cfg, n_per_attr: int, attrs_arg: str | None, floor=lambda attr: 0) -> list[dict]:
    """The first n_per_attr pairs by rank per attribute, ordered by rank, then attribute table order (as in 97, so
    attributes stay balanced if cut short)."""
    attrs = select(attrs_arg.split(",") if attrs_arg else cfg.minimal_pairs.attributes)
    order = {a.id: i for i, a in enumerate(attrs)}
    pairs = [p for p in load_pairs(pairs_dir(cfg) / "pairs.jsonl")
             if p["attribute"] in order and in_window(p, n_per_attr, floor)]
    pairs.sort(key=lambda p: (p["rank"], order[p["attribute"]]))
    return pairs


def plan_pairs(cfg, plan: dict) -> list[dict]:
    """Candidate pairs from --pair-plan (in order per attribute, interleaved one pair at a time across attributes)."""
    pool = {p["pair_id"]: p for p in load_pairs(pairs_dir(cfg) / "pairs.jsonl")}
    missing = [pid for a in plan.values() for pid in a["candidates"] if pid not in pool]
    if missing:
        raise SystemExit(f"--pair-plan pairs not found in pairs.jsonl: {missing[:3]}")
    width = max((len(a["candidates"]) for a in plan.values()), default=0)
    return [pool[a["candidates"][i]] for i in range(width) for a in plan.values() if i < len(a["candidates"])]


def run_ig(args, cfg, run: ExperimentRun, pairs: list[dict], step: int, need: dict[str, int] | None = None) -> dict:
    from diffusion_ao.eval.local_vlm import matched_vlm_for
    from diffusion_ao.minimal_pairs.attribution import PairSettings, PairTask
    from diffusion_ao.minimal_pairs.x0_attribution import X0PairJob
    from diffusion_ao.steering.attr.vlm_grad import VlmScorer
    from diffusion_ao.steering.train import DiffusionBackend

    mpc = cfg.minimal_pairs
    done = done_ids(run.dir, PER_PAIR, "pair_id")
    todo = [p for p in pairs if p["pair_id"] not in done]
    got: dict[str, int] = {}                     # --pair-plan: aggregated pairs in this run (per attribute)
    for m in load_meta(run.dir, PER_PAIR, "pair_id").values():
        got[m["attribute"]] = got.get(m["attribute"], 0) + int(bool(m["included"]))
    if need:
        todo = [p for p in todo if got.get(p["attribute"], 0) < need.get(p["attribute"], len(pairs))]
    logger.info("run dir %s (%d pairs done, %d remaining)", run.dir, len(pairs) - len(todo), len(todo))
    if not todo:
        return {"new": 0, "stopped": None, "timing": [], "seconds": 0.0}
    from diffusion_ao.dm.ops import load_pipeline

    pipe = load_pipeline(cfg, args.device, DTYPES[cfg.diffusion.dtype])
    texts = list(dict.fromkeys(t for p in todo for t in (p["text_a"], p["text_b"])))
    t_emb = time.time()
    backend = DiffusionBackend.from_pipe(pipe, cfg, texts, args.device)
    logger.info("embedded %d prompts in %.0f s", len(texts), time.time() - t_emb)
    pipe.transformer.requires_grad_(False)
    pipe.transformer.eval()
    torch.cuda.empty_cache()

    model_id = matched_vlm_for(cfg.training.decoder_model_id, args.vlm_model or mpc.final_check.vlm_model
                               or cfg.eval.x0_vlm.local.model_id)
    scorer = VlmScorer(model_id, device=args.device)
    run.add_note("local VLM", model_id)
    # last probed block (--probe-last; 23 measures up to the final block, while 110 compares components over blocks 0-20)
    settings = PairSettings(readout=args.probe_last if args.probe_last is not None else mpc.readout,
                            ig_steps=args.ig_steps or mpc.ig_steps,
                            scan_points=mpc.ig_scan_points, answer_max_new_tokens=mpc.answer_max_new_tokens,
                            min_delta_m=mpc.min_delta_m, contrast="own", patch=False)
    job = X0PairJob(backend, scorer, step, settings)

    t_start = time.time()
    n_new, stopped, timing_rows = 0, None, []
    for i, p in enumerate(todo):
        if args.max_hours is not None and time.time() - t_start > args.max_hours * 3600:
            stopped = f"stopped {len(todo) - i} pairs after exceeding {args.max_hours} h"
            logger.warning("[109] %s", stopped)
            break
        if need and got.get(p["attribute"], 0) >= need.get(p["attribute"], len(pairs)):
            continue
        t0 = time.time()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        task = PairTask(p, question_text(attribute(p["attribute"])))
        res = job.run([task])[0]
        res.meta["ao_variant"] = "x0_vlm"
        res.meta["answers_from"] = "self"
        save_prompt(run.dir, res.pair_id, res.rows, res.meta, res.arrays, subdir=PER_PAIR, id_key="pair_id")
        n_new += 1
        got[p["attribute"]] = got.get(p["attribute"], 0) + int(bool(res.meta["included"]))
        sec = time.time() - t0
        peak = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0.0
        timing_rows.append({"attributed": bool(res.meta["attributed"]), "seconds": round(sec, 1),
                            "peak_gib": round(peak, 1), **{f"t_{k}": v for k, v in res.meta["timing_sec"].items()}})
        logger.info("[109] %d/%d %s ΔM=%.3f included=%s %.0f s (peak %.1f GiB)", i + 1, len(todo), res.pair_id,
                    res.meta["delta_m"], res.meta["included"], sec, peak)
    return {"new": n_new, "stopped": stopped, "timing": timing_rows, "seconds": time.time() - t_start}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--step", type=int, required=True, help="denoising step to read out (a step the AO was trained on, e.g. 6 or 13)")
    ap.add_argument("--n-per-attr", type=int, default=None, help="pairs per attribute (default: minimal_pairs.n_per_attr)")
    ap.add_argument("--attributes", default=None, help="comma-separated (default: minimal_pairs.attributes)")
    ap.add_argument("--ig-steps", type=int, default=None, help="number of AtP-IG integration points (default: minimal_pairs.ig_steps)")
    ap.add_argument("--vlm-model", default=None)
    ap.add_argument("--probe-last", type=int, default=None,
                    help="last block to probe (default: minimal_pairs.readout; 23 = up to the final block)")
    ap.add_argument("--max-hours", type=float, default=None,
                    help="stop starting new pairs after this many hours (the completed prefix can be aggregated)")
    ap.add_argument("--pair-plan", default=None,
                    help="JSON of candidate pairs and required counts ({attribute: {candidates, need}}; attributes "
                         "reaching `need` aggregated pairs skip the rest)")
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
    n = args.n_per_attr if args.n_per_attr is not None else mpc.n_per_attr
    plan = json.loads(Path(args.pair_plan).read_text(encoding="utf-8")) if args.pair_plan else None
    pairs = plan_pairs(cfg, plan) if plan else select_pairs(cfg, n, args.attributes, floor_from_args(args))
    need = {a: int(v["need"]) for a, v in plan.items()} if plan else None
    suffix = args.run_name or cfg.run_name
    run = ExperimentRun(
        name=f"pair_atp_x0_vlm_t{args.step}_{suffix}", config=cfg.to_dict(), results_root=cfg.results_root,
        description=(f"AtP-IG with an x̂0 -> same-size VLM readout (step {args.step}, contrast latent own, components in blocks 0..{args.probe_last if args.probe_last is not None else mpc.readout}, "
                     f"{'--pair-plan candidates' if plan else f'{n} pairs per attribute'}, {len(pairs)} pairs total)"),
        existing_dir=args.resume)
    if args.emit_run_dir:
        Path(args.emit_run_dir).write_text(f"{run.dir}\n", encoding="utf-8")

    ig = run_ig(args, cfg, run, pairs, args.step, need)
    meta = load_meta(run.dir, PER_PAIR, "pair_id")
    if plan:
        run.add_note("pairs", f"{len(pairs)} candidates from `{args.pair_plan}` in order, until the aggregated pairs per attribute reach "
                     + ", ".join(f"{a} {v}" for a, v in need.items()) + f" (`{pairs_dir(cfg) / 'pairs.jsonl'}`)")
        (run.dir / "pair_plan.json").write_text(json.dumps(plan, ensure_ascii=False, indent=1), encoding="utf-8")
    else:
        run.add_note("pairs", f"rank < {n} per attribute from `{pairs_dir(cfg) / 'pairs.jsonl'}` ({len(pairs)} pairs)")
    run.add_note("completed pairs", f"{len(meta)} pairs ({ig['new']} this run, {ig['seconds']:.0f} s)")
    if ig["stopped"]:
        run.add_note("stopped early", f"{ig['stopped']} (--max-hours)")
    run.add_note("per_pair", "`per_pair/<pair_id>.csv` (long format) / `.npz` (per-head AtP-IG) / `.json` (answers, ΔM, checks)")
    if ig["timing"]:
        trows = []
        for flag, label in ((False, "screening only"), (True, "through AtP-IG")):
            rs = [r for r in ig["timing"] if r["attributed"] == flag]
            keys = [k for k in dict.fromkeys(k for r in rs for k in r) if k != "attributed"]
            trows += [{"stage": label, "item": k, "mean per pair": round(float(np.mean([r.get(k, 0) for r in rs])), 2),
                       "pairs": len(rs)} for k in keys]
        run.add_result_table("Time per pair (s, this run)", trows)
    if meta:
        rows = []
        for a in select(list(plan) if plan else args.attributes.split(",") if args.attributes else mpc.attributes):
            ms = [m for m in meta.values() if m["attribute"] == a.id]
            if ms:
                inputs = [m["checks"]["input"] for m in ms if m.get("checks", {}).get("input")]
                err = [abs(c["x"] + c["enc"] + c["pooled"] - c["delta_m"]) / max(abs(c["delta_m"]), 1e-6) for c in inputs]
                rows.append({"attribute": a.id, "tier": a.tier, "pairs": len(ms), "same answer": sum(m["same_answer"] for m in ms),
                             "aggregated": sum(m["included"] for m in ms),
                             "mean ΔM": round(float(np.mean([m["delta_m"] for m in ms])), 3),
                             "median input completeness error": round(float(np.median(err)), 4) if err else None})
        run.add_result_table("Pairs and ΔM per attribute", rows)
    run.finalize(settings={"step": args.step, "readout": mpc.readout, "probe_last": args.probe_last, "contrast_latent": "own",
                           "ig_steps": args.ig_steps or mpc.ig_steps, "ig_scan_points": mpc.ig_scan_points,
                           "n_per_attr": n, "min_rank": args.min_rank, "min_rank_attrs": args.min_rank_attrs, "pairs": len(pairs),
                           "max_hours": args.max_hours, "pair_plan": args.pair_plan})
    logger.info("done -> %s", run.dir / "summary.md")



if __name__ == "__main__":
    main()
