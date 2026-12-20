#!/usr/bin/env python
"""Generate predictions of the Oracle + controls (b)(c) (held-out + training data).

- Loads a trained checkpoint (output of 50: .../checkpoints/final) and runs inference on the eval QA for
  each (stream, layer, step) of the given grid, saving the predictions.
  The evaluated splits are chosen with `--splits` (default: both):
    heldout -> dataset/validation_t1.jsonl / validation_t2.jsonl
    train   -> dataset/train_eval_t1.jsonl / train_eval_t2.jsonl (subset for measuring accuracy on
              training data = degree of overfitting, under the same conditions as held-out)
  `--tasks t1` etc. evaluates only one task. Restricting methods, e.g. `--methods specific`, evaluates only
  a newly added method (without rerunning already scored methods).
- No scoring here (LLM-judge scoring of all free-form QA is done by 61).
- Writes the input list for baseline (a) (x0-prediction image x QA), processed by 61.

Examples:
    python scripts/60_eval_oracle.py --config configs/reading.yaml \
        --checkpoint results/<YYYYMMDD-HHMMSS>_train_.../checkpoints/final
    python scripts/60_eval_oracle.py --config ... --checkpoint ... --limit 20 --variants oracle  # DBG
    python scripts/60_eval_oracle.py --config ... --checkpoint ... --splits heldout
    python scripts/60_eval_oracle.py --config ... --checkpoint ... \
        --splits heldout --methods specific   # evaluate only the specific QA
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from diffusion_ao.api.clients import configure_hf

configure_hf()  # HF_TOKEN / HF_HOME must be set before importing huggingface_hub

import torch

from diffusion_ao.config import load_config
from diffusion_ao.dataset.cache_io import read_jsonl, write_jsonl
from diffusion_ao.eval.qualitative import write_qualitative_samples
from diffusion_ao.eval.run_eval import evaluate_combos
from diffusion_ao.eval.scoring import METHODS, filter_rows
from diffusion_ao.model.oracle import DiffusionOracle
from diffusion_ao.paths import add_path_args, apply_path_args
from diffusion_ao.qa.templates import question_for_record
from diffusion_ao.reporting import ExperimentRun

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


# eval split -> file name under dataset/ ({task} is t1 / t2)
SPLIT_FILES = {
    "heldout": "validation_{task}.jsonl",
    "train": "train_eval_{task}.jsonl",
}


def _int_list(s: str) -> list[int]:
    return [int(x) for x in s.split(",") if x.strip() != ""]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", required=True, help="checkpoint directory saved by 50")
    ap.add_argument("--layers", type=_int_list, default=None,
                    help="layers to evaluate (default: the checkpoint's selector)")
    ap.add_argument("--timesteps", type=_int_list, default=None)
    ap.add_argument("--told-layer", type=int, default=None,
                    help="block told to the AO (header and FiLM embedding). Default: the block read. "
                         "Set it to make the AO read an untrained block as a trained one (OOD)")
    ap.add_argument("--stream-modes", default=None,
                    help="stream_modes to evaluate (comma-separated: img,txt,both; default: checkpoint)")
    ap.add_argument("--variants", default="oracle,no_act,shuffled")
    ap.add_argument("--tasks", default="t1,t2", help="tasks to evaluate (comma-separated: t1,t2)")
    ap.add_argument("--splits", default="heldout,train",
                    help="splits to evaluate (comma-separated: heldout,train). "
                         "train = eval subset of the training data (to check overfitting)")
    ap.add_argument("--methods", default="template,specific",
                    help="methods to evaluate (comma-separated: template,specific). "
                         "Use to run only a newly added method (e.g. --methods specific)")
    ap.add_argument("--limit", type=int, default=None,
                    help="max eval QA per split x task (for debugging)")
    ap.add_argument("--qualitative-samples", type=int, default=None,
                    help="number of samples for manual inspection (default: config eval.qualitative_samples; 0 = off, -1 = all)")
    ap.add_argument("--mask-ratio", type=float, default=None,
                    help="diagnostic: evaluate with this ratio of adapter output tokens masked "
                         "(only for checkpoints trained with token_mask; the mask is deterministic "
                         "per example; default: no mask)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--emit-run-dir", default=None,
                    help="write the created run dir path to this file"
                         " (to pass the eval run dir on to 61)")
    add_path_args(ap)
    args = ap.parse_args()
    apply_path_args(args)

    cfg = load_config(args.config)
    data_root = Path(cfg.data_root)          # activations / images / x0_previews
    derived_root = Path(cfg.derived_root)    # eval datasets (text)

    ckpt = Path(args.checkpoint)
    with open(ckpt / "oracle_config.json", encoding="utf-8") as f:
        ckpt_cfg = json.load(f)
    sel = ckpt_cfg.get("selector", {})
    layers = args.layers or sel.get("layers", cfg.training.selector.layers)
    steps = args.timesteps or sel.get("step_indices", cfg.training.selector.step_indices)
    if args.stream_modes:
        stream_modes = args.stream_modes.split(",")
    else:
        stream_modes = [sel.get("stream_mode", cfg.training.selector.stream_mode)]
    combos = [(s, l, t) for s in stream_modes for l in layers for t in steps]
    variants = [v.strip() for v in args.variants.split(",")]

    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    unknown = [s for s in splits if s not in SPLIT_FILES]
    if unknown:
        ap.error(f"unknown split: {unknown} (allowed: {list(SPLIT_FILES)})")
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    unknown_m = [m for m in methods if m not in METHODS]
    if unknown_m:
        ap.error(f"unknown method: {unknown_m} (allowed: {list(METHODS)})")
    limit = args.limit or cfg.eval.limit
    records = []
    counts: dict[tuple[str, str], int] = {}
    for split in splits:
        for task in tasks:
            path = derived_root / "dataset" / SPLIT_FILES[split].format(task=task)
            if not path.exists():
                logger.warning(
                    "%s not found; skipping split=%s / task=%s"
                    " (rerun 40 (dataset build) to create it)", path, split, task)
                counts[(split, task)] = 0
                continue
            rows = read_jsonl(path)
            # filter by method (template / specific). Rows of legacy datasets without method count
            # as specific (same convention as 61's aggregation)
            n_all = len(rows)
            rows = filter_rows(rows, methods=methods)
            if len(rows) < n_all:
                logger.info("%s: kept %d/%d rows with method=%s", path.name, len(rows), n_all, methods)
            if limit:
                rows = rows[:limit]
            # the split comes from the file (so it is set even for records from legacy datasets)
            records += [{**r, "split": split} for r in rows]
            counts[(split, task)] = len(rows)
    if not records:
        raise SystemExit(
            f"no eval QA found (splits={splits} tasks={tasks} methods={methods}, "
            f"searched {derived_root}/dataset). Run 40 (dataset build)"
            " (run 30 first if QA for the requested method has not been generated)")

    mask_suffix = f"_mask{args.mask_ratio:g}" if args.mask_ratio else ""
    run = ExperimentRun(
        name=args.run_name or f"eval_{cfg.run_name}{mask_suffix}",
        config=cfg.to_dict(),
        results_root=cfg.results_root,
        description=f"eval checkpoint={ckpt} combos={len(combos)} "
                    f"variants={variants} splits={splits} tasks={tasks} "
                    f"methods={methods} "
                    + (f"eval_mask_ratio={args.mask_ratio} " if args.mask_ratio else "")
                    +
                    # the input prompt format follows the training setting (checkpoint)
                    f"prompt_style={ckpt_cfg.get('prompt_style', 'legacy (system prompt + header)')}",
    )

    logger.info("loading checkpoint: %s", ckpt)
    oracle = DiffusionOracle.load_checkpoint(ckpt, cfg.training.decoder_model_id)
    oracle.to(args.device)
    oracle.eval()
    if args.mask_ratio:
        # diagnostic: apply the same token mask as in training to the eval inputs (deterministic per example)
        oracle.set_eval_mask(args.mask_ratio, seed=cfg.training.seed)
        logger.info("eval token mask: ratio=%.3f (diagnostic)", args.mask_ratio)

    rows = evaluate_combos(
        oracle, records, data_root, combos,
        variants=variants,
        batch_size=cfg.eval.batch_size,
        max_new_tokens=cfg.eval.max_new_tokens,
        token_k_range=cfg.training.token_sampling.k_range(),
        device=args.device,
        told_layer=args.told_layer,
    )
    write_jsonl(run.dir / "predictions.jsonl", rows)

    # for manual inspection: samples showing input text, generated images, gold, and each variant's output
    n_qual = cfg.eval.qualitative_samples if args.qualitative_samples is None \
        else args.qualitative_samples
    qual = write_qualitative_samples(
        rows, run.dir / "qualitative", data_root, n_samples=n_qual,
        title=f"Qualitative evaluation samples: {run.name}",
        note="before scoring (judge results are in qualitative/ of 61's run dir)",
    )
    if qual:
        run.add_note("qualitative samples", f"up to {'all' if n_qual < 0 else f'{n_qual} groups'} per comparison axis"
                                     " saved for manual inspection -> "
                                     "[qualitative/samples.md](qualitative/samples.md) (index)")

    # input list for baseline (a) x0 prediction -> VLM-VQA (processed by 61)
    baseline_inputs = []
    for rec in records:
        for t in steps:
            x0 = rec.get("x0_previews", {}).get(str(t))
            if x0:
                baseline_inputs.append({
                    "qa_id": rec["id"], "step": t, "image": x0,
                    # the template method uses one paraphrase (chosen deterministically for evaluation),
                    # so the baseline is scored on the same question text as the oracle prediction rows
                    "question": question_for_record(rec),
                    "gold_free": rec["answer_free"],
                    "split": rec.get("split"), "task": rec["task"], "kind": rec.get("kind"),
                    "method": rec.get("method", "specific"), "q_id": rec.get("q_id"),
                })
    write_jsonl(run.dir / "x0_baseline_inputs.jsonl", baseline_inputs)
    run.add_note("predictions", f"{len(rows)} rows -> predictions.jsonl (scored by 61's LLM judge)")
    run.add_note("baseline (a) inputs", f"{len(baseline_inputs)} -> x0_baseline_inputs.jsonl (processed by 61)")
    breakdown = ", ".join(f"{s}/{t}={n}" for (s, t), n in counts.items())
    run.add_note("eval QA count", f"{len(records)} ({breakdown})")

    run.finalize(settings={
        "checkpoint": str(ckpt),
        "splits": splits,
        "methods": methods,
        "combos": f"{len(combos)} ({stream_modes} x {layers} x {steps})",
        "told_layer": args.told_layer,
        "variants": variants,
        "token_k_range": cfg.training.token_sampling.k_range(),
        "eval_mask_ratio": args.mask_ratio,
        "decoder": cfg.training.decoder_model_id,
    })
    if args.emit_run_dir:
        # the next stage (61: VLM baseline + scoring) takes this run dir as input
        Path(args.emit_run_dir).write_text(f"{run.dir}\n", encoding="utf-8")
    logger.info("eval done -> %s", run.dir / "summary.md")


if __name__ == "__main__":
    main()
