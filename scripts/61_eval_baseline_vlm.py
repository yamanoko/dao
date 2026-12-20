#!/usr/bin/env python
"""Baseline (a) x0 prediction -> VLM-VQA + LLM-judge scoring of all predictions + final aggregation.

Takes the eval run dir from 60 (predictions.jsonl / x0_baseline_inputs.jsonl) and:
1. Shows the x0-prediction images to a VLM for free-form QA answers (baseline (a)). Two answerers:
     - `x0_vlm`     : **a VLM of the same scale as the AO decoder**, run locally (main; GPU).
                      The model is resolved from `training.decoder_model_id` via the table
                      (`eval/local_vlm.py`), or set via `eval.x0_vlm.local.model_id` / `--vlm-model`
     - `x0_vlm_api` : API VLM (the `api.provider` model; reference value at a different scale)
   Which to run is set by config `eval.x0_vlm.{local,api}.enabled` / CLI `--x0-vlm`.
   Both run on the same inputs and are shown side by side in the same tables and figures
2. Scores all predictions (oracle / no_act / shuffled / x0_vlm / x0_vlm_api) with an LLM-as-a-judge
3. Aggregates per-timestep judge accuracy for all methods and outputs the crossover figure

`--eval-run` accepts comma-separated **multiple eval run dirs, merged** (to combine runs done per method
into one summary). Rows with the same (qa_id, variant, stream, layer, step) are deduplicated, preferring
the run listed first. Scored pairs hit `<data_root>/api_cache` and local VLM results hit
`<data_root>/api_cache/local_vlm`, so rerunning to merge incurs no double API cost or re-inference.

`--splits` / `--methods` restrict what is aggregated (e.g. score only heldout x specific).

Examples:
    python scripts/61_eval_baseline_vlm.py --config configs/reading.yaml \
        --eval-run results/<YYYYMMDD-HHMMSS>_eval_<run_name>
    python scripts/61_eval_baseline_vlm.py --config ... \
        --eval-run results/<specific-run>,results/<template-run>   # merge and aggregate
    python scripts/61_eval_baseline_vlm.py --config ... --eval-run ... \
        --x0-vlm local --skip-judge      # local VLM only (smoke test without API cost)
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from diffusion_ao.api.clients import configure_hf, create_client
from diffusion_ao.config import X0_VLM_VARIANTS, load_config
from diffusion_ao.dataset.cache_io import read_jsonl, write_jsonl
from diffusion_ao.eval.local_vlm import LocalVlm, matched_vlm_for
from diffusion_ao.eval.plots import accuracy_curve_plot
from diffusion_ao.eval.qualitative import write_qualitative_samples
from diffusion_ao.eval.scoring import (
    accuracy_table, build_judge_requests, filter_rows, parse_judge_responses,
    train_heldout_gap,
)
from diffusion_ao.paths import add_path_args, apply_path_args
from diffusion_ao.reporting import ExperimentRun

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

VQA_SYSTEM = (
    "You answer visual questions about an image. The image may be blurry or noisy because "
    "it is a preview of an unfinished generation — answer with your best reading of it. "
    "Answer concisely."
)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--eval-run", required=True,
                    help="eval run dir from 60 (comma-separated to merge several)")
    ap.add_argument("--splits", default="heldout,train",
                    help="splits to aggregate (comma-separated: heldout,train)")
    ap.add_argument("--methods", default="template,specific",
                    help="methods to aggregate (comma-separated: template,specific). "
                         "Use to skip already scored methods (e.g. --methods specific)")
    ap.add_argument("--x0-vlm", default=None,
                    help="answerers for baseline (a) (comma-separated: local,api / local / api / none. "
                         "Default: enabled flags in config eval.x0_vlm. local = local VLM of the same scale as the AO, "
                         "api = API VLM)")
    ap.add_argument("--vlm-model", default=None,
                    help="local VLM model ID (default: config eval.x0_vlm.local.model_id; "
                         "if unset, resolved from the decoder via the table)")
    ap.add_argument("--vlm-batch-size", type=int, default=None,
                    help="local VLM batch size (default: config eval.x0_vlm.local.batch_size)")
    ap.add_argument("--device", default="cuda", help="device for the local VLM")
    ap.add_argument("--provider", choices=["openai", "gemini"], default=None,
                    help="provider of the API VLM (x0_vlm_api) (default: config api.provider)")
    ap.add_argument("--judge-provider", choices=["openai", "gemini"], default=None,
                    help="provider of the LLM judge (default: config eval.judge_provider; "
                         "if unset, same as the API VLM)")
    ap.add_argument("--batch", action=argparse.BooleanOptionalAction, default=None,
                    help="use the Batch API (default: config api.use_batch; --no-batch for synchronous)")
    ap.add_argument("--keys", default="configs/api_keys.json")
    ap.add_argument("--limit", type=int, default=None, help="max VLM calls (for reduced runs)")
    ap.add_argument("--judge-limit", type=int, default=None,
                    help="max rows sent to the LLM judge (cost control; the rest stay unscored)")
    ap.add_argument("--skip-judge", action="store_true", help="skip the LLM judge (no scoring)")
    ap.add_argument("--qualitative-samples", type=int, default=None,
                    help="number of samples for manual inspection (default: config eval.qualitative_samples; 0 = off, -1 = all)")
    add_path_args(ap)
    args = ap.parse_args()
    apply_path_args(args)
    # HF_HOME / HF_TOKEN must be fixed before loading the local VLM (importing transformers).
    # Gated VLMs (Llama-3.2-Vision) need the token for the first download
    configure_hf(keys_path=args.keys)

    cfg = load_config(args.config)
    data_root = Path(cfg.data_root)
    eval_runs = [Path(p.strip()) for p in args.eval_run.split(",") if p.strip()]
    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    try:
        backends = cfg.eval.x0_vlm.backends(args.x0_vlm)
    except ValueError as e:
        ap.error(str(e))

    def _load(name: str, dedup_keys: tuple[str, ...]) -> list[dict]:
        """Read from several eval run dirs, filter by split / method, and deduplicate.

        Rows of legacy run dirs without split / method count as heldout / specific (same convention as aggregation).
        """
        rows: list[dict] = []
        seen: set[tuple] = set()
        for d in eval_runs:
            for r in filter_rows(read_jsonl(d / name), splits=splits, methods=methods):
                key = tuple(r.get(k) for k in dedup_keys)
                if key in seen:  # prefer the run listed first
                    continue
                seen.add(key)
                rows.append(r)
        return rows

    provider = args.provider or cfg.api.provider
    # The judge provider can be chosen independently (e.g. to keep the grading fixed across experiments,
    # or to switch only the VLM side to gemini to avoid safety filters).
    judge_provider = cfg.eval.judge_provider_for(provider, args.judge_provider)

    # Resolve the local VLM model ID before allocating the GPU or calling the API
    # (a decoder missing from the table stops here instead of silently using a different scale)
    local_cfg = cfg.eval.x0_vlm.local
    local_model = None
    if "local" in backends:
        try:
            local_model = matched_vlm_for(cfg.training.decoder_model_id,
                                          args.vlm_model or local_cfg.model_id)
        except ValueError as e:
            raise SystemExit(str(e))

    def _client(p: str):
        return create_client(p, cfg.api.model_for(p),
                             keys_path=args.keys, cache_dir=cfg.api_cache_dir,
                             reasoning_effort=cfg.api.reasoning_effort,
                             thinking_budget=cfg.api.gemini_thinking_budget,
                             use_batch=cfg.api.use_batch if args.batch is None else args.batch,
                             batch_poll_seconds=cfg.api.batch_poll_seconds,
                             batch_timeout_seconds=cfg.api.batch_timeout_seconds,
                             batch_chunk_size=cfg.api.batch_chunk_size,
                             batch_chunk_bytes=cfg.api.batch_chunk_bytes,
                             batch_parallel_jobs=cfg.api.batch_parallel_jobs,
                             batch_min_chunk_size=cfg.api.batch_min_chunk_size,
                             image_jpeg_quality=cfg.api.image_jpeg_quality)

    # read and filter all inputs **before API cost and GPU allocation** (never submit with 0 rows)
    inputs = _load("x0_baseline_inputs.jsonl", ("qa_id", "step"))
    preds = _load("predictions.jsonl", ("qa_id", "variant", "stream", "layer", "step"))
    if not inputs and not preds:
        raise SystemExit(
            f"no rows to aggregate (splits={splits} methods={methods}, "
            f"inputs {[str(d) for d in eval_runs]}). Run 60 with the corresponding methods")
    logger.info("inputs: %d prediction rows / %d baseline inputs (%d runs, splits=%s methods=%s)"
                " / x0 VLM=%s", len(preds), len(inputs), len(eval_runs), splits, methods,
                backends or "none")

    # create API clients here (to detect missing keys before GPU inference and API cost)
    api_vlm = _client(provider) if "api" in backends else None
    judge_client = None
    if not args.skip_judge:
        judge_client = api_vlm if (api_vlm is not None and judge_provider == provider) \
            else _client(judge_provider)
        if judge_client is not api_vlm:
            logger.info("LLM judge runs on a separate provider: %s (%s)",
                        judge_provider, cfg.api.model_for(judge_provider))

    run = ExperimentRun(
        name=f"baseline_{cfg.run_name}",
        config=cfg.to_dict(),
        results_root=cfg.results_root,
        description="baseline (a) x0-prediction VLM-VQA + LLM judge of all predictions + aggregation"
                    f" (from: {', '.join(d.name for d in eval_runs)} / "
                    f"splits={splits} methods={methods} / x0 VLM={backends})",
    )

    # ---- 1. x0 prediction -> VLM-VQA (free-form; the same inputs go to the local / api answerers) ----
    if args.limit:
        inputs = inputs[: args.limit]
    requests = [
        {
            "messages": [{"role": "system", "content": VQA_SYSTEM},
                         {"role": "user", "content": r["question"]}],
            "images": [str(data_root / r["image"])],
        }
        for r in inputs
    ]
    answerers: list[tuple[str, object]] = []
    if "local" in backends:
        answerers.append(("local", LocalVlm(
            local_model, device=args.device, dtype=local_cfg.dtype,
            batch_size=args.vlm_batch_size or local_cfg.batch_size,
            max_new_tokens=local_cfg.max_new_tokens or cfg.eval.max_new_tokens,
            cache_dir=cfg.api_cache_dir)))
    if "api" in backends:
        answerers.append(("api", api_vlm))
    baseline_rows: list[dict] = []
    vqa_counts: dict[str, tuple[int, int, str]] = {}   # backend -> (succeeded, requested, model)
    for backend, answerer in answerers:
        variant = X0_VLM_VARIANTS[backend]
        responses = answerer.generate_many(
            requests, max_concurrency=cfg.api.max_concurrency,
            desc=f"x0 VLM-VQA ({backend}: {answerer.model})")
        # Failures get pred=None (not an empty string). An empty string would always be judged wrong and
        # bias baseline (a)'s accuracy down, so failures are excluded from scoring and aggregation.
        rows = [
            {**r, "variant": variant, "vlm_backend": backend, "vlm_model": answerer.model,
             "pred": (resp.text.strip() if resp else None)}
            for r, resp in zip(inputs, responses)
        ]
        failed = sum(1 for r in rows if r["pred"] is None)
        if failed:
            logger.warning("x0 VLM-VQA (%s): %d/%d failed (excluded from scoring; a rerun resends"
                           " only the cache misses)", backend, failed, len(rows))
        vqa_counts[backend] = (len(rows) - failed, len(rows), answerer.model)
        baseline_rows += rows
        if backend == "local":
            answerer.close()   # later API stages do not use the GPU

    # ---- 2. LLM judge of all predictions (oracle / no_act / shuffled / x0_vlm / x0_vlm_api) ----
    all_rows = preds + baseline_rows
    judged = 0
    if judge_client is not None:
        target = all_rows[: args.judge_limit] if args.judge_limit else all_rows
        if len(target) < len(all_rows):
            logger.warning("--judge-limit: scoring only %d/%d rows",
                           len(target), len(all_rows))
        # Rows without any prediction (VQA failures) are not scored: they get no judge_correct and are
        # excluded from the denominator. Empty-string predictions are real model output and are scored.
        scorable = [p for p in target if p.get("pred") is not None]
        if len(scorable) < len(target):
            logger.warning("excluding %d/%d rows with missing predictions from scoring",
                           len(target) - len(scorable), len(target))
        judge_reqs = build_judge_requests(
            [{"question": p["question"], "gold": p["gold_free"], "pred": p["pred"]}
             for p in scorable]
        )
        verdicts = parse_judge_responses(
            judge_client.generate_many(judge_reqs, max_concurrency=cfg.api.max_concurrency,
                                       desc=f"LLM judge ({judge_provider})")
        )
        for p, v in zip(scorable, verdicts):
            p["judge_correct"] = v
        judged = sum(1 for v in verdicts if v is not None)
    write_jsonl(run.dir / "predictions_judged.jsonl", preds)
    write_jsonl(run.dir / "x0_baseline_predictions.jsonl", baseline_rows)

    # for manual inspection: samples showing input text, generated images, gold, all variants' outputs + judgments
    n_qual = args.qualitative_samples if args.qualitative_samples is not None \
        else cfg.eval.qualitative_samples
    if write_qualitative_samples(
        all_rows, run.dir / "qualitative", data_root, n_samples=n_qual,
        title=f"Qualitative evaluation samples: {run.name}",
        note="judgment column ○=correct ×=wrong -=unscored (LLM judge)",
    ):
        run.add_note("qualitative samples", f"up to {'all' if n_qual < 0 else f'{n_qual} groups'} per comparison axis"
                                     " saved for manual inspection -> "
                                     "[qualitative/samples.md](qualitative/samples.md) (index)")

    # ---- 3. aggregation + crossover figure (separately per split x task x method) ----
    # split: heldout (generalization) / train (accuracy on training data = degree of overfitting).
    # method: template (abstract questions shared by all prompts) / specific (prompt-specific questions).
    #   Whether the answer can be guessed from the question differs by method, so accuracies are read separately.
    # For re-aggregating legacy run dirs (no split/method columns), missing values count as heldout / specific.
    table = accuracy_table(all_rows)
    for r in table:
        run.log_metric(r)
    for split in sorted({r["split"] for r in table}):
        for task in sorted({r["task"] for r in table if r["split"] == split}):
            for method in sorted({r["method"] for r in table
                                  if r["split"] == split and r["task"] == task}):
                sub = [r for r in table if r["split"] == split and r["task"] == task
                       and r["method"] == method]
                run.add_result_table(
                    f"LLM judge accuracy (variant x step, {task.upper()} / {method} / {split})", sub)
                fig = accuracy_curve_plot(
                    sub, title=f"{task.upper()} {method} [{split}]: "
                               "Oracle vs baselines accuracy vs denoising step")
                run.save_plot(fig, f"crossover_{split}_{task}_{method}",
                              f"crossover figure ({task.upper()} / {method} / {split}: "
                              "Oracle vs x0-VLM (local = same scale as AO / api = reference) vs controls)")

    # training data vs held-out gap (degree of overfitting; only when both splits are present)
    gap = train_heldout_gap(table)
    if gap:
        run.add_result_table("training data - held-out accuracy gap (positive = higher on training data)", gap)

    # Per-q_id accuracy of the template method. Questions with few possible answers (indoor_outdoor, ...)
    # can be guessed, so variant=no_act (no activation injected) rows are listed in the same table for
    # direct comparison with the guessing baseline
    tpl_rows = [r for r in all_rows if r.get("q_id")]
    qtable = accuracy_table(tpl_rows, keys=("split", "task", "q_id", "variant"))
    if qtable:
        run.add_result_table(
            "template method per-question accuracy (variant=no_act is the guessing baseline)", qtable)

    # detailed oracle table (split x task x method x variant x stream x layer x step)
    ctable = accuracy_table(
        preds, keys=("split", "task", "method", "variant", "stream", "layer", "step"))
    if ctable:
        run.add_result_table(
            "LLM judge accuracy (split x task x method x variant x stream x layer x step)", ctable)

    for backend, (ok, req, model) in vqa_counts.items():
        run.add_note(f"VLM-VQA count ({X0_VLM_VARIANTS[backend]})",
                     f"{ok} / {req} requested ({backend}: {model}; {req - ok} failures"
                     " excluded from scoring and aggregation)")
    if not vqa_counts:
        run.add_note("VLM-VQA", "not run (--x0-vlm none / both disabled)")
    if judge_client is not None:
        run.add_note("LLM judge count",
                     f"{judged} / {len(all_rows)} target rows"
                     f" (judge: {judge_provider} / {cfg.api.model_for(judge_provider)})")
    else:
        run.add_note("LLM judge count", "skipped (--skip-judge)")
    usage = []
    for backend, answerer in answerers:
        if answerer is not judge_client:
            usage.append(f"x0 VLM({backend}: {answerer.model}): {answerer.usage_summary()}")
    if judge_client is not None:
        usage.append(f"judge({judge_provider}): {judge_client.usage_summary()}")
    run.add_note("API / inference usage", " / ".join(usage) if usage else "none")
    run.finalize(settings={
        "x0_vlm_backends": backends,
        "x0_vlm_local_model": local_model,
        "x0_vlm_api_model": f"{provider} / {cfg.api.model_for(provider)}"
                            if "api" in backends else None,
        "decoder": cfg.training.decoder_model_id,
        "judge_provider": judge_provider if judge_client is not None else None,
        "judge_model": cfg.api.model_for(judge_provider) if judge_client is not None else None,
        "eval_run": ", ".join(str(d) for d in eval_runs),
        "splits": splits,
        "methods": methods,
        "judge_limit": args.judge_limit,
    })
    logger.info("done -> %s", run.dir / "summary.md")


if __name__ == "__main__":
    main()
