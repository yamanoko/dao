#!/usr/bin/env python
"""Compare evaluations (60 -> 61) of several checkpoints of the same training run and pick the best one (no GPU / API).

Inputs are `--eval <checkpoint>/<eval set>=<eval run dir from 60>` pairs. For each eval run, the metrics.csv
(accuracy after the LLM judge) of the baseline run that 61 created for it (matched via `--eval-run` in its
config.yaml) is read.

Metrics (per eval set, all task x method weighted by n):
- oracle - control = oracle - max(no_act, shuffled) (the part due to reading the activation)
- oracle - x0_vlm (difference from the same-scale local VLM baseline)
The best checkpoint has the largest mean "oracle - control" over eval sets (ties: mean oracle - x0_vlm).

Example:
    python scripts/62_compare_checkpoints.py --config configs/reading.yaml \
        --eval epoch1/setA=<eval run> --eval epoch1/setB=<eval run> ... --name my_ckpt_compare
"""
from __future__ import annotations

import argparse
import csv
import logging
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from diffusion_ao.config import load_config
from diffusion_ao.eval.scoring import find_baseline_runs, summarize_variants
from diffusion_ao.paths import add_path_args, apply_path_args
from diffusion_ao.reporting import ExperimentRun

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

def pick_best(table: dict[str, dict[str, dict[str, float]]]) -> tuple[str, dict[str, float]]:
    """{checkpoint: {eval set: metrics}} -> (best checkpoint, metrics averaged over eval sets)."""
    means = {}
    for ck, sets in table.items():
        vals = list(sets.values())
        means[ck] = {k: sum(s.get(k, 0.0) for s in vals) / len(vals)
                     for k in ("oracle", "oracle_minus_ctrl", "oracle_minus_x0_vlm")}
    best = max(means, key=lambda c: (means[c]["oracle_minus_ctrl"], means[c]["oracle_minus_x0_vlm"]))
    return best, means


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--eval", action="append", required=True,
                    help="<checkpoint>/<eval set>=<eval run dir from 60>; repeatable")
    ap.add_argument("--name", default=None, help="run name (default <run_name>_ckpt_compare)")
    add_path_args(ap)
    args = ap.parse_args()
    apply_path_args(args)
    cfg = load_config(args.config)

    baselines = find_baseline_runs(Path(cfg.results_root))
    table: dict[str, dict[str, dict[str, float]]] = defaultdict(dict)
    by_task: list[dict] = []
    order: list[str] = []
    for item in args.eval:
        key, erun = item.split("=", 1)
        ck, es = key.split("/", 1)
        base = baselines.get(erun.rstrip("/"))
        if base is None:
            raise SystemExit(f"no result from 61 for: {erun} (run 61 first)")
        rows = list(csv.DictReader(open(base / "metrics.csv", encoding="utf-8")))
        table[ck][es] = summarize_variants(rows)
        if ck not in order:
            order.append(ck)
        groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
        for r in rows:
            groups[(r["task"], r["method"])].append(r)
        for (task, method), rs in sorted(groups.items()):
            by_task.append({"checkpoint": ck, "eval_set": es, "task": task, "method": method, **summarize_variants(rs)})
        logger.info("%s / %s: %s (%s)", ck, es, table[ck][es], base.name)

    best, means = pick_best(table)
    run = ExperimentRun(name=args.name or f"{cfg.run_name}_ckpt_compare", config=cfg.to_dict(),
                        results_root=cfg.results_root,
                        description="compare per-checkpoint evaluations (60/61) of one training run and pick the best checkpoint")
    overall = [{"checkpoint": ck, "eval_set": es, **table[ck][es]} for ck in order for es in table[ck]]
    run.write_metrics(overall, "metrics.csv")
    run.write_metrics(by_task, "metrics_by_task.csv")
    mean_rows = [{"checkpoint": ck, **{k: round(v, 4) for k, v in means[ck].items()}} for ck in order]
    run.write_metrics(mean_rows, "metrics_mean.csv")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    for ax, key, title in ((axes[0], "oracle_minus_ctrl", "oracle - max(no_act, shuffled)"),
                           (axes[1], "oracle_minus_x0_vlm", "oracle - x0_vlm")):
        for es in sorted({e for ck in order for e in table[ck]}):
            xs = [ck for ck in order if es in table[ck] and key in table[ck][es]]
            ax.plot(xs, [table[ck][es][key] for ck in xs], marker="o", label=es)
        ax.axhline(0, color="gray", lw=0.5)
        ax.set_title(title)
        ax.set_xlabel("checkpoint")
        ax.legend()
    run.save_plot(fig, "checkpoint_compare", "oracle - control and oracle - x0_vlm per checkpoint (by eval set)")

    run.add_note("best checkpoint", f"{best} (mean oracle - control over eval sets {means[best]['oracle_minus_ctrl']:+.4f}, "
                                   f"oracle - x0_vlm {means[best]['oracle_minus_x0_vlm']:+.4f})")
    run.add_note("selection", "largest mean oracle - max(no_act, shuffled) over eval sets (ties: mean oracle - x0_vlm)")
    run.add_result_table("mean over eval sets", mean_rows)
    run.add_result_table("checkpoint x eval set", overall)
    run.add_result_table("checkpoint x eval set x task x method", by_task)
    run.finalize(settings={"evals": len(args.eval), "checkpoints": ",".join(order)})
    (Path(cfg.results_root) / "latest_ckpt_compare.txt").write_text(f"{run.dir}\n{best}\n", encoding="utf-8")
    logger.info("best checkpoint: %s -> %s", best, run.dir)


if __name__ == "__main__":
    main()
