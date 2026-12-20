#!/usr/bin/env python
"""Join prompts x QA x activation cache and build the training manifests.

train / heldout are fully rebuilt every time, but the **eval sets (validation_t{1,2} /
train_eval_t{1,2}) reuse their existing rows** and only top up missing ones, so that adding QA
and rebuilding does not replace the evaluation targets (keeping earlier LLM-judge results
comparable). Pass `--rebuild-validation` to resample them.

Example:
    python scripts/40_build_dataset.py --config configs/reading.yaml
    python scripts/40_build_dataset.py --config ... --rebuild-validation  # resample the eval sets
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from diffusion_ao.config import load_config
from diffusion_ao.dataset.build import build_dataset
from diffusion_ao.dataset.cache_io import read_jsonl, write_jsonl
from diffusion_ao.paths import add_path_args, apply_path_args

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

# Eval sets whose existing rows are reused on rebuild (keeps LLM-judged targets fixed)
EVAL_SPLITS = ("validation_t1", "validation_t2", "train_eval_t1", "train_eval_t2")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--rebuild-validation", action="store_true",
                    help="resample validation_t{1,2} / train_eval_t{1,2} instead of reusing them"
                         " (breaks correspondence with already-scored eval results)")
    add_path_args(ap)
    args = ap.parse_args()
    apply_path_args(args)

    cfg = load_config(args.config)
    data_root = Path(cfg.data_root)
    derived_root = Path(cfg.derived_root)  # reads qa/, writes dataset/
    out_dir = derived_root / "dataset"

    existing_eval_splits: dict[str, list[dict]] = {}
    if not args.rebuild_validation:
        for name in EVAL_SPLITS:
            path = out_dir / f"{name}.jsonl"
            if path.exists():
                existing_eval_splits[name] = read_jsonl(path)
        if existing_eval_splits:
            logger.info("Reusing existing eval sets: %s (pass --rebuild-validation to resample)",
                        {k: len(v) for k, v in existing_eval_splits.items()})

    splits, stats = build_dataset(
        data_root,
        derived_root,
        validation_per_prompt=cfg.qa.validation_per_prompt(),
        train_eval_prompts=cfg.qa.train_eval_prompts,
        seed=cfg.prompts.base_seed,
        existing_eval_splits=existing_eval_splits,
        prompts_path=cfg.prompts_path,
    )

    for split, rows in splits.items():
        write_jsonl(out_dir / f"{split}.jsonl", rows)
    with open(out_dir / "stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    logger.info("Dataset built: %s", stats)


if __name__ == "__main__":
    main()
