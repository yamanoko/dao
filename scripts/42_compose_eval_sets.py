#!/usr/bin/env python
"""Concatenate the eval sets (validation_t{1,2}.jsonl) of several dataset/ dirs, tagging each row
with its eval-set tag `val_group`, and write them to the given dataset/ dirs (no API / GPU).

Use cases:
- Put the same union of eval sets into the training datasets of two models being compared, so the
  validation loss during training is measured on the same set and per set (`val_loss_<group>`).
- Build an eval-only derived root holding a single eval set and run 60 on it via `--derived-root`.

Row ids from different QA sources can collide, so ids are rewritten to `<group>:<original id>`.
The target validation_t{1,2}.jsonl are replaced (to swap out the eval sets built by 40).

Example:
    python scripts/42_compose_eval_sets.py \
        --source a=<DAO_ROOT>/derived_a/dataset \
        --source b=<DAO_ROOT>/derived_b/dataset \
        --target <DAO_ROOT>/derived_a/dataset
"""
from __future__ import annotations

import argparse
import logging
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from diffusion_ao.dataset.cache_io import read_jsonl, write_jsonl

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

TASKS = ("t1", "t2")


def compose(sources: list[tuple[str, Path]], task: str) -> list[dict]:
    """Concatenate each source's validation_<task>, tagging rows with val_group."""
    out: list[dict] = []
    for group, dataset_dir in sources:
        path = dataset_dir / f"validation_{task}.jsonl"
        if not path.exists():
            raise SystemExit(f"Eval set not found: {path}")
        for r in read_jsonl(path):
            orig = r["id"].split(":", 1)[1] if r.get("val_group") else r["id"]
            out.append({**r, "id": f"{group}:{orig}", "val_group": group})
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", action="append", required=True,
                    help="<group>=<dataset dir> (repeatable)")
    ap.add_argument("--target", action="append", required=True,
                    help="dataset dir to write to (repeatable)")
    args = ap.parse_args()

    sources = []
    for s in args.source:
        group, path = s.split("=", 1)
        sources.append((group, Path(path)))
    for task in TASKS:
        rows = compose(sources, task)
        for target in args.target:
            write_jsonl(Path(target) / f"validation_{task}.jsonl", rows)
        logger.info("validation_%s: %d rows %s -> %s", task, len(rows),
                    dict(Counter((r["val_group"], r.get("method")) for r in rows)), args.target)


if __name__ == "__main__":
    main()
