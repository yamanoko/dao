#!/usr/bin/env python
"""Merge the datasets of several data roots into one dataset relative to a common parent
directory (no API / GPU).

A dataset's `act_file` / `image` / `x0_previews` are relative to its own data_root, so rows from
different roots cannot be mixed in one training run as is. Each row's paths are prefixed with its
data_root name (relative to the parent); setting the training config's `paths.data` to the parent
(`.`) then resolves activations from all sources. ids and prompt_ids can collide across sources
(e.g. p000123 in two roots), so they are prefixed with `<tag>:`.

If a split of the same name already exists at the target, exits without writing (existing data
is never overwritten).

Example:
    python scripts/43_merge_datasets.py --config configs/reading.yaml \
        --source a=data_a:derived_a/dataset \
        --source b=data_b:derived_b/dataset \
        --splits train --target merged/dataset
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from diffusion_ao.config import load_config
from diffusion_ao.dataset.cache_io import read_jsonl, write_jsonl
from diffusion_ao.paths import add_path_args, apply_path_args

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

PATH_KEYS = ("act_file", "image")


def rebase_row(row: dict, tag: str, data_dir: str) -> dict:
    """Rebase a row's paths onto the parent and prefix its ids with `<tag>:` (input is not modified)."""
    out = dict(row)
    for k in PATH_KEYS:
        if out.get(k):
            out[k] = f"{data_dir}/{out[k]}"
    if isinstance(out.get("x0_previews"), dict):
        out["x0_previews"] = {s: f"{data_dir}/{p}" for s, p in out["x0_previews"].items()}
    for k in ("id", "prompt_id"):
        if out.get(k) is not None:
            out[k] = f"{tag}:{out[k]}"
    out["source_set"] = tag
    return out


def parse_source(text: str) -> tuple[str, str, str]:
    tag, rest = text.split("=", 1)
    data_dir, dataset_dir = rest.split(":", 1)
    if not tag or ":" in tag:
        raise ValueError(f"invalid tag: {text!r}")
    return tag, data_dir.strip("/"), dataset_dir


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, help="config that defines paths.root (the parent directory)")
    ap.add_argument("--source", action="append", required=True,
                    help="<tag>=<data_root (relative to parent)>:<dataset dir (relative to parent)>; repeatable")
    ap.add_argument("--splits", default="train", help="splits to merge (comma-separated, e.g. train / validation_t1,validation_t2)")
    ap.add_argument("--target", required=True, help="output dataset dir (relative to parent)")
    add_path_args(ap)
    args = ap.parse_args()
    apply_path_args(args)

    cfg = load_config(args.config)
    root = Path(cfg.paths.resolve("root"))
    target = root / args.target
    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    exists = [s for s in splits if (target / f"{s}.jsonl").exists()]
    if exists:
        raise SystemExit(f"already exists at the target (not overwriting): {[str(target / f'{s}.jsonl') for s in exists]}")
    sources = [parse_source(s) for s in args.source]
    if len({t for t, _, _ in sources}) != len(sources):
        raise SystemExit("duplicate tag")

    stats: dict[str, dict[str, int]] = {}
    for split in splits:
        rows: list[dict] = []
        for tag, data_dir, dataset_dir in sources:
            path = root / dataset_dir / f"{split}.jsonl"
            if not path.exists():
                logger.warning("missing (skipped): %s", path)
                continue
            src = read_jsonl(path)
            rows += [rebase_row(r, tag, data_dir) for r in src]
            stats.setdefault(split, {})[tag] = len(src)
            logger.info("%s / %s: %d rows (%s)", split, tag, len(src), path)
        # spot-check that activations resolve via the parent-relative paths (catches a wrong data_dir early)
        for r in rows[:: max(1, len(rows) // 5)][:5]:
            if not (root / r["act_file"]).exists():
                raise SystemExit(f"activation not found: {root / r['act_file']} (check the data_root part of --source)")
        ids = Counter(r["id"] for r in rows)
        dup = [i for i, c in ids.items() if c > 1]
        if dup:
            raise SystemExit(f"{split}: duplicate ids (e.g. {dup[:3]})")
        write_jsonl(target / f"{split}.jsonl", rows)
        logger.info("%s: %d rows total -> %s", split, len(rows), target / f"{split}.jsonl")
    # one file per split set (train and eval sets may be written to the same dir by separate calls)
    (target / f"merge_sources.{'+'.join(splits)}.json").write_text(json.dumps({
        "root": str(root), "sources": [{"tag": t, "data": d, "dataset": s} for t, d, s in sources],
        "rows": stats, "command": " ".join(sys.argv)}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
