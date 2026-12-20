#!/usr/bin/env python
"""Build the text-prompt dataset for training (append-only).

Mixes LLM-generated prompts (category-controlled, with some attributes left unspecified) and
public sets (DiffusionDB / PartiPrompts, ...) and writes <data_root>/prompts.jsonl
(id, text, source, category, underspecified, seed, split).

**If prompts.jsonl already exists, rows are only appended.** prompts.train / heldout in the
config are treated as target totals; only the shortfall is generated and appended after the
existing rows (existing id/text/seed/split are never changed: activations are keyed by id, so
renumbering would invalidate the cache). If the targets are already met, nothing is written.
To add data, raise the targets in the config and rerun.

Examples:
    python scripts/10_generate_prompts.py --config configs/reading.yaml
    python scripts/10_generate_prompts.py --config configs/reading.yaml --provider gemini --limit 100
"""
from __future__ import annotations

import argparse
import json
import logging
import random
from collections import Counter
from datetime import datetime
from pathlib import Path

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from diffusion_ao.api.clients import configure_hf, create_client

configure_hf()  # point the DiffusionDB download cache at the config's paths.hf_home
from diffusion_ao.config import load_config
from diffusion_ao.paths import add_path_args, apply_path_args
from diffusion_ao.prompts.generate import generate_llm_prompts
from diffusion_ao.prompts.public_sets import (
    load_coco_captions,
    load_conceptual_captions,
    load_diffusiondb_prompts,
    load_lexica_prompts,
    load_midjourney_prompts,
    load_parti_prompts,
    norm_text,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def read_existing(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def next_index(existing: list[dict]) -> int:
    """Next ID number to assign (existing max + 1). IDs have the form p{i:06d}."""
    if not existing:
        return 0
    nums = []
    for r in existing:
        rid = str(r["id"])
        if rid.startswith("p") and rid[1:].isdigit():
            nums.append(int(rid[1:]))
        else:
            raise ValueError(f"unexpected prompt ID format: {rid!r} (only p000000 is supported)")
    return max(nums) + 1


def load_stats(path: Path, existing: list[dict]) -> dict:
    """Read an existing stats.json. The legacy format without rounds is restored as round 1."""
    stats = {}
    if path.exists():
        with open(path, encoding="utf-8") as f:
            stats = json.load(f)
    if existing and not stats.get("rounds"):
        stats["rounds"] = [{
            "at": None, "added": len(existing), "total_after": len(existing),
            "id_range": [existing[0]["id"], existing[-1]["id"]],
            "by_source": dict(Counter(r.get("source", "?") for r in existing)),
            "config": stats.get("config"),
            "note": "restored from a legacy stats.json without rounds (initial generation)",
        }]
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--provider", choices=["openai", "gemini"], default=None,
                    help="LLM provider (default: api.provider in the config)")
    ap.add_argument("--batch", action=argparse.BooleanOptionalAction, default=None,
                    help="use the Batch API (default: api.use_batch in the config; --no-batch for synchronous)")
    ap.add_argument("--keys", default="configs/api_keys.json")
    ap.add_argument("--limit", type=int, default=None, help="override the target total (for reduced runs)")
    ap.add_argument("--out", default=None, help="output jsonl (default: <data_root>/prompts.jsonl)")
    ap.add_argument("--exclude-prompts", action="append", default=[],
                    help="also exclude texts in this prompts.jsonl as already seen (avoids overlap with another data dir; repeatable)")
    add_path_args(ap)
    args = ap.parse_args()
    apply_path_args(args)

    cfg = load_config(args.config)
    n_train, n_heldout = cfg.prompts.train, cfg.prompts.heldout
    if args.limit:
        # reduced run: scale heldout proportionally (at least 1) and give the rest to train
        n_heldout = min(n_heldout, max(1, round(args.limit * n_heldout / (n_train + n_heldout))))
        n_train = max(0, args.limit - n_heldout)
    out_path = Path(args.out) if args.out else Path(cfg.data_root) / "prompts.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # generate only the shortfall against existing data (existing rows are read, never rewritten)
    existing = read_existing(out_path)
    have = Counter(r["split"] for r in existing)
    need_train = max(0, n_train - have["train"])
    need_heldout = max(0, n_heldout - have["heldout"])
    total = need_train + need_heldout
    if existing:
        logger.info("existing %d (train %d / heldout %d) -> target (train %d / heldout %d): "
                    "adding %d (train %d / heldout %d)", len(existing), have["train"],
                    have["heldout"], n_train, n_heldout, total, need_train, need_heldout)
    if total <= 0:
        logger.info("targets already met, nothing added (%s unchanged). To add more, raise "
                    "prompts.train / heldout in the config and rerun", out_path)
        return

    known_texts = {norm_text(r["text"]) for r in existing}
    for path in args.exclude_prompts:
        if not Path(path).exists():
            raise SystemExit(f"--exclude-prompts file not found: {path}")
        other = read_existing(Path(path))
        known_texts |= {norm_text(r["text"]) for r in other}
        logger.info("excluding as already seen: %s (%d)", path, len(other))
    mix = cfg.prompts.mix
    # registry of public-set sources; adding a key to mix is enough to mix in a new dataset.
    # diffusiondb also fills any shortfall, so it is handled separately at the end (below).
    public_loaders = {
        "parti": load_parti_prompts,
        "midjourney": load_midjourney_prompts,
        "lexica": load_lexica_prompts,
        "coco": load_coco_captions,
        "conceptual": load_conceptual_captions,
    }
    unknown = set(mix) - {"llm", "diffusiondb"} - set(public_loaders)
    if unknown:
        raise SystemExit(f"unknown prompts.mix keys: {sorted(unknown)} (available: "
                         f"llm, diffusiondb, {', '.join(sorted(public_loaders))})")

    # rounding remainder goes to the last public key if any, else diffusiondb (practically
    # unlimited pool), else llm, so the sum always equals total
    n_llm = round(total * mix.get("llm", 0))
    n_ddb = round(total * mix.get("diffusiondb", 0))
    n_public = {k: round(total * mix[k]) for k in public_loaders if mix.get(k, 0) > 0}
    remainder = total - (n_llm + n_ddb + sum(n_public.values()))
    if remainder:
        if n_public:
            n_public[list(n_public)[-1]] += remainder
        elif n_ddb > 0:
            n_ddb += remainder
        else:
            n_llm += remainder

    requested = {"llm": n_llm, "diffusiondb": n_ddb, **n_public}
    rows: list[dict] = []
    if n_llm > 0:
        provider = args.provider or cfg.api.provider
        client = create_client(provider, cfg.api.model_for(provider),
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
        rows += [{**r, "source": "llm"} for r in generate_llm_prompts(
            client, cfg.prompts.llm_categories, n_llm,
            batch_size=cfg.prompts.llm_batch_size,
            max_concurrency=cfg.api.max_concurrency,
            # when appending, offset the batch numbers from the previous round; identical
            # requests would hit the API cache and return the same prompts (nothing added)
            batch_offset=len(existing),
            exclude=known_texts)]
        logger.info("API usage: %s", client.usage_summary())
    for key, count in n_public.items():
        if count <= 0:
            continue
        rows += [{**r, "source": key} for r in public_loaders[key](
            count, seed=cfg.prompts.base_seed, exclude=known_texts)]

    # Fill the shortfall: the LLM may fall short due to duplicate responses or batch failures,
    # and PartiPrompts is capped at 1407 prompts after filtering (fewer after repeated appends).
    # DiffusionDB has over a million prompts, so the shortfall is added to its sample to reach
    # total (which is why DiffusionDB comes last).
    # Configs with mix.diffusiondb = 0 (e.g. debug) are not filled, to keep the intended mix.
    n_ddb_eff = n_ddb
    if n_ddb > 0:
        fill = (n_llm + sum(n_public.values())) - len(rows)
        if fill > 0:
            n_ddb_eff += fill
            level = logger.warning if fill > 0.1 * total else logger.info
            level("filling shortfall of %d with DiffusionDB (requested %s, got %d; "
                  "diffusiondb %d -> %d)",
                  fill, {"llm": n_llm, **n_public}, len(rows), n_ddb, n_ddb_eff)
    if n_ddb_eff > 0:
        rows += [{**r, "source": "diffusiondb"} for r in load_diffusiondb_prompts(
            n_ddb_eff, nsfw_threshold=cfg.prompts.nsfw_threshold, seed=cfg.prompts.base_seed,
            exclude=known_texts)]

    # deduplicate against existing and new rows (public sets are already excluded at the pool,
    # but LLM outputs and cross-source collisions can remain, hence this final gate)
    deduped = []
    for r in rows:
        key = norm_text(r["text"])
        if key in known_texts:
            continue
        known_texts.add(key)
        deduped.append(r)
    if len(deduped) < len(rows):
        logger.info("deduplication: %d -> %d", len(rows), len(deduped))
    rows = deduped

    # deterministically assign ID, generation seed, and train/heldout split (new rows only)
    start = next_index(existing)
    rng = random.Random(cfg.prompts.base_seed + start)  # a different stream per round
    rng.shuffle(rows)
    if len(rows) != total:
        logger.warning("number of generated prompts %d does not match the required %d "
                       "(train %d + heldout %d)", len(rows), total, need_train, need_heldout)
    need_heldout = min(need_heldout, len(rows))
    new_rows = []
    for i, r in enumerate(rows):
        new_rows.append({
            "id": f"p{start + i:06d}",
            "text": r["text"],
            "source": r["source"],
            "category": r.get("category", r["source"]),
            "underspecified": r.get("underspecified", []),
            "nsfw_score": r.get("nsfw_score"),
            "seed": rng.randrange(2**31),
            "split": "heldout" if i < need_heldout else "train",
        })

    # append only (existing bytes are never rewritten)
    with open(out_path, "a", encoding="utf-8") as f:
        for rec in new_rows:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        f.flush()

    stats_path = out_path.with_suffix(".stats.json")
    stats = load_stats(stats_path, existing)
    all_rows = existing + new_rows
    by_split = Counter(r["split"] for r in all_rows)
    stats.update({
        "total": len(all_rows),
        "train": by_split["train"],
        "heldout": by_split["heldout"],
        "target": {"train": n_train, "heldout": n_heldout},
        "by_source": dict(Counter(r["source"] for r in all_rows)),
        "config": cfg.config_path,
    })
    stats.setdefault("rounds", []).append({
        "at": datetime.now().isoformat(timespec="seconds"),
        "added": len(new_rows),
        "total_after": len(all_rows),
        "id_range": [new_rows[0]["id"], new_rows[-1]["id"]] if new_rows else None,
        "requested_by_source": requested,
        "by_source": dict(Counter(r["source"] for r in new_rows)),
        "by_split": dict(Counter(r["split"] for r in new_rows)),
        "config": cfg.config_path,
    })
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    logger.info("added %d -> %s (total %d: train %d / heldout %d)",
                len(new_rows), out_path, len(all_rows), by_split["train"], by_split["heldout"])


if __name__ == "__main__":
    main()
