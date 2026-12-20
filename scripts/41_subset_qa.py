#!/usr/bin/env python
"""Deterministically subsample N questions per prompt from an existing QA set (qa/t{1,2}.jsonl)
for a given prompt set, and write them to a new derived qa/ (no API calls).

Use case: when comparing QA generation methods, match the baseline QA to the same activations
and the same number of questions. The prompt set is the prompts that have QA in the reference
qa/ (restricted to `--splits`). Sampling uses a per-(seed, prompt_id, task) RNG, so the mix of
source kinds (template / specific) is preserved in expectation.

`--specific-from <qa/>` replaces the sampled specific (non-template) rows with the same number of
specific rows for the same prompt from another qa/ (template rows are kept), to compare only the
specific-QA method. Prompts with too few replacement rows get as many as are available.
`--template-from <qa/>` does the reverse and replaces only the template rows (specific rows kept).

If qa/t{1,2}.jsonl already exists under the output derived_root, exits without writing
(existing data is never overwritten).

Example:
    python scripts/41_subset_qa.py --config configs/reading.yaml \
        --source-qa <DAO_ROOT>/derived_old/qa \
        --reference-qa <DAO_ROOT>/derived_new/qa --per-prompt t1=2,t2=3
"""
from __future__ import annotations

import argparse
import logging
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from diffusion_ao.config import load_config
from diffusion_ao.dataset.cache_io import qa_exists, read_jsonl, read_qa, write_jsonl
from diffusion_ao.paths import add_path_args, apply_path_args

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def parse_per_prompt(text: str) -> dict[str, int]:
    out = {}
    for part in text.split(","):
        task, n = part.split("=")
        out[task.strip()] = int(n)
    return out


def subset_rows(rows: list[dict], prompt_ids: set[str], n: int, task: str,
                seed: int = 0) -> list[dict]:
    """Deterministically pick n questions from each prompt in prompt_ids (keeps original row order)."""
    by_prompt: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        if r.get("prompt_id") in prompt_ids:
            by_prompt[r["prompt_id"]].append(r)
    keep: set[int] = set()
    for pid, cands in by_prompt.items():
        picked = random.Random(f"{seed}:{pid}:{task}").sample(cands, min(n, len(cands)))
        keep |= {id(r) for r in picked}
    return [r for r in rows if id(r) in keep]


def swap_specific(rows: list[dict], replacement: list[dict], task: str,
                  seed: int = 0, *, template: bool = False) -> tuple[list[dict], int]:
    """Replace the specific-QA rows in rows with the same number of specific rows for the same
    prompt from replacement.

    With template=True, replace template rows with replacement's template rows instead.
    Returns (new rows, number of rows lost due to too few replacements). Non-replaced rows and the
    per-prompt row order are preserved.
    """
    def target(r: dict) -> bool:
        return (r.get("kind") == "template") == template

    pool: dict[str, list[dict]] = defaultdict(list)
    for r in replacement:
        if target(r):
            pool[r["prompt_id"]].append(r)
    need = Counter(r["prompt_id"] for r in rows if target(r))
    picked: dict[str, list[dict]] = {}
    short = 0
    salt = "swap_tpl" if template else "swap"   # salt for the specific-QA swap is kept as "swap" for reproducibility
    for pid, k in need.items():
        cands = pool.get(pid, [])
        picked[pid] = random.Random(f"{seed}:{pid}:{task}:{salt}").sample(cands, min(k, len(cands)))
        short += k - len(picked[pid])
    out: list[dict] = []
    done: set[str] = set()
    for r in rows:
        if not target(r):
            out.append(r)
        elif r["prompt_id"] not in done:   # insert all replacements at the prompt's first target position
            done.add(r["prompt_id"])
            out += picked[r["prompt_id"]]
    return out, short


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--source-qa", required=True, help="source qa/ directory to sample from")
    ap.add_argument("--reference-qa", required=True,
                    help="qa/ directory defining the target prompts (prompts that have QA here)")
    ap.add_argument("--per-prompt", default="t1=2,t2=3", help="questions per task (e.g. t1=2,t2=3)")
    ap.add_argument("--splits", default="train", help="splits to include (comma-separated)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--specific-from", default=None,
                    help="replace specific-QA rows with those from this qa/ directory (template rows kept)")
    ap.add_argument("--template-from", default=None,
                    help="replace template rows with those from this qa/ directory (specific rows kept)")
    add_path_args(ap)
    args = ap.parse_args()
    apply_path_args(args)

    cfg = load_config(args.config)
    out_dir = Path(cfg.derived_root) / "qa"
    per_prompt = parse_per_prompt(args.per_prompt)
    existing = [out_dir / f"{t}.jsonl" for t in per_prompt if qa_exists(out_dir, t)]
    if existing:
        raise SystemExit(f"QA already exists at the output (not overwriting): {existing}")

    splits = set(args.splits.split(","))
    split_of = {r["id"]: r.get("split") for r in read_jsonl(Path(cfg.data_root) / "prompts.jsonl")}
    ref_ids: set[str] = set()
    for task in per_prompt:
        ref_ids |= {r["prompt_id"] for r in read_qa(args.reference_qa, task)}
    prompt_ids = {pid for pid in ref_ids if split_of.get(pid) in splits}
    logger.info("Target prompts: %d (of %d in reference, split=%s)",
                len(prompt_ids), len(ref_ids), sorted(splits))

    for task, n in per_prompt.items():
        rows = subset_rows(read_qa(args.source_qa, task),
                           prompt_ids, n, task, seed=args.seed)
        if args.specific_from:
            rows, lost = swap_specific(rows, read_qa(args.specific_from, task), task, seed=args.seed)
            logger.info("%s: replaced specific QA with rows from %s (%d lost due to too few replacements)",
                        task.upper(), args.specific_from, lost)
        if args.template_from:
            rows, lost = swap_specific(rows, read_qa(args.template_from, task), task,
                                       seed=args.seed, template=True)
            logger.info("%s: replaced template rows with rows from %s (%d lost due to too few replacements)",
                        task.upper(), args.template_from, lost)
        short = sum(1 for c in Counter(r["prompt_id"] for r in rows).values() if c < n)
        write_jsonl(out_dir / f"{task}.jsonl", rows)
        logger.info("%s: %d rows (kind %s, prompts with fewer than %d questions: %d) -> %s", task.upper(),
                    len(rows), dict(Counter(r.get("kind") for r in rows)), n, short,
                    out_dir / f"{task}.jsonl")


if __name__ == "__main__":
    main()
