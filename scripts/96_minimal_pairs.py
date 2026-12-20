#!/usr/bin/env python
"""[API / CPU] 96: build minimal pairs (prompt pairs that differ only in one attribute) from heldout prompts.

An LLM finds the phrases expressing each attribute (detect.jsonl), code deterministically picks candidates, the LLM
writes only the new phrase, and code assembles and checks the sentences. Output:
`<derived_root>/minimal_pairs/<pairs_name>/pairs.jsonl` (append-only; a rerun adds only the missing pairs per
attribute). The run dir records pair counts, detections, rejection reasons and LLM usage.

Examples:
    python scripts/96_minimal_pairs.py --config configs/attribution_v1.yaml
    python scripts/96_minimal_pairs.py --config ... --dry-run          # show the plan from (cached) LLM detections only
    python scripts/96_minimal_pairs.py --config ... --attributes hue,brightness --n-pairs 5
    python scripts/96_minimal_pairs.py --config configs/attribution_v2_obj.yaml   # subject-attached attributes (v2_obj)

When only subject-attached attributes (v2_obj) are selected, detection covers only the subject, pairs are built by
rewriting the subject phrase (subject), and attributes short of prompts with a matching subject kind get extra
prompts from the LLM (extra_prompts.jsonl, append-only; `--no-extra` disables this).
"""
from __future__ import annotations

import argparse
import logging
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from diffusion_ao.api.clients import configure_hf

configure_hf()

from diffusion_ao.config import load_config
from diffusion_ao.minimal_pairs.attributes import select
from diffusion_ao.minimal_pairs.build import (
    EXTRA_PROMPTS, BuildStats, HfTokenCounter, SUBJECT_ATTRS, build_pairs, detect_mode, heldout_items, load_extra_items,
    load_pairs, pairs_dir, plan, read_jsonl, run_detection, run_extra_prompts,
)
from diffusion_ao.paths import add_path_args, apply_path_args
from diffusion_ao.reporting import ExperimentRun

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--n-pairs", type=int, default=None, help="target number of pairs per attribute (default: minimal_pairs.n_pairs)")
    ap.add_argument("--attributes", default=None, help="comma-separated (default: minimal_pairs.attributes = all)")
    ap.add_argument("--provider", default=None, help="LLM provider (default: minimal_pairs.provider -> api.provider)")
    ap.add_argument("--batch", dest="batch", action="store_true", help="use the Batch API")
    ap.add_argument("--no-batch", dest="batch", action="store_false", help="synchronous calls (default)")
    ap.set_defaults(batch=False)
    ap.add_argument("--dry-run", action="store_true", help="do not write phrases; only show the plan (number of replace / insert candidates)")
    ap.add_argument("--max-prompts", type=int, default=None, help="for testing: use only the first N heldout prompts")
    ap.add_argument("--no-extra", action="store_true", help="do not generate extra prompts for subject-attached attributes (for reduced runs)")
    ap.add_argument("--keys", default="configs/api_keys.json")
    ap.add_argument("--run-name", default=None)
    add_path_args(ap)
    args = ap.parse_args()
    apply_path_args(args)

    cfg = load_config(args.config)
    mpc = cfg.minimal_pairs
    attrs = select(args.attributes.split(",") if args.attributes else mpc.attributes)
    n_target = args.n_pairs if args.n_pairs is not None else mpc.n_pairs
    items = heldout_items(cfg)
    if args.max_prompts is not None:
        items = items[:args.max_prompts]
    out = pairs_dir(cfg)
    logger.info("heldout %d prompts, %d attributes, target %d pairs/attribute -> %s", len(items), len(attrs), n_target, out)

    from diffusion_ao.api.clients import create_client

    provider = args.provider or mpc.provider or cfg.api.provider
    client = create_client(provider, cfg.api.model_for(provider), keys_path=args.keys, cache_dir=cfg.api_cache_dir,
                           reasoning_effort=cfg.api.reasoning_effort, thinking_budget=cfg.api.gemini_thinking_budget,
                           use_batch=args.batch, batch_poll_seconds=cfg.api.batch_poll_seconds,
                           batch_parallel_jobs=cfg.api.batch_parallel_jobs,
                           batch_min_chunk_size=cfg.api.batch_min_chunk_size)
    mode = detect_mode(attrs)
    n_detected = run_detection(client, items, out, cfg.api.max_concurrency, mode)
    n_heldout = len(items)
    extra_added: dict[str, int] = {}
    if mode == "subject":
        if not args.no_extra:
            detections = {r["prompt_id"]: r for r in read_jsonl(out / "detect.jsonl")}
            extra_added = run_extra_prompts(client, attrs, detections, out, n_target, cfg.api.max_concurrency)
            logger.info("extra prompts added this run: %s", extra_added or "none")
        extra = load_extra_items(out)
        if extra:
            n_detected += run_detection(client, extra, out, cfg.api.max_concurrency, mode)
            items = items + extra
    detections = {r["prompt_id"]: r for r in read_jsonl(out / "detect.jsonl")}
    logger.info("detection: %d new (%d total)", n_detected, len(detections))

    if args.dry_run:
        existing = load_pairs(out / "pairs.jsonl")
        skip = {r["key"] for r in read_jsonl(out / "rejected.jsonl")}
        cands = plan(attrs, items, detections, existing, skip, n_target, mpc.max_uses_per_prompt, mpc.sample_seed)
        cnt = Counter((c.attribute, c.method) for c in cands)
        for a in attrs:
            logger.info("  %-18s replace %3d / insert %3d", a.id, cnt[(a.id, "replace")], cnt[(a.id, "insert")])
        return

    counter = HfTokenCounter(cfg.diffusion.model_id)
    stats = BuildStats(detected_new=n_detected)
    build_pairs(client, items, attrs, out, counter, n_target, mpc.max_uses_per_prompt, mpc.max_diff_words,
                mpc.sample_seed, mpc.max_rounds, cfg.api.max_concurrency, stats)

    pairs = load_pairs(out / "pairs.jsonl")
    rejected = read_jsonl(out / "rejected.jsonl")
    suffix = args.run_name or mpc.pairs_name
    run = ExperimentRun(
        name=f"minimal_pairs_{suffix}", config=cfg.to_dict(), results_root=cfg.results_root,
        description=(f"Build prompt pairs that differ only in one attribute from heldout ({n_heldout} prompts) and extra "
                     f"prompts ({len(items) - n_heldout}) ({len(attrs)} attributes, target {n_target} pairs/attribute). "
                     "The LLM only detects phrases and writes new ones; code assembles the sentences"))
    run.add_note("location", f"`{out}` (pairs.jsonl / detect.jsonl / rejected.jsonl; append-only)")
    run.add_note("LLM", f"{provider} / {cfg.api.model_for(provider)} (Batch API: {args.batch})")
    by_attr = Counter((p["attribute"], p["method"]) for p in pairs)
    rej_attr = Counter((r["candidate"]["attribute"], r["reason"]) for r in rejected)
    reasons = sorted({r["reason"] for r in rejected})
    mentioned = Counter(aid for d in detections.values() for aid in d["found"])
    subject_ok = sum(1 for d in detections.values() if d["subject"].get("phrase")
                     and d["subject"].get("category") != "other")
    extra_rows = read_jsonl(out / EXTRA_PROMPTS)
    extra_by_attr = Counter(r["attribute"] for r in extra_rows)

    def pool(a) -> int:
        """Subject-attached attributes: number of prompts whose subject kind matches."""
        return sum(1 for d in detections.values() if d["subject"].get("phrase")
                   and d["subject"].get("category") in a.subject_kinds)

    rows = []
    for a in attrs:
        n_pairs_a = sum(by_attr[(a.id, m)] for m in ("replace", "insert", "subject"))
        if a.subject_attached:
            r = {"attribute": a.id, "tier": a.tier, "group": a.group, "pairs (total)": n_pairs_a,
                 "prompts with matching subject kind": pool(a),
                 "extra prompts (total)": extra_by_attr[a.id], "extra prompts (this run)": extra_added.get(a.id, 0)}
        else:
            r = {"attribute": a.id, "tier": a.tier, "group": a.group, "pairs (total)": n_pairs_a,
                 "replace": by_attr[(a.id, "replace")], "insert": by_attr[(a.id, "insert")],
                 "prompts mentioning it": subject_ok if a.id in SUBJECT_ATTRS else mentioned[a.id]}
        for reason in reasons:
            r[f"rejected: {reason}"] = rej_attr[(a.id, reason)]
        rows.append(r)
    run.add_result_table("Pairs per attribute (all of pairs.jsonl) and rejections (all of rejected.jsonl)", rows)
    run.add_result_table("This run", [{
        "newly detected prompts": n_detected, "phrase-writing rounds": stats.rounds,
        "pairs added": sum(stats.accepted.values()), "pairs rejected": sum(stats.rejected.values()),
        "LLM failures": stats.failed_llm, **{f"LLM {k}": v for k, v in client.usage_summary().items()}}])
    run.add_result_table("Example pairs (rank 0 per attribute)", [
        {"attribute": p["attribute"], "method": p["method"], "values": f"{p['value_a']} -> {p['value_b']}",
         "text_a": p["text_a"], "text_b": p["text_b"]} for p in pairs if p["rank"] == 0])
    run.finalize(settings={"n_pairs": n_target, "attributes": [a.id for a in attrs], "detect_mode": mode,
                           "max_uses_per_prompt": mpc.max_uses_per_prompt, "max_diff_words": mpc.max_diff_words,
                           "sample_seed": mpc.sample_seed, "pairs": len(pairs)})
    if mode == "subject":
        kinds = Counter(d["subject"].get("category") for d in detections.values() if d["subject"].get("phrase"))
        run.add_result_table("Subject kinds (detected prompts, heldout and extra)",
                             [{"kind": k, "prompts": kinds[k]} for k in sorted(kinds, key=lambda k: -kinds[k])])
        run.add_note("extra prompts", f"`{out / EXTRA_PROMPTS}` ({len(extra_rows)} prompts, split extra; not used to train the AO)")
    short = [a.id for a in attrs if sum(by_attr[(a.id, m)] for m in ("replace", "insert", "subject")) < n_target]
    if short:
        logger.warning("attributes short of the target: %s", short)
    logger.info("done -> %s (%d pairs)", run.dir / "summary.md", len(pairs))



if __name__ == "__main__":
    main()
