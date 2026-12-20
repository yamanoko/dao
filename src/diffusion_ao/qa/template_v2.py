"""Template QA v2 driver (called from stage 30: extract -> synthesize -> verify -> finalize rows).

Unlike v1 (`template_qa.py` + refill loop), there are no retry rounds: questions are synthesized
programmatically, so asking again would not give a different answer. Prompts without enough facts to
satisfy the preconditions are allowed to stay below target (on the next run, changed balancer statistics
pick other candidates and fill them naturally; extraction hits the API cache, so there is no extra cost).

Append-only policy: existing rows are not modified and questions with the same (q_id, slots) are not
regenerated. ids use the same namespace as v1 templates (`{pid}-{task}-tpl-{NN}`) and continue from the
existing maximum.
"""
from __future__ import annotations

import logging
import time
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path

from .extract_v2 import (
    N_EXTRACT_PASSES,
    build_t1_extract_requests,
    build_t2_extract_requests,
    build_t2_semantic_requests,
    build_verify_request,
    merge_scene_facts,
    merge_semantic_facts,
    parse_prompt_facts,
    parse_scene_facts,
    parse_semantic_facts,
    parse_verify_response,
)
from .refill import _qa_index
from .synth_v2 import (
    BalanceStats,
    VocabPool,
    candidate_to_row,
    log_answer_report,
    row_pair_key,
    t1_candidates,
    t2_candidates,
)
from .template_qa import TEMPLATE_KIND

logger = logging.getLogger(__name__)

# Prompts per generate_many call. Holding request/response objects for all targets reaches GBs at 100k
# prompts and OOMs on low-RAM machines, so each chunk is built -> sent -> parsed into facts -> discarded
# to keep memory constant
_API_CHUNK_PROMPTS = 5000


def _extract_facts(
    task: str,
    todo: list[dict],
    images: Mapping[str, str | Path],
    client,
    cfg,
    vocab: VocabPool,
    label: str,
) -> tuple[dict[str, object], set[str]]:
    """Stage A: extract facts for the target prompts. Returns (facts, set of prompt_ids with no API response).

    T2: 2 passes + agreement merge (all objects before agreement go into the vocabulary pool; negatives are
    protected by verification/matching, so a wider vocabulary is better). For prompts whose scene facts
    agreed, T2 also runs 2-pass semantic extraction (actions, relations, location), giving
    facts[pid] = (MergedScene, MergedSemantics | None). T1: 1 pass + span matching.
    """
    facts: dict[str, object] = {}
    api_failed: set[str] = set()
    n_chunks = (len(todo) + _API_CHUNK_PROMPTS - 1) // _API_CHUNK_PROMPTS
    for ci in range(n_chunks):
        part = todo[ci * _API_CHUNK_PROMPTS:(ci + 1) * _API_CHUNK_PROMPTS]
        suffix = f" {ci + 1}/{n_chunks}" if n_chunks > 1 else ""
        desc = f"{label} extract{suffix}"
        if task == "t2":
            reqs = []
            for pass_no in range(1, N_EXTRACT_PASSES + 1):
                reqs += build_t2_extract_requests(part, images, pass_no)
            resps = client.generate_many(reqs, max_concurrency=cfg.api.max_concurrency,
                                         desc=desc)
            n = len(part)
            merged_part: dict[str, object] = {}
            for i, rec in enumerate(part):
                per_pass = [parse_scene_facts(resps[i + k * n])
                            for k in range(N_EXTRACT_PASSES)]
                if all(resps[i + k * n] is None for k in range(N_EXTRACT_PASSES)):
                    api_failed.add(rec["id"])
                for f in per_pass:
                    if f is not None:
                        vocab.add_from_objects(f["objects"])
                merged_part[rec["id"]] = merge_scene_facts(*per_pass)
            # semantic extraction only for prompts whose scene facts agreed (others are not synthesized)
            sem_todo = [rec for rec in part if merged_part[rec["id"]] is not None]
            sems: dict[str, object] = {}
            if sem_todo:
                sreqs = []
                for pass_no in range(1, N_EXTRACT_PASSES + 1):
                    sreqs += build_t2_semantic_requests(sem_todo, images, pass_no)
                sresps = client.generate_many(
                    sreqs, max_concurrency=cfg.api.max_concurrency,
                    desc=f"{label} semantics{suffix}")
                sn = len(sem_todo)
                for i, rec in enumerate(sem_todo):
                    sems[rec["id"]] = merge_semantic_facts(
                        *(parse_semantic_facts(sresps[i + k * sn])
                          for k in range(N_EXTRACT_PASSES)))
            for rec in part:
                m = merged_part[rec["id"]]
                facts[rec["id"]] = None if m is None else (m, sems.get(rec["id"]))
        else:
            resps = client.generate_many(build_t1_extract_requests(part),
                                         max_concurrency=cfg.api.max_concurrency,
                                         desc=desc)
            for rec, resp in zip(part, resps):
                if resp is None:
                    api_failed.add(rec["id"])
                f = parse_prompt_facts(rec, resp)
                if f is not None:
                    vocab.add_from_objects(f.objects)
                facts[rec["id"]] = f
    return facts, api_failed


def run_template_v2_pass(
    *,
    task: str,
    groups: Sequence[tuple[str, int, list[dict]]],
    images: Mapping[str, str | Path],
    existing_rows: Sequence[Mapping],
    client,
    cfg,
    provider: str,
) -> tuple[list[dict], int, int]:
    """Generate v2 template QA for one task.

    groups is a list of (log suffix, target count, prompts) (more than one only when targets differ per
    split; the caller (30) groups the same way as for v1).
    Returns: (new QA rows, number of target prompts, number of prompts with no API response)
    """
    label = f"{task.upper()} template(v2)"
    tpl_rows = [r for r in existing_rows if r.get("kind") == TEMPLATE_KIND]
    have = Counter(r.get("prompt_id") for r in tpl_rows)

    todo_groups = [(suffix, target, [r for r in recs if have[r["id"]] < target])
                   for suffix, target, recs in groups if target > 0]
    all_todo = [r for _, _, recs in todo_groups for r in recs]
    if not all_todo:
        logger.info("%s: target already met (nothing generated)", label)
        return [], 0, 0

    logger.info("%s: %d prompts below target (existing QA is not regenerated)",
                label, len(all_todo))
    vocab = VocabPool()
    vocab.add_from_rows(tpl_rows)
    facts, api_failed = _extract_facts(task, all_todo, images, client, cfg, vocab, label)

    no_facts = [pid for pid, f in facts.items() if f is None and pid not in api_failed]
    if no_facts:
        logger.info("%s: %d prompts skipped because extraction did not agree (e.g. %s)",
                    label, len(no_facts), ", ".join(no_facts[:5]))

    # existing pairs, for deduplication against existing rows and the per-prompt same-q_id cap
    pairs_by_prompt: dict[str, set] = defaultdict(set)
    for r in tpl_rows:
        pairs_by_prompt[r.get("prompt_id")].add(row_pair_key(r))

    stats = BalanceStats(tpl_rows)
    picked_by_prompt: dict[str, list] = {}
    logger.info("%s: starting candidate synthesis (%d prompts, no API)", label, len(all_todo))
    t0 = time.monotonic()
    n_done = 0
    for suffix, target, recs in todo_groups:
        for rec in sorted(recs, key=lambda r: r["id"]):
            n_done += 1
            if n_done % 20000 == 0:
                logger.info("%s: synthesized %d/%d (%.0f s elapsed)",
                            label, n_done, len(all_todo), time.monotonic() - t0)
            pid = rec["id"]
            f = facts.get(pid)
            if f is None:
                continue
            if task == "t2":
                merged, sem = f
                cands = t2_candidates(pid, merged, vocab, stats, semantics=sem)
            else:
                cands = t1_candidates(pid, rec.get("text", ""), f, vocab, stats)
            picked = stats.pick(pid, cands, target - have[pid],
                                existing_pairs=pairs_by_prompt[pid])
            if picked:
                picked_by_prompt[pid] = picked
    logger.info("%s: candidate synthesis done (%.0f s)", label, time.monotonic() - t0)

    # Stage C: verification. One batched request per image confirms that negatives (absent objects,
    # absent categories, false relations) and MC distractors (actions) do not occur.
    # A candidate is kept only if all its labels are confirmed absent
    to_verify = {pid: [c for c in picked if c.verify_labels]
                 for pid, picked in picked_by_prompt.items()}
    to_verify = {pid: cs for pid, cs in to_verify.items() if cs}
    if to_verify:
        pids = sorted(to_verify)
        n_chunks = (len(pids) + _API_CHUNK_PROMPTS - 1) // _API_CHUNK_PROMPTS
        n_dropped = 0
        for ci in range(n_chunks):
            part = pids[ci * _API_CHUNK_PROMPTS:(ci + 1) * _API_CHUNK_PROMPTS]
            reqs = [build_verify_request(
                        images[pid],
                        [lbl for c in to_verify[pid] for lbl in c.verify_labels])
                    for pid in part]
            desc = f"{label} verify" + (f" {ci + 1}/{n_chunks}" if n_chunks > 1 else "")
            resps = client.generate_many(reqs, max_concurrency=cfg.api.max_concurrency,
                                         desc=desc)
            for pid, resp in zip(part, resps):
                cands = to_verify[pid]
                n_labels = sum(len(c.verify_labels) for c in cands)
                confirmed = iter(parse_verify_response(resp, n_labels))
                for c in cands:
                    if not all([next(confirmed) for _ in c.verify_labels]):
                        stats.remove(c)
                        picked_by_prompt[pid].remove(c)
                        n_dropped += 1
        if n_dropped:
            logger.info("%s: %d dropped by verification (a negative/distractor occurred in the image"
                        " or could not be confirmed)", label, n_dropped)

    # finalize rows (ids in the v1 template namespace, continuing from the existing maximum)
    next_idx: dict[str, int] = defaultdict(int)
    for r in tpl_rows:
        idx = _qa_index(r.get("id", ""))
        if idx is not None:
            pid = r.get("prompt_id")
            next_idx[pid] = max(next_idx[pid], idx + 1)
    rows: list[dict] = []
    for pid in sorted(picked_by_prompt):
        for c in picked_by_prompt[pid]:
            row = candidate_to_row(pid, task, c, provider=provider)
            row["id"] = f"{pid}-{task}-tpl-{next_idx[pid]:02d}"
            next_idx[pid] += 1
            rows.append(row)

    short = [r["id"] for _, target, recs in todo_groups for r in recs
             if have[r["id"]] + len(picked_by_prompt.get(r["id"], [])) < target
             and r["id"] not in api_failed]
    if short:
        logger.info("%s: %d prompts below target (not enough facts satisfying preconditions; "
                    "the next run tries other candidates; e.g. %s)",
                    label, len(short), ", ".join(short[:5]))
    if api_failed:
        logger.warning("%s: no API response for %d prompts (a rerun resends only the cache misses)", label, len(api_failed))
    logger.info("%s: +%d rows", label, len(rows))
    log_answer_report(list(tpl_rows) + rows)
    return rows, len(all_todo), len(api_failed)
