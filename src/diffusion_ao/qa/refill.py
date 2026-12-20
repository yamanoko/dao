"""Retry loop that requests more QA for prompts below the target count (shared by T1 content QA / T2).

After filtering (e.g. dropping 2-3 choice questions with `filters.narrow_answer_reason()`), some prompts
stay below the target after one request. This selects **only the short prompts** and sends extra requests
until the target is reached (at most `max_rounds` rounds).

Retries do not add instructions like "write different questions from last time". Instead, **the requested
count grows each round**:

- Passing a question list tends to make the generator focus on "what to avoid" and write lower-quality
  questions; prompts with few candidate attributes cannot avoid them anyway.
- Asking for more questions naturally gives more variety. The request body also changes, so the API cache
  key (`ChatClient._cache_key`) changes and the same response is not returned again.

Duplicates are dropped mechanically by normalized question text. Prompts whose API call failed (response
None) are not retried (it would only repeat the failure at a cost; rerunning the script resends them as
cache misses).

With `screen`, candidate rows are filtered after deduplication and before counting (the Blind filter for
the specific QA method, `qa/blind_filter.py`). Rejected rows are re-requested as shortfall in the same loop.
"""
from __future__ import annotations

import logging
import re
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


@dataclass
class RefillResult:
    """New QA rows and a breakdown of prompts that were not filled.

    api_failed (no response) and short (responses but below target) are returned separately.
    Callers treat only the former as "whole batch failed" when deciding on a non-zero exit.
    """

    rows: list[dict] = field(default_factory=list)
    api_failed: set[str] = field(default_factory=set)
    short: list[str] = field(default_factory=list)
    rejected: list[dict] = field(default_factory=list)  # rows rejected by screen
    n_unverified: int = 0  # rows with no screen verdict (re-judged on the next run)

_NORM_RE = re.compile(r"[^a-z0-9]+")


def normalize_question(question: str) -> str:
    """Normalization for duplicate detection (lowercase + collapse symbols and whitespace)."""
    return _NORM_RE.sub(" ", (question or "").lower()).strip()


def _qa_index(qa_id: str) -> int | None:
    """Extract the trailing sequence number of a QA id ("p000123-t2-sp-03" -> 3; None if it has none)."""
    tail = str(qa_id).rsplit("-", 1)[-1]
    return int(tail) if tail.isdigit() else None


def refill_qa(
    prompt_recs: Sequence[dict],
    *,
    target: int,
    build_requests: Callable[[Sequence[dict], int], list[dict]],
    generate: Callable[[list[dict]], list],
    parse: Callable[[Sequence[dict], list], list[dict]],
    existing_rows: Iterable[dict] = (),
    max_rounds: int = 2,
    extra_per_round: int = 2,
    label: str = "QA",
    id_suffix: str | None = None,
    screen: Callable[[list[dict]], list[bool | None]] | None = None,
) -> RefillResult:
    """Generate more QA until each prompt has `target` rows, and return **only the new rows**.

    Plug in build_requests(records, n_requested) -> requests / generate(requests) -> responses /
    parse(records, responses) -> QA rows.
    `existing_rows` are existing QA of the same kind (used for counts, deduplication and id numbering).
    Returned rows get fresh `id`s that do not collide with existing rows or across rounds.

    `id_suffix` is the id namespace (`{pid}-{task}-{id_suffix}-{NN}`). **`existing_rows` are passed per
    method, so without it template and specific QA ids would collide** (both number from 0).

    `screen(candidates) -> [True=keep / False=reject / None=judge failed]`. A rejected question is not
    accepted again in the same run. None is not accepted and is re-judged on the next run.
    """
    counts: Counter[str] = Counter()
    seen: defaultdict[str, set[str]] = defaultdict(set)
    next_idx: defaultdict[str, int] = defaultdict(int)
    for row in existing_rows:
        pid = row.get("prompt_id")
        if pid is None:
            continue
        counts[pid] += 1
        seen[pid].add(normalize_question(row.get("question", "")))
        idx = _qa_index(row.get("id", ""))
        if idx is not None:
            next_idx[pid] = max(next_idx[pid], idx + 1)

    blocked: set[str] = set()  # prompts with no API response (not retried)
    new_rows: list[dict] = []
    rejected: list[dict] = []
    n_unverified = 0
    for rnd in range(max(1, max_rounds)):
        todo = [r for r in prompt_recs
                if counts[r["id"]] < target and r["id"] not in blocked]
        if not todo:
            break
        n_ask = target + extra_per_round * rnd
        if rnd:
            logger.info("%s: %d/%d prompts below the target of %d; retrying (requesting %d, round %d)",
                        label, len(todo), len(prompt_recs), target, n_ask, rnd + 1)
        responses = generate(build_requests(todo, n_ask))
        blocked |= {rec["id"] for rec, resp in zip(todo, responses) if resp is None}
        candidates: list[dict] = []
        round_keys: set[tuple[str, str]] = set()
        for row in parse(todo, responses):
            pid = row["prompt_id"]
            if counts[pid] >= target:
                continue
            key = normalize_question(row["question"])
            # skip rows that merely repeat an existing question
            if key in seen[pid] or (pid, key) in round_keys:
                continue
            round_keys.add((pid, key))
            candidates.append(row)
        verdicts = screen(candidates) if screen is not None and candidates else None
        for i, row in enumerate(candidates):
            pid = row["prompt_id"]
            key = normalize_question(row["question"])
            if verdicts is not None:
                if verdicts[i] is None:
                    n_unverified += 1
                    continue
                if not verdicts[i]:
                    seen[pid].add(key)
                    rejected.append(row)
                    continue
            if counts[pid] >= target:
                continue
            seen[pid].add(key)
            tag = f"{row['task']}-{id_suffix}" if id_suffix else row["task"]
            row["id"] = f"{pid}-{tag}-{next_idx[pid]:02d}"
            next_idx[pid] += 1
            counts[pid] += 1
            new_rows.append(row)

    short = [r["id"] for r in prompt_recs
             if counts[r["id"]] < target and r["id"] not in blocked]
    if short:
        logger.warning("%s: %d prompts did not reach the target of %d (%d rounds; they will be retried "
                       "on the next run; e.g. %s)",
                       label, len(short), target, max(1, max_rounds), ", ".join(short[:5]))
    if blocked:
        logger.warning("%s: no API response for %d prompts (a rerun resends only the cache misses)", label, len(blocked))
    if n_unverified:
        logger.warning("%s: %d rows got no screen verdict and were not accepted (re-judged on the next run)",
                       label, n_unverified)
    return RefillResult(rows=new_rows, api_failed=blocked, short=short,
                        rejected=rejected, n_unverified=n_unverified)
