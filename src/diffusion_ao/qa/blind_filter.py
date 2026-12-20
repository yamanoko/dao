"""Blind filter: drop specific QA that can be guessed from the question text alone.

The LLM answers only the question text of each generated QA (no image, no prompt) and reports an answer
and a confidence. Only QA where **confidence >= `min_confidence` and the answer matches the gold** are dropped.

A match alone is not enough to drop: that would also remove valid QA whose majority answer (e.g. "brown"
hair) was merely guessed, and create the reverse bias "the majority answer is never correct" in the
training data. QA that are truly guessable (the question contains or implies the answer, or the answer is
nearly universal) are expected to get high confidence.

LLMs tend to answer "cannot be determined" to questions about things they cannot see, which says nothing
about guessability, so the prompt forces one concrete answer.

Used via `refill_qa(screen=...)` (rejected rows are re-requested as shortfall).
"""
from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Callable

from diffusion_ao.eval.scoring import build_judge_requests, parse_judge_responses

logger = logging.getLogger(__name__)

CONFIDENCE_LEVELS = ("low", "medium", "high")

BLIND_SCHEMA = {
    "type": "object",
    "properties": {
        "answer": {"type": "string"},
        "confidence": {"type": "string", "enum": list(CONFIDENCE_LEVELS)},
    },
    "required": ["answer", "confidence"],
}

_CONTEXT = {
    "t1": "a text prompt that was used to generate an image with a text-to-image model",
    "t2": "an AI-generated image",
}

_SYSTEM = """You answer a question about {context} that you CANNOT see.
You MUST still give one concrete answer: your single most likely guess based only on the
question and common sense (e.g. a specific color, number, object or name). Never answer that it
cannot be determined, and never refuse. Then rate how confident you are that the guess is correct:
- high: almost certainly correct no matter which specific {item} the question is about
  (the question itself contains or implies the answer, or the answer is nearly universal).
- medium: a typical answer that is fairly likely, but many {item}s would differ.
- low: a guess among many plausible answers.
Answer as briefly as possible."""

_ITEM = {"t1": "prompt", "t2": "image"}


def build_blind_requests(rows: list[dict]) -> list[dict]:
    """rows (QA rows with task / question) -> requests that pass only the question text."""
    reqs = []
    for r in rows:
        task = r["task"]
        system = _SYSTEM.format(context=_CONTEXT[task], item=_ITEM[task])
        reqs.append({
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": f"Question: {r['question']}"}],
            "schema": BLIND_SCHEMA,
        })
    return reqs


def _confidence_rank(level: object) -> int:
    return CONFIDENCE_LEVELS.index(level) if level in CONFIDENCE_LEVELS else -1


def make_blind_screen(
    generate: Callable[[list[dict], str], list],
    *,
    min_confidence: str = "high",
    label: str = "blind",
) -> Callable[[list[dict]], list[bool | None]]:
    """Build a screen for refill_qa. generate(requests, desc) -> responses.

    The returned screen writes `blind_answer` / `blind_confidence` / `blind_correct` into each row and
    returns True (keep) / False (guessable -> reject) / None (no response).
    """
    if min_confidence not in CONFIDENCE_LEVELS:
        raise ValueError(f"min_confidence must be one of {CONFIDENCE_LEVELS}: {min_confidence!r}")
    threshold = _confidence_rank(min_confidence)

    def screen(rows: list[dict]) -> list[bool | None]:
        verdicts: list[bool | None] = [None] * len(rows)
        blind = generate(build_blind_requests(rows), f"{label} blind")
        to_judge: list[int] = []
        for i, (row, resp) in enumerate(zip(rows, blind)):
            if resp is None or not isinstance(resp.parsed, dict):
                continue
            row["blind_answer"] = str(resp.parsed.get("answer", ""))
            row["blind_confidence"] = resp.parsed.get("confidence")
            row["blind_correct"] = None
            if _confidence_rank(row["blind_confidence"]) >= threshold:
                to_judge.append(i)
            else:
                verdicts[i] = True  # guess not confident -> keep without judging
        if to_judge:
            judged = parse_judge_responses(generate(build_judge_requests([
                {"question": rows[i]["question"], "gold": rows[i]["answer_free"],
                 "pred": rows[i]["blind_answer"]} for i in to_judge]), f"{label} blind-judge"))
            for i, correct in zip(to_judge, judged):
                if correct is None:
                    continue
                rows[i]["blind_correct"] = correct
                verdicts[i] = not correct
        n_conf = Counter(r.get("blind_confidence") for r in rows if "blind_confidence" in r)
        logger.info("%s Blind filter: candidates %d -> kept %d / rejected %d / judge failed %d (confidence %s)",
                    label, len(rows), sum(v is True for v in verdicts),
                    sum(v is False for v in verdicts), sum(v is None for v in verdicts),
                    dict(n_conf))
        return verdicts

    return screen
