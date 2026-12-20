"""Template-method QA generation (T1 = LLM / T2 = VLM).

q_ids are sampled uniformly from fixed abstract questions (`templates.CANONICAL`) and the LLM/VLM generates
**only the answers**. The question text is not specific to the prompt/image, so the decoder cannot memorize
"this question -> this answer" and ignore the activation.

T1 passes only the prompt text, T2 **only the image** (showing the prompt in T2 risks the VLM copying the
answer from the text instead of the image; this differs from the specific QA method `t2_vlm_qa.py`, which
needs the prompt to pick unspecified attributes).
"""
from __future__ import annotations

import hashlib

import logging
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path

from .templates import DIRECT_ANSWERS, assign_q_ids, canonical, q_ids

logger = logging.getLogger(__name__)

TEMPLATE_KIND = "template"

_SYSTEM = {
    "t1": """You answer fixed questions about a text-to-image prompt.
Answer every question from the prompt text alone.

Rules:
- Each answer must be concrete and specific to this prompt. Never answer with a generic
  placeholder such as "not stated", "unspecified", "unknown", "n/a" or "none".
- If a question truly cannot be answered from this prompt, omit that question from your
  output instead of writing a placeholder answer.
- Keep answers short: a few words, or one sentence for questions that ask for a summary.
- Answer each question independently; do not refer to the other questions.
- Return one entry per question you answer, tagged with its q_id.""",
    "t2": """You answer fixed questions about an image.
Answer every question from what is visible in the image alone.

Rules:
- Each answer must be concrete and specific to this image. Never answer with a generic
  placeholder such as "not visible", "unclear", "unknown", "n/a" or "none".
- If a question truly cannot be answered from this image, omit that question from your
  output instead of writing a placeholder answer.
- Keep answers short: a few words, or one sentence for questions that ask for a description.
- Answer each question independently; do not refer to the other questions.
- Return one entry per question you answer, tagged with its q_id.""",
}

# v3 (`qa.template_version: 3`): answer length "as long as needed", as in specific QA.
# The v1 instructions are left unchanged so v1 data stays reproducible
_LENGTH_V1 = {
    "t1": "- Keep answers short: a few words, or one sentence for questions that ask for a summary.\n",
    "t2": "- Keep answers short: a few words, or one sentence for questions that ask for a description.\n",
}
_LENGTH_V3 = ("- Make each answer as long as needed to answer the question precisely, without "
              "unnecessary words.\n  Follow any length the question itself specifies. Do not restate "
              "the question; start directly\n  with the answer (e.g. \"outdoors\", not \"The scene is "
              "outdoors\").\n")
_SYSTEM_V3 = {t: _SYSTEM[t].replace(_LENGTH_V1[t], _LENGTH_V3) for t in _SYSTEM}
assert all(_SYSTEM_V3[t] != _SYSTEM[t] for t in _SYSTEM), "failed to substitute the v3 length instruction"


def system_prompt(task: str, version: int = 1) -> str:
    return (_SYSTEM_V3 if version == 3 else _SYSTEM)[task]


_USER_HEAD = {
    "t1": 'Text-to-image prompt:\n"{text}"\n\nAnswer these questions about the prompt:',
    "t2": "Answer these questions about the attached image:",
}

# Contentless boilerplate answers. Forbidden in generation too, but some leak, so drop them when parsing
# (with many such answers, returning the boilerplate would score without reading the activation)
_CONTENTLESS = frozenset({
    "not stated", "not specified", "unspecified", "not mentioned", "not given",
    "not visible", "not shown", "not applicable", "n/a", "na", "none", "nothing",
    "unknown", "unclear", "cannot tell", "can't tell", "cannot be determined",
    "no answer", "undetermined", "indeterminate",
})


def _schema(assigned: Sequence[str]) -> dict:
    """Per-request schema whose q_id enum is restricted to the assigned ids."""
    return {
        "type": "object",
        "properties": {
            "answers": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "q_id": {"type": "string", "enum": list(assigned)},
                        "answer_free": {"type": "string"},
                    },
                    "required": ["q_id", "answer_free"],
                },
            }
        },
        "required": ["answers"],
    }


def assignments_for(
    task: str,
    prompt_recs: Sequence[Mapping],
    n_qa: int,
    existing_q_ids: Mapping[str, set[str]] | None = None,
    version: int = 1,
) -> list[list[str]]:
    """q_ids assigned to each prompt, excluding those already generated."""
    existing_q_ids = existing_q_ids or {}
    return [
        assign_q_ids(rec["id"], task, n_qa, exclude=existing_q_ids.get(rec["id"], ()),
                     version=version)
        for rec in prompt_recs
    ]


def template_selected(prompt_id: str, task: str, rate: float) -> bool:
    """Whether this prompt gets template QA (`qa.{task}_template_rate`; deterministic via a hash of the ID)."""
    if rate >= 1.0:
        return True
    if rate <= 0.0:
        return False
    h = int(hashlib.sha1(f"template:{task}:{prompt_id}".encode()).hexdigest()[:8], 16)
    return h / 2**32 < rate


def build_template_requests(
    task: str,
    prompt_recs: Sequence[Mapping],
    n_qa: int,
    *,
    existing_q_ids: Mapping[str, set[str]] | None = None,
    image_paths: Mapping[str, str | Path] | None = None,
    allowed_q_ids: Sequence[str] | None = None,
    version: int = 1,
) -> list[dict]:
    """One request per prompt, listing only the assigned q_ids for the model to answer.

    With allowed_q_ids, only those questions are assigned (`qa.{task}_template_q_ids`).
    version is `qa.template_version` (1 = v1 / 3 = v1 + extra questions, answers as long as needed).
    """
    all_ids = q_ids(task, version)
    if allowed_q_ids is not None:
        unknown = set(allowed_q_ids) - set(all_ids)
        if unknown:
            raise ValueError(f"q_ids not in {task} (template v{version}): {sorted(unknown)}")
        # treat disallowed questions as "already generated" to exclude them (assignment order is unchanged)
        blocked = set(all_ids) - set(allowed_q_ids)
        existing_q_ids = {rec["id"]: set((existing_q_ids or {}).get(rec["id"], set())) | blocked
                          for rec in prompt_recs}
    fallback = list(allowed_q_ids or all_ids)[:1]
    requests = []
    for rec, assigned in zip(prompt_recs,
                             assignments_for(task, prompt_recs, n_qa, existing_q_ids, version)):
        if not assigned:  # all q_ids already generated (cannot add more)
            assigned = fallback
        listing = "\n".join(f"{i + 1}. [{q}] {canonical(task, q)}"
                            for i, q in enumerate(assigned))
        head = _USER_HEAD[task].format(text=rec.get("text", ""))
        req = {
            "messages": [{"role": "system", "content": system_prompt(task, version)},
                         {"role": "user", "content": f"{head}\n{listing}"}],
            "schema": _schema(assigned),
        }
        if task == "t2":
            if image_paths is None or rec["id"] not in image_paths:
                raise ValueError(f"T2 template QA requires an image: prompt_id={rec['id']}")
            req["images"] = [str(image_paths[rec["id"]])]
        requests.append(req)
    return requests


def _is_contentless(answer: str) -> bool:
    normalized = " ".join(str(answer or "").lower().split()).strip(" .!?\"'")
    return not normalized or normalized in _CONTENTLESS


def parse_template_responses(
    task: str, prompt_recs: Sequence[Mapping], responses: Sequence, version: int = 1
) -> list[dict]:
    """Convert responses to QA rows (ids are assigned by the caller, refill_qa).

    For `DIRECT_ANSWERS` questions (v3 verbatim_prompt), the model answer is replaced by the gold derived
    from the prompt record (so copying mistakes are not trained on).
    """
    valid = set(q_ids(task, version))
    direct = DIRECT_ANSWERS.get(task, {})
    out: list[dict] = []
    dropped = 0
    for rec, resp in zip(prompt_recs, responses):
        if resp is None or not isinstance(resp.parsed, dict):
            logger.warning("%s template QA generation failed: %s", task.upper(), rec["id"])
            continue
        seen: set[str] = set()
        for ans in resp.parsed.get("answers", []):
            q_id = ans.get("q_id")
            if q_id not in valid or q_id in seen:  # outside the enum, or duplicate within the prompt
                dropped += 1
                continue
            if q_id in direct:
                ans = {**ans, "answer_free": direct[q_id](rec)}
            if _is_contentless(ans.get("answer_free")):
                logger.debug("%s template QA dropped (contentless): %s/%s = %r",
                             task.upper(), rec["id"], q_id, ans.get("answer_free"))
                dropped += 1
                continue
            seen.add(q_id)
            out.append({
                "prompt_id": rec["id"],
                "task": task,
                "kind": TEMPLATE_KIND,
                "q_id": q_id,
                "question": canonical(task, q_id),
                "answer_free": str(ans["answer_free"]).strip(),
                "attribute": None,
            })
    if dropped:
        logger.info("%s template QA: dropped %d invalid or contentless answers", task.upper(), dropped)
    return out


def q_id_report(rows: Sequence[Mapping]) -> list[dict]:
    """Per-q_id count, answer unique ratio, and share of the most frequent answer.

    Measures whether counts are roughly even across q_ids (a rare question lets its answer be memorized)
    and whether answers are spread out (a question dominated by one answer can be guessed), to decide
    which questions to drop from the templates.
    """
    by_q: dict[tuple[str, str], list[str]] = {}
    for r in rows:
        if r.get("kind") != TEMPLATE_KIND or not r.get("q_id"):
            continue
        key = (r.get("task"), r["q_id"])
        by_q.setdefault(key, []).append(
            " ".join(str(r.get("answer_free", "")).lower().split()))
    report = []
    for (task, q_id), answers in sorted(by_q.items()):
        counts = Counter(answers)
        top, top_n = counts.most_common(1)[0]
        report.append({
            "task": task,
            "q_id": q_id,
            "n": len(answers),
            "unique_ratio": round(len(counts) / len(answers), 3),
            "top_answer": top[:40],
            "top_share": round(top_n / len(answers), 3),
        })
    return report


def log_q_id_report(rows: Sequence[Mapping]) -> None:
    report = q_id_report(rows)
    if not report:
        return
    for task in sorted({r["task"] for r in report}):
        sub = [r for r in report if r["task"] == task]
        counts = [r["n"] for r in sub]
        logger.info("%s template QA per-q_id report (count min %d / max %d / ratio %.2f)",
                    task.upper(), min(counts), max(counts),
                    max(counts) / max(1, min(counts)))
        for r in sub:
            logger.info("  %-20s n=%-6d unique=%.3f top=%.3f %r",
                        r["q_id"], r["n"], r["unique_ratio"], r["top_share"], r["top_answer"])
