"""Abstract question templates (q_id) and paraphrase resolution.

Template-method QA asks fixed questions (q_id) that have a unique, substantive answer for any prompt/image,
and the LLM/VLM generates only the answers. The question text is not specific, so the decoder cannot guess
the answer from the question; reading the activation is the only way to be correct.

- **`CANONICAL` in code is the single source of truth for canonical phrasings.** The q_id list and canonical
  text are available without the API or JSON (QA generation in 30 needs only this).
- **Paraphrases live in `question_templates.json` (tracked in git, no API needed).** Training picks one at
  random as input. They are not baked into the dataset, so swapping paraphrases needs no QA regeneration
  (no API cost).

q_ids are assigned by sampling without replacement from a uniform distribution (`assign_q_ids`), so every
question is answered for roughly the same number of prompts and no question's answers can be memorized.
"""
from __future__ import annotations

import json
import random
import zlib
from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

N_PARAPHRASES = 50
TEMPLATES_PATH = Path(__file__).with_name("question_templates.json")

# Canonical phrasings. Selection criteria:
#   (a) a unique, substantive answer exists for any prompt/image
#   (b) no questions likely to produce "not stated / not visible / unclear" often
#   (c) the answer is specific to the prompt/image (not determined without reading the activation)
#   (d) answers are not too skewed across the dataset
# T1 leans toward restating/decomposing the prompt as a consequence of (b) (things the prompt does not
# mention have no answer in principle).
CANONICAL: dict[str, dict[str, str]] = {
    "t1": {
        "overall_scene": "Summarize in one sentence what image the prompt asks for.",
        "short_title": "Give a short title (3-6 words) for the image the prompt asks for.",
        "main_subject": "What is the main subject the prompt asks for?",
        # T2 has a q_id with the same name, so the T1 text says "the subject the prompt asks for"
        # (the decoder only sees the activation, so identical text could not tell which is asked)
        "subject_category": (
            "What kind of thing does the prompt ask for as the main subject: a person, animal, "
            "plant, food, object, vehicle, building, landscape, or something abstract?"
        ),
        "elements_listed": "List the things the prompt asks to appear in the image.",
        "distinctive_words": "Which words in the prompt are the most visually distinctive?",
    },
    "t2": {
        "image_overview": "Describe in one sentence what the image shows.",
        "main_subject": "What is the main subject of the image?",
        "subject_category": (
            "What kind of thing is the main subject: a person, animal, plant, food, object, "
            "vehicle, building, landscape, or something abstract?"
        ),
        "subject_action": "What is the main subject doing, or how is it positioned?",
        "subject_color": "What are the main colors of the main subject (or its clothing)?",
        "num_people": "How many people are visible in the image?",
        "background": "What is visible in the background?",
        "indoor_outdoor": "Is the scene indoors or outdoors?",
        "dominant_colors": "Which colors dominate the image overall?",
        "lighting": "How is the scene lit (natural or artificial, bright or dim, direction)?",
        "materials_textures": "What materials or textures are most visible?",
        "viewpoint": "From what distance and angle is the subject shown?",
        "subject_placement": "Where in the frame is the main subject?",
        "render_style": (
            "Does the image look like a photograph, painting, illustration, 3D render, "
            "or something else?"
        ),
    },
}

TASKS = tuple(CANONICAL)

# v3 = all v1 questions + the extra questions below (`qa.template_version: 3`).
# v1's `CANONICAL` / `question_templates.json` are left untouched so v1 stays usable; only the extra
# canonical phrasings and paraphrases (`question_templates_v3.json`) are kept separately. v3 also makes
# answers "as long as needed" (the v3 instruction in template_qa.py).
CANONICAL_V3_EXTRA: dict[str, dict[str, str]] = {
    "t1": {
        # the answer is the prompt text itself (replaced by the prompt at parse time to avoid LLM copy errors)
        "verbatim_prompt": "Repeat the prompt word for word.",
        "most_detailed_part": "Which part of the image does the prompt describe in the most detail?",
    },
    "t2": {
        "three_words": "Describe the image in exactly three words.",
        "detailed_description": "Describe the image in detail in three to four sentences.",
    },
}
TEMPLATES_V3_PATH = Path(__file__).with_name("question_templates_v3.json")
TEMPLATE_VERSIONS = (1, 3)   # versions handled by this module (2 is templates_v2.py)

# questions whose answer comes from the prompt record instead of the API (q_id -> record -> answer)
DIRECT_ANSWERS = {"t1": {"verbatim_prompt": lambda rec: str(rec.get("text", "")).strip()}}


@dataclass(frozen=True)
class QuestionTemplate:
    q_id: str
    canonical: str
    paraphrases: tuple[str, ...]


def q_ids(task: str, version: int = 1) -> tuple[str, ...]:
    """q_ids of the task (definition order). Usable without reading JSON. version 3 is v1 + extras."""
    try:
        base = tuple(CANONICAL[task])
    except KeyError:
        raise KeyError(f"unknown task: {task!r} (one of {TASKS})") from None
    return base + tuple(CANONICAL_V3_EXTRA[task]) if version == 3 else base


def canonical(task: str, q_id: str) -> str:
    """Canonical phrasing, stored in the QA row's `question` (so evaluation logs are readable)."""
    try:
        return CANONICAL[task][q_id]
    except KeyError:
        pass
    try:
        return CANONICAL_V3_EXTRA[task][q_id]
    except KeyError:
        raise KeyError(f"unknown q_id: task={task!r} q_id={q_id!r}") from None


@lru_cache(maxsize=None)
def load_templates(path: str | Path | None = None) -> dict[str, dict[str, QuestionTemplate]]:
    """Load and validate the paraphrase template JSON (no API, fully reproducible).

    Checks: task and q_id sets match `CANONICAL` / canonical text matches / exactly N_PARAPHRASES
    paraphrases, none empty, no duplicates. Raises so training never starts with broken assets.
    """
    return _load(Path(path) if path is not None else TEMPLATES_PATH, CANONICAL)


@lru_cache(maxsize=None)
def load_templates_v3(path: str | Path | None = None) -> dict[str, dict[str, QuestionTemplate]]:
    """Paraphrases of the v3 extra questions (`question_templates_v3.json`). Same checks as `load_templates`."""
    return _load(Path(path) if path is not None else TEMPLATES_V3_PATH, CANONICAL_V3_EXTRA)


def _load(p: Path, spec: dict[str, dict[str, str]]) -> dict[str, dict[str, QuestionTemplate]]:
    if not p.exists():
        raise FileNotFoundError(
            f"paraphrase templates not found: {p}"
            " (generate them with scripts/05_make_question_templates.py and commit)"
        )
    with open(p, encoding="utf-8") as f:
        raw = json.load(f)

    if set(raw) != set(spec):
        raise ValueError(f"{p}: task sets differ {sorted(raw)} != {sorted(spec)}")
    out: dict[str, dict[str, QuestionTemplate]] = {}
    for task, entries in raw.items():
        if set(entries) != set(spec[task]):
            missing = sorted(set(spec[task]) - set(entries))
            extra = sorted(set(entries) - set(spec[task]))
            raise ValueError(f"{p}: {task} q_ids differ (missing={missing} extra={extra})")
        out[task] = {}
        for q_id, entry in entries.items():
            expected = spec[task][q_id]
            if entry.get("canonical") != expected:
                raise ValueError(
                    f"{p}: {task}/{q_id} canonical differs from the code\n"
                    f"  JSON: {entry.get('canonical')!r}\n  code: {expected!r}"
                )
            paraphrases = entry.get("paraphrases") or []
            if len(paraphrases) != N_PARAPHRASES:
                raise ValueError(
                    f"{p}: {task}/{q_id} has {len(paraphrases)} paraphrases"
                    f" ({N_PARAPHRASES} required)"
                )
            if any(not str(s).strip() for s in paraphrases):
                raise ValueError(f"{p}: {task}/{q_id} has an empty paraphrase")
            normalized = [" ".join(str(s).lower().split()) for s in paraphrases]
            if len(set(normalized)) != len(normalized):
                raise ValueError(f"{p}: {task}/{q_id} has duplicate paraphrases")
            out[task][q_id] = QuestionTemplate(q_id, expected, tuple(paraphrases))
    return out


def paraphrases(task: str, q_id: str, path: str | Path | None = None) -> tuple[str, ...]:
    if q_id in CANONICAL_V3_EXTRA.get(task, {}):
        return load_templates_v3(path)[task][q_id].paraphrases
    return load_templates(path)[task][q_id].paraphrases


def assign_q_ids(
    prompt_id: str, task: str, n: int, exclude: Iterable[str] = (), version: int = 1
) -> list[str]:
    """Sample q_ids for the prompt without replacement from a uniform distribution.

    Implementation: shuffle all q_ids once into a per-prompt priority order, skip `exclude`, and take the
    first n. Each q_id is chosen with exactly uniform probability, and **the order does not change when
    exclude grows in append runs**, so assignments are stable across runs.

    exclude takes the q_ids already generated for the prompt (the same question is not regenerated).
    """
    order = list(q_ids(task, version))
    # string seeds are reproducible (independent of PYTHONHASHSEED)
    random.Random(f"{task}:{prompt_id}").shuffle(order)
    skip = set(exclude)
    return [q for q in order if q not in skip][: max(n, 0)]


def resolve_question(
    task: str,
    q_id: str,
    *,
    qa_id: str | None = None,
    rng: random.Random | None = None,
    path: str | Path | None = None,
) -> str:
    """Return one question text (paraphrase) to use as input.

    - With `rng`, pick from it (training: random per access).
    - Without `rng` but with `qa_id`, pick deterministically from the QA id (evaluation: comparable across variants).
    - Otherwise return the canonical phrasing.
    """
    variants = paraphrases(task, q_id, path)
    if rng is not None:
        return rng.choice(variants)
    if qa_id is not None:
        # hash() is randomized per process, so use a stable hash
        return variants[zlib.crc32(str(qa_id).encode()) % len(variants)]
    return canonical(task, q_id)


def question_for_record(rec: dict, *, rng: random.Random | None = None) -> str:
    """Get the input question text from a QA/dataset record.

    Template-method records (with `q_id`) resolve a paraphrase (random with `rng` = training, otherwise
    deterministic from the QA id = evaluation). q_ids are resolved via v1 (`CANONICAL`) then v2
    (`templates_v2.SPECS`); a q_id in neither (rows built with unknown template assets) uses the record's
    `question` as is. Specific QA records also use the record's question as is.
    """
    q_id = rec.get("q_id")
    if not q_id:
        return rec["question"]
    task = rec["task"]
    if q_id in CANONICAL.get(task, {}) or q_id in CANONICAL_V3_EXTRA.get(task, {}):
        return resolve_question(task, q_id, qa_id=rec.get("id"), rng=rng)
    from .templates_v2 import is_v2_q_id, resolve_question_v2
    if is_v2_q_id(task, q_id):
        return resolve_question_v2(task, q_id, rec.get("slots"),
                                   qa_id=rec.get("id"), rng=rng)
    return rec["question"]
