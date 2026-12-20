"""Template QA v2 question registry and paraphrase resolution.

v2 templates are limited to "questions whose answer is the same no matter who answers". Questions are
slotted frames (e.g. "Is there {a_object} visible in the image?") instantiated programmatically from the
extracted facts at run time. Answers come only from closed, normalized answer spaces (yes/no, numbers,
fixed options, finite vocabularies).

- **`SPECS` in code is the single source of truth for canonical frames** (synthesis in 30 needs only this).
- **Paraphrases live in `question_templates_v2.json` (tracked in git, no API needed).** Slots already make
  the actual question text diverse, so **24-50** paraphrases are allowed (fewer than v1's fixed 50).
  Slot tokens and option listings (`required` substrings) are invariant across paraphrases.
- Questions identical to v1 (t1 `subject_category` / t2 `indoor_outdoor` / `render_style`) reuse v1's
  `question_templates.json` paraphrases (not stored in this module).
  `templates.question_for_record` resolves q_ids via v1 then v2.
"""
from __future__ import annotations

import json
import random
import zlib
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

MIN_PARAPHRASES = 24
MAX_PARAPHRASES = 50
TEMPLATES_V2_PATH = Path(__file__).with_name("question_templates_v2.json")

# answer vocabularies (canonical forms). Synthesis (synth_v2) uses the same constants
COLOR_VOCAB = ("red", "orange", "yellow", "green", "blue", "purple", "pink",
               "brown", "black", "white", "gray", "beige")
COLOR_LIST = "red, orange, yellow, green, blue, purple, pink, brown, black, white, gray, or beige"
HAIR_VOCAB = ("black", "brown", "blond", "red", "gray", "white")
HAIR_LIST = "black, brown, blond, red, gray, or white"

# dummy slots for validating paraphrases (format catches malformed braces)
_DUMMY_SLOTS = {"a_object": "a dog", "object": "dog", "objects": "dogs",
                "object_a": "dog", "object_b": "cat",
                "objects_a": "dogs", "objects_b": "cats",
                "category": "animal", "options": "a cat, a dog, or a horse",
                "subject": "dog", "relation": "on top of"}


@dataclass(frozen=True)
class V2Spec:
    """Definition of one v2 template.

    - slots: slot names required by the frame (each paraphrase must contain exactly these)
    - required: substrings every paraphrase must contain verbatim (option listings, answer-format
      instructions; a paraphrase breaking them would change the answer format, so it fails at load time)
    - answers: closed answer space (None = dynamic: numbers, object names, ...)
    """

    task: str
    q_id: str
    canonical: str
    slots: tuple[str, ...]
    required: tuple[str, ...]
    answers: tuple[str, ...] | None


def _spec(task: str, q_id: str, canonical: str, slots: tuple[str, ...],
          required: tuple[str, ...], answers: tuple[str, ...] | None) -> V2Spec:
    return V2Spec(task, q_id, canonical, slots, required, answers)


SPECS: dict[str, dict[str, V2Spec]] = {
    "t1": {
        "prompt_mentions": _spec(
            "t1", "prompt_mentions",
            "Does the prompt mention {a_object}? Answer yes or no.",
            ("a_object",), ("yes", "no"), ("yes", "no")),
        "prompt_count": _spec(
            "t1", "prompt_count",
            "How many {objects} does the prompt ask for? Answer with a number.",
            ("objects",), ("number",), None),
        "prompt_color": _spec(
            "t1", "prompt_color",
            "What color does the prompt say the {object} is? "
            f"Answer with one of: {COLOR_LIST}.",
            ("object",), (COLOR_LIST,), COLOR_VOCAB),
    },
    "t2": {
        "object_presence": _spec(
            "t2", "object_presence",
            "Is there {a_object} visible in the image? Answer yes or no.",
            ("a_object",), ("yes", "no"), ("yes", "no")),
        # object_count / object_position / time_of_day are not included: their answers are strongly
        # skewed by the image prior and can be guessed from the question alone
        # (replaced by action / relation_verify / scene_type)
        "object_color": _spec(
            "t2", "object_color",
            f"What color is the {{object}} in the image? Answer with one of: {COLOR_LIST}.",
            ("object",), (COLOR_LIST,), COLOR_VOCAB),
        "relative_position_h": _spec(
            "t2", "relative_position_h",
            "Is the {object_a} to the left or to the right of the {object_b}?",
            ("object_a", "object_b"), ("left", "right"), ("left", "right")),
        "relative_position_v": _spec(
            "t2", "relative_position_v",
            "Is the {object_a} above or below the {object_b}?",
            ("object_a", "object_b"), ("above", "below"), ("above", "below")),
        "count_comparison": _spec(
            "t2", "count_comparison",
            "Are there more {objects_a} than {objects_b} in the image? Answer yes or no.",
            ("objects_a", "objects_b"), ("more", "yes", "no"), ("yes", "no")),
        "category_presence": _spec(
            "t2", "category_presence",
            "Is there any {category} visible in the image? Answer yes or no.",
            ("category",), ("yes", "no"), ("yes", "no")),
        "animal_species": _spec(
            "t2", "animal_species",
            "Which animal is visible in the image: {options}? "
            "Answer with the animal's name.",
            ("options",), ("animal",), None),
        "hair_color": _spec(
            "t2", "hair_color",
            "What is the hair color of the person in the image? "
            f"Answer with one of: {HAIR_LIST}.",
            (), ("hair", HAIR_LIST), HAIR_VOCAB),
        # Semantic questions: actions, physical relations between objects, location.
        # Gold is synthesized from the semantic extraction (2-pass agreement in extract_v2); answer
        # space: action/location = 4-way choice of gold + verified distractors, relation = yes/no
        "action": _spec(
            "t2", "action",
            "What is the {subject} doing in the image? Answer with one of: {options}.",
            ("subject", "options"), ("doing",), None),
        "relation_verify": _spec(
            "t2", "relation_verify",
            "Is the {subject} {relation} the {object} in the image? Answer yes or no.",
            ("subject", "relation", "object"), ("yes", "no"), ("yes", "no")),
        "scene_type": _spec(
            "t2", "scene_type",
            "Where does this scene take place? Answer with one of: {options}.",
            ("options",), ("scene",), None),
        "sky_condition": _spec(
            "t2", "sky_condition",
            "Is the sky in the image clear or cloudy?",
            (), ("sky", "clear", "cloudy"), ("clear", "cloudy")),
    },
}


def is_v2_q_id(task: str, q_id: str) -> bool:
    return q_id in SPECS.get(task, {})


def v2_q_ids(task: str) -> tuple[str, ...]:
    return tuple(SPECS.get(task, {}))


def spec(task: str, q_id: str) -> V2Spec:
    try:
        return SPECS[task][q_id]
    except KeyError:
        raise KeyError(f"unknown v2 q_id: task={task!r} q_id={q_id!r}") from None


def canonical_question(task: str, q_id: str, slots: dict[str, str]) -> str:
    """Slot-filled canonical text (stored in the QA row's `question`, for readable evaluation logs)."""
    return spec(task, q_id).canonical.format(**slots)


def _placeholders(text: str) -> set[str]:
    """Set of slot names in a format string ("{a_object}" -> {"a_object"})."""
    import string
    return {name for _, name, _, _ in string.Formatter().parse(text) if name}


@lru_cache(maxsize=None)
def load_templates_v2(path: str | Path | None = None) -> dict[str, dict[str, tuple[str, ...]]]:
    """Load and validate the v2 paraphrase JSON, returning {task: {q_id: paraphrase tuple}}.

    Checks: task and q_id sets match `SPECS` / canonical text matches / 24-50 paraphrases, no duplicates /
    slot sets match the canonical / every paraphrase contains the `required` substrings / format succeeds.
    Raises so training never starts with broken assets (same policy as v1 `load_templates`).
    """
    p = Path(path) if path is not None else TEMPLATES_V2_PATH
    if not p.exists():
        raise FileNotFoundError(f"v2 paraphrase templates not found: {p}")
    with open(p, encoding="utf-8") as f:
        raw = json.load(f)

    if set(raw) != set(SPECS):
        raise ValueError(f"{p}: task sets differ {sorted(raw)} != {sorted(SPECS)}")
    out: dict[str, dict[str, tuple[str, ...]]] = {}
    for task, entries in raw.items():
        if set(entries) != set(SPECS[task]):
            missing = sorted(set(SPECS[task]) - set(entries))
            extra = sorted(set(entries) - set(SPECS[task]))
            raise ValueError(f"{p}: {task} q_ids differ (missing={missing} extra={extra})")
        out[task] = {}
        for q_id, entry in entries.items():
            sp = SPECS[task][q_id]
            if entry.get("canonical") != sp.canonical:
                raise ValueError(
                    f"{p}: {task}/{q_id} canonical differs from the code\n"
                    f"  JSON: {entry.get('canonical')!r}\n  code: {sp.canonical!r}")
            paras = entry.get("paraphrases") or []
            if not (MIN_PARAPHRASES <= len(paras) <= MAX_PARAPHRASES):
                raise ValueError(
                    f"{p}: {task}/{q_id} has {len(paras)} paraphrases"
                    f" ({MIN_PARAPHRASES}-{MAX_PARAPHRASES} required)")
            normalized = [" ".join(str(s).lower().split()) for s in paras]
            if len(set(normalized)) != len(normalized):
                raise ValueError(f"{p}: {task}/{q_id} has duplicate paraphrases")
            if " ".join(sp.canonical.lower().split()) in normalized:
                raise ValueError(f"{p}: {task}/{q_id} repeats the canonical text")
            for s in paras:
                if not str(s).strip():
                    raise ValueError(f"{p}: {task}/{q_id} has an empty paraphrase")
                if _placeholders(s) != set(sp.slots):
                    raise ValueError(
                        f"{p}: {task}/{q_id} paraphrase slots differ: {s!r}"
                        f" (required: {sorted(sp.slots)})")
                for req in sp.required:
                    if req not in s:
                        raise ValueError(
                            f"{p}: {task}/{q_id} paraphrase lacks required string {req!r}: {s!r}")
                s.format(**_DUMMY_SLOTS)  # malformed braces raise KeyError/ValueError
            out[task][q_id] = tuple(paras)
    return out


def resolve_question_v2(
    task: str,
    q_id: str,
    slots: dict[str, str] | None,
    *,
    qa_id: str | None = None,
    rng: random.Random | None = None,
    path: str | Path | None = None,
) -> str:
    """Return one input question text (paraphrase + filled slots).

    Same selection rule as v1 `resolve_question`: random with `rng` (training), deterministic via a stable
    hash with `qa_id` (evaluation), canonical text otherwise.
    """
    slots = slots or {}
    if rng is None and qa_id is None:
        return canonical_question(task, q_id, slots)
    variants = load_templates_v2(path)[task][q_id]
    if rng is not None:
        frame = rng.choice(variants)
    else:
        frame = variants[zlib.crc32(str(qa_id).encode()) % len(variants)]
    return frame.format(**slots)
