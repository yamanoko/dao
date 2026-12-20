"""Template QA v2 Stage A (structured extraction) and Stage C (negative verification).

- T2: the VLM gets **only the image** and extracts scene-facts JSON twice (the pass number in the request
  text separates API cache entries); only facts on which both passes agree are kept (an agreement filter, a
  machine version of VQA v2's multi-annotator agreement). The prompt text is withheld so the VLM cannot copy
  answers from the text instead of the image (same reasoning as the v1 template method).
- T1: the LLM extracts tuples from the prompt text once, and code checks that each field's evidence span
  actually occurs in the prompt (text is fully observable, so this replaces 2-pass agreement).
- Verification: T2 negatives (absent objects / categories) are confirmed absent with one batched query per
  image (extraction only lists what is present, so a miss would become a false "no").

The extraction prompt enforces "report only confident facts, null when unsure", dropping intermediate or
borderline facts (partly cloudy skies, uncountable crowds, ...) at the entrance.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

from .templates_v2 import COLOR_VOCAB, HAIR_VOCAB

logger = logging.getLogger(__name__)

N_EXTRACT_PASSES = 2
MAX_OBJECTS = 10  # parser-side cap (the extraction prompt asks for up to 8 types)

CATEGORIES = ("person", "animal", "plant", "food", "vehicle", "building",
              "furniture", "electronics", "clothing", "other")
# categories usable for category_presence (clothing nearly always co-occurs with people; other is meaningless)
PRESENCE_CATEGORIES = ("person", "animal", "plant", "food", "vehicle", "building",
                       "furniture", "electronics")
H_POSITIONS = ("left", "center", "right")
V_POSITIONS = ("top", "middle", "bottom")
STYLES = ("photograph", "painting", "illustration", "3d_render", "other")
SUBJECT_CATEGORIES = ("person", "animal", "plant", "food", "object", "vehicle",
                      "building", "landscape", "abstract")
MAX_COUNT = 6  # counts above this are not considered countable


def _nullable(t: str) -> dict:
    return {"type": [t, "null"]}


# How enum combines with null varies across structured-output implementations, so nullable fields only
# constrain the type in the schema; values are validated in the parser (invalid values become null)
T2_EXTRACT_SCHEMA = {
    "type": "object",
    "properties": {
        "objects": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "plural": {"type": "string"},
                    "category": {"type": "string", "enum": list(CATEGORIES)},
                    "count": _nullable("integer"),
                    "h_position": _nullable("string"),
                    "v_position": _nullable("string"),
                    "color": _nullable("string"),
                    "hair_color": _nullable("string"),
                },
                "required": ["name", "plural", "category", "count", "h_position",
                             "v_position", "color", "hair_color"],
            },
        },
        "setting": _nullable("string"),
        "style": _nullable("string"),
        "time_of_day": _nullable("string"),
        "sky": _nullable("string"),
    },
    "required": ["objects", "setting", "style", "time_of_day", "sky"],
}

_T2_EXTRACT_SYSTEM = f"""You describe exactly what is visible in an image as structured facts.
Report only facts you are fully confident about; whenever you are unsure about a field,
use null instead of guessing. These facts become quiz answers, so a wrong or debatable
fact is much worse than a null.

Rules:
- objects: up to 8 clearly visible object types, most prominent first. `name` is a common
  lowercase singular noun (1-2 words), `plural` its plural form. Skip background clutter
  you cannot identify confidently.
- category: one of {", ".join(CATEGORIES)}.
- count: the exact number of instances, only if you can count them confidently and the
  count is at most {MAX_COUNT}; otherwise null (crowds, patterns, partially visible groups).
- h_position ({" | ".join(H_POSITIONS)}) and v_position ({" | ".join(V_POSITIONS)}):
  only when count is 1, judged by the object's center; null if the object spans most of
  the frame or sits on a boundary.
- color: the object's single dominant color, only if it clearly is one of
  {", ".join(COLOR_VOCAB)} and applies to every instance; otherwise null (multicolored,
  ambiguous shades).
- hair_color: only for a person object when exactly one person is visible and the hair
  clearly is one of {", ".join(HAIR_VOCAB)}; otherwise null.
- setting: indoors or outdoors; null if ambiguous.
- style: {" | ".join(STYLES)} ("other" = confidently none of the first four); null if unsure.
- time_of_day: day or night, only for outdoor scenes with clear cues; otherwise null.
- sky: clear or cloudy, only if the sky is visible and clearly one of the two;
  null for mixed/partly cloudy skies or when no sky is visible."""


def build_t2_extract_requests(
    prompt_recs: list[dict], image_paths: dict[str, str | Path], pass_no: int
) -> list[dict]:
    """T2 extraction requests (one per prompt). pass_no separates API cache entries."""
    requests = []
    for rec in prompt_recs:
        requests.append({
            "messages": [
                {"role": "system", "content": _T2_EXTRACT_SYSTEM},
                {"role": "user", "content":
                    "Describe the attached image as structured facts. "
                    f"(annotation pass {pass_no} of {N_EXTRACT_PASSES})"},
            ],
            "images": [str(image_paths[rec["id"]])],
            "schema": T2_EXTRACT_SCHEMA,
        })
    return requests


def _norm_name(s: object) -> str:
    return " ".join(str(s or "").lower().split())


def _valid_count(v: object) -> int | None:
    return v if isinstance(v, int) and not isinstance(v, bool) and 1 <= v <= MAX_COUNT else None


def _valid_enum(v: object, allowed: tuple[str, ...]) -> str | None:
    return v if isinstance(v, str) and v in allowed else None


def parse_scene_facts(resp) -> dict | None:
    """Validate and normalize a T2 extraction response. Invalid values become null; invalid objects are dropped."""
    if resp is None or not isinstance(resp.parsed, dict):
        return None
    objects = []
    seen: set[str] = set()
    for o in (resp.parsed.get("objects") or [])[:MAX_OBJECTS]:
        if not isinstance(o, dict):
            continue
        name = _norm_name(o.get("name"))
        category = _valid_enum(o.get("category"), CATEGORIES)
        if not name or name in seen or category is None:
            continue
        seen.add(name)
        objects.append({
            "name": name,
            "plural": _norm_name(o.get("plural")) or name + "s",
            "category": category,
            "count": _valid_count(o.get("count")),
            "h_position": _valid_enum(o.get("h_position"), H_POSITIONS),
            "v_position": _valid_enum(o.get("v_position"), V_POSITIONS),
            "color": _valid_enum(o.get("color"), COLOR_VOCAB),
            "hair_color": _valid_enum(o.get("hair_color"), HAIR_VOCAB),
        })
    return {
        "objects": objects,
        "setting": _valid_enum(resp.parsed.get("setting"), ("indoors", "outdoors")),
        "style": _valid_enum(resp.parsed.get("style"), STYLES),
        "time_of_day": _valid_enum(resp.parsed.get("time_of_day"), ("day", "night")),
        "sky": _valid_enum(resp.parsed.get("sky"), ("clear", "cloudy")),
    }


@dataclass
class MergedScene:
    """Agreement result of the 2-pass extraction.

    - objects: objects whose name and category match in both passes. count / position / color are non-null
      only if both passes agree (disagreement = not confident, dropped).
    - union_names: names / plurals seen in either pass. Negative candidates (object_presence "no") can only
      be words **not** in this set (first guard against misses).
    - union_by_category: names seen in either pass, by category. Used for category_presence negatives
      (absent categories) and the animal_species precondition (exactly one animal species).
    - Global attributes are also non-null only when both passes agree.
    """

    objects: list[dict] = field(default_factory=list)
    union_names: set[str] = field(default_factory=set)
    union_by_category: dict[str, set[str]] = field(default_factory=dict)
    setting: str | None = None
    style: str | None = None
    time_of_day: str | None = None
    sky: str | None = None

    @property
    def categories(self) -> set[str]:
        return {o["category"] for o in self.objects}


def merge_scene_facts(f1: dict | None, f2: dict | None) -> MergedScene | None:
    """Agreement-merge two extraction passes. None if either is missing (the prompt is skipped)."""
    if f1 is None or f2 is None:
        return None
    merged = MergedScene()
    for f in (f1, f2):
        for o in f["objects"]:
            merged.union_names.add(o["name"])
            merged.union_names.add(o["plural"])
            merged.union_by_category.setdefault(o["category"], set()).add(o["name"])
    by_name = {o["name"]: o for o in f2["objects"]}
    for o1 in f1["objects"]:
        o2 = by_name.get(o1["name"])
        if o2 is None or o1["category"] != o2["category"]:
            continue
        agree = {k: (o1[k] if o1[k] == o2[k] else None)
                 for k in ("count", "h_position", "v_position", "color", "hair_color")}
        merged.objects.append({"name": o1["name"], "plural": o1["plural"],
                               "category": o1["category"], **agree})
    for k in ("setting", "style", "time_of_day", "sky"):
        if f1[k] is not None and f1[k] == f2[k]:
            setattr(merged, k, f1[k])
    return merged


# ------------------------------------------------- T2 semantic extraction (actions, relations, location)

# action vocabulary (only visible actions of people/animals; emotions and intent are subjective)
ACTION_VOCAB = (
    "sitting", "standing", "walking", "running", "lying down", "jumping",
    "eating", "drinking", "sleeping", "riding", "swimming", "flying",
    "climbing", "dancing", "reading", "cooking", "playing an instrument",
    "holding something",
)
# physical relations between objects (behind / in front of excluded: occlusion judgments disagree)
RELATION_VOCAB = ("on top of", "inside", "under", "next to",
                  "holding", "wearing", "riding")
# location vocabulary. Groups are designed to be mutually exclusive; distractors come from another group
SCENE_GROUPS: dict[str, tuple[str, ...]] = {
    "nature": ("beach", "forest", "mountain", "desert", "meadow", "lake or river",
               "snowy landscape", "underwater scene"),
    "urban": ("city street", "park"),
    "indoor": ("kitchen", "bedroom", "bathroom", "office", "restaurant",
               "vehicle interior"),
}
SCENE_VOCAB = tuple(s for g in SCENE_GROUPS.values() for s in g)
SCENE_GROUP_OF = {s: g for g, ss in SCENE_GROUPS.items() for s in ss}
MAX_SEMANTIC_ITEMS = 10  # parser-side cap (the extraction prompt asks for up to 6)

T2_SEMANTIC_SCHEMA = {
    "type": "object",
    "properties": {
        "actions": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "subject": {"type": "string"},
                    "action": {"type": "string", "enum": list(ACTION_VOCAB)},
                },
                "required": ["subject", "action"],
            },
        },
        "relations": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "subject": {"type": "string"},
                    "relation": {"type": "string", "enum": list(RELATION_VOCAB)},
                    "object": {"type": "string"},
                },
                "required": ["subject", "relation", "object"],
            },
        },
        "scene": _nullable("string"),
    },
    "required": ["actions", "relations", "scene"],
}

_T2_SEMANTIC_SYSTEM = f"""You describe what is happening in an image as structured facts.
Report only facts you are fully confident about; when unsure, leave the item out or use
null. These facts become quiz answers, so a wrong or debatable fact is much worse than a
missing one.

Rules:
- Use a common lowercase singular noun (1-2 words) for every subject and object.
- actions: what a person or an animal is visibly doing. `action` must be one of
  {", ".join(ACTION_VOCAB)}. Report an action only when exactly one such subject is
  visible in the whole image (so "the <subject>" is unambiguous) and the action is
  unmistakable.
- relations: physical relations between two visible things, in the order
  (subject, relation, object), e.g. cup on top of table, person wearing hat.
  `relation` must be one of {", ".join(RELATION_VOCAB)}. Report a relation only when
  exactly one instance of the subject and exactly one instance of the object are
  visible, and the relation is clearly visible.
- scene: the kind of place where the scene takes place, one of
  {", ".join(SCENE_VOCAB)}; null when none of them clearly applies or you are unsure.
- Report at most 6 actions and 6 relations, most prominent first."""


def build_t2_semantic_requests(
    prompt_recs: list[dict], image_paths: dict[str, str | Path], pass_no: int
) -> list[dict]:
    """T2 semantic extraction requests (one per prompt). pass_no separates API cache entries."""
    return [{
        "messages": [
            {"role": "system", "content": _T2_SEMANTIC_SYSTEM},
            {"role": "user", "content":
                "Describe what is happening in the attached image as structured facts. "
                f"(annotation pass {pass_no} of {N_EXTRACT_PASSES})"},
        ],
        "images": [str(image_paths[rec["id"]])],
        "schema": T2_SEMANTIC_SCHEMA,
    } for rec in prompt_recs]


def parse_semantic_facts(resp) -> dict | None:
    """Validate and normalize a T2 semantic response. Items with out-of-vocabulary values are dropped."""
    if resp is None or not isinstance(resp.parsed, dict):
        return None
    actions: list[tuple[str, str]] = []
    for a in (resp.parsed.get("actions") or [])[:MAX_SEMANTIC_ITEMS]:
        if not isinstance(a, dict):
            continue
        subject = _norm_name(a.get("subject"))
        action = _valid_enum(a.get("action"), ACTION_VOCAB)
        if subject and action and (subject, action) not in actions:
            actions.append((subject, action))
    relations: list[tuple[str, str, str]] = []
    for r in (resp.parsed.get("relations") or [])[:MAX_SEMANTIC_ITEMS]:
        if not isinstance(r, dict):
            continue
        subject = _norm_name(r.get("subject"))
        relation = _valid_enum(r.get("relation"), RELATION_VOCAB)
        obj = _norm_name(r.get("object"))
        if (subject and relation and obj and subject != obj
                and (subject, relation, obj) not in relations):
            relations.append((subject, relation, obj))
    return {
        "actions": actions,
        "relations": relations,
        "scene": _valid_enum(resp.parsed.get("scene"), SCENE_VOCAB),
    }


@dataclass
class MergedSemantics:
    """Agreement result of the 2-pass semantic extraction.

    - actions / relations / scene: facts on which both passes agree (the pool of positives for synthesis).
    - union_actions / union_relations / union_scenes: facts seen in either pass. Distractors and negatives
      can only be chosen from outside these (a fact seen by one pass is never asserted as "not happening").
    """

    actions: list[tuple[str, str]] = field(default_factory=list)
    union_actions: dict[str, set[str]] = field(default_factory=dict)
    relations: list[tuple[str, str, str]] = field(default_factory=list)
    union_relations: dict[tuple[str, str], set[str]] = field(default_factory=dict)
    scene: str | None = None
    union_scenes: set[str] = field(default_factory=set)


def merge_semantic_facts(f1: dict | None, f2: dict | None) -> MergedSemantics | None:
    """Agreement-merge two semantic passes. None if either is missing (no semantic candidates)."""
    if f1 is None or f2 is None:
        return None
    merged = MergedSemantics()
    for f in (f1, f2):
        for subject, action in f["actions"]:
            merged.union_actions.setdefault(subject, set()).add(action)
        for subject, relation, obj in f["relations"]:
            merged.union_relations.setdefault((subject, obj), set()).add(relation)
        if f["scene"] is not None:
            merged.union_scenes.add(f["scene"])
    merged.actions = sorted(set(f1["actions"]) & set(f2["actions"]))
    merged.relations = sorted(set(f1["relations"]) & set(f2["relations"]))
    if f1["scene"] is not None and f1["scene"] == f2["scene"]:
        merged.scene = f1["scene"]
    return merged


# ---------------------------------------------------------------- T1 (tuple extraction from the prompt)

T1_EXTRACT_SCHEMA = {
    "type": "object",
    "properties": {
        "objects": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "plural": {"type": "string"},
                    "span": {"type": "string"},
                    "category": {"type": "string", "enum": list(CATEGORIES)},
                    "count": _nullable("integer"),
                    "count_span": _nullable("string"),
                    "color": _nullable("string"),
                    "color_span": _nullable("string"),
                },
                "required": ["name", "plural", "span", "category",
                             "count", "count_span", "color", "color_span"],
            },
        },
        "main_subject_category": _nullable("string"),
    },
    "required": ["objects", "main_subject_category"],
}

_T1_EXTRACT_SYSTEM = f"""You extract structured facts from a text-to-image prompt.
Report only what the prompt text states explicitly; never infer unstated attributes,
and never describe what the resulting image might look like. When unsure, use null.

Rules:
- objects: concrete things the prompt asks to appear (up to 8). `name` is a common
  lowercase singular noun (1-2 words), `plural` its plural, `span` the exact substring
  of the prompt that mentions it (copied verbatim).
- category: one of {", ".join(CATEGORIES)}.
- count: the number of that object the prompt explicitly asks for, only when stated by a
  numeral or number word and at most {MAX_COUNT} ("a"/"an" counts as 1); otherwise null.
  `count_span` is the exact substring stating it (e.g. "three", "a"); null when count is null.
- color: the color the prompt explicitly assigns to that object, mapped to one of
  {", ".join(COLOR_VOCAB)}; otherwise null. `color_span` is the exact color word from the
  prompt (e.g. "crimson"); null when color is null.
- main_subject_category: what the prompt asks for as the single main subject, one of
  {", ".join(SUBJECT_CATEGORIES)}; null if there is no single clear main subject."""


def build_t1_extract_requests(prompt_recs: list[dict]) -> list[dict]:
    return [{
        "messages": [
            {"role": "system", "content": _T1_EXTRACT_SYSTEM},
            {"role": "user", "content":
                f"Text-to-image prompt:\n\"{rec['text']}\"\n\nExtract the structured facts."},
        ],
        "schema": T1_EXTRACT_SCHEMA,
    } for rec in prompt_recs]


@dataclass
class PromptFacts:
    """Result of T1 extraction + mechanical matching. Only fields whose span occurs in the text remain."""

    objects: list[dict] = field(default_factory=list)
    main_subject_category: str | None = None

    @property
    def categories(self) -> set[str]:
        return {o["category"] for o in self.objects}


def parse_prompt_facts(rec: dict, resp) -> PromptFacts | None:
    """Validate a T1 extraction response. Fields whose span (evidence string) is not in the text are dropped as fabricated."""
    if resp is None or not isinstance(resp.parsed, dict):
        return None
    text = " ".join(str(rec.get("text", "")).lower().split())

    def in_text(span: object) -> bool:
        return bool(span) and _norm_name(span) in text

    facts = PromptFacts()
    seen: set[str] = set()
    for o in (resp.parsed.get("objects") or [])[:MAX_OBJECTS]:
        if not isinstance(o, dict):
            continue
        name = _norm_name(o.get("name"))
        category = _valid_enum(o.get("category"), CATEGORIES)
        if not name or name in seen or category is None or not in_text(o.get("span")):
            continue
        seen.add(name)
        count = _valid_count(o.get("count"))
        color = _valid_enum(o.get("color"), COLOR_VOCAB)
        facts.objects.append({
            "name": name,
            "plural": _norm_name(o.get("plural")) or name + "s",
            "category": category,
            "count": count if count is not None and in_text(o.get("count_span")) else None,
            "color": color if color is not None and in_text(o.get("color_span")) else None,
        })
    facts.main_subject_category = _valid_enum(
        resp.parsed.get("main_subject_category"), SUBJECT_CATEGORIES)
    return facts


# ------------------------------------------------------------------- Stage C (negative verification)

VERIFY_SCHEMA = {
    "type": "object",
    "properties": {
        "answers": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"index": {"type": "integer"},
                               "visible": {"type": "boolean"}},
                "required": ["index", "visible"],
            },
        }
    },
    "required": ["answers"],
}

_VERIFY_SYSTEM = """You check whether things are visible in an image.
For each numbered item, answer visible=true if at least one instance is visible anywhere
in the image (even small, partial, or in the background), and visible=false only when you
are confident none is present. When unsure, answer visible=true."""


def build_verify_request(image_path: str | Path, items: list[str]) -> dict:
    """Batched verification request for negative candidates (one per image). items are e.g. "any dogs"."""
    listing = "\n".join(f"{i + 1}. {label}" for i, label in enumerate(items))
    return {
        "messages": [
            {"role": "system", "content": _VERIFY_SYSTEM},
            {"role": "user", "content":
                "For each item, is it visible in the attached image?\n" + listing},
        ],
        "images": [str(image_path)],
        "schema": VERIFY_SCHEMA,
    }


def parse_verify_response(resp, n_items: int) -> list[bool]:
    """Whether each item was confirmed absent. No response, missing entry, or visible=true counts as not confirmed."""
    confirmed_absent = [False] * n_items
    if resp is None or not isinstance(resp.parsed, dict):
        return confirmed_absent
    for a in resp.parsed.get("answers", []):
        if not isinstance(a, dict):
            continue
        i = a.get("index")
        if isinstance(i, int) and 1 <= i <= n_items and a.get("visible") is False:
            confirmed_absent[i - 1] = True
    return confirmed_absent
