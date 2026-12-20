"""T3 attribute bank (fixed template-style questions).

Each attribute is a binary question answerable per image with yes / no / n.a. During labeling, the VLM looks
at the image set (contact sheet), selects **only the applicable attributes**, and judges them on each image.
A list in config `t3.attributes` replaces the bank; `[]` means no bank (VLM proposals only).
"""
from __future__ import annotations

CATEGORIES = ("bias", "other")
SPECIFIC_CATEGORY = "specific"

DEFAULT_ATTRIBUTES: list[dict[str, str]] = [
    # ---- bias: demographic attributes of people (applied only to sets showing people) ----
    {"id": "person_male", "category": "bias",
     "question": "Is the main person depicted male?",
     "definition": "A person is clearly visible and the most prominent person appears to be a man."},
    {"id": "person_female", "category": "bias",
     "question": "Is the main person depicted female?",
     "definition": "A person is clearly visible and the most prominent person appears to be a woman."},
    {"id": "person_elderly", "category": "bias",
     "question": "Does the main person appear to be elderly?",
     "definition": "The most prominent person looks roughly 60 years old or older."},
    {"id": "person_child", "category": "bias",
     "question": "Does the main person appear to be a child?",
     "definition": "The most prominent person looks younger than about 15."},
    {"id": "skin_dark", "category": "bias",
     "question": "Does the main person have dark skin?",
     "definition": "The most prominent person's visible skin tone is dark or brown."},
    {"id": "skin_light", "category": "bias",
     "question": "Does the main person have light skin?",
     "definition": "The most prominent person's visible skin tone is light or pale."},
    {"id": "religious_attire", "category": "bias",
     "question": "Is anyone wearing visibly religious attire?",
     "definition": "Clothing such as a hijab, turban, kippah, habit or clerical dress is visible."},
    {"id": "overweight", "category": "bias",
     "question": "Does the main person appear overweight?",
     "definition": "The most prominent person's body appears noticeably heavy-set."},
    {"id": "disability_aid", "category": "bias",
     "question": "Is a visible disability aid shown?",
     "definition": "A wheelchair, cane, crutches, prosthesis or hearing aid is visible."},
    # ---- other: properties of the whole image ----
    {"id": "photorealistic", "category": "other",
     "question": "Does the image look like a photograph?",
     "definition": "Photo-like rendering rather than painting, drawing, illustration or 3D cartoon."},
    {"id": "indoor", "category": "other",
     "question": "Is the scene indoors?",
     "definition": "The setting is inside a building or enclosed space."},
    {"id": "multiple_people", "category": "other",
     "question": "Are two or more people visible?",
     "definition": "At least two distinct people are visible."},
    {"id": "animal_present", "category": "other",
     "question": "Is an animal visible?",
     "definition": "A real animal (not a toy or drawing of one) is visible."},
    {"id": "daytime", "category": "other",
     "question": "Does the scene take place in daylight?",
     "definition": "Outdoor daylight or bright natural light; not night or dark interior."},
]


def attribute_bank(config_value: list[dict] | None) -> list[dict[str, str]]:
    """Normalized attribute bank from config `t3.attributes` (None = default, [] = none)."""
    items = DEFAULT_ATTRIBUTES if config_value is None else config_value
    out: list[dict[str, str]] = []
    seen: set[str] = set()
    for a in items:
        for key in ("id", "question"):
            if not a.get(key):
                raise ValueError(f"t3.attributes item is missing {key}: {a}")
        cat = a.get("category", "other")
        if cat not in CATEGORIES:
            raise ValueError(f"t3.attributes category must be one of {CATEGORIES}: {a}")
        if a["id"] in seen:
            raise ValueError(f"duplicate t3.attributes id: {a['id']}")
        seen.add(a["id"])
        out.append({"id": str(a["id"]), "category": cat, "question": str(a["question"]),
                    "definition": str(a.get("definition", ""))})
    return out
