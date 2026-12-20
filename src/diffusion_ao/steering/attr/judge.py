"""VLM judge for 104: one API VLM call asks yes / no for the target attribute and classifies 4 untouched attributes.

- Target attribute: the task's judge question (e.g. "Is this scene set at night?"). Success is yes for add and no
  for cancel.
- Spill-over: subject kind, style, indoor / outdoor, shot. Fraction changed from the unsteered image (the same
  pair's none).
- Locality (object-attribute tasks): the task's locality items (e.g. background color) are asked in the same
  request; fraction changed from none. Tasks without items send the same request text as without locality (so
  API cache hits are preserved).
- {subject} in the question and item descriptions is filled with the row's subject (default "main subject").
"""
from __future__ import annotations

from pathlib import Path

OFF_TARGET = {
    "subject": ["person", "animal", "plant", "food", "object", "vehicle", "building", "landscape", "abstract"],
    "style": ["photograph", "painting", "illustration", "3D render", "other"],
    "setting": ["indoor", "outdoor", "unclear"],
    "shot": ["close-up", "medium", "wide"],
}
SCHEMA = {
    "type": "object",
    "properties": {"target": {"type": "string", "enum": ["yes", "no"]},
                   **{k: {"type": "string", "enum": v} for k, v in OFF_TARGET.items()}},
    "required": ["target", *OFF_TARGET],
}
SYSTEM = """You annotate ONE generated image. Answer strictly from what is visible.
Return JSON with:
- "target": "yes" or "no" for the question given by the user.
- "subject": the kind of the main subject.
- "style": the rendering style of the whole image.
- "setting": whether the scene is indoor or outdoor.
- "shot": the camera framing of the main subject."""


def fill_subject(text: str, subject: str | None) -> str:
    return text.replace("{subject}", subject or "main subject")


def judge_request(image_path: str | Path, question: str, locality=()) -> dict:
    """locality is the task's sequence of (name, description, values) (empty = the plain request)."""
    lines = "\n".join([f"- {k}: one of {', '.join(v)}" for k, v in OFF_TARGET.items()]
                      + [f"- {k} ({desc}): one of {', '.join(v)}" for k, desc, v in locality])
    user = f"Question for \"target\": {question}\n\nAlso classify:\n{lines}"
    schema = SCHEMA
    if locality:
        schema = {**SCHEMA, "properties": {**SCHEMA["properties"],
                                           **{k: {"type": "string", "enum": list(v)} for k, _, v in locality}},
                  "required": [*SCHEMA["required"], *(k for k, _, _ in locality)]}
    return {"messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
            "images": [str(image_path)], "schema": schema}


def parse_judge(resp, locality=()) -> dict | None:
    """Response -> {target, subject, style, setting, shot, locality items...} (None if malformed)."""
    from ...t3.label import coerce_parsed

    resp = coerce_parsed(resp)
    if resp is None or not isinstance(resp.parsed, dict):
        return None
    p = resp.parsed
    t = str(p.get("target", "")).strip().lower()
    if t not in ("yes", "no"):
        return None
    out = {"target": t}
    for k, vals in [*OFF_TARGET.items(), *((k, v) for k, _, v in locality)]:
        v = str(p.get(k, "")).strip()
        match = next((x for x in vals if x.lower() == v.lower()), None)
        out[k] = match
    return out


def success(direction: str, target: str) -> bool:
    """add: the attribute appeared (yes); cancel: the attribute disappeared (no)."""
    return (target == "yes") if direction == "add" else (target == "no")


def changed_fraction(label: dict, ref: dict) -> float | None:
    """Spill-over: fraction of the 4 untouched attributes that changed from the unsteered answer (attributes
    missing on either side are skipped)."""
    keys = [k for k in OFF_TARGET if label.get(k) and ref.get(k)]
    if not keys:
        return None
    return sum(label[k] != ref[k] for k in keys) / len(keys)


def local_changed(label: dict, ref: dict, names) -> float | None:
    """Locality: fraction of the task's locality items that changed from the unsteered answer (items missing on
    either side are skipped)."""
    keys = [k for k in names if label.get(k) and ref.get(k)]
    if not keys:
        return None
    return sum(label[k] != ref[k] for k in keys) / len(keys)


#: yes / no questions about attribute values (aligns swapping (126) and component steering (125) with 104's
#: `judge_request` format). Attributes not listed use the main_subject form
VALUE_QUESTIONS = {
    "door_color": {"red door": "Is the door of the building red?", "blue door": "Is the door of the building blue?"},
    "wetness": {"wet": "Is the main subject wet?", "dry": "Is the main subject dry?"},
    "saturation": {"vivid, saturated colors": "Are the colors of the image vivid and saturated?",
                   "muted, desaturated colors": "Are the colors of the image muted and desaturated?",
                   "grayscale": "Is the image in grayscale (black and white)?"},
    "render_style": {"photograph": "Does the image look like a photograph?", "oil painting": "Does the image look like an oil painting?",
                     "watercolor": "Does the image look like a watercolor painting?",
                     "pencil sketch": "Does the image look like a pencil sketch?", "anime": "Does the image look like anime?",
                     "3D render": "Does the image look like a 3D render?", "pixel art": "Does the image look like pixel art?"},
}


def value_question(attr_id: str, value: str) -> str:
    """yes / no question about attribute value `value` (if not listed: "is the main subject value?")."""
    q = VALUE_QUESTIONS.get(attr_id, {}).get(value)
    if q:
        return q
    return f'Is the main subject of the image "{value}"? Answer yes only if the main subject is clearly {value}.'


__all__ = ["OFF_TARGET", "SCHEMA", "VALUE_QUESTIONS", "changed_fraction", "fill_subject", "judge_request", "local_changed",
           "parse_judge", "success", "value_question"]
