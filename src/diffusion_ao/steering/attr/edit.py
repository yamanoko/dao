"""Prompt rewriting for object-attribute tasks.

One LLM call per prompt (per family) asks for the subject noun phrase and the noun phrase with the value inserted,
then replaces the noun phrase in the prompt.
- color: subject kind, whether the color is stated, usual colors, red / blue noun phrases.
- person: single person as the subject, face visible, age / expression stated, elderly / young / smiling / neutral
  noun phrases.
Prompts that fail the checks (value word, subject, word count) or the task conditions (`edit_for`) are not used.
Responses go to api_cache.
"""
from __future__ import annotations

import re
from collections import Counter

KINDS = ["person", "animal", "object", "vehicle", "clothing", "food", "plant", "building", "landscape", "abstract",
         "other"]
COLORS = ["red", "orange", "yellow", "green", "blue", "purple", "pink", "brown", "black", "white", "gray"]
VALUES = {"color": ("red", "blue"), "person": ("elderly", "young", "smiling", "neutral")}
#: words the value-inserted noun phrase must contain (prefix match)
VALUE_WORDS = {"red": ("red",), "blue": ("blue",), "elderly": ("elderly", "old", "aged", "senior"),
               "young": ("young",), "smiling": ("smil",), "neutral": ("neutral",)}
AGE_VALUES = ("elderly", "young")
MAX_ADDED_WORDS = 4

SYSTEM = ("You analyze text-to-image prompts and make minimal edits to the phrase that names the main subject. "
          "Answer in JSON.")


def _schema(props: dict) -> dict:
    return {"type": "object", "properties": props, "required": list(props)}


def edit_request(family: str, text: str) -> dict:
    """generate() kwargs for one prompt and one family."""
    if family == "color":
        user = (f'Prompt: "{text}"\n\n'
                "Return JSON with:\n"
                f'- "kind": the kind of the main subject, one of: {", ".join(KINDS)}. Use "clothing" when the main '
                "subject is a garment or accessory, and \"person\" when it is a person even if their clothes are "
                "described.\n"
                '- "subject": the shortest exact substring of the prompt that names the main subject (its head noun '
                'with the words directly attached to it, for example "vintage car"). Copy it verbatim.\n'
                '- "states_color": true if the prompt already states the color of the main subject.\n'
                f'- "usual_colors": the colors this kind of subject usually has, chosen from: {", ".join(COLORS)} '
                "(an empty list if it commonly comes in any color).\n"
                '- "red": the "subject" phrase rewritten so that it states the subject is red (for example '
                '"vintage car" -> "red vintage car"). Only add words; keep every original word.\n'
                '- "blue": the same for blue.\n'
                'If the prompt has no single clear main subject, return an empty "subject".')
        props = {"kind": {"type": "string", "enum": KINDS}, "subject": {"type": "string"},
                 "states_color": {"type": "boolean"},
                 "usual_colors": {"type": "array", "items": {"type": "string", "enum": COLORS}},
                 "red": {"type": "string"}, "blue": {"type": "string"}}
    elif family == "person":
        user = (f'Prompt: "{text}"\n\n'
                "Return JSON with:\n"
                '- "single_person": true only if exactly one person appears and that person is the main subject.\n'
                '- "face_visible": true if the image would likely show the person\'s face clearly enough to judge '
                "age and facial expression (not seen from behind, not a tiny figure in a wide scene).\n"
                '- "subject": the shortest exact substring of the prompt that names the person (for example '
                '"woman" or "street vendor"). Copy it verbatim.\n'
                '- "states_age": true if the prompt states or strongly implies the person\'s age (for example '
                "child, teenager, grandmother, old, young).\n"
                '- "states_expression": true if the prompt states the person\'s facial expression or emotion.\n'
                '- "elderly": the "subject" phrase rewritten so that the person is elderly (for example "woman" -> '
                '"elderly woman").\n'
                '- "young": the same so that the person is young (for example "woman" -> "young woman").\n'
                '- "smiling": the same so that the person is smiling (for example "woman" -> "smiling woman").\n'
                '- "neutral": the same so that the person has a neutral facial expression (for example "woman" -> '
                '"woman with a neutral expression").\n'
                "In the rewritten phrases, only add words; keep every original word. If no person appears, return "
                'an empty "subject".')
        props = {"single_person": {"type": "boolean"}, "face_visible": {"type": "boolean"},
                 "subject": {"type": "string"}, "states_age": {"type": "boolean"},
                 "states_expression": {"type": "boolean"},
                 **{v: {"type": "string"} for v in VALUES["person"]}}
    else:
        raise ValueError(f"unknown family: {family}")
    return {"messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
            "schema": _schema(props)}


def parse_annotation(resp) -> dict | None:
    from ...t3.label import coerce_parsed

    resp = coerce_parsed(resp)
    if resp is None or not isinstance(resp.parsed, dict):
        return None
    return dict(resp.parsed)


def _words(s: str) -> list[str]:
    return re.findall(r"[^\W_][\w'’\-]*", s.lower())


def check_phrase(subject: str, phrase: str, value: str) -> bool:
    """Check the value-inserted noun phrase: keeps every original word, contains a value word, adds at most MAX_ADDED_WORDS words."""
    ws, wp = _words(subject), _words(phrase)
    if not ws or not wp or Counter(ws) - Counter(wp):
        return False
    added = list((Counter(wp) - Counter(ws)).elements())
    if not added or len(added) > MAX_ADDED_WORDS:
        return False
    return any(w.startswith(k) for w in added for k in VALUE_WORDS[value])


def fix_article(left: str, phrase: str) -> str:
    """Fix the trailing indefinite article (a / an) of left to match the following word ("a elderly" -> "an elderly")."""
    m = re.search(r"(?:^|\s)(a|an|A|An)\s+$", left)
    word = phrase.lstrip()
    if not m or not word or not word[0].isalpha():
        return left
    want = "an" if word[0].lower() in "aeiou" else "a"
    if m.group(1)[0].isupper():
        want = want.capitalize()
    return left if m.group(1) == want else left[:m.start(1)] + want + left[m.end(1):]


def assemble(text: str, subject: str, phrase: str) -> str | None:
    """Prompt with the first occurrence of subject replaced by phrase (None if subject is absent)."""
    i = text.find(subject) if subject else -1
    if i < 0:
        return None
    left = fix_article(text[:i], phrase)
    return left + phrase + text[i + len(subject):]


def edit_for(task, text: str, ann: dict | None) -> dict | None:
    """{subject, pos, neg, kind} if the task conditions hold (neg is the opposite-value prompt, or None); otherwise None."""
    if ann is None or task.edit is None:
        return None
    family, pv, nv = task.edit
    subj = str(ann.get("subject") or "").strip()
    if not subj or subj not in text:
        return None
    if family == "color":
        kind = ann.get("kind")
        if kind not in task.kinds or ann.get("states_color") or pv in (ann.get("usual_colors") or []):
            return None
    else:
        kind = "person"
        if not (ann.get("single_person") and ann.get("face_visible")):
            return None
        if ann.get("states_age" if pv in AGE_VALUES else "states_expression"):
            return None
    out = {"subject": subj, "kind": kind, "neg": None}
    for key, value in (("pos", pv), ("neg", nv)):
        if value is None:
            continue
        phrase = str(ann.get(value) or "").strip()
        new = assemble(text, subj, phrase) if check_phrase(subj, phrase, value) else None
        if new is None or new == text:
            return None
        out[key] = new
    return out


class Annotator:
    """Per-family LLM annotations (each prompt is queried once). `annotate(family, texts) -> [dict | None]`."""

    def __init__(self, client, concurrency: int = 8) -> None:
        self.client = client
        self.concurrency = int(concurrency)
        self.cache: dict[tuple[str, str], dict | None] = {}
        self.requests = 0

    def __call__(self, family: str, texts: list[str]) -> list[dict | None]:
        todo = [t for t in dict.fromkeys(texts) if (family, t) not in self.cache]
        if todo:
            resps = self.client.generate_many([edit_request(family, t) for t in todo],
                                              max_concurrency=self.concurrency, desc=f"101 edit {family}")
            self.requests += len(todo)
            for t, r in zip(todo, resps):
                self.cache[(family, t)] = parse_annotation(r)
        return [self.cache[(family, t)] for t in texts]


__all__ = ["Annotator", "VALUES", "assemble", "check_phrase", "edit_for", "edit_request", "fix_article",
           "parse_annotation"]
