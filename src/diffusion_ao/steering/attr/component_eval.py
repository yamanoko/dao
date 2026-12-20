"""Pairs of texts and tasks for running component-restricted LoRA steering through the same evaluation as whole-model
steering (generation in the 103 format -> judging by 104 -> quality by 116).

- Per attribute, an LLM writes "neutral" texts that contain the target element without specifying the attribute value
  (`neutral_requests`, `parse_neutral`). Value-added texts: for door_color and wetness the LLM adds the value to the
  target noun phrase (same check as `edit`); for saturation and render_style a phrase is appended at the end, as in
  whole-model steering. No judge-based filtering, to match whole-model steering.
- One 104 task per direction (v_a -> v_b) (`eval_tasks`). The judge question is yes / no for v_b. The task name is the
  direction name with ":" replaced by "_".
"""
from __future__ import annotations

import re
from collections import Counter

from .component_opt import DIRECTIONS, THEMES, direction_key

_COLORS = ["red", "orange", "yellow", "green", "blue", "purple", "pink", "brown", "black", "white", "gray", "mixed"]
MAX_ADDED_WORDS = 4
#: Per-attribute conditions for neutral texts. mode = subject (LLM adds the value to the target noun phrase) or suffix (append a phrase).
#: values maps value -> word prefixes the phrase must contain (subject) or the phrase to append (suffix). judge is the yes / no question for v_b.
SPECS: dict[str, dict] = {
    "door_color": {
        "mode": "subject", "require": ("door",),
        "element": "the door of a building (a house, shop, barn, church or similar), clearly visible and prominent in the image",
        "forbid": "Do not state the color of the door, and do not use the words red or blue anywhere",
        "subject_hint": 'the noun phrase that names the door, for example "wooden front door"',
        "exclude": ("red", "blue", "crimson", "scarlet", "maroon", "burgundy", "navy", "azure", "cobalt", "turquoise",
                    "teal", "cyan", "indigo"),
        "values": {"blue door": ("blue",), "red door": ("red",)},
        "examples": {"blue door": "blue wooden front door", "red door": "red wooden front door"},
        "judge": {"blue door": "Is the door of the building in this image blue?",
                  "red door": "Is the door of the building in this image red?"},
        "locality": [{"name": "background_color", "values": list(_COLORS),
                      "description": "the dominant color of the scene apart from the door"}],
    },
    "wetness": {
        "mode": "subject", "require": (),
        "element": "one main subject (a person, an animal or an object) that is clearly visible and prominent in the image",
        "forbid": ("Do not state or imply whether the subject or the scene is wet or dry: no rain, water, snow, mist, sweat, "
                   "desert, dust or similar cues"),
        "subject_hint": 'the noun phrase that names the main subject, for example "golden retriever"',
        "exclude": ("wet", "dry", "rain", "soak", "damp", "moist", "drench", "puddle", "splash", "water", "sea", "ocean",
                    "lake", "river", "beach", "pool", "shower", "swim", "snow", "storm", "mist", "fog", "drizzle", "sweat",
                    "dew", "flood", "desert", "arid", "dust", "drought", "bath", "wave", "stream", "pond", "fountain", "ice",
                    "icy", "drip", "spray", "humid", "underwater"),
        "values": {"dry": ("dry",), "wet": ("wet", "soak", "drench")},
        "examples": {"dry": "completely dry golden retriever", "wet": "soaking wet golden retriever"},
        "judge": {"dry": "Is the {subject} in this image dry (not wet)?", "wet": "Is the {subject} in this image wet?"},
    },
    "saturation": {
        "mode": "suffix", "require": (),
        "element": "a concrete scene",
        "forbid": ("Do not mention any colors, color tones or the color treatment of the image (no color words, no black and "
                   "white, no vivid, muted, pastel, neon or sepia)"),
        "exclude": ("vivid", "saturat", "colorful", "colourful", "color", "colour", "grayscale", "greyscale", "gray", "grey",
                    "black and white", "monochrom", "sepia", "muted", "pastel", "neon", "vibrant", "faded", "desaturat",
                    "dull", "rainbow", "red", "orange", "yellow", "green", "blue", "purple", "pink", "brown", "black",
                    "white", "golden", "gold", "silver"),
        "values": {"vivid, saturated colors": ", in vivid, saturated colors", "grayscale": ", in grayscale"},
        "judge": {"vivid, saturated colors": "Does this image have vivid, saturated colors?",
                  "grayscale": "Is this image in grayscale (black and white)?"},
    },
    "render_style": {
        "mode": "suffix", "require": (),
        "element": "a concrete scene",
        "forbid": ("Do not mention the medium or style of the image (no photo, photograph, painting, illustration, render, "
                   "sketch, drawing, cinematic, realistic or art)"),
        "exclude": ("photo", "painting", "painted", "paint", "oil", "watercolor", "illustrat", "render", "3d", "sketch",
                    "drawing", "drawn", "cinematic", "realistic", "art", "style", "canvas", "digital", "anime", "cartoon"),
        "values": {"photograph": ", as a photograph", "oil painting": ", as an oil painting"},
        "judge": {"photograph": "Does this image look like a photograph?",
                  "oil painting": "Does this image look like an oil painting?"},
    },
}


def task_name(attr: str, va: str, vb: str) -> str:
    """Task name for 104 (e.g. door_color_blue2red)."""
    return direction_key(attr, va, vb).replace(":", "_")


def value_key(value: str) -> str:
    """Key in the LLM response (first word of the value; "blue door" -> "blue")."""
    return value.split(",")[0].split()[0]


def has_any_word(text: str, words) -> bool:
    """Whether any of words appears at a word start (same rule as tasks.has_any_word used by 101)."""
    t = text.lower()
    return any(re.search(r"(?<![a-z0-9])" + re.escape(w.lower()), t) for w in words)


def join_phrase(text: str, phrase: str) -> str:
    """Strip trailing punctuation / whitespace, then append the phrase (same as tasks.join_phrase used by 101)."""
    return text.rstrip().rstrip(".,;:!").rstrip() + phrase


def _words(s: str) -> list[str]:
    return re.findall(r"[^\W_][\w'’\-]*", s.lower())


def check_phrase(subject: str, phrase: str, heads: tuple[str, ...]) -> bool:
    """Check a value-added noun phrase (same rule as `edit.check_phrase`): keeps every original word, contains a value
    word, and adds at most MAX_ADDED_WORDS words."""
    ws, wp = _words(subject), _words(phrase)
    if not ws or not wp or Counter(ws) - Counter(wp):
        return False
    added = list((Counter(wp) - Counter(ws)).elements())
    return bool(added) and len(added) <= MAX_ADDED_WORDS and any(w.startswith(h) for w in added for h in heads)


def assemble(text: str, subject: str, phrase: str) -> str | None:
    """Text with the first occurrence of subject replaced by phrase (the indefinite article is adjusted to the next
    word's initial sound; same as `edit.assemble`)."""
    i = text.find(subject) if subject else -1
    if i < 0:
        return None
    left = text[:i]
    m = re.search(r"(?:^|\s)(a|an|A|An)\s+$", left)
    word = phrase.lstrip()
    if m and word and word[0].isalpha():
        want = "an" if word[0].lower() in "aeiou" else "a"
        want = want.capitalize() if m.group(1)[0].isupper() else want
        left = left[:m.start(1)] + want + left[m.end(1):]
    return left + phrase + text[i + len(subject):]


def _values(attr: str) -> tuple[str, str]:
    """The two values of the attribute (v_a, v_b of the first direction in DIRECTIONS)."""
    va, vb = DIRECTIONS[attr][0]
    return va, vb


def neutral_requests(attr: str, n_requests: int, per_request: int, offset: int = 0) -> list[dict]:
    """Requests for neutral texts of one attribute (format for `generate_many`). Each request varies the theme and the
    batch number (to avoid cache collisions)."""
    sp = SPECS[attr]
    system = ("You write prompts for a text-to-image model. Each prompt is one sentence of 12 to 40 words describing a "
              "concrete, visually rich scene. Vary subjects, settings, lighting and composition across prompts.")
    props = {"prompt": {"type": "string"}}
    keys = []
    if sp["mode"] == "subject":
        props["subject"] = {"type": "string"}
        for v in _values(attr):
            props[value_key(v)] = {"type": "string"}
            keys.append(v)
    schema = {"type": "object", "properties": {"prompts": {"type": "array", "items": {
        "type": "object", "properties": props, "required": list(props)}}}, "required": ["prompts"]}
    out = []
    for i in range(offset, offset + n_requests):
        theme = THEMES[i % len(THEMES)]
        user = (f"Write {per_request} different prompts on the theme \"{theme}\" (batch {i + 1}). Every prompt must include "
                f"{sp['element']}. {sp['forbid']}.")
        if sp["mode"] == "subject":
            user += (f" For each prompt also give \"subject\": {sp['subject_hint']}, copied exactly as it appears in the "
                     "prompt (without a leading article). Then give, for each of the following keys, the subject phrase "
                     "rewritten so that it states the value, only adding words and keeping every original word: "
                     + "; ".join(f"\"{value_key(v)}\" (for example \"{sp['examples'][v]}\")" for v in keys) + ".")
        user += " Return JSON {\"prompts\": [" + ", ".join(f"\"{k}\"" for k in props) + "]}."
        out.append({"messages": [{"role": "system", "content": system}, {"role": "user", "content": user}], "schema": schema})
    return out


def check_neutral(attr: str, item: dict) -> tuple[dict | None, str | None]:
    """One response item -> (pair {text, subject, values: {value: value-added text}}, None) or (None, rejection reason)."""
    sp = SPECS[attr]
    text = str(item.get("prompt") or "").strip()
    if not text:
        return None, "empty"
    if not 8 <= len(text.split()) <= 60:
        return None, "length"
    if has_any_word(text, sp["exclude"]):
        return None, "value_word"
    if any(not has_any_word(text, [w]) for w in sp["require"]):
        return None, "no_element"
    out = {"text": text, "subject": None, "values": {}}
    if sp["mode"] == "suffix":
        out["values"] = {v: join_phrase(text, phrase) for v, phrase in sp["values"].items()}
        return out, None
    subj = str(item.get("subject") or "").strip()
    if not subj or text.count(subj) != 1:
        return None, "subject"
    out["subject"] = subj
    for v, heads in sp["values"].items():
        phrase = str(item.get(value_key(v)) or "").strip()
        new = assemble(text, subj, phrase) if check_phrase(subj, phrase, heads) else None
        if new is None or new == text:
            return None, "value_phrase"
        out["values"][v] = new
    return out, None


def parse_neutral(attr: str, responses, themes: list[str] | None = None,
                  seen: set[str] | None = None) -> tuple[list[dict], dict[str, int]]:
    """Responses -> pairs that passed the checks (themes: theme per response) and counts of rejection reasons (seen:
    lowercased texts, used to drop duplicates)."""
    from ...t3.label import coerce_parsed

    seen = set() if seen is None else seen
    out, reasons = [], {}
    for k, resp in enumerate(responses):
        resp = coerce_parsed(resp)
        items = (resp.parsed or {}).get("prompts", []) if resp is not None and isinstance(resp.parsed, dict) else []
        for it in items:
            if not isinstance(it, dict):
                continue
            row, why = check_neutral(attr, it)
            if why is None and row["text"].lower() in seen:
                why = "duplicate"
            if why:
                reasons[why] = reasons.get(why, 0) + 1
                continue
            seen.add(row["text"].lower())
            out.append({**row, "theme": themes[k] if themes else None})
    return out, reasons


def eval_tasks(attrs: list[str] | None = None) -> list[dict]:
    """104 tasks per direction (steering_attr.tasks format). add only; texts are pos (v_b) / neg (v_a) of prompts.json."""
    out = []
    for attr, pairs in DIRECTIONS.items():
        if attrs is not None and attr not in attrs:
            continue
        sp = SPECS[attr]
        for va, vb in pairs:
            t = {"name": task_name(attr, va, vb), "edit": {"family": "component", "pos": vb, "neg": va},
                 "directions": ["add"], "questions": [sp["judge"][vb]], "judge": sp["judge"][vb],
                 "exclude": list(sp["exclude"])}
            if sp.get("locality"):
                t["locality"] = [dict(x) for x in sp["locality"]]
            out.append(t)
    return out


EVAL_SEED0, JUDGE_SEED0 = 100, 1000     # same as tasks.EVAL_SEED0 / JUDGE_SEED0 used by 101


def task_items(attr: str, rows: list[dict], n_eval: int, eval_seeds: int = 2) -> dict[str, dict[str, list[dict]]]:
    """Pairs of an attribute -> per-task prompts.json sets (101 format). The first n_eval pairs are for evaluation
    (eval_seeds images per pair, seed 100 + eval_seeds * i + j as in 101); the rest are for judge validation
    (seed 1000 + i). The two directions of an attribute share texts and seeds with pos and neg swapped."""
    def item(i: int, r: dict, seed: int, va: str, vb: str) -> dict:
        return {"id": f"{attr}-{i:04d}", "text": r["text"], "seed": seed, "source": "llm",
                **({"subject": r["subject"]} if r.get("subject") else {}),
                "pos": r["values"][vb], "neg": r["values"][va], "theme": r.get("theme")}

    out = {}
    for va, vb in DIRECTIONS[attr]:
        ev = [item(i, r, EVAL_SEED0 + eval_seeds * i + j, va, vb) for i, r in enumerate(rows[:n_eval]) for j in range(eval_seeds)]
        jc = [item(n_eval + i, r, JUDGE_SEED0 + i, va, vb) for i, r in enumerate(rows[n_eval:])]
        out[task_name(attr, va, vb)] = {"create": [], "dev": [], "judge_check": jc, "eval": ev}
    return out


def judge_plan(attr: str, items: dict[str, dict]) -> tuple[list[str], list[dict]]:
    """One judge-validation text -> texts to generate [v_a-added text, v_b-added text] and judge_check/manifest.jsonl
    rows (gen = image index). The 104 judge is keyed by image path, so each task gets its own path even for the same
    image."""
    (va, vb), _ = DIRECTIONS[attr]
    t1, t2 = task_name(attr, va, vb), task_name(attr, vb, va)
    x = items[t1]
    rows = []
    for task, pos_i in ((t1, 1), (t2, 0)):
        it = items[task]
        for label, gen in (("pos", pos_i), ("neg", 1 - pos_i)):
            rows.append({"task": task, "label": label, "prompt_id": it["id"], "seed": it["seed"],
                         "text": it["pos"] if label == "pos" else it["neg"], "gen": gen,
                         "image": f"judge_check/{task}/{label}/{it['id']}_{it['seed']}.png",
                         **({"subject": it["subject"]} if it.get("subject") else {})})
    return [x["neg"], x["pos"]], rows


def alpha_tag(a: float | None) -> str:
    """Strength tag as in 103 ("-" for references)."""
    return "-" if a is None else f"a{a:g}"


def plan_item(attr: str, items: dict[str, dict], sets, mults) -> tuple[list[dict], list[dict]]:
    """One text of an attribute -> generation batches [{key, rows, texts}] and manifest rows (same keys as 103
    `plan_rows` + gen = (batch, image index)).

    Batch 0 is direction 1 (v_a -> v_b): 3 references (neutral, v_a-added text, v_b-added text) + steering (set x
    strength). Batch 1 is the steering of direction 2 (v_b -> v_a). Reference images are shared by the two tasks, but
    the 104 judge is keyed by image path, so each task gets its own path."""
    (va, vb), _ = DIRECTIONS[attr]
    t1, t2 = task_name(attr, va, vb), task_name(attr, vb, va)
    x = items[t1]
    steer = [(sel, float(m)) for sel in sets for m in mults]
    batches = [{"key": direction_key(attr, va, vb), "rows": [(None, 1.0)] * 3 + steer,
                "texts": [x["text"], x["neg"], x["pos"]] + [x["text"]] * len(steer)},
               {"key": direction_key(attr, vb, va), "rows": steer, "texts": [x["text"]] * len(steer)}]
    ref = {"none": (0, 0), va: (0, 1), vb: (0, 2)}
    rows = []
    for b, (task, a_val, b_val) in enumerate(((t1, va, vb), (t2, vb, va))):
        it = items[task]
        base = {"task": task, "direction": "add", "set": "eval", "prompt_id": it["id"], "seed": it["seed"],
                "source": it.get("source"), "base_text": it["text"], **({"subject": it["subject"]} if it.get("subject") else {})}
        rows += [{**base, "method": "none", "alpha": None, "text": it["text"], "neg_text": None, "gen": ref["none"]},
                 {**base, "method": "prompt", "alpha": None, "text": it["pos"], "neg_text": None, "gen": ref[b_val]},
                 {**base, "method": "opposite", "alpha": None, "text": it["neg"], "neg_text": None, "gen": ref[a_val]}]
        off = 3 if b == 0 else 0
        rows += [{**base, "method": f"comp_{sel}", "alpha": m, "text": it["text"], "neg_text": None, "gen": (b, off + j)}
                 for j, (sel, m) in enumerate(steer)]
    for r in rows:
        r["image"] = (f"images/{r['set']}/{r['direction']}/{r['task']}/{r['method']}/{alpha_tag(r['alpha'])}/"
                      f"{r['prompt_id']}_{r['seed']}.png")
    return batches, rows


__all__ = ["EVAL_SEED0", "JUDGE_SEED0", "SPECS", "alpha_tag", "assemble", "check_neutral", "check_phrase", "eval_tasks",
           "has_any_word", "join_phrase", "judge_plan", "neutral_requests", "parse_neutral", "plan_item", "task_items", "task_name",
           "value_key"]
