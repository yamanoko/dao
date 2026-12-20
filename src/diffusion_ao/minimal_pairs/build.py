"""96: build minimal pairs (prompts that differ only in one attribute) from heldout prompts.

1. Detection (LLM, once per prompt): the phrase expressing each attribute (a verbatim substring) and its value, plus the
   subject phrase, noun and kind.
2. Planning (code, deterministic): per attribute, order prompts by `sample_seed` and the attribute id, taking replacement
   candidates before insertion candidates. A prompt is used by at most `max_uses_per_prompt` attributes. Attributes take
   candidates round-robin, one at a time.
3. Phrase writing (LLM, once per pair): for replacement only the new phrase; for insertion two phrases differing only in
   the value, plus the insertion point (the preceding phrase).
4. Assembly and checks (code): sentences are assembled in code (the LLM never writes the full sentence), so the two
   sentences differ only in that phrase. Pairs failing a check go to `rejected.jsonl` with a reason and are replaced by
   the next candidates (up to `max_rounds` rounds).

Outputs `pairs.jsonl`, `detect.jsonl` and `rejected.jsonl` under `<derived_root>/minimal_pairs/<pairs_name>/` (append-only).
Re-running only adds the missing pairs per attribute (rank starts at 0 per attribute; existing rows are never rewritten).

When only subject-attached attributes (v2_obj) are selected, detection asks only for the subject (phrase, noun, one of
the 8 v2 kinds), and the method is `subject` (rewrite the subject phrase into one describing v_a and one describing v_b).
Attributes with too few prompts of a matching subject kind get extra prompts written by the LLM and appended to
`extra_prompts.jsonl` (append-only).
"""
from __future__ import annotations

import json
import logging
import random
import re
import zlib
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol

from ..block_roles.selection import PromptItem, load_heldout
from ..config import Config
from ..io_retry import retry_mkdir, retry_write
from .attributes import ATTRIBUTES, SUBJECT_CATEGORIES, SUBJECT_KINDS_V2, Attribute, attribute

logger = logging.getLogger(__name__)

SUBJECT_ATTRS = ("subject_category", "main_subject")
EXTRA_PROMPTS = "extra_prompts.jsonl"
EXTRA_POOL_FACTOR = 3        # write extra prompts if matching-kind prompts < this factor x target pairs
EXTRA_BATCH = 12             # extra prompts per request
#: irregular plurals (used by count to check that the noun is kept)
IRREGULAR_PLURALS = {"person": "people", "man": "men", "woman": "women", "child": "children", "mouse": "mice",
                     "goose": "geese", "foot": "feet", "tooth": "teeth", "ox": "oxen", "sheep": "sheep", "fish": "fish",
                     "deer": "deer"}
CLIP_MAX_TOKENS = 77         # including BOS / EOS
T5_MAX_TOKENS = 256


# ---- storage ---------------------------------------------------------------------------------


def prompts_path(cfg: Config) -> Path:
    mpc = cfg.minimal_pairs
    if mpc.prompts_file:
        p = Path(mpc.prompts_file)
        return p if p.is_absolute() else Path(cfg.data_root) / p
    return Path(cfg.data_root) / "prompts.jsonl"


def pairs_dir(cfg: Config) -> Path:
    return Path(cfg.derived_root) / "minimal_pairs" / cfg.minimal_pairs.pairs_name


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                logger.warning("skipping malformed line in %s: %s", path, line[:80])
    return out


def append_jsonl(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    retry_mkdir(path.parent)

    def _w() -> None:
        with open(path, "a", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    retry_write(_w, path)


def load_pairs(path: Path) -> list[dict]:
    """pairs.jsonl (first row wins for duplicate pair_id)."""
    seen, out = set(), []
    for r in read_jsonl(path):
        if r["pair_id"] in seen:
            continue
        seen.add(r["pair_id"])
        out.append(r)
    return out


# ---- 1. detection --------------------------------------------------------------------------------

DETECT_SYSTEM = ("You analyze text-to-image prompts. You report which visual attributes a prompt explicitly states, "
                 "quoting the exact words from the prompt. Answer in JSON.")


def _detect_attrs(attrs: list[Attribute]) -> list[Attribute]:
    return [a for a in attrs if a.id not in SUBJECT_ATTRS]


def detect_schema(attrs: list[Attribute]) -> dict:
    ids = [a.id for a in _detect_attrs(attrs)]
    return {
        "type": "object",
        "properties": {
            "found": {"type": "array", "items": {
                "type": "object",
                "properties": {"attribute": {"type": "string", "enum": ids},
                               "phrase": {"type": "string"},
                               "value": {"type": "string"}},
                "required": ["attribute", "phrase", "value"]}},
            "subject": {"type": "object",
                        "properties": {"phrase": {"type": "string"}, "noun": {"type": "string"},
                                       "category": {"type": "string", "enum": [*SUBJECT_CATEGORIES, "other"]}},
                        "required": ["phrase", "noun", "category"]},
        },
        "required": ["found", "subject"],
    }


def detect_messages(text: str, attrs: list[Attribute]) -> list[dict[str, str]]:
    lines = []
    for a in _detect_attrs(attrs):
        lines.append(f"- {a.id}: {a.description}. Values: {', '.join(a.value_names)}")
    user = (
        f'Prompt: "{text}"\n\n'
        "Attributes:\n" + "\n".join(lines) + "\n\n"
        "For each attribute that the prompt explicitly states with a word or phrase, add an item to \"found\":\n"
        "- phrase: the words in the prompt that state it, copied exactly (a contiguous substring of the prompt, "
        "as short as possible while still containing the words that state the value).\n"
        "- value: the closest value from the list, or \"other\" if none fits.\n"
        "Skip attributes that the prompt does not state explicitly; do not guess from the content. "
        "Only report words that state the attribute for the scene or the image as a whole: a word that is part of the "
        "name of an object (e.g. 'kitchen sink', 'night stand', 'snow globe') does not count, and colors of a single "
        "object are not the dominant hue of the image.\n\n"
        "Also give the main subject in \"subject\": phrase = the noun phrase of the main subject copied exactly from "
        "the prompt (including its article and adjectives), noun = its head noun, category = its kind "
        f"({', '.join(SUBJECT_CATEGORIES)}, or other). If there is no clear main subject, use empty strings and other."
    )
    return [{"role": "system", "content": DETECT_SYSTEM}, {"role": "user", "content": user}]


SUBJECT_KIND_HELP = ("person, animal, vehicle, building, food, plant, object (any other physical thing, such as a tool, "
                     "furniture, a container or a toy), or scene (a landscape, place or setting with no single main thing)")


def detect_mode(attrs: list[Attribute]) -> str:
    """"subject" (detect the subject only) if all selected attributes are subject-attached, "v1" if none are; mixing is not allowed."""
    flags = {a.subject_attached for a in attrs}
    if flags == {True}:
        return "subject"
    if flags == {False}:
        return "v1"
    raise ValueError("subject-attached (v2_obj) and v1 attributes cannot share a pairs_name (detection differs)")


def subject_detect_schema() -> dict:
    return {"type": "object",
            "properties": {"subject": {"type": "object",
                                       "properties": {"phrase": {"type": "string"}, "noun": {"type": "string"},
                                                      "category": {"type": "string", "enum": list(SUBJECT_KINDS_V2)}},
                                       "required": ["phrase", "noun", "category"]}},
            "required": ["subject"]}


def subject_detect_messages(text: str) -> list[dict[str, str]]:
    user = (f'Prompt: "{text}"\n\n'
            "Give the main subject of this prompt in \"subject\": phrase = the noun phrase of the main subject copied exactly "
            "from the prompt (including its article and adjectives), noun = its head noun, category = its kind "
            f"({SUBJECT_KIND_HELP}). If there is no clear main subject, use empty strings and scene.")
    return [{"role": "system", "content": DETECT_SYSTEM}, {"role": "user", "content": user}]


def _locate(text: str, phrase: str) -> str | None:
    """The spelling in the source text (case-only differences are mapped to the source spelling); None if absent."""
    phrase = phrase.strip().strip('"').strip()
    if not phrase:
        return None
    if phrase in text:
        return phrase
    i = text.lower().find(phrase.lower())
    return text[i:i + len(phrase)] if i >= 0 else None


def parse_detection(item: PromptItem, parsed: Any, attrs: list[Attribute]) -> dict:
    """LLM detection result -> one detect.jsonl row.

    found[attr] = {"phrase": source spelling or None, "raw": LLM phrase, "value": candidate name or "other"}.
    The attribute counts as present even if the phrase is not in the source (so it is excluded from insertion)."""
    known = {a.id: a for a in _detect_attrs(attrs)}
    found: dict[str, dict] = {}
    for f in (parsed or {}).get("found", []) or []:
        aid = str(f.get("attribute", ""))
        if aid not in known or aid in found:
            continue
        a = known[aid]
        raw = str(f.get("phrase", ""))
        value = str(f.get("value", "")).strip()
        value = a.value(value).name if a.has_value(value) else "other"
        found[aid] = {"phrase": _locate(item.text, raw), "raw": raw, "value": value}
    subj = (parsed or {}).get("subject") or {}
    phrase = _locate(item.text, str(subj.get("phrase", "")))
    cat = str(subj.get("category", "other"))
    subject = {"phrase": phrase, "raw": str(subj.get("phrase", "")), "noun": str(subj.get("noun", "")).strip(),
               "category": cat if cat in SUBJECT_CATEGORIES else "other"}
    return {"prompt_id": item.id, "found": found, "subject": subject}


def parse_subject_detection(item: PromptItem, parsed: Any) -> dict:
    """Subject-only detection -> one detect.jsonl row (found is empty; category is one of the 8 v2 kinds, else scene)."""
    subj = (parsed or {}).get("subject") or {}
    cat = str(subj.get("category", "scene"))
    subject = {"phrase": _locate(item.text, str(subj.get("phrase", ""))), "raw": str(subj.get("phrase", "")),
               "noun": str(subj.get("noun", "")).strip(), "category": cat if cat in SUBJECT_KINDS_V2 else "scene"}
    return {"prompt_id": item.id, "found": {}, "subject": subject, "mode": "subject"}


# ---- 2. planning --------------------------------------------------------------------------------


@dataclass
class Candidate:
    attribute: str
    method: str                  # replace | insert
    source_id: str
    seed: int
    text: str
    value_a: str
    value_b: str                 # empty for main_subject (the LLM picks from the same kind)
    phrase_a: str | None = None  # original phrase for replacement
    noun_a: str | None = None    # subject noun
    category: str | None = None  # subject kind

    @property
    def key(self) -> str:
        return f"{self.attribute}-{self.source_id}"


def _once(text: str, phrase: str | None) -> bool:
    return bool(phrase) and text.count(phrase) == 1


def replace_candidate(attr: Attribute, item: PromptItem, det: dict, seed: int) -> Candidate | None:
    rng = random.Random(f"{seed}:{attr.id}:{item.id}")
    if attr.id in SUBJECT_ATTRS:
        s = det.get("subject") or {}
        if not _once(item.text, s.get("phrase")) or s.get("category") not in SUBJECT_CATEGORIES or not s.get("noun"):
            return None
        if attr.id == "main_subject":
            return Candidate(attr.id, "replace", item.id, item.seed, item.text, s["noun"], "", s["phrase"], s["noun"],
                             s["category"])
        other = [c for c in SUBJECT_CATEGORIES if c != s["category"]]
        return Candidate(attr.id, "replace", item.id, item.seed, item.text, s["category"], rng.choice(other),
                         s["phrase"], s["noun"], s["category"])
    f = (det.get("found") or {}).get(attr.id)
    if not f or f["value"] == "other" or not _once(item.text, f.get("phrase")):
        return None
    other = [v for v in attr.value_names if v != f["value"]]
    return Candidate(attr.id, "replace", item.id, item.seed, item.text, f["value"], rng.choice(other), f["phrase"])


def subject_candidate(attr: Attribute, item: PromptItem, det: dict, seed: int) -> Candidate | None:
    """Subject-attached attributes: prompts whose subject phrase occurs exactly once and whose kind is in attr.subject_kinds."""
    s = det.get("subject") or {}
    if not _once(item.text, s.get("phrase")) or s.get("category") not in attr.subject_kinds or not s.get("noun"):
        return None
    rng = random.Random(f"{seed}:{attr.id}:{item.id}")
    va, vb = rng.sample(attr.value_names, 2)
    return Candidate(attr.id, "subject", item.id, item.seed, item.text, va, vb, s["phrase"], s["noun"], s["category"])


def insert_candidate(attr: Attribute, item: PromptItem, det: dict, seed: int) -> Candidate | None:
    if attr.replace_only or attr.id in (det.get("found") or {}):
        return None
    rng = random.Random(f"{seed}:{attr.id}:{item.id}")
    va, vb = rng.sample(attr.value_names, 2)
    return Candidate(attr.id, "insert", item.id, item.seed, item.text, va, vb)


def candidate_queue(attr: Attribute, items: list[PromptItem], detections: dict[str, dict], seed: int) -> list[Candidate]:
    """Candidate order for an attribute (replacement then insertion, each ordered by seed and attribute id)."""
    out: list[Candidate] = []
    makers = ((("subject", subject_candidate),) if attr.subject_attached
              else (("replace", replace_candidate), ("insert", insert_candidate)))
    for method, make in makers:
        order = sorted((it for it in items if it.id in detections), key=lambda it: it.id)
        random.Random(f"{seed}:{attr.id}:{method}").shuffle(order)
        for it in order:
            c = make(attr, it, detections[it.id], seed)
            if c is not None:
                out.append(c)
    return out


def plan(attrs: list[Attribute], items: list[PromptItem], detections: dict[str, dict], existing: list[dict],
         skip: set[str], n_target: int, max_uses: int, seed: int) -> list[Candidate]:
    """Candidates for the missing pairs (round-robin across attributes). Counts uses by existing pairs; skips keys in skip."""
    uses = Counter(r["source_id"] for r in existing)
    have = Counter(r["attribute"] for r in existing)
    done = {f"{r['attribute']}-{r['source_id']}" for r in existing} | set(skip)
    queues = {a.id: candidate_queue(a, items, detections, seed) for a in attrs}
    pos = {a.id: 0 for a in attrs}
    need = {a.id: max(0, n_target - have[a.id]) for a in attrs}
    out: list[Candidate] = []
    progress = True
    while progress and any(need.values()):
        progress = False
        for a in attrs:
            if need[a.id] <= 0:
                continue
            q = queues[a.id]
            while pos[a.id] < len(q):
                c = q[pos[a.id]]
                pos[a.id] += 1
                if c.key in done or uses[c.source_id] >= max_uses:
                    continue
                out.append(c)
                done.add(c.key)
                uses[c.source_id] += 1
                need[a.id] -= 1
                progress = True
                break
    return out


# ---- 3. phrase writing ----------------------------------------------------------------------------

PHRASE_SYSTEM = ("You make minimal edits to text-to-image prompts so that exactly one visual attribute changes. "
                 "Answer in JSON.")


def _kw(attr: Attribute, value: str) -> str:
    return ", ".join(f'"{k}"' for k in attr.value(value).keywords)


def phrase_request(c: Candidate, max_words: int) -> dict:
    """generate() kwargs for writing the phrases of one pair."""
    attr = attribute(c.attribute)
    if c.attribute in SUBJECT_ATTRS:
        if c.attribute == "main_subject":
            target = (f'a different, common subject of the same kind ({c.category}) — for example a dog becomes a cat, '
                      "a woman becomes a man, a car becomes a bus")
        else:
            target = f'a common subject of the kind "{c.value_b}" instead of a {c.category}'
        user = (f'Prompt: "{c.text}"\n\n'
                f'The main subject of this prompt is the phrase "{c.phrase_a}" (head noun: "{c.noun_a}", kind: '
                f"{c.category}). Write a replacement for exactly this phrase that names {target}, so that only the "
                "subject changes and the rest of the prompt still fits.\n"
                "Rules:\n"
                f'- The new phrase replaces "{c.phrase_a}" verbatim, so it must fit the surrounding words grammatically.\n'
                "- Keep the article and any modifiers that still make sense; change only what names the subject.\n"
                f"- At most {max_words} words.\n"
                "- If this cannot be done naturally, return an empty phrase and noun.\n"
                '- "noun" is the head noun of the new subject and must appear in the new phrase.\n'
                'Return JSON {"phrase": "...", "noun": "..."}.')
        schema = {"type": "object", "properties": {"phrase": {"type": "string"}, "noun": {"type": "string"}},
                  "required": ["phrase", "noun"]}
    elif c.method == "subject":
        noun_rule = ("Keep the head noun and the other words of the original phrase; add or change only the words that "
                     "state the value." if attr.keep_noun else
                     "Keep the other words of the original phrase; the head noun may change only as needed to state the "
                     "value (for example its number, or a word for a young animal).")
        hint = f" It suits {attr.subject_hint}." if attr.subject_hint else ""
        user = (f'Prompt: "{c.text}"\n\n'
                f'The main subject of this prompt is the phrase "{c.phrase_a}" (head noun: "{c.noun_a}", kind: '
                f"{c.category}). The attribute is {attr.description}.{hint} Rewrite exactly this phrase twice: phrase_a "
                f'states "{c.value_a}" and phrase_b states "{c.value_b}". Both replace "{c.phrase_a}" verbatim, and the '
                "two phrases must be identical except for the words that state the value "
                f'(example of such a pair: "{attr.insert_example}").\n'
                "Rules:\n"
                f"- {noun_rule}\n"
                "- Each phrase must fit the surrounding words of the prompt grammatically.\n"
                f"- At most {max_words} words may differ between the two phrases.\n"
                f"- phrase_a must contain one of: {_kw(attr, c.value_a)}. phrase_b must contain one of: "
                f"{_kw(attr, c.value_b)}.\n"
                "- If this subject cannot naturally have this attribute, or the rest of the prompt already states this "
                "attribute, return empty phrases.\n"
                'Return JSON {"phrase_a": "...", "phrase_b": "..."}.')
        schema = {"type": "object", "properties": {"phrase_a": {"type": "string"}, "phrase_b": {"type": "string"}},
                  "required": ["phrase_a", "phrase_b"]}
    elif c.method == "replace":
        user = (f'Prompt: "{c.text}"\n\n'
                f'The phrase "{c.phrase_a}" in this prompt states {attr.description} as "{c.value_a}". '
                f'Write a replacement for exactly this phrase that states "{c.value_b}" instead, so that the prompt '
                "changes only in this attribute.\n"
                "Rules:\n"
                f'- The new phrase replaces "{c.phrase_a}" verbatim, so it must fit the surrounding words grammatically.\n'
                "- Keep it as close to the original phrase as possible: change only the words that state the value.\n"
                f"- At most {max_words} words.\n"
                f"- It must contain one of: {_kw(attr, c.value_b)}.\n"
                "- If the new value cannot be stated naturally by rewriting only this phrase (for example because the "
                "phrase is part of the name of an object), return an empty phrase.\n"
                'Return JSON {"phrase": "..."}.')
        schema = {"type": "object", "properties": {"phrase": {"type": "string"}}, "required": ["phrase"]}
    else:
        user = (f'Prompt: "{c.text}"\n\n'
                f"This prompt does not state {attr.description}. Write two short phrases to insert at the same place "
                f'in the prompt: phrase_a states "{c.value_a}" and phrase_b states "{c.value_b}". The two phrases '
                "must be identical except for the words that state the value "
                f'(example of such a pair: "{attr.insert_example}").\n'
                "Rules:\n"
                "- Each phrase is inserted verbatim right after the anchor; include the leading comma or space it "
                "needs so that the prompt reads naturally.\n"
                "- anchor is an exact substring of the prompt that ends where the phrase is inserted. Choose a natural "
                "place within the first 40 words of the prompt. Use an empty anchor to add the phrase at the end of "
                "the prompt.\n"
                f"- At most {max_words} words each.\n"
                f"- phrase_a must contain one of: {_kw(attr, c.value_a)}. phrase_b must contain one of: "
                f"{_kw(attr, c.value_b)}.\n"
                'Return JSON {"anchor": "...", "phrase_a": "...", "phrase_b": "..."}.')
        schema = {"type": "object", "properties": {"anchor": {"type": "string"}, "phrase_a": {"type": "string"},
                                                   "phrase_b": {"type": "string"}},
                  "required": ["anchor", "phrase_a", "phrase_b"]}
    return {"messages": [{"role": "system", "content": PHRASE_SYSTEM}, {"role": "user", "content": user}],
            "schema": schema}


# ---- 4. assembly and checks --------------------------------------------------------------------------


class TokenCounter(Protocol):
    def clip(self, text: str) -> int: ...       # CLIP token count including BOS / EOS
    def t5(self, text: str) -> int: ...


class HfTokenCounter:
    """Counts tokens with the SD3 CLIP (tokenizer) and T5 (tokenizer_3) tokenizers."""

    def __init__(self, model_id: str) -> None:
        from transformers import AutoTokenizer, CLIPTokenizer

        self._clip = CLIPTokenizer.from_pretrained(model_id, subfolder="tokenizer")
        self._t5 = AutoTokenizer.from_pretrained(model_id, subfolder="tokenizer_3")

    def clip(self, text: str) -> int:
        return len(self._clip(text, truncation=False).input_ids)

    def t5(self, text: str) -> int:
        return len(self._t5(text, truncation=False).input_ids)


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


def _n_words(s: str) -> int:
    """Word count (punctuation-only chunks are not counted)."""
    return len(re.findall(r"[^\W_][\w'’\-]*", s))


def _fix_article(left: str, phrase: str) -> str:
    """Fix the indefinite article (a / an) at the end of left to match the next phrase ("an cheerful" -> "a cheerful")."""
    m = re.search(r"(?:^|\s)(a|an|A|An)\s+$", left)
    word = phrase.lstrip()
    if not m or not word or not word[0].isalpha():
        return left
    want = "an" if word[0].lower() in "aeiou" else "a"
    if m.group(1)[0].isupper():
        want = want.capitalize()
    return left if m.group(1) == want else left[:m.start(1)] + want + left[m.end(1):]


def diff_span(a: str, b: str) -> tuple[list[int], list[int]]:
    """Span where two sentences differ (after removing the common prefix and suffix). Returns ([a_start, a_end], [b_start, b_end])."""
    n = min(len(a), len(b))
    pre = 0
    while pre < n and a[pre] == b[pre]:
        pre += 1
    suf = 0
    while suf < n - pre and a[len(a) - 1 - suf] == b[len(b) - 1 - suf]:
        suf += 1
    return [pre, len(a) - suf], [pre, len(b) - suf]


def _join(left: str, phrase: str, right: str) -> tuple[str, int, int]:
    """left + phrase + right, inserting spaces where words would merge. Returns (sentence, phrase_start, phrase_end)."""
    if left and phrase and left[-1].isalnum() and phrase[0].isalnum():
        phrase = " " + phrase
    if right and phrase and phrase[-1].isalnum() and right[0].isalnum():
        phrase = phrase + " "
    return left + phrase + right, len(left), len(left) + len(phrase)


@dataclass
class Assembled:
    pair: dict | None
    reason: str | None = None
    detail: dict = field(default_factory=dict)


def assemble(c: Candidate, resp: dict, counter: TokenCounter, max_words: int) -> Assembled:
    """Assemble and check a pair from the LLM phrases. On failure returns a reason (kept in rejected.jsonl)."""
    attr = attribute(c.attribute)
    if c.method == "subject":
        return _assemble_subject(c, attr, resp, counter, max_words)
    detail: dict[str, Any] = {"response": resp}
    noun_b = None
    if c.method == "replace":
        phrase_a = c.phrase_a or ""
        phrase_b = str(resp.get("phrase", "")).strip()
        start = c.text.find(phrase_a)
        if start < 0 or not phrase_b:
            return Assembled(None, "llm_declined" if not phrase_b else "phrase_not_found", detail)
        text_a, sa, ea = c.text, start, start + len(phrase_a)
        text_b, sb, eb = _join(_fix_article(c.text[:start], phrase_b), phrase_b, c.text[start + len(phrase_a):])
        if c.attribute in SUBJECT_ATTRS:
            noun_b = str(resp.get("noun", "")).strip()
    else:
        phrase_a = str(resp.get("phrase_a", "")).rstrip()
        phrase_b = str(resp.get("phrase_b", "")).rstrip()
        if not phrase_a.strip() or not phrase_b.strip():
            return Assembled(None, "empty_phrase", detail)
        anchor = str(resp.get("anchor", ""))
        if anchor:
            i = c.text.find(anchor)
            if i < 0:
                return Assembled(None, "anchor_not_found", detail)
            pos = i + len(anchor)
        else:
            pos = len(c.text.rstrip().rstrip(".").rstrip())
        text_a, sa, ea = _join(c.text[:pos], phrase_a, c.text[pos:])
        text_b, sb, eb = _join(c.text[:pos], phrase_b, c.text[pos:])
    pa, pb = text_a[sa:ea].strip(), text_b[sb:eb].strip()
    detail.update({"text_a": text_a, "text_b": text_b})
    if _norm(pa) == _norm(pb) or text_a == text_b:
        return Assembled(None, "same_phrase", detail)
    if max(_n_words(pa), _n_words(pb)) > max_words:
        return Assembled(None, "too_many_words", detail)
    if c.attribute in SUBJECT_ATTRS:
        if not noun_b or noun_b.lower() not in pb.lower():
            return Assembled(None, "noun_not_in_phrase", detail)
        if _norm(noun_b) == _norm(c.noun_a or ""):
            return Assembled(None, "same_subject", detail)
    else:
        if not attr.value(c.value_b).matches(pb) or (c.method == "insert" and not attr.value(c.value_a).matches(pa)):
            return Assembled(None, "value_word_missing", detail)
        if attr.value(c.value_a).matches(pb) or attr.value(c.value_b).matches(pa):
            return Assembled(None, "other_value_word", detail)
    clip = {"a": counter.clip(text_a[:ea]), "b": counter.clip(text_b[:eb])}
    detail["clip_tokens"] = clip
    if max(clip.values()) > CLIP_MAX_TOKENS:
        return Assembled(None, "beyond_clip_77", detail)
    t5 = max(counter.t5(text_a[:ea]), counter.t5(text_b[:eb]))
    if t5 > T5_MAX_TOKENS:
        return Assembled(None, "beyond_t5_256", detail)
    pair = {
        "pair_id": c.key, "attribute": c.attribute, "tier": attr.tier, "group": attr.group, "method": c.method,
        "rank": None, "source_id": c.source_id, "seed": int(c.seed),
        "text_a": text_a, "text_b": text_b,
        "value_a": c.value_a if c.attribute != "main_subject" else (c.noun_a or c.value_a),
        "value_b": c.value_b if c.attribute != "main_subject" else noun_b,
        "phrase_a": pa, "phrase_b": pb,
        "char_span": dict(zip("ab", diff_span(text_a, text_b))), "clip_tokens": clip,
        "question_id": attr.question_id,
    }
    if c.attribute in SUBJECT_ATTRS:
        pair.update({"noun_a": c.noun_a, "noun_b": noun_b, "category_a": c.category,
                     "category_b": c.category if c.attribute == "main_subject" else c.value_b})
    return Assembled(pair, None, detail)


def _noun_forms(noun: str) -> set[str]:
    """Singular and plural forms of a noun (lowercase)."""
    n = noun.strip().lower()
    forms = {n}
    if not n:
        return forms
    if n in IRREGULAR_PLURALS:
        forms.add(IRREGULAR_PLURALS[n])
    forms |= {n + "s", n + "es"}
    if n.endswith("y"):
        forms.add(n[:-1] + "ies")
    if n.endswith("s"):
        forms.add(n[:-1])
    return forms


def _has_noun(phrase: str, noun: str) -> bool:
    p = phrase.lower()
    return any(re.search(r"(?<![a-z0-9])" + re.escape(f) + r"(?![a-z0-9])", p) for f in _noun_forms(noun))


def _assemble_subject(c: Candidate, attr: Attribute, resp: dict, counter: TokenCounter, max_words: int) -> Assembled:
    """Subject-attached attributes: the two sentences with the subject phrase replaced by phrase_a / phrase_b."""
    detail: dict[str, Any] = {"response": resp}
    orig = c.phrase_a or ""
    pa = str(resp.get("phrase_a", "")).strip()
    pb = str(resp.get("phrase_b", "")).strip()
    start = c.text.find(orig)
    if not pa or not pb:
        return Assembled(None, "llm_declined", detail)
    if start < 0:
        return Assembled(None, "phrase_not_found", detail)
    left, right = c.text[:start], c.text[start + len(orig):]
    text_a, sa, ea = _join(_fix_article(left, pa), pa, right)
    text_b, sb, eb = _join(_fix_article(left, pb), pb, right)
    detail.update({"text_a": text_a, "text_b": text_b})
    if _norm(pa) == _norm(pb) or text_a == text_b:
        return Assembled(None, "same_phrase", detail)
    (da0, da1), (db0, db1) = diff_span(pa, pb)
    if max(_n_words(pa[da0:da1]), _n_words(pb[db0:db1])) > max_words:
        return Assembled(None, "too_many_words", detail)
    if attr.keep_noun and not (_has_noun(pa, c.noun_a or "") and _has_noun(pb, c.noun_a or "")):
        return Assembled(None, "noun_not_in_phrase", detail)
    if not attr.value(c.value_a).matches(pa) or not attr.value(c.value_b).matches(pb):
        return Assembled(None, "value_word_missing", detail)
    if attr.value(c.value_a).matches(pb) or attr.value(c.value_b).matches(pa):
        return Assembled(None, "other_value_word", detail)
    clip = {"a": counter.clip(text_a[:ea]), "b": counter.clip(text_b[:eb])}
    detail["clip_tokens"] = clip
    if max(clip.values()) > CLIP_MAX_TOKENS:
        return Assembled(None, "beyond_clip_77", detail)
    if max(counter.t5(text_a[:ea]), counter.t5(text_b[:eb])) > T5_MAX_TOKENS:
        return Assembled(None, "beyond_t5_256", detail)
    pair = {
        "pair_id": c.key, "attribute": c.attribute, "tier": attr.tier, "group": attr.group, "method": c.method,
        "rank": None, "source_id": c.source_id, "seed": int(c.seed), "text_a": text_a, "text_b": text_b,
        "value_a": c.value_a, "value_b": c.value_b, "phrase_a": pa, "phrase_b": pb,
        "char_span": dict(zip("ab", diff_span(text_a, text_b))), "clip_tokens": clip,
        "question_id": attr.question_id, "subject_phrase": orig, "noun_a": c.noun_a, "category_a": c.category,
    }
    return Assembled(pair, None, detail)


# ---- extra prompts (subject-attached attributes) -------------------------------------------------------------

EXTRA_SYSTEM = "You write prompts for a text-to-image model. Answer in JSON."


def extra_seed(prompt_id: str) -> int:
    return zlib.crc32(prompt_id.encode("utf-8")) % (2**31 - 1)


def load_extra_items(out: Path) -> list[PromptItem]:
    """extra_prompts.jsonl (first row wins for duplicate ids; sorted by id)."""
    seen, rows = set(), []
    for r in read_jsonl(out / EXTRA_PROMPTS):
        if r["id"] in seen:
            continue
        seen.add(r["id"])
        rows.append(PromptItem(id=str(r["id"]), text=str(r["text"]), seed=int(r["seed"])))
    rows.sort(key=lambda p: p.id)
    return rows


def extra_needs(attrs: list[Attribute], detections: dict[str, dict], have: dict[str, int], n_target: int) -> dict[str, int]:
    """Extra prompts to write per attribute: max(shortfall of detected matching-kind prompts below
    EXTRA_POOL_FACTOR x n_target, attr.extra_prompts) minus the number already written."""
    out = {}
    for a in attrs:
        if not a.subject_attached:
            continue
        pool = sum(1 for d in detections.values() if (d.get("subject") or {}).get("category") in a.subject_kinds
                   and (d.get("subject") or {}).get("phrase"))
        want = max(a.extra_prompts, EXTRA_POOL_FACTOR * n_target - pool)
        n = max(0, want - have.get(a.id, 0))
        if n:
            out[a.id] = n
    return out


def extra_request(attr: Attribute, batch: int, n: int) -> dict:
    kinds = ", ".join(attr.subject_kinds)
    subject = attr.subject_hint or f"a {kinds.replace(', ', ' or ')}"
    user = (f"Write {n} diverse, natural prompts for a text-to-image model (8 to 30 words each). In every prompt the main "
            f"subject must be {subject}, named with a short noun phrase near the beginning. Use a different subject, "
            "setting and visual style in each prompt (photographs, paintings, illustrations, 3D renders). "
            f"Do not state {attr.description} in any prompt; it will be added later. "
            f"(Batch {batch}: avoid the most obvious subjects if this is not the first batch.)\n"
            'Return JSON {"prompts": ["...", ...]}.')
    schema = {"type": "object", "properties": {"prompts": {"type": "array", "items": {"type": "string"}}},
              "required": ["prompts"]}
    return {"messages": [{"role": "system", "content": EXTRA_SYSTEM}, {"role": "user", "content": user}],
            "schema": schema}


def run_extra_prompts(client, attrs: list[Attribute], detections: dict[str, dict], out: Path, n_target: int,
                      concurrency: int) -> dict[str, int]:
    """Write extra prompts for attributes that need them and append to extra_prompts.jsonl. Returns the count added per attribute."""
    rows = read_jsonl(out / EXTRA_PROMPTS)
    have: dict[str, int] = Counter(r["attribute"] for r in rows)
    batches_done: dict[str, int] = Counter()
    for r in rows:
        batches_done[r["attribute"]] = max(batches_done[r["attribute"]], int(r["batch"]) + 1)
    need = extra_needs(attrs, detections, have, n_target)
    if not need:
        return {}
    plan_ = [(aid, batches_done[aid] + i, min(EXTRA_BATCH, n - i * EXTRA_BATCH))
             for aid, n in need.items() for i in range((n + EXTRA_BATCH - 1) // EXTRA_BATCH)]
    got = client.generate_many([extra_request(attribute(aid), b, k) for aid, b, k in plan_],
                               max_concurrency=concurrency, desc="96 extra prompts")
    texts_seen = {r["text"].strip().lower() for r in rows}
    added: dict[str, int] = Counter()
    new_rows = []
    for (aid, b, k), r in zip(plan_, got):
        if r is None or not isinstance(r.parsed, dict):
            continue
        for j, t in enumerate([str(x).strip() for x in (r.parsed.get("prompts") or [])][:k]):
            if not t or t.lower() in texts_seen:
                continue
            texts_seen.add(t.lower())
            pid = f"x-{aid}-{b:02d}-{j:02d}"
            new_rows.append({"id": pid, "text": t, "seed": extra_seed(pid), "split": "extra", "source": "llm_extra",
                             "attribute": aid, "batch": b})
            added[aid] += 1
    append_jsonl(out / EXTRA_PROMPTS, new_rows)
    return dict(added)


# ---- main -----------------------------------------------------------------------------------


@dataclass
class BuildStats:
    detected_new: int = 0
    accepted: Counter = field(default_factory=Counter)
    rejected: Counter = field(default_factory=Counter)
    failed_llm: int = 0
    rounds: int = 0


def run_detection(client, items: list[PromptItem], out: Path, concurrency: int, mode: str = "v1") -> int:
    """Detect only prompts not yet detected and append to detect.jsonl. Returns the number newly detected.

    mode v1: always detect all v1 attributes regardless of the selection (identical requests share the API cache).
    mode subject: ask only for the subject (phrase, noun, one of the 8 v2 kinds)."""
    attrs = list(ATTRIBUTES)
    have = {r["prompt_id"] for r in read_jsonl(out / "detect.jsonl")}
    todo = [it for it in items if it.id not in have]
    if not todo:
        return 0
    if mode == "subject":
        schema = subject_detect_schema()
        reqs = [{"messages": subject_detect_messages(it.text), "schema": schema} for it in todo]
    else:
        schema = detect_schema(attrs)
        reqs = [{"messages": detect_messages(it.text, attrs), "schema": schema} for it in todo]
    got = client.generate_many(reqs, max_concurrency=concurrency, desc="96 detect")
    rows = [parse_subject_detection(it, r.parsed) if mode == "subject" else parse_detection(it, r.parsed, attrs)
            for it, r in zip(todo, got) if r is not None]
    append_jsonl(out / "detect.jsonl", rows)
    if len(rows) < len(todo):
        logger.warning("[96] detection failed for %d prompts (re-run to resume)", len(todo) - len(rows))
    return len(rows)


def build_pairs(client, items: list[PromptItem], attrs: list[Attribute], out: Path, counter: TokenCounter,
                n_target: int, max_uses: int, max_words: int, seed: int, max_rounds: int, concurrency: int,
                stats: BuildStats | None = None) -> BuildStats:
    """Build the missing pairs and append to pairs.jsonl / rejected.jsonl (append-only)."""
    stats = stats or BuildStats()
    detections = {r["prompt_id"]: r for r in read_jsonl(out / "detect.jsonl")}
    for _round in range(max_rounds):
        existing = load_pairs(out / "pairs.jsonl")
        skip = {r["key"] for r in read_jsonl(out / "rejected.jsonl")}
        cands = plan(attrs, items, detections, existing, skip, n_target, max_uses, seed)
        if not cands:
            break
        stats.rounds += 1
        logger.info("[96] round %d: %d candidates (filling per-attribute shortfall)", stats.rounds, len(cands))
        got = client.generate_many([phrase_request(c, max_words) for c in cands], max_concurrency=concurrency,
                                   desc=f"96 phrases r{stats.rounds}")
        have = Counter(r["attribute"] for r in existing)
        accepted, rejected = [], []
        for c, r in zip(cands, got):
            if r is None or not isinstance(r.parsed, dict):
                stats.failed_llm += 1
                continue
            res = assemble(c, r.parsed, counter, max_words)
            if res.pair is None:
                rejected.append({"key": c.key, "reason": res.reason, "candidate": asdict(c), **res.detail})
                stats.rejected[(c.attribute, res.reason)] += 1
                continue
            res.pair["rank"] = have[c.attribute]
            have[c.attribute] += 1
            accepted.append(res.pair)
            stats.accepted[(c.attribute, c.method)] += 1
        append_jsonl(out / "pairs.jsonl", accepted)
        append_jsonl(out / "rejected.jsonl", rejected)
        if not rejected and stats.failed_llm == 0:
            break
    return stats


def heldout_items(cfg: Config) -> list[PromptItem]:
    return load_heldout(prompts_path(cfg))


__all__ = ["Assembled", "BuildStats", "Candidate", "EXTRA_PROMPTS", "HfTokenCounter", "SUBJECT_ATTRS", "append_jsonl",
           "assemble", "build_pairs", "candidate_queue", "detect_messages", "detect_mode", "detect_schema", "extra_needs",
           "extra_request", "heldout_items", "insert_candidate", "load_extra_items", "load_pairs", "pairs_dir",
           "parse_detection", "parse_subject_detection", "phrase_request", "plan", "prompts_path", "read_jsonl",
           "replace_candidate", "run_detection", "run_extra_prompts", "subject_candidate", "subject_detect_messages",
           "subject_detect_schema"]
