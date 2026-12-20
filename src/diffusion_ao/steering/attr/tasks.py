"""Tasks (attribute, phrases, questions) for 101-104 and how prompts are selected.

All prompts leave the attribute unspecified. Creation prompts come from the training split; dev, judge-check and
eval prompts come from held-out (texts where 96's detect.jsonl does not find the attribute) and COCO captions. The
sets do not overlap. Seeds: dev 0-99, judge-check >= 1000, eval >= 100 (two per prompt). Creation prompts use their
own seed.
"""
from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass, field
from pathlib import Path

#: first seed for judge-check (does not overlap with dev / eval)
JUDGE_SEED0 = 1000
EVAL_SEED0 = 100
DIRECTIONS = ("add", "cancel")   # add = add the attribute, cancel = move an attribute the prompt specifies to the opposite


@dataclass(frozen=True)
class AttrTask:
    name: str
    positive: str                 # phrase appended for add (end of prompt); unused by edit tasks
    negative: str                 # phrase for the opposite value
    questions: tuple[str, ...]    # questions asked to the AO
    judge: str                    # yes / no question for the API VLM ({subject} = the row's subject)
    exclude: tuple[str, ...] = ()  # texts containing these count as specifying the attribute and are dropped
    detect: tuple[str, ...] = ()   # also drop texts where 96's detect.jsonl found the attribute
    # short answers (a+, a-) per question (target and contrast for 107). a- is a string or a tuple of contrasts
    answers: tuple[tuple[str, str | tuple[str, ...]], ...] = ()
    # ---- object attributes (optional)
    edit: tuple[str, str, str | None] | None = None   # (family, positive value, opposite value | None); an LLM rewrites the subject per text
    kinds: tuple[str, ...] = ()                        # allowed subject kinds (edit tasks)
    directions: tuple[str, ...] = DIRECTIONS           # directions run for this task
    keep: tuple[str, ...] = ()                         # task-specific questions added to the keep questions (107)
    locality: tuple[tuple[str, str, tuple[str, ...]], ...] = ()   # (name, description, values) asked together in the judge
    negative_prompt: str | None = None                 # negative prompt for the cancel "prompt" method

    def mentions(self, text: str) -> bool:
        return has_any_word(text, self.exclude)

    def with_positive(self, text: str) -> str:
        return join_phrase(text, self.positive)

    def with_negative(self, text: str) -> str:
        return join_phrase(text, self.negative)

    def pos_of(self, x: dict) -> str:
        """Text with the attribute (pos from prompts.json for edit tasks, otherwise text + positive phrase)."""
        if self.edit is None:
            return self.with_positive(x["text"])
        if not x.get("pos"):
            raise KeyError(f"[{self.name}] {x.get('id')} has no rewritten text (pos)")
        return str(x["pos"])

    def neg_of(self, x: dict) -> str:
        """Text with the opposite value (neg from prompts.json for edit tasks, else the original text)."""
        if self.edit is None:
            return self.with_negative(x["text"])
        return str(x.get("neg") or x["text"])

    def base_text(self, x: dict, direction: str) -> str:
        """Text to steer (the original text for add, the text with the attribute for cancel)."""
        return x["text"] if direction == "add" else self.pos_of(x)

    def cancel_negative_prompt(self) -> str:
        return self.negative_prompt if self.negative_prompt is not None else self.positive.strip(" ,")

    def dirs(self, directions) -> list[str]:
        """The directions run for this task (in the given order)."""
        return [d for d in directions if d in self.directions]


def subject_of(x: dict) -> dict:
    """Subject field added to a row (edit-task texts only; empty otherwise so the row format is unchanged)."""
    return {"subject": x["subject"]} if x.get("subject") else {}


def _answer(x) -> tuple[str, str | tuple[str, ...]]:
    neg = x[1]
    return str(x[0]), (str(neg) if isinstance(neg, str) else tuple(str(n) for n in neg))


def parse_tasks(items: list[dict], names: list[str] | None = None) -> list[AttrTask]:
    out = []
    for t in items:
        ed = t.get("edit")
        out.append(AttrTask(
            name=str(t["name"]), positive=str(t.get("positive") or ""), negative=str(t.get("negative") or ""),
            questions=tuple(t["questions"]), judge=str(t["judge"]), exclude=tuple(t.get("exclude", [])),
            detect=tuple(t.get("detect", [])), answers=tuple(_answer(x) for x in t.get("answers") or []),
            edit=(str(ed["family"]), str(ed["pos"]), ed.get("neg")) if ed else None,
            kinds=tuple(t.get("kinds") or ()), directions=tuple(t.get("directions") or DIRECTIONS),
            keep=tuple(t.get("keep") or ()),
            locality=tuple((str(l["name"]), str(l.get("description", l["name"])), tuple(l["values"]))
                           for l in t.get("locality") or []),
            negative_prompt=t.get("negative_prompt")))
    if names:
        known = {t.name for t in out}
        bad = [n for n in names if n not in known]
        if bad:
            raise ValueError(f"tasks not in steering_attr.tasks: {bad} ({sorted(known)})")
        out = [t for t in out if t.name in names]
    return out


def has_any_word(text: str, words) -> bool:
    """Whether any of words occurs at a word start (case-insensitive; "sun" also matches "sunny")."""
    t = text.lower()
    return any(re.search(r"(?<![a-z0-9])" + re.escape(w.lower()), t) for w in words)


def join_phrase(text: str, phrase: str) -> str:
    """Strip trailing punctuation / whitespace, then append the phrase (", at night" -> "a cat on a sofa, at night")."""
    return text.rstrip().rstrip(".,;:!").rstrip() + phrase


def _read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _ok_text(text: str, max_words: int) -> bool:
    words = text.split()
    return 3 <= len(words) <= max_words


@dataclass
class PromptSets:
    """Prompt sets for one task. Each element is {id, text, seed, source}."""
    create: list[dict] = field(default_factory=list)
    dev: list[dict] = field(default_factory=list)
    judge_check: list[dict] = field(default_factory=list)
    eval: list[dict] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {"create": self.create, "dev": self.dev, "judge_check": self.judge_check, "eval": self.eval}

    @classmethod
    def from_dict(cls, d: dict) -> "PromptSets":
        return cls(**{k: list(d.get(k, [])) for k in ("create", "dev", "judge_check", "eval")})


def _edited(task: AttrTask, rows: list[dict], need: int, annotate, max_factor: int) -> list[dict]:
    """Query the LLM on the shuffled rows from the front and keep up to need texts satisfying the task (with
    subject, pos, neg, kind)."""
    from .edit import edit_for

    out, i, cap = [], 0, min(len(rows), max_factor * need)
    while len(out) < need and i < cap:
        k = min(cap - i, max(2 * (need - len(out)), 16))
        chunk = rows[i:i + k]
        i += k
        for r, ann in zip(chunk, annotate(task.edit[0], [str(r["text"]) for r in chunk])):
            e = edit_for(task, str(r["text"]), ann)
            if e is not None:
                out.append({**r, **e})
    return out


def select_prompts(task: AttrTask, create_pool: list[dict], heldout_pool: list[dict], detect: dict[str, dict],
                   coco_pool: list[dict], *, n_create: int, n_dev: int, n_judge: int, n_eval_heldout: int,
                   n_eval_coco: int, eval_seeds: int, max_words: int, seed: int, annotate=None,
                   max_factor: int = 8) -> PromptSets:
    """Select prompts for one task. Raises ValueError if there are not enough.

    For edit tasks, only texts rewritten by annotate (`edit.Annotator`) after shuffling are kept (up to max_factor
    times the required count is queried per pool).
    """
    rng = random.Random(f"attr/{task.name}/{seed}")

    def usable(rows: list[dict], use_detect: bool) -> list[dict]:
        out = []
        for r in rows:
            text = str(r.get("text") or "")
            if not _ok_text(text, max_words) or task.mentions(text):
                continue
            nsfw = r.get("nsfw_score")
            if nsfw is not None and float(nsfw) >= 0.2:
                continue
            if use_detect and any(k in (detect.get(str(r["id"]), {}).get("found") or {}) for k in task.detect):
                continue
            out.append(r)
        return out

    create = usable([r for r in create_pool if r.get("split", "train") == "train"], False)
    held = usable(heldout_pool, True)
    coco = usable(coco_pool, False)
    if task.edit is not None:
        if annotate is None:
            raise ValueError(f"[{task.name}] edit tasks require annotate (LLM rewriting)")
        for rows in (create, held, coco):
            rng.shuffle(rows)
        create = _edited(task, create, n_create, annotate, max_factor)
        held = _edited(task, held, n_dev + n_judge + n_eval_heldout, annotate, max_factor)
        coco = _edited(task, coco, n_eval_coco, annotate, max_factor)
    need = {"create": (len(create), n_create), "held-out": (len(held), n_dev + n_judge + n_eval_heldout),
            "COCO": (len(coco), n_eval_coco)}
    short = {k: v for k, v in need.items() if v[0] < v[1]}
    if short:
        raise ValueError(f"[{task.name}] not enough prompts that leave the attribute unspecified (have / need): {short}")
    if task.edit is None:
        rng.shuffle(create)
        rng.shuffle(held)
        rng.shuffle(coco)

    def item(r: dict, s: int, source: str) -> dict:
        extra = {k: r[k] for k in ("subject", "pos", "neg", "kind") if k in r}
        return {"id": str(r["id"]), "text": str(r["text"]), "seed": int(s), "source": source, **extra}

    sets = PromptSets()
    sets.create = [item(r, int(r.get("seed", i)), "train") for i, r in enumerate(create[:n_create])]
    sets.dev = [item(r, i, "heldout") for i, r in enumerate(held[:n_dev])]
    sets.judge_check = [item(r, JUDGE_SEED0 + i, "heldout") for i, r in enumerate(held[n_dev:n_dev + n_judge])]
    ev = held[n_dev + n_judge:n_dev + n_judge + n_eval_heldout]
    ev_items = [(r, "heldout") for r in ev] + [(r, "coco") for r in coco[:n_eval_coco]]
    sets.eval = [item(r, EVAL_SEED0 + eval_seeds * i + j, src) for i, (r, src) in enumerate(ev_items)
                 for j in range(eval_seeds)]
    return sets


def load_pools(cfg) -> tuple[list[dict], list[dict], dict[str, dict], list[dict]]:
    """Creation, held-out, detect and COCO pools (COCO ids become coco-<number>)."""
    from ...prompts.public_sets import load_coco_captions

    sa = cfg.steering_attr
    create = _read_jsonl(Path(cfg.data_root) / sa.create_prompts_file)
    held = [r for r in _read_jsonl(Path(cfg.data_root) / sa.heldout_prompts_file) if r.get("split") == "heldout"]
    detect = {str(r["prompt_id"]): r for r in _read_jsonl(Path(cfg.derived_root) / sa.detect_file)}
    coco = [{"id": f"coco-{i:06d}", "text": r["text"]}
            for i, r in enumerate(load_coco_captions(sa.coco_pool_factor * sa.n_eval_coco, seed=sa.seed))]
    return create, held, detect, coco


__all__ = ["AttrTask", "DIRECTIONS", "EVAL_SEED0", "JUDGE_SEED0", "PromptSets", "has_any_word", "join_phrase",
           "load_pools", "parse_tasks", "select_prompts", "subject_of"]
