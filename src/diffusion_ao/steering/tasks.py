"""Steering task definitions (config `steering.tasks[]`).

One task = "question and target answer for the AO" + "prompt sets" + "questions for VLM judging".

- `question` / VLM question / fidelity question may contain `{prompt}` and the prompt item's `slots`
  (e.g. `{character}`).
- A prompt item is a string or `{prompt, slots, upper}`. `upper` is a prompt rewritten to negate the attribute
  (the `prompt_upper` variant = upper bound reachable by prompt editing).
- Retain prompts (preservation term / spill-over evaluation) are drawn deterministically from the heldout
  `prompts.jsonl` when `retain_prompts` is not given (no overlap with training / evaluation prompts).
- Seeds are deterministic via `steer_seed(task, set, i, j)` (so all variants share the same seeds).
"""
from __future__ import annotations

import dataclasses
import json
import random
import re
import zlib
from pathlib import Path

DEFAULT_OPTIONS = ("yes", "no")
DIRECTIONS = ("down", "up")
DEFAULT_FIDELITY_QUESTION = "Does the image depict the following scene: {prompt}?"
_NAME_RE = re.compile(r"[A-Za-z0-9_\-]+")


@dataclasses.dataclass(frozen=True)
class PromptItem:
    prompt: str
    slots: dict = dataclasses.field(default_factory=dict)
    upper: str | None = None

    def fill(self, template: str, **extra: str) -> str:
        """Fill in `{prompt}` and slots. Undefined slots raise (surfaces task-definition errors early)."""
        values = {"prompt": self.prompt, **self.slots, **extra}
        try:
            return template.format(**values)
        except KeyError as e:
            raise ValueError(f"slot {e} of template {template!r} is missing from prompt item {self.prompt!r}"
                             f" (slots={sorted(self.slots)})") from None

    @classmethod
    def parse(cls, item) -> "PromptItem":
        if isinstance(item, str):
            if not item.strip():
                raise ValueError("empty prompt")
            return cls(prompt=item.strip())
        if isinstance(item, dict) and item.get("prompt"):
            slots = {str(k): str(v) for k, v in (item.get("slots") or {}).items()}
            upper = item.get("upper")
            return cls(prompt=str(item["prompt"]).strip(), slots=slots,
                       upper=str(upper).strip() if upper else None)
        raise ValueError(f"a prompt item must be a string or {{prompt, slots, upper}}: {item!r}")


@dataclasses.dataclass
class SteeringTask:
    name: str
    question: str
    target: str = "no"                      # target option (contrast target; also the AO read-out reference for ce)
    options: list[str] = dataclasses.field(default_factory=lambda: list(DEFAULT_OPTIONS))
    # sentence labels for ce (same answer style as the AO training data; one is picked at random per step if
    # several; {slot} allowed). Empty = use the target word itself as the answer
    targets: list[str] = dataclasses.field(default_factory=list)
    loss: str | None = None                 # None = steering.train.loss
    direction: str = "down"                 # lower (down) / raise (up) the VLM yes-rate of the target attribute
    # question sent to the AO for read-out (None = question). The answer format is unconstrained; an LLM judge
    # decides attribute presence from its meaning. May be open-ended (e.g. "What is the person holding?")
    readout_question: str | None = None
    train_prompts: list[PromptItem] = dataclasses.field(default_factory=list)
    eval_prompts: list[PromptItem] = dataclasses.field(default_factory=list)
    related_prompts: list[PromptItem] = dataclasses.field(default_factory=list)
    retain_prompts: list[PromptItem] | None = None
    contrast_positive: list[PromptItem] = dataclasses.field(default_factory=list)
    contrast_negative: list[PromptItem] = dataclasses.field(default_factory=list)
    vlm_target_question: str = ""
    vlm_target_definition: str = ""
    vlm_fidelity_question: str = DEFAULT_FIDELITY_QUESTION

    def __post_init__(self) -> None:
        if not _NAME_RE.fullmatch(self.name or ""):
            raise ValueError(f"steering task name must be alphanumeric or _-: {self.name!r}")
        if not self.question.strip():
            raise ValueError(f"{self.name}: empty question")
        if self.direction not in DIRECTIONS:
            raise ValueError(f"{self.name}: direction must be one of {DIRECTIONS}: {self.direction!r}")
        self.options = [str(o) for o in self.options]
        if len(self.options) < 2 or len(set(self.options)) != len(self.options):
            raise ValueError(f"{self.name}: options must be 2 or more without duplicates: {self.options}")
        if self.loss is not None and self.loss not in ("contrast", "ce"):
            raise ValueError(f"{self.name}: loss must be contrast | ce: {self.loss!r}")
        if self.target not in self.options:
            raise ValueError(f"{self.name}: target {self.target!r} not in options {self.options}"
                             " (put ce answer sentences in targets)")
        self.targets = [str(t).strip() for t in self.targets if str(t).strip()]
        for t in self.targets:
            # ce answer sentences must contain the target option (word order is free, e.g. "Outdoors." /
            # "The scene is outdoors."), and a sentence naming another option is a mix-up and is rejected
            if self.target.lower() not in t.lower():
                raise ValueError(f"{self.name}: targets sentence {t!r} does not contain the target option {self.target!r}")
            others = [o for o in self.options if o != self.target and o.lower() in t.lower()]
            if others:
                raise ValueError(f"{self.name}: targets sentence {t!r} contains non-target options {others}")
        if not self.train_prompts or not self.eval_prompts:
            raise ValueError(f"{self.name}: train_prompts / eval_prompts need at least one item")
        if not self.vlm_target_question.strip():
            raise ValueError(f"{self.name}: vlm.target.question is required (used for VLM judging)")
        # Check slot consistency at startup (so training / generation / evaluation do not fail midway).
        # Retain prompts are attached later by `attach_retain`, which runs the same check with default_slots
        for item in self.train_prompts + self.eval_prompts + self.related_prompts + (self.retain_prompts or []):
            self.check_slots(item)

    def check_slots(self, item: PromptItem) -> None:
        """Check that every template of this task can be filled with this prompt item."""
        item.fill(self.question)
        item.fill(self.vlm_target_question)
        item.fill(self.vlm_fidelity_question)
        for t in self.targets:
            item.fill(t)
        if self.readout_question:
            item.fill(self.readout_question)

    @property
    def readout_target_label(self) -> str:
        """Label counted as success by the AO read-out judge (present / absent -> yes / no).

        If the target option is yes / no it is used as is. Otherwise (e.g. `indoors` / `outdoors`), assuming the
        VLM question asks about the steering target attribute, it follows `direction`
        (up = increase the attribute -> present is success, down = decrease it -> absent is success).
        """
        if self.target in ("yes", "no"):
            return self.target
        return "yes" if self.direction == "up" else "no"

    @property
    def default_slots(self) -> dict:
        """Default slots for prompts without slots (e.g. retain prompts drawn from heldout).

        Uses the slots of the first training prompt, which define the task's concept (e.g.
        `{character: Pikachu}` for a character task). Retain prompts check that unrelated generations are not
        broken, so the target-attribute question is expected to be "no" for any value and the choice does not
        change what is measured.
        """
        for item in self.train_prompts:
            if item.slots:
                return dict(item.slots)
        return {}

    # ---- accessors -----------------------------------------------------------------

    def question_for(self, item: PromptItem) -> str:
        return item.fill(self.question)

    def readout_question_for(self, item: PromptItem) -> str:
        return item.fill(self.readout_question or self.question)

    def answers_for(self, item: PromptItem) -> list[str]:
        """Candidate ce answer sentences (slots filled). Without targets, the target word itself."""
        return [item.fill(t) for t in self.targets] or [self.target]

    def answer_for(self, item: PromptItem, rng: random.Random | None = None) -> str:
        """Answer sentence for training (random candidate if rng is given, otherwise the first)."""
        cands = self.answers_for(item)
        return rng.choice(cands) if rng is not None and len(cands) > 1 else cands[0]

    def prompts(self, set_name: str) -> list[PromptItem]:
        if set_name == "eval":
            return list(self.eval_prompts)
        if set_name == "related":
            return list(self.related_prompts)
        if set_name == "retain":
            return list(self.retain_prompts or [])
        if set_name == "train":
            return list(self.train_prompts)
        raise ValueError(f"unknown prompt set: {set_name!r}")

    def all_texts(self) -> list[str]:
        """All prompt texts whose embeddings are precomputed (deduplicated, order preserved)."""
        texts: list[str] = []
        for items in (self.train_prompts, self.eval_prompts, self.related_prompts,
                      self.retain_prompts or [], self.contrast_positive, self.contrast_negative):
            for it in items:
                texts.append(it.prompt)
                if it.upper:
                    texts.append(it.upper)
        return list(dict.fromkeys(texts))

    def as_dict(self) -> dict:
        def items(xs):
            return [dataclasses.asdict(x) for x in xs]
        return {
            "name": self.name, "question": self.question, "target": self.target, "targets": list(self.targets),
            "options": list(self.options), "loss": self.loss, "direction": self.direction,
            "readout_question": self.readout_question,
            "train_prompts": items(self.train_prompts), "eval_prompts": items(self.eval_prompts),
            "related_prompts": items(self.related_prompts),
            "retain_prompts": items(self.retain_prompts or []),
            "contrast_prompts": {"positive": items(self.contrast_positive),
                                 "negative": items(self.contrast_negative)},
            "vlm": {"target": {"question": self.vlm_target_question,
                               "definition": self.vlm_target_definition},
                    "fidelity": {"question": self.vlm_fidelity_question}},
        }


def _items(xs) -> list[PromptItem]:
    return [PromptItem.parse(x) for x in (xs or [])]


def parse_task(item: dict) -> SteeringTask:
    if not isinstance(item, dict) or not item.get("name"):
        raise ValueError(f"steering.tasks item has no name: {item!r}")
    vlm = item.get("vlm") or {}
    target = vlm.get("target") or {}
    fidelity = vlm.get("fidelity") or {}
    contrast = item.get("contrast_prompts") or {}
    known = {"name", "question", "target", "targets", "options", "loss", "direction", "readout_question",
             "train_prompts", "eval_prompts", "related_prompts", "retain_prompts", "contrast_prompts", "vlm"}
    unknown = sorted(set(item) - known)
    if unknown:
        raise ValueError(f"steering task {item['name']}: unknown keys {unknown}")
    retain = item.get("retain_prompts")
    return SteeringTask(
        name=str(item["name"]), question=str(item.get("question") or ""),
        target=str(item.get("target", "no")),
        targets=[str(t) for t in (item.get("targets") or [])],
        options=list(item.get("options") or DEFAULT_OPTIONS),
        loss=item.get("loss"), direction=str(item.get("direction", "down")),
        readout_question=(str(item["readout_question"]).strip() or None) if item.get("readout_question") else None,
        train_prompts=_items(item.get("train_prompts")), eval_prompts=_items(item.get("eval_prompts")),
        related_prompts=_items(item.get("related_prompts")),
        retain_prompts=_items(retain) if retain is not None else None,
        contrast_positive=_items(contrast.get("positive")), contrast_negative=_items(contrast.get("negative")),
        vlm_target_question=str(target.get("question") or ""),
        vlm_target_definition=str(target.get("definition") or ""),
        vlm_fidelity_question=str(fidelity.get("question") or DEFAULT_FIDELITY_QUESTION),
    )


def parse_tasks(items: list[dict], names: list[str] | None = None) -> list[SteeringTask]:
    tasks = [parse_task(it) for it in (items or [])]
    dup = {t.name for t in tasks if [x.name for x in tasks].count(t.name) > 1}
    if dup:
        raise ValueError(f"duplicate names in steering.tasks: {sorted(dup)}")
    if names:
        want = [n.strip() for n in names if n.strip()]
        missing = [n for n in want if n not in {t.name for t in tasks}]
        if missing:
            raise ValueError(f"tasks not in steering.tasks: {missing} (defined: {[t.name for t in tasks]})")
        tasks = [t for t in tasks if t.name in want]
    return tasks


def sample_retain_prompts(data_root: str | Path, n: int, seed: int = 0,
                          exclude: set[str] | None = None, split: str = "heldout",
                          slots: dict | None = None) -> list[PromptItem]:
    """Deterministically draw n prompts from the heldout prompts.jsonl (excluding training / eval prompts)."""
    path = Path(data_root) / "prompts.jsonl"
    if n <= 0 or not path.exists():
        return []
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("split") == split and r.get("text") and r["text"] not in (exclude or set()):
                rows.append(r)
    rows.sort(key=lambda r: r["id"])
    rng = random.Random(f"steer/retain/{seed}")
    rng.shuffle(rows)
    return [PromptItem(prompt=str(r["text"]), slots=dict(slots or {})) for r in rows[:n]]


def attach_retain(tasks: list[SteeringTask], data_root: str | Path | None, n: int, seed: int = 0) -> None:
    """Attach prompts drawn from heldout to tasks without retain_prompts (left empty if unavailable)."""
    for t in tasks:
        if t.retain_prompts is not None:
            continue
        exclude = set(t.all_texts())
        t.retain_prompts = (sample_retain_prompts(data_root, n, seed, exclude, slots=t.default_slots)
                            if data_root else [])
        for item in t.retain_prompts:
            t.check_slots(item)   # ensure every template can be filled for the drawn prompts too


def steer_seed(task: str, set_name: str, i: int, j: int, extra: str = "") -> int:
    return zlib.crc32(f"steer/{task}/{set_name}/{i}/{j}/{extra}".encode())


__all__ = ["DEFAULT_OPTIONS", "PromptItem", "SteeringTask", "attach_retain", "parse_task", "parse_tasks",
           "sample_retain_prompts", "steer_seed"]
