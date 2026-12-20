"""Prompt and question selection for block-role attribution (each stage uses the first n of the same ordering).

Question ids: T2 templates as is ("lighting"), T1 templates as "t1.<q_id>", exploratory free-form questions by config id.
"""
from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path

from ..config import BlockRolesConfig, Config
from ..qa.templates import canonical, q_ids


@dataclass(frozen=True)
class PromptItem:
    id: str
    text: str
    seed: int


def prompts_path(cfg: Config) -> Path:
    brc = cfg.block_roles
    if brc.prompts_file:
        p = Path(brc.prompts_file)
        return p if p.is_absolute() else Path(cfg.data_root) / p
    return Path(cfg.data_root) / "prompts.jsonl"


def load_heldout(path: str | Path) -> list[PromptItem]:
    """The heldout split of prompts.jsonl (sorted by id)."""
    rows: list[PromptItem] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if r.get("split", "heldout") != "heldout":
                continue
            rows.append(PromptItem(id=str(r["id"]), text=str(r["text"]), seed=int(r["seed"])))
    rows.sort(key=lambda p: p.id)
    return rows


def ordered_prompts(cfg: Config) -> list[PromptItem]:
    """All heldout prompts shuffled deterministically by `block_roles.sample_seed`. Each stage takes the first n, so
    smaller runs (untrained AO, checks) are subsets of larger ones."""
    items = load_heldout(prompts_path(cfg))
    random.Random(int(cfg.block_roles.sample_seed)).shuffle(items)
    return items


def select_prompts(cfg: Config, n: int) -> list[PromptItem]:
    items = ordered_prompts(cfg)
    if n > len(items):
        raise ValueError(f"only {len(items)} heldout prompts ({n} requested): {prompts_path(cfg)}")
    return items[:n]


#: Groups for tables/figures (templates and default exploratory questions). Unlisted exploratory questions -> "exploratory"
GROUPS = {
    "main_subject": "semantics", "subject_category": "semantics", "subject_action": "semantics",
    "subject_placement": "composition", "viewpoint": "composition", "num_people": "composition",
    "render_style": "appearance", "lighting": "appearance",
    "background": "location", "indoor_outdoor": "location",
    "subject_color": "color/texture", "dominant_colors": "color/texture", "materials_textures": "color/texture",
    "image_overview": "global", "three_words": "global", "detailed_description": "global",
    "mood": "global", "era": "global",
    "time_of_day": "appearance", "color_temperature": "appearance", "complexity": "appearance", "depth_of_field": "appearance",
    "subject_size": "composition", "foreground": "composition", "left_side": "composition", "object_count": "composition",
}
T1_PREFIX = "t1."


def template_task(qid: str) -> tuple[str, str]:
    """Question id -> (task, q_id). "t1.<q_id>" is T1, everything else T2."""
    return ("t1", qid[len(T1_PREFIX):]) if qid.startswith(T1_PREFIX) else ("t2", qid)


def questions(brc: BlockRolesConfig) -> list[tuple[str, str]]:
    """(id, question text): templates (canonical; checked to be v3 q_ids the AO was trained on), then exploratory questions."""
    out, bad = [], []
    for qid in brc.questions:
        task, q = template_task(qid)
        if q not in q_ids(task, version=3):
            bad.append(qid)
            continue
        out.append((qid, canonical(task, q)))
    if bad:
        raise ValueError(f"block_roles.questions {bad} are not v3 templates. T2: {sorted(q_ids('t2', 3))}, "
                         f"T1: {sorted(T1_PREFIX + q for q in q_ids('t1', 3))}")
    return out + [(qid, str(text).strip()) for qid, text in brc.explore_questions.items()]


def eap_question_ids(brc: BlockRolesConfig) -> set[str]:
    """Questions that get AtP-IG (total effect) = templates. Exploratory questions get only readout, 2x2, direct effect and patching."""
    return set(brc.questions)


def reference_questions(brc: BlockRolesConfig) -> list[tuple[str, str]]:
    """Questions for VLM judging of final images: T2 templates (+ exploratory if include_explore). T1 asks about the prompt, so excluded."""
    keep = {q for q in brc.questions if template_task(q)[0] == "t2"}
    if brc.reference.include_explore:
        keep |= set(brc.explore_questions)
    return [(q, t) for q, t in questions(brc) if q in keep]


def question_group(qid: str) -> str:
    if qid.startswith(T1_PREFIX):
        return "prompt (T1)"
    return GROUPS.get(qid, "exploratory")


def question_kind(brc: BlockRolesConfig, qid: str) -> str:
    if qid in brc.explore_questions:
        return "exploratory (free-form)"
    return "template T1" if qid.startswith(T1_PREFIX) else "template T2"


__all__ = ["GROUPS", "PromptItem", "T1_PREFIX", "eap_question_ids", "load_heldout", "ordered_prompts", "prompts_path",
           "question_group", "question_kind", "questions", "reference_questions", "select_prompts", "template_task"]
