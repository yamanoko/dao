"""Template QA v2 Stage B: question synthesis from agreed facts, and the distribution balancer.

Questions and gold answers are synthesized **programmatically** here (no API; as in GQA/CLEVR, the gold is
determined uniquely and mechanically from the extracted facts). A greedy balancer picks which synthesized
candidates to keep:

  score = (total count of the q_id, count of (q_id, key, answer), stable hash), ascending

The first term limits imbalance across q_ids, the second limits answer imbalance. yes/no questions move
toward 50:50 per parameter (object name, category), and choice/count questions favor rare answers.
The goal is to ensure, through the distribution, that answers cannot be inferred from the question text
alone (no way to score other than reading the activation). Statistics are initialized from existing rows,
so append runs also move toward overall balance.
"""
from __future__ import annotations

import json
import logging
import zlib
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

from .extract_v2 import (
    ACTION_VOCAB,
    MAX_COUNT,
    PRESENCE_CATEGORIES,
    RELATION_VOCAB,
    SCENE_GROUP_OF,
    SCENE_VOCAB,
    MergedScene,
    MergedSemantics,
    PromptFacts,
)
from .templates import CANONICAL
from .templates import canonical as v1_canonical
from .templates_v2 import canonical_question, is_v2_q_id

logger = logging.getLogger(__name__)

# v1 q_ids also used in v2 generation (question text and paraphrases reuse the v1 assets)
V1_REUSED = {"t1": ("subject_category",), "t2": ("indoor_outdoor", "render_style")}

# extraction enum -> canonical answer form
STYLE_ANSWER = {"photograph": "photograph", "painting": "painting",
                "illustration": "illustration", "3d_render": "3d render",
                "other": "something else"}
SUBJECT_ANSWER = {c: c for c in ("person", "animal", "plant", "food", "object",
                                 "vehicle", "building", "landscape")}
SUBJECT_ANSWER["abstract"] = "something abstract"
SETTING_ANSWER = {"indoors": "indoors", "outdoors": "outdoors"}

# Seed vocabulary for bootstrapping negative candidates (name, plural, category).
# It grows from extraction results and existing rows' slots
SEED_VOCAB: tuple[tuple[str, str, str], ...] = (
    ("person", "people", "person"),
    ("dog", "dogs", "animal"), ("cat", "cats", "animal"), ("horse", "horses", "animal"),
    ("bird", "birds", "animal"), ("fish", "fish", "animal"), ("cow", "cows", "animal"),
    ("sheep", "sheep", "animal"), ("elephant", "elephants", "animal"),
    ("lion", "lions", "animal"), ("rabbit", "rabbits", "animal"),
    ("bear", "bears", "animal"), ("monkey", "monkeys", "animal"),
    ("deer", "deer", "animal"), ("duck", "ducks", "animal"),
    ("butterfly", "butterflies", "animal"),
    ("tree", "trees", "plant"), ("flower", "flowers", "plant"),
    ("cactus", "cacti", "plant"), ("rose", "roses", "plant"), ("bush", "bushes", "plant"),
    ("apple", "apples", "food"), ("banana", "bananas", "food"),
    ("pizza", "pizzas", "food"), ("cake", "cakes", "food"), ("bread", "loaves of bread", "food"),
    ("sandwich", "sandwiches", "food"), ("egg", "eggs", "food"),
    ("car", "cars", "vehicle"), ("bicycle", "bicycles", "vehicle"),
    ("motorcycle", "motorcycles", "vehicle"), ("bus", "buses", "vehicle"),
    ("truck", "trucks", "vehicle"), ("boat", "boats", "vehicle"),
    ("airplane", "airplanes", "vehicle"), ("train", "trains", "vehicle"),
    ("house", "houses", "building"), ("church", "churches", "building"),
    ("castle", "castles", "building"), ("skyscraper", "skyscrapers", "building"),
    ("bridge", "bridges", "building"), ("lighthouse", "lighthouses", "building"),
    ("chair", "chairs", "furniture"), ("table", "tables", "furniture"),
    ("sofa", "sofas", "furniture"), ("bed", "beds", "furniture"),
    ("bench", "benches", "furniture"),
    ("laptop", "laptops", "electronics"), ("phone", "phones", "electronics"),
    ("television", "televisions", "electronics"), ("camera", "cameras", "electronics"),
    ("umbrella", "umbrellas", "other"), ("book", "books", "other"),
    ("clock", "clocks", "other"), ("balloon", "balloons", "other"),
)

_H_RANK = {"left": 0, "center": 1, "right": 2}
_V_RANK = {"top": 0, "middle": 1, "bottom": 2}


def _stable(s: str) -> int:
    return zlib.crc32(s.encode("utf-8"))


def article_for(name: str) -> str:
    return "an" if name[:1] in "aeiou" else "a"


def _slots(**kw: str) -> tuple[tuple[str, str], ...]:
    return tuple(sorted(kw.items()))


def _stats_key_from_slots(d: Mapping) -> str:
    """Parameter key for the balancer's (q_id, key, answer) statistics.

    relation takes priority so relation_verify yes/no is balanced per relation word (keying by object would
    balance per partner object and could not prevent e.g. "wearing" skewing to yes).
    Rows of other q_ids have no relation / subject slot, so their behavior is unchanged.
    """
    return (d.get("relation") or d.get("object") or d.get("category")
            or d.get("objects_a") or d.get("subject") or "")


@dataclass(frozen=True)
class Candidate:
    """A synthesized question candidate (the balancer decides whether it is kept).

    - slots: values filled into the question frame + auxiliary info for statistics/vocabulary reuse (category, ...)
    - group: group of mutually exclusive candidates within a prompt (e.g. reversed pairs).
      At most one question is kept per group
    - verify_labels: if non-empty, absence must be verified on the image before keeping. Kept only if every
      label is confirmed absent (one label like "any dogs" for negatives; several for choice questions,
      confirming the distractors do not actually occur)
    """

    task: str
    q_id: str
    slots: tuple[tuple[str, str], ...]
    answer: str
    group: str = ""
    verify_labels: tuple[str, ...] = ()

    @property
    def verify_label(self) -> str | None:
        """Backward-compatible single-label accessor. Also usable to check whether verification is needed."""
        return self.verify_labels[0] if self.verify_labels else None

    def slots_dict(self) -> dict[str, str]:
        return dict(self.slots)

    def pair_key(self) -> tuple[str, str]:
        """Deduplication key against existing rows (q_id + JSON of slots)."""
        return self.q_id, json.dumps(self.slots_dict(), sort_keys=True)

    def stats_key(self) -> str:
        return _stats_key_from_slots(self.slots_dict())


def row_pair_key(row: Mapping) -> tuple[str, str]:
    """(q_id, slots) key of an existing QA row. Same form as Candidate.pair_key."""
    return (row.get("q_id") or "",
            json.dumps(dict(row.get("slots") or {}), sort_keys=True))


class VocabPool:
    """Object vocabulary for negatives and distractors. name -> (plural, category).

    Built from the seed vocabulary + slots of existing v2 rows + this run's extraction results. Enumerated
    deterministically within a run (sorted by name + stable-hash order).
    """

    def __init__(self) -> None:
        self._entries: dict[str, tuple[str, str]] = {}
        self._sorted: list[tuple[str, str, str]] | None = None
        for name, plural, category in SEED_VOCAB:
            self.add(name, plural, category)

    def add(self, name: str, plural: str | None, category: str | None) -> None:
        name = " ".join(str(name or "").lower().split())
        if not name or not category:
            return
        if name not in self._entries:
            self._entries[name] = (plural or name + "s", category)
            self._sorted = None

    def add_from_rows(self, rows: Iterable[Mapping]) -> None:
        for r in rows:
            s = r.get("slots") or {}
            if isinstance(s, dict) and s.get("object"):
                self.add(s["object"], s.get("plural"), s.get("category"))

    def add_from_objects(self, objects: Iterable[Mapping]) -> None:
        for o in objects:
            self.add(o.get("name"), o.get("plural"), o.get("category"))

    def entries(self) -> list[tuple[str, str, str]]:
        # cached: re-sorting tens of thousands of words for each of 100k prompts would make synthesis take hours
        if self._sorted is None:
            self._sorted = [(n, p, c) for n, (p, c) in sorted(self._entries.items())]
        return self._sorted

    def animal_names(self) -> list[str]:
        return [n for n, _, c in self.entries() if c == "animal"]


# ------------------------------------------------------------------------ balancer


class BalanceStats:
    """Global (q_id, parameter, answer) count statistics and greedy selection. Initialized from existing rows."""

    def __init__(self, existing_rows: Iterable[Mapping] = ()) -> None:
        self.per_qid: Counter[tuple[str, str]] = Counter()
        self.per_qid_answer: Counter[tuple[str, str, str]] = Counter()
        self.per_answer: Counter[tuple[str, str, str, str]] = Counter()
        for r in existing_rows:
            if r.get("kind") != "template" or not r.get("q_id") or "slots" not in r:
                continue  # count only v2-generated rows (which have slots)
            key = _stats_key_from_slots(dict(r.get("slots") or {}))
            answer = " ".join(str(r.get("answer_free", "")).lower().split())
            self.per_qid[(r["task"], r["q_id"])] += 1
            self.per_qid_answer[(r["task"], r["q_id"], answer)] += 1
            self.per_answer[(r["task"], r["q_id"], key, answer)] += 1

    def add(self, c: Candidate) -> None:
        self.per_qid[(c.task, c.q_id)] += 1
        self.per_qid_answer[(c.task, c.q_id, c.answer)] += 1
        self.per_answer[(c.task, c.q_id, c.stats_key(), c.answer)] += 1

    def remove(self, c: Candidate) -> None:
        """Undo a candidate dropped by verification (keeps statistics consistent with actual rows)."""
        self.per_qid[(c.task, c.q_id)] -= 1
        self.per_qid_answer[(c.task, c.q_id, c.answer)] -= 1
        self.per_answer[(c.task, c.q_id, c.stats_key(), c.answer)] -= 1

    def yes_surplus(self, task: str, q_id: str, key: str) -> int:
        """yes count - no count. Positive means the parameter needs more negatives (no)."""
        return (self.per_answer[(task, q_id, key, "yes")]
                - self.per_answer[(task, q_id, key, "no")])

    def _score(self, pid: str, c: Candidate) -> tuple[int, int, int, int]:
        # Without the second term (global q_id x answer count), negatives pile up when yes candidates
        # are scarce and the overall yes:no ratio skews. If an answer is globally overrepresented,
        # all candidates with that answer become less likely to be picked
        return (self.per_qid[(c.task, c.q_id)],
                self.per_qid_answer[(c.task, c.q_id, c.answer)],
                self.per_answer[(c.task, c.q_id, c.stats_key(), c.answer)],
                _stable(f"{pid}:{c.q_id}:{c.stats_key()}:{c.answer}"))

    def pick(
        self,
        pid: str,
        candidates: Sequence[Candidate],
        n: int,
        existing_pairs: set[tuple[str, str]] = frozenset(),
        per_qid_cap: int = 2,
    ) -> list[Candidate]:
        """Greedily pick the candidates for one prompt (deterministically, updating the statistics).

        - never picks a (q_id, slots) already in existing rows (deduplication for append runs)
        - at most per_qid_cap questions per q_id per prompt / at most one per group
        """
        remaining = [c for c in candidates if c.pair_key() not in existing_pairs]
        picked: list[Candidate] = []
        used_pairs = set(existing_pairs)
        qid_used: Counter[str] = Counter()
        for pair in existing_pairs:
            qid_used[pair[0]] += 1  # existing rows count toward the per-prompt cap
        groups_used: set[str] = set()
        while len(picked) < max(n, 0) and remaining:
            eligible = [c for c in remaining
                        if qid_used[c.q_id] < per_qid_cap
                        and (not c.group or c.group not in groups_used)]
            if not eligible:
                break
            best = min(eligible, key=lambda c: self._score(pid, c))
            self.add(best)
            picked.append(best)
            used_pairs.add(best.pair_key())
            qid_used[best.q_id] += 1
            if best.group:
                groups_used.add(best.group)
            remaining = [c for c in remaining
                         if c is not best and c.pair_key() not in used_pairs]
        return picked


# ------------------------------------------------------------------- candidate synthesis (T2)


# Max vocabulary entries scanned per prompt when choosing negatives. Sorting the whole vocabulary (tens of
# thousands of words) every time would make synthesis take hours, so only a fixed window whose start shifts
# per prompt is scanned (within the window: yes-surplus parameters first, then stable-hash order)
_NEGATIVE_SCAN_LIMIT = 512


def _presence_negatives(
    pid: str, task: str, q_id: str, vocab: VocabPool, stats: BalanceStats,
    banned_names: set[str], max_candidates: int,
    exclude=None,
) -> list[Candidate]:
    """Negative candidates for object_presence / prompt_mentions.

    Parameters with a yes surplus come first (toward 50:50), the rest in stable-hash order.
    `exclude(name, plural, category)` is an extra exclusion applied only to scanned words (T1 category
    exclusivity and text matching; applying it to the whole vocabulary would grow synthesis linearly).
    """
    entries = vocab.entries()
    if not entries:
        return []
    start = _stable(f"{pid}:neg") % len(entries)
    window: list[tuple[str, str, str]] = []
    for i in range(min(len(entries), _NEGATIVE_SCAN_LIMIT)):
        name, plural, category = entries[(start + i) % len(entries)]
        if name in banned_names or plural in banned_names:
            continue
        if exclude is not None and exclude(name, plural, category):
            continue
        window.append((name, plural, category))
        if len(window) >= max_candidates * 8:
            break
    window.sort(key=lambda e: (-stats.yes_surplus(task, q_id, e[0]),
                               _stable(f"{pid}:neg:{e[0]}")))
    out = []
    for name, plural, category in window[:max_candidates]:
        out.append(Candidate(
            task, q_id,
            _slots(object=name, a_object=f"{article_for(name)} {name}",
                   plural=plural, category=category),
            "no",
            verify_labels=(f"any {plural}",) if task == "t2" else ()))
    return out


def t2_candidates(
    pid: str, merged: MergedScene, vocab: VocabPool, stats: BalanceStats,
    max_negatives: int = 6,
    semantics: MergedSemantics | None = None,
) -> list[Candidate]:
    """Synthesize all question candidates whose preconditions are met by the agreed scene facts.

    object_count / object_position / time_of_day are not synthesized (their answers follow the image prior
    and can be guessed). Instead, action / relation_verify / scene_type are synthesized from the semantic
    extraction (semantics).
    """
    out: list[Candidate] = []

    for o in merged.objects:
        name, plural = o["name"], o["plural"]
        obj_slots = _slots(object=name, a_object=f"{article_for(name)} {name}",
                           plural=plural, category=o["category"])
        out.append(Candidate("t2", "object_presence", obj_slots, "yes"))
        if o["count"] == 1 and o["color"] is not None:
            out.append(Candidate("t2", "object_color", _slots(object=name), o["color"]))
        if o["category"] == "person" and o["hair_color"] is not None:
            out.append(Candidate("t2", "hair_color", _slots(), o["hair_color"]))

    # object-pair questions (both directions are candidates; group keeps one; the balancer decides which)
    uniques = [o for o in merged.objects if o["count"] == 1]
    for i, a in enumerate(uniques):
        for b in uniques[i + 1:]:
            pair = "|".join(sorted((a["name"], b["name"])))
            if (a["h_position"] and b["h_position"]
                    and a["h_position"] != b["h_position"]):
                first_is_left = _H_RANK[a["h_position"]] < _H_RANK[b["h_position"]]
                for x, y, ans in ((a, b, "left" if first_is_left else "right"),
                                  (b, a, "right" if first_is_left else "left")):
                    out.append(Candidate(
                        "t2", "relative_position_h",
                        _slots(object_a=x["name"], object_b=y["name"]), ans,
                        group=f"relh:{pair}"))
            if (a["v_position"] and b["v_position"]
                    and a["v_position"] != b["v_position"]):
                first_is_above = _V_RANK[a["v_position"]] < _V_RANK[b["v_position"]]
                for x, y, ans in ((a, b, "above" if first_is_above else "below"),
                                  (b, a, "below" if first_is_above else "above")):
                    out.append(Candidate(
                        "t2", "relative_position_v",
                        _slots(object_a=x["name"], object_b=y["name"]), ans,
                        group=f"relv:{pair}"))
    counted = [o for o in merged.objects if o["count"] is not None]
    for i, a in enumerate(counted):
        for b in counted[i + 1:]:
            if a["count"] == b["count"]:
                continue  # "equal" would be a rare answer, so ask binary questions only for pairs with different counts
            pair = "|".join(sorted((a["name"], b["name"])))
            for x, y in ((a, b), (b, a)):
                out.append(Candidate(
                    "t2", "count_comparison",
                    _slots(objects_a=x["plural"], objects_b=y["plural"],
                           object_a=x["name"], object_b=y["name"]),
                    "yes" if x["count"] > y["count"] else "no",
                    group=f"cmp:{pair}"))

    # category presence (positives = agreed categories / negatives = categories neither pass listed; needs verification)
    for cat in sorted(merged.categories & set(PRESENCE_CATEGORIES)):
        out.append(Candidate("t2", "category_presence", _slots(category=cat), "yes"))
    for cat in sorted(set(PRESENCE_CATEGORIES) - set(merged.union_by_category)):
        out.append(Candidate("t2", "category_presence", _slots(category=cat), "no",
                             verify_labels=(f"any {cat}",)))

    # animal species (only when there is exactly one species; options = gold + 3 distractors, deterministic)
    union_animals = merged.union_by_category.get("animal", set())
    consensus_animals = [o for o in merged.objects if o["category"] == "animal"]
    if len(union_animals) == 1 and len(consensus_animals) == 1:
        name = consensus_animals[0]["name"]
        distractors = [n for n in vocab.animal_names() if n != name]
        distractors.sort(key=lambda n: _stable(f"{pid}:dis:{n}"))
        options = [name] + distractors[:3]
        if len(options) >= 3:
            options.sort(key=lambda n: _stable(f"{pid}:opt:{n}"))
            listing = ", ".join(f"{article_for(n)} {n}" for n in options[:-1])
            listing += f", or {article_for(options[-1])} {options[-1]}"
            out.append(Candidate("t2", "animal_species",
                                 _slots(options=listing, object=name), name))

    # global attributes (only agreed ones)
    if merged.sky is not None:
        out.append(Candidate("t2", "sky_condition", _slots(), merged.sky))
    if merged.setting is not None:
        out.append(Candidate("t2", "indoor_outdoor", _slots(), SETTING_ANSWER[merged.setting]))
    if merged.style is not None:
        out.append(Candidate("t2", "render_style", _slots(), STYLE_ANSWER[merged.style]))

    if semantics is not None:
        out += _semantic_candidates(pid, semantics)

    out += _presence_negatives(pid, "t2", "object_presence", vocab, stats,
                               merged.union_names, max_negatives)
    return out


# Relation words for relation negatives. "next to" is positive-only because contact/proximity judgments
# disagree (is a held object also "next to"?); negatives use only the 3 physically exclusive words
_REL_FALSE_SPATIAL = ("on top of", "inside", "under")
_REL_AGENTIVE = ("holding", "wearing", "riding")
# relations implied by a true relation (riding implies on top of); excluded from negatives
_REL_IMPLIED = {"riding": ("on top of",)}


def _semantic_candidates(pid: str, sem: MergedSemantics) -> list[Candidate]:
    """Synthesize action / relation_verify / scene_type candidates from the agreed semantic facts.

    Distractors and negatives are chosen only from outside **the union of both passes**, and are kept only
    after verifying on the image that they do not occur (verify_labels). scene_type distractors come from a
    mutually exclusive group, so they need no verification.
    """
    out: list[Candidate] = []

    # actions (4-way MC; the subject is unique in the image by the extraction prompt's constraint)
    for subject, action in sem.actions:
        banned = sem.union_actions.get(subject, set())
        distractors = [a for a in ACTION_VOCAB if a != action and a not in banned]
        distractors.sort(key=lambda a: _stable(f"{pid}:actdis:{subject}:{a}"))
        options = [action] + distractors[:3]
        if len(options) < 4:
            continue
        options.sort(key=lambda a: _stable(f"{pid}:actopt:{subject}:{a}"))
        listing = ", ".join(options[:-1]) + f", or {options[-1]}"
        out.append(Candidate(
            "t2", "action", _slots(subject=subject, options=listing), action,
            group=f"act:{subject}",
            verify_labels=tuple(f"{article_for(subject)} {subject} {a}"
                                for a in options if a != action)))

    # physical relations between objects (yes/no; one question per pair = group)
    for subject, relation, obj in sem.relations:
        pair = f"{subject}|{obj}"
        out.append(Candidate(
            "t2", "relation_verify",
            _slots(subject=subject, relation=relation, object=obj), "yes",
            group=f"rel:{pair}"))
        banned = set(sem.union_relations.get((subject, obj), ()))
        for b in sorted(banned):
            banned.update(_REL_IMPLIED.get(b, ()))
        pool = list(_REL_FALSE_SPATIAL)
        if banned & set(_REL_AGENTIVE):
            # allow agentive negatives only if the pair has an agentive relation (= the subject is a person/animal)
            pool += list(_REL_AGENTIVE)
        false_rels = [r for r in pool if r not in banned]
        false_rels.sort(key=lambda r: _stable(f"{pid}:reldis:{pair}:{r}"))
        for r in false_rels[:2]:
            out.append(Candidate(
                "t2", "relation_verify",
                _slots(subject=subject, relation=r, object=obj), "no",
                group=f"rel:{pair}",
                verify_labels=(
                    f"{article_for(subject)} {subject} {r} {article_for(obj)} {obj}",)))

    # location (4-way MC; distractors are from another group and listed by neither pass)
    if sem.scene is not None:
        truth = sem.scene
        pool = [s for s in SCENE_VOCAB
                if SCENE_GROUP_OF[s] != SCENE_GROUP_OF[truth]
                and s not in sem.union_scenes]
        pool.sort(key=lambda s: _stable(f"{pid}:scndis:{s}"))
        options = [truth] + pool[:3]
        if len(options) == 4:
            options.sort(key=lambda s: _stable(f"{pid}:scnopt:{s}"))
            listing = ", ".join(f"{article_for(s)} {s}" for s in options[:-1])
            listing += f", or {article_for(options[-1])} {options[-1]}"
            out.append(Candidate("t2", "scene_type", _slots(options=listing), truth))
    return out


# ------------------------------------------------------------------- candidate synthesis (T1)


def t1_candidates(
    pid: str, prompt_text: str, facts: PromptFacts, vocab: VocabPool,
    stats: BalanceStats, max_negatives: int = 6,
) -> list[Candidate]:
    """Synthesize T1 question candidates whose preconditions are met by the span-matched tuples.

    To avoid synonym errors, negatives (prompt_mentions "no") are limited to words **not in the text** and
    **whose category does not overlap any object in the prompt** (paraphrases like "puppy" vs "dog" share a
    category and are excluded).
    """
    out: list[Candidate] = []
    for o in facts.objects:
        name, plural = o["name"], o["plural"]
        out.append(Candidate(
            "t1", "prompt_mentions",
            _slots(object=name, a_object=f"{article_for(name)} {name}",
                   plural=plural, category=o["category"]),
            "yes"))
        # count==1 mostly comes from "a/an", so the answer would almost always be "1" and guessable.
        # Ask only about tuples that explicitly request several
        if o["count"] is not None and o["count"] >= 2:
            out.append(Candidate("t1", "prompt_count",
                                 _slots(object=name, objects=plural), str(o["count"])))
        if o["color"] is not None:
            out.append(Candidate("t1", "prompt_color", _slots(object=name), o["color"]))
    if facts.main_subject_category is not None:
        out.append(Candidate("t1", "subject_category", _slots(),
                             SUBJECT_ANSWER[facts.main_subject_category]))

    text = " ".join(prompt_text.lower().split())
    banned = {w for o in facts.objects for w in (o["name"], o["plural"])}
    out += _presence_negatives(
        pid, "t1", "prompt_mentions", vocab, stats, banned, max_negatives,
        exclude=lambda name, plural, category: (
            category in facts.categories or name in text or plural in text))
    return out


# --------------------------------------------------------------------- row assembly


def candidate_to_row(pid: str, task: str, c: Candidate, provider: str | None = None) -> dict:
    """Turn a kept candidate into a QA row (the caller assigns the id). `question` is the slot-filled canonical text."""
    slots = c.slots_dict()
    if c.q_id in CANONICAL.get(task, {}):
        question = v1_canonical(task, c.q_id)  # reused v1 q_id (paraphrases also use the v1 assets)
    else:
        assert is_v2_q_id(task, c.q_id), c.q_id
        question = canonical_question(task, c.q_id, slots)
    row = {
        "prompt_id": pid,
        "task": task,
        "kind": "template",
        "q_id": c.q_id,
        "slots": slots,
        "question": question,
        "answer_free": c.answer,
        "attribute": None,
    }
    if provider is not None:
        row["provider"] = provider
    return row


def log_answer_report(rows: Sequence[Mapping]) -> None:
    """Log the (q_id, answer) distribution, to check yes/no balance and answer skew."""
    by_q: dict[tuple[str, str], Counter] = {}
    for r in rows:
        if r.get("kind") != "template" or not r.get("q_id") or "slots" not in r:
            continue
        answer = " ".join(str(r.get("answer_free", "")).lower().split())
        by_q.setdefault((r["task"], r["q_id"]), Counter())[answer] += 1
    for (task, q_id), counts in sorted(by_q.items()):
        n = sum(counts.values())
        top = ", ".join(f"{a!r}:{c}" for a, c in counts.most_common(4))
        logger.info("  %s/%-20s n=%-6d answers(top4)=%s", task, q_id, n, top)
