"""Validation of abstract question templates (q_id) and paraphrases.

- the asset (question_templates.json) is not broken
- q_id assignment is **uniform** and stable across runs
  (if some question gets fewer answers, its answers could be memorized)
"""
from __future__ import annotations

import json
import random
from collections import Counter

import pytest

from diffusion_ao.qa.templates import (
    CANONICAL,
    N_PARAPHRASES,
    assign_q_ids,
    canonical,
    load_templates,
    paraphrases,
    q_ids,
    question_for_record,
    resolve_question,
)


def test_shipped_templates_are_valid():
    """Loads the shipped asset (no API). Counts, duplicates and canonical phrasing are validated."""
    templates = load_templates()
    assert set(templates) == set(CANONICAL)
    for task, entries in CANONICAL.items():
        assert set(templates[task]) == set(entries)
        for q_id, text in entries.items():
            tpl = templates[task][q_id]
            assert tpl.canonical == text
            assert len(tpl.paraphrases) == N_PARAPHRASES
            assert len({p.lower() for p in tpl.paraphrases}) == N_PARAPHRASES
            assert all(p.strip() for p in tpl.paraphrases)


def test_paraphrases_state_which_input_they_ask_about():
    """Some q_ids exist in both T1 and T2, so paraphrases must state in text which input they ask about.

    The decoder sees only activations, so identical question text cannot distinguish "what the prompt
    requested" from "what appears in the image".
    """
    cues = ("prompt", "request", "ask", "want", "call for", "calls for", "specif", "describ")
    templates = load_templates()
    for q_id, tpl in templates["t1"].items():
        for text in (tpl.canonical,) + tpl.paraphrases:
            assert any(c in text.lower() for c in cues), (q_id, text)
    for q_id, tpl in templates["t2"].items():
        for text in (tpl.canonical,) + tpl.paraphrases:
            assert "prompt" not in text.lower(), (q_id, text)  # T2 is answered from the image only


def _write_templates(tmp_path, mutate) -> str:
    data = {task: {q_id: {"canonical": text,
                          "paraphrases": [f"{q_id} variant {i}" for i in range(N_PARAPHRASES)]}
                   for q_id, text in entries.items()}
            for task, entries in CANONICAL.items()}
    mutate(data)
    path = tmp_path / "templates.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return str(path)


@pytest.mark.parametrize("mutate, message", [
    (lambda d: d["t1"].popitem(), "q_ids differ"),
    (lambda d: d["t1"]["main_subject"]["paraphrases"].pop(), "paraphrases"),
    (lambda d: d["t1"]["main_subject"].__setitem__("canonical", "changed"), "canonical"),
    (lambda d: d["t1"]["main_subject"]["paraphrases"].__setitem__(0, "main_subject variant 1"),
     "duplicate paraphrases"),
    (lambda d: d["t1"]["main_subject"]["paraphrases"].__setitem__(0, "  "), "empty paraphrase"),
])
def test_broken_templates_raise(tmp_path, mutate, message):
    """Broken assets fail at load time so that training does not start with them."""
    path = _write_templates(tmp_path, mutate)
    with pytest.raises(ValueError, match=message):
        load_templates(path)


def test_assign_q_ids_is_uniform_deterministic_and_stable():
    ids = [f"p{i:06d}" for i in range(2000)]
    counts = Counter(q for pid in ids for q in assign_q_ids(pid, "t2", 2))
    assert set(counts) == set(q_ids("t2"))
    # uniform sampling: every question is assigned to about the same number of prompts
    assert max(counts.values()) / min(counts.values()) < 1.2
    # deterministic (same assignment on rerun)
    assert assign_q_ids(ids[0], "t2", 2) == assign_q_ids(ids[0], "t2", 2)
    # independent per task
    assert set(assign_q_ids(ids[0], "t1", 3)) <= set(q_ids("t1"))


def test_assign_q_ids_excludes_generated_without_reshuffling():
    """In append runs, a growing exclude does not change the existing order (assignment is stable)."""
    order = assign_q_ids("p000000", "t2", 14)
    assert len(order) == len(q_ids("t2")) and len(set(order)) == len(order)
    # with the first 2 generated, the rest starts from the 3rd
    got = assign_q_ids("p000000", "t2", 3, exclude=order[:2])
    assert got == order[2:5]
    # empty when all are generated (cannot add more)
    assert assign_q_ids("p000000", "t2", 2, exclude=order) == []


def test_resolve_question_random_vs_deterministic():
    variants = set(paraphrases("t1", "main_subject"))
    rng = random.Random(0)
    drawn = {resolve_question("t1", "main_subject", rng=rng) for _ in range(60)}
    assert len(drawn) > 1 and drawn <= variants

    fixed = resolve_question("t1", "main_subject", qa_id="p0-t1-tpl-00")
    assert fixed in variants
    assert all(resolve_question("t1", "main_subject", qa_id="p0-t1-tpl-00") == fixed
               for _ in range(5))
    # different QAs can get different paraphrases (not the same text for all QAs)
    assert len({resolve_question("t1", "main_subject", qa_id=f"p{i}-t1-tpl-00")
                for i in range(60)}) > 1
    # canonical phrasing when nothing is specified
    assert resolve_question("t1", "main_subject") == canonical("t1", "main_subject")


def test_question_for_record_passes_specific_questions_through():
    rec = {"id": "p0-t1-sp-00", "task": "t1", "q_id": None, "question": "Who is shown?"}
    assert question_for_record(rec) == "Who is shown?"
    tpl = {"id": "p0-t1-tpl-00", "task": "t1", "q_id": "main_subject",
           "question": canonical("t1", "main_subject")}
    assert question_for_record(tpl) in set(paraphrases("t1", "main_subject"))


def test_unknown_task_or_q_id_raises():
    with pytest.raises(KeyError):
        q_ids("t3")
    with pytest.raises(KeyError):
        canonical("t1", "no_such_question")
