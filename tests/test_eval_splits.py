"""Tests for evaluating and aggregating train and held-out data separately."""
from __future__ import annotations

import torch

from diffusion_ao.dataset.build import build_dataset
from diffusion_ao.eval.run_eval import evaluate_combos
from diffusion_ao.eval.scoring import accuracy_table, filter_rows, train_heldout_gap
from test_dataset_and_x0 import _make_fake_cache
from test_oracle_end_to_end import _tiny_oracle


def _judged(split: str, variant: str, step: int, corrects: list[bool]) -> list[dict]:
    return [{"split": split, "task": "t1", "variant": variant, "step": step,
             "stream": "img", "layer": 14, "judge_correct": c} for c in corrects]


def test_accuracy_table_separates_splits():
    rows = (_judged("train", "oracle", 6, [True, True, True, False])
            + _judged("heldout", "oracle", 6, [True, False, False, False])
            + _judged("heldout", "oracle", 2, [True, True]))
    table = accuracy_table(rows)
    by_key = {(r["split"], r["step"]): r for r in table}
    assert by_key[("train", 6)]["accuracy"] == 0.75 and by_key[("train", 6)]["n"] == 4
    assert by_key[("heldout", 6)]["accuracy"] == 0.25
    assert by_key[("heldout", 2)]["accuracy"] == 1.0
    # steps sort numerically (2 does not come after 6 as in string order)
    assert [r["step"] for r in table if r["split"] == "heldout"] == [2, 6]


def test_accuracy_table_treats_missing_split_as_heldout():
    """Re-aggregating a legacy eval run dir without a split column counts rows as heldout."""
    rows = [{"task": "t1", "variant": "oracle", "step": 6, "judge_correct": True},
            {"task": "t1", "variant": "oracle", "step": 6, "judge_correct": False}]
    table = accuracy_table(rows)
    assert len(table) == 1 and table[0]["split"] == "heldout" and table[0]["accuracy"] == 0.5


def test_accuracy_table_skips_unjudged_rows():
    rows = _judged("train", "oracle", 6, [True]) + [
        {"split": "train", "task": "t1", "variant": "oracle", "step": 6, "judge_correct": None}]
    table = accuracy_table(rows)
    assert table[0]["n"] == 1


def test_train_heldout_gap_needs_both_splits():
    both = accuracy_table(_judged("train", "oracle", 6, [True, True, True, False])
                          + _judged("heldout", "oracle", 6, [True, False, False, False]))
    gap = train_heldout_gap(both)
    assert len(gap) == 1
    assert gap[0]["gap(train-heldout)"] == 0.5
    assert gap[0]["n_train"] == 4 and gap[0]["n_heldout"] == 4
    # no difference table when only one split was evaluated
    assert train_heldout_gap(accuracy_table(_judged("heldout", "oracle", 6, [True]))) == []


@torch.no_grad()
def test_evaluate_combos_tags_split_on_each_prediction(tmp_path):
    """60's prediction rows carry split (so 61 can aggregate per split)."""
    _make_fake_cache(tmp_path)
    splits, _ = build_dataset(tmp_path, train_eval_prompts=1, seed=0)
    records = ([{**r, "split": "heldout"} for r in splits["validation_t1"]]
               + [{**r, "split": "train"} for r in splits["train_eval_t1"]])
    assert {r["split"] for r in records} == {"heldout", "train"}

    rows = evaluate_combos(
        _tiny_oracle(), records, tmp_path, [("img", 14, 6)],
        variants=["oracle"], batch_size=2, max_new_tokens=2, device="cpu",
    )
    assert {r["split"] for r in rows} == {"heldout", "train"}
    by_split = {r["split"]: r for r in rows}
    assert by_split["train"]["qa_id"] in {r["id"] for r in splits["train_eval_t1"]}
    assert by_split["heldout"]["qa_id"] in {r["id"] for r in splits["validation_t1"]}


def test_filter_rows_selects_split_and_method():
    rows = [{"split": "heldout", "method": "template", "id": 1},
            {"split": "heldout", "method": "specific", "id": 2},
            {"split": "train", "method": "specific", "id": 3},
            {"id": 4}]  # legacy run dir (no column) is treated as heldout / specific
    picked = filter_rows(rows, splits=["heldout"], methods=["specific"])
    assert [r["id"] for r in picked] == [2, 4]
    assert [r["id"] for r in filter_rows(rows, methods=["template"])] == [1]
    assert filter_rows(rows) == rows  # no filtering when unspecified
