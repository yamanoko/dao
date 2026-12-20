"""Tests for 41 (QA subsets), 42 (composing eval sets) and 43 (merging datasets)."""
from __future__ import annotations

import importlib.util
from pathlib import Path

from diffusion_ao.dataset.cache_io import read_jsonl, write_jsonl

REPO = Path(__file__).resolve().parents[1]


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name.replace(".", "_"), REPO / "scripts" / name)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_subset_rows_is_deterministic_and_capped():
    mod = _load("41_subset_qa.py")
    rows = [{"prompt_id": p, "id": f"{p}-{i}", "kind": "template" if i % 3 else "content"}
            for p in ("a", "b", "c") for i in range(6)]
    out = mod.subset_rows(rows, {"a", "b"}, 2, "t1")
    assert out == mod.subset_rows(rows, {"a", "b"}, 2, "t1")
    assert sorted(r["prompt_id"] for r in out) == ["a", "a", "b", "b"]
    assert [r for r in rows if r in out] == out  # preserves the original row order
    assert len(mod.subset_rows(rows, {"a"}, 10, "t1")) == 6  # all rows when fewer than the cap
    assert mod.parse_per_prompt("t1=2,t2=3") == {"t1": 2, "t2": 3}


def test_compose_tags_groups_and_prefixes_ids(tmp_path):
    mod = _load("42_compose_eval_sets.py")
    for g in ("new", "v1"):
        for t in ("t1", "t2"):  # identical ids must not collide
            write_jsonl(tmp_path / g / f"validation_{t}.jsonl",
                        [{"id": "p0-t1-sp-00", "task": t, "method": "specific"}])
    rows = mod.compose([("new", tmp_path / "new"), ("v1", tmp_path / "v1")], "t1")
    assert [(r["id"], r["val_group"]) for r in rows] == [
        ("new:p0-t1-sp-00", "new"), ("v1:p0-t1-sp-00", "v1")]
    # re-composing an already composed set does not double-prefix ids
    write_jsonl(tmp_path / "u" / "validation_t1.jsonl", rows)
    again = mod.compose([("all", tmp_path / "u")], "t1")
    assert [r["id"] for r in again] == ["all:p0-t1-sp-00", "all:p0-t1-sp-00"]
    assert read_jsonl(tmp_path / "u" / "validation_t1.jsonl")[0]["val_group"] == "new"


def test_swap_specific_keeps_templates_and_counts():
    mod = _load("41_subset_qa.py")
    rows = [{"prompt_id": "a", "kind": "template", "id": "a-tpl-0"},
            {"prompt_id": "a", "kind": "content", "id": "a-old-0"},
            {"prompt_id": "a", "kind": "content", "id": "a-old-1"},
            {"prompt_id": "b", "kind": "content", "id": "b-old-0"}]
    repl = [{"prompt_id": "a", "kind": "content", "id": f"a-new-{i}"} for i in range(4)] + \
           [{"prompt_id": "a", "kind": "template", "id": "a-newtpl"}]   # templates are not used
    out, short = mod.swap_specific(rows, repl, "t1")
    assert out[0]["id"] == "a-tpl-0"                       # template rows are kept
    assert [r["id"][:5] for r in out[1:3]] == ["a-new", "a-new"]   # same number of questions swapped
    assert short == 1 and len(out) == 3                    # b has no replacements and shrinks
    assert out == mod.swap_specific(rows, repl, "t1")[0]   # deterministic


def test_swap_template_keeps_specific_and_counts():
    mod = _load("41_subset_qa.py")
    rows = [{"prompt_id": "a", "kind": "template", "id": "a-tpl-0"},
            {"prompt_id": "a", "kind": "template", "id": "a-tpl-1"},
            {"prompt_id": "a", "kind": "content", "id": "a-sp-0"},
            {"prompt_id": "b", "kind": "template", "id": "b-tpl-0"}]
    repl = [{"prompt_id": "a", "kind": "template", "id": f"a-v3-{i}"} for i in range(4)] + \
           [{"prompt_id": "a", "kind": "content", "id": "a-newsp"}]   # specific QA is not used
    out, short = mod.swap_specific(rows, repl, "t1", template=True)
    assert [r["id"][:4] for r in out[:2]] == ["a-v3", "a-v3"]   # same number of questions swapped
    assert out[2]["id"] == "a-sp-0"                             # specific QA is kept
    assert short == 1 and len(out) == 3                          # b has no replacements and shrinks
    assert out == mod.swap_specific(rows, repl, "t1", template=True)[0]


def test_merge_rebases_paths_and_prefixes_ids():
    mod = _load("43_merge_datasets.py")
    row = {"id": "p1-t1-sp-00", "prompt_id": "p1", "act_file": "activations/p1.safetensors",
           "image": "images/p1.png", "x0_previews": {"6": "x0_previews/p1_t6.jpg"}}
    out = mod.rebase_row(row, "full", "data_full")
    assert out["act_file"] == "data_full/activations/p1.safetensors"
    assert out["image"] == "data_full/images/p1.png"
    assert out["x0_previews"] == {"6": "data_full/x0_previews/p1_t6.jpg"}
    assert out["id"] == "full:p1-t1-sp-00" and out["prompt_id"] == "full:p1"
    assert out["source_set"] == "full" and row["id"] == "p1-t1-sp-00"   # input is not mutated
    assert mod.parse_source("pairs=data_pairs/:x/dataset") == ("pairs", "data_pairs", "x/dataset")


def test_prompts_file_overrides_prompts_path(tmp_path):
    from diffusion_ao.config import load_config
    path = tmp_path / "c.yaml"
    path.write_text(f"paths: {{root: {tmp_path}, data: d, derived: q}}\n")
    assert load_config(path).prompts_path == tmp_path / "d" / "prompts.jsonl"
    path.write_text(f"paths: {{root: {tmp_path}, data: d, derived: q}}\n"
                    "qa: {prompts_file: prompts_s0.jsonl}\n")
    assert load_config(path).prompts_path == tmp_path / "q" / "prompts_s0.jsonl"
