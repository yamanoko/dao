"""125: directed pairs, the delta added to component outputs, multiplier selection, and 124 --by-direction."""
import json
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from diffusion_ao.steering.attr import component_opt as co


def test_check_pair_and_parse_pairs():
    assert co.check_pair("door_color", "blue door", "red door",
                         "A small cottage with a blue door stands alone on a windswept hill at dusk", "a blue door",
                         "a red door") is None
    assert co.check_pair("door_color", "blue door", "red door", "Here a blue door and a blue door on a busy street corner today",
                         "a blue door", "a red door") == "phrase_a_count"
    assert co.check_pair("door_color", "blue door", "red door", "A red barn beside a cottage with a blue door at dawn here",
                         "a blue door", "a red door") is None   # red may appear outside the phrase (as long as it is not "red door")
    assert co.check_pair("door_color", "blue door", "red door", "A red door shop beside a cottage with a blue door at dawn",
                         "a blue door", "a red door") == "value_elsewhere"
    assert co.check_pair("wetness", "dry", "wet", "A dog sits in the garden", "A dog", "A wet dog") == "value_word"
    resp = SimpleNamespace(parsed={"pairs": [
        {"prompt": "A dry golden retriever lies on a porch in warm afternoon light with flowers", "phrase_a": "A dry golden retriever",
         "phrase_b": "A soaking wet golden retriever"},
        {"prompt": "A dry golden retriever lies on a porch in warm afternoon light with flowers", "phrase_a": "A dry golden retriever",
         "phrase_b": "A wet golden retriever"},                                              # duplicate
        {"prompt": "a dry cat", "phrase_a": "a dry cat", "phrase_b": "a wet cat"}]}, text="")
    rows, why = co.parse_pairs("wetness", "dry", "wet", [resp], "C", "object state", "wetness", start_rank=3)
    assert len(rows) == 1 and why == {"duplicate": 1, "length": 1}
    r = rows[0]
    assert r["pair_id"] == "wetness-dry2wet-0003" and r["rank"] == 3 and r["direction"] == "wetness:dry2wet"
    assert r["text_b"].startswith("A soaking wet golden retriever lies") and r["value_a"] == "dry" and r["value_b"] == "wet"
    reqs = co.pair_requests("wetness", "whether the main subject is wet or dry", "dry", "wet", 2, 5, offset=1)
    assert len(reqs) == 2 and "batch 2" in reqs[0]["messages"][1]["content"] and reqs[0]["schema"] == co.PAIR_SCHEMA
    assert co.direction_key("door_color", "blue door", "red door") == "door_color:blue2red"
    assert len(co.all_directions()) == 8 and co.all_directions(["wetness"]) == [("wetness", "dry", "wet"), ("wetness", "wet", "dry")]


class _Attn(nn.Module):
    def __init__(self, d=8, heads=2):
        super().__init__()
        self.heads = heads
        self.to_out = nn.ModuleList([nn.Linear(d, d)])


class _Block(nn.Module):
    def __init__(self, d=8):
        super().__init__()
        self.attn, self.attn2, self.ff = _Attn(d), _Attn(d), nn.Identity()


def test_component_delta_maps_heads_and_mlp():
    tr = SimpleNamespace(transformer_blocks=[_Block(), _Block()])
    comps = ["b00.attn.h01.img", "b00.attn.h01.txt", "b01.mlp", "b01.attn2.h00"]
    dl = co.ComponentDelta(tr, comps, {c: 2.0 for c in comps}, "cpu")
    assert dl.u["b00.attn.h01.img"].shape == (4,) and dl.u["b01.mlp"].shape == (8,)
    with torch.no_grad():
        for c in comps:
            dl.u[c].fill_(1.0)
    d = dl.deltas(0.5)
    w = tr.transformer_blocks[0].attn.to_out[0].weight.float()
    # img and txt of the same head are summed into the same slot
    assert torch.allclose(d[(0, "attn")], (w[:, 4:8] @ torch.ones(4) * 2.0).reshape(1, -1))
    assert torch.allclose(d[(1, "ff")], torch.ones(1, 8))
    w2 = tr.transformer_blocks[1].attn2.to_out[0].weight.float()
    assert torch.allclose(d[(1, "attn2")], (w2[:, 0:4] @ torch.ones(4) * 0.5 * 2.0).reshape(1, -1))
    dl.project(1.0)
    assert all(float(u.detach().norm()) <= 1.0 + 1e-6 for u in dl.u.values())
    # gradients reach u
    loss = sum(v.sum() for v in dl.deltas().values())
    loss.backward()
    assert all(u.grad is not None for u in dl.u.values())
    st = dl.state()
    dl2 = co.ComponentDelta(tr, comps, st["scales"], "cpu")
    dl2.load(st)
    assert all(torch.allclose(dl2.u[c], dl.u[c].detach()) for c in comps)
    rows = co.row_deltas_from([None, dl.deltas(1.0), None])
    assert rows[(1, "ff")].shape == (3, 8) and float(rows[(1, "ff")][0].abs().sum()) == 0.0
    with pytest.raises(ValueError):
        co.ComponentDelta(tr, ["b00.attn_bias"], {"b00.attn_bias": 1.0}, "cpu")


def test_choose_mult_prefers_rate_then_smaller():
    dev = [{"mult": 0.5, "success": 1}, {"mult": 0.5, "success": 0}, {"mult": 1.0, "success": 1}, {"mult": 1.0, "success": 0},
           {"mult": 2.0, "success": 0}, {"mult": 2.0, "success": 0}]
    assert co.choose_mult(dev) == 0.5
    dev.append({"mult": 3.0, "success": 1})
    assert co.choose_mult(dev) == 3.0


def test_eval_pairs_by_direction(tmp_path):
    from test_fixed_pairs_swap import _neutral, _script

    mod = _script("124_eval_pairs")
    d = _neutral(tmp_path, "n", [("hue-p0", 0, -1.0, 1.0), ("hue-p1", 1, -1.0, 1.0)])
    m = json.loads((d / "per_pair" / "hue-p1.json").read_text(encoding="utf-8"))
    m.update(value_a="blue", value_b="red")
    (d / "per_pair" / "hue-p1.json").write_text(json.dumps(m), encoding="utf-8")
    cs = mod.candidates([d], ["hue"], set(), 0.5)
    keys = {(c["attribute"], c["meta"]["value_a"], c["meta"]["value_b"]) for c in cs}
    assert keys == {("hue", "red", "blue"), ("hue", "blue", "red")}


def test_frame_uses_api_choice_for_success(tmp_path):
    from diffusion_ao.block_roles.io import save_prompt
    from test_fixed_pairs_swap import _script

    mod = _script("125_component_steer_opt")
    meta = {"pair_id": "door_color-blue2red-0000", "attribute": "door_color", "value_a": "blue door", "value_b": "red door",
            "direction": "door_color:blue2red", "split": "eval", "images": {"a": "a.png", "b": "b.png", "ao_top_m1": "x.png",
                                                                             "rand_m1": "y.png"},
            "conditions": [{"name": "ao_top_m1", "sel": "ao_top", "mult": 1.0}, {"name": "rand_m1", "sel": "rand", "mult": 1.0}]}
    save_prompt(tmp_path, meta["pair_id"], [], meta, subdir="per_pair", id_key="pair_id")
    vl = {"pair_id": meta["pair_id"], "scores": {"ao_top_m1": {"red door": -0.1, "blue door": -2.0},
                                                  "rand_m1": {"red door": -0.1, "blue door": -2.0}}}
    save_prompt(tmp_path, meta["pair_id"], [], vl, subdir="vlm", id_key="pair_id")
    with open(tmp_path / "labels.jsonl", "w") as f:
        f.write(json.dumps({"pair_id": meta["pair_id"], "image": "ao_top_m1", "verdict": "ok", "keep": "1", "target": "red door"}) + "\n")
        f.write(json.dumps({"pair_id": meta["pair_id"], "image": "rand_m1", "verdict": "broken", "keep": "2", "target": "red door"}) + "\n")
    with open(tmp_path / "ab_labels.jsonl", "w") as f:
        f.write(json.dumps({"pair_id": meta["pair_id"], "image": "ao_top_m1", "target": "red door"}) + "\n")
        f.write(json.dumps({"pair_id": meta["pair_id"], "image": "rand_m1", "target": "red door"}) + "\n")
        f.write(json.dumps({"pair_id": meta["pair_id"], "image": "a", "target": "blue door"}) + "\n")
    f = mod.frame(tmp_path).set_index("sel")
    assert bool(f.loc["ao_top", "success"]) and bool(f.loc["ao_top", "success_keep"]) and bool(f.loc["ao_top", "success_local"])
    assert not bool(f.loc["rand", "success"]) and not bool(f.loc["rand", "success_local"])        # broken
    assert bool(f.loc["rand", "api_hit"])
    from diffusion_ao.steering.attr.component_steps import ab_judge_request
    r1 = ab_judge_request("x.png", "door_color", "blue door", "red door", key="p/1")
    assert set(r1["schema"]["properties"]["target"]["enum"]) == {"blue door", "red door"}
    d = mod.paired(f.reset_index(), "ao_top", "rand", "success", 50)
    assert d["n"] == 1 and d["diff"] == 1.0
    assert mod.base_success(tmp_path, "eval") == {"door_color:blue2red": 0.0}
    from diffusion_ao.steering.attr.judge import value_question
    assert value_question("door_color", "red door") == "Is the door of the building red?"
    assert "woman" in value_question("main_subject", "woman")
