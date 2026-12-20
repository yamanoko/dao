"""v2_obj attribute table, subject-attached attribute pairs, extra prompts,
write-difference magnitude (diffnorm), attribute-exploration metrics and selection, and 110's diffnorm rows."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from diffusion_ao.block_roles.components import _project, block_diffnorms, block_parts
from diffusion_ao.block_roles.selection import PromptItem
from diffusion_ao.block_roles.trace import Inputs, record_trace
from diffusion_ao.config import MinimalPairsConfig
from diffusion_ao.minimal_pairs import build as B
from diffusion_ao.minimal_pairs.attr_explore import (
    ExploreThresholds, choose, index_table, judge, rank_correlations, split_half_top, swap_rates, topk,
)
from diffusion_ao.minimal_pairs.attributes import (
    ATTRIBUTES, SUBJECT_KINDS_V2, V2_OBJ_ATTRIBUTES, attribute, question_text, select,
)
from test_minimal_pairs import FakeChat, WordCounter
from test_steering import tiny_transformer


@pytest.fixture(autouse=True)
def _clean_path_env(monkeypatch):
    from diffusion_ao.paths import PATH_ENV

    for var in PATH_ENV.values():
        monkeypatch.delenv(var, raising=False)


def _script(name: str):
    path = Path(__file__).resolve().parents[1] / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name.replace("-", "_"), path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---- attribute table -------------------------------------------------------------------------


def test_v2_attribute_table_and_keywords():
    assert len(V2_OBJ_ATTRIBUTES) == 46 and len({a.id for a in V2_OBJ_ATTRIBUTES}) == 46
    assert not {a.id for a in V2_OBJ_ATTRIBUTES} & {a.id for a in ATTRIBUTES}
    assert len(select(None)) == 29                                  # default is v1
    assert [a.id for a in select(["eyewear", "hue"])] == ["hue", "eyewear"]
    for a in V2_OBJ_ATTRIBUTES:
        assert a.subject_attached and a.tier == "C" and set(a.subject_kinds) <= set(SUBJECT_KINDS_V2)
        assert "scene" not in a.subject_kinds and len(a.values) >= 2 and a.insert_example
        assert question_text(a).endswith("?")
        for u in a.values:
            for k in u.keywords:
                assert u.matches(k), (a.id, u.name, k)                # a value's own words match it
                for v in a.values:
                    if v is not u:
                        assert not v.matches(k), (a.id, u.name, k, v.name)   # words of other values do not match
    assert not any(a.subject_attached for a in ATTRIBUTES)
    assert attribute("eyewear").value("wearing glasses").matches("a man wearing glasses")
    assert not attribute("eyewear").value("wearing glasses").matches("a man not wearing glasses")
    assert not attribute("creature_age").value("elderly").matches("a middle-aged man")
    MinimalPairsConfig(attributes=["eyewear", "count"])               # config validation also accepts v2 attributes
    with pytest.raises(ValueError):
        MinimalPairsConfig(attributes=["no_such_attribute"])


# ---- 96: subject-attached attributes ----------------------------------------------------------


def _det(pid, phrase, noun, kind):
    return {"prompt_id": pid, "found": {}, "subject": {"phrase": phrase, "noun": noun, "category": kind}}


def test_detect_mode_and_subject_detection():
    assert B.detect_mode(select(["eyewear", "count"])) == "subject"
    assert B.detect_mode(select(["hue"])) == "v1"
    with pytest.raises(ValueError):
        B.detect_mode(select(["hue", "eyewear"]))
    it = PromptItem("p1", "A Smiling Woman walks her dog in the park", 1)
    d = B.parse_subject_detection(it, {"subject": {"phrase": "a smiling woman", "noun": "woman", "category": "person"}})
    assert d["subject"] == {"phrase": "A Smiling Woman", "raw": "a smiling woman", "noun": "woman", "category": "person"}
    d = B.parse_subject_detection(it, {"subject": {"phrase": "x", "noun": "", "category": "nonsense"}})
    assert d["subject"]["category"] == "scene" and d["subject"]["phrase"] is None
    schema = B.subject_detect_schema()
    assert schema["properties"]["subject"]["properties"]["category"]["enum"] == list(SUBJECT_KINDS_V2)


def test_subject_candidate_and_assemble():
    it = PromptItem("p1", "a smiling woman walks her dog in the park", 7)
    det = _det("p1", "a smiling woman", "woman", "person")
    c = B.subject_candidate(attribute("eyewear"), it, det, 0)
    assert c is not None and c.method == "subject" and {c.value_a, c.value_b} == {"wearing glasses", "without glasses"}
    assert B.subject_candidate(attribute("eyewear"), it, _det("p1", "a smiling woman", "woman", "animal"), 0) is None
    assert B.subject_candidate(attribute("eyewear"), PromptItem("p2", "a woman and a woman", 1),
                               _det("p2", "a woman", "woman", "person"), 0) is None    # the subject phrase appears twice
    c = B.Candidate("eyewear", "subject", "p1", 7, it.text, "wearing glasses", "without glasses", "a smiling woman",
                    "woman", "person")
    req = B.phrase_request(c, 8)
    assert '"a smiling woman"' in req["messages"][-1]["content"] and set(req["schema"]["required"]) == {"phrase_a", "phrase_b"}
    res = B.assemble(c, {"phrase_a": "a smiling woman wearing glasses", "phrase_b": "a smiling woman without glasses"},
                     WordCounter(), 8)
    assert res.reason is None
    p = res.pair
    assert p["text_a"] == "a smiling woman wearing glasses walks her dog in the park"
    assert p["text_b"] == "a smiling woman without glasses walks her dog in the park"
    assert p["method"] == "subject" and p["value_a"] == "wearing glasses" and p["tier"] == "C"
    bad = {"phrase_a": "a smiling man wearing glasses", "phrase_b": "a smiling man without glasses"}
    assert B.assemble(c, bad, WordCounter(), 8).reason == "noun_not_in_phrase"
    assert B.assemble(c, {"phrase_a": "", "phrase_b": ""}, WordCounter(), 8).reason == "llm_declined"
    assert B.assemble(c, {"phrase_a": "a smiling woman with glasses", "phrase_b": "a smiling woman not wearing glasses"},
                      WordCounter(), 8).reason is None
    assert B.assemble(c, {"phrase_a": "a smiling woman", "phrase_b": "a smiling woman without glasses"},
                      WordCounter(), 8).reason == "value_word_missing"
    # count (noun number may change) and gender (the noun itself may change)
    cc = B.Candidate("count", "subject", "p3", 1, "a cat sleeps on a sofa", "one", "three", "a cat", "cat", "animal")
    r = B.assemble(cc, {"phrase_a": "a single cat", "phrase_b": "three cats"}, WordCounter(), 8)
    assert r.reason is None and r.pair["text_b"] == "three cats sleeps on a sofa"
    cg = B.Candidate("gender", "subject", "p4", 1, "a tall man reads a book", "man", "woman", "a tall man", "man", "person")
    assert B.assemble(cg, {"phrase_a": "a tall man", "phrase_b": "a tall woman"}, WordCounter(), 8).reason is None
    assert B._has_noun("two geese", "goose") and B._has_noun("three puppies", "puppy") and not B._has_noun("a cats", "dog")


def test_build_pairs_subject_and_extra_prompts(tmp_path):
    items = [PromptItem(f"p{i:02d}", f"a tall woman number {i} in a garden", i) for i in range(6)]
    B.append_jsonl(tmp_path / "detect.jsonl",
                   [_det(it.id, f"a tall woman number {i}", "woman", "person") for i, it in enumerate(items)])

    def fn(text):
        if "Write " in text and "prompts for a text-to-image model" in text:
            n = int(text.split("Write ")[1].split()[0])
            b = text.split("(Batch ")[1].split(":")[0]
            return {"prompts": [f"a fruit scene {b} {j} on a table" for j in range(n)]}
        start = text.find('states "') + len('states "')
        va = text[start:text.find('"', start)]
        start2 = text.find('states "', start) + len('states "')
        vb = text[start2:text.find('"', start2)]
        phrase = text.split('The main subject of this prompt is the phrase "')[1].split('"')[0]
        word = {"wearing glasses": "wearing glasses", "without glasses": "without glasses"}
        return {"phrase_a": f"{phrase} {word[va]}", "phrase_b": f"{phrase} {word[vb]}"}

    attrs = select(["eyewear"])
    B.build_pairs(FakeChat(fn), items, attrs, tmp_path, WordCounter(), 3, 3, 8, 0, 3, 4)
    pairs = B.load_pairs(tmp_path / "pairs.jsonl")
    assert len(pairs) == 3 and all(p["method"] == "subject" for p in pairs)
    for p in pairs:
        assert attribute("eyewear").value(p["value_a"]).matches(p["phrase_a"])
    # extra prompts: only for attributes with no prompt of a matching subject kind (food); a rerun creates none if enough exist
    dets = {r["prompt_id"]: r for r in B.read_jsonl(tmp_path / "detect.jsonl")}
    need = B.extra_needs(select(["eyewear", "ripeness"]), dets, {}, 4)
    assert need == {"eyewear": 3 * 4 - 6, "ripeness": max(48, 12)}
    chat = FakeChat(fn)
    added = B.run_extra_prompts(chat, select(["ripeness"]), dets, tmp_path, 4, 4)
    rows = B.read_jsonl(tmp_path / B.EXTRA_PROMPTS)
    assert added == {"ripeness": 48} and len(rows) == 48 and rows[0]["id"] == "x-ripeness-00-00"
    assert all(r["split"] == "extra" and r["seed"] == B.extra_seed(r["id"]) for r in rows)
    assert B.run_extra_prompts(chat, select(["ripeness"]), dets, tmp_path, 4, 4) == {}
    items_x = B.load_extra_items(tmp_path)
    assert len(items_x) == 48 and items_x[0].id < items_x[-1].id


# ---- diffnorm --------------------------------------------------------------------------------


def _one(seed):
    g = torch.Generator().manual_seed(seed)
    return Inputs(x=torch.randn(1, 4, 8, 8, generator=g), t=torch.full((1,), 700.0),
                  enc=torch.randn(1, 5, 16, generator=g), pooled=torch.randn(1, 16, generator=g))


@pytest.mark.parametrize("layer", [0, 2])
def test_block_diffnorms_match_bruteforce(layer):
    tr = tiny_transformer()
    tc, tb = record_trace(tr, _one(1), 3), record_trace(tr, _one(2), 3)
    blk = tr.transformer_blocks[layer]
    pc = block_parts(blk, *tc.inputs[layer], tc.temb, tc.outputs[layer])
    pb = block_parts(blk, *tb.inputs[layer], tb.temb, tb.outputs[layer])
    d = block_diffnorms(pc, pb, blk)

    def head_write(z, gate, attn, h):
        zm = torch.zeros_like(z)
        zm[:, h] = z[:, h]
        bias = attn.to_out[0].bias.float()
        return gate.unsqueeze(1) * (_project(zm.float(), attn) - bias)

    for h in range(2):
        for j, key in enumerate(("z_txt", "z_img")):
            want = (head_write(getattr(pc, key), pc.gate, blk.attn, h) - head_write(getattr(pb, key), pb.gate, blk.attn, h)).norm()
            assert torch.allclose(d.attn[0, h, j], want, rtol=1e-4, atol=1e-6)
        if pc.z2 is not None:
            want = (head_write(pc.z2, pc.gate2, blk.attn2, h) - head_write(pb.z2, pb.gate2, blk.attn2, h)).norm()
            assert torch.allclose(d.attn2[0, h], want, rtol=1e-4, atol=1e-6)
    assert (d.attn2 is not None) == (layer == 0)                       # in tiny, only block 0 has dual attention
    n = pc.z_img.shape[2]
    bias = blk.attn.to_out[0].bias.float()
    want_bias = ((pc.gate - pb.gate) * bias).expand(n, -1).norm()
    assert torch.allclose(d.other[0, 0], want_bias, rtol=1e-4)
    assert torch.allclose(d.other[0, 3], (pc.mlp - pb.mlp).norm(), rtol=1e-5)
    same = block_diffnorms(pc, pc, blk)
    assert float(same.attn.abs().max()) == 0 and float(same.other.abs().max()) == 0


# ---- attribute exploration (attr_explore) --------------------------------------------------


def _names(L=2, H=2):
    from diffusion_ao.minimal_pairs.aggregate import component_names

    return component_names(L, H, 0)


def _vectors(names, rng):
    """4 attributes dominated by shared components (b00.mlp, b01.mlp, b00.attn_bias, b01.attn_bias) and 1 with its own component."""
    idx = {n: i for i, n in enumerate(names)}
    common = np.zeros(len(names))
    for n, v in (("b00.mlp", 10), ("b01.mlp", 9), ("b00.attn_bias", 8), ("b01.attn_bias", 7)):
        common[idx[n]] = v
    vecs, attr_of = {}, {}
    for a in ("hue", "mood", "era", "genre"):
        for k in range(8):
            pid = f"{a}-p{k}"
            vecs[pid] = common + 0.1 * rng.normal(size=len(names))
            attr_of[pid] = a
    spec = np.zeros(len(names))
    for n, v in (("b00.attn.h00.img", 20), ("b00.attn.h01.img", 19), ("b01.attn.h00.txt", 18), ("b01.attn.h01.txt", 17)):
        spec[idx[n]] = v
    for k in range(8):
        pid = f"symmetry-p{k}"
        vecs[pid] = common + spec + 0.1 * rng.normal(size=len(names))
        attr_of[pid] = "symmetry"
    return vecs, attr_of


def test_index_table_choose_and_stability():
    rng = np.random.default_rng(0)
    names = _names()
    vecs, attr_of = _vectors(names, rng)
    df = index_table(vecs, names, attr_of, repeats=10)
    sym = df.set_index("attribute").loc["symmetry"]
    hue = df.set_index("attribute").loc["hue"]
    assert sym["ov4"] == 1.0 and sym["uniq4"] == 1.0 and sym["stab4"] == 1.0
    assert hue["uniq4"] == 0.0 and hue["stab4"] == 1.0
    assert sym["top4"].split(",")[0] == "b00.attn.h00.img"
    th = ExploreThresholds(min_pairs=4, n_controls=2)
    sel = choose(df, th)
    assert sel["candidates"] == ["symmetry"] and len(sel["controls"]) == 2 and "symmetry" not in sel["controls"]
    assert sel["swap"] == ["symmetry", *sel["controls"]]
    assert choose(df, th, swap_attrs=["hue"])["swap"] == ["hue"]
    # pass the shared map from another run (v1): new attributes are compared with the v1 mean
    common_maps = {a: np.mean([vecs[p] for p in vecs if attr_of[p] == a], axis=0) for a in ("hue", "mood")}
    from diffusion_ao.minimal_pairs.swap import swap_candidates

    cand = swap_candidates(names)
    common_maps = {a: m[cand] for a, m in common_maps.items()}
    df2 = index_table({p: v for p, v in vecs.items() if attr_of[p] == "symmetry"}, names, attr_of, common_maps, repeats=5)
    assert list(df2["attribute"]) == ["symmetry"] and df2["uniq4"].iloc[0] == 1.0
    assert np.isnan(split_half_top(vecs, ["hue-p0", "hue-p1"], cand, 4, 3, 0))
    assert topk(np.array([0.1, 3.0, 2.0]), 2) == {1, 2}


def test_judge_and_rank_correlations():
    idx = pd.DataFrame([{"attribute": a, "group": "g", "tier": "C", "pairs": 10, "ov4": ov, "uniq4": un, "stab4": st}
                        for a, ov, un, st in (("eyewear", 0.75, 0.75, 0.8), ("hue", 0.25, 0.0, 0.9),
                                              ("count", 0.5, 0.5, 0.2), ("gaze", 1.0, 0.5, 0.6))])
    rows = []
    for a, ao, rm, brk in (("eyewear", 0.8, 0.1, 0.0), ("hue", 0.5, 0.1, 0.5), ("gaze", 0.2, 0.1, 0.0)):
        for i in range(10):
            for sel, p in (("ao", ao), ("randm", rm), ("x0", 0.3), ("diffnorm", 0.4)):
                rows.append({"pair_id": f"{a}-{i}", "attribute": a, "sel": sel, "k": 4, "lam": 1.0, "missing": False,
                             "success": i < 10 * p, "broken": sel == "ao" and i >= 10 - 10 * brk,
                             "s": 1.0, "s_a": -1.0, "s_b": 1.0, "condition": f"all_{sel}4"})
    rates = swap_rates(pd.DataFrame(rows))
    t = judge(idx, {"eyewear": 9, "hue": 9, "gaze": 3}, rates, ExploreThresholds()).set_index("attribute")
    assert bool(t.loc["eyewear", "valid"]) and t.loc["eyewear", "effect"] == pytest.approx(0.7)
    assert not t.loc["hue", "candidate"] and t.loc["hue", "robust"] is False
    assert not t.loc["count", "candidate"] and pd.isna(t.loc["count", "ao4_success"])   # unstable, not swapped
    assert t.loc["gaze", "candidate"] and not t.loc["gaze", "vlm_ok"] and not t.loc["gaze", "valid"]
    corr = {(r["index"], r["swap value"]): r for r in rank_correlations(t.reset_index())}
    assert corr[("uniq4", "ao4_success")]["attributes"] == 3


# ---- 110: diffnorm rows ---------------------------------------------------------------------------


def test_plan_detect_diffnorm_rows(tmp_path):
    from test_ao_vs_x0 import _own_run, _pairs

    mod = _script("110_swap_success")
    ao = _own_run(tmp_path, "ao")
    x0 = _own_run(tmp_path, "x0")
    with pytest.raises(SystemExit):                           # a 109 run without the dn arrays
        mod.plan_detect(_pairs(), str(ao), str(x0), [2, 4], 0, diffnorm=True)
    for f in (x0 / "per_pair").glob("*.npz"):
        z = dict(np.load(f))
        rng = np.random.default_rng(len(f.name))
        z["dn_attn"] = np.abs(rng.normal(size=z["atp_attn"].shape)).astype(np.float32)
        z["dn_attn2"] = np.abs(rng.normal(size=z["atp_attn2"].shape)).astype(np.float32)
        z["dn_other"] = np.abs(rng.normal(size=z["atp_other"].shape)).astype(np.float32)
        z["dn_other"][:, 3] = 100.0                         # the MLP write difference is the largest
        np.savez(f, **z)
    items, conds, _m = mod.plan_detect(_pairs(), str(ao), str(x0), [2, 4], 0, diffnorm=True)
    assert [c.name for c in conds][-2:] == ["all_diffnorm2", "all_diffnorm4"]
    it = items[0]
    assert all(n.endswith("mlp") for n in it.components["all_diffnorm2"])
    assert it.components["all_diffnorm4"][:2] == it.components["all_diffnorm2"] == it.selection["diffnorm"][:2]
