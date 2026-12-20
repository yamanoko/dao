"""108-110: evaluation pair selection, x̂0 -> VLM AtP-IG, step-specific swaps, and success-rate aggregation (tiny)."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from diffusion_ao.block_roles.io import load_meta, save_prompt
from diffusion_ao.block_roles.trace import Inputs, zero_probe
from diffusion_ao.minimal_pairs.aggregate import component_names, pair_vectors
from diffusion_ao.minimal_pairs.attribution import PairSettings, PairTask
from diffusion_ao.minimal_pairs.success import (
    overlap_rows, paired_difference, rate_row, score_of, select_neutral, success_frame, wilson,
)
from diffusion_ao.minimal_pairs.swap import (
    SwapBlock, SwapCondition, SwapController, SwapItem, SwapJob, build_specs, swap_candidates,
)
from diffusion_ao.minimal_pairs.x0_attribution import X0PairJob, probed_velocity
from diffusion_ao.steering.attr.vlm_grad import VlmScorer, _decode
from test_component_swap import _forward, _FakeVlm, _metas
from test_steering import _inputs, fake_backend, tiny_transformer


@pytest.fixture(autouse=True)
def _clean_path_env(monkeypatch):
    from diffusion_ao.paths import PATH_ENV

    for var in PATH_ENV.values():
        monkeypatch.delenv(var, raising=False)


def _script(name: str):
    path = Path(__file__).resolve().parents[1] / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"mod_{name}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _FakeScorer:
    """Answer likelihoods from the mean image color (same API as `VlmScorer`; uses the real `image_grad`)."""

    image_grad = VlmScorer.image_grad
    W = {"warm": (2.0, 0.0, -1.0), "cool": (-1.0, 0.0, 2.0), "gray": (0.5, 0.5, 0.5)}

    def encode(self, img):
        return img.mean((2, 3))[0]

    def row_logprobs(self, cas, question, answers):
        return torch.stack([(cas * torch.tensor(self.W[a], dtype=cas.dtype)).sum() for a in answers])

    def generate(self, img, questions, max_new_tokens):
        return ["warm" if float(img[:, 0].mean()) > float(img[:, 2].mean()) else "cool" for _ in questions]


PAIR = {"pair_id": "hue-p1", "attribute": "hue", "tier": "B", "group": "color", "method": "insert", "rank": 0, "seed": 3,
        "text_a": "a dog, in shades of red", "text_b": "a dog, in shades of blue", "value_a": "red", "value_b": "blue",
        "question_id": "dominant_colors"}


def _x0_job(guidance=1.0, ig_steps=4, scan=0):
    be = fake_backend([PAIR["text_a"], PAIR["text_b"]], guidance=guidance, n_steps=6)
    be.transformer.requires_grad_(False)
    s = PairSettings(readout=2, ig_steps=ig_steps, scan_points=scan, answer_max_new_tokens=8, min_delta_m=-1e9,
                     contrast="own", patch=False, use_checkpoint=False)
    return X0PairJob(be, _FakeScorer(), 3, s), be


# ---- velocity and x̂0 gradients -----------------------------------------------------------------------


def test_probed_velocity_matches_transformer():
    tr = tiny_transformer()
    x, enc, pooled, t = _inputs()
    inp = Inputs(x=x, t=t, enc=enc, pooled=pooled)
    with torch.no_grad():
        got = probed_velocity(tr, inp, use_checkpoint=False)
    assert torch.allclose(got, _forward(tr, x, enc, pooled, t), atol=1e-6)


def test_probes_only_cover_the_given_blocks():
    tr = tiny_transformer()
    x, enc, pooled, t = _inputs(b=1)
    inp = Inputs(x=x, t=t, enc=enc, pooled=pooled)
    with torch.no_grad():
        ref = probed_velocity(tr, inp, use_checkpoint=False)
        h_like = tr.pos_embed(x)
    mids = [zero_probe(h_like, 1) for _ in range(2)]
    v = probed_velocity(tr, inp, None, mids, None, use_checkpoint=True)
    assert torch.allclose(v, ref, atol=1e-5)
    g = torch.autograd.grad(v.sum(), mids)
    assert all(float(x.abs().sum()) > 0 for x in g)


def test_two_stage_grads_match_direct_backward():
    job, be = _x0_job(guidance=3.0)
    t = PairTask(PAIR, "which colors ?")
    inp_c, inp_b, (_x0, _xa, emb_a, _emb_b) = job._states([t])
    neg = (emb_a[1], emb_a[1], emb_a[3], emb_a[3])
    u = inp_b.lerp(inp_c, 0.4)
    like = job.tr.pos_embed(u.x).detach()
    grads = job._point_grads(u, neg, "q", "warm", "cool", like)

    x = u.x.clone().requires_grad_(True)
    enc = u.enc.clone().requires_grad_(True)
    pooled = u.pooled.clone().requires_grad_(True)
    r = job.s.readout
    emb_p = zero_probe(like, 1)
    mids = [zero_probe(like, 1) for _ in range(r + 1)]
    outs = [zero_probe(like, 1) for _ in range(r + 1)]
    v_c = probed_velocity(job.tr, Inputs(x=x, t=u.t, enc=enc, pooled=pooled), emb_p, mids, outs, use_checkpoint=False)
    lat = job._latent(x, v_c, job._uncond(u.x, neg))
    img = _decode(job.vae, lat)
    lp = job.scorer.row_logprobs(job.scorer.encode(img), "q", ["warm", "cool"])
    direct = torch.autograd.grad(lp[0] - lp[1], [emb_p, *mids, *outs, x, enc, pooled])
    assert len(grads) == len(direct)
    for a, b in zip(grads, direct):
        assert torch.allclose(a, b, atol=1e-5, rtol=1e-4)


def test_x0_pair_is_complete_and_loads_as_a_map(tmp_path):
    job, _be = _x0_job(guidance=1.0, ig_steps=200)
    res = job.run([PairTask(PAIR, "which colors ?", answers=("warm", "cool"))])[0]
    c = res.meta["checks"]["input"]
    assert res.meta["included"] and res.meta["attributed"] and res.meta["settings"]["reader"] == "x0_vlm"
    assert abs(c["delta_m"]) > 1e-3
    assert abs(c["x"] + c["enc"] + c["pooled"] - c["delta_m"]) < 0.05 * abs(c["delta_m"])   # input-side completeness
    assert set(res.arrays) == {"atp_attn", "atp_attn2", "atp_other", "atp_emb", "dn_attn", "dn_attn2", "dn_other"}
    assert res.arrays["atp_attn"].shape == (3, 2, 2) and res.arrays["atp_other"].shape == (3, 4)
    assert res.arrays["dn_attn"].shape == (3, 2, 2) and res.arrays["dn_other"].shape == (3, 4)    # write-difference magnitude
    assert (res.arrays["dn_attn"] >= 0).all() and res.arrays["dn_other"][:, 3].min() > 0
    assert {"readout", "atp_ig"} == {r["kind"] for r in res.rows}
    save_prompt(tmp_path, res.pair_id, res.rows, res.meta, res.arrays, subdir="per_pair", id_key="pair_id")
    vecs, names = pair_vectors(tmp_path, load_meta(tmp_path, "per_pair", "pair_id"))
    assert list(vecs) == ["hue-p1"] and len(names) == len(vecs["hue-p1"])
    assert names[0].startswith("b00.attn.h00") and all(int(n[1:3]) <= 2 for n in names)


def test_x0_pair_rejects_same_answer_and_skips_attribution():
    job, _be = _x0_job(guidance=3.0, ig_steps=4, scan=2)
    job.scorer.generate = lambda img, qs, n: ["gray" for _ in qs]
    res = job.run([PairTask(PAIR, "which colors ?")])[0]
    assert not res.meta["included"] and res.meta["excluded_reason"] == "same_answer"
    assert set(res.arrays) == {"dn_attn", "dn_attn2", "dn_other"}     # write-difference magnitude is written even for pairs excluded from aggregation
    assert {r["kind"] for r in res.rows} == {"readout"}
    job, _be = _x0_job(guidance=3.0, ig_steps=4, scan=2)
    res = job.run([PairTask(PAIR, "which colors ?", answers=("warm", "cool"))])[0]
    assert res.meta["attributed"] and len(res.meta["checks"]["scan"]) == 3
    with pytest.raises(ValueError):
        job.run([PairTask(PAIR, "q"), PairTask(PAIR, "q")])


# ---- step-specific swaps ----------------------------------------------------------------------------


def test_controller_step_modes():
    tr = tiny_transformer()
    x, enc, pooled, t = _inputs(b=4)
    ref = _forward(tr, x, enc, pooled, t)
    spec = build_specs([(1, 0, "s02", ["b01.mlp"]), (1, 0, "r03_04", ["b01.mlp"])], heads=2)[1]
    w = SwapBlock(tr, 1, spec, 2)
    ctl = SwapController([w], step=9, step_modes={"s02": {2}, "r03_04": {3, 4}})
    assert ctl.modes(2) == frozenset({"all", "s02"}) and ctl.modes(4) == frozenset({"all", "r03_04"})
    assert ctl.modes(9) == frozenset({"all", "single"}) and ctl.modes(None) == frozenset()
    ctl.before_step(0)
    assert torch.equal(_forward(tr, x, enc, pooled, t), ref) and w.calls == 0
    for s in (2, 3, 4):
        ctl.before_step(s)
        assert not torch.equal(_forward(tr, x, enc, pooled, t), ref)
    assert w.calls == 3
    w.close()


def test_swap_job_runs_step_rows_without_ao(tmp_path):
    names = component_names(3, 2, 1)
    every = [names[i] for i in swap_candidates(names)]
    conds = [SwapCondition("s02", "allp", len(every)), SwapCondition("s99", "allp", len(every)),
             SwapCondition("all", "allp", len(every)), SwapCondition("all", "x0", 2)]
    metas = _metas()
    be = fake_backend([t for m in metas for t in (m["text_a"], m["text_b"])], guidance=3.0, n_steps=6)
    be.transformer.requires_grad_(False)
    job = SwapJob(be, None, 3, 2, conds, tmp_path, attn_chunk=3, step_modes={"s02": {2}, "s99": {99}})
    items = [SwapItem(m, {"s02_allp%d" % len(every): every, "s99_allp%d" % len(every): every,
                          "all_allp%d" % len(every): every, "all_x02": []}, {c.name: None for c in conds}, None)
             for m in metas]
    x_end, captured, _calls = job.generate(items)
    assert captured is None
    k = len(job.row_names)
    assert job.row_names[:2] == ["b", "a"] and job.row_names[3] == f"s99_allp{len(every)}"
    row = x_end[:k]
    assert torch.equal(row[3], row[1]) and torch.equal(row[5], row[1])     # steps not run and empty components stay as a
    assert not torch.equal(row[2], row[1]) and not torch.equal(row[4], row[1])


# ---- success rate ----------------------------------------------------------------------------------


def test_score_of_and_wilson():
    sc = {"a": {"red": -1.0, "blue": -3.0}}
    assert score_of(sc, "a", "red", "blue") == -2.0 and score_of(sc, "b", "red", "blue") is None
    assert score_of(None, "a", "red", "blue") is None
    lo, hi = wilson(50, 100)
    assert lo < 0.5 < hi and abs(lo - 0.404) < 0.01
    assert wilson(0, 10)[0] == 0.0 and np.isnan(wilson(0, 0)[0])


def _m(pid, attr, rank=0, conds=(), sel=None):
    return {"pair_id": pid, "attribute": attr, "rank": rank, "value_a": "x", "value_b": "y", "tier": "A", "group": "g",
            "conditions": list(conds), "selection": sel or {}}


def test_select_neutral_uses_only_vlm_and_caps_per_attribute():
    metas = {f"hue-{i}": _m(f"hue-{i}", "hue", rank=i) for i in range(4)} | {"mood-0": _m("mood-0", "mood")}
    ok = {"a": {"x": 0.0, "y": -2.0}, "b": {"x": -2.0, "y": 0.0}}
    vlms = {"hue-0": {"scores": {"a": {"x": 0.0, "y": 1.0}, "b": ok["b"]}},     # dropped because a is on b's side
            "hue-1": {"scores": ok}, "hue-2": {"scores": ok}, "hue-3": {"scores": ok},
            "mood-0": {"scores": {"a": {"x": 0.0, "y": -0.2}, "b": {"x": -0.2, "y": 0.0}}}}   # difference below 0.5
    ids, rows = select_neutral(metas, vlms, 2, 0.5)
    assert ids == ["hue-1", "hue-2"]
    assert {r["attribute"]: (r["pairs"], r["VLM-decidable pairs"], r["pairs used"]) for r in rows} == {"hue": (4, 3, 2), "mood": (1, 0, 0)}


def test_success_frame_counts_broken_as_failure():
    conds = [{"name": "all_ao4", "mode": "all", "sel": "ao", "k": 4}, {"name": "all_x04", "mode": "all", "sel": "x0", "k": 4}]
    metas = {"p": _m("p", "hue", conds=conds, sel={"missing": ["x0"]})}
    sc = {"a": {"x": 0.0, "y": -1.0}, "b": {"x": -1.0, "y": 0.0}, "all_ao4": {"x": -1.0, "y": 0.0},
          "all_x04": {"x": -1.0, "y": 0.0}}
    checks = pd.DataFrame([{"pair_id": "p", "image": "all_x04", "std_ratio": 0.1, "min_dist": 0.3, "broken": True}])
    f = success_frame(metas, {"p": {"scores": sc}}, checks)
    assert dict(zip(f["sel"], f["success"])) == {"ao": True, "x0": False}
    assert dict(zip(f["sel"], f["broken"])) == {"ao": False, "x0": True} and dict(zip(f["sel"], f["missing"]))["x0"]
    r = rate_row(f)
    assert r["n"] == 2 and r["success"] == 1 and r["broken"] == 1 and abs(r["moved"] - 1.0) < 1e-9


def _frame(n=40):
    rows = []
    for i in range(n):
        attr = f"a{i % 4}"
        for k in (4, 16):
            for sel, ok in (("ao", i % 2 == 0 or k == 16), ("x0", i % 4 == 0)):
                rows.append({"pair_id": f"p{i}", "attribute": attr, "sel": sel, "k": k, "success": bool(ok), "s": 1.0,
                             "s_a": -1.0, "s_b": 1.0, "broken": False, "missing": False})
    return pd.DataFrame(rows)


def test_paired_difference_is_paired_and_handles_missing():
    f = _frame()
    d = paired_difference(f, "ao", "x0", [4, 16], 500, seed=1)
    assert d["n"] == 40 and abs(d["rate_a"] - 0.75) < 1e-9 and abs(d["rate_b"] - 0.25) < 1e-9 and abs(d["diff"] - 0.5) < 1e-9
    assert d["lo"] < 0.5 < d["hi"] and d["lo"] > 0.2
    c = paired_difference(f, "ao", "x0", [4, 16], 500, seed=1, cluster=True)
    assert c["n"] == 40 and abs(c["diff"] - 0.5) < 1e-9
    one = paired_difference(f, "ao", "x0", [4], 200)
    assert abs(one["diff"] - 0.25) < 1e-9
    f.loc[f["pair_id"] == "p0", "missing"] = True
    assert paired_difference(f, "ao", "x0", [4, 16], 100)["n"] == 39
    assert paired_difference(f, "ao", "x0", [4, 16], 100, include_missing=True)["n"] == 40
    assert paired_difference(f, "ao", "nope", [4], 10)["n"] == 0


def test_overlap_rows():
    metas = {"p": {"selection": {"ao": ["a", "b", "c", "d"], "x0": ["a", "x", "c", "y"]}}, "q": {"selection": {"ao": [], "x0": ["a"]}}}
    assert overlap_rows(metas, "ao", "x0", [2, 4]) == [{"k": 2, "pairs": 1, "mean overlap": 0.5}, {"k": 4, "pairs": 1, "mean overlap": 0.5}]


# ---- scripts -------------------------------------------------------------------------------------------


def _own_run(tmp_path, name="ao", n=4):
    from test_minimal_pairs import _synthetic_run

    d = tmp_path / name
    d.mkdir()
    run = _synthetic_run(d, n=n)
    for p in (run / "per_pair").glob("*.json"):
        m = json.loads(p.read_text(encoding="utf-8"))
        m["contrast"] = "own"
        p.write_text(json.dumps(m), encoding="utf-8")
    return run


def _pairs():
    from diffusion_ao.minimal_pairs.attributes import attribute

    return [{"pair_id": f"hue-p{k}", "attribute": "hue", "rank": k, "seed": 1, "text_a": "a", "text_b": "b", "tier": "B",
             "group": attribute("hue").group, "value_a": "red", "value_b": "blue"} for k in range(2)]


def test_plan_steps_builds_single_range_and_all_rows(tmp_path):
    mod = _script("110_swap_success")
    run = _own_run(tmp_path)
    items, conds, modes = mod.plan_steps(_pairs(), str(run), [0, 6], [(0, 5)], 3, 0)
    assert modes == {"s00": {0}, "s06": {6}, "r00_05": {0, 1, 2, 3, 4, 5}}
    assert [c.mode for c in conds] == ["s00", "s06", "r00_05", "all"] * 2
    assert {c.sel for c in conds} == {"allp", "top"}
    it = items[0]
    _vec, names, _a = mod.load_map(str(run))
    k_all = len(swap_candidates(names))
    assert len(it.components[f"s06_allp{k_all}"]) == k_all and len(it.components["s06_top3"]) == 3
    assert it.selection["missing"] == []


def test_plan_detect_marks_missing_maps_and_keeps_rows(tmp_path):
    mod = _script("110_swap_success")
    ao = _own_run(tmp_path, "ao")
    x0 = _own_run(tmp_path, "x0")
    for p in (x0 / "per_pair").glob("hue-*.json"):            # case where x̂0 could not build a hue map
        m = json.loads(p.read_text(encoding="utf-8"))
        m["included"] = False
        p.write_text(json.dumps(m), encoding="utf-8")
    items, conds, modes = mod.plan_detect(_pairs(), str(ao), str(x0), [2, 4], 0)
    assert modes is None and [c.name for c in conds] == ["all_ao2", "all_ao4", "all_x02", "all_x04", "all_randm2", "all_randm4"]
    it = items[0]
    assert it.selection["missing"] == ["x0"] and it.components["all_x04"] == [] and len(it.components["all_ao4"]) == 4
    assert it.components["all_ao4"][:2] == it.components["all_ao2"] and not set(it.components["all_randm4"]) & set(it.components["all_ao4"])
    assert it.selection["loo_pairs"]["ao"] == 3
    (x0 / "per_pair" / "hue-p3.json").unlink()                # pairs not processed by 109 are also dropped from the AO map
    items, _c, _m2 = mod.plan_detect(_pairs(), str(ao), str(x0), [2, 4], 0)
    assert items[0].selection["loo_pairs"]["ao"] == 2
    with pytest.raises(SystemExit):                           # runs whose control latents are shared are rejected
        bad = tmp_path / "bad"
        bad.mkdir()
        from test_minimal_pairs import _synthetic_run

        mod.load_map(str(_synthetic_run(bad, n=2)))


def test_detect_summary_end_to_end(tmp_path):
    """Swap generation -> VLM (fake) -> success-rate table."""
    from diffusion_ao.minimal_pairs.swap import score_swap_images, save_result
    from diffusion_ao.minimal_pairs.swap_summary import image_checks

    names = component_names(3, 2, 1)
    cand = [names[i] for i in swap_candidates(names)]
    conds = [SwapCondition("all", s, k) for s in ("ao", "x0", "randm") for k in (2, 4)]
    metas = _metas()
    be = fake_backend([t for m in metas for t in (m["text_a"], m["text_b"])], guidance=3.0, n_steps=6)
    be.transformer.requires_grad_(False)
    job = SwapJob(be, None, 3, 2, conds, tmp_path, attn_chunk=3)
    items = []
    for i, m in enumerate(metas):
        order = list(np.random.default_rng(i).permutation(cand))
        lists = {"ao": order[:4], "x0": order[4:8], "randm": order[8:12], "missing": []}
        items.append(SwapItem(m, {c.name: lists[c.sel][:c.k] for c in conds}, {c.name: None for c in conds}, lists))
    for meta, rows in job.run(items):
        save_result(tmp_path, meta, rows)
    got = load_meta(tmp_path, "per_pair", "pair_id")
    assert score_swap_images(_FakeVlm(), got, tmp_path) == 2
    vlms = load_meta(tmp_path, "vlm", "pair_id")
    f = success_frame(got, vlms, image_checks(tmp_path, got))
    assert len(f) == 2 * len(conds) and set(f["sel"]) == {"ao", "x0", "randm"}
    assert (f["s"] == 0).all() and not f["success"].any()            # _FakeVlm sets s to 0 for swapped images
    mod = _script("110_swap_success")
    assert mod.plot_detect(f, [2, 4]) is not None
    assert paired_difference(f, "ao", "x0", [2, 4], 50)["n"] == 2


def test_neutral_script_selects_pairs_from_table(tmp_path):
    mod = _script("108_neutral_pairs")
    assert mod.KEEP[0] == "pair_id" and mod.SELECTED == "selected_pairs.json"
    mod110 = _script("110_swap_success")
    assert mod110.parse_ranges("0-5,13-27") == [(0, 5), (13, 27)]
    d = tmp_path / "n"
    meta = {k: "x" for k in mod.KEEP}
    meta.update(pair_id="hue-p0", attribute="hue", rank=0, images={"a": "a.png"})
    save_prompt(d, "hue-p0", [], meta, subdir="per_pair", id_key="pair_id")
    (d / "selected_pairs.json").write_text(json.dumps({"pair_ids": ["hue-p0"]}), encoding="utf-8")
    assert [m["pair_id"] for m in mod110.neutral_items(str(d))] == ["hue-p0"]
    (d / "selected_pairs.json").write_text(json.dumps({"pair_ids": ["nope"]}), encoding="utf-8")
    with pytest.raises(SystemExit):
        mod110.neutral_items(str(d))


# ---- up to block 23, spec, lambda, reading difference ---------------------------------------------------


def test_x0_pair_probes_up_to_the_last_block():
    be = fake_backend([PAIR["text_a"], PAIR["text_b"]], guidance=1.0, n_steps=6)
    be.transformer.requires_grad_(False)
    last = len(be.transformer.transformer_blocks) - 1                  # last block (context_pre_only)
    s = PairSettings(readout=last, ig_steps=4, scan_points=0, answer_max_new_tokens=8, min_delta_m=-1e9,
                     contrast="own", patch=False, use_checkpoint=False)
    res = X0PairJob(be, _FakeScorer(), 3, s).run([PairTask(PAIR, "which colors ?", answers=("warm", "cool"))])[0]
    assert res.meta["attributed"] and res.arrays["atp_attn"].shape[0] == last + 1
    assert res.arrays["atp_other"].shape[0] == last + 1


def _extend_run(run: Path, extra: int = 1) -> None:
    """Append later blocks to a 97 own-style run's npz (stand-in for a map measured up to block 23 with 109 --probe-last)."""
    for f in (run / "per_pair").glob("*.npz"):
        z = dict(np.load(f))
        rng = np.random.default_rng(len(f.name))
        z["atp_attn"] = np.concatenate([z["atp_attn"], rng.normal(size=(extra, *z["atp_attn"].shape[1:]))]).astype(np.float32)
        z["atp_other"] = np.concatenate([z["atp_other"], rng.normal(size=(extra, z["atp_other"].shape[1]))]).astype(np.float32)
        np.savez(f, **z)


def test_plan_detect_spec_lambda_and_aligned_x0_map(tmp_path):
    from diffusion_ao.minimal_pairs.success import late_share

    mod = _script("110_swap_success")
    ao = _own_run(tmp_path, "ao")
    x0 = _own_run(tmp_path, "x0")
    _extend_run(x0)
    vec_x0, names_x0, _a = mod.load_map(str(x0))
    _v, names_ao, _b = mod.load_map(str(ao))
    assert len(names_x0) > len(names_ao) and max(int(n[1:3]) for n in names_x0) == 3
    aligned = mod.align_map(vec_x0, names_x0, names_ao)
    pid = next(iter(aligned))
    assert np.allclose(aligned[pid], vec_x0[pid][[names_x0.index(n) for n in names_ao]])
    share = late_share(vec_x0, names_x0, 2)
    assert all(0 < v < 1 for v in share.values())
    pairs = _pairs()
    items, conds, _m = mod.plan_detect(pairs, str(ao), str(x0), [2, 4], 0, spec=True, lams=[0.5, 1.0], lam_k=4)
    names = [c.name for c in conds]
    assert names[:12] == ["all_ao2", "all_ao4", "all_x02", "all_x04", "all_randm2", "all_randm4", "all_ao_spec2",
                          "all_ao_spec4", "all_x0_spec2", "all_x0_spec4", "all_randms2", "all_randms4"]
    assert names[12:] == ["all_ao4_l0.5", "all_x04_l0.5", "all_randm4_l0.5", "all_ao_spec4_l0.5", "all_x0_spec4_l0.5"]
    it = items[0]
    assert it.components["all_ao_spec4_l0.5"] == it.components["all_ao_spec4"] and len(it.components["all_x0_spec4"]) == 4
    assert all(int(n[1:3]) <= 2 for n in it.components["all_x04"] + it.components["all_x0_spec4"])   # candidates are in the same blocks as AO
    assert not set(it.components["all_randms4"]) & set(it.selection["ao_spec"][:4])


def test_lambda_slopes_and_attribute_filter():
    from diffusion_ao.minimal_pairs.success import lam_slopes, paired_difference, slope_difference

    rows = []
    for pid, attr, gain in (("p1", "hue", 1.0), ("p2", "hue", 0.5), ("p3", "mood", 0.2)):
        for sel, f in (("ao", gain), ("x0", gain / 2)):
            for lam in (0.5, 1.0):
                s = -1 + 2 * f * lam                                     # s_a = -1, s_b = 1 -> shift = f*lambda
                rows.append({"pair_id": pid, "attribute": attr, "sel": sel, "k": 4, "lam": lam, "s": s, "s_a": -1.0,
                             "s_b": 1.0, "success": s > 0, "missing": False, "broken": False})
    frame = pd.DataFrame(rows)
    sl = lam_slopes(frame, 4)
    assert len(sl) == 6 and abs(float(sl[(sl.pair_id == "p1") & (sl.sel == "ao")]["slope"].iloc[0]) - 1.0) < 1e-9
    d = slope_difference(sl, "ao", "x0", 100)
    assert d["n"] == 3 and abs(d["diff"] - np.mean([0.5, 0.25, 0.1])) < 1e-9
    whole = paired_difference(frame, "ao", "x0", [4], 0)
    only = paired_difference(frame, "ao", "x0", [4], 0, attrs={"mood"})
    assert whole["n"] == 3 and only["n"] == 1                            # only lambda = 1 rows, filtered by attribute


def test_detect_summary_with_spec_lambda_strata(tmp_path):
    from types import SimpleNamespace

    from diffusion_ao.config import Config
    from diffusion_ao.minimal_pairs.swap import score_swap_images, save_result
    from diffusion_ao.reporting import ExperimentRun

    names = component_names(3, 2, 1)
    cand = [names[i] for i in swap_candidates(names)]
    sels = ("ao", "x0", "randm", "ao_spec", "x0_spec", "randms")
    conds = [SwapCondition("all", s, k) for s in sels for k in (2, 4)]
    conds += [SwapCondition("all", s, 4, lam=0.5) for s in ("ao", "x0", "ao_spec", "x0_spec", "randm")]
    metas = _metas()
    be = fake_backend([t for m in metas for t in (m["text_a"], m["text_b"])], guidance=3.0, n_steps=6)
    be.transformer.requires_grad_(False)
    out = tmp_path / "run"
    job = SwapJob(be, None, 3, 2, conds, out, attn_chunk=3)
    items = []
    for i, m in enumerate(metas):
        order = list(np.random.default_rng(i).permutation(cand))
        lists = {s: order[4 * j:4 * j + 4] for j, s in enumerate(sels)}
        lists["missing"] = []
        items.append(SwapItem(m, {c.name: lists[c.sel][:c.k] for c in conds}, {c.name: None for c in conds}, lists))
    for meta, rows in job.run(items):
        save_result(out, meta, rows)
    assert score_swap_images(_FakeVlm(), load_meta(out, "per_pair", "pair_id"), out) == 2
    x0 = _own_run(tmp_path, "x0")
    _extend_run(x0)
    strata = tmp_path / "strata.json"
    strata.write_text(json.dumps({"hue": {"ao": 0.9, "vlm": 0.6, "gap": 0.3}, "mood": {"ao": 0.8, "vlm": 0.75, "gap": 0.05}}))
    mod = _script("110_swap_success")
    run = ExperimentRun(name="t", config={}, results_root=str(tmp_path / "res"), existing_dir=str(out))
    ao = _own_run(tmp_path, "ao")
    args = SimpleNamespace(design="detect", bootstrap=20, strata=str(strata), x0_run=str(x0), ao_run=str(ao))
    mod.write_summary(args, Config(), run, [6], [2, 4])
    run.finalize(settings={})
    text = (out / "summary.md").read_text(encoding="utf-8")
    for key in ("spec components", "success rate and VLM shift per λ", "slope of VLM shift vs λ", "readout difference",
                "success rate per attribute", "blocks 3-3"):
        assert key in text, key
    assert (out / "plots" / "lambda.png").exists() and (out / "plots" / "detect_spec.png").exists()
    f = pd.read_csv(out / "metrics.csv")
    assert set(f["lam"]) == {0.5, 1.0}
