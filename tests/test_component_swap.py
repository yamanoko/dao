"""Component swaps (SwapBlock / SwapController), component selection, pair-batch generation, VLM, and aggregation (tiny)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from diffusion_ao.activations.x0_decode import decode_latents_to_images
from diffusion_ao.block_roles.ao import AoReader
from diffusion_ao.block_roles.io import load_meta
from diffusion_ao.block_roles.components import attention_parts, block_forward, block_parts
from diffusion_ao.config import Config, MinimalPairsSwapConfig, load_config
from diffusion_ao.minimal_pairs.aggregate import component_names
from diffusion_ao.minimal_pairs.swap import (
    SwapBlock, SwapController, SwapItem, SwapJob, build_specs, conditions, data_write_delta, matched_random,
    parse_component, save_result, score_swap_images, score_values, select_components, swap_candidates, swap_question,
    write_delta,
)
from diffusion_ao.steering.forward import denoise, embed_inputs, read_activations
from diffusion_ao.steering.objective import AoScorer
from test_steering import _inputs, fake_backend, tiny_oracle, tiny_transformer


@pytest.fixture(autouse=True)
def _clean_path_env(monkeypatch):
    from diffusion_ao.paths import PATH_ENV

    for var in PATH_ENV.values():
        monkeypatch.delenv(var, raising=False)


def _block_comps(block: int, heads: int = 2, dual: bool = False) -> list[str]:
    """All components of a block (excluding attn_resid)."""
    names = [f"b{block:02d}.attn.h{h:02d}.{p}" for h in range(heads) for p in ("txt", "img")]
    names += [f"b{block:02d}.attn_bias", f"b{block:02d}.mlp"]
    if dual:
        names += [f"b{block:02d}.attn2.h{h:02d}" for h in range(heads)] + [f"b{block:02d}.attn2_bias"]
    return names


def _forward(tr, x, enc, pooled, t):
    with torch.no_grad():
        return tr(hidden_states=x, encoder_hidden_states=enc, pooled_projections=pooled, timestep=t,
                  return_dict=False)[0]


def _block_inputs(tr, b=2):
    x, enc, pooled, t = _inputs(b=b)
    with torch.no_grad():
        return embed_inputs(tr, x, t, enc, pooled)


# ---- components and selection ---------------------------------------------------------------------


def test_parse_component_and_candidates():
    assert parse_component("b03.attn.h12.txt") == (3, "attn.txt", 12)
    assert parse_component("b00.attn2.h01") == (0, "attn2", 1)
    assert parse_component("b20.mlp") == (20, "mlp", None)
    assert parse_component("b05.attn2_bias") == (5, "attn2_bias", None)
    with pytest.raises(ValueError):
        parse_component("emb")
    names = component_names(3, 2, 1)
    cand = [names[i] for i in swap_candidates(names)]
    assert len(names) == 3 * 2 * 2 + 2 + 3 * 4 and len(cand) == len(names) - 3 - 2
    assert not any(n.endswith("attn_resid") for n in cand)
    assert "b00.attn2_bias" in cand and "b01.attn2_bias" not in cand and "b02.attn2_bias" not in cand


def test_conditions_order_and_names():
    cs = conditions(["single", "all"], [16, 4], random=True)
    assert [c.name for c in cs] == ["single_top4", "single_top16", "single_rand4", "single_rand16",
                                    "all_top4", "all_top16", "all_rand4", "all_rand16"]
    assert [c.name for c in conditions(["all"], [4], random=False)] == ["all_top4"]
    assert [c.name for c in conditions(["all"], [4], random=True, specific=True)] == ["all_top4", "all_spec4",
                                                                                     "all_rand4"]
    cs = conditions(["all"], [4], random=True, specific=True, matched=True, repls=["b", "ab"])
    assert [c.name for c in cs] == ["all_top4", "all_spec4", "all_rand4", "all_randm4", "all_top4_ab",
                                    "all_spec4_ab", "all_rand4_ab", "all_randm4_ab"]
    assert {c.repl for c in cs[4:]} == {"ab"} and cs[7].sel == "randm"
    for bad in (["bogus"], []):
        with pytest.raises(ValueError):
            conditions(["all"], [4], repls=bad)


def test_select_components_matched_random_has_top_kinds():
    names = component_names(4, 3, 2)
    cand = swap_candidates(names)
    rng = np.random.default_rng(2)
    vectors = {f"x{i}": rng.normal(size=len(names)) for i in range(3)}
    for i in range(3):
        for n in ("b00.mlp", "b01.mlp", "b02.attn.h01.txt"):
            vectors[f"x{i}"][names.index(n)] += 5.0              # make the head of top the MLP and text-path components
    attr_of = {pid: "x" for pid in vectors}
    sel = select_components(vectors, names, attr_of, ["x0", "x1"], max_k=6, seed=0, matched=True)
    for s in sel.values():
        top, rm = s["top"], s["randm"]
        assert [parse_component(n)[1] for n in rm] == [parse_component(n)[1] for n in top]
        assert not set(rm) & set(top) and len(set(rm)) == len(rm)
        assert all(n in {names[i] for i in cand} for n in rm)
    assert sel["x0"]["randm"] != sel["x1"]["randm"]
    again = select_components(vectors, names, attr_of, ["x0"], max_k=6, seed=0, matched=True)
    assert again["x0"]["randm"] == sel["x0"]["randm"]
    assert "randm" not in select_components(vectors, names, attr_of, ["x0"], max_k=6, seed=0)["x0"]
    # once the kinds run out, pick from the remaining candidates
    kinds = {0: "mlp", 1: "mlp", 2: "attn.img", 3: "attn.img"}
    out = matched_random([0], ["mlp", "mlp", "mlp"], kinds, np.random.default_rng(0))
    assert out[0] == 1 and set(out[1:]) == {2, 3}


def test_select_components_specific_subtracts_common_map():
    names = component_names(3, 2, 1)
    cand = swap_candidates(names)
    rng = np.random.default_rng(1)
    common = np.zeros(len(names))
    common[cand[0]] = 10.0                                    # component large for all attributes (in top but not in spec)
    vectors = {f"{a}{i}": common + rng.normal(size=len(names)) for a in "xyz" for i in range(3)}
    vectors["x0"][cand[1]] += 5.0
    vectors["x1"][cand[1]] += 5.0
    vectors["x2"][cand[1]] += 5.0                             # component specific to attribute x
    attr_of = {pid: pid[0] for pid in vectors}
    sel = select_components(vectors, names, attr_of, ["x0", "y0"], max_k=4, seed=0, specific=True)
    assert sel["x0"]["top"][:2] == [names[cand[0]], names[cand[1]]]
    assert sel["x0"]["spec"][0] == names[cand[1]] and names[cand[0]] not in sel["x0"]["spec"][:2]
    own = (vectors["x1"] + vectors["x2"]) / 2                 # leave-one-out map
    ym = np.mean([vectors[f"y{i}"] for i in range(3)], axis=0)
    zm = np.mean([vectors[f"z{i}"] for i in range(3)], axis=0)
    spec = (own - (own + ym + zm) / 3)[cand]
    assert sel["x0"]["spec"] == [names[cand[i]] for i in np.argsort(-spec, kind="stable")[:4]]
    assert np.allclose(sel["x0"]["spec_values"], np.sort(spec)[::-1][:4])
    assert "spec" not in select_components(vectors, names, attr_of, ["x0"], max_k=4, seed=0)["x0"]


def test_select_components_exclude_kinds_drops_mlp():
    names = component_names(3, 2, 1)
    cand = swap_candidates(names)
    mlp = [i for i in cand if parse_component(names[i])[1] == "mlp"]
    rng = np.random.default_rng(2)
    vectors = {f"{a}{i}": rng.normal(size=len(names)) for a in "xy" for i in range(3)}
    for v in vectors.values():
        v[mlp] += 100.0                                       # MLPs dominate the top of the map
    attr_of = {pid: pid[0] for pid in vectors}
    full = select_components(vectors, names, attr_of, ["x0"], max_k=4, seed=0, matched=True, specific=True,
                             matched_spec=True)
    assert all(parse_component(n)[1] == "mlp" for n in full["x0"]["top"][:len(mlp)])
    sel = select_components(vectors, names, attr_of, ["x0"], max_k=4, seed=0, matched=True, specific=True,
                            matched_spec=True, exclude_kinds=("mlp",))
    for key in ("top", "spec", "randm", "randms"):
        assert sel["x0"][key] and all(parse_component(n)[1] != "mlp" for n in sel["x0"][key]), key
    rest = [i for i in cand if i not in mlp]
    own = np.mean([vectors[f"x{i}"] for i in (1, 2)], axis=0)[rest]
    assert sel["x0"]["top"] == [names[rest[i]] for i in np.argsort(-own, kind="stable")[:4]]


def test_select_components_leave_one_out_and_deterministic():
    names = component_names(3, 2, 1)
    cand = swap_candidates(names)
    rng = np.random.default_rng(0)
    vectors = {f"x{i}": rng.normal(size=len(names)) for i in range(3)}
    vectors |= {f"y{i}": rng.normal(size=len(names)) for i in range(2)}
    vectors["z0"] = rng.normal(size=len(names))
    attr_of = {pid: pid[0] for pid in vectors}
    sel = select_components(vectors, names, attr_of, ["x0", "y1", "z0"], max_k=5, seed=0)
    assert set(sel) == {"x0", "y1"}                                   # z has no other pair of the same attribute
    mean = (vectors["x1"] + vectors["x2"]) / 2
    expect = [names[cand[i]] for i in np.argsort(-mean[cand], kind="stable")[:5]]
    assert sel["x0"]["top"] == expect and sel["x0"]["loo_pairs"] == 2
    assert sel["y1"]["top"][0] == names[cand[int(np.argmax(vectors["y0"][cand]))]]
    assert np.all(np.diff(sel["x0"]["top_values"]) <= 0)
    for s in sel.values():
        assert len(set(s["rand"])) == 5 and all(n in {names[i] for i in cand} for n in s["rand"])
    again = select_components(vectors, names, attr_of, ["x0", "y1"], max_k=5, seed=0)
    assert again["x0"]["rand"] == sel["x0"]["rand"] and again["y1"]["top"] == sel["y1"]["top"]
    assert select_components(vectors, names, attr_of, ["x0"], max_k=5, seed=1)["x0"]["rand"] != sel["x0"]["rand"]
    assert "rand" not in select_components(vectors, names, attr_of, ["x0"], max_k=5, seed=0, random=False)["x0"]


def test_build_specs_masks_and_errors():
    specs = build_specs([(2, 0, "single", ["b00.attn.h01.txt", "b00.mlp", "b01.attn_bias"]),
                         (3, 0, "all", ["b00.attn.h00.img", "b00.attn2.h01", "b00.attn2_bias"])], heads=2)
    assert sorted(specs) == [0, 1]
    s0 = specs[0]
    assert s0.rows == [2, 3] and s0.srcs == [(0,), (0,)] and s0.modes == ["single", "all"]
    assert s0.txt.tolist() == [[False, True], [False, False]] and s0.img.tolist() == [[False, False], [True, False]]
    assert s0.attn2.tolist() == [[False, False], [False, True]] and s0.mlp.tolist() == [True, False]
    assert s0.attn2_bias.tolist() == [False, True] and specs[1].attn_bias.tolist() == [True]
    assert build_specs([(2, (0, 1), "all", ["b00.mlp"])], heads=2)[0].srcs == [(0, 1)]
    with pytest.raises(ValueError):
        build_specs([(2, (), "all", ["b00.mlp"])], heads=2)
    with pytest.raises(ValueError):
        build_specs([(1, 0, "all", ["b00.attn_resid"])], heads=2)
    with pytest.raises(ValueError):
        build_specs([(1, 0, "all", ["b00.attn.h05.img"])], heads=2)


# ---- swap correctness -------------------------------------------------------------------------------


def test_self_swap_is_identity():
    tr = tiny_transformer()
    x, enc, pooled, t = _inputs(b=3)
    ref = _forward(tr, x, enc, pooled, t)
    comps = _block_comps(0, dual=True) + _block_comps(1) + _block_comps(2) + _block_comps(3)
    specs = build_specs([(r, r, "all", comps) for r in range(3)], heads=2)
    ws = [SwapBlock(tr, layer, specs[layer], 3) for layer in sorted(specs)]
    SwapController(ws, step=5).before_step(0)
    got = _forward(tr, x, enc, pooled, t)
    assert all(w.calls == 1 for w in ws)
    assert torch.equal(got, ref)
    for w in reversed(ws):
        w.close()
    assert not any(isinstance(b, SwapBlock) for b in tr.transformer_blocks)


@pytest.mark.parametrize("layer,dual", [(0, True), (1, False)])
def test_full_block_swap_copies_source_write(layer, dual):
    tr = tiny_transformer()
    h, e, temb = _block_inputs(tr)
    blk = tr.transformer_blocks[layer]
    with torch.no_grad():
        e_ref, h_ref = block_forward(blk, h, e, temb)
        parts = block_parts(blk, h, e, temb, h_ref)
    spec = build_specs([(0, 1, "all", _block_comps(layer, dual=dual))], heads=2)[layer]
    w = SwapBlock(tr, layer, spec, 2)
    w.active_modes = frozenset({"all"})
    with torch.no_grad():
        e_out, h_out = w(h, e, temb)
    # row 0's write = row 1's write + (resid[0] - resid[1]) (decomposition rounding residual is not swapped)
    tol = float((parts.resid[0] - parts.resid[1]).abs().max()) + 1e-5
    assert torch.allclose(h_out[0] - h[0], h_ref[1] - h[1], atol=tol)
    assert not torch.allclose(h_out[0], h_ref[0], atol=1e-3)
    assert torch.equal(h_out[1], h_ref[1])          # the source row is unchanged
    assert torch.equal(e_out, e_ref)                # the text side is not swapped
    w.close()


@pytest.mark.parametrize("layer,dual", [(0, True), (1, False)])
def test_mean_swap_writes_average_of_sources(layer, dual):
    tr = tiny_transformer()
    h, e, temb = _block_inputs(tr, b=4)
    blk = tr.transformer_blocks[layer]
    comps = _block_comps(layer, dual=dual)
    with torch.no_grad():
        e_ref, h_ref = block_forward(blk, h, e, temb)
        parts = block_parts(blk, h, e, temb, h_ref)
    # row 0 takes the mean of rows 1 and 2, row 3 takes row 1 (single-row swap), mixed in the same block
    spec = build_specs([(0, (1, 2), "all", comps), (3, 1, "all", comps)], heads=2)[layer]
    w = SwapBlock(tr, layer, spec, 4, attn_chunk=2)
    w.active_modes = frozenset({"all"})
    with torch.no_grad():
        e_out, h_out = w(h, e, temb)
    w.close()
    mean_write = ((h_ref[1] - h[1]) + (h_ref[2] - h[2])) / 2
    tol = float((parts.resid[0] - (parts.resid[1] + parts.resid[2]) / 2).abs().max()) + 1e-5
    assert torch.allclose(h_out[0] - h[0], mean_write, atol=tol)
    assert torch.equal(h_out[1], h_ref[1]) and torch.equal(h_out[2], h_ref[2]) and torch.equal(e_out, e_ref)
    # a single-row swap is the same whether or not mixed with mean rows
    alone = build_specs([(3, 1, "all", comps)], heads=2)[layer]
    w = SwapBlock(tr, layer, alone, 4)
    w.active_modes = frozenset({"all"})
    with torch.no_grad():
        _, h_alone = w(h, e, temb)
    w.close()
    assert torch.allclose(h_out[3], h_alone[3], atol=1e-6)


def test_write_delta_mean_matches_average_of_single_sources():
    tr = tiny_transformer()
    h, e, temb = _block_inputs(tr, b=3)
    blk = tr.transformer_blocks[0]
    from diffusion_ao.block_roles.components import _norm1, _norm1_context

    with torch.no_grad():
        n1, gate, *_ = _norm1(blk, h, temb)
        ne = _norm1_context(blk, e, temb)[0]
        m_txt = torch.tensor([[True, False]])
        m_img = torch.tensor([[False, True]])
        m_bias = torch.tensor([True])
        rows = torch.tensor([0])
        d1 = write_delta(blk.attn, n1, ne, gate, rows, torch.tensor([1]), m_txt, m_img, m_bias)
        d2 = write_delta(blk.attn, n1, ne, gate, rows, torch.tensor([2]), m_txt, m_img, m_bias)
        dm = write_delta(blk.attn, n1, ne, gate, rows, torch.tensor([[1, 2]]), m_txt, m_img, m_bias)
        same = write_delta(blk.attn, n1, ne, gate, rows, torch.tensor([[1, 1]]), m_txt, m_img, m_bias)
    assert torch.allclose(dm, (d1 + d2) / 2, atol=1e-6)
    assert torch.allclose(same, d1, atol=1e-6)


def test_single_parts_match_block_parts():
    tr = tiny_transformer()
    h, e, temb = _block_inputs(tr)
    blk = tr.transformer_blocks[0]
    with torch.no_grad():
        _e, h_ref = block_forward(blk, h, e, temb)
        parts = block_parts(blk, h, e, temb, h_ref)
        n1, gate, *_rest = blk.norm1(h, emb=temb)
        ne = blk.norm1_context(e, emb=temb)[0]
    W = blk.attn.to_out[0].weight.float()
    d = parts.z_txt.shape[-1]

    def head_write(z, g, i, hh, w=W):
        return g[i][None] * (z[i, hh] @ w[:, hh * d:(hh + 1) * d].t())

    rows, srcs = torch.tensor([0]), torch.tensor([1])
    m = torch.tensor([[False, True]])
    none = torch.zeros(1, 2, dtype=torch.bool)
    with torch.no_grad():
        got = write_delta(blk.attn, n1, ne, gate, rows, srcs, m, none, torch.tensor([False]))
    expect = head_write(parts.z_txt, parts.gate, 1, 1) - head_write(parts.z_txt, parts.gate, 0, 1)
    assert torch.allclose(got[0], expect, atol=1e-6)
    # None if no component selected; bias only gives (gate[s] - gate[r]) ⊙ b_O
    assert write_delta(blk.attn, n1, ne, gate, rows, srcs, none, none, torch.tensor([False])) is None
    with torch.no_grad():
        got_b = write_delta(blk.attn, n1, ne, gate, rows, srcs, none, none, torch.tensor([True]))
    b_o = blk.attn.to_out[0].bias.float()
    assert torch.allclose(got_b[0], ((parts.gate[1] - parts.gate[0]) * b_o).expand_as(got_b[0]), atol=1e-6)

    # SwapBlock output = block_forward with the same difference added at site mid (row 0 only)
    for comps, delta in ((["b00.attn.h01.txt"], expect), (["b00.attn_bias"], got_b[0])):
        spec = build_specs([(0, 1, "all", comps)], heads=2)[0]
        w = SwapBlock(tr, 0, spec, 2)
        w.active_modes = frozenset({"all"})
        probe = torch.zeros_like(h)
        probe[0] = delta
        with torch.no_grad():
            _, h_out = w(h, e, temb)
            _, h_exp = block_forward(blk, h, e, temb, mid_probe=probe)
        assert torch.allclose(h_out, h_exp, atol=1e-6)
        w.close()

    # attn2 heads: match the decomposition's z2
    with torch.no_grad():
        n2 = blk.norm1(h, emb=temb)[5]
        g2 = blk.norm1(h, emb=temb)[6]
        got2 = write_delta(blk.attn2, n2, None, g2, rows, srcs, None, torch.tensor([[True, False]]),
                           torch.tensor([False]))
    W2 = blk.attn2.to_out[0].weight.float()
    expect2 = head_write(parts.z2, parts.gate2, 1, 0, W2) - head_write(parts.z2, parts.gate2, 0, 0, W2)
    assert torch.allclose(got2[0], expect2, atol=1e-6)

    # MLP: replace the write with the source row's
    spec = build_specs([(0, 1, "all", ["b00.mlp"])], heads=2)[0]
    w = SwapBlock(tr, 0, spec, 2)
    w.active_modes = frozenset({"all"})
    with torch.no_grad():
        _, h_out = w(h, e, temb)
    assert torch.allclose(h_out[0] - (h_ref[0] - parts.mlp[0]), parts.mlp[1], atol=1e-6)
    w.close()


def test_head_subset_matches_full_attention_parts():
    tr = tiny_transformer()
    h, e, temb = _block_inputs(tr)
    blk = tr.transformer_blocks[1]
    with torch.no_grad():
        n1 = blk.norm1(h, emb=temb)[0]
        ne = blk.norm1_context(e, emb=temb)[0]
        zi, zt = attention_parts(blk.attn, n1, ne)
        zi1, zt1 = attention_parts(blk.attn, n1, ne, head_idx=torch.tensor([1]))
    assert torch.allclose(zi1[:, 0], zi[:, 1]) and torch.allclose(zt1[:, 0], zt[:, 1])


def test_controller_steps_cfg_and_capture():
    tr = tiny_transformer()
    x, enc, pooled, t = _inputs(b=4)     # CFG batch: rows 0-1 unconditional, rows 2-3 conditional (n_rows = 2)
    ref = _forward(tr, x, enc, pooled, t)
    comps = ["b01.mlp", "b01.attn.h00.img"]
    for cfg_both in (True, False):
        spec = build_specs([(1, 0, "single", comps)], heads=2)[1]
        w = SwapBlock(tr, 1, spec, 2, cfg_both=cfg_both, capture=True)
        outs = []
        hook = w.register_forward_hook(lambda m, a, o: outs.append(o[1].detach().clone()))
        ctl = SwapController([w], step=3)
        ctl.before_step(0)
        off = _forward(tr, x, enc, pooled, t)
        assert torch.equal(off, ref) and w.calls == 0 and w.captured is None
        ctl.before_step(3)
        on = _forward(tr, x, enc, pooled, t)
        assert w.calls == 1 and w.capturing
        assert torch.equal(on[[0, 2]], ref[[0, 2]])                  # the source rows are unchanged
        assert not torch.allclose(on[3], ref[3])                       # the conditional side is swapped
        assert torch.equal(on[1], ref[1]) != cfg_both                  # the unconditional side only with cfg_both
        assert torch.equal(w.captured, outs[-1][2:])                   # the captured value is the conditional block output
        ctl.before_step(None)
        assert not w.active_modes and not w.capturing
        hook.remove()
        w.close()
    spec = build_specs([(1, 0, "all", comps)], heads=2)[1]
    w = SwapBlock(tr, 1, spec, 2)
    ctl = SwapController([w], step=3)
    for i in (0, 5):
        ctl.before_step(i)
        assert not torch.allclose(_forward(tr, x, enc, pooled, t)[3], ref[3])
    with pytest.raises(ValueError):
        w(torch.zeros(3, 16, 16), torch.zeros(3, 5, 16), torch.zeros(3, 16))   # row count mismatch
    w.close()
    with pytest.raises(ValueError):
        SwapBlock(tr, 1, build_specs([(1, 0, "all", ["b01.attn2.h00"])], heads=2)[1], 2)   # block 1 has no attn2


# ---- pair-batch generation --------------------------------------------------------------------------


def _metas():
    base = {"tier": "B", "group": "color", "method": "insert", "rank": 0, "contrast": "own", "images": None,
            "m_c": 0.4, "m_b": -0.2, "delta_m": 0.6}
    return [
        {**base, "pair_id": "hue-p1", "attribute": "hue", "seed": 3, "text_a": "a dog, in shades of red",
         "text_b": "a dog, in shades of blue", "value_a": "red", "value_b": "blue", "question_id": "dominant_colors",
         "question": "which colors ?", "answers": {"c": "mostly red and orange", "b": "mostly blue"}},
        {**base, "pair_id": "mood-p2", "attribute": "mood", "tier": "A", "group": "mood", "seed": 5,
         "text_a": "a gloomy street", "text_b": "a cheerful street", "value_a": "gloomy", "value_b": "cheerful",
         "question_id": "mood", "question": "what mood ?", "answers": {"c": "gloomy and dark", "b": "bright"}},
    ]


def _items(conds, names):
    rng = np.random.default_rng(0)
    vectors = {m["pair_id"]: rng.normal(size=len(names)) for m in _metas()}
    out = []
    for i, m in enumerate(_metas()):
        cand = [names[j] for j in swap_candidates(names)]
        order = list(np.random.default_rng(i).permutation(cand))
        mk = max(c.k for c in conds)
        sel = {"top": order[:mk], "rand": order[::-1][:mk], "spec": order[1:mk + 1], "randm": order[2:mk + 2]}
        comps = {c.name: sel[c.sel][:c.k] for c in conds}
        lin = {c.name: None if c.repl == "data" else float(sum(vectors[m["pair_id"]][names.index(x)]
                                                                  for x in comps[c.name])) for c in conds}
        out.append(SwapItem(m, comps, lin, sel))
    return out


def _job(tmp_path, conds, guidance=3.0):
    texts = [t for m in _metas() for t in (m["text_a"], m["text_b"])]
    be = fake_backend(texts, guidance=guidance, n_steps=6)
    be.transformer.requires_grad_(False)
    reader = AoReader(AoScorer(tiny_oracle(), device="cpu", stream="img"), float(be.sigmas[3]), 3)
    return SwapJob(be, reader, 3, 2, conds, tmp_path, attn_chunk=3, ao_batch=8), be, reader


class _FakeVlm:
    """a favors v_a, b favors v_b, and swapped images sit in between (s(a) = -1, s(b) = 1, s(swap) = 0)."""

    def score_many(self, reqs, answers, desc=""):
        out = []
        for req, ans in zip(reqs, answers):
            name = Path(req["images"][0]).stem
            if name == "a":
                out.append(0.0 if ans in ("red", "gloomy") else -1.0)
            elif name == "b":
                out.append(0.0 if ans in ("blue", "cheerful") else -1.0)
            else:
                out.append(-0.5)
        return out


def test_swap_job_generates_and_summarizes(tmp_path):
    from diffusion_ao.minimal_pairs.swap_summary import SwapSummary, ratio_ci

    conds = conditions(["single", "all"], [2, 6], random=True, specific=True)
    names = component_names(3, 2, 1)
    job, be, reader = _job(tmp_path, conds)
    items = _items(conds, names)
    res = job.run(items)
    assert [m["pair_id"] for m, _ in res] == ["hue-p1", "mood-p2"]
    rows_all = job.row_names
    assert rows_all[:2] == ["b", "a"] and len(rows_all) == 2 + len(conds)

    for (meta, rows), it in zip(res, items):
        assert set(meta["m"]) == set(rows_all) and set(meta["images"]) == set(rows_all)
        assert all((tmp_path / p).exists() for p in meta["images"].values())
        assert meta["pixel_diff"]["a"] == 0.0 and meta["pixel_diff"]["b"] > 0
        assert meta["components"] == it.components and meta["linear"] == it.linear
        assert {r["metric"] for r in rows} >= {"pixel_diff", "m", "brightness"}
        # swapped forward count: every step for blocks with all rows, at least step 3 for the readout block
        assert meta["swap_calls"]["2"] >= 1
        save_result(tmp_path, meta, rows)

    # rows a and b match generation without swaps (per pair and alone)
    with torch.no_grad():
        for meta, _ in res:
            m = next(x for x in _metas() if x["pair_id"] == meta["pair_id"])
            x0 = be.initial([m["seed"]])
            for row, text in (("a", m["text_a"]), ("b", m["text_b"])):
                emb = be.embeds_for([text])
                x_end = denoise(be.pipe, x0, be.sigmas, emb, be.guidance_scale)
                im = np.asarray(decode_latents_to_images(be.pipe.vae, x_end)[0], dtype=np.float32)
                got = np.asarray(Image.open(tmp_path / meta["images"][row]).convert("RGB"), dtype=np.float32)
                assert np.abs(im - got).max() <= 1.0
                # M is measured at readout block 2 of the conditional forward at step 3
                x3 = be.prefix(x0, emb, 3)
                acts = read_activations(be.pipe, x3, be.sigmas[3], emb, [2], mode="none")[2]["img"]
                lp = reader.logprob(torch.cat([acts, acts]), [2, 2], [m["question"]] * 2,
                                    [m["answers"]["c"], m["answers"]["b"]])
                assert abs(float(lp[0] - lp[1]) - meta["m"][row]) < 1e-4

    # swapping changes the image (all with large k)
    meta0 = res[0][0]
    assert meta0["pixel_diff"]["all_top6"] > 0

    # VLM and aggregation
    vlm = _FakeVlm()
    metas = load_meta(tmp_path, "per_pair", "pair_id")
    assert score_swap_images(vlm, metas, tmp_path) == 2
    assert score_swap_images(vlm, metas, tmp_path) == 0           # resume (finished items are skipped)
    s = SwapSummary(tmp_path, min_gap=0.5, n_boot=50, examples=2)
    vl = s.df[s.df["metric"] == "vlm"]
    assert len(vl) == 2 * len(conds) and vl["valid"].all()
    assert np.allclose(vl["ratio"], 0.5)
    tab = s.conditions_table()
    assert len(tab) == len(conds) and tab[0]["VLM shift"].startswith("0.500")
    assert {r["attribute"] for r in s.pair_table()} == {"hue", "mood"}
    ao = s.df[s.df["metric"] == "ao"]
    assert len(ao) == 2 * len(conds)
    lin = s.df[s.df["metric"] == "linear"]
    assert np.allclose(lin["ratio"].to_numpy(),
                       [res[i][0]["linear"][c.name] for i in range(2) for c in conds])
    assert s.baseline_check()[2]["check"].startswith("M[a]−M[b]")
    assert s.tier_table() and s.attr_table("vlm")
    s.plot_k()
    s.plot_attr()
    s.plot_ao_linear()
    assert len(s.plot_examples()) == 2
    assert {n for n, _, _ in s.figures} == {"k_curves", "attr_vlm", "ao_linear", "examples"}
    r, lo, hi = ratio_ci(np.array([1.0, 2.0, 3.0]), np.array([2.0, 2.0, 2.0]), 200)
    assert abs(r - 1.0) < 1e-9 and lo <= r <= hi


def test_swap_job_mean_rows_and_broken_checks(tmp_path):
    from diffusion_ao.minimal_pairs.swap_summary import SwapSummary, image_checks

    conds = conditions(["all"], [2, 6], random=False, matched=True, repls=["b", "ab"])
    names = component_names(3, 2, 1)
    job, be, reader = _job(tmp_path, conds)
    items = _items(conds, names)
    res = job.run(items)
    for meta, rows in res:
        assert [c["repl"] for c in meta["conditions"]] == ["b"] * 4 + ["ab"] * 4
        assert {"all_top6_ab", "all_randm2"} <= set(meta["images"])
        # the mean row lies between a and b (closer to a than the row that swaps the same components to b)
        assert meta["pixel_diff"]["all_top6_ab"] > 0
        save_result(tmp_path, meta, rows)
    metas = load_meta(tmp_path, "per_pair", "pair_id")
    score_swap_images(_FakeVlm(), metas, tmp_path)
    s = SwapSummary(tmp_path, min_gap=0.5, n_boot=20, examples=2)
    assert s.multi_repl and set(s.df["repl"]) == {"b", "ab"}
    tab = s.conditions_table()
    assert [r["replacement"] for r in tab] == ["b"] * 4 + ["ab"] * 4
    ch = image_checks(tmp_path, metas, workers=2)
    assert len(ch) == 2 * (2 + len(conds)) and not ch.loc[ch["image"].isin(["a", "b"]), "min_dist"].any()
    bt = s.broken_table()
    assert [r["mode"] for r in bt[:2]] == ["(baseline a)", "(counterpart b)"] and len(bt) == 2 + len(conds)
    assert all(r["images"] == 2 for r in bt)
    # (pair, condition) combos judged broken are excluded
    s.checks = ch.assign(broken=ch["image"] == "all_top2")
    kept = s.unbroken_frame()
    assert "all_top2" not in set(kept["condition"]) and len(kept) < len(s.df)
    s.plot_k()
    assert len(s.plot_examples()) == 2


def test_swap_question_lists_pair_values_when_no_table():
    assert "Answer with exactly one of: red" in swap_question("hue", "red", "blue")
    q = swap_question("main_subject", "dog", "cat")
    assert q.endswith("Answer with exactly one of: dog, cat.")


# ---- plan (script), config, checks ---------------------------------------------------------------------


def test_swap_config_defaults_and_validation(tmp_path):
    sc = Config().minimal_pairs.swap
    assert sc.ks == [4, 16, 64] and sc.modes == ["single", "all"] and sc.cfg_both and sc.n_per_attr == 3
    assert sc.random and not sc.specific and not sc.random_matched and sc.replace == ["b"]
    assert MinimalPairsSwapConfig(ks=[64, 4, 4]).ks == [4, 64]
    assert MinimalPairsSwapConfig(replace=["b", "ab", "b"]).replace == ["b", "ab"]
    for bad in ({"modes": ["bogus"]}, {"modes": []}, {"ks": []}, {"ks": [0]}, {"pair_batch": 0},
                {"n_per_attr": 0}, {"examples": -1}, {"replace": []}, {"replace": ["zero"]}):
        with pytest.raises(ValueError):
            MinimalPairsSwapConfig(**bad)
    p = tmp_path / "c.yaml"
    p.write_text("minimal_pairs:\n  swap:\n    ks: [8]\n    n_per_attr: null\n", encoding="utf-8")
    c = load_config(p)
    assert c.minimal_pairs.swap.ks == [8] and c.minimal_pairs.swap.n_per_attr is None
    p.write_text("minimal_pairs:\n  swap:\n    bogus: 1\n", encoding="utf-8")
    with pytest.raises(KeyError):
        load_config(p)


def test_checks_swap_stage(tmp_path):
    from diffusion_ao.checks import MINIMAL_PAIR_STAGES, check_stage

    assert "minimal_pairs_swap" in MINIMAL_PAIR_STAGES
    cfg = Config()
    cfg.paths.root = str(tmp_path)
    probs = check_stage(cfg, "minimal_pairs_swap")
    assert any("97 own" in p for p in probs) and any("checkpoint" in p for p in probs)
    probs = check_stage(cfg, "minimal_pairs_swap", eval_run=str(tmp_path / "nope"))
    assert any("per_pair" in p for p in probs)


# ---- dataset-wide mean ------------------------------------------------------------------------------


def test_conditions_with_data_sels_and_speco_selection():
    cs = conditions(["all"], [2, 4], random=True, data_sels=["speco", "spec"])
    assert [c.name for c in cs] == ["all_top2", "all_top4", "all_rand2", "all_rand4", "all_spec2_data", "all_spec4_data",
                                    "all_speco2_data", "all_speco4_data"]
    with pytest.raises(ValueError):
        conditions(["all"], [2], repls=["data"])
    names = component_names(4, 3, 2)
    cand = swap_candidates(names)
    rng = np.random.default_rng(3)
    vectors = {f"{a}{i}": rng.normal(size=len(names)) for a in "xyz" for i in range(3)}
    attr_of = {pid: pid[0] for pid in vectors}
    group_of = {"x": "g1", "y": "g1", "z": "g2"}
    sel = select_components(vectors, names, attr_of, ["x0", "z1"], max_k=5, seed=0, other=True, group_of=group_of)
    assert sel["x0"]["speco_attr"] == "z" and sel["z1"]["speco_attr"] in {"x", "y"}
    for pid, s in sel.items():
        assert len(s["speco"]) == 5 and not set(s["speco"]) & set(s["spec"])     # disjoint from its own spec
    # ordered by z's map minus the all-attribute mean map (excluding x0's spec)
    own = (vectors["x1"] + vectors["x2"]) / 2
    zm = np.mean([vectors[f"z{i}"] for i in range(3)], axis=0)
    ym = np.mean([vectors[f"y{i}"] for i in range(3)], axis=0)
    common = (own + ym + zm) / 3
    vals = (zm - common)[cand]
    expect = [names[cand[i]] for i in np.argsort(-vals, kind="stable") if names[cand[i]] not in sel["x0"]["spec"]][:5]
    assert sel["x0"]["speco"] == expect
    with pytest.raises(ValueError):
        select_components(vectors, names, attr_of, ["x0"], max_k=5, seed=0, other=True,
                          group_of={"x": "g", "y": "g", "z": "g"})


def test_needed_parts_and_store_fetch():
    from diffusion_ao.minimal_pairs.data_mean import DataMeanStore, head_keys, needed_parts

    parts = needed_parts([["b00.attn.h01.img", "b00.attn2.h00", "b01.mlp", "b01.attn_bias"],
                          ["b00.attn.h01.txt", "b00.attn.h00.img"]])
    assert parts[0] == {"img": {0, 1}, "txt": {1}, "attn2": {0}, "mlp": False}
    assert parts[1] == {"img": set(), "txt": set(), "attn2": set(), "mlp": True}      # bias not included
    assert head_keys(parts[0]) == [("img", 0), ("img", 1), ("txt", 1), ("attn2", 0)]
    st = DataMeanStore(parts, 2)
    st.put(0, 0, torch.ones(2, 4, 3, 2), None)
    got = st.fetch(0, 0, "cpu")
    assert got["heads"].dtype == torch.bfloat16 and got["mlp"] is None and got["index"][("txt", 1)] == 2
    with pytest.raises(KeyError):
        st.fetch(0, 5, "cpu")


@pytest.mark.parametrize("layer,dual", [(0, True), (1, False)])
def test_collect_block_keeps_forward_and_sums_parts(layer, dual):
    from diffusion_ao.minimal_pairs.data_mean import CollectBlock, needed_parts

    tr = tiny_transformer()
    h, e, temb = _block_inputs(tr, b=4)                     # treated as the CFG layout [2 unconditional; 2 conditional]
    blk = tr.transformer_blocks[layer]
    comps = [n for n in _block_comps(layer, dual=dual) if "bias" not in n]
    part = needed_parts([comps])[layer]
    with torch.no_grad():
        e_ref, h_ref = block_forward(blk, h, e, temb)
    w = CollectBlock(tr, layer, part, head_chunk=1, row_chunk=3)
    w.reset(h.shape[1], blk.attn.inner_dim // blk.attn.heads, h.shape[-1], "cpu")
    w.active, w.n_prompts = True, 2
    with torch.no_grad():
        e_out, h_out = w(h, e, temb)
    w.close()
    assert torch.equal(h_out, h_ref) and (e_ref is None or torch.equal(e_out, e_ref))
    from diffusion_ao.block_roles.components import _norm1, _norm1_context

    with torch.no_grad():
        n1, _g, shift, scale, _gm, n2, _g2 = _norm1(blk, h, temb)
        ne = _norm1_context(blk, e, temb)[0]
        z_img, z_txt = attention_parts(blk.attn, n1, ne)
    k = w.keys.index(("txt", 1))
    assert torch.allclose(w.acc_heads[0, k], z_txt[:2, 1].sum(0), atol=1e-5)
    assert torch.allclose(w.acc_heads[1, w.keys.index(("img", 0))], z_img[2:, 0].sum(0), atol=1e-5)
    if dual:
        z2, _ = attention_parts(blk.attn2, n2)
        assert torch.allclose(w.acc_heads[1, w.keys.index(("attn2", 1))], z2[2:, 1].sum(0), atol=1e-5)
    assert w.acc_mlp is not None and w.acc_mlp.shape == (2, h.shape[1], h.shape[-1])


def test_data_write_delta_matches_manual_formula():
    from diffusion_ao.block_roles.components import _norm1, _norm1_context
    from diffusion_ao.minimal_pairs.data_mean import head_keys

    tr = tiny_transformer()
    h, e, temb = _block_inputs(tr, b=3)
    blk = tr.transformer_blocks[0]
    from diffusion_ao.minimal_pairs.swap import _project_heads

    with torch.no_grad():
        n1, gate, *_ = _norm1(blk, h, temb)
        ne = _norm1_context(blk, e, temb)[0]
        z_img, z_txt = attention_parts(blk.attn, n1, ne)
        part = {"img": {1}, "txt": {0}, "attn2": set(), "mlp": False}
        keys = head_keys(part)
        zbar = torch.randn(2, len(keys), *z_img.shape[2:])
        means = {"heads": zbar, "index": {k: i for i, k in enumerate(keys)}, "mlp": None}
        m_img = torch.tensor([[False, True]])
        m_txt = torch.tensor([[True, False]])
        d = data_write_delta(blk.attn, n1, ne, gate, torch.tensor([2]), torch.tensor([1]), m_txt, m_img, means)
        diff = torch.zeros(1, 2, *z_img.shape[2:])
        diff[0, 1] = zbar[1, keys.index(("img", 1))] - z_img[2, 1]
        diff[0, 0] = zbar[1, keys.index(("txt", 0))] - z_txt[2, 0]
        expect = gate.float()[2][None, None] * _project_heads(diff, blk.attn, torch.tensor([0, 1]))
    assert torch.allclose(d, expect, atol=1e-5)
    with pytest.raises(KeyError):
        data_write_delta(blk.attn, n1, ne, gate, torch.tensor([2]), torch.tensor([1]), torch.tensor([[False, True]]),
                         m_img, means)


@pytest.mark.parametrize("guidance", [1.0, 3.0])
def test_data_rows_with_own_trajectory_as_reference_are_identity(tmp_path, guidance):
    """With a single reference of the same prompt and seed as baseline a, the mean equals its own value, so the data row yields the same image as a."""
    from diffusion_ao.minimal_pairs.data_mean import collect_data_means, needed_parts

    conds = conditions(["all", "single"], [2, 6], random=False, data_sels=["spec"])
    names = component_names(3, 2, 1)
    job, be, reader = _job(tmp_path, conds, guidance=guidance)
    items = _items(conds, names)[:1]
    m = items[0].pair
    parts = needed_parts(items[0].components[c.name] for c in conds if c.repl == "data")
    store = collect_data_means(be, [m["text_a"]], [m["seed"]], parts, batch=1, head_chunk=1,
                               store_dtype=torch.float32)
    assert store.n_ref == 1 and len(store.mlp) + len(store.heads) > 0
    job.data_means = store
    with torch.no_grad():
        x_end, _cap, calls = job.generate(items)
    names_rows = job.row_names
    xa = x_end[names_rows.index("a")]
    for c in conds:
        if c.repl == "data":
            assert torch.allclose(x_end[names_rows.index(c.name)], xa, atol=1e-4), c.name
    # changes when the mean uses a different prompt
    store2 = collect_data_means(be, [m["text_b"]], [m["seed"] + 1], parts, batch=1, head_chunk=1,
                                store_dtype=torch.float32)
    job.data_means = store2
    with torch.no_grad():
        x2, _, _ = job.generate(items)
    assert not torch.allclose(x2[names_rows.index("all_spec6_data")], xa, atol=1e-3)
    job.data_means = None
    with pytest.raises(ValueError):
        job.generate(items)                                              # no mean for the data condition


class _FakeVlmAll:
    """All values: a favors v_a, b favors v_b, the data row favors a third value (a disappears without b increasing)."""

    def score_many(self, reqs, answers, desc=""):
        out = []
        for req, ans in zip(reqs, answers):
            name = Path(req["images"][0]).stem
            top = {"a": ("red", "gloomy"), "b": ("blue", "cheerful")}.get(name)
            if top is None:
                top = ("green", "eerie") if name.endswith("_data") else ("blue", "cheerful")
            out.append(0.0 if ans in top else -3.0)
        return out


def test_vlm_all_values_and_a_lost_metric(tmp_path):
    from diffusion_ao.minimal_pairs.data_mean import collect_data_means, needed_parts
    from diffusion_ao.minimal_pairs.swap_summary import SwapSummary

    assert score_values("hue", "red", "blue", False) == ["red", "blue"]
    allv = score_values("hue", "red", "blue", True)
    assert allv[:2] == ["red", "blue"] and "green" in allv and len(set(allv)) == len(allv)
    assert score_values("main_subject", "dog", "cat", True) == ["dog", "cat"]
    conds = conditions(["all"], [2], random=False, data_sels=["spec"])
    names = component_names(3, 2, 1)
    job, be, reader = _job(tmp_path, conds)
    items = _items(conds, names)
    parts = needed_parts(it.components[c.name] for it in items for c in conds if c.repl == "data")
    job.data_means = collect_data_means(be, [m["text_a"] for m in _metas()], [7, 8], parts, batch=2)
    for meta, rows in job.run(items):
        assert meta["linear"]["all_top2"] is not None
        save_result(tmp_path, meta, rows)
    metas = load_meta(tmp_path, "per_pair", "pair_id")
    score_swap_images(_FakeVlmAll(), metas, tmp_path, all_values=True)
    vm = load_meta(tmp_path, "vlm", "pair_id")
    assert vm["hue-p1"]["values"] == allv
    s = SwapSummary(tmp_path, min_gap=0.5, n_boot=20, examples=2)
    va = s.df[s.df["metric"] == "vlm_a"]
    data = va[va["condition"] == "all_spec2_data"]
    assert len(data) == 2 and np.allclose(data["ratio"], 1.0)        # a vanished by the same amount as b
    assert np.allclose(va[va["condition"] == "all_top2"]["ratio"], 1.0)
    assert "fraction of a lost (VLM)" in s.conditions_table()[0]
    assert s.df[(s.df["metric"] == "linear") & (s.df["condition"] == "all_spec2_data")].empty
