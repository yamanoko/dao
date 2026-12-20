"""Comparing attribution maps across steps in 128 (`minimal_pairs/step_maps.py`)."""
import numpy as np
import pytest

from diffusion_ao.minimal_pairs.aggregate import component_names
from diffusion_ao.minimal_pairs.step_maps import composition, mean_map, overlap, select_pairs, similarity, split_half
from diffusion_ao.minimal_pairs.swap import swap_candidates


def test_select_pairs_common_and_own():
    order = ["p0", "p1", "p2", "p3", "p4"]
    ok = {6: {"p0", "p2", "p3", "p4"}, 13: {"p1", "p2", "p3"}, 21: {"p2", "p3", "p4"}}
    assert select_pairs(order, ok, 16) == ["p2", "p3"]                 # pairs readable at all 3 steps
    assert select_pairs(order, ok, 2, step=6) == ["p0", "p2"]          # pairs readable at that step, in rank order
    assert select_pairs(order, ok, 16, step=13) == ["p1", "p2", "p3"]


def test_overlap_and_similarity():
    a = np.array([5.0, 4.0, 3.0, 2.0, 1.0])
    b = np.array([4.0, 5.0, 1.0, 2.0, 3.0])
    assert overlap(a, b, 2) == 1.0 and overlap(a, b, 3) == pytest.approx(2 / 3)
    s = similarity(a, a, ks=(2,))
    assert s["cos"] == pytest.approx(1.0) and s["spearman"] == pytest.approx(1.0) and s["top2"] == 1.0


def test_composition_shares_positive_mass():
    names = component_names(2, 2, 1)
    cand = swap_candidates(names)
    cn = [names[i] for i in cand]
    v = np.zeros(len(cn))
    v[cn.index("b00.mlp")] = 3.0
    v[cn.index("b01.attn.h00.img")] = 1.0
    v[cn.index("b01.attn.h01.txt")] = -5.0                             # negative values do not count toward the shares
    c = composition(v, cn)
    assert c["kind:MLP"] == pytest.approx(0.75) and c["kind:attn img"] == pytest.approx(0.25) and c["kind:attn txt"] == 0
    assert c["block:00"] == pytest.approx(0.75) and c["block:01"] == pytest.approx(0.25)
    assert c["b00.mlp"] == pytest.approx(0.75) and c["common4"] == pytest.approx(0.75) and c["negative_total"] == -5.0


def test_split_half_same_step_vs_other_step():
    rng = np.random.default_rng(1)
    pids = [f"p{i}" for i in range(8)]
    base = rng.normal(size=20)
    other = rng.normal(size=20)
    vecs = {6: {p: base + 0.01 * rng.normal(size=20) for p in pids},
            13: {p: base + 0.01 * rng.normal(size=20) for p in pids},     # same map as step 6
            21: {p: other + 0.01 * rng.normal(size=20) for p in pids}}    # different map
    cand = np.arange(20)
    rows = split_half(vecs, pids, cand, n_rep=5, seed=0, ks=(4,))
    by = {(r["a"], r["b"]): r["cos"] for r in rows if r["rep"] == 0}
    assert set(by) == {(6, 6), (6, 13), (6, 21), (13, 13), (13, 21), (21, 21)}
    assert by[(6, 6)] > 0.99 and by[(6, 13)] > 0.99 and by[(6, 21)] < 0.9
    assert np.allclose(mean_map(vecs[6], pids[:2], cand), (vecs[6]["p0"] + vecs[6]["p1"]) / 2)
