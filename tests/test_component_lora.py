"""125 --param lora: the component-restricted LoRA hook matches computing with rewritten weights."""
import copy
from types import SimpleNamespace

import pytest
import torch

from diffusion_ao.block_roles.components import _project, attention_parts
from diffusion_ao.steering.attr import component_lora as cl

D, HEADS, DH, N_IMG, N_TXT = 16, 2, 8, 6, 5


def _tr(seed=0):
    from diffusers.models.attention import JointTransformerBlock

    torch.manual_seed(seed)
    blk = JointTransformerBlock(dim=D, num_attention_heads=HEADS, attention_head_dim=DH, qk_norm="rms_norm",
                                use_dual_attention=True).eval()
    return SimpleNamespace(transformer_blocks=[blk]), blk


def _lora(tr, comps, inp, seed=1):
    stats = {}
    for c in comps:
        st = cl.site_of(tr, c, inp)
        stats[c] = {"s_x": 1.7, "s_y": 0.6, "M": torch.eye(st["d_in"])}
    obj = cl.ComponentLora(tr, comps, stats, inp, 3, "cpu", seed_key="t")
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for c in comps:
            obj.B[c].copy_(torch.randn(obj.B[c].shape, generator=g))
    return obj


def _dw(obj, c):
    return (obj.B[c] @ obj.A[c]).detach() * (obj.s_y[c] / obj.s_x[c])


def _img_out(attn, x, ctx):
    z_img, z_txt = attention_parts(attn, x, ctx)
    return _project(z_img + z_txt if z_txt is not None else z_img, attn)


@pytest.mark.parametrize("inp", ["residual", "inner"])
@pytest.mark.parametrize("comp,lin_name", [("b00.attn.h01.img", "to_v"), ("b00.attn.h00.txt", "add_v_proj")])
def test_joint_head_lora_matches_weight_edit_on_image_queries(inp, comp, lin_name):
    tr, blk = _tr()
    obj = _lora(tr, [comp], inp)
    x, ctx = torch.randn(2, N_IMG, D), torch.randn(2, N_TXT, D)
    with torch.no_grad():
        base_img, base_ctx = blk.attn(hidden_states=x, encoder_hidden_states=ctx)
        st = cl.LoraSteerer(tr, [(obj, 1.0)] * 2)          # 2 rows (no CFG)
        try:
            img, ctx_out = blk.attn(hidden_states=x, encoder_hidden_states=ctx)
        finally:
            st.close()
        edited = copy.deepcopy(blk.attn)
        lin = getattr(edited, lin_name)
        h = int(comp.split(".h")[1][:2])
        sl = slice(h * DH, (h + 1) * DH)
        dw = _dw(obj, comp)
        if inp == "residual":
            lin.weight[sl] += dw
        else:                                  # V_h -> V_h: W_h <- (I + c BA) W_h, likewise b_h
            lin.weight[sl] += dw @ lin.weight[sl]
            lin.bias[sl] += dw @ lin.bias[sl]
        want = _img_out(edited, x, ctx)
        orig = _img_out(blk.attn, x, ctx)
    assert torch.allclose(img - base_img, want - orig, atol=1e-5)
    assert float((img - base_img).abs().max()) > 1e-3
    assert torch.equal(ctx_out, base_ctx)                     # text-token outputs are unchanged


@pytest.mark.parametrize("inp", ["residual", "inner"])
def test_attn2_head_and_mlp_lora_match_weight_edit(inp):
    tr, blk = _tr()
    comps = ["b00.attn2.h01", "b00.mlp"]
    obj = _lora(tr, comps, inp)
    x = torch.randn(2, N_IMG, D)
    with torch.no_grad():
        base2, base_ff = blk.attn2(hidden_states=x), blk.ff(x)
        st = cl.LoraSteerer(tr, [(obj, 0.5)] * 2)
        try:
            got2, got_ff = blk.attn2(hidden_states=x), blk.ff(x)
        finally:
            st.close()
        e2 = copy.deepcopy(blk.attn2)
        sl = slice(DH, 2 * DH)
        dw = _dw(obj, "b00.attn2.h01") * 0.5
        if inp == "residual":
            e2.to_v.weight[sl] += dw
        else:
            e2.to_v.weight[sl] += dw @ e2.to_v.weight[sl]
            e2.to_v.bias[sl] += dw @ e2.to_v.bias[sl]
        ff = copy.deepcopy(blk.ff)
        dm = _dw(obj, "b00.mlp") * 0.5
        (ff.net[0].proj if inp == "residual" else ff.net[2]).weight.add_(dm)
        want2, want_ff = _img_out(e2, x, None) - _img_out(blk.attn2, x, None), ff(x) - base_ff
    assert torch.allclose(got2 - base2, want2, atol=1e-5)
    assert torch.allclose(got_ff - base_ff, want_ff, atol=1e-5)


def test_rows_cfg_and_zero_init():
    tr, blk = _tr()
    a = cl.ComponentLora(tr, ["b00.mlp"], {"b00.mlp": {"s_x": 1.0, "s_y": 1.0, "M": torch.eye(D)}}, "residual", 2, "cpu")
    x = torch.randn(4, N_IMG, D)                               # CFG: 2 rows x 2
    with torch.no_grad():
        base = blk.ff(x)
        st = cl.LoraSteerer(tr, [(a, 1.0), None])
        out0 = blk.ff(x)
        st.close()
    assert torch.equal(out0, base)                             # unchanged when B = 0
    b = _lora(tr, ["b00.mlp"], "residual")
    with torch.no_grad():
        st = cl.LoraSteerer(tr, [None, (b, 2.0)])
        out = blk.ff(x)
        st.close()
    diff = (out - base).abs().amax(dim=(1, 2))
    assert float(diff[:3].max()) == 0.0 and float(diff[3]) > 0  # unconditional half and None rows are unchanged
    with pytest.raises(ValueError):
        cl.LoraSteerer(tr, [(b, 1.0)] * 3)
        blk.ff(x)


def test_stats_projection_and_state_roundtrip():
    tr, blk = _tr()
    comps = ["b00.attn.h01.img", "b00.mlp"]
    coll = cl.LoraStatCollector(tr, comps, "residual", step=6)
    x, ctx = torch.randn(4, N_IMG, D), torch.randn(4, N_TXT, D)
    coll.rows = 2
    try:
        with torch.no_grad():
            coll.before_step(5)
            blk.attn(hidden_states=x, encoder_hidden_states=ctx)
            coll.before_step(6)
            blk.attn(hidden_states=x, encoder_hidden_states=ctx)
            blk.ff(x)
    finally:
        coll.close()
    stats = coll.result()
    xc = x[2:].reshape(-1, D)
    s_x = float(torch.sqrt((xc ** 2).sum(1).mean() / D))
    assert stats["b00.attn.h01.img"]["s_x"] == pytest.approx(s_x, rel=1e-5)
    v = blk.attn.to_v(x[2:])[..., DH:2 * DH].reshape(-1, DH)
    s_y = float(torch.sqrt(v.detach().var(0, unbiased=False).sum() / DH))
    assert stats["b00.attn.h01.img"]["s_y"] == pytest.approx(s_y, rel=1e-4)
    obj = cl.ComponentLora(tr, comps, stats, "residual", 2, "cpu", seed_key="k")
    with torch.no_grad():
        for c in comps:
            obj.B[c].normal_()
    obj.project(1.0)
    for c in comps:                                            # both components take xc as input (the input of to_v and fc1)
        emp = float(((obj.delta(c, xc).detach() / obj.s_y[c]) ** 2).sum(1).mean())
        assert emp == pytest.approx(obj.sq_ratio(c), rel=1e-4) and emp <= 1.0 + 1e-4
    assert obj.norm() <= (2 ** 0.5) + 1e-4
    loss = sum(obj.delta(c, xc).sum() for c in comps)
    loss.backward()
    assert all(p.grad is not None for p in obj.parameters())
    st = obj.state()
    obj2 = cl.ComponentLora.from_state(tr, st, "cpu")
    assert all(torch.equal(obj2.B[c], obj.B[c].detach()) for c in comps)
    with pytest.raises(ValueError):
        cl.ComponentLora(tr, comps, stats, "inner", 2, "cpu").load(st)


# ---- 125 --vectors-from --------------------------------------------------------------------------


def _script125():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "scripts" / "125_component_steer_opt.py"
    spec = importlib.util.spec_from_file_location("steer125", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_adopt_vectors_copies_trained_state_and_checks_settings(tmp_path):
    import json

    mod = _script125()
    param = {"param": "lora", "lora_input": "inner", "lora_rank": 4}
    src, dst = tmp_path / "src", tmp_path / "dst"
    for d in (src, dst):
        d.mkdir()
        (d / "items.json").write_text(json.dumps({"k": {"dev": ["p1"]}}))
        (d / "sets.json").write_text(json.dumps({"a": {"ao_top": ["b00.mlp"]}}))
    (src / "param.json").write_text(json.dumps(param))
    with pytest.raises(SystemExit, match="train.csv"):
        mod.adopt_vectors(dst, src, param)                               # training in progress (no train.csv)
    (src / "checkpoints").mkdir()
    torch.save({"k|ao_top": {"param": "lora"}}, src / mod.VECTORS)
    (src / "train.csv").write_text("direction,sel,step\nk,ao_top,1\n")
    with pytest.raises(SystemExit, match="settings"):
        mod.adopt_vectors(dst, src, {**param, "lora_input": "residual"})
    (dst / "sets.json").write_text(json.dumps({"a": {"ao_top": ["b01.mlp"]}}))
    with pytest.raises(SystemExit, match="sets.json"):
        mod.adopt_vectors(dst, src, param)
    (dst / "sets.json").write_text((src / "sets.json").read_text())
    assert mod.adopt_vectors(dst, src, param)
    assert torch.load(dst / mod.VECTORS) == {"k|ao_top": {"param": "lora"}}
    assert (dst / "train.csv").read_text() == (src / "train.csv").read_text()
    assert not mod.adopt_vectors(dst, src, param)                        # no-op if already present (--resume)


def test_fix_chosen_writes_one_multiplier_for_all_sets(tmp_path):
    import json

    mod = _script125()
    keys = ["door_color:blue2red", "wetness:dry2wet"]
    out = mod.fix_chosen(tmp_path, keys, 1)
    assert out == {k: {s: 1.0 for s in mod.SETS} for k in keys}
    assert json.loads((tmp_path / mod.CHOSEN).read_text()) == out
    assert mod.fix_chosen(tmp_path, keys, 1.0) == out                    # no-op for the same multiplier (--resume)
    with pytest.raises(SystemExit, match="fixed-mult"):
        mod.fix_chosen(tmp_path, keys, 2)                                # different multipliers must not be mixed


def test_eval_conditions_uses_all_mults_or_chosen():
    mod = _script125()
    chosen = {"k": {"ao_top": 4.0, "rand": 0.5, "other_top": 3.0}}
    assert mod.eval_conditions("k", chosen, None) == [("ao_top", 4.0), ("rand", 0.5), ("other_top", 3.0)]
    got = mod.eval_conditions("k", None, [0.5, 1.0])                     # --eval-mults: all sets x all multipliers (ignores chosen)
    assert got == [(s, mu) for s in mod.SETS for mu in (0.5, 1.0)]
    assert len({mod.cond_name(s, mu) for s, mu in got}) == len(got)      # image names do not collide
