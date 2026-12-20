"""Additional steering methods (LoRA, multi-block delta): steerer, reader, training, saving and generation (tiny)."""
from __future__ import annotations

import re

import numpy as np
import pytest
import torch

from diffusion_ao.block_roles.ao import AoReader
from diffusion_ao.config import Config, SteeringAttrConfig
from diffusion_ao.steering.attr.opt import AoObjective
from diffusion_ao.steering.attr.steer import (AoSteerObjective, DeltaSteerer, LoraSteerer, VlmSteerObjective,
                                               generate_with_steerer, keep_pool_steer, load_steerer, read_steerers,
                                               steerer_entry, train_steer)
from diffusion_ao.steering.attr.vectors import generate_images
from diffusion_ao.steering.objective import AoScorer
from test_attr_steer_sgd import _FakeVlmScorer, _backend
from test_steering import tiny_oracle

TARGETS = ["to_q", "to_k", "to_v", "to_out.0", "add_q_proj", "add_k_proj", "add_v_proj", "to_add_out"]


@pytest.fixture(autouse=True)
def _clean_path_env(monkeypatch):
    from diffusion_ao.paths import PATH_ENV

    for var in PATH_ENV.values():
        monkeypatch.delenv(var, raising=False)


def _reader(be):
    return AoReader(AoScorer(tiny_oracle(), device="cpu", stream="img"), float(be.sigmas[3]), 3)


def _x_t(be, text="a cat", seed=1):
    emb = be.embeds_for([text])
    return be.prefix(be.initial([seed]), emb, 3), emb


def _randomize_lora_b(tr, seed=0):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for n, p in tr.named_parameters():
            if "lora_B" in n:
                p.copy_(0.5 * torch.randn(p.shape, generator=g))


def _forward(tr, x, emb_pairs):
    pe, ppe = emb_pairs
    t = torch.full((x.shape[0],), 500.0)
    with torch.no_grad():
        return tr(hidden_states=x, timestep=t, encoder_hidden_states=pe, pooled_projections=ppe, return_dict=False)[0]


# ---- steerer --------------------------------------------------------------------------------------


def test_lora_steerer_blocks_targets_and_cfg_masks():
    be = _backend()
    tr = be.transformer
    st = LoraSteerer(tr, max_block=2, cfg="cond", rank=4, alpha=4, targets=TARGETS)
    names = [n for n, _ in tr.named_parameters() if "lora_A" in n]
    blocks = {int(re.search(r"transformer_blocks\.(\d+)\.", n).group(1)) for n in names}
    mods = {re.search(r"\.attn\.(.+?)\.lora_A", n).group(1) for n in names}
    assert blocks == {0, 1, 2} and mods == set(TARGETS) and st.n_layers == 3 * len(TARGETS)
    assert all(p.requires_grad for p in st.parameters()) and not any(
        p.requires_grad for n, p in tr.named_parameters() if "lora_" not in n)
    _randomize_lora_b(tr)
    x = torch.randn(1, 4, 8, 8).expand(2, -1, -1, -1)
    pe, _npe, ppe, _nppe = be.embeds_for(["a cat"])
    emb = (pe.expand(2, -1, -1), ppe.expand(2, -1))
    with st.rows(None):
        base = _forward(tr, x, emb)
    with st.rows(1.0):                                   # CFG batch (2 rows = 1 per-row scale x 2): cond leaves the unconditional row unchanged
        cond = _forward(tr, x, emb)
    assert torch.equal(cond[0], base[0]) and not torch.allclose(cond[1], base[1], atol=1e-5)
    st.cfg = "both"
    with st.rows(1.0):
        both = _forward(tr, x, emb)
    assert not torch.allclose(both[0], base[0], atol=1e-5) and torch.allclose(both[1], cond[1])
    with st.rows(torch.tensor([0.0, 1.0])):              # per-row scales (batch of B rows): a row with scale 0 equals no LoRA
        rows = _forward(tr, x, emb)
    assert torch.equal(rows[0], base[0]) and torch.allclose(rows[1], cond[1])
    with st.rows(1.0), st.off([0, 1, 2]):
        assert torch.equal(_forward(tr, x, emb), base)
    st.close()
    assert not any("lora_" in n for n, _ in tr.named_parameters()) or not any(
        p.requires_grad for n, p in tr.named_parameters() if "lora_" in n)


def test_delta_steerer_matches_single_block_ao_objective():
    be = _backend()
    reader = _reader(be)
    x_t, emb = _x_t(be)
    qs, pos, neg = ["what time ?", "how lit ?"], ["night", "dark"], [("day", "noon"), "bright"]
    u0 = 0.2 * torch.randn(1, 16, generator=torch.Generator().manual_seed(3))
    u_old = u0.clone().requires_grad_(True)
    old = AoObjective(reader, step=3, read_layer=2, inject_layer=1)
    out_old = old.main_backward(be, x_t, emb, u_old * 2.0, qs, pos, neg, 1.0, 0.5)
    st = DeltaSteerer(be.transformer, [1], [2.0], rho=1.0)
    with torch.no_grad():
        st.u.copy_(u0)
    new = AoSteerObjective(reader, step=3, read_layers=[2])
    out_new = new.main_backward(be, st, x_t, emb, qs, pos, neg, 1.0, 0.5)
    assert abs(out_old["loss"] - out_new["loss"]) < 1e-5 and abs(out_old["p"] - out_new["p"]) < 1e-5
    assert torch.allclose(u_old.grad, st.u.grad, rtol=1e-4, atol=1e-7) and float(st.u.grad.abs().sum()) > 0
    st.close()


@pytest.mark.parametrize("kind", ["delta", "lora"])
def test_exclude_same_blocks_get_no_gradient_from_their_read(kind):
    be = _backend()
    reader = _reader(be)
    x_t, emb = _x_t(be)
    tr = be.transformer

    def grads(read_layers, exclude):
        if kind == "delta":
            st = DeltaSteerer(tr, [1, 2], [2.0, 2.0], rho=1.0)
            with torch.no_grad():
                st.u.copy_(0.1 * torch.randn(2, 16, generator=torch.Generator().manual_seed(1)))
        else:
            st = LoraSteerer(tr, max_block=2, rank=4, alpha=4, targets=TARGETS)
            _randomize_lora_b(tr)
        obj = AoSteerObjective(reader, 3, read_layers, exclude_same=exclude)
        obj.main_backward(be, st, x_t, emb, ["what ?"], ["night"], ["day"], 1.0, 1.0)
        if kind == "delta":
            g = {b: float(st.u.grad[i].abs().sum()) for i, b in enumerate(st.blocks)}
        else:
            g = {}
            for n, p in tr.named_parameters():
                if "lora_B" in n:
                    b = int(re.search(r"transformer_blocks\.(\d+)\.", n).group(1))
                    g[b] = g.get(b, 0.0) + (0.0 if p.grad is None else float(p.grad.abs().sum()))
        st.close()
        return g

    g = grads([2], True)
    assert g[2] == 0.0 and g[1] > 0                      # the effect at read point 2 does not enter the read
    g = grads([2], False)
    assert g[2] > 0
    g = grads([1, 2], True)                              # the effect of block 1 gets gradient only from the block 2 read
    assert g[1] > 0 and g[2] == 0.0


def test_checkpoint_and_plain_give_same_gradient():
    be = _backend()
    reader = _reader(be)
    x_t, emb = _x_t(be)
    out = []
    for ckpt in (True, False):
        st = LoraSteerer(be.transformer, max_block=2, rank=4, alpha=4, targets=TARGETS)
        _randomize_lora_b(be.transformer)
        obj = AoSteerObjective(reader, 3, [1, 2], exclude_same=True, use_checkpoint=ckpt)
        obj.main_backward(be, st, x_t, emb, ["what ?"], ["night"], ["day"], 1.0, 1.0)
        out.append(torch.cat([p.grad.flatten() for p in st.parameters() if p.grad is not None]))
        st.close()
    assert torch.allclose(out[0], out[1], rtol=1e-4, atol=1e-7)


# ---- training / saving / generation --------------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["delta", "lora"])
def test_train_steer_save_load_and_generate(kind, tmp_path):
    be = _backend()
    tr = be.transformer
    reader = _reader(be)
    obj = AoSteerObjective(reader, 3, [2])
    if kind == "delta":
        st = DeltaSteerer(tr, [0, 1], [2.0, 2.0], rho=0.05)
        lr = 0.05
    else:
        st = LoraSteerer(tr, max_block=2, rank=4, alpha=4, targets=TARGETS)
        lr = 0.05
    items = [{"text": "a cat", "seed": 1}, {"text": "a dog", "seed": 2}]
    keep = keep_pool_steer(be, obj, st, items[:1], ["what ?", "where ?"], 3, 3)
    assert len(keep[0]["answers"]) == 2
    rows, info = train_steer(be, obj, st, items=items, keep=keep, keep_questions=["what ?", "where ?"],
                             questions=["what time ?"], pos=["night"], neg=["day"], sign=1.0, step=3, lr=lr, steps=3,
                             warmup_ratio=0.0, micro_batch=2, keep_weight=1.0, keep_per_step=1, prefix_live=True,
                             seed_key="night/add")
    assert len(rows) == 3 and info["u_norm"] > 0 and all(np.isfinite(r["loss"]) for r in rows)
    if kind == "delta":
        u = st.u.detach()
        assert float(u.norm(dim=1).max()) <= 0.05 + 1e-6 and float(u.mean(dim=1).abs().max()) < 1e-6
    texts, seeds = ["a cat", "a dog"], [1, 2]
    ref = generate_images(be, None, texts, seeds)
    scale = st.gen_scale(0.05 if kind == "delta" else 1.0)
    ims = generate_with_steerer(be, st, texts, seeds, [0.0, scale])
    a = [np.asarray(im, dtype=np.float32) for im in ims]
    r = [np.asarray(im, dtype=np.float32) for im in ref]
    assert np.abs(a[0] - r[0]).max() == 0                # a row with scale 0 equals no steering
    path = tmp_path / ("d.pt" if kind == "delta" else "lora")
    st.save(path, {"x": 1})
    entry = steerer_entry(st, path.name)
    st.close()
    st2 = load_steerer(tr, entry, tmp_path)
    ims2 = generate_with_steerer(be, st2, texts, seeds, [0.0, scale])
    assert np.abs(np.asarray(ims2[1], dtype=np.float32) - a[1]).max() <= 1.0
    st2.close()
    assert np.abs(np.asarray(generate_images(be, None, texts, seeds)[1], dtype=np.float32) - r[1]).max() == 0


def test_read_steerers_merges_runs(tmp_path):
    import json

    for i, (task, key) in enumerate((("night", "ao_lora@add"), ("night", "vlm_lora@add"))):
        d = tmp_path / f"r{i}" / "checkpoints"
        d.mkdir(parents=True)
        (d / "steerers.json").write_text(json.dumps({task: {key: {"kind": "lora", "path": "x", "cfg": "cond",
                                                                 "blocks": [0]}}}), encoding="utf-8")
    got = read_steerers([tmp_path / "r0", tmp_path / "r1", tmp_path / "none"])
    assert set(got["night"]) == {"ao_lora@add", "vlm_lora@add"} and got["night"]["vlm_lora@add"]["run_dir"].endswith("r1")


def test_vlm_steer_objective_matches_single_block_and_cfg():
    import torch.nn.functional as F

    from diffusion_ao.steering.attr.vlm_grad import VlmObjective

    be = _backend()
    sc = _FakeVlmScorer()
    x_t, emb = _x_t(be)
    u0 = 0.3 * torch.randn(1, 16, generator=torch.Generator().manual_seed(2))
    old = VlmObjective(sc, step=3, inject_layer=1, guidance_scale=be.guidance_scale)
    u_old = u0.clone().requires_grad_(True)
    o1 = old.main_backward(be, x_t, emb, u_old * 2.0, ["q1", "q22"], ["aa", "b"], ["c", "ddd"], -1.0, 0.5)
    st = DeltaSteerer(be.transformer, [1], [2.0], rho=1.0)
    with torch.no_grad():
        st.u.copy_(u0)
    new = VlmSteerObjective(sc, step=3, guidance_scale=be.guidance_scale)
    o2 = new.main_backward(be, st, x_t, emb, ["q1", "q22"], ["aa", "b"], ["c", "ddd"], -1.0, 0.5)
    assert abs(o1["loss"] - o2["loss"]) < 1e-5
    assert torch.allclose(u_old.grad, st.u.grad, rtol=1e-4, atol=1e-6)
    st.close()
    # LoRA: cond leaves the unconditional velocity unchanged, both changes it; gradients reach the LoRA
    lo = LoraSteerer(be.transformer, max_block=2, rank=4, alpha=4, targets=TARGETS)
    _randomize_lora_b(be.transformer)
    x = x_t.to(be.transformer.dtype)
    e = tuple(t.to(be.transformer.dtype) for t in emb)
    from diffusion_ao.steering.attr.vectors import cond_velocity

    pe, npe, ppe, nppe = e
    with lo.rows(None):
        v_none = cond_velocity(be.pipe, x, be.sigmas[3], (npe, npe, nppe, nppe)).float()
    v_cond = new._v_uncond(be, lo, x, e)
    lo.cfg = "both"
    v_both = new._v_uncond(be, lo, x, e)
    assert torch.equal(v_cond, v_none) and not torch.allclose(v_both, v_none, atol=1e-5)
    lo.cfg = "cond"
    new.main_backward(be, lo, x_t, emb, ["q1"], ["aa"], ["c"], 1.0, 1.0)
    assert any(p.grad is not None and float(p.grad.abs().sum()) > 0 for p in lo.parameters())
    ans, lp = new.base_answers(be, lo, x_t, emb, ["q1"], 3)
    assert ans == ["ok"] and len(lp) == 1
    lo.close()


# ---- config -----------------------------------------------------------------------------------------


def test_screen_tasks_and_variants_config():
    c = SteeringAttrConfig(task_set="screen")
    names = [t["name"] for t in c.tasks]
    assert len(names) == 20 and names[-2:] == ["dark", "color_blue"] and "view_topdown" in names
    for t in c.tasks:
        assert len(t["answers"]) == len(t["questions"])
    assert set(c.variants) >= {"ao_lora", "ao_lora3", "vlm_lora", "ao_lora_both", "ao_mdelta"}
    assert c.lora.max_block == 20 and c.multi.blocks == list(range(20)) and c.lora.gammas[0] == 0.25
    assert Config().steering_attr.task_set == "global"
    for bad in ({"variants": {"x": {"kind": "bogus", "reader": "ao", "read_layers": [20]}}},
                {"variants": {"x": {"kind": "lora", "reader": "ao"}}},                       # missing read_layers
                {"variants": {"x": {"kind": "delta", "reader": "vlm", "cfg": "both"}}},
                {"variants": {"ao_opt": {"kind": "lora", "reader": "vlm"}}}):
        with pytest.raises(ValueError):
            SteeringAttrConfig(**bad)


# ---- 107 -> 103 path (scripts) -------------------------------------------------------------------


def test_variant_scripts_end_to_end(tmp_path, monkeypatch):
    import json
    import sys
    from pathlib import Path

    from test_attr_steer_sgd import TEXTS, _load_script
    from test_steering import fake_backend

    cfg_path = tmp_path / "c.yaml"
    cfg_path.write_text(f"""run_name: t
paths:
  root: {tmp_path}
steering_attr:
  checkpoint: dummy
  read_layer: 2
  inject_layer: 1
  batch_size: 3
  inject_mode: norm
  keep_questions: ["what ?", "what time ?"]
  opt:
    rho: 0.5
    micro_batch: 1
    keep_pool: 1
    keep_per_step: 1
    max_new_tokens: 3
  lora:
    rank: 4
    alpha: 4
    max_block: 2
    lr: 0.05
    steps: 2
    gammas: [0.5, 1.0]
  multi:
    blocks: [0, 1]
    rho: 0.05
    lr: 0.05
    steps: 2
    gammas: [0.05]
  variants:
    ao_lora: {{kind: lora, reader: ao, read_layers: [2], cfg: cond, exclude_same: true}}
    ao_lora3: {{kind: lora, reader: ao, read_layers: [1, 2], cfg: cond, exclude_same: true}}
    vlm_lora_both: {{kind: lora, reader: vlm, cfg: both}}
    ao_mdelta: {{kind: delta, reader: ao, read_layers: [2], cfg: cond, exclude_same: true}}
  tasks:
    - name: night
      positive: ", at night"
      negative: ", during the day"
      questions: ["what time ?"]
      answers: [["night", "day"]]
      judge: "Is it night?"
      directions: [add]
""", encoding="utf-8")
    p_run = tmp_path / "prep"
    p_run.mkdir()
    sets = {"create": [{"id": "c1", "text": "a cat", "seed": 1, "source": "train"},
                       {"id": "c2", "text": "a dog", "seed": 2, "source": "train"}],
            "dev": [{"id": "d1", "text": "a cat", "seed": 0, "source": "heldout"}],
            "judge_check": [], "eval": [{"id": "e1", "text": "a dog", "seed": 100, "source": "heldout"}]}
    (p_run / "prompts.json").write_text(json.dumps({"night": sets}))
    (p_run / "scale.json").write_text(json.dumps({"scale": {"night": 2.0},
                                                  "block_scales": {"night": {"0": 1.5, "1": 2.0, "2": 2.5}}}))

    def load_backend(cfg, texts, device):
        be = fake_backend(list(dict.fromkeys(texts + TEXTS)), guidance=3.0, n_steps=6)
        be.transformer.requires_grad_(False)
        return be

    oracle = tiny_oracle()
    prep = _load_script("101_attr_steer_prepare.py", "attr_steer_prep101")
    monkeypatch.setitem(sys.modules, "attr_steer_prep101", prep)
    monkeypatch.setattr(prep, "load_backend", load_backend)
    monkeypatch.setattr(prep, "resolve_step", lambda ckpt: 3)
    monkeypatch.setattr(prep, "load_reader", lambda cfg, ckpt, step, backend, variant, device: AoReader(
        AoScorer(oracle, device="cpu", stream="img"), float(backend.sigmas[step]), step))

    def load_steer_objective(method, v, cfg, ckpt, step, backend, device):
        if v["reader"] == "vlm":
            return VlmSteerObjective(_FakeVlmScorer(), step, backend.guidance_scale)
        return AoSteerObjective(prep.load_reader(cfg, ckpt, step, backend, "trained", device), step, v["read_layers"],
                                v.get("exclude_same", True))

    monkeypatch.setattr(prep, "load_steer_objective", load_steer_objective, raising=False)
    emit = tmp_path / "emit.txt"
    opt = _load_script("107_attr_steer_opt.py", "attr_steer_opt107")
    methods = "ao_lora,ao_lora3,vlm_lora_both,ao_mdelta"
    monkeypatch.setattr(sys, "argv", ["107", "--config", str(cfg_path), "--prepare-run", str(p_run), "--device", "cpu",
                                      "--methods", methods, "--directions", "add", "--emit-run-dir", str(emit)])
    opt.main()
    o_run = Path(emit.read_text().strip())
    st = json.loads((o_run / "checkpoints" / "steerers.json").read_text())
    assert set(st["night"]) == {f"{m}@add" for m in methods.split(",")}
    assert st["night"]["vlm_lora_both@add"]["cfg"] == "both" and st["night"]["ao_mdelta@add"]["blocks"] == [0, 1]
    assert st["night"]["ao_mdelta@add"]["scales"] == [1.5, 2.0]
    assert (o_run / st["night"]["ao_lora@add"]["path"] / "pytorch_lora_weights.safetensors").exists()
    assert len((o_run / "train.csv").read_text().splitlines()) == 1 + 4 * 2
    assert torch.load(o_run / "checkpoints" / "vectors.pt") == {}
    # finished items are skipped with --resume
    monkeypatch.setattr(sys, "argv", ["107", "--config", str(cfg_path), "--prepare-run", str(p_run), "--device", "cpu",
                                      "--methods", methods, "--directions", "add", "--resume", str(o_run)])
    opt.main()
    assert len((o_run / "train.csv").read_text().splitlines()) == 1 + 4 * 2

    gen = _load_script("103_attr_steer_generate.py", "attr_steer_gen103")
    monkeypatch.setattr(sys, "argv", ["103", "--config", str(cfg_path), "--prepare-run", str(p_run), "--vectors-run",
                                      str(o_run), "--set", "dev", "--methods", methods, "--directions", "add",
                                      "--device", "cpu", "--emit-run-dir", str(emit)])
    gen.main()
    g_dev = Path(emit.read_text().strip())
    man = [json.loads(l) for l in (g_dev / "manifest.jsonl").read_text().splitlines()]
    by = {}
    for r in man:
        by.setdefault(r["method"], set()).add(r["alpha"])
    assert by["none"] == {None} and by["prompt"] == {None}
    assert by["ao_lora"] == by["ao_lora3"] == by["vlm_lora_both"] == {0.5, 1.0} and by["ao_mdelta"] == {0.05}
    assert all((g_dev / r["image"]).exists() for r in man)
    from PIL import Image

    import numpy as np

    def im(method, alpha):
        r = next(r for r in man if r["method"] == method and r["alpha"] == alpha)
        return np.asarray(Image.open(g_dev / r["image"]), dtype=np.float32)

    assert np.abs(im("ao_mdelta", 0.05) - im("none", None)).max() > 0       # the learned delta changes the image
    # eval: dev alpha of the reference method per kind
    ops_path = g_dev / "operating_points.json"
    assert ops_path.exists()
    monkeypatch.setattr(sys, "argv", ["103", "--config", str(cfg_path), "--prepare-run", str(p_run), "--vectors-run",
                                      str(o_run), "--set", "eval", "--methods", "ao_lora,ao_mdelta", "--directions",
                                      "add", "--alphas-from", str(g_dev), "--lora-alpha-method", "ao_lora",
                                      "--multi-alpha-method", "ao_mdelta", "--device", "cpu", "--emit-run-dir",
                                      str(emit)])
    gen.main()
    g_eval = Path(emit.read_text().strip())
    man = [json.loads(l) for l in (g_eval / "manifest.jsonl").read_text().splitlines()]
    assert {r["alpha"] for r in man if r["method"] == "ao_mdelta"} == {0.05}
    assert len({r["alpha"] for r in man if r["method"] == "ao_lora"}) == 1
    # eval: with --alpha-per-method, each LoRA method uses its own dev alpha with the highest success_ok
    ev = tmp_path / "ev104"
    ev.mkdir()
    rows = [("ao_lora", 0.5, 0.6), ("ao_lora", 1.0, 0.2), ("ao_lora3", 0.5, 0.1), ("ao_lora3", 1.0, 0.7)]
    (ev / "metrics.csv").write_text("set,task,direction,method,alpha,success_ok\n" + "".join(
        f"dev,night,add,{m},{a},{s}\n" for m, a, s in rows), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["103", "--config", str(cfg_path), "--prepare-run", str(p_run), "--vectors-run",
                                      str(o_run), "--set", "eval", "--methods", "ao_lora,ao_lora3", "--directions",
                                      "add", "--alphas-from", str(g_dev), "--alpha-select", "success_ok",
                                      "--alpha-eval-run", str(ev), "--alpha-per-method", "--run-name", "own",
                                      "--device", "cpu", "--emit-run-dir", str(emit)])
    gen.main()
    man = [json.loads(l) for l in (Path(emit.read_text().strip()) / "manifest.jsonl").read_text().splitlines()]
    assert {r["alpha"] for r in man if r["method"] == "ao_lora"} == {0.5}
    assert {r["alpha"] for r in man if r["method"] == "ao_lora3"} == {1.0}


def test_block_scales_match_block_scale_and_vlm_auc():
    from diffusion_ao.steering.attr.tasks import parse_tasks
    from diffusion_ao.steering.attr.vectors import block_scale, block_scales
    from diffusion_ao.steering.attr.vlm_grad import vlm_answer_auc

    be = _backend()
    texts, seeds = ["a cat", "a dog"], [1, 2]
    bs = block_scales(be, texts, seeds, 3, [0, 1, 2], batch=1)
    for b in (0, 1, 2):
        assert abs(bs[b] - block_scale(be, texts, seeds, 3, b, batch=1)) < 1e-6
    task = parse_tasks([{"name": "night", "positive": ", at night", "negative": ", during the day",
                         "questions": ["what time ?", "how ?"], "answers": [["night", "day"], ["dark", ("bright", "x")]],
                         "judge": "?"}])[0]
    items = [{"id": "c1", "text": "a cat", "seed": 1}, {"id": "c2", "text": "a dog", "seed": 2}]
    from test_steering import fake_backend

    be = fake_backend([f(x) for x in items for f in (task.pos_of, task.neg_of)], guidance=3.0, n_steps=6)
    be.transformer.requires_grad_(False)
    out = vlm_answer_auc(be, _FakeVlmScorer(), task, items, 3)
    assert len(out["auc"]) == 2 and 0 <= out["auc_mean"] <= 1 and out["n"] == 2
