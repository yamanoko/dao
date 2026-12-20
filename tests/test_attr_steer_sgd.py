"""107 and 103-106: norm-preserving addition, delta optimization, vlm_opt's two-stage backprop,
per-direction vectors, strength at the dev operating point, SHIFT's initial latent, delayed Concept Sliders start, and 104's success_ok."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from diffusion_ao.block_roles.ao import AoReader
from diffusion_ao.config import Config, SteeringAttrOptConfig
from diffusion_ao.steering.attr.opt import AoObjective, keep_pool, train_delta
from diffusion_ao.steering.attr.tasks import parse_tasks
from diffusion_ao.steering.attr.vectors import RowDeltaInjector, generate_images, pick_vector
from diffusion_ao.steering.forward import norm_preserving_add, read_activations
from diffusion_ao.steering.objective import AoScorer
from test_steering import fake_backend, tiny_oracle

TEXTS = ["a cat", "a cat, at night", "a dog", "a dog, at night"]


@pytest.fixture(autouse=True)
def _clean_path_env(monkeypatch):
    from diffusion_ao.paths import PATH_ENV

    for var in PATH_ENV.values():
        monkeypatch.delenv(var, raising=False)


def _backend(guidance=3.0):
    be = fake_backend(TEXTS, guidance=guidance, n_steps=6)
    be.transformer.requires_grad_(False)
    return be


def _load_script(name: str, mod_name: str):
    path = Path(__file__).resolve().parents[1] / "scripts" / name
    spec = importlib.util.spec_from_file_location(mod_name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---- config and addition ---------------------------------------------------------------------------


def test_config_answers_and_opt():
    sa = Config().steering_attr
    tasks = parse_tasks(sa.tasks)
    assert all(len(t.answers) == len(t.questions) for t in tasks)
    assert sa.inject_mode == "add" and sa.slider_start_sigma is None and len(sa.keep_questions) == 5
    with pytest.raises(ValueError):
        SteeringAttrOptConfig(rho=0)
    with pytest.raises(ValueError):
        SteeringAttrOptConfig(gammas=[])
    from diffusion_ao.config import SteeringAttrConfig

    with pytest.raises(ValueError):
        SteeringAttrConfig(inject_mode="bogus")
    bad = [dict(sa.tasks[0], answers=[["a", "b"]])]          # 3 questions but 1 answer pair
    with pytest.raises(ValueError):
        SteeringAttrConfig(tasks=bad)


def test_norm_preserving_add():
    g = torch.Generator().manual_seed(0)
    h = torch.randn(2, 5, 8, generator=g)
    assert torch.equal(norm_preserving_add(h, torch.zeros(8)), h)             # delta = 0 is the identity (bit-exact)
    d = torch.randn(8, generator=g, requires_grad=True)
    y = norm_preserving_add(h, d)
    assert torch.allclose(y.norm(dim=-1), h.norm(dim=-1), atol=1e-5)
    assert not torch.allclose(y, h)
    y.sum().backward()
    assert d.grad is not None and torch.isfinite(d.grad).all() and float(d.grad.abs().sum()) > 0
    rows = torch.stack([torch.zeros(8), torch.ones(8)])                       # per-row delta [B, D]
    y2 = norm_preserving_add(h, rows)
    assert torch.equal(y2[0], h[0]) and not torch.allclose(y2[1], h[1])


def test_norm_injector_matches_read_activations():
    be = _backend()
    emb = be.embeds_for(["a cat"])
    x_t = be.prefix(be.initial([1]), emb, 3)
    delta = 2.0 * torch.randn(1, 16, generator=torch.Generator().manual_seed(1))
    ref = read_activations(be.pipe, x_t, be.sigmas[3], emb, [2], mode="none", inject=(1, "img", delta),
                           norm_preserve=True)[2]["img"]
    inj = RowDeltaInjector(be.transformer, 1, norm_preserve=True)
    inj.set(delta)
    got = read_activations(be.pipe, x_t, be.sigmas[3], emb, [2], mode="none")[2]["img"]
    inj.close()
    assert torch.allclose(ref, got, atol=1e-5)
    plain = read_activations(be.pipe, x_t, be.sigmas[3], emb, [2], mode="none", inject=(1, "img", delta))[2]["img"]
    assert not torch.allclose(ref, plain, atol=1e-4)                          # differs from plain addition


def test_pick_vector():
    a, b = torch.ones(4), torch.zeros(4)
    v = {"ao": a, "ao_opt@add": b}
    assert pick_vector(v, "ao", "add")[1] == 1.0 and pick_vector(v, "ao", "cancel")[1] == -1.0
    got = pick_vector(v, "ao_opt", "add")
    assert got[0] is b and got[1] == 1.0
    assert pick_vector(v, "ao_opt", "cancel") is None and pick_vector(v, "x", "add") is None
    assert pick_vector({"ao_opt@cancel": a}, "ao_opt", "cancel")[1] == 1.0


# ---- delta training -------------------------------------------------------------------------------------


def _ocfg(**kw):
    return SteeringAttrOptConfig(**{"rho": 0.5, "lr": 0.05, "steps": 3, "micro_batch": 2, "keep_pool": 1,
                                    "keep_per_step": 1, "max_new_tokens": 3, **kw})


def test_train_delta_ao_projects_and_logs():
    be = _backend()
    reader = AoReader(AoScorer(tiny_oracle(), device="cpu", stream="img"), float(be.sigmas[3]), 3)
    obj = AoObjective(reader, step=3, read_layer=2, inject_layer=1)
    items = [{"text": "a cat", "seed": 1}, {"text": "a dog", "seed": 2}]
    keep = keep_pool(be, obj, None, items[:1], ["what ?", "where ?"], 3, 3)
    assert len(keep[0]["answers"]) == 2 and len(keep[0]["base_lp"]) == 2
    ocfg = _ocfg(rho=0.05)
    u, rows, info = train_delta(be, obj, items=items, keep=keep, keep_questions=["what ?", "where ?"],
                                questions=["what time ?"], pos=["night"], neg=["day"], sign=1.0, scale=3.0, step=3,
                                inject_layer=1, ocfg=ocfg, seed_key="night/add")
    assert u.shape == (16,) and float(u.norm()) <= 0.05 + 1e-6 and abs(float(u.mean())) < 1e-6   # mean direction removed
    assert len(rows) == 3 and all(np.isfinite(r["loss"]) and r["keep_drop"] != "" for r in rows)
    assert info["steps"] == 3 and info["u_norm"] > 0
    # the same seed_key gives the same prompt / seed / preservation-pair order regardless of reader (ao_opt, ao_opt_untrained, vlm_opt share conditions)
    calls = []

    class _Rec:
        def main_backward(self, backend, x_t, emb, delta, *a):
            calls.append(("m", float(x_t.sum())))
            (delta.sum() * 0 + delta.pow(2).sum()).backward()
            return {"loss": 0.0, "p": 0.5}

        def keep_backward(self, backend, x_t, emb, delta, q, a, w):
            calls.append(("k", float(x_t.sum()), tuple(q)))
            return {"keep_lp": 0.0}

    for _ in range(2):
        train_delta(be, _Rec(), items=items, keep=keep, keep_questions=["what ?", "where ?"], questions=["q"],
                    pos=["a"], neg=["b"], sign=1.0, scale=3.0, step=3, inject_layer=1, ocfg=_ocfg(prefix_live=False),
                    seed_key="night/add")
    assert calls[:len(calls) // 2] == calls[len(calls) // 2:]


class _FakeVlmScorer:
    """Fake that uses VlmScorer's image_grad, with only encode / row_logprobs / generate replaced by small functions."""

    def __init__(self):
        from diffusion_ao.steering.attr.vlm_grad import VlmScorer

        self.image_grad = VlmScorer.image_grad.__get__(self)
        g = torch.Generator().manual_seed(0)
        self.w = torch.randn(3, generator=g)

    def encode(self, img):
        return (img.mean(dim=(2, 3)) * self.w)[:, None, :].expand(1, 2, 3) * torch.tensor([1.0, -0.5])[None, :, None]

    def row_logprobs(self, cas, question, answers):
        base = cas.sum() * (1 + 0.1 * len(question))
        return torch.stack([base * (0.3 + 0.2 * len(a)) for a in answers])

    def generate(self, img, questions, max_new_tokens):
        return ["ok"] * len(questions)


def test_vlm_two_stage_matches_direct_gradient():
    import torch.nn.functional as F

    from diffusion_ao.steering.attr.vlm_grad import VlmObjective

    be = _backend()
    sc = _FakeVlmScorer()
    obj = VlmObjective(sc, step=3, inject_layer=1, guidance_scale=be.guidance_scale)   # with checkpointing, as in real runs
    emb = be.embeds_for(["a cat"])
    x_t = be.prefix(be.initial([1]), emb, 3)
    u = (0.3 * torch.randn(1, 16, generator=torch.Generator().manual_seed(2))).requires_grad_(True)
    obj.main_backward(be, x_t, emb, u * 2.0, ["q1", "q22"], ["aa", "b"], ["c", "ddd"], -1.0, 0.5)
    g_two = u.grad.clone()
    u.grad = None
    with obj.injecting(be, u * 2.0):                                            # same loss in a single stage
        img, _ = obj._image(be, x_t, emb)
        cas = sc.encode(img)
        loss = 0
        for q, p, n in (("q1", "aa", "c"), ("q22", "b", "ddd")):
            lp = sc.row_logprobs(cas, q, [p, n])
            loss = loss + F.softplus(-(-1.0) * (lp[0] - lp[1])) * 0.5 / 2
        loss.backward()
    assert torch.allclose(g_two, u.grad, rtol=1e-4, atol=1e-6) and float(g_two.abs().sum()) > 0
    assert be.transformer.gradient_checkpointing                                # same path as real runs (the hook is needed during recomputation too)
    ans, lp = obj.base_answers(be, x_t, emb, ["q1"], 3)
    assert ans == ["ok"] and len(lp) == 1
    # delta is not added to the unconditional velocity (even inside the hook scope)
    with obj.injecting(be, torch.ones(1, 16)):
        img_d, v_u = obj._image(be, x_t, emb)
    img_0, v_u0 = obj._image(be, x_t, emb)
    assert torch.allclose(v_u, v_u0) and not torch.allclose(img_d, img_0)


# ---- 103-106 -----------------------------------------------------------------------------------------


def test_alphas_from_dev_run(tmp_path):
    gen = _load_script("103_attr_steer_generate.py", "attr_steer_gen103_sgd")
    tasks = parse_tasks(Config().steering_attr.tasks, ["night", "rain"])
    (tmp_path / "operating_points.json").write_text(json.dumps({"points": {
        "night/add/ao_opt": {"alpha": 0.015}, "night/cancel/ao_opt": None, "rain/add/ao_opt": {"alpha": 0.005}}}))
    man = [{"method": "ao_opt", "alpha": a} for a in (0.005, 0.0025, 0.015)] + [{"method": "none", "alpha": None}]
    (tmp_path / "manifest.jsonl").write_text("".join(json.dumps(r) + "\n" for r in man))
    al, used = gen.alphas_from(tmp_path, "ao_opt", tasks, ["add", "cancel"])
    assert al[("night", "add")] == [0.015] and al[("night", "cancel")] == [0.0025]          # no operating point -> smallest
    assert al[("rain", "cancel")] == [0.0025] and len(used) == 4
    prompts = {t.name: {"eval": [{"id": "p1", "text": "a cat", "seed": 100}]} for t in tasks}
    rows = gen.plan_rows(tasks, prompts, "eval", ["add", "cancel"], ["ao_opt", "diffmean"], al)
    vec = [r for r in rows if r["alpha"] is not None]
    assert {(r["task"], r["direction"], r["alpha"]) for r in vec} == {
        ("night", "add", 0.015), ("night", "cancel", 0.0025), ("rain", "add", 0.005), ("rain", "cancel", 0.0025)}
    assert len(vec) == 8


def test_alphas_from_success_ok(tmp_path):
    gen = _load_script("103_attr_steer_generate.py", "attr_steer_gen103_sok")
    tasks = parse_tasks(Config().steering_attr.tasks, ["night", "rain"])
    (tmp_path / "operating_points.json").write_text(json.dumps({"points": {
        "night/add/ao_opt": {"alpha": 0.0025}, "rain/add/ao_opt": {"alpha": 0.005}}}))
    man = [{"method": "ao_opt", "alpha": a} for a in (0.0025, 0.005, 0.015)]
    (tmp_path / "manifest.jsonl").write_text("".join(json.dumps(r) + "\n" for r in man))
    ev = tmp_path / "ev"
    ev.mkdir()
    rows = [("night", "add", "ao_opt", "0.0025", "0.0"), ("night", "add", "ao_opt", "0.005", "0.25"),
            ("night", "add", "ao_opt", "0.015", "0.25"), ("night", "add", "none", "", "0.9"),        # ties -> smaller alpha
            ("night", "add", "diffmean", "0.015", "0.9"),
            ("night", "cancel", "ao_opt", "0.0025", "0.1"), ("night", "cancel", "ao_opt", "0.015", "0.5")]
    (ev / "metrics.csv").write_text("set,task,direction,method,alpha,n,success,success_ok\n" + "".join(
        f"dev,{t},{d},{m},{a},32,{s},{s}\n" for t, d, m, a, s in rows))
    al, used = gen.alphas_from(tmp_path, "ao_opt", tasks, ["add", "cancel"], "success_ok", ev)
    assert al[("night", "add")] == [0.005] and al[("night", "cancel")] == [0.015]
    assert al[("rain", "add")] == [0.005] and al[("rain", "cancel")] == [0.0025]      # not in 104 -> operating point -> smallest
    assert "max success_ok" in used[0]["how"] and used[2]["how"].startswith("no rows in 104")
    with pytest.raises(SystemExit):
        gen.alphas_from(tmp_path, "ao_opt", tasks, ["add"], "success_ok", None)
    with pytest.raises(ValueError):
        SteeringAttrOptConfig(alpha_select="max")


def test_slider_steps_and_controller(monkeypatch):
    sl = _load_script("106_attr_steer_slider.py", "attr_steer_slider106_t")
    sig = [1.0, 0.9874, 0.9741, 0.9601, 0.9454, 0.9298, 0.9133, 0.8959, 0.8774, 0.8577, 0.8367, 0.8143, 0.7904, 0.0]
    assert sl.slider_steps(sig, 0.8364) == [11, 12] and sl.slider_steps(sig, None) is None
    assert sl.slider_steps(sig, 1.0) == list(range(13))          # --start-sigma 1 means all steps (slider_all)
    be = _backend()
    seen = []

    class _Ctl:
        def before_step(self, i):
            seen.append(i)

    generate_images(be, None, ["a cat"], [1], controller=_Ctl())
    assert seen == list(range(6)) + [None]


# ---- 107 -> 103 (dev, eval) -> 104 end to end -------------------------------------------------------------


class _FakeVlm:
    model = "fake"

    def generate_many(self, reqs, max_concurrency=8, desc=""):
        out = []
        for r in reqs:
            name = Path(r["images"][0]).as_posix()
            target = "yes" if ("/prompt/" in name or "ao_opt/" in name) else "no"
            out.append(SimpleNamespace(parsed={"target": target, "subject": "animal", "style": "photograph",
                                               "setting": "outdoor", "shot": "wide"}, text=""))
        return out

    def usage_summary(self):
        return "{}"


def test_opt_scripts_end_to_end(tmp_path, monkeypatch):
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
  keep_questions: ["what ?", "where ?"]
  opt:
    rho: 0.5
    lr: 0.05
    steps: 2
    micro_batch: 1
    keep_pool: 1
    keep_per_step: 1
    max_new_tokens: 3
    gammas: [0.2, 0.8]
  tasks:
    - name: night
      positive: ", at night"
      negative: ", during the day"
      questions: ["what time ?"]
      answers: [["night", "day"]]
      judge: "Is it night?"
""", encoding="utf-8")
    p_run = tmp_path / "prep"
    p_run.mkdir()
    sets = {"create": [{"id": "c1", "text": "a cat", "seed": 1, "source": "train"},
                       {"id": "c2", "text": "a dog", "seed": 2, "source": "train"}],
            "dev": [{"id": "d1", "text": "a cat", "seed": 0, "source": "heldout"}],
            "judge_check": [], "eval": [{"id": "e1", "text": "a dog", "seed": 100, "source": "heldout"}]}
    (p_run / "prompts.json").write_text(json.dumps({"night": sets}))
    (p_run / "scale.json").write_text(json.dumps({"scale": {"night": 2.0}}))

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
        AoScorer(oracle if variant == "trained" else tiny_oracle(), device="cpu", stream="img"),
        float(backend.sigmas[step]), step))
    emit = tmp_path / "emit.txt"
    opt = _load_script("107_attr_steer_opt.py", "attr_steer_opt107")
    monkeypatch.setattr(sys, "argv", ["107", "--config", str(cfg_path), "--prepare-run", str(p_run), "--device", "cpu",
                                      "--emit-run-dir", str(emit)])
    opt.main()
    o_run = Path(emit.read_text().strip())
    vecs = torch.load(o_run / "checkpoints" / "vectors.pt")
    assert set(vecs["night"]) == {"ao_opt@add", "ao_opt@cancel", "ao_opt_untrained@add", "ao_opt_untrained@cancel"}
    assert all(abs(float(v.norm()) - 1) < 1e-5 for v in vecs["night"].values())
    assert len((o_run / "train.csv").read_text().splitlines()) == 1 + 4 * 2
    assert "Training summary" in (o_run / "summary.md").read_text(encoding="utf-8")
    # exit 1 if any combination failed (finished ones are skipped with --resume)
    monkeypatch.setattr(sys, "argv", ["107", "--config", str(cfg_path), "--prepare-run", str(p_run), "--device", "cpu",
                                      "--methods", "ao_opt", "--resume", str(o_run)])
    opt.main()                                     # all done -> no training (and no failures)

    gen = _load_script("103_attr_steer_generate.py", "attr_steer_gen103")
    monkeypatch.setattr(sys, "argv", ["103", "--config", str(cfg_path), "--prepare-run", str(p_run), "--vectors-run",
                                      str(o_run), "--set", "dev", "--methods", "ao_opt,ao_opt_untrained", "--alphas",
                                      "0.2,0.8", "--device", "cpu", "--emit-run-dir", str(emit)])
    gen.main()
    g_dev = Path(emit.read_text().strip())
    man = [json.loads(l) for l in (g_dev / "manifest.jsonl").read_text().splitlines()]
    assert len(man) == (2 + 2 * 2) + (3 + 2 * 2)
    assert "restore the token norm" in (g_dev / "summary.md").read_text(encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["103", "--config", str(cfg_path), "--prepare-run", str(p_run), "--vectors-run",
                                      str(o_run), "--set", "eval", "--methods", "ao_opt,ao_opt_untrained",
                                      "--alphas-from", str(g_dev), "--device", "cpu", "--emit-run-dir", str(emit)])
    gen.main()
    g_eval = Path(emit.read_text().strip())
    man = [json.loads(l) for l in (g_eval / "manifest.jsonl").read_text().splitlines()]
    ops = json.loads((g_dev / "operating_points.json").read_text())["points"]
    for d in ("add", "cancel"):
        a = {r["alpha"] for r in man if r["direction"] == d and r["alpha"] is not None}
        op = (ops.get(f"night/{d}/ao_opt") or {}).get("alpha")
        assert a == {op if op is not None else 0.2}

    # SHIFT-style run (strength 0 and the default strength); reuses the none images
    shift_like = tmp_path / "shift_like"
    shift_like.mkdir()
    rows = []
    for r in man:
        if r["method"] in ("none", "prompt", "opposite"):
            rows.append({**r, "image": str(g_eval / r["image"])})
        if r["method"] == "none":
            for s in (0.0, 25.0):
                rows.append({**r, "method": "shift", "alpha": s, "image": str(g_eval / r["image"])})
    (shift_like / "manifest.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))

    from diffusion_ao.steering.attr import metrics as metrics_mod
    from diffusion_ao.t3 import label as label_mod

    monkeypatch.setattr(label_mod, "make_label_vlm", lambda *a, **k: _FakeVlm())

    class _FakeMetrics:
        def __init__(self, *a, **k):
            pass

        def pairs(self, imgs, refs):
            return [0.1] * len(imgs), [0.2] * len(imgs)

        def clip_scores(self, imgs, texts):
            return [25.0] * len(imgs)

    monkeypatch.setattr(metrics_mod, "PreserveMetrics", _FakeMetrics)
    ev = _load_script("104_attr_steer_eval.py", "attr_steer_eval104")
    monkeypatch.setattr(sys, "argv", ["104", "--config", str(cfg_path), "--gen-run", f"{g_dev},{g_eval},{shift_like}",
                                      "--emit-run-dir", str(emit)])
    ev.main()
    e_run = Path(emit.read_text().strip())
    summary = (e_run / "summary.md").read_text(encoding="utf-8")
    assert "success (judge only)" in summary and "SHIFT preservation" in summary
    import pandas as pd

    m = pd.read_csv(e_run / "metrics.csv")
    assert "success_ok" in m.columns and (m["success_ok"] <= m["success"] + 1e-9).all()
    assert (e_run / "plots" / "success_eval_add.png").exists() and (e_run / "plots" / "success_dev_add.png").exists()


def test_vlm_shared_encoding_matches_hf_forward(monkeypatch):
    """With a small random Mllama (real processor), encode + row_logprobs equal a normal forward with pixel_values,
    and image_grad equals the single-stage gradient (cross-attention gates set to 1, since 0 blocks the image)."""
    from transformers import AutoProcessor, MllamaConfig, MllamaForConditionalGeneration

    from diffusion_ao.steering.attr.vlm_grad import VlmScorer

    mid = "meta-llama/Llama-3.2-11B-Vision-Instruct"
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    try:
        proc = AutoProcessor.from_pretrained(mid)
        full = MllamaConfig.from_pretrained(mid)
    except Exception as e:  # noqa: BLE001 - cannot check without a local processor
        pytest.skip(f"Mllama processor not available: {e}")
    vc, tc = full.vision_config.to_dict(), full.text_config.to_dict()
    vc.update(hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_global_layers=1, attention_heads=2,
              intermediate_layers_indices=[0, 1], vision_output_dim=96)
    tc.update(hidden_size=64, intermediate_size=128, num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=2,
              cross_attention_layers=[1])
    torch.manual_seed(0)
    model = MllamaForConditionalGeneration(MllamaConfig(vision_config=vc, text_config=tc,
                                                        image_token_index=full.image_token_index)).float().eval()
    for n, p in model.named_parameters():
        if "gate" in n:
            p.data.fill_(1.0)
    model.requires_grad_(False)
    sc = VlmScorer.__new__(VlmScorer)
    sc.device, sc.dtype, sc.processor, sc.model, sc.checked = "cpu", torch.float32, proc, model, True
    proc.tokenizer.padding_side = "left"
    if proc.tokenizer.pad_token is None:
        proc.tokenizer.pad_token = proc.tokenizer.eos_token
    ip = proc.image_processor
    sc.size = int(ip.size["height"])
    sc.mean, sc.std = torch.tensor(ip.image_mean).view(1, 3, 1, 1), torch.tensor(ip.image_std).view(1, 3, 1, 1)
    img = torch.rand(1, 3, 512, 512, generator=torch.Generator().manual_seed(1))
    q, answers = "What season does the scene suggest?", ["Winter.", "Summer, with green trees."]
    inputs, n_ans = sc._inputs(q, answers, sc._dummy())
    logits = model(**{**inputs, "pixel_values": sc.pixels(img, inputs["pixel_values"])}).logits
    ids, t = inputs["input_ids"], inputs["input_ids"].shape[1]
    ref = torch.stack([logits[r, t - k - 1:t - 1].float().log_softmax(-1).gather(-1, ids[r, t - k:, None]).mean()
                       for r, k in enumerate(n_ans)])
    assert torch.allclose(ref, sc.row_logprobs(sc.encode(img), q, answers), atol=1e-5)
    img1 = img.clone().requires_grad_(True)
    lp = sc.row_logprobs(sc.encode(img1), q, answers)
    (lp[0] - lp[1]).backward()
    g2, _ = sc.image_grad(img, [(q, answers, lambda lp: (lp[0] - lp[1], {}))])
    assert float(g2.abs().sum()) > 0 and torch.allclose(img1.grad, g2, atol=1e-6, rtol=1e-4)
