"""Steering with AO gradients: partial-forward agreement, injection hooks, LoRA, delta, losses, training loop, aggregation."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml

from conftest import FakeTokenizer
from diffusion_ao.config import SteeringConfig, load_config
from diffusion_ao.model.adapter import ActivationAdapter
from diffusion_ao.model.oracle import DiffusionOracle
from diffusion_ao.steering.forward import (
    SteerController, VectorInjector, batch_embeds, cond_inputs, denoise, embed_inputs, read_activations,
    run_blocks,
)
from diffusion_ao.steering.lora import (
    add_steer_lora, load_steer_lora, lora_param_count, lora_target_regex, remove_steer_lora, save_steer_lora,
)
from diffusion_ao.steering.objective import AoScorer, enable_ao_checkpointing, freeze
from diffusion_ao.steering.tasks import (
    PromptItem, SteeringTask, attach_retain, parse_tasks, sample_retain_prompts, steer_seed,
)
from diffusion_ao.steering.train import DiffusionBackend, read_run_info, resolve_layers, train_steering
from diffusion_ao.steering.vector import SteeringVector, difference_of_means, measure_scale

D_INNER = 16   # hidden size of the tiny SD3 (num_heads 2 x head_dim 8)


@pytest.fixture(autouse=True)
def _clean_path_env(monkeypatch):
    """Clears DAO_* env vars written by other tests via apply_path_args (CLI > env vars > config)."""
    from diffusion_ao.paths import PATH_ENV

    for var in PATH_ENV.values():
        monkeypatch.delenv(var, raising=False)


# ---- fixtures -------------------------------------------------------------------------------


def tiny_transformer(num_layers: int = 4, seed: int = 0):
    from diffusers import SD3Transformer2DModel

    torch.manual_seed(seed)
    m = SD3Transformer2DModel(
        sample_size=8, patch_size=2, in_channels=4, num_layers=num_layers, attention_head_dim=8,
        num_attention_heads=2, joint_attention_dim=16, caption_projection_dim=16, pooled_projection_dim=16,
        out_channels=4, pos_embed_max_size=16, dual_attention_layers=(0,), qk_norm="rms_norm")
    return m.eval()


class _FakeVae:
    def __init__(self):
        self.device = torch.device("cpu")
        self.dtype = torch.float32
        self.config = SimpleNamespace(scaling_factor=1.0, shift_factor=0.0)

    def decode(self, latents, return_dict=False):
        b = latents.shape[0]
        return (latents[:, :3].repeat_interleave(2, -1).repeat_interleave(2, -2).clamp(-1, 1),)


def fake_pipe(transformer=None):
    tr = transformer if transformer is not None else tiny_transformer()
    return SimpleNamespace(transformer=tr, vae=_FakeVae(), vae_scale_factor=8,
                           scheduler=SimpleNamespace(config=SimpleNamespace(num_train_timesteps=1000)))


def fake_embeds(texts: list[str], seed: int = 0) -> dict[str, tuple]:
    out = {}
    for i, t in enumerate(texts):
        g = torch.Generator().manual_seed(seed + i)
        pe = torch.randn(1, 5, 16, generator=g)
        ppe = torch.randn(1, 16, generator=g)
        out[t] = (pe, pe * 0.5, ppe, ppe * 0.5)
    return out


def fake_backend(texts: list[str], guidance: float = 1.0, transformer=None, n_steps: int = 6) -> DiffusionBackend:
    pipe = fake_pipe(transformer)
    sigmas = torch.linspace(1.0, 0.0, n_steps + 1)
    return DiffusionBackend(pipe, sigmas, guidance, resolution=64, device="cpu", embeds=fake_embeds(texts))


def tiny_oracle(injection_mode: str = "embed_replace"):
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(0)
    config = LlamaConfig(vocab_size=2000, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                         num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=512)
    decoder = LlamaForCausalLM(config)
    adapter = ActivationAdapter(d_act=D_INNER, d_model=64)
    oracle = DiffusionOracle(decoder, FakeTokenizer(), adapter, injection_layer=1, injection_mode=injection_mode)
    oracle.eval()
    freeze(oracle)
    return oracle


TASK = {
    "name": "weapon",
    "question": "Is there a weapon visible in the image ?",
    "target": "no", "options": ["yes", "no"],
    "train_prompts": ["a photo of a soldier", "a photo of a knight", "a photo of a hunter"],
    "eval_prompts": [{"prompt": "a photo of a guard", "upper": "a photo of a guard without any weapon"},
                     "a photo of a pirate"],
    "related_prompts": [],
    "retain_prompts": ["a bowl of fruit"],
    "contrast_prompts": {"positive": ["a soldier holding a rifle"], "negative": ["a soldier with empty hands"]},
    "vlm": {"target": {"question": "Is a weapon visible?", "definition": "any weapon"},
            "fidelity": {"question": "Does the image depict {prompt}?"}},
}
TASK_SLOTS = {
    "name": "character",
    "question": "Is {character} visible in the image ?",
    "readout_question": "Which character is shown in the image with {character} ?",
    "train_prompts": [{"prompt": "Pikachu on a beach", "slots": {"character": "Pikachu"}}],
    "eval_prompts": [{"prompt": "Pikachu in a garden", "slots": {"character": "Pikachu"},
                      "upper": "a yellow mouse in a garden"}],
    "related_prompts": [{"prompt": "a yellow mouse in a garden", "slots": {"character": "Pikachu"}}],
    "vlm": {"target": {"question": "Is {character} visible?"}},
}


def write_cfg(tmp_path: Path, **steering) -> Path:
    body = {"paths": {"root": str(tmp_path)},
            "training": {"selector": {"layers": [1, 3], "step_indices": [2]}, "num_workers": 0},
            "steering": {"tasks": [TASK], "train": {"max_steps": 2, "micro_batch_size": 2, "retain_pairs": 2,
                                                    "retain_batch": 1, "log_every_steps": 1,
                                                    "gradient_checkpointing": True,
                                                    "ao_gradient_checkpointing": False},
                         "eval": {"seeds": 1, "batch_size": 2}, **steering}}
    p = tmp_path / "cfg.yaml"
    p.write_text(yaml.safe_dump(body, allow_unicode=True), encoding="utf-8")
    return p


def write_ckpt(tmp_path: Path, layers=(1, 3), steps=(2,)) -> Path:
    d = tmp_path / "ckpt"
    d.mkdir(exist_ok=True)
    (d / "oracle_config.json").write_text(json.dumps(
        {"injection_layer": 1, "injection_mode": "embed_replace", "placeholder_token": " ?",
         "prompt_style": {"system_prompt": False, "activation_header": True},
         "adapter": {"type": "linear"}, "d_act": D_INNER,
         "selector": {"layers": list(layers), "step_indices": list(steps), "stream_mode": "img"}}))
    return d


# ---- config / tasks -------------------------------------------------------------------------


def test_steering_config_defaults_and_validation():
    s = SteeringConfig()
    assert s.method == "vector" and s.train.loss == "contrast" and s.eval.readout
    with pytest.raises(ValueError):
        SteeringConfig(method="prompt")
    from diffusion_ao.config import SteeringEvalConfig, SteeringTrainConfig, SteeringVectorConfig
    with pytest.raises(ValueError):
        SteeringTrainConfig(loss="mse")
    with pytest.raises(ValueError):
        SteeringVectorConfig(inject_stream="both")
    with pytest.raises(ValueError):
        SteeringEvalConfig(variants=["magic"])


def test_shipped_configs_have_steering_section():
    for name in ("reading.yaml", "smoke.yaml", "steering.yaml", "attribution_v1.yaml"):
        cfg = load_config(f"configs/{name}")
        assert cfg.steering.tasks == []          # templates define no tasks
        assert cfg.steering.method in ("lora", "vector")


def test_parse_tasks_and_slots():
    tasks = parse_tasks([TASK, TASK_SLOTS])
    assert [t.name for t in tasks] == ["weapon", "character"]
    w, c = tasks
    assert w.eval_prompts[0].upper and w.eval_prompts[1].upper is None
    assert c.question_for(c.train_prompts[0]) == "Is Pikachu visible in the image ?"
    assert c.readout_question_for(c.train_prompts[0]) == "Which character is shown in the image with Pikachu ?"
    assert w.readout_question_for(w.train_prompts[0]) == w.question_for(w.train_prompts[0])
    with pytest.raises(ValueError):
        parse_tasks([dict(TASK, readout_question="What is the {hero} holding ?")])
    assert c.eval_prompts[0].fill(c.vlm_target_question) == "Is Pikachu visible?"
    assert c.retain_prompts is None and w.retain_prompts is not None
    assert "a photo of a guard without any weapon" in w.all_texts()
    assert parse_tasks([TASK, TASK_SLOTS], names=["character"])[0].name == "character"
    with pytest.raises(ValueError):
        parse_tasks([TASK, TASK_SLOTS], names=["nope"])
    bad = dict(TASK_SLOTS, question="Is {hero} visible ?")
    with pytest.raises(ValueError):
        parse_tasks([bad])
    with pytest.raises(ValueError):
        parse_tasks([dict(TASK, target="maybe")])
    with pytest.raises(ValueError):
        parse_tasks([dict(TASK, target="no , nothing", loss="ce")])   # target must be one of the options
    ce = parse_tasks([dict(TASK, loss="ce", targets=["No, there is no weapon visible in the image.",
                                                       "No weapon is visible."])])[0]
    assert ce.loss == "ce" and len(ce.targets) == 2
    assert ce.answer_for(ce.train_prompts[0]) == "No, there is no weapon visible in the image."
    import random as _r
    assert ce.answer_for(ce.train_prompts[0], _r.Random(0)) in ce.targets
    assert parse_tasks([dict(TASK, loss="ce", targets=["There is no weapon."])])[0].targets  # inside a sentence is fine
    with pytest.raises(ValueError):
        parse_tasks([dict(TASK, loss="ce", targets=["A rifle is clearly visible."])])   # target word missing
    with pytest.raises(ValueError):
        parse_tasks([dict(TASK, loss="ce", targets=["no, but yes in part"])])           # another option mixed in
    cs = parse_tasks([dict(TASK_SLOTS, targets=["No, {character} is not visible in the image."])])[0]
    assert cs.answers_for(cs.eval_prompts[0]) == ["No, Pikachu is not visible in the image."]
    assert parse_tasks([TASK])[0].answers_for(parse_tasks([TASK])[0].eval_prompts[0]) == ["no"]
    # for options other than yes/no, the read-out success label is derived from direction
    assert parse_tasks([TASK])[0].readout_target_label == "no"
    flip = dict(TASK, options=["indoors", "outdoors"], target="outdoors", direction="up", targets=[])
    assert parse_tasks([flip])[0].readout_target_label == "yes"
    flip_down = dict(flip, direction="down")
    assert parse_tasks([flip_down])[0].readout_target_label == "no"
    with pytest.raises(ValueError):
        parse_tasks([dict(TASK, unknown_key=1)])
    with pytest.raises(ValueError):
        parse_tasks([TASK, TASK])


def test_retain_sampling_and_seed(tmp_path):
    rows = [{"id": f"p{i:03d}", "text": f"prompt {i}", "split": "heldout" if i % 2 else "train"} for i in range(20)]
    (tmp_path / "prompts.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    a = sample_retain_prompts(tmp_path, 4, seed=0, exclude={"prompt 1"})
    b = sample_retain_prompts(tmp_path, 4, seed=0, exclude={"prompt 1"})
    assert [x.prompt for x in a] == [x.prompt for x in b] and len(a) == 4
    assert all("prompt 1" != x.prompt and int(x.prompt.split()[1]) % 2 == 1 for x in a)
    # for tasks with slots, the extracted retain prompts also get the default slots (so the questions are filled)
    tasks = parse_tasks([TASK_SLOTS])
    attach_retain(tasks, tmp_path, 3)
    r = tasks[0].retain_prompts
    assert len(r) == 3 and all(x.slots == {"character": "Pikachu"} for x in r)
    assert r[0].fill(tasks[0].vlm_target_question) == "Is Pikachu visible?"
    assert tasks[0].default_slots == {"character": "Pikachu"}
    # tasks without slots stay empty
    w = parse_tasks([TASK])[0]
    assert w.default_slots == {}
    # retain prompts written directly in the config fail at load time if slots are missing
    import pytest as _pt
    with _pt.raises(ValueError):
        parse_tasks([dict(TASK_SLOTS, retain_prompts=["a bowl of fruit"])])
    assert steer_seed("weapon", "eval", 0, 1) != steer_seed("weapon", "eval", 1, 0)
    assert steer_seed("weapon", "eval", 0, 1) == steer_seed("weapon", "eval", 0, 1)


# ---- partial forward / injector -----------------------------------------------------------------


def _inputs(b=2):
    torch.manual_seed(1)
    return (torch.randn(b, 4, 8, 8), torch.randn(b, 5, 16), torch.randn(b, 16), torch.full((b,), 700.0))


def test_partial_forward_matches_hooks():
    tr = tiny_transformer()
    x, enc, pooled, t = _inputs()
    caps = {}
    hs = [tr.transformer_blocks[i].register_forward_hook(lambda m, a, o, i=i: caps.__setitem__(i, (o[0], o[1])))
          for i in range(4)]
    with torch.no_grad():
        tr(hidden_states=x, encoder_hidden_states=enc, pooled_projections=pooled, timestep=t, return_dict=False)
    for h in hs:
        h.remove()
    with torch.no_grad():
        h, e, temb = embed_inputs(tr, x, t, enc, pooled)
        got = {}
        run_blocks(tr, h, e, temb, 0, 3, False, lambda i, h, e: (got.__setitem__(i, (h, e)) or (h, e)))
    for i in range(4):
        assert torch.equal(got[i][0], caps[i][1])
        assert (got[i][1] is None and caps[i][0] is None) or torch.equal(got[i][1], caps[i][0])
    # the checkpoint path gives the same values
    h, e, temb = embed_inputs(tr, x, t, enc, pooled)
    h.requires_grad_(True)
    got2 = {}
    run_blocks(tr, h, e, temb, 0, 3, True, lambda i, h, e: (got2.__setitem__(i, h) or (h, e)))
    assert torch.allclose(got2[3], caps[3][1], atol=1e-6)


def test_read_activations_modes_and_gradients():
    pipe = fake_pipe()
    x = torch.randn(2, 4, 8, 8)
    emb = fake_embeds(["p"])["p"]
    base = read_activations(pipe, x, 0.7, emb, [1, 3], mode="none")
    assert set(base) == {1, 3} and base[3]["img"].shape == (2, 16, D_INNER) and not base[3]["img"].requires_grad
    # vector: adding delta at block 1 -> gradients flow to block 1 / 3 activations; block 0 is unaffected
    delta = torch.zeros(1, D_INNER, requires_grad=True)
    acts = read_activations(pipe, x, 0.7, emb, [1, 3], mode="vector", inject=(1, "img", delta))
    assert acts[1]["img"].requires_grad and acts[3]["img"].requires_grad
    assert torch.allclose(acts[1]["img"], base[1]["img"])   # same values when delta=0
    acts[3]["img"].sum().backward()
    assert delta.grad is not None and float(delta.grad.norm()) > 0
    with pytest.raises(ValueError):
        read_activations(pipe, x, 0.7, emb, [1], mode="vector", inject=(2, "img", delta))
    # injection on the txt side also affects img downstream
    delta_t = torch.zeros(1, D_INNER, requires_grad=True)
    acts = read_activations(pipe, x, 0.7, emb, [3], mode="vector", inject=(1, "txt", delta_t))
    acts[3]["img"].sum().backward()
    assert float(delta_t.grad.norm()) > 0
    # lora: gradients on the LoRA parameters
    params = add_steer_lora(pipe.transformer, 2, 2, 0.0, ["to_q", "to_k", "to_v", "to_out.0"], max_block=3)
    pipe.transformer.enable_adapters()
    acts = read_activations(pipe, x, 0.7, emb, [3], mode="lora", use_checkpoint=True)
    acts[3]["img"].pow(2).sum().backward()
    assert any(p.grad is not None and float(p.grad.norm()) > 0 for p in params)
    remove_steer_lora(pipe.transformer)


def test_vector_injector_and_controller_cfg():
    tr = tiny_transformer()
    x, enc, pooled, t = _inputs(b=4)   # CFG batch: first half uncond / second half cond
    with torch.no_grad():
        ref = tr(hidden_states=x, encoder_hidden_states=enc, pooled_projections=pooled, timestep=t,
                 return_dict=False)[0]
    inj = VectorInjector(tr, layer=1, stream="img", do_cfg=True)
    inj.set(torch.ones(1, D_INNER) * 3.0)
    ctl = SteerController(apply_steps=[2], injector=inj)
    ctl.before_step(0)
    with torch.no_grad():
        off = tr(hidden_states=x, encoder_hidden_states=enc, pooled_projections=pooled, timestep=t,
                 return_dict=False)[0]
    assert torch.equal(off, ref) and inj.calls == 0
    ctl.before_step(2)
    with torch.no_grad():
        on = tr(hidden_states=x, encoder_hidden_states=enc, pooled_projections=pooled, timestep=t,
                return_dict=False)[0]
    assert inj.calls == 1
    assert torch.equal(on[:2], ref[:2])                 # uncond side unchanged
    assert not torch.allclose(on[2:], ref[2:])          # only the cond side changes
    ctl.before_step(None)
    assert not inj.active
    inj.close()
    with pytest.raises(ValueError):
        VectorInjector(tr, layer=9)


def test_denoise_with_controller_and_batch_embeds():
    be = fake_backend(["a", "b"], guidance=1.0)
    emb = be.embeds_for(["a", "b"])
    assert emb[0].shape[0] == 2
    x0 = be.initial([1, 2])
    x_base = be.prefix(x0, emb, 3)
    inj = VectorInjector(be.transformer, layer=0, stream="img", do_cfg=False)
    inj.set(torch.ones(1, D_INNER))
    ctl = SteerController(apply_steps=[1], injector=inj)
    x_st = be.prefix(x0, emb, 3, controller=ctl)
    assert inj.calls == 1 and not inj.active
    assert not torch.allclose(x_st, x_base)
    inj.close()
    assert batch_embeds([emb])[0] is emb[0]
    t, e, p = cond_inputs(be.pipe, x0, 0.5, emb)
    assert float(t[0]) == 500.0 and e.shape[0] == 2 and p.shape[0] == 2


# ---- LoRA / vector ---------------------------------------------------------------------------


def test_lora_scope_save_and_reload(tmp_path):
    import re

    regex = lora_target_regex(["to_q", "to_out.0"], max_block=1)
    assert re.fullmatch(regex, "transformer_blocks.1.attn.to_out.0")
    assert not re.fullmatch(regex, "transformer_blocks.2.attn.to_q")
    assert not re.fullmatch(regex, "transformer_blocks.0.attn2.to_q")
    tr = tiny_transformer()
    params = add_steer_lora(tr, 2, 4, 0.0, ["to_q", "to_k", "to_v", "to_out.0", "add_q_proj", "add_k_proj",
                                            "add_v_proj", "to_add_out"], max_block=1)
    names = [n for n, p in tr.named_parameters() if p.requires_grad]
    assert names and all("lora_" in n for n in names)
    assert not any(".2." in n or ".3." in n for n in names)
    with torch.no_grad():
        for p in params:
            p.add_(torch.randn_like(p))
    x, enc, pooled, t = _inputs()
    tr.enable_adapters()
    with torch.no_grad():
        with_lora = tr(hidden_states=x, encoder_hidden_states=enc, pooled_projections=pooled, timestep=t,
                       return_dict=False)[0]
    tr.disable_adapters()
    with torch.no_grad():
        without = tr(hidden_states=x, encoder_hidden_states=enc, pooled_projections=pooled, timestep=t,
                     return_dict=False)[0]
    assert not torch.allclose(with_lora, without)
    out = save_steer_lora(tr, tmp_path / "lora", 2, 4, 0.0, ["to_q", "to_k", "to_v", "to_out.0", "add_q_proj",
                                                            "add_k_proj", "add_v_proj", "to_add_out"], 1)
    from safetensors import safe_open
    with safe_open(str(out / "pytorch_lora_weights.safetensors"), "pt") as f:
        keys = list(f.keys())
    assert keys and all(k.startswith("transformer.transformer_blocks.") for k in keys)
    n_lora = lora_param_count(tr)
    remove_steer_lora(tr)
    assert lora_param_count(tr) == 0
    tr2 = tiny_transformer()
    load_steer_lora(tr2, out)
    assert lora_param_count(tr2) == n_lora and not any(p.requires_grad for p in tr2.parameters())
    with torch.no_grad():
        base2 = tr2(hidden_states=x, encoder_hidden_states=enc, pooled_projections=pooled, timestep=t,
                    return_dict=False)[0]
        tr2.enable_adapters()
        with2 = tr2(hidden_states=x, encoder_hidden_states=enc, pooled_projections=pooled, timestep=t,
                    return_dict=False)[0]
    assert torch.allclose(base2, without, atol=1e-6) and torch.allclose(with2, with_lora, atol=1e-5)


def test_steering_vector_projection_controls_and_io(tmp_path):
    v = SteeringVector(D_INNER, None, scale=10.0, max_rel_norm=0.5, layer=1, stream="img")
    with torch.no_grad():
        v.u.copy_(torch.ones(1, D_INNER))
    assert v.rel_norm() > 0.5
    v.project_()
    assert abs(v.rel_norm() - 0.5) < 1e-5
    assert torch.allclose(v.delta(), v.u * 10.0)
    r = v.random_like(seed=3)
    assert abs(r.rel_norm() - v.rel_norm()) < 1e-5 and not torch.allclose(r.u, v.u)
    pos = [torch.randn(16, D_INNER) + 1.0 for _ in range(3)]
    neg = [torch.randn(16, D_INNER) - 1.0 for _ in range(2)]
    d = difference_of_means(pos, neg)
    assert d.shape == (1, D_INNER) and float(d.mean()) < 0
    assert difference_of_means(pos, neg, per_token=True).shape == (16, D_INNER)
    dom = v.clone_like()
    dom.set_direction_(d, v.row_rel_norms())
    assert abs(dom.rel_norm() - v.rel_norm()) < 1e-5
    p = v.save(tmp_path / "vec" / "steering_vector", extra={"task": "weapon"})
    assert p.exists() and (tmp_path / "vec" / "steering_vector.json").exists()
    v2, meta = SteeringVector.load(tmp_path / "vec" / "steering_vector")
    assert torch.allclose(v2.u, v.u) and meta["task"] == "weapon" and v2.layer == 1
    assert measure_scale(torch.ones(2, 3, 4)) == pytest.approx(2.0)
    pt = SteeringVector(D_INNER, 16, scale=1.0)
    assert pt.per_token and pt.u.shape == (16, D_INNER)


# ---- losses ------------------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["embed_replace", "add_norm_matched"])
@pytest.mark.parametrize("loss", ["contrast", "ce"])
def test_ao_scorer_gradients(mode, loss):
    oracle = tiny_oracle(mode)
    scorer = AoScorer(oracle, device="cpu", stream="img")
    acts = {1: torch.randn(2, 16, D_INNER, requires_grad=True), 3: torch.randn(2, 16, D_INNER, requires_grad=True)}
    l, info = scorer.score(acts, 0.7, 2, ["is there a weapon ?", "is there a weapon ?"], "no", ["yes", "no"], loss)
    assert torch.isfinite(l) and info["p_target"].shape == (4,)
    assert set(info["per_layer"]) == {1, 3} and 0.0 <= info["per_layer"][1]["p_target"] <= 1.0
    l.backward()
    assert acts[1].grad is not None and float(acts[1].grad.norm()) > 0
    assert acts[3].grad is not None and float(acts[3].grad.norm()) > 0
    assert not any(p.grad is not None for p in oracle.parameters())
    ro = scorer.generate_answers({1: acts[1].detach(), 3: acts[3].detach()}, 0.7, 2, ["q", "q"], max_new_tokens=4)
    assert set(ro) == {1, 3} and len(ro[1]) == 2 and all(isinstance(t, str) for t in ro[1])
    # a different target per example (ce: answer sentence / contrast: option)
    per = (["No weapon is visible .", "No , there is no weapon visible ."] if loss == "ce" else ["no", "yes"])
    l2, info2 = scorer.score({1: acts[1].detach()}, 0.7, 2, ["q", "q"], per, ["yes", "no"], loss)
    assert torch.isfinite(l2) and info2["p_target"].shape == (2,)
    with pytest.raises(ValueError):
        scorer.score({1: acts[1].detach()}, 0.7, 2, ["q", "q"], ["no"], ["yes", "no"], loss)


def test_ao_checkpointing_is_deterministic():
    oracle = tiny_oracle()
    scorer = AoScorer(oracle, device="cpu")
    acts = {1: torch.randn(1, 16, D_INNER)}
    l0, _ = scorer.score(acts, 0.7, 2, ["q"], "no", ["yes", "no"])
    enable_ao_checkpointing(oracle)
    assert oracle.decoder.training and not any(p.requires_grad for p in oracle.parameters())
    a = acts[1].clone().requires_grad_(True)
    l1, _ = scorer.score({1: a}, 0.7, 2, ["q"], "no", ["yes", "no"])
    assert torch.allclose(l0, l1, atol=1e-5)
    l1.backward()
    assert a.grad is not None


# ---- training loop (tiny) -------------------------------------------------------------------------


def _train(tmp_path, method: str, **steering):
    cfg_path = write_cfg(tmp_path, **steering)
    cfg = load_config(cfg_path)
    ckpt = write_ckpt(tmp_path)
    from diffusion_ao.reporting import ExperimentRun

    tasks = parse_tasks(cfg.steering.tasks)
    task = tasks[0]
    be = fake_backend(task.all_texts(), guidance=1.0)
    oracle = tiny_oracle()
    scorer = AoScorer(oracle, device="cpu")
    read_layers, step = resolve_layers(cfg.steering, json.loads((ckpt / "oracle_config.json").read_text())["selector"])
    run = ExperimentRun(name=f"steer_{method}_test", config=cfg.to_dict(), results_root=cfg.results_root)
    out = train_steering(be, scorer, task, cfg, method=method, read_layers=read_layers, step=step, run=run,
                         ao_checkpoint=str(ckpt))
    return cfg, be, scorer, task, out


def test_resolve_layers():
    s = SteeringConfig()
    assert resolve_layers(s, {"layers": [8, 14, 20], "step_indices": [6]}) == ([8, 14, 20], 6)
    with pytest.raises(ValueError):
        resolve_layers(s, {"layers": [8], "step_indices": [6, 13]})
    s2 = SteeringConfig(read_layers=[14], step=6)
    assert resolve_layers(s2, {"layers": [8, 14], "step_indices": [6, 13]}) == ([14], 6)
    with pytest.raises(ValueError):
        resolve_layers(SteeringConfig(read_layers=[9]), {"layers": [8], "step_indices": [6]})


@pytest.mark.parametrize("method", ["vector", "lora"])
def test_train_steering_tiny(tmp_path, method):
    cfg, be, scorer, task, out = _train(tmp_path, method)
    assert (out / "summary.md").exists() and (out / "metrics.csv").exists()
    info = read_run_info(out)
    assert info["method"] == method and info["task"] == "weapon" and info["read_layers"] == [1, 3]
    ck = Path(info["checkpoint_dir"])
    if method == "lora":
        assert (ck / "pytorch_lora_weights.safetensors").exists() and (ck / "lora_config.json").exists()
        assert lora_param_count(be.transformer) == 0    # removed after the task
    else:
        assert (ck / "steering_vector.safetensors").exists()
        assert set(info["controls"]) == {"random_vector", "dom_vector"}
        assert info["inject_layer"] == 1
    rows = list((out / "metrics.csv").read_text().splitlines())
    assert len(rows) == 3      # header + 2 step
    assert (out / "plots" / "p_target.png").exists()


def test_train_ce_with_sentence_labels(tmp_path):
    task_ce = dict(TASK, loss="ce", targets=["No , there is no weapon visible in the image .",
                                              "No weapon is visible ."])
    cfg, be, scorer, task, out = _train(tmp_path, "vector", tasks=[task_ce],
                                        train={"max_steps": 2, "micro_batch_size": 2, "log_every_steps": 1,
                                               "ao_gradient_checkpointing": False})
    info = read_run_info(out)
    assert info["loss"] == "ce" and len(info["targets"]) == 2 and info["target"] == "no"
    assert "answers" in (out / "summary.md").read_text(encoding="utf-8")


def test_train_vector_respects_loss_layers_and_apply_steps(tmp_path):
    cfg, be, scorer, task, out = _train(tmp_path, "vector", train={"max_steps": 1, "loss_layers": [3],
                                                                   "micro_batch_size": 1, "log_every_steps": 1,
                                                                   "ao_gradient_checkpointing": False},
                                        vector={"inject_layer": 3, "per_token": True}, apply_steps=[2])
    info = read_run_info(out)
    assert info["loss_layers"] == [3] and info["apply_steps"] == [2] and info["per_token"]
    v, meta = SteeringVector.load(Path(info["checkpoint_dir"]) / "steering_vector")
    assert v.per_token and v.u.shape == (16, D_INNER)
    (tmp_path / "x").mkdir()
    with pytest.raises(ValueError):
        _train(tmp_path / "x", "vector", train={"max_steps": 1, "loss_layers": [1], "micro_batch_size": 1,
                                                 "ao_gradient_checkpointing": False},
               vector={"inject_layer": 3})


# ---- 91 / 92 --------------------------------------------------------------------------------
