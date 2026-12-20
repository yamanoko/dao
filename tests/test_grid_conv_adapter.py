"""Conv adapter (full-grid compression + FiLM conditioning), embed_replace injection, and the lr schedule."""
from __future__ import annotations

import json

import pytest
import torch

from conftest import FakeTokenizer
from diffusion_ao.model.adapter import (
    ADAPTERS,
    DEFAULT_GRID_SIZE,
    AdapterSpec,
    GridConvAdapter,
    adapter_param_count,
    build_adapter,
)
from diffusion_ao.model.budget import plan_capacity
from diffusion_ao.model.oracle import DiffusionOracle, PromptStyle
from diffusion_ao.train.trainer import cosine_warmup_lambda, lora_schedule_lambda

D_ACT, D_MODEL = 24, 32
SPEC = AdapterSpec(type="conv", hidden=16, cond_dim=8, groups=4, stages=2)
N = DEFAULT_GRID_SIZE * DEFAULT_GRID_SIZE  # 1024


def _cond(b: int = 2, layer: int = 14, sigma: float = 0.7) -> dict:
    return {
        "layer": torch.full((b,), layer, dtype=torch.long),
        "sigma": torch.full((b,), sigma, dtype=torch.float32),
    }


def _acts(b: int = 2, n: int = N, d: int = D_ACT) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.randn(b, n, d), torch.ones(b, n, dtype=torch.bool)


# ---- module alone --------------------------------------------------------------


def test_conv_is_registered_and_grid_input():
    assert ADAPTERS["conv"] is GridConvAdapter
    assert GridConvAdapter.grid_input and not GridConvAdapter.supports_budget


def test_param_count_matches_actual_module():
    module = build_adapter(SPEC, D_ACT, D_MODEL)
    actual = sum(p.numel() for p in module.parameters())
    assert adapter_param_count(SPEC, D_ACT, D_MODEL) == actual


def test_forward_shape_and_output_tokens():
    module = build_adapter(SPEC, D_ACT, D_MODEL)
    acts, mask = _acts()
    v = module(acts, mask, cond=_cond())
    assert v.shape == (2, 64, D_MODEL)          # 32x32 -> 8x8 = 64 tokens
    assert module.output_tokens(N) == 64
    assert not torch.all(v[0, 0] == 0)


def test_output_tokens_rejects_bad_grid():
    module = build_adapter(SPEC, D_ACT, D_MODEL)
    with pytest.raises(ValueError, match="not a square grid"):
        module.output_tokens(1000)
    with pytest.raises(ValueError, match="not divisible"):
        module.output_tokens(4)  # side 2 vanishes after 2 stride-2 stages


def test_film_conditioning_changes_output():
    """Output changes with (layer, sigma) and is deterministic for identical conditions.

    The FiLM gamma/beta Linear is zero-initialized, so **at init the output is condition-independent** (plain GN).
    This is intended, so check it first, then make the weights nonzero and check condition dependence.
    """
    module = build_adapter(SPEC, D_ACT, D_MODEL)
    module.eval()
    acts, mask = _acts()
    base = module(acts, mask, cond=_cond())
    assert torch.equal(base, module(acts, mask, cond=_cond()))
    # zero init: output does not change with the condition initially
    assert torch.allclose(base, module(acts, mask, cond=_cond(layer=8)))
    # with nonzero FiLM weights (i.e. after training) it becomes condition-dependent
    torch.manual_seed(0)
    for name, p in module.named_parameters():
        if ".film." in name:
            torch.nn.init.normal_(p, std=0.5)
    cond_base = module(acts, mask, cond=_cond())
    assert not torch.allclose(cond_base, module(acts, mask, cond=_cond(layer=8)))
    assert not torch.allclose(cond_base, module(acts, mask, cond=_cond(sigma=0.1)))


def test_forward_rejects_missing_cond_padding_and_bad_n():
    module = build_adapter(SPEC, D_ACT, D_MODEL)
    acts, mask = _acts()
    with pytest.raises(ValueError, match="cond"):
        module(acts, mask)
    bad_mask = mask.clone()
    bad_mask[0, -1] = False
    with pytest.raises(ValueError, match="cannot handle padding"):
        module(acts, bad_mask, cond=_cond())
    small, small_mask = _acts(n=64)
    with pytest.raises(ValueError, match="does not match grid"):
        module(small, small_mask, cond=_cond())
    with pytest.raises(ValueError, match="outside the embedding range"):
        module(acts, mask, cond=_cond(layer=999))


def test_validate_rejects_bad_spec():
    for bad in (
        AdapterSpec(type="conv", hidden=None),                            # width required
        AdapterSpec(type="conv", hidden=16, input_norm=True),             # has built-in RMSNorm
        AdapterSpec(type="conv", hidden=16, groups=5),                    # not divisible
        AdapterSpec(type="conv", hidden=16, cond_dim=7),                  # odd
        AdapterSpec(type="conv", hidden=16, stages=0),                    # stage count
    ):
        with pytest.raises(ValueError):
            adapter_param_count(bad, D_ACT, D_MODEL)


def test_param_budget_rejects_conv():
    budget = {"match": "attn", "hidden": 16, "num_heads": 4, "lora_r": 4}
    with pytest.raises(ValueError, match="does not support param_budget matching"):
        plan_capacity(budget, SPEC, D_ACT, D_MODEL, per_r=100, lora_r=4)
    with pytest.raises(ValueError, match="cannot be a budget reference"):
        plan_capacity({"match": "conv", "hidden": 16, "lora_r": 4},
                      AdapterSpec(type="mlp"), D_ACT, D_MODEL, per_r=100, lora_r=4)


# ---- oracle integration (tiny Llama + embed_replace) ----------------------------


def _tiny_conv_oracle(injection_mode: str = "embed_replace"):
    from transformers import LlamaConfig, LlamaForCausalLM

    config = LlamaConfig(
        vocab_size=2000, hidden_size=64, intermediate_size=128,
        num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=4,
        max_position_embeddings=512,
    )
    decoder = LlamaForCausalLM(config)
    spec = AdapterSpec(type="conv", hidden=8, cond_dim=8, groups=4, stages=2)
    adapter = GridConvAdapter(d_act=8, d_model=64, spec=spec)
    return DiffusionOracle(decoder, FakeTokenizer(), adapter,
                           injection_layer=1, injection_mode=injection_mode,
                           prompt_style=PromptStyle())


def _grid_examples():
    exs = []
    for i, (question, answer) in enumerate(
        [("what color is the hair", "black"), ("how many people", "two")]
    ):
        exs.append({
            "acts": torch.randn(N, 8),
            "stream": "img", "k_img": N, "k_txt": 0,
            "layer": 14, "step": 6, "sigma": 0.7,
            "question": question, "answer": answer,
            "task": "t2", "qa_id": f"q{i}", "prompt_id": f"p{i}",
        })
    return exs


def test_collator_uses_output_tokens_for_placeholders():
    oracle = _tiny_conv_oracle()
    batch = oracle.make_collator(for_training=True)(_grid_examples())
    # 64 placeholders for 1024 input tokens
    assert (batch["ph_positions"] >= 0).sum(dim=1).tolist() == [64, 64]
    assert batch["acts"].shape[1] == N
    assert batch["layer_idx"].tolist() == [14, 14]
    assert batch["sigma"].dtype == torch.float32


def test_embed_replace_forward_backward_and_grads():
    oracle = _tiny_conv_oracle()
    assert oracle.injector is None  # no hook registered
    batch = oracle.make_collator(for_training=True)(_grid_examples())
    out = oracle(batch)
    assert torch.isfinite(out.loss)
    out.loss.backward()
    g = oracle.adapter.stem.weight.grad
    assert g is not None and torch.isfinite(g).all() and g.abs().sum() > 0


def test_embed_replace_injection_changes_logits():
    oracle = _tiny_conv_oracle()
    oracle.eval()
    batch = oracle.make_collator(for_training=True)(_grid_examples())
    with torch.no_grad():
        out_inj = oracle(batch, inject=True)
        out_noinj = oracle(batch, inject=False)
    assert not torch.allclose(out_inj.logits, out_noinj.logits)


def test_embed_replace_generate():
    oracle = _tiny_conv_oracle()
    oracle.eval()
    batch = oracle.make_collator(for_training=False)(_grid_examples())
    texts = oracle.generate(batch, max_new_tokens=4)
    assert len(texts) == 2
    texts_noinj = oracle.generate(batch, max_new_tokens=4, inject=False)
    assert len(texts_noinj) == 2


def test_conv_with_hook_injection_also_works():
    """conv x add_norm_matched (a combination of orthogonal knobs) also works."""
    oracle = _tiny_conv_oracle(injection_mode="add_norm_matched")
    assert oracle.injector is not None
    batch = oracle.make_collator(for_training=True)(_grid_examples())
    out = oracle(batch)
    assert torch.isfinite(out.loss)


def test_unknown_injection_mode_raises():
    with pytest.raises(ValueError, match="injection mode"):
        _tiny_conv_oracle(injection_mode="bogus")


def test_checkpoint_roundtrip_preserves_conv_and_mode(tmp_path):
    oracle = _tiny_conv_oracle()
    oracle.save_checkpoint(tmp_path / "ckpt")
    with open(tmp_path / "ckpt" / "oracle_config.json", encoding="utf-8") as f:
        config = json.load(f)
    assert config["injection_mode"] == "embed_replace"
    assert config["adapter"]["type"] == "conv"
    assert config["adapter"]["cond_dim"] == 8 and config["adapter"]["stages"] == 2
    state = torch.load(tmp_path / "ckpt" / "adapter.pt")
    oracle2 = _tiny_conv_oracle()
    oracle2.adapter.load_state_dict(state)  # weights load when the architecture matches


# ---- lr schedule -----------------------------------------------------------------


def test_cosine_lambda_matches_transformers():
    """The custom cosine+warmup numerically matches the transformers scheduler (backward compatibility)."""
    from transformers import get_cosine_schedule_with_warmup

    total, warmup = 100, 10
    opt = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(1))], lr=1.0)
    ref = get_cosine_schedule_with_warmup(opt, warmup, total)
    fn = cosine_warmup_lambda(warmup, total)
    for step in range(total + 1):
        assert fn(step) == pytest.approx(ref.lr_lambdas[0](step), abs=1e-12)


def test_lora_lambda_freezes_then_ramps():
    total, warmup_ratio, freeze = 100, 0.1, 20
    fn = lora_schedule_lambda(total, warmup_ratio, freeze)
    assert all(fn(s) == 0.0 for s in range(freeze))
    # right after unfreezing it ramps up from 0 with its own warmup (no jump)
    assert fn(freeze) == 0.0
    assert 0.0 < fn(freeze + 1) < 1.0
    # with freeze=0 it equals the adapter side
    same = lora_schedule_lambda(total, warmup_ratio, 0)
    base = cosine_warmup_lambda(int(total * warmup_ratio), total)
    for step in (0, 5, 50, 100):
        assert same(step) == base(step)


# ---- config -------------------------------------------------------------------


def test_shipped_conv_configs_load():
    from pathlib import Path

    from diffusion_ao.config import load_config

    repo = Path(__file__).resolve().parents[1]
    for name in ("configs/reading.yaml", "configs/smoke.yaml"):
        cfg = load_config(repo / name)
        t = cfg.training
        assert t.adapter.type == "conv" and t.adapter.hidden == 768
        assert t.injection.mode == "embed_replace"
        assert not t.token_sampling.enabled
        assert t.selector.stream_mode == "img"
        assert not t.adapter.param_budget.is_active()
        assert t.adapter_lr is not None and t.adapter_warmup_steps > 0
        assert cfg.capture.store_tokens is None  # store all tokens


# ---- receptive-field control (stage_kernels / norm) -----------------------------------

from diffusion_ao.model.adapter import conv_receptive_field, resolve_stage_kernels  # noqa: E402

R0 = AdapterSpec(type="conv", hidden=16, cond_dim=8, groups=4, stages=2,
                 stage_kernels=[[2, 1], [2, 1]], norm="token")


def test_receptive_field_values():
    assert conv_receptive_field([(3, 3), (3, 3)]) == (19, 4)   # default
    assert conv_receptive_field([(2, 1), (2, 1)]) == (4, 4)    # R0: own region only
    assert conv_receptive_field([(3, 1), (3, 1)]) == (7, 4)
    assert conv_receptive_field([(2, 3), (2, 1)]) == (8, 4)
    assert conv_receptive_field([(3, 3), (3, 1)]) == (11, 4)
    assert resolve_stage_kernels(SPEC) == [(3, 3), (3, 3)]
    module = build_adapter(R0, D_ACT, D_MODEL)
    assert module.receptive_field() == 4
    assert "receptive_field=4x4" in module.describe_locality() and "neighbor_overlap=0%" in module.describe_locality()
    assert build_adapter(SPEC, D_ACT, D_MODEL).receptive_field() == 19


@pytest.mark.parametrize("norm", ["token", "group"])
def test_r0_param_count_matches_actual_module(norm):
    spec = AdapterSpec(**{**R0.as_dict(), "norm": norm})
    module = build_adapter(spec, D_ACT, D_MODEL)
    actual = sum(p.numel() for p in module.parameters())
    assert adapter_param_count(spec, D_ACT, D_MODEL) == actual
    # convolutions are 2x2 / 1x1
    assert module.blocks[0].conv1.weight.shape == (16, 16, 2, 2)
    assert module.blocks[0].conv2.weight.shape == (16, 16, 1, 1)
    assert module(*_acts(), cond=_cond()).shape == (2, 64, D_MODEL)


def test_default_kernels_keep_legacy_layout():
    """Unset stage_kernels means the default 3x3 x2 (same state_dict shape as legacy checkpoints)."""
    module = build_adapter(SPEC, D_ACT, D_MODEL)
    assert module.blocks[0].conv1.weight.shape == (16, 16, 3, 3)
    assert module.blocks[1].conv2.weight.shape == (16, 16, 3, 3)
    assert module.norm_out.gn is not None
    assert AdapterSpec.from_dict({"type": "conv", "hidden": 16}).stage_kernels is None


def test_r0_token_norm_output_tokens_are_independent():
    """With R0 + token norm, changing a 4x4 input block leaves all but the corresponding output token unchanged."""
    module = build_adapter(R0, D_ACT, D_MODEL)
    module.eval()
    torch.manual_seed(0)
    for name, p in module.named_parameters():
        if ".film." in name:
            torch.nn.init.normal_(p, std=0.5)  # check with FiLM active too
    acts, mask = _acts()
    base = module(acts, mask, cond=_cond())
    g = DEFAULT_GRID_SIZE
    # output token (row 2, col 5) = input block rows 8..11, cols 20..23
    pert = acts.clone().reshape(2, g, g, D_ACT)
    pert[:, 8:12, 20:24, :] += 10.0
    out = module(pert.reshape(2, N, D_ACT), mask, cond=_cond())
    idx = 2 * 8 + 5
    changed = ~torch.isclose(out, base, atol=1e-5).all(dim=-1)
    assert changed[:, idx].all()
    assert changed.sum().item() == 2  # only one token per example


def test_group_norm_couples_tokens_weakly():
    """GroupNorm uses statistics across positions, so other tokens change even with R0 kernels."""
    spec = AdapterSpec(**{**R0.as_dict(), "norm": "group"})
    module = build_adapter(spec, D_ACT, D_MODEL)
    module.eval()
    acts, mask = _acts()
    base = module(acts, mask, cond=_cond())
    pert = acts.clone().reshape(2, DEFAULT_GRID_SIZE, DEFAULT_GRID_SIZE, D_ACT)
    pert[:, 8:12, 20:24, :] += 10.0
    out = module(pert.reshape(2, N, D_ACT), mask, cond=_cond())
    changed = ~torch.isclose(out, base, atol=1e-5).all(dim=-1)
    assert changed.sum().item() > 2


def test_stage_kernels_and_norm_validation():
    for bad in (
        {"stage_kernels": [[2, 1]]},                 # mismatched stage count
        {"stage_kernels": [[4, 1], [2, 1]]},         # disallowed stride-2 kernel
        {"stage_kernels": [[2, 2], [2, 1]]},         # disallowed stride-1 kernel
        {"stage_kernels": [[2], [2, 1]]},            # not 2 elements
        {"norm": "batch"},                           # unknown norm
    ):
        with pytest.raises(ValueError):
            adapter_param_count(AdapterSpec(**{**R0.as_dict(), **bad}), D_ACT, D_MODEL)
    # token norm imposes no groups divisibility constraint
    adapter_param_count(AdapterSpec(**{**R0.as_dict(), "groups": 5}), D_ACT, D_MODEL)
    with pytest.raises(ValueError, match="not divisible"):
        adapter_param_count(AdapterSpec(**{**R0.as_dict(), "groups": 5, "norm": "group"}),
                            D_ACT, D_MODEL)


def test_budget_resolve_passes_kernels_and_norm():
    from diffusion_ao.model.budget import resolve_for_type

    rep = resolve_for_type("conv", R0.as_dict(), {}, D_ACT, D_MODEL, per_r=100,
                           lora_r=4, lora_alpha=8)
    assert rep.spec.stage_kernels == [[2, 1], [2, 1]] and rep.spec.norm == "token"
    assert rep.module_params == adapter_param_count(R0, D_ACT, D_MODEL)
