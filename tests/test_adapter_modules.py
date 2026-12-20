"""Per-type adapter behavior and budget resolution of total module + LoRA parameter count."""
from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from diffusion_ao.config import AdapterConfig, load_config
from diffusion_ao.model.adapter import (
    ADAPTERS,
    AdapterSpec,
    adapter_param_count,
    build_adapter,
)
from diffusion_ao.model.budget import (
    lora_params_per_r,
    plan_capacity,
    solve_hidden,
    solve_lora_r,
)

D_ACT, D_MODEL = 24, 32

# minimal config per type (linear has no inner width, so hidden=None)
SPECS = [
    AdapterSpec(type="linear"),
    AdapterSpec(type="lowrank", hidden=16),
    AdapterSpec(type="mlp", hidden=16),
    AdapterSpec(type="attn", hidden=16, num_heads=4),
    AdapterSpec(type="transformer", hidden=16, num_heads=4, ffn_mult=2),
]


def _spec_ids(specs):
    return [s.type for s in specs]


@pytest.mark.parametrize("spec", SPECS, ids=_spec_ids(SPECS))
def test_all_types_are_registered(spec):
    assert spec.type in ADAPTERS


@pytest.mark.parametrize("spec", SPECS, ids=_spec_ids(SPECS))
@pytest.mark.parametrize("input_norm", [False, True])
def test_param_count_matches_actual_module(spec, input_norm):
    """The analytic formula (used for budget resolution) matches the actual parameter count.

    A mismatch would break parameter parity across types, so this catches implementation changes.
    """
    spec = AdapterSpec(**{**spec.as_dict(), "input_norm": input_norm})
    module = build_adapter(spec, D_ACT, D_MODEL)
    actual = sum(p.numel() for p in module.parameters())
    assert adapter_param_count(spec, D_ACT, D_MODEL) == actual


@pytest.mark.parametrize("spec", SPECS, ids=_spec_ids(SPECS))
def test_forward_shape_and_mask(spec):
    module = build_adapter(spec, D_ACT, D_MODEL)
    acts = torch.randn(2, 10, D_ACT)
    mask = torch.ones(2, 10, dtype=torch.bool)
    mask[0, -4:] = False
    v = module(acts, mask)
    assert v.shape == (2, 10, D_MODEL)
    assert torch.all(v[0, -4:] == 0)       # padded positions are 0
    assert not torch.all(v[0, 0] == 0)


@pytest.mark.parametrize("spec", SPECS, ids=_spec_ids(SPECS))
def test_variable_k(spec):
    """forward works for varying K (token count; token_sampling varies it in 8-64)."""
    module = build_adapter(spec, D_ACT, D_MODEL)
    for k in (1, 8, 64):
        mask = torch.ones(1, k, dtype=torch.bool)
        assert module(torch.randn(1, k, D_ACT), mask).shape == (1, k, D_MODEL)


@pytest.mark.parametrize("spec", SPECS, ids=_spec_ids(SPECS))
def test_padding_does_not_affect_valid_tokens(spec):
    """Outputs for valid tokens do not depend on whether or how they are padded.

    Forgetting key_padding_mask in attention types makes outputs depend on the lengths of
    other examples in the batch (not reproducible when train and eval batches differ).
    """
    torch.manual_seed(0)
    module = build_adapter(spec, D_ACT, D_MODEL).eval()
    acts = torch.randn(1, 6, D_ACT)
    mask = torch.ones(1, 6, dtype=torch.bool)
    with torch.no_grad():
        base = module(acts, mask)

    padded = torch.cat([acts, torch.randn(1, 5, D_ACT) * 10], dim=1)
    pad_mask = torch.cat([mask, torch.zeros(1, 5, dtype=torch.bool)], dim=1)
    with torch.no_grad():
        out = module(padded, pad_mask)
    assert torch.allclose(base, out[:, :6], atol=1e-5)


@pytest.mark.parametrize("spec", SPECS, ids=_spec_ids(SPECS))
def test_gradients_flow_to_every_parameter(spec):
    module = build_adapter(spec, D_ACT, D_MODEL)
    mask = torch.ones(2, 6, dtype=torch.bool)
    module(torch.randn(2, 6, D_ACT), mask).pow(2).sum().backward()
    for name, p in module.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name


def test_all_padded_row_is_finite():
    """Rows that are all padding produce no NaN (attention mask fallback)."""
    module = build_adapter(AdapterSpec(type="attn", hidden=16, num_heads=4), D_ACT, D_MODEL)
    mask = torch.ones(2, 5, dtype=torch.bool)
    mask[1] = False
    out = module(torch.randn(2, 5, D_ACT), mask)
    assert torch.isfinite(out).all()
    out.pow(2).sum().backward()
    for name, p in module.named_parameters():
        assert torch.isfinite(p.grad).all(), name


def test_attention_mixes_tokens_but_pointwise_types_do_not():
    """With attn, changes in other tokens affect a token's output (point-wise types do not)."""
    torch.manual_seed(0)
    acts = torch.randn(1, 6, D_ACT)
    other = acts.clone()
    other[0, 3:] = torch.randn(3, D_ACT)
    mask = torch.ones(1, 6, dtype=torch.bool)
    for spec, mixes in [
        (AdapterSpec(type="linear"), False),
        (AdapterSpec(type="mlp", hidden=16), False),
        (AdapterSpec(type="attn", hidden=16, num_heads=4), True),
    ]:
        module = build_adapter(spec, D_ACT, D_MODEL).eval()
        with torch.no_grad():
            a = module(acts, mask)[0, 0]
            b = module(other, mask)[0, 0]
        unchanged = bool(torch.allclose(a, b, atol=1e-6))
        assert unchanged == (not mixes), spec.type


def test_permutation_equivariance_of_attention():
    """With no position embedding, permuting tokens permutes the outputs the same way."""
    torch.manual_seed(0)
    module = build_adapter(
        AdapterSpec(type="attn", hidden=16, num_heads=4), D_ACT, D_MODEL
    ).eval()
    acts = torch.randn(1, 6, D_ACT)
    mask = torch.ones(1, 6, dtype=torch.bool)
    perm = torch.tensor([3, 1, 5, 0, 4, 2])
    with torch.no_grad():
        a = module(acts, mask)[:, perm]
        b = module(acts[:, perm], mask)
    assert torch.allclose(a, b, atol=1e-5)


def test_invalid_specs_raise():
    with pytest.raises(ValueError, match="unknown adapter type"):
        build_adapter(AdapterSpec(type="mystery", hidden=8), D_ACT, D_MODEL)
    with pytest.raises(ValueError, match="needs a hidden width"):
        build_adapter(AdapterSpec(type="mlp"), D_ACT, D_MODEL)
    with pytest.raises(ValueError, match="has no hidden width"):
        build_adapter(AdapterSpec(type="linear", hidden=8), D_ACT, D_MODEL)
    with pytest.raises(ValueError, match="not divisible"):
        build_adapter(AdapterSpec(type="attn", hidden=10, num_heads=4), D_ACT, D_MODEL)


# ---- parameter budget ---------------------------------------------------------


class _FakeDecoder(nn.Module):
    """Dummy with all-linear target layers and an output embedding that is not targeted."""

    def __init__(self) -> None:
        super().__init__()
        self.q = nn.Linear(8, 8)
        self.mlp = nn.Linear(8, 16)
        self.lm_head = nn.Linear(8, 100, bias=False)

    def get_output_embeddings(self):
        return self.lm_head


def test_lora_params_per_r_excludes_output_embeddings():
    # (8+8) + (8+16) = 40; lm_head (8+100) is excluded
    assert lora_params_per_r(_FakeDecoder()) == 40


def test_solve_hidden_hits_target_for_every_width_type():
    """Every type with a width hits the same module target with residual below 0.1%."""
    d_act, d_model, target = 1536, 4096, 27_282_096  # equivalent to attn h=2000
    for spec in SPECS:
        if spec.hidden is None:
            continue
        solved = spec.with_hidden(solve_hidden(spec, d_act, d_model, target))
        got = adapter_param_count(solved, d_act, d_model)
        assert abs(got - target) / target < 1e-3, (spec.type, solved.hidden, got)
        # attn widths must be multiples of num_heads
        if spec.type in ("attn", "transformer"):
            assert solved.hidden % spec.num_heads == 0


def test_solve_hidden_rejects_too_small_budget():
    with pytest.raises(ValueError, match="too small"):
        solve_hidden(AdapterSpec(type="mlp", hidden=1), 1536, 4096, 100)


def test_solve_lora_r_keeps_alpha_ratio():
    r, alpha = solve_lora_r(
        target_total=100_000, module_params=20_000, per_r=1_000,
        lora_r=64, lora_alpha=128,
    )
    assert r == 80 and alpha == 160  # keep alpha/r = 2


def test_plan_selects_knob_by_hidden():
    per_r = 1_000
    budget = {"match": "attn", "hidden": 16, "num_heads": 4, "lora_r": 8}
    # hidden unset -> solve for width
    plan = plan_capacity(budget, AdapterSpec(type="mlp"), D_ACT, D_MODEL, per_r, 8)
    assert plan.solve == "hidden"
    # hidden set -> solve for LoRA r
    plan = plan_capacity(budget, AdapterSpec(type="mlp", hidden=8), D_ACT, D_MODEL, per_r, 8)
    assert plan.solve == "lora_r"
    # linear has no width -> solve for LoRA r
    plan = plan_capacity(budget, AdapterSpec(type="linear"), D_ACT, D_MODEL, per_r, 8)
    assert plan.solve == "lora_r"
    # target = reference module + per_r x lora_r
    ref = adapter_param_count(AdapterSpec(type="attn", hidden=16, num_heads=4), D_ACT, D_MODEL)
    assert plan.target_total == ref + per_r * 8


def test_plan_is_inactive_without_budget():
    assert plan_capacity(None, AdapterSpec(), D_ACT, D_MODEL, 1_000, 8) is None
    assert plan_capacity({}, AdapterSpec(), D_ACT, D_MODEL, 1_000, 8) is None


def test_plan_rejects_ambiguous_or_incomplete_budget():
    spec = AdapterSpec(type="mlp")
    with pytest.raises(ValueError, match="exactly one of"):
        plan_capacity({"total": 10, "match": "linear"}, spec, D_ACT, D_MODEL, 1_000, 8)
    with pytest.raises(ValueError, match="invalid reference configuration"):
        # a reference type with a width needs hidden
        plan_capacity({"match": "mlp"}, spec, D_ACT, D_MODEL, 1_000, 8)
    with pytest.raises(ValueError, match="invalid reference configuration"):
        # linear has no width
        plan_capacity({"match": "linear", "hidden": 8}, spec, D_ACT, D_MODEL, 1_000, 8)


def _llama_8b_per_r() -> int:
    """Parameters added per rank by all-linear LoRA on Llama-3.1-8B.

    Counted on the meta device, so no weight download or memory allocation happens.
    """
    from transformers import LlamaConfig, LlamaForCausalLM

    cfg = LlamaConfig(
        vocab_size=128256, hidden_size=4096, intermediate_size=14336,
        num_hidden_layers=32, num_attention_heads=32, num_key_value_heads=8,
        max_position_embeddings=8192,
    )
    with torch.device("meta"):
        return lora_params_per_r(LlamaForCausalLM(cfg))


def test_llama_8b_lora_params_per_r():
    assert _llama_8b_per_r() == 2_621_440  # 167.77M at r=64


def test_llama_8b_budget_table():
    """With the shipped reference (attn h=2000 + LoRA r=64), all types stay within 0.1% residual."""
    d_act, d_model = 1536, 4096
    per_r = _llama_8b_per_r()
    budget = {"match": "attn", "hidden": 2000, "num_heads": 8, "lora_r": 64}
    target = adapter_param_count(
        AdapterSpec(type="attn", hidden=2000), d_act, d_model
    ) + per_r * 64
    assert target == 195_054_256

    for spec in SPECS:
        plan = plan_capacity(budget, spec.with_hidden(None) if spec.hidden else spec,
                             d_act, d_model, per_r, 64)
        if plan.solve == "hidden":
            solved = spec.with_hidden(solve_hidden(spec, d_act, d_model, target - per_r * 64))
            total = adapter_param_count(solved, d_act, d_model) + per_r * 64
        else:
            module = adapter_param_count(spec, d_act, d_model)
            r, _ = solve_lora_r(target, module, per_r, 64, 128)
            total = module + per_r * r
        assert abs(total - target) / target < 1e-3, (spec.type, total)


# ---- resolution via DiffusionOracle.build ---------------------------------------


def _patch_tiny_decoder(monkeypatch):
    """Replace the decoder / tokenizer loaded by `build` with tiny ones (no download)."""
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        LlamaConfig,
        LlamaForCausalLM,
    )

    from conftest import FakeTokenizer

    llama_cfg = LlamaConfig(
        vocab_size=64, hidden_size=32, intermediate_size=64,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=4,
    )
    monkeypatch.setattr(AutoModelForCausalLM, "from_pretrained",
                        classmethod(lambda cls, *a, **kw: LlamaForCausalLM(llama_cfg)))
    monkeypatch.setattr(AutoTokenizer, "from_pretrained",
                        classmethod(lambda cls, *a, **kw: FakeTokenizer()))
    # per rank: 2 layers x (q,k,v,o,gate,up,down) = 1088
    return 1088


def _build_tiny(adapter_config, lora_r=4, **kw):
    from diffusion_ao.model.oracle import DiffusionOracle

    return DiffusionOracle.build(
        "tiny", lora={"r": lora_r, "alpha": 2 * lora_r, "dropout": 0.0},
        adapter_config=adapter_config, d_act=8, torch_dtype=torch.float32,
        gradient_checkpointing=False, **kw,
    )


BUDGET = {"match": "attn", "hidden": 16, "num_heads": 4, "lora_r": 4}


def test_build_solves_hidden_from_budget(monkeypatch):
    per_r = _patch_tiny_decoder(monkeypatch)
    oracle = _build_tiny({"type": "mlp", "num_heads": 4, "param_budget": BUDGET})
    cap = oracle.capacity
    assert cap.solve == "hidden"
    assert cap.spec.hidden is not None and oracle.adapter.fc1.out_features == cap.spec.hidden
    assert cap.lora_params == per_r * 4      # analytic formula matches PEFT's actual count
    assert cap.lora_r == 4                   # r unchanged
    assert abs(cap.residual_ratio) < 0.01


def test_build_solves_lora_r_for_linear(monkeypatch):
    _patch_tiny_decoder(monkeypatch)
    # linear has no width, so r matches the total (tol relaxed since r steps are coarse on tiny models)
    oracle = _build_tiny({"type": "linear", "param_budget": {**BUDGET, "tol": 0.1}})
    cap = oracle.capacity
    assert cap.solve == "lora_r"
    assert cap.lora_r != 4 and cap.lora_alpha == 2 * cap.lora_r  # keep the alpha/r ratio
    assert cap.lora_params == cap.lora_r * 1088


def test_build_without_budget_keeps_config_values(monkeypatch):
    _patch_tiny_decoder(monkeypatch)
    oracle = _build_tiny({"type": "mlp", "hidden": 7})
    assert oracle.capacity.target_total is None
    assert oracle.capacity.lora_r == 4 and oracle.adapter.spec.hidden == 7


def test_build_raises_when_budget_cannot_be_met(monkeypatch):
    _patch_tiny_decoder(monkeypatch)
    with pytest.raises(ValueError, match="Residual exceeds the tolerance"):
        # r steps (1088/6160 ≈ 18%) are too coarse for the default tol=1%, so it cannot match
        _build_tiny({"type": "linear", "param_budget": BUDGET})


def test_checkpoint_roundtrip_restores_adapter_type(monkeypatch, tmp_path):
    """Evaluation (60) restores the training-time adapter config from the checkpoint."""
    import json

    from diffusion_ao.model.oracle import DiffusionOracle

    _patch_tiny_decoder(monkeypatch)
    oracle = _build_tiny({"type": "attn", "num_heads": 4, "param_budget": BUDGET})
    oracle.save_checkpoint(tmp_path / "ckpt")
    with open(tmp_path / "ckpt" / "oracle_config.json", encoding="utf-8") as f:
        saved = json.load(f)
    assert saved["adapter"]["type"] == "attn" and saved["d_act"] == 8
    assert saved["adapter"]["hidden"] == oracle.adapter.spec.hidden

    loaded = DiffusionOracle.load_checkpoint(tmp_path / "ckpt", "tiny",
                                             torch_dtype=torch.float32)
    assert loaded.adapter.spec == oracle.adapter.spec
    for (n1, p1), (n2, p2) in zip(loaded.adapter.named_parameters(),
                                  oracle.adapter.named_parameters()):
        assert n1 == n2 and torch.allclose(p1, p2)


def test_old_checkpoint_without_adapter_section_loads_as_linear(monkeypatch, tmp_path):
    """Legacy checkpoints without `adapter` load as linear."""
    import json

    from diffusion_ao.model.oracle import DiffusionOracle

    _patch_tiny_decoder(monkeypatch)
    oracle = _build_tiny({"type": "linear"})
    oracle.save_checkpoint(tmp_path / "ckpt")
    path = tmp_path / "ckpt" / "oracle_config.json"
    saved = json.loads(path.read_text(encoding="utf-8"))
    # legacy checkpoints lack adapter (their d_act is 1536, matching the default)
    del saved["adapter"]
    path.write_text(json.dumps(saved), encoding="utf-8")

    loaded = DiffusionOracle.load_checkpoint(tmp_path / "ckpt", "tiny",
                                             torch_dtype=torch.float32)
    assert loaded.adapter.spec.type == "linear"
    assert {n for n, _ in loaded.adapter.named_parameters()} == {"proj.weight", "proj.bias"}


# ---- config -----------------------------------------------------------------


def test_adapter_config_defaults_to_current_behaviour():
    ad = AdapterConfig()
    assert ad.type == "linear" and ad.hidden is None
    assert not ad.param_budget.is_active()


def test_adapter_config_accepts_int_budget():
    ad = AdapterConfig(param_budget=195_054_256)
    assert ad.param_budget.is_active()
    assert ad.as_dict()["param_budget"]["total"] == 195_054_256