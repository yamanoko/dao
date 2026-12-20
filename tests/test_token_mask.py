"""Masked training of adapter output tokens (model/token_mask.py) and its wiring into oracle / trainer / config."""
from __future__ import annotations

import json

import pytest
import torch

from conftest import FakeTokenizer
from diffusion_ao.config import TokenMaskConfig, load_config
from diffusion_ao.model.adapter import DEFAULT_GRID_SIZE, AdapterSpec, GridConvAdapter
from diffusion_ao.model.oracle import DiffusionOracle, PromptStyle
from diffusion_ao.model.token_mask import (
    MaskSchedule, TokenMasker, mask_ratio_at, mask_schedule_at,
)
from diffusion_ao.train.trainer import validation_loss
from test_grid_conv_adapter import N, _grid_examples

MASK_CFG = {"enabled": True, "ratio_max": 0.9, "distribution": "fixed",
            "beta_start": [1.0, 4.0], "beta_end": [4.0, 1.0],
            "ramp_start_step": 2, "ramp_end_step": 10}
BETA_CFG = {**MASK_CFG, "ratio_max": 0.75, "distribution": "beta"}


def _oracle(injection_mode: str = "embed_replace", token_mask: dict | None = MASK_CFG,
            kernels=((2, 1), (2, 1)), norm: str = "token") -> DiffusionOracle:
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(0)
    config = LlamaConfig(
        vocab_size=2000, hidden_size=64, intermediate_size=128,
        num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=4,
        max_position_embeddings=512,
    )
    decoder = LlamaForCausalLM(config)
    spec = AdapterSpec(type="conv", hidden=8, cond_dim=8, groups=4, stages=2,
                       stage_kernels=[list(k) for k in kernels], norm=norm)
    adapter = GridConvAdapter(d_act=8, d_model=64, spec=spec)
    return DiffusionOracle(decoder, FakeTokenizer(), adapter,
                           injection_layer=1, injection_mode=injection_mode,
                           prompt_style=PromptStyle(), token_mask=token_mask)


class _Acc:
    """Minimal accelerator for validation_loss (single process)."""

    def gather_for_metrics(self, x):
        return x

    def unwrap_model(self, m):
        return m


# ---- schedule -------------------------------------------------------------


def test_mask_ratio_at_piecewise_linear():
    fn = lambda s: mask_ratio_at(s, ratio_max=0.9, ramp_start_step=1000, ramp_end_step=20000)
    assert fn(0) == 0.0 and fn(999) == 0.0 and fn(1000) == 0.0
    assert fn(10500) == pytest.approx(0.45)
    assert fn(20000) == 0.9 and fn(92700) == 0.9
    # if end <= start, the target is reached at start at once
    assert mask_ratio_at(5, 0.9, 5, 5) == 0.9 and mask_ratio_at(4, 0.9, 5, 5) == 0.0
    # always 0 when disabled (the config's as_dict can be splatted directly)
    assert mask_ratio_at(100, **TokenMaskConfig().as_dict()) == 0.0
    assert mask_ratio_at(100, **TokenMaskConfig(enabled=True, ratio_max=0.5,
                                                distribution="fixed").as_dict()) == 0.5


def test_mask_schedule_beta_moves_toward_large_ratios():
    cfg = TokenMaskConfig(enabled=True, ratio_max=0.75, distribution="beta",
                          beta_start=[1.0, 4.0], beta_end=[4.0, 1.0],
                          ramp_start_step=1000, ramp_end_step=20000).as_dict()
    before = mask_schedule_at(999, **cfg)
    assert not before.active and before.ratio == 0.0
    start = mask_schedule_at(1000, **cfg)
    assert (start.alpha, start.beta) == (1.0, 4.0) and start.ratio == pytest.approx(0.15)
    mid = mask_schedule_at(10500, **cfg)
    assert (mid.alpha, mid.beta) == (2.5, 2.5) and mid.ratio == pytest.approx(0.375)
    end = mask_schedule_at(20000, **cfg)
    assert (end.alpha, end.beta) == (4.0, 1.0) and end.ratio == pytest.approx(0.6)
    assert mask_schedule_at(92700, **cfg) == end  # fixed afterwards
    assert end.ratio_max == 0.75 and "Beta(4.00,1.00)" in end.describe()
    # the expected value increases monotonically
    ratios = [mask_schedule_at(s, **cfg).ratio for s in range(1000, 20001, 1000)]
    assert all(a < b for a, b in zip(ratios, ratios[1:]))
    # fixed mode is piecewise linear
    fixed = mask_schedule_at(10500, **{**cfg, "distribution": "fixed"})
    assert fixed.alpha is None and fixed.ratio == pytest.approx(0.375)
    # always inactive when disabled
    assert not mask_schedule_at(50000, **TokenMaskConfig().as_dict()).active


def test_beta_sampling_is_bounded_and_shifts_with_schedule():
    torch.manual_seed(0)
    masker = TokenMasker(d_model=8)
    masker.train()
    valid = torch.ones(2000, 64, dtype=torch.bool)
    for sched, lo, hi in (
        (mask_schedule_at(1000, **{**BETA_CFG, "ramp_start_step": 1000, "ramp_end_step": 2000}),
         0.10, 0.20),   # Beta(1,4): E[p]=0.15
        (mask_schedule_at(5000, **{**BETA_CFG, "ramp_start_step": 1000, "ramp_end_step": 2000}),
         0.55, 0.65),   # Beta(4,1): E[p]=0.60
    ):
        masker.schedule = sched
        p = masker.sample_ratios(2000, valid.device)
        assert p.shape == (2000,) and float(p.min()) >= 0.0 and float(p.max()) <= 0.75
        assert lo < float(p.mean()) < hi
        assert float(p.std()) > 0.05  # varies per example
        mask = masker.sample_mask(valid, p)
        counts = mask.sum(dim=1)
        assert torch.equal(counts, torch.round(p * 64).long())
        assert int(counts.max()) <= 48  # 0.75*64
    # fixed mode uses the same count for every example
    masker.schedule = MaskSchedule(ratio=0.5, ratio_max=0.5)
    assert torch.equal(masker.sample_ratios(3, valid.device), torch.full((3,), 0.5))


def test_token_mask_config_validation():
    with pytest.raises(ValueError):
        TokenMaskConfig(ratio_max=1.5)
    with pytest.raises(ValueError):
        TokenMaskConfig(enabled=True, ratio_max=1.0)
    with pytest.raises(ValueError):
        TokenMaskConfig(ramp_start_step=-1)
    with pytest.raises(ValueError):
        TokenMaskConfig(distribution="uniform")
    with pytest.raises(ValueError):
        TokenMaskConfig(beta_start=[0.0, 1.0])
    with pytest.raises(ValueError):
        TokenMaskConfig(beta_end=[1.0])
    TokenMaskConfig(enabled=False, ratio_max=1.0)  # 1.0 is allowed when disabled (not validated)
    assert TokenMaskConfig().distribution == "beta" and TokenMaskConfig().ratio_max == 0.75


# ---- TokenMasker alone ----------------------------------------------------------


def test_sample_mask_exact_count_and_never_padding():
    masker = TokenMasker(d_model=16)
    valid = torch.ones(3, 64, dtype=torch.bool)
    valid[1, 40:] = False  # 40 valid
    valid[2, 10:] = False  # 10 valid
    for ratio, expect in ((0.9, [58, 36, 9]), (0.5, [32, 20, 5]), (0.0, [0, 0, 0])):
        mask = masker.sample_mask(valid, ratio)
        assert mask.sum(dim=1).tolist() == expect
        assert not bool((mask & ~valid).any())


def test_forward_replaces_masked_rows_and_is_identity_otherwise():
    masker = TokenMasker(d_model=16)
    masker.train()
    v = torch.randn(2, 64, 16)
    valid = torch.ones(2, 64, dtype=torch.bool)
    masker.ratio = 0.0
    assert torch.equal(masker(v, valid), v) and masker.last_masked == 0
    # tiny ratios right after the ramp start give round(p*M)=0 and replace nothing (visible via last_masked)
    masker.ratio = 1e-4
    assert torch.equal(masker(v, valid), v) and masker.last_masked == 0
    masker.ratio = 0.9
    out = masker(v, valid)
    assert masker.last_masked == 116
    changed = ~(out == v).all(dim=-1)
    assert changed.sum(dim=1).tolist() == [58, 58]
    assert torch.allclose(out[changed], masker.mask_vector.expand(int(changed.sum()), 16))
    assert torch.equal(out[~changed], v[~changed])
    # identity in eval mode unless eval_ratio is set
    masker.eval()
    assert torch.equal(masker(v, valid), v)


def test_eval_mask_is_deterministic_per_example_key():
    masker = TokenMasker(d_model=16)
    masker.eval()
    masker.eval_ratio = 0.5
    valid = torch.ones(2, 64, dtype=torch.bool)
    a = masker.sample_mask(valid, 0.5, keys=["q1", "q2"])
    b = masker.sample_mask(valid, 0.5, keys=["q1", "q2"])
    assert torch.equal(a, b)
    # per-example masks are unchanged when examples are reordered
    c = masker.sample_mask(valid, 0.5, keys=["q2", "q1"])
    assert torch.equal(c[0], a[1]) and torch.equal(c[1], a[0])
    masker.eval_seed = 1
    assert not torch.equal(masker.sample_mask(valid, 0.5, keys=["q1", "q2"]), a)


# ---- oracle wiring ---------------------------------------------------------------


def test_oracle_without_token_mask_has_no_masker():
    oracle = _oracle(token_mask=None)
    assert oracle.masker is None and oracle.mask_ratio == 0.0
    oracle.set_mask_ratio(0.5)  # ignored
    with pytest.raises(ValueError, match="without token masking"):
        oracle.set_eval_mask(0.5)
    oracle.set_eval_mask(None)  # clearing is always allowed


def test_oracle_masking_applies_only_in_training_or_eval_diagnostic():
    oracle = _oracle()
    batch = oracle.make_collator(for_training=True)(_grid_examples())
    oracle.eval()
    with torch.no_grad():
        base = oracle(batch).logits
        oracle.set_mask_ratio(0.9)      # the training ratio has no effect in eval
        assert torch.equal(oracle(batch).logits, base)
        oracle.set_eval_mask(0.9)       # diagnostic masking
        masked = oracle(batch).logits
        assert not torch.allclose(masked, base)
        assert torch.equal(oracle(batch).logits, masked)  # deterministic from qa_id
        oracle.set_eval_mask(None)
        assert torch.equal(oracle(batch).logits, base)
    oracle.train()
    with torch.no_grad():
        oracle.set_mask_ratio(0.0)
        # no dropout, so train with ratio 0 matches eval
        assert torch.allclose(oracle(batch).logits, base)
        oracle.set_mask_ratio(0.9)
        assert not torch.allclose(oracle(batch).logits, base)


@pytest.mark.parametrize("injection_mode", ["embed_replace", "add_norm_matched"])
def test_mask_vector_receives_gradient(injection_mode):
    oracle = _oracle(injection_mode=injection_mode)
    oracle.train()
    oracle.set_mask_ratio(0.9)
    batch = oracle.make_collator(for_training=True)(_grid_examples())
    out = oracle(batch)
    assert torch.isfinite(out.loss)
    out.loss.backward()
    g = oracle.masker.mask_vector.grad
    assert g is not None and torch.isfinite(g).all() and g.abs().sum() > 0
    # gradients also reach the adapter (6 visible tokens remain)
    ga = oracle.adapter.stem.weight.grad
    assert ga is not None and ga.abs().sum() > 0
    assert any(p is oracle.masker.mask_vector for p in oracle.trainable_parameters())


def test_checkpoint_roundtrip_saves_token_mask(tmp_path):
    oracle = _oracle()
    with torch.no_grad():
        oracle.masker.mask_vector.fill_(0.25)
    oracle.save_checkpoint(tmp_path / "ckpt")
    assert (tmp_path / "ckpt" / "token_mask.pt").exists()
    with open(tmp_path / "ckpt" / "oracle_config.json", encoding="utf-8") as f:
        config = json.load(f)
    assert config["token_mask"] == MASK_CFG
    assert config["adapter"]["stage_kernels"] == [[2, 1], [2, 1]]
    assert config["adapter"]["norm"] == "token"
    other = _oracle()
    other.masker.load_state_dict(torch.load(tmp_path / "ckpt" / "token_mask.pt"))
    assert torch.equal(other.masker.mask_vector, oracle.masker.mask_vector)
    # a checkpoint without masking has no token_mask.pt and its config is None
    plain = _oracle(token_mask=None)
    plain.save_checkpoint(tmp_path / "plain")
    assert not (tmp_path / "plain" / "token_mask.pt").exists()
    with open(tmp_path / "plain" / "oracle_config.json", encoding="utf-8") as f:
        assert json.load(f)["token_mask"] is None


def test_validation_loss_masked_vs_unmasked():
    from torch.utils.data import DataLoader

    oracle = _oracle()
    collator = oracle.make_collator(for_training=True)
    loader = DataLoader(_grid_examples(), batch_size=2, collate_fn=collator)
    oracle.train()
    plain = validation_loss(_Acc(), oracle, loader)
    masked = validation_loss(_Acc(), oracle, loader, mask_ratio=0.9, mask_seed=0)
    assert set(plain) >= {"val_loss", "val_n"} and masked["val_n"] == plain["val_n"]
    assert masked["val_loss"] != plain["val_loss"]
    # after measuring, the model is back in training mode and the diagnostic mask is cleared
    assert oracle.training and oracle.masker.eval_ratio is None
    again = validation_loss(_Acc(), oracle, loader, mask_ratio=0.9, mask_seed=0)
    assert again["val_loss"] == pytest.approx(masked["val_loss"])


# ---- config -------------------------------------------------------------------


def test_shipped_conv_configs_token_mask_and_kernels():
    from pathlib import Path

    repo = Path(__file__).resolve().parents[1]
    prod = load_config(repo / "configs/reading.yaml").training
    assert not prod.token_mask.enabled and prod.adapter.stage_kernels is None
    assert prod.adapter.norm == "group"
    assert prod.token_mask.distribution == "beta" and prod.token_mask.ratio_max == 0.75
    assert prod.token_mask.site == "input" and prod.token_mask.block_size == 1
    dbg = load_config(repo / "configs/smoke.yaml").training
    assert dbg.token_mask.enabled and dbg.token_mask.ratio_max == 0.75
    assert dbg.token_mask.distribution == "beta" and dbg.token_mask.site == "input"
    assert dbg.token_mask.ramp_end_step <= 20  # the smoke run exercises the input-side mask path
    # the smoke template's conv uses the same defaults as production (3x3 / group)
    assert dbg.adapter.stage_kernels is None and dbg.adapter.norm == "group"


# ---- passing to DataLoader workers (pickled under forkserver) ----------------


def test_collator_pickles_without_module_reference():
    """The pickled collator does not include the adapter (parameters on the GPU).

    Under Python 3.14's default start method (forkserver), collate_fn is pickled to the workers.
    A bound method would ship the whole adapter, making each worker create a CUDA context
    and run out of GPU memory when the validation workers start.
    """
    import pickle

    from test_oracle_end_to_end import _tiny_oracle

    for oracle in (_oracle(), _tiny_oracle()):
        collator = oracle.make_collator(for_training=True)
        fn = collator.output_tokens_fn
        assert not isinstance(getattr(fn, "__self__", None), torch.nn.Module)
        data = pickle.dumps(collator)
        assert len(data) < 200_000  # would be orders of magnitude larger if adapter parameters were included
        restored = pickle.loads(data)
        n = N if isinstance(oracle.adapter, GridConvAdapter) else 9
        assert restored.output_tokens_fn(n) == oracle.adapter.output_tokens(n)
        batch = restored(_grid_examples()) if isinstance(oracle.adapter, GridConvAdapter) \
            else None
        if batch is not None:
            assert (batch["ph_positions"] >= 0).sum(dim=1).tolist() == [64, 64]



# ---- site=input (block-wise masking of the adapter input activations) -----------------


INPUT_CFG = {**BETA_CFG, "site": "input", "block_size": 4}


def _input_oracle(**overrides):
    return _oracle(token_mask={**INPUT_CFG, **overrides}, kernels=((3, 3), (3, 3)), norm="group")


def test_mask_input_replaces_whole_blocks():
    masker = TokenMasker(dim=8, site="input", block_size=4)
    masker.train()
    masker.schedule = MaskSchedule(ratio=0.5, ratio_max=0.5)
    acts = torch.randn(2, N, 8)
    out = masker.mask_input(acts, torch.ones(2, N, dtype=torch.bool), grid=True)
    assert masker.last_masked == 64  # 2 examples x 32 blocks
    changed = ~(out == acts).all(dim=-1)                       # [B, 1024]
    assert changed.sum(dim=1).tolist() == [32 * 16, 32 * 16]   # whole blocks of 16 cells
    g = DEFAULT_GRID_SIZE
    blocks = changed.view(2, g // 4, 4, g // 4, 4).permute(0, 1, 3, 2, 4).reshape(2, 64, 16)
    assert torch.equal(blocks.all(dim=-1), blocks.any(dim=-1))  # all-or-nothing within a block
    assert torch.allclose(out[changed], masker.mask_vector.expand(int(changed.sum()), 8))
    # identity at ratio 0 / in eval mode
    masker.schedule = MaskSchedule()
    assert torch.equal(masker.mask_input(acts, torch.ones(2, N, dtype=torch.bool), grid=True), acts)
    masker.eval()
    assert torch.equal(masker.mask_input(acts, torch.ones(2, N, dtype=torch.bool), grid=True), acts)
    # without a grid (point-wise), masking is per token, only at valid act_mask positions
    masker.train()
    masker.schedule = MaskSchedule(ratio=0.5, ratio_max=0.5)
    valid = torch.ones(2, 10, dtype=torch.bool)
    valid[1, 6:] = False
    out = masker.mask_input(torch.randn(2, 10, 8), valid, grid=False)
    assert masker.last_masked == 5 + 3
    with pytest.raises(ValueError, match="block_size"):
        TokenMasker(dim=8, site="input", block_size=5).mask_input(
            acts, torch.ones(2, N, dtype=torch.bool), grid=True)
    with pytest.raises(ValueError, match="site"):
        TokenMasker(dim=8, site="middle")


def test_input_site_oracle_masks_activations_and_trains_mask_vector():
    oracle = _input_oracle()
    assert oracle.masker.site == "input" and oracle.masker.dim == oracle.adapter.d_act == 8
    batch = oracle.make_collator(for_training=True)(_grid_examples())
    oracle.eval()
    with torch.no_grad():
        base = oracle(batch).logits
        oracle.set_eval_mask(0.5)
        masked = oracle(batch).logits
        assert not torch.allclose(masked, base)
        assert torch.equal(oracle(batch).logits, masked)  # deterministic from qa_id
        oracle.set_eval_mask(None)
        assert torch.equal(oracle(batch).logits, base)
    oracle.train()
    oracle.set_mask_ratio(0.5)
    out = oracle(batch)
    out.loss.backward()
    g = oracle.masker.mask_vector.grad
    assert g is not None and torch.isfinite(g).all() and g.abs().sum() > 0
    assert oracle.masker.last_masked == 64  # 2 examples x 32 blocks
    ga = oracle.adapter.stem.weight.grad
    assert ga is not None and ga.abs().sum() > 0


def test_input_site_checkpoint_roundtrip(tmp_path):
    oracle = _input_oracle()
    oracle.save_checkpoint(tmp_path / "ckpt")
    with open(tmp_path / "ckpt" / "oracle_config.json", encoding="utf-8") as f:
        config = json.load(f)
    assert config["token_mask"]["site"] == "input" and config["token_mask"]["block_size"] == 4
    assert config["adapter"]["stage_kernels"] == [[3, 3], [3, 3]]
    state = torch.load(tmp_path / "ckpt" / "token_mask.pt")
    assert state["mask_vector"].shape == (8,)
    other = _input_oracle()
    other.masker.load_state_dict(state)
    assert torch.equal(other.masker.mask_vector, oracle.masker.mask_vector)
    # legacy configs without site are read as output
    legacy = _oracle(token_mask={k: v for k, v in MASK_CFG.items()})
    assert legacy.masker.site == "output" and legacy.masker.dim == 64


def test_mask_input_cell_level_when_block_size_is_one():
    """block_size=1: replaces round(p*1024) cells of the 32x32 grid directly (no grouping into blocks)."""
    masker = TokenMasker(dim=8, site="input", block_size=1)
    masker.train()
    masker.schedule = MaskSchedule(ratio=0.75, ratio_max=0.75)
    acts = torch.randn(2, N, 8)
    out = masker.mask_input(acts, torch.ones(2, N, dtype=torch.bool), grid=True)
    changed = ~(out == acts).all(dim=-1)
    assert changed.sum(dim=1).tolist() == [768, 768] and masker.last_masked == 1536
    # neighboring cells are chosen independently (4x4 blocks are not all-or-nothing)
    blocks = changed.view(2, 8, 4, 8, 4).permute(0, 1, 3, 2, 4).reshape(2, 64, 16)
    assert not torch.equal(blocks.all(dim=-1), blocks.any(dim=-1))
    assert TokenMaskConfig().block_size == 1


def test_token_mask_config_site_validation():
    with pytest.raises(ValueError):
        TokenMaskConfig(site="middle")
    with pytest.raises(ValueError):
        TokenMaskConfig(block_size=0)
    assert TokenMaskConfig().site == "output"  # code default is output for compatibility
