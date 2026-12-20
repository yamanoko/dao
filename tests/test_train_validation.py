"""Data selection and loss computation for the held-out validation loss during training (50); no GPU needed."""
from __future__ import annotations

import json
import math
from pathlib import Path

import torch

from test_oracle_end_to_end import _examples, _tiny_oracle

from diffusion_ao.train.trainer import (
    val_group_codes,
    _per_example_loss,
    load_validation_records,
    validation_loss,
)


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def _dataset(tmp_path: Path, n_t1: int = 10, n_t2: int = 10) -> Path:
    _write_jsonl(tmp_path / "dataset" / "validation_t1.jsonl",
                 [{"id": f"t1_{i}", "task": "t1", "prompt_id": f"p{i}"} for i in range(n_t1)])
    _write_jsonl(tmp_path / "dataset" / "validation_t2.jsonl",
                 [{"id": f"t2_{i}", "task": "t2", "prompt_id": f"p{i}"} for i in range(n_t2)])
    return tmp_path


def test_load_validation_records_reads_both_tasks(tmp_path):
    rows = load_validation_records(_dataset(tmp_path))
    assert len(rows) == 20
    assert {r["task"] for r in rows} == {"t1", "t2"}


def test_load_validation_records_limit_keeps_task_balance(tmp_path):
    rows = load_validation_records(_dataset(tmp_path), limit=8)
    assert len(rows) == 8
    tasks = [r["task"] for r in rows]
    assert tasks.count("t1") == 4 and tasks.count("t2") == 4


def test_load_validation_records_is_deterministic_and_stable_on_append(tmp_path):
    """Appending QA does not replace the whole selected validation set (keeps runs comparable)."""
    root = _dataset(tmp_path)
    first = {r["id"] for r in load_validation_records(root, limit=6)}
    assert first == {r["id"] for r in load_validation_records(root, limit=6)}

    with open(root / "dataset" / "validation_t1.jsonl", "a", encoding="utf-8") as f:
        for i in range(10, 30):
            f.write(json.dumps({"id": f"t1_{i}", "task": "t1", "prompt_id": f"p{i}"}) + "\n")
    after = {r["id"] for r in load_validation_records(root, limit=6)}
    assert first & after  # some remain (selection uses a deterministic per-id score)


def test_load_validation_records_falls_back_to_heldout(tmp_path):
    _write_jsonl(tmp_path / "dataset" / "heldout.jsonl",
                 [{"id": f"h{i}", "task": "t2"} for i in range(3)])
    assert len(load_validation_records(tmp_path)) == 3


def test_load_validation_records_missing_dataset_returns_empty(tmp_path):
    assert load_validation_records(tmp_path) == []


def test_per_example_loss_ignores_prompt_tokens():
    """-100 (prompt part) is excluded from the mean; each example is averaged over its answer tokens."""
    logits = torch.zeros(2, 4, 5)
    labels = torch.full((2, 4), -100)
    labels[0, 2] = 1          # example 0 has a 1-token answer
    labels[1, 2] = labels[1, 3] = 1  # example 1 has 2 tokens
    per_ex = _per_example_loss(logits, labels)
    # CE of a uniform distribution (all-zero logits) is log(5); the per-example mean is the same regardless of token count
    assert per_ex.shape == (2,)
    assert math.isclose(per_ex[0].item(), math.log(5), rel_tol=1e-5)
    assert math.isclose(per_ex[1].item(), math.log(5), rel_tol=1e-5)


class _FakeAccelerator:
    """Dummy equivalent to a single process (gather is a pass-through)."""

    def gather_for_metrics(self, tensor):
        return tensor

    def unwrap_model(self, model):
        return model


def test_validation_loss_reports_overall_and_per_task():
    oracle = _tiny_oracle()
    oracle.train()
    collator = oracle.make_collator(for_training=True)
    exs = _examples(k=5)
    exs[0]["task"], exs[1]["task"] = "t1", "t2"
    metrics = validation_loss(_FakeAccelerator(), oracle, [collator(exs)])

    assert metrics["val_n"] == 2
    assert math.isfinite(metrics["val_loss"])
    assert math.isclose(
        metrics["val_loss"],
        (metrics["val_loss_t1"] + metrics["val_loss_t2"]) / 2, rel_tol=1e-5,
    )
    # after evaluation the model is back in training mode and no gradients accumulate (training loop unaffected)
    assert oracle.training
    assert all(p.grad is None for p in oracle.parameters())


def test_validation_loss_empty_loader():
    oracle = _tiny_oracle()
    assert validation_loss(_FakeAccelerator(), oracle, []) == {}


# ---- integration into the training loop (CPU run with a tiny model) -------------------------


def _tiny_train_config(tmp_path: Path, monkeypatch=None) -> "object":
    import yaml

    from diffusion_ao.config import load_config
    from diffusion_ao.paths import PATH_ENV

    if monkeypatch is not None:  # avoid being affected by output-path env vars left by other tests
        for var in PATH_ENV.values():
            monkeypatch.delenv(var, raising=False)
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump({
        "paths": {"root": str(tmp_path)},
        "training": {
            "decoder_model_id": "dummy",
            "micro_batch_size": 1,
            "effective_batch_size": 1,
            "max_steps": 2,
            "num_workers": 0,
            "gradient_checkpointing": False,
            "log_every_steps": 1,
            "save_every_steps": 100,
            "val_every_steps": 1,
            "val_examples": 2,
            "token_sampling": {"enabled": False},
            "selector": {"layers": [14], "step_indices": [6], "stream_mode": "img"},
        },
    }), encoding="utf-8")
    return load_config(cfg_path)


def test_train_oracle_records_validation_loss(tmp_path, monkeypatch):
    """During training, val loss is recorded in the CSV, plots and summary (checked with 2 steps of a tiny model)."""
    from test_dataset_and_x0 import _make_fake_cache

    from diffusion_ao.dataset.build import build_dataset
    from diffusion_ao.dataset.cache_io import write_jsonl
    from diffusion_ao.dataset.torch_dataset import ActivationSelector
    from diffusion_ao.train import trainer as trainer_mod

    cfg = _tiny_train_config(tmp_path, monkeypatch)
    data_root = Path(cfg.data_root)
    data_root.mkdir(parents=True, exist_ok=True)
    _make_fake_cache(data_root, n=4)
    splits, _ = build_dataset(data_root)
    for name, rows in splits.items():
        write_jsonl(Path(cfg.derived_root) / "dataset" / f"{name}.jsonl", rows)

    monkeypatch.setattr(trainer_mod.DiffusionOracle, "build",
                        classmethod(lambda cls, *a, **kw: _tiny_oracle()))

    run_dir = trainer_mod.train_oracle(
        cfg,
        trainer_mod.read_jsonl(Path(cfg.derived_root) / "dataset" / "train.jsonl"),
        ActivationSelector(layers=[14], step_indices=[6], stream_mode="img"),
        run_name="dbg_val",
        val_records=trainer_mod.load_validation_records(cfg.derived_root, limit=2),
    )

    val_csv = (run_dir / "val_metrics.csv").read_text(encoding="utf-8")
    assert val_csv.splitlines()[0].startswith("step,val_loss")
    assert len(val_csv.splitlines()) == 3  # header + 2 steps
    assert (run_dir / "plots" / "loss_curve.png").exists()
    summary = (run_dir / "summary.md").read_text(encoding="utf-8")
    assert "val_metrics.csv" in summary and "Held-out validation loss" in summary


def test_validation_loss_reports_per_val_group():
    """Also returns the validation loss per eval-set tag (val_group); untagged examples count only toward the overall loss."""
    oracle = _tiny_oracle()
    collator = oracle.make_collator(for_training=True)
    exs = _examples(k=5) + _examples(k=5)[:1]
    exs[0]["val_group"], exs[1]["val_group"] = "new", "v1"
    codes = val_group_codes([{"val_group": "v1"}, {"val_group": "new"}, {}])
    assert codes == {"new": 0, "v1": 1}
    metrics = validation_loss(_FakeAccelerator(), oracle, [collator(exs)], group_codes=codes)
    assert metrics["val_n"] == 3
    assert math.isfinite(metrics["val_loss_new"]) and math.isfinite(metrics["val_loss_v1"])
    # without tags, no per-set columns are produced
    assert "val_loss_new" not in validation_loss(_FakeAccelerator(), oracle, [collator(exs)])
