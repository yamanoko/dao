"""Tests for the training.wandb config and WandbLogger (sharing training progress).

Does not connect to the real wandb; a fake wandb module is injected and the calls are checked.
"""
from __future__ import annotations

import importlib.machinery
import sys
import types
from pathlib import Path

import pytest

from diffusion_ao.config import WandbConfig, load_config
from diffusion_ao.train.wandb_logger import WandbLogger


class _FakeRun:
    def __init__(self, **kw) -> None:
        self.init_kwargs = kw
        self.logged: list[tuple[dict, int | None]] = []
        self.summary: dict = {}
        self.finished: int | None = None
        self.url = "https://wandb.example/run"

    def log(self, data, step=None):
        self.logged.append((data, step))

    def finish(self, exit_code=0):
        self.finished = exit_code


def _install_fake_wandb(monkeypatch, fail_init: bool = False) -> types.SimpleNamespace:
    state = types.SimpleNamespace(runs=[], defined=[])
    mod = types.ModuleType("wandb")
    # accelerate checks existence via importlib.util.find_spec("wandb"), so give it a spec
    mod.__spec__ = importlib.machinery.ModuleSpec("wandb", loader=None)

    def init(**kw):
        if fail_init:
            raise RuntimeError("network down")
        run = _FakeRun(**kw)
        state.runs.append(run)
        return run

    mod.init = init
    mod.define_metric = lambda *a, **kw: state.defined.append((a, kw))
    mod.Image = lambda path, caption="": ("image", str(path), caption)
    monkeypatch.setitem(sys.modules, "wandb", mod)
    return state


def test_config_defaults_and_shipped_templates():
    """Off by default; shipped templates are off too (enable via your own config or CLI --wandb)."""
    assert WandbConfig().enabled is False
    for path in sorted(Path("configs").glob("*.yaml")):
        cfg = load_config(path)
        assert cfg.training.wandb.enabled is False, path.name
        assert cfg.training.wandb.mode == "online"


def test_disabled_logger_is_noop(monkeypatch, tmp_path):
    """When disabled, wandb is not even imported (works without it installed)."""
    monkeypatch.setitem(sys.modules, "wandb", None)  # importing raises ImportError
    wb = WandbLogger.start(WandbConfig(enabled=False), "r", tmp_path)
    assert not wb.enabled and wb.url is None
    wb.define_metrics()
    wb.log({"train/loss": 1.0}, step=1)
    wb.log_image("k", tmp_path / "x.png")
    wb.summary({"a": 1})
    wb.finish()


def test_missing_key_falls_back_to_offline(monkeypatch, tmp_path):
    state = _install_fake_wandb(monkeypatch)
    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    wcfg = WandbConfig(enabled=True, project="p", tags=["cfg"])
    wb = WandbLogger.start(wcfg, "run_x", tmp_path, config={"a": 1}, group="g",
                           notes="desc", tags=["cli"],
                           keys_path=tmp_path / "no_keys.json")
    assert wb.enabled and wb.url == "https://wandb.example/run"
    kw = state.runs[0].init_kwargs
    assert kw["mode"] == "offline"  # no key -> downgraded to offline (training continues)
    assert kw["name"] == "run_x" and kw["project"] == "p" and kw["group"] == "g"
    assert kw["tags"] == ["cfg", "cli"] and kw["notes"] == "desc"
    assert kw["dir"] == str(tmp_path)  # wandb/ goes under the run dir


def test_api_key_from_keys_file(monkeypatch, tmp_path):
    state = _install_fake_wandb(monkeypatch)
    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    keys = tmp_path / "keys.json"
    keys.write_text('{"wandb": "secret-key"}', encoding="utf-8")
    wb = WandbLogger.start(WandbConfig(enabled=True), "r", tmp_path, keys_path=keys)
    assert wb.enabled
    assert state.runs[0].init_kwargs["mode"] == "online"
    import os
    assert os.environ["WANDB_API_KEY"] == "secret-key"


def test_log_summary_finish(monkeypatch, tmp_path):
    state = _install_fake_wandb(monkeypatch)
    monkeypatch.setenv("WANDB_API_KEY", "k")
    wb = WandbLogger.start(WandbConfig(enabled=True), "r", tmp_path)
    wb.define_metrics()
    wb.log({"train/loss": 2.5}, step=10)
    wb.log({"val/val_loss": 2.0}, step=10)
    wb.log_image("plots/loss_curve", tmp_path / "loss_curve.png", "cap")
    wb.summary({"final_loss": 2.5})
    wb.finish()
    run = state.runs[0]
    assert run.logged[0] == ({"step": 10, "train/loss": 2.5}, 10)
    assert run.logged[1] == ({"step": 10, "val/val_loss": 2.0}, 10)
    assert run.logged[2][0]["plots/loss_curve"][0] == "image"
    assert run.summary == {"final_loss": 2.5}
    assert run.finished == 0
    assert state.defined[1] == (("*",), {"step_metric": "step"})
    assert not wb.enabled  # no-op after finish


def test_init_failure_does_not_stop_training(monkeypatch, tmp_path):
    _install_fake_wandb(monkeypatch, fail_init=True)
    monkeypatch.setenv("WANDB_API_KEY", "k")
    wb = WandbLogger.start(WandbConfig(enabled=True), "r", tmp_path)
    assert not wb.enabled
    wb.log({"train/loss": 1.0}, step=1)  # no-op


def test_mode_disabled_and_invalid(monkeypatch, tmp_path):
    _install_fake_wandb(monkeypatch)
    assert not WandbLogger.start(WandbConfig(enabled=True, mode="disabled"), "r", tmp_path).enabled
    with pytest.raises(ValueError):
        WandbLogger.start(WandbConfig(enabled=True, mode="bogus"), "r", tmp_path)


def test_trainer_sends_same_values_as_csv(tmp_path, monkeypatch):
    """The training loop sends wandb the same step values as metrics.csv / val_metrics.csv,
    and finishes after leaving the loss-curve image and summary."""
    from test_dataset_and_x0 import _make_fake_cache
    from test_oracle_end_to_end import _tiny_oracle
    from test_train_validation import _tiny_train_config

    from diffusion_ao.dataset.build import build_dataset
    from diffusion_ao.dataset.cache_io import write_jsonl
    from diffusion_ao.dataset.torch_dataset import ActivationSelector
    from diffusion_ao.train import trainer as trainer_mod

    state = _install_fake_wandb(monkeypatch)
    monkeypatch.setenv("WANDB_API_KEY", "k")
    cfg = _tiny_train_config(tmp_path, monkeypatch)
    cfg.training.wandb.enabled = True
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
        run_name="dbg_wandb",
        val_records=trainer_mod.load_validation_records(cfg.derived_root, limit=2),
    )
    run = state.runs[0]
    assert run.init_kwargs["name"] == run_dir.name
    assert run.init_kwargs["dir"] == str(run_dir)
    assert run.init_kwargs["group"] == cfg.run_name
    assert "adapter:linear" in run.init_kwargs["tags"]
    assert run.init_kwargs["config"]["_selector"]["layers"] == [14]

    train_rows = [d for d, _ in run.logged if "train/loss" in d]
    val_rows = [d for d, _ in run.logged if "val/val_loss" in d]
    csv_lines = (run_dir / "metrics.csv").read_text(encoding="utf-8").splitlines()[1:]
    assert [r["step"] for r in train_rows] == [int(l.split(",")[0]) for l in csv_lines]
    for r, line in zip(train_rows, csv_lines):
        assert round(r["train/loss"], 5) == float(line.split(",")[1])
    val_lines = (run_dir / "val_metrics.csv").read_text(encoding="utf-8").splitlines()[1:]
    assert [r["step"] for r in val_rows] == [int(l.split(",")[0]) for l in val_lines]
    images = [d for d, _ in run.logged if "plots/loss_curve" in d]
    assert images and images[0]["plots/loss_curve"][1].endswith("loss_curve.png")
    assert run.summary["steps"] == 2 and "final_val_loss" in run.summary
    assert run.summary["run_dir"] == str(run_dir)
    assert run.finished == 0
    assert "wandb" in (run_dir / "summary.md").read_text(encoding="utf-8")
