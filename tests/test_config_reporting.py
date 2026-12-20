from __future__ import annotations

from pathlib import Path

import pytest

from diffusion_ao.config import load_config
from diffusion_ao.reporting import ExperimentRun

REPO = Path(__file__).resolve().parents[1]


def test_load_reading_config():
    cfg = load_config(REPO / "configs" / "reading.yaml")
    assert cfg.run_name == "reading"
    assert cfg.capture.layers == [8, 14, 20]
    assert cfg.training.injection.layer == 1
    assert cfg.training.injection.mode == "embed_replace"
    assert cfg.training.lora.r == 64 and cfg.training.lora.alpha == 128
    assert cfg.api.model_for("openai") == cfg.api.openai_model
    assert cfg.api.model_for("gemini") == cfg.api.gemini_model


def test_all_configs_parse():
    for name in ("reading.yaml", "smoke.yaml", "steering.yaml", "attribution_v1.yaml"):
        cfg = load_config(REPO / "configs" / name)
        assert cfg.training.decoder_model_id


def test_accumulation_steps():
    cfg = load_config(REPO / "configs" / "reading.yaml")
    tcfg = cfg.training
    # default: effective batch 16 / micro batch 4 -> 4 accumulation steps on a single process
    assert (tcfg.effective_batch_size, tcfg.micro_batch_size) == (16, 4)
    assert tcfg.accumulation_steps() == 4
    assert tcfg.accumulation_steps(world_size=2) == 2
    assert tcfg.accumulation_steps(world_size=4) == 1


def test_accumulation_steps_rejects_indivisible():
    cfg = load_config(REPO / "configs" / "reading.yaml")
    cfg.training.micro_batch_size = 3
    with pytest.raises(ValueError):
        cfg.training.accumulation_steps()
    cfg.training.micro_batch_size = 4
    with pytest.raises(ValueError):  # 16 % (4×8) != 0
        cfg.training.accumulation_steps(world_size=8)
    cfg.training.micro_batch_size = 0
    with pytest.raises(ValueError):
        cfg.training.accumulation_steps()


def test_all_configs_batch_divisible():
    for name in ("reading.yaml", "smoke.yaml", "steering.yaml"):
        cfg = load_config(REPO / "configs" / name)
        assert cfg.training.accumulation_steps() >= 1
        assert cfg.training.accumulation_steps(world_size=4) >= 1


def test_unknown_key_rejected(tmp_path):
    p = tmp_path / "bad.yaml"
    p.write_text("run_name: x\nunknown_key: 1\n")
    with pytest.raises(KeyError):
        load_config(p)


@pytest.mark.parametrize("old_key, hint", [
    ("t1_per_prompt", "t1_template_per_prompt"),
    ("t2_per_prompt", "t2_template_per_prompt"),
    ("validation_t1_per_prompt", "validation_t1_template_per_prompt"),
    ("validation_t2_per_prompt", "validation_t2_specific_per_prompt"),
])
def test_legacy_qa_keys_report_migration(tmp_path, old_key, hint):
    """Silently ignoring legacy keys would change generation / eval counts unexpectedly, so they raise."""
    p = tmp_path / "old.yaml"
    p.write_text(f"qa:\n  {old_key}: 3\n", encoding="utf-8")
    with pytest.raises(KeyError, match=hint):
        load_config(p)


def test_qa_per_prompt_accessors():
    cfg = load_config(REPO / "configs" / "reading.yaml")
    assert cfg.qa.per_prompt("t1", "template") == cfg.qa.t1_template_per_prompt
    assert cfg.qa.per_prompt("t2", "specific") == cfg.qa.t2_specific_per_prompt
    assert set(cfg.qa.validation_per_prompt()) == {"t1", "t2"}
    assert set(cfg.qa.validation_per_prompt()["t1"]) == {"template", "specific"}


def test_shipped_configs_keep_both_qa_methods():
    """Shipped configs generate both template and specific QA (default 50:50)."""
    for name in ("reading.yaml", "smoke.yaml"):
        cfg = load_config(REPO / "configs" / name)
        for task in ("t1", "t2"):
            assert cfg.qa.per_prompt(task, "template") > 0, name
            assert cfg.qa.per_prompt(task, "specific") > 0, name


def test_experiment_run_summary(tmp_path):
    run = ExperimentRun("unit_test", config={"a": 1}, results_root=tmp_path,
                        description="unit test experiment")
    run.log_metric({"step": 1, "loss": 2.5})
    run.log_metric({"step": 2, "loss": 1.5})
    run.add_result_table("Accuracy", [{"setting": "l14_t6", "accuracy": 0.75, "n": 100}])
    run.add_note("Data size", "8 samples")
    path = run.finalize(settings={"lr": 1e-5})
    text = path.read_text(encoding="utf-8")
    assert "unit_test" in text
    assert "0.75" in text
    assert "## What was run" in text
    assert "## Results per setting" in text
    assert "discussion" not in text.lower()  # the template contains no discussion section
    assert (run.dir / "metrics.csv").exists()
    assert (run.dir / "config.yaml").exists()


def test_judge_provider_priority():
    """Judge provider precedence: CLI > eval.judge_provider > the VLM's provider."""
    from diffusion_ao.config import EvalConfig

    # unspecified (no eval: in the config) follows the VLM's provider
    assert EvalConfig().judge_provider_for("gemini") == "gemini"
    # pinning it in the config keeps the judge fixed even if the VLM switches to gemini
    pinned = EvalConfig(judge_provider="openai")
    assert pinned.judge_provider_for("gemini") == "openai"
    # CLI wins
    assert pinned.judge_provider_for("openai", "gemini") == "gemini"


def test_train_run_name_priority():
    """Training run name precedence: CLI (--run-name) > training.run_name > auto-generated."""
    from diffusion_ao.config import TrainingConfig

    auto = "train_phase1_pilot_l14_t6_img"
    # unspecified (template config) -> auto-generated name
    assert TrainingConfig().run_name_for(None, auto) == auto
    # if pinned in the config, it is used when the CLI does not set one
    pinned = TrainingConfig(run_name="my_exp")
    assert pinned.run_name_for(None, auto) == "my_exp"
    # CLI wins
    assert pinned.run_name_for("cli_exp", auto) == "cli_exp"


def test_shipped_configs_leave_train_run_name_unset():
    """Template configs under configs/ leave training.run_name unset (auto-generated)."""
    for path in sorted((REPO / "configs").glob("*.yaml")):
        if path.name == "sweep_example.yaml":  # sweep settings do not follow the Config schema
            continue
        assert load_config(path).training.run_name is None, path.name


def test_user_config_dir_is_untracked():
    """configs/local/ holds per-user configs and is git-ignored (only the README is tracked)."""
    ignore = (REPO / ".gitignore").read_text(encoding="utf-8")
    assert "configs/local/*" in ignore
    assert "!configs/local/README.md" in ignore
    assert (REPO / "configs" / "local" / "README.md").exists()


def test_shipped_configs_pin_judge_provider():
    """Shipped configs pin the judge provider (to keep judging consistent across experiments)."""
    for name in ("reading.yaml", "smoke.yaml", "steering.yaml"):
        cfg = load_config(REPO / "configs" / name)
        assert cfg.eval.judge_provider == "openai"
        assert cfg.api.model_for(cfg.eval.judge_provider) == cfg.api.openai_model


def test_experiment_run_retries_transient_write_failure(tmp_path, monkeypatch):
    """Writes under the run dir succeed via retry despite transient I/O errors (e.g. network-mounted outputs)."""
    import builtins

    from diffusion_ao import io_retry
    from diffusion_ao.reporting import ExperimentRun

    monkeypatch.setattr(io_retry, "BACKOFF_SEC", 0.0)
    run = ExperimentRun("retry_probe", config={"a": 1}, results_root=tmp_path)

    real_open = builtins.open
    calls = {"n": 0}

    def flaky_open(file, mode="r", *args, **kwargs):
        if str(file).endswith("metrics.csv") and mode.startswith("a"):
            calls["n"] += 1
            if calls["n"] == 1:  # simulate a transient failure on the first append only
                raise OSError(2, "No such file or directory")
        return real_open(file, mode, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", flaky_open)
    run.log_metric({"step": 1, "loss": 0.5})
    monkeypatch.undo()

    assert calls["n"] == 2  # one failure -> succeeds on retry
    assert (run.dir / "metrics.csv").read_text(encoding="utf-8").count("\n") == 2


def test_x0_vlm_backends_and_overrides():
    """Baseline (a) answerers: by default both local (same scale as the AO) and api (reference)."""
    cfg = load_config(REPO / "configs" / "reading.yaml")
    assert cfg.eval.x0_vlm.backends() == ["local", "api"]
    assert cfg.eval.x0_vlm.local.model_id is None      # resolved from the decoder via the mapping
    assert cfg.eval.x0_vlm.backends("api") == ["api"]
    assert cfg.eval.x0_vlm.backends("api,local") == ["local", "api"]   # fixed order
    assert cfg.eval.x0_vlm.backends("none") == []
    with pytest.raises(ValueError):
        cfg.eval.x0_vlm.backends("remote")


def test_shipped_configs_run_both_x0_vlm_backends():
    """Shipped configs enable both answerers for side-by-side comparison."""
    for path in sorted((REPO / "configs").glob("*.yaml")):
        cfg = load_config(path)
        assert cfg.eval.x0_vlm.backends() == ["local", "api"], path.name
        assert cfg.eval.x0_vlm.local.model_id is None, path.name   # templates rely on the mapping
