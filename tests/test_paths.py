"""Output path resolution (precedence of config / env vars / CLI options)."""
from __future__ import annotations

import argparse
from pathlib import Path

import pytest
import yaml

from diffusion_ao.config import load_config
from diffusion_ao.paths import (
    PATH_ENV,
    PathsConfig,
    add_path_args,
    apply_path_args,
    bootstrap,
    main,
)


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    """Leaked path env vars change resolution, so clear them for every test."""
    for var in PATH_ENV.values():
        monkeypatch.delenv(var, raising=False)


def _write_cfg(tmp_path: Path, paths: dict) -> Path:
    p = tmp_path / "cfg.yaml"
    p.write_text(yaml.safe_dump({"paths": paths}), encoding="utf-8")
    return p


def _parse(argv: list[str]) -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    add_path_args(ap)
    return ap.parse_args(argv)


def test_shipped_configs_point_at_shared_disk():
    """Shipped configs set the output parent directory (paths.root), meant to be overridden via DAO_ROOT / --root."""
    repo = Path(__file__).resolve().parents[1]
    for name in ("reading", "smoke", "steering", "attribution_v1", "attribution_v2_obj", "attribution_v3_hyp",
                 "component_steering", "component_steering_eval"):
        cfg = load_config(repo / "configs" / f"{name}.yaml")
        assert cfg.paths.root == "/mnt/dao", name
        assert cfg.results_root == "/mnt/dao/results", name


@pytest.mark.parametrize("body", ["run_name: x\n", "run_name: x\npaths:\n"])
def test_blank_paths_falls_back_to_project_dir(tmp_path, body):
    """With no paths: section, or an empty one, outputs go under the project directory."""
    p = tmp_path / "blank.yaml"
    p.write_text(body, encoding="utf-8")
    cfg = load_config(p)
    assert (cfg.data_root, cfg.results_root) == ("data", "results")
    assert (cfg.hf_home, cfg.logs_dir) == ("hf_home", "logs")
    assert cfg.api_cache_dir == "data/api_cache"


def test_partial_paths_keeps_other_defaults(tmp_path):
    """When only some keys are set, the rest keep the project-directory defaults."""
    cfg = load_config(_write_cfg(tmp_path, {"data": "/scratch/data"}))
    assert cfg.data_root == "/scratch/data"
    assert cfg.results_root == "results"
    assert cfg.api_cache_dir == "/scratch/data/api_cache"


def test_relative_subdirs_hang_off_root(tmp_path):
    cfg = load_config(_write_cfg(tmp_path, {"root": "/mnt/dao"}))
    assert cfg.data_root == "/mnt/dao/data"
    assert cfg.results_root == "/mnt/dao/results"
    assert cfg.hf_home == "/mnt/dao/hf_home"
    assert cfg.logs_dir == "/mnt/dao/logs"
    # the API cache lives with the data (so reruns are not billed twice)
    assert cfg.api_cache_dir == "/mnt/dao/data/api_cache"


def test_absolute_subdir_ignores_root(tmp_path):
    cfg = load_config(_write_cfg(tmp_path, {"root": "/mnt/dao", "results": "/var/results"}))
    assert cfg.results_root == "/var/results"
    assert cfg.data_root == "/mnt/dao/data"


def test_env_overrides_config(tmp_path, monkeypatch):
    cfg = load_config(_write_cfg(tmp_path, {"root": "/mnt/dao"}))
    monkeypatch.setenv("DAO_ROOT", "/mnt/other")
    assert cfg.data_root == "/mnt/other/data"
    monkeypatch.setenv("DAO_DATA_ROOT", "/scratch/data")
    assert cfg.data_root == "/scratch/data"
    assert cfg.results_root == "/mnt/other/results"


def test_cli_overrides_env(tmp_path, monkeypatch):
    cfg = load_config(_write_cfg(tmp_path, {"root": "/mnt/dao"}))
    monkeypatch.setenv("DAO_ROOT", "/mnt/other")
    apply_path_args(_parse(["--root", "/mnt/cli", "--results-root", "/mnt/cli-results"]))
    assert cfg.data_root == "/mnt/cli/data"
    assert cfg.results_root == "/mnt/cli-results"
    # kept as env vars so they propagate to child processes (accelerate launch etc.)
    import os

    assert os.environ["DAO_ROOT"] == "/mnt/cli"


def test_unspecified_cli_args_keep_config(tmp_path):
    cfg = load_config(_write_cfg(tmp_path, {"root": "/mnt/dao"}))
    apply_path_args(_parse([]))
    assert cfg.data_root == "/mnt/dao/data"


def test_api_cache_dir_explicit_is_root_relative(tmp_path):
    p = tmp_path / "cfg.yaml"
    p.write_text(
        yaml.safe_dump({"paths": {"root": "/mnt/dao"}, "api": {"cache_dir": "shared_cache"}}),
        encoding="utf-8",
    )
    assert load_config(p).api_cache_dir == "/mnt/dao/shared_cache"


@pytest.mark.parametrize("paths", [
    {"root": "/mnt/dao"},                    # derived not set
    {"root": "/mnt/dao", "derived": None},   # explicit null
    {"root": "/mnt/dao", "derived": ""},     # empty string
])
def test_derived_falls_back_to_data(tmp_path, paths):
    """Without paths.derived, qa/dataset share data's location (keeps existing config behavior)."""
    cfg = load_config(_write_cfg(tmp_path, paths))
    assert cfg.derived_root == cfg.data_root == "/mnt/dao/data"


def test_derived_separates_only_qa_and_dataset(tmp_path):
    """Setting derived leaves the activation side (data_root) and the API cache unchanged."""
    cfg = load_config(_write_cfg(
        tmp_path, {"root": "/mnt/dao", "data": "data_full", "derived": "data_full_v2"}))
    assert cfg.data_root == "/mnt/dao/data_full"
    assert cfg.derived_root == "/mnt/dao/data_full_v2"
    # the API cache does not follow derived (so rebuilding is not billed twice)
    assert cfg.api_cache_dir == "/mnt/dao/data_full/api_cache"


def test_derived_absolute_and_env_and_cli(tmp_path, monkeypatch):
    cfg = load_config(_write_cfg(
        tmp_path, {"root": "/mnt/dao", "derived": "/var/derived"}))
    assert cfg.derived_root == "/var/derived"          # absolute paths are independent of root
    monkeypatch.setenv("DAO_DERIVED_ROOT", "/mnt/env-derived")
    assert cfg.derived_root == "/mnt/env-derived"      # env var > config
    apply_path_args(_parse(["--derived-root", "/mnt/cli-derived"]))
    assert cfg.derived_root == "/mnt/cli-derived"      # CLI > env var
    assert cfg.data_root == "/mnt/dao/data"    # data is unaffected


def test_derived_env_does_not_leak_into_data(tmp_path, monkeypatch):
    """With only DAO_DATA_ROOT set, derived follows it (since derived falls back to data)."""
    cfg = load_config(_write_cfg(tmp_path, {"root": "/mnt/dao"}))
    monkeypatch.setenv("DAO_DATA_ROOT", "/scratch/data")
    assert cfg.derived_root == "/scratch/data"


def test_legacy_keys_report_migration(tmp_path):
    p = tmp_path / "old.yaml"
    p.write_text("data_root: data\n", encoding="utf-8")
    with pytest.raises(KeyError, match="paths.data"):
        load_config(p)


def test_snapshot_roundtrip(tmp_path):
    """A run dir's config.yaml snapshot (with _resolved_paths) can be reloaded."""
    cfg = load_config(_write_cfg(tmp_path, {"root": "/mnt/dao"}))
    snapshot = cfg.to_dict()
    assert snapshot["_resolved_paths"]["data"] == "/mnt/dao/data"
    assert snapshot["_resolved_paths"]["api_cache"] == "/mnt/dao/data/api_cache"
    out = tmp_path / "snapshot.yaml"
    out.write_text(yaml.safe_dump({"_run": {"name": "x"}, **snapshot}), encoding="utf-8")
    assert load_config(out).data_root == "/mnt/dao/data"


def test_bootstrap_sets_hf_home_from_config(tmp_path, monkeypatch):
    """HF_HOME is set before heavy imports by peeking at --config in argv."""
    cfg_path = _write_cfg(tmp_path, {"root": str(tmp_path)})
    bootstrap(["--config", str(cfg_path), "--limit", "8"])
    import os

    assert os.environ["HF_HOME"] == str(tmp_path / "hf_home")


def test_bootstrap_survives_broken_config(tmp_path):
    """Config errors do not crash bootstrap; the main load_config reports them."""
    bad = tmp_path / "bad.yaml"
    bad.write_text("unknown_key: 1\n", encoding="utf-8")
    paths = bootstrap(["--config", str(bad)])
    assert isinstance(paths, PathsConfig)


def test_export_for_shell(tmp_path, capsys):
    cfg_path = _write_cfg(tmp_path, {"root": "/mnt/dao"})
    main(["--config", str(cfg_path), "--export"])
    out = capsys.readouterr().out
    assert "export DAO_DATA_ROOT=/mnt/dao/data" in out
    # shell scripts use the same resolved paths
    assert "export DAO_DERIVED_ROOT=/mnt/dao/data" in out
    assert "export HF_HOME=/mnt/dao/hf_home" in out
    assert "export DAO_LOGS_DIR=/mnt/dao/logs" in out


def test_get_single_path(tmp_path, capsys):
    cfg_path = _write_cfg(tmp_path, {"root": "/mnt/dao"})
    main(["--config", str(cfg_path), "--get", "results"])
    assert capsys.readouterr().out.strip() == "/mnt/dao/results"
