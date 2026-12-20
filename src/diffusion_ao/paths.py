"""Path resolution for outputs (data, experiment results, caches, logs).

All outputs live under a parent directory (root). Pointing root at a persistent disk keeps
all artifacts (prompts / activations / dataset / results) in one place, so a run can resume
after the machine is recreated.

Config syntax::

    paths:
      root: /mnt/dao     # parent of all outputs
      data: data         # relative -> <root>/data; absolute paths are used as is
      derived: null      # qa/ and dataset/ written by 30/40; defaults to the same place as data
      results: results   # run dirs are <results>/<YYYYMMDD-HHMMSS>_<experiment name>/
      hf_home: hf_home
      logs: logs

Without `paths:` (or with it empty), everything goes under the current directory (`./data`,
`./results`, `./hf_home`, `./logs`). Keys that are not given take these defaults.

Precedence is **CLI option > environment variable > config**. CLI options are implemented by
writing the corresponding environment variables, so they propagate to child processes
launched e.g. by `accelerate launch`.

Usage::

    # Python
    ap = argparse.ArgumentParser(); add_path_args(ap)
    args = ap.parse_args(); apply_path_args(args)
    cfg = load_config(args.config)
    cfg.data_root      # -> /mnt/dao/data

    # shell (import the resolved paths as environment variables)
    eval "$(python -m diffusion_ao.paths --config configs/reading.yaml --export)"
"""
from __future__ import annotations

import argparse
import os
import shlex
import sys
from dataclasses import dataclass, fields
from pathlib import Path

# path key -> environment variable; HF_HOME is huggingface_hub's standard variable
PATH_ENV: dict[str, str] = {
    "root": "DAO_ROOT",
    "data": "DAO_DATA_ROOT",
    "derived": "DAO_DERIVED_ROOT",
    "results": "DAO_RESULTS_ROOT",
    "hf_home": "HF_HOME",
    "logs": "DAO_LOGS_DIR",
}

# path key -> argparse dest (logs is unused on the Python side, so it has no CLI option)
PATH_CLI: dict[str, str] = {
    "root": "root",
    "data": "data_root",
    "derived": "derived_root",
    "results": "results_root",
    "hf_home": "hf_home",
}


@dataclass
class PathsConfig:
    """Parent output directory and the subdirectory names under it."""

    # default: current directory (assumes running from the repository root);
    # set paths.root in the config to put outputs elsewhere
    root: str = "."
    data: str = "data"
    # location of qa/ and dataset/ written by 30/40; None means the same place as data.
    # activations, images, and prompts.jsonl are always read from data, so nothing is duplicated
    derived: str | None = None
    results: str = "results"
    hf_home: str = "hf_home"
    logs: str = "logs"

    def under_root(self, value: str) -> str:
        """Resolve a relative path against root (absolute paths are returned as is)."""
        p = Path(value).expanduser()
        return str(p if p.is_absolute() else Path(self.resolve("root")) / p)

    def resolve(self, key: str) -> str:
        """Actual path of a key (root/data/derived/results/hf_home/logs); environment > config."""
        raw = os.environ.get(PATH_ENV[key]) or getattr(self, key)
        if key == "derived" and not raw:
            return self.resolve("data")  # unset (None or empty) means the same place as data
        if key == "root":
            return str(Path(raw).expanduser())
        return self.under_root(raw)

    def as_dict(self) -> dict[str, str]:
        """Resolved paths of all keys (for the config.yaml snapshot and shell export)."""
        return {f.name: self.resolve(f.name) for f in fields(self)}


# ---- CLI / environment variables ---------------------------------------------


def add_path_args(ap: argparse.ArgumentParser) -> None:
    """Add the common output-path override options (shared by all scripts)."""
    g = ap.add_argument_group("output paths (default: paths: in the config)")
    g.add_argument("--root", default=None,
                   help="parent directory of all outputs")
    g.add_argument("--data-root", default=None,
                   help="location of prompts/activations/images (default: <root>/data)")
    g.add_argument("--derived-root", default=None,
                   help="location of qa/ and dataset/ written by 30/40 (default: same as --data-root)")
    g.add_argument("--results-root", default=None,
                   help="parent directory of experiment results (run dirs) (default: <root>/results)")
    g.add_argument("--hf-home", default=None, help="HF cache (default: <root>/hf_home)")


def apply_path_args(args: argparse.Namespace) -> None:
    """Write CLI-given output paths to environment variables (so that CLI > environment holds).

    Going through environment variables propagates them to child processes such as `accelerate launch`.
    """
    for key, dest in PATH_CLI.items():
        value = getattr(args, dest, None)
        if value:
            os.environ[PATH_ENV[key]] = str(Path(value).expanduser())
    # With only --data-root given, derived follows data ("default: same as --data-root").
    # A DAO_DERIVED_ROOT already exported from a config would otherwise survive, and 40 on a
    # different data_root would overwrite the previous source's dataset/.
    # Only the environment variable is removed, so an explicit derived in the config still applies.
    if getattr(args, "data_root", None) and not getattr(args, "derived_root", None):
        os.environ.pop(PATH_ENV["derived"], None)


def bootstrap(argv: list[str] | None = None) -> PathsConfig:
    """Pre-parse argv before heavy imports and fix the output-path environment variables, including HF_HOME.

    huggingface_hub reads HF_HOME at import time, so it must be set before importing transformers /
    diffusers. The main argparse has not run yet, so only `--config` and the path options are
    pre-parsed to apply the config's paths: (called from `configure_hf()`).

    Config loading errors are swallowed here (the main load_config reports them properly).
    """
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--config", default=None)
    add_path_args(ap)
    args, _ = ap.parse_known_args(sys.argv[1:] if argv is None else argv)
    apply_path_args(args)

    paths = PathsConfig()
    if args.config:
        try:
            from .config import load_config

            paths = load_config(args.config).paths
        except Exception:  # noqa: BLE001 - config errors are reported by the main code
            pass
    # HF_HOME is passed to child processes (accelerate etc.), so make it an absolute, CWD-independent path
    os.environ.setdefault("HF_HOME", str(Path(paths.resolve("hf_home")).resolve()))
    return paths


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        description="print output paths resolved from a config (for importing into a shell)"
    )
    ap.add_argument("--config", default=None, help="experiment config YAML (default: code defaults)")
    add_path_args(ap)
    ap.add_argument("--export", action="store_true",
                    help="print as shell export statements (import with eval \"$(...)\")")
    ap.add_argument("--get", default=None, choices=sorted(PATH_ENV),
                    help="print only the resolved path of the given key")
    args = ap.parse_args(argv)
    apply_path_args(args)

    paths = PathsConfig()
    if args.config:
        from .config import load_config

        paths = load_config(args.config).paths
    resolved = paths.as_dict()

    if args.get:
        print(resolved[args.get])
    elif args.export:
        for key, env in PATH_ENV.items():
            print(f"export {env}={shlex.quote(resolved[key])}")
    else:
        for key, value in resolved.items():
            print(f"{key}\t{value}")


if __name__ == "__main__":
    main()
