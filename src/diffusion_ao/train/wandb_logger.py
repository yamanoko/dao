"""Logging training progress to Weights & Biases (`training.wandb`).

Design:
- The local run dir (`ExperimentRun`) is the source of truth. wandb is a **copy**, receiving the
  same values at the same steps (`metrics.csv` <-> `train/*`, `val_metrics.csv` <-> `val/*`).
- Only the main process owns a run (processes do not each create a run in distributed training).
- `wandb` is imported lazily. When disabled it is not even imported, so behavior without wandb
  installed or in offline tests is unchanged.
- Logging never stops training. An init failure (no key, no network) warns and disables logging;
  later `log` calls are no-ops.
- wandb's local files (`wandb/` directory) are placed under the run dir, so offline runs can be
  uploaded later with `wandb sync <run dir>/wandb/offline-run-*`.
"""
from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

from ..api.clients import load_api_key
from ..config import WandbConfig

logger = logging.getLogger(__name__)

_MODES = ("online", "offline", "disabled")


def _configure_api_key(keys_path: str | Path = "configs/api_keys.json") -> bool:
    """Provide `WANDB_API_KEY` from api_keys.json / environment variables. True if found."""
    if os.environ.get("WANDB_API_KEY"):
        return True
    try:
        os.environ["WANDB_API_KEY"] = load_api_key("wandb", keys_path)
        return True
    except RuntimeError:
        return False


class WandbLogger:
    """Thin wrapper managing a wandb run according to `training.wandb`.

    Usage (trainer.py):
        wb = WandbLogger.start(cfg.training.wandb, run_name=..., run_dir=..., config=cfg.to_dict())
        wb.log({"loss": ...}, step=step)
        wb.log_image("loss_curve", path)
        wb.summary({"final_loss": ...})
        wb.finish()
    When disabled, all methods are no-ops (`wb.enabled` is False).
    """

    def __init__(self, run: Any | None = None, wandb_module: Any | None = None) -> None:
        self._run = run
        self._wandb = wandb_module

    @property
    def enabled(self) -> bool:
        return self._run is not None

    @property
    def url(self) -> str | None:
        if self._run is None:
            return None
        return getattr(self._run, "url", None)

    # ---- creation -------------------------------------------------------------

    @classmethod
    def start(
        cls,
        wcfg: WandbConfig,
        run_name: str,
        run_dir: str | Path,
        config: dict[str, Any] | None = None,
        group: str | None = None,
        notes: str | None = None,
        tags: list[str] | None = None,
        keys_path: str | Path = "configs/api_keys.json",
    ) -> "WandbLogger":
        """Start a run according to the settings. Returns a no-op logger if disabled or on failure."""
        if not wcfg.enabled or wcfg.mode == "disabled":
            return cls()
        if wcfg.mode not in _MODES:
            raise ValueError(f"training.wandb.mode must be one of {_MODES}: {wcfg.mode!r}")
        try:
            import wandb
        except ImportError:
            logger.warning("wandb is not installed; skipping logging of training progress"
                           " (install with uv sync)")
            return cls()

        mode = wcfg.mode
        if mode == "online" and not _configure_api_key(keys_path):
            logger.warning(
                "wandb API key not found; logging offline"
                " (set 'wandb' in configs/api_keys.json or WANDB_API_KEY;"
                " upload later with `wandb sync %s/wandb/offline-run-*`)", run_dir,
            )
            mode = "offline"

        try:
            run = wandb.init(
                project=wcfg.project,
                entity=wcfg.entity,
                name=run_name,
                group=group or wcfg.group,
                tags=list(wcfg.tags) + list(tags or []),
                notes=notes if notes is not None else wcfg.notes,
                config=config,
                dir=str(run_dir),
                mode=mode,
                reinit=True,
            )
        except Exception as e:  # e.g. no network; never stop training
            logger.warning("wandb.init failed; disabling logging: %s", e)
            return cls()
        logger.info("wandb run: %s (project=%s mode=%s)%s",
                    run_name, wcfg.project, mode,
                    f" -> {run.url}" if getattr(run, "url", None) else "")
        return cls(run, wandb)

    # ---- logging --------------------------------------------------------------

    def define_metrics(self) -> None:
        """Use `step` (optimizer step) as the x-axis for all metrics."""
        if self._run is None:
            return
        try:
            self._wandb.define_metric("step")
            self._wandb.define_metric("*", step_metric="step")
        except Exception as e:
            logger.debug("wandb.define_metric failed (ignored): %s", e)

    def log(self, metrics: dict[str, Any], step: int) -> None:
        """Log the values for one step. The `step` key is included and used as the x-axis."""
        if self._run is None:
            return
        try:
            self._run.log({"step": step, **metrics}, step=step)
        except Exception as e:
            logger.warning("wandb.log failed (ignored): %s", e)

    def log_image(self, key: str, path: str | Path, caption: str = "") -> None:
        """Log a PNG already saved in the run dir (loss curve, etc.)."""
        if self._run is None:
            return
        try:
            self._run.log({key: self._wandb.Image(str(path), caption=caption or key)})
        except Exception as e:
            logger.warning("wandb image upload failed (ignored): %s", e)

    def summary(self, values: dict[str, Any]) -> None:
        """Update the run summary (final / aggregate values)."""
        if self._run is None:
            return
        try:
            for k, v in values.items():
                self._run.summary[k] = v
        except Exception as e:
            logger.warning("wandb summary update failed (ignored): %s", e)

    def finish(self, exit_code: int = 0) -> None:
        if self._run is None:
            return
        try:
            self._run.finish(exit_code=exit_code)
        except Exception as e:
            logger.warning("wandb.finish failed (ignored): %s", e)
        finally:
            self._run = None
