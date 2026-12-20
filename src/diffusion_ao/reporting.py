"""Experiment result management: creates run dirs results/<YYYYMMDD-HHMMSS>_<name>/ and
auto-generates summary.md.

summary.md only fills numbers into a fixed template; it contains no interpretation.
"""
from __future__ import annotations

import csv
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

from .io_retry import retry_mkdir, retry_write


def _git_commit() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5,
            cwd=Path(__file__).resolve().parent,
        ).stdout.strip() or "unknown"
    except Exception:
        return "unknown"


class ExperimentRun:
    """Run dir, artifacts, and summary of one experiment run.

    Example:
        run = ExperimentRun("train_l14_t6", config=cfg.to_dict(), results_root="results",
                            description="LoRA training on block-14/step-6 img activations")
        run.log_metric({"step": 10, "loss": 2.31})
        run.save_plot(fig, "loss_curve")
        run.add_result_table("held-out accuracy", rows=[{"timestep": 6, "accuracy": 0.71}, ...])
        run.finalize(dataset_note="train 1800 prompts")
    """

    def __init__(
        self,
        name: str,
        config: dict[str, Any] | None = None,
        results_root: str | Path = "results",
        description: str = "",
        existing_dir: str | Path | None = None,
    ) -> None:
        self.name = name
        self.description = description
        self.started_at = datetime.now()
        stamp = self.started_at.strftime("%Y%m%d-%H%M%S")
        # existing_dir: write into an existing run dir, e.g. to redo only the aggregation of a crashed run (config.yaml is kept)
        self.dir = Path(existing_dir) if existing_dir else Path(results_root) / f"{stamp}_{name}"
        # creation can fail transiently on network storage (e.g. gcsfuse)
        retry_mkdir(self.dir)
        retry_mkdir(self.dir / "plots")
        retry_mkdir(self.dir / "checkpoints")

        self._metric_files: dict[str, list[str]] = {}
        self._plots: list[tuple[str, str]] = []  # (relpath, caption)
        self._tables: list[tuple[str, list[dict[str, Any]]]] = []
        self._notes: dict[str, str] = {}

        meta = {
            "name": name,
            "description": description,
            "started_at": self.started_at.isoformat(timespec="seconds"),
            "command": " ".join(sys.argv),
            "git_commit": _git_commit(),
        }
        payload = {"_run": meta, **dict(config)} if config is not None else {"_run": meta}
        cfg_path = self.dir / "config.yaml"

        def _write_config() -> None:
            with open(cfg_path, "w", encoding="utf-8") as f:
                yaml.safe_dump(payload, f, allow_unicode=True, sort_keys=False)

        if not (existing_dir and cfg_path.exists()):
            retry_write(_write_config, cfg_path)
        self._meta = meta

    # ---- recording numbers and artifacts --------------------------------------

    @property
    def checkpoints_dir(self) -> Path:
        return self.dir / "checkpoints"

    def log_metric(self, row: dict[str, Any], filename: str = "metrics.csv") -> None:
        """Append one row of numbers to a CSV. Columns are fixed by the keys of the file's first write."""
        path = self.dir / filename
        if filename not in self._metric_files:
            self._metric_files[filename] = list(row.keys())

            def _write_header() -> None:
                with open(path, "w", newline="", encoding="utf-8") as f:
                    csv.DictWriter(f, fieldnames=self._metric_files[filename]).writeheader()

            retry_write(_write_header, path)

        def _append_row() -> None:
            with open(path, "a", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(
                    f, fieldnames=self._metric_files[filename], extrasaction="ignore"
                )
                writer.writerow(row)

        retry_write(_append_row, path)

    def resume_metric(self, filename: str, max_step: int) -> list[dict[str, str]]:
        """Read a resumed run's CSV and rewrite it keeping only rows with step <= max_step (returns those rows).

        Drops rows written past the resume point before a crash so appending can continue with the same columns.
        """
        path = self.dir / filename
        if not path.exists():
            return []
        with open(path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            fields = list(reader.fieldnames or [])
            rows = [r for r in reader if r.get("step") and int(float(r["step"])) <= max_step]
        if rows:
            self.write_metrics(rows, filename)
        elif fields:
            self._metric_files[filename] = fields
            retry_write(lambda: path.write_text(",".join(fields) + "\n", encoding="utf-8"), path)
        return rows

    def write_metrics(self, rows: list[dict[str, Any]], filename: str = "metrics.csv") -> None:
        """Write all rows to a CSV at once (on FUSE storage, per-row log_metric can take over 0.5 s per row).

        Columns are the keys of the first row. Overwrites anything written to the same filename via log_metric.
        """
        if not rows:
            return
        path = self.dir / filename
        self._metric_files[filename] = list(rows[0].keys())

        def _write() -> None:
            with open(path, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=self._metric_files[filename], extrasaction="ignore")
                w.writeheader()
                w.writerows(rows)

        retry_write(_write, path)

    def save_plot(self, fig, name: str, caption: str = "") -> Path:
        """Save a matplotlib Figure as PNG and register it for embedding in summary.md."""
        path = self.dir / "plots" / f"{name}.png"
        retry_write(lambda: fig.savefig(path, dpi=150, bbox_inches="tight"), path)
        self._plots.append((f"plots/{name}.png", caption or name))
        return path

    def add_result_table(self, title: str, rows: list[dict[str, Any]]) -> None:
        """Register a table for the results section of summary.md."""
        self._tables.append((title, rows))

    def add_note(self, key: str, value: str) -> None:
        """Register extra information (e.g. data size) for the overview section of summary.md."""
        self._notes[key] = value

    def save_json(self, obj: Any, filename: str) -> Path:
        path = self.dir / filename

        def _write() -> None:
            with open(path, "w", encoding="utf-8") as f:
                json.dump(obj, f, ensure_ascii=False, indent=2)

        retry_write(_write, path)
        return path

    # ---- summary.md generation ------------------------------------------------

    @staticmethod
    def _md_table(rows: list[dict[str, Any]]) -> str:
        if not rows:
            return "(no data)\n"
        cols = list(rows[0].keys())
        lines = ["| " + " | ".join(str(c) for c in cols) + " |",
                 "|" + "|".join("---" for _ in cols) + "|"]
        for r in rows:
            lines.append("| " + " | ".join(_fmt(r.get(c, "")) for c in cols) + " |")
        return "\n".join(lines) + "\n"

    def finalize(self, settings: dict[str, Any] | None = None) -> Path:
        """Generate summary.md. Only fills in numbers; contains no interpretation."""
        finished = datetime.now()
        lines: list[str] = []
        lines.append(f"# Experiment summary: {self.name}\n")
        lines.append("## What was run\n")
        lines.append(f"- **Experiment**: {self.name}")
        lines.append(f"- **Description**: {self.description or '(none)'}")
        lines.append(f"- **Started**: {self._meta['started_at']}")
        lines.append(f"- **Finished**: {finished.isoformat(timespec='seconds')}")
        lines.append(f"- **Command**: `{self._meta['command']}`")
        lines.append(f"- **Git commit**: `{self._meta['git_commit']}`")
        lines.append("- **Config snapshot**: [config.yaml](config.yaml)")
        for key, value in self._notes.items():
            lines.append(f"- **{key}**: {value}")
        lines.append("")
        if settings:
            lines.append("### Main settings\n")
            lines.append(self._md_table([{"setting": k, "value": v} for k, v in settings.items()]))
        lines.append("## Results per setting\n")
        if not self._tables and not self._metric_files:
            lines.append("(no numeric results)\n")
        for title, rows in self._tables:
            lines.append(f"### {title}\n")
            lines.append(self._md_table(rows))
        for filename in self._metric_files:
            lines.append(f"- Numeric data: [{filename}]({filename})")
        if self._metric_files:
            lines.append("")
        if self._plots:
            lines.append("## Plots\n")
            for relpath, caption in self._plots:
                lines.append(f"### {caption}\n")
                lines.append(f"![{caption}]({relpath})\n")
        path = self.dir / "summary.md"
        def _write_summary() -> None:
            with open(path, "w", encoding="utf-8") as f:
                f.write("\n".join(lines))

        retry_write(_write_summary, path)
        return path


def _fmt(v: Any) -> str:
    if v is None:
        return "-"  # metric absent from this row (in tables whose rows carry different metrics)
    if isinstance(v, float):
        return f"{v:.4g}"
    return str(v).replace("\n", " ")
