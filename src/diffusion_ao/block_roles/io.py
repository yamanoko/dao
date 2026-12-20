"""Per-item outputs in a run dir (per_prompt/ for prompts, per_pair/ for 97's pairs) and resuming.

Each result is three files: `<id>.csv` (long format), `<id>.npz` (arrays, optional) and `<id>.json` (metadata).
The json is written last and serves as the completion marker (items that crashed midway are redone on rerun).
Writes go to a temp file followed by rename; transient filesystem failures are absorbed by `io_retry`. The
directory name (`subdir`) and the id column name in CSV/json (`id_key`) are arguments (default per_prompt / prompt_id).
"""
from __future__ import annotations

import csv
import io
import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from ..io_retry import retry_mkdir, retry_write

PER_PROMPT = "per_prompt"


def per_prompt_dir(run_dir: str | Path, subdir: str = PER_PROMPT) -> Path:
    return Path(run_dir) / subdir


def _safe(pid: str) -> str:
    return pid.replace("/", "_").replace(":", "_")


def _atomic(path: Path, write) -> None:
    retry_mkdir(path.parent)
    tmp = path.with_name(path.name + ".tmp")

    def _w() -> None:
        write(tmp)
        os.replace(tmp, path)

    retry_write(_w, path)


def write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        rows = []
    cols: list[str] = []
    for r in rows:
        for k in r:
            if k not in cols:
                cols.append(k)

    def _w(tmp: Path) -> None:
        with open(tmp, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            for r in rows:
                w.writerow(r)

    _atomic(path, _w)


def write_npz(path: Path, arrays: dict[str, np.ndarray]) -> None:
    def _w(tmp: Path) -> None:
        buf = io.BytesIO()
        np.savez_compressed(buf, **arrays)
        with open(tmp, "wb") as f:
            f.write(buf.getvalue())

    _atomic(path, _w)


def write_json(path: Path, obj: Any) -> None:
    def _w(tmp: Path) -> None:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False, indent=1)

    _atomic(path, _w)


def save_prompt(run_dir: str | Path, pid: str, rows: list[dict[str, Any]], meta: dict[str, Any],
                arrays: dict[str, np.ndarray] | None = None, subdir: str = PER_PROMPT,
                id_key: str = "prompt_id") -> None:
    """Write one result (json last = completion marker; done_ids / load_meta read the id from the json's id_key)."""
    d = per_prompt_dir(run_dir, subdir)
    name = _safe(pid)
    write_rows(d / f"{name}.csv", [{id_key: pid, **r} for r in rows])
    if arrays:
        write_npz(d / f"{name}.npz", arrays)
    write_json(d / f"{name}.json", meta)


def done_ids(run_dir: str | Path, subdir: str = PER_PROMPT, id_key: str = "prompt_id") -> set[str]:
    """Ids that have a completion marker (json)."""
    d = per_prompt_dir(run_dir, subdir)
    if not d.is_dir():
        return set()
    out = set()
    for p in d.glob("*.json"):
        try:
            with open(p, encoding="utf-8") as f:
                out.add(str(json.load(f)[id_key]))
        except (OSError, json.JSONDecodeError, KeyError):
            continue
    return out


def load_meta(run_dir: str | Path, subdir: str = PER_PROMPT, id_key: str = "prompt_id") -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for p in sorted(per_prompt_dir(run_dir, subdir).glob("*.json")):
        with open(p, encoding="utf-8") as f:
            m = json.load(f)
        out[str(m[id_key])] = m
    return out


def load_rows(run_dir: str | Path, ids: set[str] | None = None, subdir: str = PER_PROMPT,
              id_key: str = "prompt_id") -> list[dict[str, str]]:
    """Concatenate CSV rows of completed items (restricted to ids if given)."""
    done = done_ids(run_dir, subdir, id_key) if ids is None else ids
    rows: list[dict[str, str]] = []
    d = per_prompt_dir(run_dir, subdir)
    for pid in sorted(done):
        p = d / f"{_safe(pid)}.csv"
        if not p.exists():
            continue
        with open(p, encoding="utf-8", newline="") as f:
            rows += list(csv.DictReader(f))
    return rows


def load_arrays(run_dir: str | Path, pid: str, subdir: str = PER_PROMPT) -> dict[str, np.ndarray] | None:
    p = per_prompt_dir(run_dir, subdir) / f"{_safe(pid)}.npz"
    if not p.exists():
        return None
    with np.load(p) as z:
        return {k: z[k] for k in z.files}


__all__ = ["PER_PROMPT", "done_ids", "load_arrays", "load_meta", "load_rows", "per_prompt_dir", "save_prompt",
           "write_json", "write_npz", "write_rows"]
