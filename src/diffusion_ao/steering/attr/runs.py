"""Shared logic for strength-sweep runs (e.g. 106): import 103's reference rows with absolute paths and, together with
the generated rows, write the manifest, collapse / aliasing checks and operating points."""
from __future__ import annotations

import json
from pathlib import Path

from ...io_retry import retry_write


def reference_rows(gen_mod, gen_run: Path, tasks, prompts: dict, set_name: str, directions: list[str]) -> list[dict]:
    """none / prompt / opposite rows of a 103 run (absolute image paths), restricted to the set's prompts and
    seeds."""
    names = {t.name for t in tasks}
    keep = {(t.name, x["id"], x["seed"]) for t in tasks for x in prompts[t.name][set_name]}
    rows = gen_mod.read_jsonl(Path(gen_run) / "manifest.jsonl")
    return [{**r, "image": str(Path(gen_run) / r["image"])} for r in rows
            if r["method"] in gen_mod.REFS and r["task"] in names and r["direction"] in directions
            and (r["task"], r["prompt_id"], r["seed"]) in keep]


def points_levels(points: dict | None, key: str, levels: list[float]) -> list[float]:
    """The dev operating point and the next strength above it (only the smallest strength if there is no
    operating point). All levels if points is None."""
    if points is None:
        return list(levels)
    op = (points.get(key) or {}).get("alpha")
    levels = sorted(levels)
    if op is None:
        return levels[:1]
    i = min(range(len(levels)), key=lambda j: abs(levels[j] - op))
    return levels[i:i + 2]


def finish(run, gen_mod, refs: list[dict], rows: list[dict], method: str) -> dict:
    """Write manifest.jsonl, checks.jsonl and operating_points.json and add summary tables. Returns the operating
    points."""
    from .aliasing import threshold_from_base

    allrows = refs + rows
    retry_write(lambda: (run.dir / "manifest.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in allrows), encoding="utf-8"),
        run.dir / "manifest.jsonl")
    checks = gen_mod.run_checks(run.dir, allrows)
    retry_write(lambda: (run.dir / "checks.jsonl").write_text(
        "".join(json.dumps(c, ensure_ascii=False) + "\n" for c in checks), encoding="utf-8"), run.dir / "checks.jsonl")
    cmap = {c["image"]: c for c in checks}
    thr = threshold_from_base([cmap[r["image"]]["grid_ratio"] for r in allrows if r["method"] == "none"
                               and r["image"] in cmap])
    ops, table = gen_mod.operating_points(allrows, cmap, thr)
    ops = {k: v for k, v in ops.items() if k.endswith(f"/{method}")}
    retry_write(lambda: (run.dir / "operating_points.json").write_text(
        json.dumps({"grid_threshold": thr, "margin": gen_mod.OP_MARGIN, "points": ops}, ensure_ascii=False, indent=1),
        encoding="utf-8"), run.dir / "operating_points.json")
    run.add_note("aliasing threshold", f"grid_ratio > {thr:.3f} (99th percentile on unsteered images)")
    run.add_result_table("Collapse-or-aliasing rate per strength", [r for r in table if r["method"] in (method, "none")])
    run.add_result_table("Operating points", [{"task/direction/method": k, **(v or {"alpha": "(no strength satisfies the rule)"})}
                                              for k, v in sorted(ops.items())])
    return ops


__all__ = ["finish", "points_levels", "reference_rows"]
