#!/usr/bin/env python
"""Steering success under matched image-change budgets (Tab. "Steering success rate under matched image-change budgets").

Reads the judge run of 104_attr_steer_eval.py on the ``dev`` set (strength sweep) and recomputes, per attribute, method and
strength, the success rate and the mean DreamSim distance to the unsteered image generated with the same prompt and noise.
Strength 0 (the unsteered images, DreamSim 0) is always a candidate. For each DreamSim budget tau, the strength with the
highest success rate among those whose mean DreamSim is <= tau is selected (ties: smaller DreamSim).

Success follows 104: the judge answers "yes" and the image is neither collapsed nor flagged for grid aliasing
(``--success judge`` counts the judge answer only). Several 104 runs may be given; for a method present in more than one
run, the later run wins.

usage:
    python analysis/steering_matched_budget.py --eval-run <104 dev run dir> [<104 dev run dir> ...] \\
        --attributes style_watercolor,... --out matched/
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml

REF = "none"


def rj(p: Path) -> list[dict]:
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def gen_dirs(run: Path) -> list[Path]:
    """Generation runs (103 / 106) passed to the 104 run (``--gen-run`` of its recorded command)."""
    cmd = yaml.safe_load(open(run / "config.yaml", encoding="utf-8"))["_run"]["command"]
    return [Path(x) for x in re.search(r"--gen-run (\S+)", cmd).group(1).split(",")]


def per_image(run: Path, attr: str, methods: tuple[str, ...], set_: str = "dev") -> dict[str, list[dict]]:
    """{method: [per-image rows]} with the judge answer, the collapse / aliasing flag and the preservation metrics.

    Same rules as 104: rows come from the manifests of the generation runs (reference rows once), the image key is
    <gen run dir>/<image>, checks come from every run's checks.jsonl, the aliasing threshold is that of the run holding
    the manifest row."""
    labels = {l["key"]: l for l in rj(run / "labels.jsonl")}
    pres = {p["key"]: p for p in rj(run / "preserve.jsonl") if "#" not in p["key"]}
    dirs = gen_dirs(run)
    checks, thr = {}, {}
    for d in dirs:
        for c in rj(d / "checks.jsonl"):
            checks[str(d / c["image"])] = c
        thr[str(d)] = json.load(open(d / "operating_points.json"))["grid_threshold"]
    out: dict[str, list[dict]] = defaultdict(list)
    seen = set()
    for d in dirs:
        for r in rj(d / "manifest.jsonl"):
            if r["method"] in (REF, "prompt"):
                rk = (r["set"], r["task"], r["direction"], r["prompt_id"], r["seed"], r["method"])
                if rk in seen:
                    continue
                seen.add(rk)
            if r["set"] != set_ or r["task"] != attr or r["direction"] != "add" or r["method"] not in (*methods, REF):
                continue
            k = str(d / r["image"])
            lab = labels.get(k)
            if lab is None:
                continue
            c = checks.get(k)
            flag = bool(c is not None and (c["collapsed"] or c["grid_ratio"] > thr[str(d)]))
            p = pres.get(k, {})
            out[r["method"]].append({"alpha": "" if r["alpha"] is None else f"{float(r['alpha']):g}",
                                     "judge": lab["target"] == "yes", "flag": flag,
                                     "ok": lab["target"] == "yes" and not flag,
                                     "lpips": p.get("lpips"), "dreamsim": p.get("dreamsim"), "clip": p.get("clip")})
    return out


def dev_curves(runs: list[Path], attr: str, methods: tuple[str, ...], success_key: str) -> list[dict]:
    by: dict[str, dict[str, list[dict]]] = {}
    none: list[dict] = []
    for run in runs:
        imgs = per_image(run, attr, methods)
        for m, v in imgs.items():
            if m == REF:
                none = none or v
                continue
            groups: dict[str, list[dict]] = defaultdict(list)
            for x in v:
                groups[x["alpha"]].append(x)
            by[m] = groups
    rows = []
    for m in methods:
        if m not in by:
            continue
        pts = [("0", none, True)] + sorted(((a, g, False) for a, g in by[m].items()), key=lambda t: float(t[0]))
        for a, g, is_ref in pts:
            n, k = len(g), sum(x[success_key] for x in g)
            lo, hi = wilson(k, n)

            def mean(key):
                vals = [x[key] for x in g if x[key] is not None]
                return float(np.mean(vals)) if vals else None
            rows.append({"attribute": attr, "method": m, "alpha": a, "n": n, "success": k / n if n else math.nan,
                         "ci_lo": lo, "ci_hi": hi, "judge_yes": float(np.mean([x["judge"] for x in g])) if g else math.nan,
                         "collapse_or_aliasing": float(np.mean([x["flag"] for x in g])) if g else math.nan,
                         "lpips": 0.0 if is_ref else mean("lpips"), "dreamsim": 0.0 if is_ref else mean("dreamsim"),
                         "clip": None if is_ref else mean("clip")})
    return rows


def matched(curves: list[dict], levels: list[float]) -> list[dict]:
    out = []
    for tau in levels:
        for (attr, m) in dict.fromkeys((r["attribute"], r["method"]) for r in curves):
            cand = [r for r in curves if r["attribute"] == attr and r["method"] == m
                    and r["dreamsim"] is not None and r["dreamsim"] <= tau + 1e-9]
            best = max(cand, key=lambda r: (r["success"], -r["dreamsim"]))
            out.append({"level": tau, **{k: best[k] for k in ("attribute", "method", "alpha", "n", "success", "ci_lo",
                                                              "ci_hi", "dreamsim")}})
    return out


def write_csv(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval-run", nargs="+", required=True, help="104 run dir(s) judged on the dev set")
    ap.add_argument("--attributes", required=True, help="comma-separated attribute (task) names")
    ap.add_argument("--methods", default="ao_lora,slider_all,vlm_lora")
    ap.add_argument("--levels", default="0.3,0.4,0.5", help="DreamSim budgets tau")
    ap.add_argument("--success", choices=["ok", "judge"], default="ok",
                    help="ok = judge yes and not collapsed / aliased (104's success_ok); judge = judge yes only")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    runs = [Path(r) for r in args.eval_run]
    methods = tuple(args.methods.split(","))
    levels = [float(x) for x in args.levels.split(",")]
    curves: list[dict] = []
    for attr in args.attributes.split(","):
        curves += dev_curves(runs, attr, methods, "ok" if args.success == "ok" else "judge")
    rows = matched(curves, levels)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "dev_curves.csv", curves)
    write_csv(out / "matched.csv", rows)
    print(f"{'tau':>4} {'method':<12} " + " ".join(f"{a[:10]:>10}" for a in args.attributes.split(",")) + f" {'mean':>6}")
    for tau in levels:
        for m in methods:
            vals = [next(r["success"] for r in rows if r["level"] == tau and r["method"] == m and r["attribute"] == a)
                    for a in args.attributes.split(",")]
            print(f"{tau:>4} {m:<12} " + " ".join(f"{v:>10.3f}" for v in vals) + f" {float(np.mean(vals)):>6.3f}")


if __name__ == "__main__":
    main()
