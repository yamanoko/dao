#!/usr/bin/env python
"""[GPU] 103: generation for global-attribute steering, collapse / aliasing checks and operating points.

For a set (`--set dev|eval`) of the 101 run (`--prepare-run`), generate images for direction (`--directions add,cancel`)
x task x method x strength.
- Reference rows: none (no steering; for cancel, the prompt with the positive phrase), prompt (add: prompt with the
  positive phrase; cancel: positive phrase as the negative prompt), and for cancel opposite (prompt with the negative
  phrase; reference for the collapse check).
- Vector rows: for each method in `--vectors-run` (checkpoints/vectors.pt, e.g. from 107), add
  delta = sign * alpha * s * u to the image tokens of block inject_layer at every step. Keys `<method>@<direction>`
  push toward that direction (sign +); plain `<method>` keys use + for add and - for cancel. `--inject norm` restores
  the token norm after adding (default: steering_attr.inject_mode).
- `--alphas-from <dev 103 run>`: per task x direction, use the operating-point alpha of `--alpha-method`
  (default ao_opt) in that run as the strength of every method (eval). Without an operating point, the smallest dev
  alpha. With `--alpha-select success_ok` (or steering_attr.opt.alpha_select), use instead the alpha with the
  highest success_ok in the dev 104 run (`--alpha-eval-run`; ties go to the smaller alpha).
- Methods in steering_attr.variants (107's checkpoints/steerers.json: LoRA, multi-block delta): load a steerer per
  (task, method, direction) and generate with a per-row multiplier (LoRA: gamma itself; delta: gamma / rho).
  Strength lists are per kind (`--lora-alphas`, `--multi-alphas`; default steering_attr.lora.gammas, multi.gammas).
  With `--alphas-from`, each kind uses the dev alpha of its reference method (`--lora-alpha-method`,
  `--multi-alpha-method`). With `--alpha-per-method`, each variants method uses its own dev alpha. Methods listed in
  `--own-alpha-methods` (e.g. diffmean, vector methods included) also use their own dev alpha.
  `--alpha-max-dreamsim D`: when selecting by success_ok, restrict to alphas whose mean dev DreamSim (104's
  preserve.jsonl) is <= D (otherwise the alpha with the lowest mean).
- `--reuse-run <103 run>`: images in that run's manifest (same relative path) are not regenerated; the manifest
  image field holds their absolute path (only methods whose gamma changed are regenerated; 104 and the 103 checks
  read d / image, so absolute paths work).
Finally, write grid_ratio (patch-grid stripes) and the collapse check (references: none and prompt / opposite) of
every image to checks.jsonl, and for dev write per-method operating points (largest alpha whose collapse-or-aliasing
rate is within none + OP_MARGIN) to operating_points.json.
Images: run dir images/<set>/<direction>/<task>/<method>/<alpha>/<id>_<seed>.png; rows: manifest.jsonl
(`--resume` continues).

Example:
    python scripts/103_attr_steer_generate.py --config configs/steering.yaml --prepare-run <101> \\
        --vectors-run <vectors run> --set dev
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import logging
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from diffusion_ao.api.clients import configure_hf

configure_hf()

import numpy as np
import torch

from diffusion_ao.config import load_config
from diffusion_ao.io_retry import retry_mkdir, retry_write
from diffusion_ao.paths import add_path_args, apply_path_args
from diffusion_ao.reporting import ExperimentRun

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

REFS = ("none", "prompt", "opposite")
#: Operating-point rule: largest alpha whose collapse-or-aliasing rate is within the none rate + this value
OP_MARGIN = 0.07      # with 32 images per cell, allows 2 more than none (0.02 would fail on a single chance image)


def _prep():
    """Loader functions of 101 (load_backend etc.). Tests put a stub in sys.modules["attr_steer_prep101"]."""
    if "attr_steer_prep101" in sys.modules:
        return sys.modules["attr_steer_prep101"]
    spec = importlib.util.spec_from_file_location("attr_steer_prep101",
                                                  Path(__file__).with_name("101_attr_steer_prepare.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    sys.modules["attr_steer_prep101"] = mod
    return mod


def alpha_tag(a: float | None) -> str:
    return "-" if a is None else f"a{a:g}"


def plan_rows(tasks, prompts: dict, set_name: str, directions: list[str], methods: list[str],
              alphas) -> list[dict]:
    """alphas: a list shared by all tasks / directions, {(task, direction): list} (`--alphas-from`), or a function
    (method, task, direction) -> list (when strengths differ per method kind). Only the task's directions are used."""
    from diffusion_ao.steering.attr.tasks import subject_of

    rows = []
    for d in directions:
        for t in tasks:
            if d not in t.directions:
                continue
            for x in prompts[t.name][set_name]:
                base = {"task": t.name, "direction": d, "set": set_name, "prompt_id": x["id"], "seed": x["seed"],
                        "source": x.get("source"), "base_text": x["text"], **subject_of(x)}
                text = t.base_text(x, d)
                if d == "add":
                    rows.append({**base, "method": "none", "alpha": None, "text": text, "neg_text": None})
                    rows.append({**base, "method": "prompt", "alpha": None, "text": t.pos_of(x), "neg_text": None})
                else:
                    rows.append({**base, "method": "none", "alpha": None, "text": text, "neg_text": None})
                    rows.append({**base, "method": "prompt", "alpha": None, "text": text,
                                 "neg_text": t.cancel_negative_prompt()})
                    rows.append({**base, "method": "opposite", "alpha": None, "text": t.neg_of(x), "neg_text": None})
                for m in methods:
                    levels = (alphas(m, t.name, d) if callable(alphas)
                              else alphas.get((t.name, d), []) if isinstance(alphas, dict) else alphas)
                    for a in levels:
                        rows.append({**base, "method": m, "alpha": float(a), "text": text, "neg_text": None})
    for r in rows:
        r["image"] = (f"images/{r['set']}/{r['direction']}/{r['task']}/{r['method']}/{alpha_tag(r['alpha'])}/"
                      f"{r['prompt_id']}_{r['seed']}.png")
    return rows


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def append_jsonl(path: Path, rows: list[dict]) -> None:
    def _w():
        with open(path, "a", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    retry_write(_w, path)


def run_checks(run_dir: Path, rows: list[dict], workers: int = 16) -> list[dict]:
    """grid_ratio and collapse check of every image (references: none and prompt / opposite of the same group)."""
    from concurrent.futures import ThreadPoolExecutor

    from PIL import Image

    from diffusion_ao.steering.attr.aliasing import collapse_check, grid_ratio

    groups: dict[tuple, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        groups[(r["set"], r["direction"], r["task"], r["prompt_id"], r["seed"])][r["method"]].append(r)

    def one(item):
        key, by = item
        try:
            ref_names = ("none", "prompt") if key[1] == "add" else ("none", "opposite")
            refs = [Image.open(run_dir / by[n][0]["image"]).convert("RGB") for n in ref_names if by.get(n)]
            out = []
            for rs in by.values():
                for r in rs:
                    im = Image.open(run_dir / r["image"]).convert("RGB")
                    out.append({"image": r["image"], "grid_ratio": grid_ratio(im), **collapse_check(im, refs)})
            return out
        except OSError as e:
            logger.warning("Cannot read images for the check %s: %s", key, e)
            return []

    with ThreadPoolExecutor(workers) as ex:
        return [c for cs in ex.map(one, groups.items()) for c in cs]


def operating_points(rows: list[dict], checks: dict[str, dict], thr: float) -> tuple[dict, list[dict]]:
    """Per-method operating points on dev, and a table of collapse / aliasing rates per strength."""
    acc: dict[tuple, list[bool]] = defaultdict(list)
    for r in rows:
        c = checks.get(r["image"])
        if c is None:
            continue
        flag = bool(c["collapsed"] or c["grid_ratio"] > thr)
        acc[(r["task"], r["direction"], r["method"], r["alpha"])].append(flag)
    table, ops = [], {}
    for (task, d, m, a), fl in sorted(acc.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2], kv[0][3] or 0)):
        table.append({"task": task, "direction": d, "method": m, "alpha": a if a is not None else "-", "images": len(fl),
                      "collapse-or-aliasing rate": round(float(np.mean(fl)), 3)})
    # Walk alphas in increasing order; the operating point is the one before the first alpha that breaks the rule
    # (so a large alpha that passes by chance is not picked)
    by_method: dict[tuple, list[tuple[float, list[bool]]]] = defaultdict(list)
    for (task, d, m, a), fl in acc.items():
        if a is not None:
            by_method[(task, d, m)].append((a, fl))
    for (task, d, m), items in by_method.items():
        base = acc.get((task, d, "none", None))
        if base is None:
            continue
        b = float(np.mean(base))
        op = None
        for a, fl in sorted(items):
            r = float(np.mean(fl))
            if r > b + OP_MARGIN:
                break
            op = {"alpha": a, "rate": round(r, 3), "none_rate": round(b, 3)}
        ops[f"{task}/{d}/{m}"] = op
    return ops, table


def reuse_rows(rows: list[dict], old_dir: Path, man: Path) -> tuple[list[dict], int]:
    """Rows whose image (same relative path) is in old_dir's manifest get its absolute path, and are written to man
    if not there yet.

    Returns the rewritten rows and the number of reused rows. Only the remaining rows (relative paths) are generated.
    """
    old = {r["image"] for r in read_jsonl(old_dir / "manifest.jsonl")}
    out = [{**r, "image": str(old_dir / r["image"])} if r["image"] in old else r for r in rows]
    reused = [r for r, r0 in zip(out, rows) if r0["image"] in old]
    have = {r["image"] for r in read_jsonl(man)}
    new_rows = [r for r in reused if r["image"] not in have]
    if new_rows:
        append_jsonl(man, new_rows)
    return out, len(reused)


def mean_dreamsim(eval_run: Path, dev_run: Path, method: str) -> dict[tuple[str, str, float], float]:
    """Mean DreamSim per (task, direction, alpha) of method, from the dev 104 run's preserve.jsonl and the dev 103
    run's manifest.

    preserve.jsonl keys are the run dir passed to 104 + image, so they are matched on the part after "/images/"
    (the manifest image).
    """
    ds: dict[str, float] = {}
    for m in read_jsonl(eval_run / "preserve.jsonl"):
        k = str(m["key"])
        if "#" not in k and "/images/" in k and m.get("dreamsim") is not None:
            ds["images/" + k.split("/images/", 1)[1]] = float(m["dreamsim"])
    acc: dict[tuple[str, str, float], list[float]] = defaultdict(list)
    for r in read_jsonl(dev_run / "manifest.jsonl"):
        if r["method"] == method and r["alpha"] is not None and r["image"] in ds:
            acc[(r["task"], r["direction"], float(r["alpha"]))].append(ds[r["image"]])
    return {k: float(np.mean(v)) for k, v in acc.items()}


def best_success_ok(eval_run: Path, method: str, dreamsim: dict[tuple[str, str, float], float] | None = None,
                    max_dreamsim: float | None = None) -> dict[tuple[str, str], dict]:
    """Per task x direction, the alpha with the highest success_ok of method in the dev 104 run's metrics.csv
    (ties go to the smaller alpha).

    With max_dreamsim, restrict to alphas whose mean DreamSim (dreamsim) is <= max_dreamsim. If every alpha exceeds
    it, return the alpha with the lowest mean (capped=False). Alphas without DreamSim count as exceeding the cap.
    """
    with open(eval_run / "metrics.csv", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["method"] == method and r["alpha"] not in ("", None)
                and r.get("set", "dev") == "dev"]
    by: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in rows:
        by[(r["task"], r["direction"])].append(r)
    best: dict[tuple[str, str], dict] = {}
    for k, rs in by.items():
        rs = sorted(rs, key=lambda r: float(r["alpha"]))
        if max_dreamsim is not None:
            dsv = {float(r["alpha"]): (dreamsim or {}).get((*k, float(r["alpha"]))) for r in rs}
            ok = [r for r in rs if dsv[float(r["alpha"])] is not None and dsv[float(r["alpha"])] <= max_dreamsim]
            if not ok:
                have = [r for r in rs if dsv[float(r["alpha"])] is not None]
                r = min(have, key=lambda r: dsv[float(r["alpha"])]) if have else rs[0]
                best[k] = {"alpha": float(r["alpha"]), "success_ok": float(r["success_ok"]),
                           "dreamsim": dsv[float(r["alpha"])], "capped": False}
                continue
            rs = ok
        for r in rs:
            s = float(r["success_ok"])
            if k not in best or s > best[k]["success_ok"]:
                best[k] = {"alpha": float(r["alpha"]), "success_ok": s}
                if max_dreamsim is not None:
                    best[k].update(dreamsim=dsv[float(r["alpha"])], capped=True)
    return best


def own_alpha_methods(methods: list[str], variants, per_method: bool, extra: str | None) -> list[str]:
    """Methods that use their own dev alpha with --alphas-from: variants methods if `--alpha-per-method`, plus methods
    in `--own-alpha-methods` (vector methods allowed). Other methods use the alpha of their kind's reference method."""
    own = [m for m in methods if m in variants] if per_method else []
    return own + [m for m in (extra or "").split(",") if m in methods and m not in own]


def alphas_from(dev_run: Path, method: str, tasks, directions: list[str], select: str = "rule",
                eval_run: Path | None = None, max_dreamsim: float | None = None) -> tuple[dict, list[dict]]:
    """alpha per task x direction from a dev run, and a record of how it was chosen.

    select == rule: the 103 operating point; success_ok: the alpha with the highest success_ok in the dev 104 run
    (eval_run; among alphas with mean DreamSim <= max_dreamsim if given). Fallback: the smallest dev alpha.
    """
    ops = json.loads((dev_run / "operating_points.json").read_text(encoding="utf-8"))["points"]
    dev_alphas = sorted({r["alpha"] for r in read_jsonl(dev_run / "manifest.jsonl")
                         if r["method"] == method and r["alpha"] is not None})
    if select == "success_ok":
        if eval_run is None:
            raise SystemExit("alpha_select is success_ok but no dev 104 run (--alpha-eval-run) was given")
        ds = mean_dreamsim(eval_run, dev_run, method) if max_dreamsim is not None else None
        best = best_success_ok(eval_run, method, ds, max_dreamsim)
    out, used = {}, []
    for t in tasks:
        for d in t.dirs(directions):
            if select == "success_ok" and (t.name, d) in best:
                b = best[(t.name, d)]
                a, how = b["alpha"], f"max success_ok of {method} in dev 104 ({b['success_ok']:.3f})"
                if max_dreamsim is not None:
                    how = (f"max success_ok of {method} in dev 104 among alphas with mean DreamSim <= {max_dreamsim}"
                           f" ({b['success_ok']:.3f}, DreamSim {b['dreamsim']:.3f})" if b["capped"] else
                           f"every alpha of {method} in dev 104 has mean DreamSim > {max_dreamsim} -> lowest mean"
                           f" (DreamSim {b['dreamsim'] if b['dreamsim'] is not None else float('nan'):.3f}, "
                           f"success_ok {b['success_ok']:.3f})")
            else:
                op = (ops.get(f"{t.name}/{d}/{method}") or {}).get("alpha")
                if op is None and not dev_alphas:
                    raise SystemExit(f"{dev_run} has no rows for {method}")
                a = float(op) if op is not None else dev_alphas[0]
                how = f"dev operating point of {method}" if op is not None else "no operating point -> smallest dev alpha"
                if select == "success_ok":
                    how = f"no rows in 104 -> {how}"
            out[(t.name, d)] = [a]
            used.append({"task": t.name, "direction": d, "alpha": a, "how": how})
    return out, used


def main() -> None:
    from diffusion_ao.steering.attr.aliasing import threshold_from_base
    from diffusion_ao.steering.attr.tasks import parse_tasks
    from diffusion_ao.steering.attr.vectors import RowDeltaInjector, generate_images, pick_vector

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--prepare-run", required=True)
    ap.add_argument("--vectors-run", required=True, help="Vector run dir(s) with checkpoints/vectors.pt (comma-separated)")
    ap.add_argument("--set", choices=["dev", "eval"], default="dev")
    ap.add_argument("--directions", default="add,cancel")
    ap.add_argument("--tasks", default=None)
    ap.add_argument("--methods", default="ao,ao_untrained,diffmean,random")
    ap.add_argument("--alphas", default=None, help="Comma-separated (default: steering_attr.alphas)")
    ap.add_argument("--alphas-from", default=None, help="dev 103 run (its operating-point alpha is used for all methods)")
    ap.add_argument("--alpha-method", default="ao_opt", help="Method whose operating point is read with --alphas-from")
    ap.add_argument("--alpha-select", choices=["rule", "success_ok"], default=None,
                    help="How --alphas-from selects alpha (default: steering_attr.opt.alpha_select)")
    ap.add_argument("--alpha-eval-run", default=None,
                    help="dev 104 run used for success_ok (default: steering_attr.opt.alpha_eval_run)")
    ap.add_argument("--inject", choices=["add", "norm"], default=None, help="Default: steering_attr.inject_mode")
    ap.add_argument("--lora-alphas", default=None, help="Multipliers for LoRA methods (default: steering_attr.lora.gammas)")
    ap.add_argument("--multi-alphas", default=None, help="gamma for multi-block delta methods (default: steering_attr.multi.gammas)")
    ap.add_argument("--lora-alpha-method", default="ao_lora", help="Method whose alpha is used for LoRA methods with --alphas-from")
    ap.add_argument("--multi-alpha-method", default="ao_mdelta", help="Method whose alpha is used for multi-block delta methods with --alphas-from")
    ap.add_argument("--alpha-per-method", action="store_true",
                    help="With --alphas-from, LoRA / multi-block delta methods use their own dev alpha (not the reference method's)")
    ap.add_argument("--own-alpha-methods", default=None,
                    help="Methods that use their own dev alpha with --alphas-from (comma-separated; vector methods allowed, e.g. diffmean)")
    ap.add_argument("--alpha-max-dreamsim", type=float, default=None,
                    help="When selecting by success_ok, restrict to alphas with mean dev DreamSim <= this (to match preservation)")
    ap.add_argument("--reuse-run", default=None, help="Existing 103 run (images with the same relative path are reused, not generated)")
    ap.add_argument("--limit", type=int, default=None, help="Reduced run: number of prompts per task")
    ap.add_argument("--resume", default=None)
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--emit-run-dir", default=None)
    ap.add_argument("--device", default="cuda")
    add_path_args(ap)
    args = ap.parse_args()
    apply_path_args(args)

    prep = _prep()
    cfg = load_config(args.config)
    sa = cfg.steering_attr
    pdir, vdir = Path(args.prepare_run), Path(args.vectors_run.split(",")[0])
    prompts = json.loads((pdir / "prompts.json").read_text(encoding="utf-8"))
    scale = json.loads((pdir / "scale.json").read_text(encoding="utf-8"))["scale"]
    vecs: dict[str, dict] = {}
    for vd in [Path(x) for x in args.vectors_run.split(",") if x.strip()]:      # merge several vector runs
        for name, d in torch.load(vd / "checkpoints" / "vectors.pt").items():
            vecs.setdefault(name, {}).update(d)
    from diffusion_ao.steering.attr.steer import generate_with_steerer, load_steerer, read_steerers

    steers = read_steerers([x for x in args.vectors_run.split(",") if x.strip()])
    variants = dict(sa.variants)
    tasks = [t for t in parse_tasks(sa.tasks, args.tasks.split(",") if args.tasks else None) if t.name in prompts]
    methods = [m for m in args.methods.split(",") if m]
    directions = [d for d in args.directions.split(",") if d]

    def family(m: str) -> str:
        return variants[m]["kind"] if m in variants else "vec"

    def available(m: str, task: str, d: str) -> bool:
        if m in variants:
            return f"{m}@{d}" in steers.get(task, {})
        return pick_vector(vecs.get(task, {}), m, d) is not None

    missing = {(t.name, d): [m for m in methods if not available(m, t.name, d)] for t in tasks for d in t.dirs(directions)}
    for (name, d), miss in missing.items():
        if miss:
            logger.error("Vector runs lack [%s/%s] %s; skipping rows of those methods", name, d, miss)
    alphas_used = None
    alpha_select = args.alpha_select or sa.opt.alpha_select
    alpha_eval_run = args.alpha_eval_run or sa.opt.alpha_eval_run
    fams = {family(m) for m in methods}
    base = {"vec": args.alpha_method, "lora": args.lora_alpha_method, "delta": args.multi_alpha_method}
    own: list[str] = []
    if args.alphas_from:
        by_fam, alphas_used = {}, []
        own = own_alpha_methods(methods, variants, args.alpha_per_method, args.own_alpha_methods)
        for f in sorted({family(m) for m in methods if m not in own}):
            by_fam[f], used = alphas_from(Path(args.alphas_from), base[f], tasks, directions, alpha_select,
                                          Path(alpha_eval_run) if alpha_eval_run else None, args.alpha_max_dreamsim)
            alphas_used += used if fams == {"vec"} else [{"kind": f, "reference method": base[f], **u} for u in used]
        for m in own:                                             # per-method alpha (by_fam key is the method name)
            by_fam[m], used = alphas_from(Path(args.alphas_from), m, tasks, directions, alpha_select,
                                          Path(alpha_eval_run) if alpha_eval_run else None, args.alpha_max_dreamsim)
            alphas_used += [{"kind": family(m), "reference method": m, **u} for u in used]
    else:
        by_fam = {"vec": [float(a) for a in args.alphas.split(",")] if args.alphas else list(sa.alphas),
                  "lora": [float(a) for a in args.lora_alphas.split(",")] if args.lora_alphas else list(sa.lora.gammas),
                  "delta": [float(a) for a in args.multi_alphas.split(",")] if args.multi_alphas else list(sa.multi.gammas)}
    if fams == {"vec"} and not own:
        alphas = by_fam["vec"]                                    # a plain list or dict of strengths
    else:
        def alphas(m: str, task: str, d: str) -> list[float]:
            a = by_fam[m] if m in by_fam else by_fam[family(m)]
            return a.get((task, d), []) if isinstance(a, dict) else a
    inject_mode = args.inject or sa.inject_mode
    if args.limit:
        prompts = {k: {s: v[:args.limit] for s, v in d.items()} for k, d in prompts.items()}
    run = ExperimentRun(name=f"attr_steer_gen_{args.set}_{args.run_name or cfg.run_name}", config=cfg.to_dict(),
                        results_root=cfg.results_root, existing_dir=args.resume,
                        description=f"Global-attribute steering generation ({args.set}, directions {directions}, tasks {[t.name for t in tasks]}, "
                                    f"methods {methods}, alpha {(alphas if not callable(alphas) else by_fam) if alphas_used is None else '(from dev)'}, "
                                    f"inject {inject_mode})")
    if args.emit_run_dir:
        Path(args.emit_run_dir).write_text(f"{run.dir}\n", encoding="utf-8")
    rows = [r for r in plan_rows(tasks, prompts, args.set, directions, methods, alphas)
            if r["method"] not in missing.get((r["task"], r["direction"]), [])]
    man = run.dir / "manifest.jsonl"
    if args.reuse_run:                                            # point to images of an existing run by absolute path (not generated)
        old_dir = Path(args.reuse_run)
        rows, n_reused = reuse_rows(rows, old_dir, man)
        logger.info("Reusing images from %s: %d", old_dir, n_reused)
        run.add_note("Reused images", f"{n_reused} from {old_dir} (manifest image is an absolute path)")
    done = {r["image"] for r in read_jsonl(man)}
    todo = [r for r in rows if r["image"] not in done]
    logger.info("Generating %d images (%d already done)", len(todo), len(rows) - len(todo))

    t0 = time.time()
    if todo:
        texts = [r["text"] for r in todo] + [r["neg_text"] for r in todo if r["neg_text"]]
        backend = prep.load_backend(cfg, texts, args.device)
        from diffusion_ao.dm.ops import hidden_dim

        dim = hidden_dim(backend.transformer)
        inj = RowDeltaInjector(backend.transformer, sa.inject_layer, norm_preserve=inject_mode == "norm")
        # variants rows are generated with a steerer loaded per (task, method, direction); other rows use the injector
        groups: dict[tuple, list[dict]] = {}
        for r in todo:
            groups.setdefault((r["task"], r["method"], r["direction"]) if r["method"] in variants else None, []).append(r)
        n_done = 0

        def save_chunk(chunk, ims):
            nonlocal n_done
            for r, im in zip(chunk, ims):
                p = run.dir / r["image"]
                retry_mkdir(p.parent)
                retry_write(lambda im=im, p=p: im.save(p), p)
            append_jsonl(man, chunk)
            n_done += len(chunk)

        try:
            for key, grows in groups.items():
                if key is None:
                    continue
                task, m, d = key
                ent = steers[task][f"{m}@{d}"]
                st = load_steerer(backend.transformer, ent, ent["run_dir"])
                try:
                    for i in range(0, len(grows), sa.batch_size):
                        chunk = grows[i:i + sa.batch_size]
                        ims = generate_with_steerer(backend, st, [r["text"] for r in chunk], [r["seed"] for r in chunk],
                                                    [st.gen_scale(r["alpha"]) for r in chunk],
                                                    [r["neg_text"] for r in chunk])
                        save_chunk(chunk, ims)
                finally:
                    st.close()
                logger.info("[103] %s/%s/%s %d images (total %d/%d, %.0f s)", task, m, d, len(grows), n_done, len(todo),
                            time.time() - t0)
            todo = groups.get(None, [])
            for i in range(0, len(todo), sa.batch_size):
                chunk = todo[i:i + sa.batch_size]
                deltas = torch.zeros(len(chunk), dim)
                for j, r in enumerate(chunk):
                    if r["alpha"] is not None:
                        vec, sign = pick_vector(vecs[r["task"]], r["method"], r["direction"])
                        deltas[j] = sign * r["alpha"] * scale[r["task"]] * vec.float()
                ims = generate_images(backend, inj, [r["text"] for r in chunk], [r["seed"] for r in chunk],
                                      deltas if bool(deltas.abs().sum() > 0) else None,
                                      [r["neg_text"] for r in chunk])
                save_chunk(chunk, ims)
                if (i // sa.batch_size) % 25 == 0:
                    el = time.time() - t0
                    logger.info("[103] %d/%d images %.0f s (ETA %.0f min)", i + len(chunk), len(todo), el,
                                el / (i + len(chunk)) * (len(todo) - i - len(chunk)) / 60)
        finally:
            inj.close()
        del backend
        torch.cuda.empty_cache()

    rows = read_jsonl(man)
    tc = time.time()
    checks = run_checks(run.dir, rows)
    retry_write(lambda: (run.dir / "checks.jsonl").write_text(
        "".join(json.dumps(c, ensure_ascii=False) + "\n" for c in checks), encoding="utf-8"), run.dir / "checks.jsonl")
    cmap = {c["image"]: c for c in checks}
    thr = threshold_from_base([cmap[r["image"]]["grid_ratio"] for r in rows if r["method"] == "none"
                               and r["image"] in cmap])
    ops, table = operating_points(rows, cmap, thr)
    retry_write(lambda: (run.dir / "operating_points.json").write_text(
        json.dumps({"grid_threshold": thr, "margin": OP_MARGIN, "points": ops, "alphas_used": alphas_used},
                   ensure_ascii=False, indent=1), encoding="utf-8"), run.dir / "operating_points.json")
    run.add_note("Aliasing threshold", f"grid_ratio > {thr:.3f} (99th percentile of images without steering)")
    run.add_note("Injection", "add delta, then restore the token norm (norm)" if inject_mode == "norm" else "add delta only (add)")
    if alphas_used:
        src = (f"alpha with the highest success_ok of {args.alpha_method} in {alpha_eval_run}" if alpha_select == "success_ok"
               else f"operating point of {args.alpha_method} in {args.alphas_from}")
        run.add_result_table(f"Strengths used ({src})", alphas_used)
    run.add_note("Operating-point rule", f"largest alpha whose collapse-or-aliasing rate is within none + {OP_MARGIN} (on {args.set} images)")
    run.add_result_table("Collapse-or-aliasing rate per strength", table)
    run.add_result_table("Operating points", [{"task/direction/method": k, **(v or {"alpha": "(no alpha satisfies the rule)"})}
                                    for k, v in sorted(ops.items())])
    run.finalize(settings={"set": args.set, "directions": directions, "tasks": [t.name for t in tasks],
                           "methods": methods,
                           "alphas": (alphas if not callable(alphas) else by_fam) if alphas_used is None else alphas_used,
                           "inject": inject_mode, "images": len(rows), "limit": args.limit,
                           "gen_seconds": round(tc - t0), "check_seconds": round(time.time() - tc),
                           "prepare_run": str(pdir), "vectors_run": str(vdir)})
    logger.info("Done -> %s", run.dir)


if __name__ == "__main__":
    main()
