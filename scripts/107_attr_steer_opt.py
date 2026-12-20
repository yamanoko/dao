#!/usr/bin/env python
"""[GPU] 107: steering by optimizing delta against the loss of the AO (or a same-size VLM).

From the create prompts and s (scale.json) of a 101 run dir (`--prepare-run`), learn delta = s * u per task x direction.
- ao_opt: loss of the trained AO (AO step, block read_layer)
- ao_opt_untrained: same optimization with an untrained AO (same architecture, adapter initialized, no LoRA; control)
- vlm_opt: same optimization with the loss of a same-size VLM (Llama-3.2-11B-Vision) on x0 prediction -> VAE
  (baseline)
Target and contrast are the task's short answers (steering_attr.tasks[].answers). add targets a+ on the prompt without
the phrase; cancel targets a- on the prompt with the positive phrase; they are trained separately. The keep term uses
steering_attr.keep_questions + the task's keep (negative log-likelihood of the answers without delta). Multiple a-
(e.g. object colors) are combined with logsumexp. Directions are the intersection of --directions and the task's
directions.
Outputs in the run dir: checkpoints/vectors.pt ({task: {"<method>@<direction>": unit vector}}; pass to 103's
--vectors-run), checkpoints/raw/<method>_<task>_<direction>.pt (raw u and training summary), train.csv, vectors.json
and loss plots.
Methods in steering_attr.variants (LoRA, multi-block delta) can also be given in --methods. LoRA is saved to
checkpoints/lora/<method>_<task>_<direction>/ (diffusers format), delta to checkpoints/raw/, and both are listed in
checkpoints/steerers.json ({task: {"<method>@<direction>": kind, path, CFG, blocks}}; read by 103).
If any combination fails to train, the others are saved first and the script exits 1 (`--resume` skips finished ones).

Examples:
    python scripts/107_attr_steer_opt.py --config configs/steering.yaml --prepare-run <101> \\
        --methods ao_opt,ao_opt_untrained
    python scripts/107_attr_steer_opt.py --config ... --prepare-run <101> --methods vlm_opt --tasks night \\
        --directions add --max-steps 3 --keep-pool 2            # reduced run
"""
from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from diffusion_ao.api.clients import configure_hf

configure_hf()

import torch

from diffusion_ao.config import load_config
from diffusion_ao.io_retry import retry_mkdir, retry_write
from diffusion_ao.paths import add_path_args, apply_path_args
from diffusion_ao.reporting import ExperimentRun

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

METHODS = ("ao_opt", "ao_opt_untrained", "vlm_opt")


def parse_raw_name(stem: str, methods=METHODS) -> tuple[str, str, str]:
    """`<method>_<task>_<direction>` in checkpoints/raw -> (method, task, direction). Task names may contain _ (e.g. color_red)."""
    for m in sorted(methods, key=len, reverse=True):
        if stem.startswith(m + "_"):
            task, d = stem[len(m) + 1:].rsplit("_", 1)
            return m, task, d
    raise ValueError(f"Cannot parse checkpoints/raw name: {stem}")
TRAIN_COLUMNS = ("method", "task", "direction", "step", "loss", "p_target", "keep_drop", "u_norm", "grad_norm", "lr",
                 "seconds")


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


def load_objective(method: str, cfg, prep, ckpt: str, step: int, backend, device: str):
    """Reader objective of a method (AoObjective or VlmObjective). Tests override it via prep.load_objective."""
    if hasattr(prep, "load_objective"):
        return prep.load_objective(method, cfg, ckpt, step, backend, device)
    from diffusion_ao.steering.attr.opt import AoObjective

    sa = cfg.steering_attr
    if method in ("ao_opt", "ao_opt_untrained"):
        variant = "trained" if method == "ao_opt" else "untrained"
        return AoObjective(prep.load_reader(cfg, ckpt, step, backend, variant, device), step, sa.read_layer,
                           sa.inject_layer)
    from diffusion_ao.eval.local_vlm import matched_vlm_for
    from diffusion_ao.steering.attr.vlm_grad import VlmObjective, VlmScorer

    model_id = matched_vlm_for(cfg.training.decoder_model_id, cfg.eval.x0_vlm.local.model_id)
    return VlmObjective(VlmScorer(model_id, device=device), step, sa.inject_layer, backend.guidance_scale)


def load_steer_objective(method: str, v: dict, cfg, prep, ckpt: str, step: int, backend, device: str):
    """Reader objective of a variants method (AoSteerObjective or VlmSteerObjective). Tests override it via prep.load_steer_objective."""
    if hasattr(prep, "load_steer_objective"):
        return prep.load_steer_objective(method, v, cfg, ckpt, step, backend, device)
    from diffusion_ao.steering.attr.steer import AoSteerObjective, VlmSteerObjective

    if v["reader"] in ("ao", "ao_untrained"):
        variant = "trained" if v["reader"] == "ao" else "untrained"
        return AoSteerObjective(prep.load_reader(cfg, ckpt, step, backend, variant, device), step, v["read_layers"],
                                v.get("exclude_same", True))
    from diffusion_ao.eval.local_vlm import matched_vlm_for
    from diffusion_ao.steering.attr.vlm_grad import VlmScorer

    model_id = matched_vlm_for(cfg.training.decoder_model_id, cfg.eval.x0_vlm.local.model_id)
    return VlmSteerObjective(VlmScorer(model_id, device=device), step, backend.guidance_scale)


def make_steerer(v: dict, sa, backend, block_scales: dict[int, float] | None):
    """Steerer of a variants method (for training; the LoRA init is the same for every method / task)."""
    from diffusion_ao.steering.attr.steer import DeltaSteerer, LoraSteerer

    tr = backend.transformer
    if v["kind"] == "lora":
        lc = sa.lora
        return LoraSteerer(tr, lc.max_block, cfg=v.get("cfg", "cond"), rank=lc.rank, alpha=lc.alpha, targets=lc.targets)
    mc = sa.multi
    if not block_scales or any(b not in block_scales for b in mc.blocks):
        raise ValueError(f"Missing per-block s for the multi-block delta (block_scales in 101's scale.json): {mc.blocks}")
    return DeltaSteerer(tr, mc.blocks, [block_scales[b] for b in mc.blocks], mc.rho)


def main() -> None:
    from diffusion_ao.steering.attr.opt import keep_pool, train_delta
    from diffusion_ao.steering.attr.tasks import DIRECTIONS, parse_tasks
    from diffusion_ao.steering.attr.vectors import center_unit

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--prepare-run", required=True, help="101 run dir")
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--methods", default="ao_opt,ao_opt_untrained", help=f"Comma-separated ({METHODS})")
    ap.add_argument("--tasks", default=None)
    ap.add_argument("--directions", default="add,cancel")
    ap.add_argument("--max-steps", type=int, default=None, help="Reduced run: training steps (default steering_attr.opt.steps)")
    ap.add_argument("--keep-pool", type=int, default=None, help="Reduced run: number of keep items (default steering_attr.opt.keep_pool)")
    ap.add_argument("--compare-run", default=None, help="Vector run dir with checkpoints/vectors.pt (cos to its vectors is written to vectors.json)")
    ap.add_argument("--resume", default=None)
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--emit-run-dir", default=None)
    ap.add_argument("--device", default="cuda")
    add_path_args(ap)
    args = ap.parse_args()
    apply_path_args(args)

    prep = _prep()
    cfg = load_config(args.config)
    sa, ocfg = cfg.steering_attr, cfg.steering_attr.opt
    ckpt = prep.resolve_ckpt(cfg, args.checkpoint)
    step = prep.resolve_step(ckpt)
    methods = [m for m in args.methods.split(",") if m]
    directions = [d for d in args.directions.split(",") if d]
    variants = dict(sa.variants)
    all_methods = (*METHODS, *variants)
    bad = [m for m in methods if m not in all_methods] + [d for d in directions if d not in DIRECTIONS]
    if bad:
        raise SystemExit(f"Unknown method or direction {bad} ({all_methods}, {DIRECTIONS})")
    pdir = Path(args.prepare_run)
    prompts = json.loads((pdir / "prompts.json").read_text(encoding="utf-8"))
    scale_json = json.loads((pdir / "scale.json").read_text(encoding="utf-8"))
    scale = scale_json["scale"]
    block_scales = {t: {int(b): float(v) for b, v in d.items()} for t, d in (scale_json.get("block_scales") or {}).items()}
    tasks = [t for t in parse_tasks(sa.tasks, args.tasks.split(",") if args.tasks else None) if t.name in prompts]
    no_ans = [t.name for t in tasks if len(t.answers) != len(t.questions)]
    if no_ans:
        raise SystemExit(f"Tasks {no_ans} lack per-question short answers (steering_attr.tasks[].answers)")
    n_keep = args.keep_pool or ocfg.keep_pool
    run = ExperimentRun(name=f"attr_steer_opt_{args.run_name or cfg.run_name}", config=cfg.to_dict(),
                        results_root=cfg.results_root, existing_dir=args.resume,
                        description=f"Steering with delta optimized against a reader loss (tasks {[t.name for t in tasks]}, directions {directions}, "
                                    f"methods {methods}, 101 {pdir.name})")
    if args.emit_run_dir:
        Path(args.emit_run_dir).write_text(f"{run.dir}\n", encoding="utf-8")
    raw_dir = run.checkpoints_dir / "raw"
    retry_mkdir(raw_dir)
    lora_dir = run.checkpoints_dir / "lora"
    csv_path = run.dir / "train.csv"
    if not csv_path.exists():
        retry_write(lambda: csv_path.write_text(",".join(TRAIN_COLUMNS) + "\n", encoding="utf-8"), csv_path)

    def items_for(t, d: str) -> list[dict]:
        return [{"text": t.base_text(x, d), "seed": int(x["seed"])}
                for x in prompts[t.name]["create"]]

    texts = [it["text"] for t in tasks for d in t.dirs(directions) for it in items_for(t, d)]
    backend = prep.load_backend(cfg, texts, args.device)
    infos: dict[str, dict] = {}
    failures: list[str] = []
    t0 = time.time()
    def done(method: str, t, d: str) -> bool:
        if method in variants and variants[method]["kind"] == "lora":
            return (lora_dir / f"{method}_{t.name}_{d}" / "lora_config.json").exists()
        return (raw_dir / f"{method}_{t.name}_{d}.pt").exists()

    for method in methods:
        todo = [(t, d) for t in tasks for d in t.dirs(directions) if not done(method, t, d)]
        if not todo:
            continue
        if method in variants:
            failures += train_variant(method, variants[method], todo, cfg, prep, ckpt, step, backend, args, prompts,
                                      block_scales, items_for, raw_dir, lora_dir, csv_path, infos, n_keep, t0)
            continue
        try:
            objective = load_objective(method, cfg, prep, ckpt, step, backend, args.device)
        except (RuntimeError, OSError, ValueError) as e:
            logger.error("[107] Cannot load the reader for %s: %s", method, e)
            failures += [f"{method}/{t.name}/{d}" for t, d in todo]
            continue
        for t, d in todo:
            name = f"{method}/{t.name}/{d}"
            items = items_for(t, d)
            try:
                tk = time.time()
                kq = list(sa.keep_questions) + list(t.keep)        # add per-task keep questions (object attributes)
                keep = keep_pool(backend, objective, None, items[:n_keep], kq, step,
                                 ocfg.max_new_tokens)
                logger.info("[107] %s %d keep items %.0f s (e.g. %s)", name, len(keep), time.time() - tk,
                            keep[0]["answers"][:2] if keep else None)
                u, rows, info = train_delta(
                    backend, objective, items=items, keep=keep, keep_questions=kq,
                    questions=list(t.questions), pos=[a[0] for a in t.answers], neg=[a[1] for a in t.answers],
                    sign=1.0 if d == "add" else -1.0, scale=float(scale[t.name]), step=step,
                    inject_layer=sa.inject_layer, ocfg=ocfg, seed_key=f"{t.name}/{d}", max_steps=args.max_steps,
                    tag=name)
            except (torch.cuda.OutOfMemoryError, FloatingPointError, RuntimeError) as e:
                logger.error("[107] Failed to train %s: %s", name, e)
                failures.append(name)
                gc.collect()
                torch.cuda.empty_cache()
                continue
            info = {**info, "keep_example": keep[0]["answers"] if keep else None}
            path = raw_dir / f"{method}_{t.name}_{d}.pt"
            retry_write(lambda: torch.save({"u": u, "info": info}, path), path)
            lines = "".join(",".join(str(v) for v in [method, t.name, d] + [r[c] for c in TRAIN_COLUMNS[3:]]) + "\n"
                            for r in rows)

            def _append(lines=lines):
                with open(csv_path, "a", encoding="utf-8") as f:
                    f.write(lines)
            retry_write(_append, csv_path)
            infos[name] = info
            logger.info("[107] %s done %s (elapsed %.0f s)", name, info, time.time() - t0)
        del objective
        gc.collect()
        torch.cuda.empty_cache()
    del backend
    torch.cuda.empty_cache()

    # collect finished results (including those from --resume)
    vecs: dict[str, dict[str, torch.Tensor]] = {}
    steerers: dict[str, dict[str, dict]] = {}
    summary = []
    for path in sorted(raw_dir.glob("*.pt")):
        obj = torch.load(path)
        method, task, d = parse_raw_name(path.stem, all_methods)
        if method in variants:                                       # multi-block delta
            steerers.setdefault(task, {})[f"{method}@{d}"] = {
                "kind": "delta", "path": str(path.relative_to(run.dir)), "cfg": "cond", "blocks": obj["blocks"],
                "scales": obj["scales"], "rho": obj["rho"]}
            info = obj.get("info") or {}
        else:
            vecs.setdefault(task, {})[f"{method}@{d}"] = center_unit(obj["u"])
            info = obj["info"]
        summary.append({"method": method, "task": task, "direction": d, **{k: v for k, v in info.items() if k != "keep_example"}})
    for cdir in sorted(lora_dir.glob("*/lora_config.json")) if lora_dir.exists() else []:
        conf = json.loads(cdir.read_text(encoding="utf-8"))
        method, task, d = parse_raw_name(cdir.parent.name, all_methods)
        steerers.setdefault(task, {})[f"{method}@{d}"] = {
            "kind": "lora", "path": str(cdir.parent.relative_to(run.dir)), "cfg": conf.get("cfg", "cond"),
            "blocks": list(range(int(conf["max_block"]) + 1))}
        summary.append({"method": method, "task": task, "direction": d,
                        **{k: v for k, v in (conf.get("info") or {}).items() if k != "keep_example"}})
    torch.save(vecs, run.checkpoints_dir / "vectors.pt")
    if steerers:
        retry_write(lambda: (run.checkpoints_dir / "steerers.json").write_text(
            json.dumps(steerers, ensure_ascii=False, indent=1), encoding="utf-8"), run.checkpoints_dir / "steerers.json")
    cos_rows = []
    old = torch.load(Path(args.compare_run) / "checkpoints" / "vectors.pt") if args.compare_run else {}
    for task, d_ in vecs.items():
        keys = sorted(d_)
        for i, a in enumerate(keys):
            for b in keys[i + 1:]:
                cos_rows.append({"task": task, "vector 1": a, "vector 2": b, "cos": round(float(d_[a] @ d_[b]), 4)})
            m, direction = a.split("@")
            for om, ov in (old.get(task) or {}).items():      # compared vectors are sign-flipped for cancel
                sgn = 1.0 if direction == "add" else -1.0
                cos_rows.append({"task": task, "vector 1": a, "vector 2": f"compare {om} (signed)",
                                 "cos": round(float(sgn * (d_[a] @ center_unit(ov))), 4)})
    out = {"step": step, "inject_layer": sa.inject_layer, "read_layer": sa.read_layer, "prepare_run": str(pdir),
           "checkpoint": ckpt, "opt": vars(ocfg), "info": summary, "cos": cos_rows, "failures": failures}
    retry_write(lambda: (run.dir / "vectors.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str),
                                                              encoding="utf-8"), run.dir / "vectors.json")
    _plot(run, csv_path)
    run.add_result_table("Training summary", summary)
    run.add_result_table("Cosine between vectors", cos_rows)
    if failures:
        run.add_result_table("Failed combinations", [{"method/task/direction": f} for f in failures])
    run.add_note("Training", f"delta = s * u (||u|| <= {ocfg.rho}) added norm-preserving to the image tokens of block {sa.inject_layer}. "
                 f"Adam lr {ocfg.lr}, {args.max_steps or ocfg.steps} steps, {ocfg.micro_batch} main items + 1 keep item ("
                 f"{ocfg.keep_per_step} questions), prefix {'live' if ocfg.prefix_live else 'base'}. Target / contrast are the task's short answers")
    run.add_note("Vectors", "checkpoints/vectors.pt ({task: {\"<method>@<direction>\": mean-centered unit vector}}). "
                 "103 applies <method>@<direction> toward that direction with sign +")
    used_variants = sorted({m for m in methods if m in variants})
    if used_variants:
        lc, mc = sa.lora, sa.multi
        run.add_note("LoRA / multi-block delta", f"methods {used_variants} ({ {m: variants[m] for m in used_variants} }). "
                     f"LoRA: rank {lc.rank}, alpha {lc.alpha}, blocks 0-{lc.max_block}, {lc.targets}, lr {lc.lr}. "
                     f"delta: {len(mc.blocks)} vectors on blocks {mc.blocks[0]}-{mc.blocks[-1]}, ||u_b|| <= {mc.rho}, lr {mc.lr}. "
                     "checkpoints/steerers.json (read by 103)")
    run.finalize(settings={"tasks": [t.name for t in tasks], "directions": directions, "methods": methods,
                           "step": step, "keep_pool": n_keep, "max_steps": args.max_steps or ocfg.steps,
                           "seconds": round(time.time() - t0), "failures": len(failures)})
    logger.info("Done -> %s", run.dir)
    if failures:
        logger.error("Failed combinations: %s", failures)
        sys.exit(1)


def train_variant(method: str, v: dict, todo, cfg, prep, ckpt: str, step: int, backend, args, prompts: dict,
                  block_scales: dict, items_for, raw_dir: Path, lora_dir: Path, csv_path: Path, infos: dict,
                  n_keep: int, t0: float) -> list[str]:
    """Train and save a variants method per (task, direction). Returns the combinations that failed."""
    from diffusion_ao.steering.attr.steer import keep_pool_steer, train_steer

    sa, ocfg = cfg.steering_attr, cfg.steering_attr.opt
    kc = sa.lora if v["kind"] == "lora" else sa.multi
    failures: list[str] = []
    try:
        objective = load_steer_objective(method, v, cfg, prep, ckpt, step, backend, args.device)
    except (RuntimeError, OSError, ValueError) as e:
        logger.error("[107] Cannot load the reader for %s: %s", method, e)
        return [f"{method}/{t.name}/{d}" for t, d in todo]
    for t, d in todo:
        name = f"{method}/{t.name}/{d}"
        items = items_for(t, d)
        steerer = None
        try:
            steerer = make_steerer(v, sa, backend, block_scales.get(t.name))
            kq = [q for q in list(sa.keep_questions) + list(t.keep) if q not in t.questions]
            tk = time.time()
            keep = keep_pool_steer(backend, objective, steerer, items[:n_keep], kq, step, ocfg.max_new_tokens)
            logger.info("[107] %s %d keep items %.0f s", name, len(keep), time.time() - tk)
            rows, info = train_steer(
                backend, objective, steerer, items=items, keep=keep, keep_questions=kq, questions=list(t.questions),
                pos=[a[0] for a in t.answers], neg=[a[1] for a in t.answers], sign=1.0 if d == "add" else -1.0,
                step=step, lr=kc.lr, steps=int(args.max_steps or kc.steps), warmup_ratio=kc.warmup_ratio,
                micro_batch=ocfg.micro_batch, keep_weight=ocfg.keep_weight, keep_per_step=ocfg.keep_per_step,
                prefix_live=ocfg.prefix_live, seed_key=f"{t.name}/{d}", tag=name)
            info = {**info, "keep_example": keep[0]["answers"] if keep else None}
            if v["kind"] == "lora":
                steerer.save(lora_dir / f"{method}_{t.name}_{d}", info)
            else:
                steerer.save(raw_dir / f"{method}_{t.name}_{d}.pt", info)
        except (torch.cuda.OutOfMemoryError, FloatingPointError, RuntimeError, ValueError) as e:
            logger.error("[107] Failed to train %s: %s", name, e)
            failures.append(name)
            continue
        finally:
            if steerer is not None:
                steerer.close()
            gc.collect()
            torch.cuda.empty_cache()
        lines = "".join(",".join(str(x) for x in [method, t.name, d] + [r[c] for c in TRAIN_COLUMNS[3:]]) + "\n"
                        for r in rows)

        def _append(lines=lines):
            with open(csv_path, "a", encoding="utf-8") as f:
                f.write(lines)
        retry_write(_append, csv_path)
        infos[name] = info
        logger.info("[107] %s done %s (elapsed %.0f s)", name, {k: x for k, x in info.items() if k != "keep_example"},
                    time.time() - t0)
    del objective
    gc.collect()
    torch.cuda.empty_cache()
    return failures


def _plot(run, csv_path: Path) -> None:
    import csv

    from diffusion_ao.block_roles.aggregate import GRID, INK, _plt

    with open(csv_path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return
    plt, _ = _plt()
    colors = {"ao_opt": "#2a78d6", "ao_opt_untrained": "#eda100", "vlm_opt": "#008300", "ao_lora": "#1baf7a",
              "ao_lora3": "#4a3fb0", "vlm_lora": "#eb6834", "ao_lora_untrained": "#a3a29c", "ao_mdelta": "#e87ba4"}
    tasks = sorted({r["task"] for r in rows})
    for key, label in (("loss", "loss (main term)"), ("p_target", "p(target)"), ("keep_drop", "keep_drop")):
        fig, axes = plt.subplots(1, len(tasks), figsize=(3.6 * len(tasks), 3.0), squeeze=False)
        for ax, task in zip(axes[0], tasks):
            for (m, d) in sorted({(r["method"], r["direction"]) for r in rows if r["task"] == task}):
                pts = [(int(r["step"]), float(r[key])) for r in rows
                       if r["task"] == task and r["method"] == m and r["direction"] == d and r[key] not in ("", None)]
                if pts:
                    ax.plot([p[0] for p in pts], [p[1] for p in pts], linewidth=1.5, color=colors.get(m, INK),
                            linestyle="-" if d == "add" else "--", label=f"{m} {d}")
            ax.set_title(task, color=INK, fontsize=10, loc="left")
            ax.set_xlabel("step")
            ax.grid(axis="y", color=GRID, linewidth=0.8)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
        axes[0][0].set_ylabel(key)
        axes[0][-1].legend(frameon=False, fontsize=7, loc="upper left", bbox_to_anchor=(1.0, 1.0))
        fig.tight_layout()
        run.save_plot(fig, f"train_{key}", f"Training {label} (solid = add, dashed = cancel)")


if __name__ == "__main__":
    main()
