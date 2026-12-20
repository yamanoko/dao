#!/usr/bin/env python
"""[GPU] 106: run the Concept Sliders baseline (ported to SD3.5 Medium) in the same global-attribute
steering setup.

- Training: per task, train a LoRA slider on the 50 create prompts of 101 (`steering/attr/slider.py`; Concept Sliders
  objective rewritten for the flow-matching velocity field, rank 4, alpha 1, lr 2e-4, 1,000 iterations, eta = 2).
- Generation: images of the set (dev / eval) with LoRA multiplier m in {0.25, 0.5, 1, 2, 4} (-m for cancel; override
  with `--mults`). With a dev 106 run in `--points-from`, only its operating point and the next multiplier are run.
  `--sliders-from` uses already-trained sliders.
- Delayed start (`--start-sigma`, default steering_attr.slider_start_sigma): the LoRA is active only at steps with
  sigma <= this value; the official inference setting (start_noise = 800) converted to SD3.5 sigma. None = all steps.
- `--method-name` (default slider): method name in the manifest and image directory. Use e.g. slider_all to list an
  all-step slider (`--start-sigma 1`) next to the delayed-start slider in the same table.
- Output has the same layout as 103 (manifest.jsonl, checks.jsonl, operating_points.json, images/...). Reference rows
  come from `--gen-run`.

Example:
    python scripts/106_attr_steer_slider.py --config configs/steering.yaml --prepare-run <101> \\
        --gen-run <103 dev> --set dev
"""
from __future__ import annotations

import argparse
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

REPO = Path(__file__).resolve().parents[1]
MULTS = (0.25, 0.5, 1.0, 2.0, 4.0)


def slider_steps(sigmas, start_sigma: float | None) -> list[int] | None:
    """List of steps i with sigma_i <= start_sigma (None = all steps)."""
    if start_sigma is None:
        return None
    n = len(sigmas) - 1
    return [i for i in range(n) if float(sigmas[i]) <= float(start_sigma) + 1e-6]


def _load(name: str, mod: str):
    if mod in sys.modules:
        return sys.modules[mod]
    spec = importlib.util.spec_from_file_location(mod, REPO / "scripts" / name)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    sys.modules[mod] = m
    return m


def main() -> None:
    from diffusion_ao.steering.attr.runs import finish, points_levels, reference_rows
    from diffusion_ao.steering.attr.slider import SLIDER_TARGETS, train_slider
    from diffusion_ao.steering.attr.tasks import parse_tasks, subject_of
    from diffusion_ao.steering.attr.vectors import generate_images
    from diffusion_ao.steering.forward import SteerController
    from diffusion_ao.dm.ops import n_blocks
    from diffusion_ao.steering.lora import load_steer_lora, remove_steer_lora, save_steer_lora, set_steer_lora_scale

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--prepare-run", required=True)
    ap.add_argument("--gen-run", required=True, help="103 run dir of the same set (reference images)")
    ap.add_argument("--set", choices=["dev", "eval"], default="dev")
    ap.add_argument("--directions", default="add,cancel")
    ap.add_argument("--tasks", default=None)
    ap.add_argument("--iters", type=int, default=1000)
    ap.add_argument("--eta", type=float, default=2.0)
    ap.add_argument("--points-from", default=None)
    ap.add_argument("--mults", default=None, help="Comma-separated multipliers (default 0.25,0.5,1,2,4)")
    ap.add_argument("--start-sigma", type=float, default=None,
                    help="Enable the LoRA only at steps with sigma <= this (default steering_attr.slider_start_sigma)")
    ap.add_argument("--sliders-from", default=None, help="106 run with trained sliders")
    ap.add_argument("--method-name", default="slider",
                    help="Method name in the manifest (e.g. slider_all to list an all-step slider as a separate method)")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--emit-run-dir", default=None)
    ap.add_argument("--device", default="cuda")
    add_path_args(ap)
    args = ap.parse_args()
    apply_path_args(args)

    prep = _load("101_attr_steer_prepare.py", "attr_steer_prep101")
    gen = _load("103_attr_steer_generate.py", "attr_steer_gen103")
    cfg = load_config(args.config)
    sa = cfg.steering_attr
    pdir, gdir = Path(args.prepare_run), Path(args.gen_run)
    prompts = json.loads((pdir / "prompts.json").read_text(encoding="utf-8"))
    tasks = [t for t in parse_tasks(sa.tasks, args.tasks.split(",") if args.tasks else None) if t.name in prompts]
    directions = [d for d in args.directions.split(",") if d]
    if args.limit:
        prompts = {k: {s: v[:args.limit] for s, v in d.items()} for k, d in prompts.items()}
    run = ExperimentRun(name=f"attr_steer_slider_{args.set}_{args.run_name or cfg.run_name}", config=cfg.to_dict(),
                        results_root=cfg.results_root, existing_dir=args.resume,
                        description=f"Concept Sliders (ported to SD3.5) global-attribute steering ({args.set}, directions {directions}, "
                                    f"tasks {[t.name for t in tasks]})")
    if args.emit_run_dir:
        Path(args.emit_run_dir).write_text(f"{run.dir}\n", encoding="utf-8")
    mults = [float(x) for x in args.mults.split(",")] if args.mults else list(MULTS)
    start_sigma = args.start_sigma if args.start_sigma is not None else sa.slider_start_sigma
    points = None
    if args.points_from:
        points = json.loads((Path(args.points_from) / "operating_points.json").read_text(encoding="utf-8"))["points"]

    refs = reference_rows(gen, gdir, tasks, prompts, args.set, directions)
    rows = []
    for t in tasks:
        for d in t.dirs(directions):
            for m in points_levels(points, f"{t.name}/{d}/{args.method_name}", mults):
                for x in prompts[t.name][args.set]:
                    rows.append({"task": t.name, "direction": d, "set": args.set, "prompt_id": x["id"],
                                 "seed": x["seed"], "source": x.get("source"), "base_text": x["text"], "method": args.method_name, "alpha": float(m),
                                 "text": t.base_text(x, d), "neg_text": None, **subject_of(x),
                                 "image": f"images/{args.set}/{d}/{t.name}/{args.method_name}/a{m:g}/{x['id']}_{x['seed']}.png"})
    texts = [r["text"] for r in rows]
    for t in tasks:
        texts += [f(x) for x in prompts[t.name]["create"] for f in (lambda x: x["text"], t.pos_of, t.neg_of)]
    backend = prep.load_backend(cfg, texts, args.device)
    tr = backend.transformer
    lora_steps = slider_steps(backend.sigmas, start_sigma)
    logger.info("[106] LoRA active at steps: %s (start sigma %s)", lora_steps, start_sigma)
    sroot = Path(args.sliders_from) / "sliders" if args.sliders_from else run.dir / "sliders"
    info = {}
    t0 = time.time()
    for t in tasks:
        sdir = sroot / t.name
        if not (sdir / "lora_config.json").exists():
            if args.sliders_from:
                raise SystemExit(f"No slider in {sdir}")
            inf = train_slider(backend, t, prompts[t.name]["create"], iters=args.iters, eta=args.eta, seed=sa.seed)
            save_steer_lora(tr, sdir, 4, 1, 0.0, SLIDER_TARGETS, n_blocks(tr) - 1, meta=inf)
            remove_steer_lora(tr)
            info[t.name] = inf
            logger.info("[106] %s trained %s", t.name, inf)
        load_steer_lora(tr, sdir)
        tr.enable_adapters()
        try:
            for d in directions:
                for m in sorted({r["alpha"] for r in rows if r["task"] == t.name and r["direction"] == d}):
                    set_steer_lora_scale(tr, m if d == "add" else -m)
                    rs = [r for r in rows if r["task"] == t.name and r["direction"] == d and r["alpha"] == m
                          and not (run.dir / r["image"]).exists()]
                    for i in range(0, len(rs), sa.batch_size):
                        chunk = rs[i:i + sa.batch_size]
                        ctl = SteerController(lora_steps, transformer=tr, lora=True) if lora_steps is not None else None
                        ims = generate_images(backend, None, [r["text"] for r in chunk], [r["seed"] for r in chunk],
                                              controller=ctl)
                        for r, im in zip(chunk, ims):
                            p = run.dir / r["image"]
                            retry_mkdir(p.parent)
                            retry_write(lambda im=im, p=p: im.save(p), p)
                    logger.info("[106] %s %s m=%g %d images %.0f s", t.name, d, m, len(rs), time.time() - t0)
        finally:
            tr.disable_adapters()
            remove_steer_lora(tr)
    del backend
    torch.cuda.empty_cache()
    tg = time.time()
    finish(run, gen, refs, rows, args.method_name)
    if info:
        run.add_result_table("Slider training", [{"task": k, **v} for k, v in info.items()])
    run.add_note("Concept Sliders", "objective rewritten for flow matching: v_theta(x_t, c) ~ v(x_t, c) + eta (v(x_t, c+) - v(x_t, c-)), "
                 f"LoRA rank 4, alpha 1, lr 2e-4, {args.iters} iterations, eta {args.eta}, attention projections of all blocks. "
                 f"Inference multiplier m (-m for cancel). LoRA active at steps: {lora_steps if lora_steps is not None else 'all'}"
                 f" (sigma <= {start_sigma})")
    run.finalize(settings={"set": args.set, "directions": directions, "tasks": [t.name for t in tasks],
                           "images": len(rows), "gen_seconds": round(tg - t0), "iters": args.iters, "eta": args.eta,
                           "prepare_run": str(pdir), "gen_run": str(gdir), "points_from": args.points_from,
                           "sliders_from": args.sliders_from, "mults": mults, "start_sigma": start_sigma,
                           "method_name": args.method_name})
    logger.info("Done -> %s", run.dir)


if __name__ == "__main__":
    main()
