#!/usr/bin/env python
"""[CPU or GPU] 116: image quality of steering (FID / KID vs COCO) and the dev "success vs DreamSim"
curve.

- `--gen-run` (eval runs of 103 / 106, comma-separated): FID / KID (`steering/attr/quality.py`) of the images of rows
  whose manifest source is `--source` (default coco), against `--n-ref` real COCO val2017 images (center square crop,
  512).
  - Per task x method x alpha (one cell = 50 prompts x 2 seeds = 100 images), plus per method the mean over tasks and
    the value pooling all task images (pooled into one if each method has one alpha per task, otherwise per alpha).
    COCO prompts and steering direction differ per task, so pooled values can cancel out (the plot uses the task mean).
  - Reference rows (none, prompt, opposite) are counted once across runs (106 manifests point to 103 reference images).
- `--dev` ("<104 dev run>:<103 dev run>", comma-separated): per task, the curve of success_ok vs mean DreamSim
  connecting each method's gamma. Using the same functions as 103 `--alpha-max-dreamsim`, the gamma selected by the
  `--max-dreamsim` rule (star) and by the uncapped rule (circle) are marked.
- Outputs: metrics.csv (FID / KID), curves.csv (dev curves), plots/, summary.md.

Example:
    python scripts/116_attr_steer_quality.py --config configs/steering.yaml --gen-run <103 eval>,<106> \\
        --dev <104 dev>:<103 dev> --tasks minimal,sepia,style_watercolor --device cpu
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from diffusion_ao.api.clients import configure_hf

configure_hf()

import numpy as np
import torch

from diffusion_ao.config import load_config
from diffusion_ao.paths import add_path_args, apply_path_args
from diffusion_ao.reporting import ExperimentRun

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

REFS = ("none", "prompt", "opposite")
#: Method colors in plots (same scheme as 104; AO LoRA in blue, VLM in green)
COLORS = {"ao_lora": "#2a78d6", "ao_lora3": "#6250d6", "vlm_lora": "#008300", "ao_lora_untrained": "#eda100",
          "ao_mdelta": "#e87ba4", "ao_opt": "#1baf7a", "diffmean": "#7a7a7a", "random": "#eb6834",
          "shift": "#b5487e", "slider": "#4a4a9a", "slider_all": "#9a9ad6", "none": "#333333", "prompt": "#9a6a00"}


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def load_103():
    """103's best_success_ok / mean_dreamsim (reproduces the gamma rule with the same functions as 103)."""
    spec = importlib.util.spec_from_file_location("gen103", ROOT / "scripts" / "103_attr_steer_generate.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def gen_rows(gen_dirs: list[Path], source: str, tasks: set[str] | None) -> list[tuple[Path, dict]]:
    out, seen = [], set()
    for d in gen_dirs:
        for r in read_jsonl(d / "manifest.jsonl"):
            if r.get("source") != source or (tasks and r["task"] not in tasks):
                continue
            if r["method"] in REFS:
                k = (r["task"], r["direction"], r["prompt_id"], r["seed"], r["method"])
                if k in seen:
                    continue
                seen.add(k)
            out.append((d, r))
    return out


def pooled_groups(rows: list[dict]) -> dict[tuple, list[int]]:
    """(method, alpha label) pooled over tasks -> row indices. Pooled into one if the method has one alpha per task."""
    al: dict[str, dict[str, set]] = defaultdict(lambda: defaultdict(set))
    for r in rows:
        al[r["method"]][r["task"]].add(r["alpha"])
    out: dict[tuple, list[int]] = defaultdict(list)
    for i, r in enumerate(rows):
        one = all(len(v) == 1 for v in al[r["method"]].values())
        out[(r["method"], "eval gamma" if one else r["alpha"])].append(i)
    return out


def dev_curves(mod, ev: Path, gd: Path, max_ds: float) -> tuple[list[dict], dict]:
    """success_ok and mean DreamSim per (task, method, alpha) on dev. Also returns the selected gamma (capped / uncapped)."""
    with open(ev / "metrics.csv", encoding="utf-8") as f:
        mrows = [r for r in csv.DictReader(f) if r.get("set", "dev") == "dev" and r["direction"] == "add"]
    ds: dict[str, float] = {}
    for m in read_jsonl(ev / "preserve.jsonl"):
        k = str(m["key"])
        if "#" not in k and "/images/" in k and m.get("dreamsim") is not None:
            ds["images/" + k.split("/images/", 1)[1]] = float(m["dreamsim"])
    acc: dict[tuple, list[float]] = defaultdict(list)
    for r in read_jsonl(gd / "manifest.jsonl"):
        if r["direction"] == "add" and r["image"] in ds:
            acc[(r["task"], r["method"], None if r["alpha"] is None else float(r["alpha"]))].append(ds[r["image"]])
    out = []
    for r in mrows:
        a = None if r["alpha"] in ("", None) else float(r["alpha"])
        v = acc.get((r["task"], r["method"], a))
        out.append({"task": r["task"], "method": r["method"], "alpha": a, "n": int(r["n"]),
                    "success_ok": float(r["success_ok"]), "dreamsim": float(np.mean(v)) if v else None})
    picks = {}
    for m in sorted({r["method"] for r in out if r["alpha"] is not None}):
        dsm = mod.mean_dreamsim(ev, gd, m)
        for (task, _d), b in mod.best_success_ok(ev, m, dsm, max_ds).items():
            picks.setdefault((task, m), {})["capped"] = b
        for (task, _d), b in mod.best_success_ok(ev, m).items():
            picks.setdefault((task, m), {})["free"] = b
    return out, picks


def main() -> None:
    from diffusion_ao.steering.attr.quality import InceptionFeatures, coco_reference_features, fid, kid

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--gen-run", default=None, help="eval runs of 103 / 106 (comma-separated)")
    ap.add_argument("--source", default="coco", help="source of the rows used for FID / KID (default coco)")
    ap.add_argument("--tasks", default=None, help="Tasks used for FID / KID (comma-separated; default: all; not applied to the dev curves)")
    ap.add_argument("--dev", default=None, help="\"<104 dev run>:<103 dev run>\" (comma-separated for several)")
    ap.add_argument("--max-dreamsim", type=float, default=0.30, help="Marker rule on the curves (same as 103 --alpha-max-dreamsim)")
    ap.add_argument("--ref-dir", default=None, help="COCO reference directory (default <data_root>/fid_ref)")
    ap.add_argument("--n-ref", type=int, default=5000)
    ap.add_argument("--kid-subsets", type=int, default=100)
    ap.add_argument("--limit", type=int, default=None, help="Reduced run: max images per cell")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--emit-run-dir", default=None)
    add_path_args(ap)
    args = ap.parse_args()
    apply_path_args(args)

    cfg = load_config(args.config)
    torch.hub.set_dir(str(Path(cfg.hf_home) / "torch_hub"))      # Inception weight cache
    gen_dirs = [Path(x) for x in (args.gen_run or "").split(",") if x.strip()]
    devs = [tuple(Path(p) for p in x.split(":", 1)) for x in (args.dev or "").split(",") if x.strip()]
    if not gen_dirs and not devs:
        raise SystemExit("--gen-run or --dev is required")
    tasks = set(args.tasks.split(",")) if args.tasks else None
    run = ExperimentRun(name=f"attr_steer_quality_{args.run_name or cfg.run_name}", config=cfg.to_dict(),
                        results_root=cfg.results_root,
                        description=f"Steering image quality (FID / KID vs COCO) and dev success vs DreamSim curves (generation "
                                    f"{[d.name for d in gen_dirs]}, dev {[e.name for e, _ in devs]})")
    if args.emit_run_dir:
        Path(args.emit_run_dir).write_text(f"{run.dir}\n", encoding="utf-8")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    settings = {"gen_runs": [str(d) for d in gen_dirs], "dev": [f"{e}:{g}" for e, g in devs], "source": args.source,
                "tasks": sorted(tasks) if tasks else None, "n_ref": args.n_ref, "device": args.device,
                "max_dreamsim": args.max_dreamsim}
    t0 = time.time()

    # ---- FID / KID ----
    if gen_dirs:
        items = gen_rows(gen_dirs, args.source, tasks)
        if args.limit:
            cnt: dict[tuple, int] = defaultdict(int)
            keep = []
            for d, r in items:
                k = (r["task"], r["method"], r["alpha"])
                if cnt[k] < args.limit:
                    keep.append((d, r))
                    cnt[k] += 1
            items = keep
        if not items:
            raise SystemExit(f"--gen-run has no rows with source {args.source}")
        ref_dir = Path(args.ref_dir) if args.ref_dir else Path(cfg.data_root) / "fid_ref"
        ex = InceptionFeatures(args.device)
        ref = coco_reference_features(ref_dir, ex, n=args.n_ref)
        from PIL import Image

        logger.info("Features of %d generated images", len(items))
        feats = ex(Image.open(d / r["image"]) for d, r in items)
        rows = [r for _, r in items]
        groups: dict[tuple, list[int]] = defaultdict(list)
        for i, r in enumerate(rows):
            groups[(r["task"], r["method"], r["alpha"])].append(i)
        table = []

        def one(scope, task, method, alpha, idx):
            f = feats[idx]
            km, ks = kid(f, ref, n_subsets=args.kid_subsets)
            table.append({"scope": scope, "task": task, "method": method, "alpha": "" if alpha is None else alpha,
                          "n": len(idx), "fid": round(fid(f, ref), 3), "kid": round(km, 6), "kid_std": round(ks, 6)})

        for (task, method, alpha), idx in sorted(groups.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2] or 0)):
            one("task", task, method, alpha, idx)
        per_task = [r for r in table if r["scope"] == "task"]
        for (method, alpha), idx in sorted(pooled_groups(rows).items(), key=lambda kv: (kv[0][0], str(kv[0][1]))):
            one("all tasks", "all", method, None if alpha == "eval gamma" else alpha, idx)
            # task mean (COCO prompts and steering direction differ per task, so this reads better than the pooled value)
            sub = [r for r in per_task if r["method"] == method and (alpha == "eval gamma" or r["alpha"] == alpha)]
            table.append({"scope": "task mean", "task": "mean", "method": method,
                          "alpha": "" if alpha == "eval gamma" else alpha, "n": len(sub),
                          "fid": round(float(np.mean([r["fid"] for r in sub])), 3),
                          "kid": round(float(np.mean([r["kid"] for r in sub])), 6),
                          "kid_std": round(float(np.std([r["kid"] for r in sub])), 6)})
        run.write_metrics(table)
        n_tasks = len({r["task"] for r in rows})
        run.add_result_table(f"Mean over tasks per method ({n_tasks} tasks; +/- is the std across tasks)",
                             [{"method": r["method"], "alpha": r["alpha"] if r["alpha"] != "" else "per-task eval gamma",
                               "tasks": r["n"], "FID": r["fid"], "KID x 1000": round(r["kid"] * 1000, 2),
                               "+/- (x 1000)": round(r["kid_std"] * 1000, 2)} for r in table if r["scope"] == "task mean"])
        run.add_note("FID / KID", f"generated images of {args.source} prompts vs {len(ref)} COCO val2017 images (center square crop, 512). "
                                 f"Inception: pytorch-fid pt_inception (pool3, 2048-d). KID: unbiased MMD^2 estimate with a cubic polynomial kernel "
                                 f"(mean +/- std over {args.kid_subsets} subsets of size min(1000, n); tables show x 1000)")
        run.add_note("Sample size", "fewer images than standard COCO FID (5k-30k); FID is biased upward for small samples, so compare methods at equal sample size")
        run.add_result_table(f"Per method, pooled over tasks ({n_tasks} tasks)",
                             [{"method": r["method"], "alpha": r["alpha"] if r["alpha"] != "" else "per-task eval gamma",
                               "images": r["n"], "FID": r["fid"], "KID x 1000": round(r["kid"] * 1000, 2),
                               "+/- (x 1000)": round(r["kid_std"] * 1000, 2)} for r in table if r["scope"] == "all tasks"])
        run.add_result_table("task x method x alpha",
                             [{"task": r["task"], "method": r["method"], "alpha": r["alpha"] if r["alpha"] != "" else "-",
                               "images": r["n"], "FID": r["fid"], "KID x 1000": round(r["kid"] * 1000, 2),
                               "+/- (x 1000)": round(r["kid_std"] * 1000, 2)} for r in table if r["scope"] == "task"])
        mean = [r for r in table if r["scope"] == "task mean"]
        fig, axes = plt.subplots(1, 2, figsize=(11, 0.32 * len(mean) + 1.6))
        labels = [f"{r['method']}" + (f" (gamma {r['alpha']})" if r["alpha"] != "" else "") for r in mean]
        for ax, key, title in ((axes[0], "fid", "FID vs COCO val2017 (mean over tasks)"),
                               (axes[1], "kid", "KID x 1000 vs COCO val2017 (mean over tasks)")):
            k = 1000 if key == "kid" else 1
            ax.barh(range(len(mean)), [r[key] * k for r in mean], height=0.6,
                    color=[COLORS.get(r["method"], "#888888") for r in mean])
            for i, r in enumerate(mean):                          # overlay per-task values as dots
                pts = [x[key] * k for x in per_task if x["method"] == r["method"]
                       and (r["alpha"] == "" or x["alpha"] == r["alpha"])]
                ax.plot(pts, [i] * len(pts), "o", ms=3, color="#222222", alpha=0.7)
            ax.set_yticks(range(len(mean)), labels if ax is axes[0] else [""] * len(mean), fontsize=8)
            ax.invert_yaxis()
            ax.set_title(title, fontsize=10)
            ax.grid(axis="x", color="#dddddd", linewidth=0.6)
            ax.set_axisbelow(True)
        fig.tight_layout()
        run.save_plot(fig, "fid_kid_mean", "FID / KID per method: mean over tasks (bars) and per-task values (dots). Lower is closer to real COCO images")
        plt.close(fig)
        settings.update(images=len(rows), ref_images=len(ref))

    # ---- dev curves ----
    if devs:
        mod = load_103()
        crow, prow = [], []
        for ev, gd in devs:
            curves, picks = dev_curves(mod, ev, gd, args.max_dreamsim)
            crow += [{"dev_eval_run": ev.name, **c} for c in curves]
            for (task, m), p in sorted(picks.items()):
                cap, free = p.get("capped") or {}, p.get("free") or {}
                prow.append({"task": task, "method": m, f"gamma (DreamSim <= {args.max_dreamsim})": cap.get("alpha"),
                             "success_ok": cap.get("success_ok"),
                             "DreamSim": None if cap.get("dreamsim") is None else round(cap["dreamsim"], 3),
                             "gamma within cap": cap.get("capped"), "gamma (uncapped)": free.get("alpha"),
                             "success_ok (uncapped)": free.get("success_ok")})
            names = sorted({c["task"] for c in curves})
            if not names:
                continue
            fig, axes = plt.subplots(1, len(names), figsize=(4.0 * len(names), 3.6), squeeze=False)
            for ax, name in zip(axes[0], names):
                cs = [c for c in curves if c["task"] == name]
                for m in sorted({c["method"] for c in cs if c["alpha"] is not None}):
                    pts = sorted((c["alpha"], c["dreamsim"], c["success_ok"]) for c in cs
                                 if c["method"] == m and c["alpha"] is not None and c["dreamsim"] is not None)
                    if not pts:
                        continue
                    col = COLORS.get(m, "#888888")
                    ax.plot([p[1] for p in pts], [p[2] for p in pts], "-o", color=col, lw=1.5, ms=3, label=m)
                    p = picks.get((name, m), {})
                    if p.get("capped") and p["capped"].get("dreamsim") is not None:
                        ax.plot(p["capped"]["dreamsim"], p["capped"]["success_ok"], "*", color=col, ms=11,
                                markeredgecolor="white", markeredgewidth=0.8)
                    fr = p.get("free")
                    if fr:
                        fds = next((q[1] for q in pts if q[0] == fr["alpha"]), None)
                        if fds is not None:
                            ax.plot(fds, fr["success_ok"], "o", mfc="none", color=col, ms=9, mew=1.2)
                for m, mk in (("none", "s"), ("prompt", "X")):
                    c = next((c for c in cs if c["method"] == m), None)
                    if c is not None:
                        ax.plot(c["dreamsim"] or 0.0, c["success_ok"], mk, color=COLORS[m], ms=7, label=m)
                ax.axvline(args.max_dreamsim, color="#999999", lw=0.8, ls=":")
                ax.set_title(name, fontsize=10)
                ax.set_xlabel("mean DreamSim to unsteered", fontsize=8)
                ax.set_ylabel("success_ok", fontsize=8)
                ax.set_ylim(-0.03, 1.03)
                ax.grid(color="#eeeeee", linewidth=0.6)
            axes[0][-1].legend(fontsize=7, loc="center left", bbox_to_anchor=(1.0, 0.5), frameon=False)
            fig.tight_layout()
            run.save_plot(fig, f"dev_success_vs_dreamsim_{ev.name}",
                          f"success_ok vs mean DreamSim per gamma on dev ({ev.name}). Star: gamma with the highest success_ok among mean DreamSim <= {args.max_dreamsim};"
                          f" circle: highest without the cap. Dotted line: the cap")
            plt.close(fig)
        run.write_metrics(crow, "curves.csv")
        run.add_result_table(f"gamma selected on dev (rule mean DreamSim <= {args.max_dreamsim}, and uncapped rule)", prow)
    settings["seconds"] = round(time.time() - t0)
    run.finalize(settings=settings)
    logger.info("Done -> %s", run.dir)


if __name__ == "__main__":
    main()
