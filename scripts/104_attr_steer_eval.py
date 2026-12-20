#!/usr/bin/env python
"""[API] 104: judging and aggregation for global-attribute steering.

- Judge validation (judge_check of `--prepare-run`): fraction of positive-phrase images answered yes and
  negative-phrase images answered no.
- Generation (`--gen-run`, 103 run dirs, comma-separated): ask an API VLM about the target attribute (success is yes
  for add, no for cancel) and 4 untouched attributes (subject kind, art style, indoor / outdoor, framing). Spillover is
  the fraction changed from the none answer of the same group. Collapse / aliasing come from 103's checks.jsonl and
  operating_points.json. The main success rate is the fraction of images that are judged successful and are not
  collapsed / aliased; the judge-only value is also kept.
- SHIFT at strength 0 (method shift, alpha 0) is shown in the table as a check against none, and preservation of
  SHIFT at alpha > 0 relative to its strength-0 image is reported in a separate table.
Judgments are appended to the run dir's labels.jsonl (resumable; API responses are also cached).

Example:
    python scripts/104_attr_steer_eval.py --config configs/steering.yaml --prepare-run <101> --gen-run <103>
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from diffusion_ao.config import load_config
from diffusion_ao.io_retry import retry_write
from diffusion_ao.paths import add_path_args, apply_path_args
from diffusion_ao.reporting import ExperimentRun

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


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


REFS = ("none", "prompt", "opposite")


def ref_key(r: dict) -> tuple:
    """Group key (set, direction, task, prompt, seed). none images are the same across runs (106 points to 103 images)."""
    return r["set"], r["direction"], r["task"], r["prompt_id"], r["seed"]


def locality_of(task, subject: str | None) -> tuple:
    """Locality items of the task ({subject} in the description filled with the row's subject). Empty if the task has none."""
    from diffusion_ao.steering.attr.judge import fill_subject

    return tuple((k, fill_subject(desc, subject), v) for k, desc, v in task.locality)


def wilson(k: int, n: int) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    z = 1.96
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def main() -> None:
    from diffusion_ao.steering.attr.judge import (changed_fraction, fill_subject, judge_request, local_changed,
                                                  parse_judge, success)
    from diffusion_ao.steering.attr.tasks import parse_tasks
    from diffusion_ao.t3.label import make_label_vlm

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--prepare-run", default=None, help="101 run dir (judge validation)")
    ap.add_argument("--gen-run", default=None, help="103 run dir(s) (comma-separated)")
    ap.add_argument("--keys", default="configs/api_keys.json")
    ap.add_argument("--provider", default=None)
    ap.add_argument("--batch", action=argparse.BooleanOptionalAction, default=None, help="Batch API (default: api.use_batch)")
    ap.add_argument("--metrics", action=argparse.BooleanOptionalAction, default=True,
                    help="Compute LPIPS, DreamSim and CLIP score (uses a GPU if available)")
    ap.add_argument("--resume", default=None)
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--emit-run-dir", default=None)
    add_path_args(ap)
    args = ap.parse_args()
    apply_path_args(args)

    cfg = load_config(args.config)
    tasks = {t.name: t for t in parse_tasks(cfg.steering_attr.tasks)}
    sources = []      # (run dir, row)
    if args.prepare_run:
        for r in read_jsonl(Path(args.prepare_run) / "judge_check" / "manifest.jsonl"):   # image is relative to the run dir
            sources.append((Path(args.prepare_run), {**r, "kind": "judge_check"}))
    gen_dirs = [Path(x) for x in (args.gen_run or "").split(",") if x.strip()]
    seen_ref = set()
    for d in gen_dirs:
        for r in read_jsonl(d / "manifest.jsonl"):
            if r["method"] in REFS:      # reference rows share images across runs (106 points to 103 images); count once
                k = (*ref_key(r), r["method"])
                if k in seen_ref:
                    continue
                seen_ref.add(k)
            sources.append((d, {**r, "kind": "gen"}))
    if not sources:
        raise SystemExit("--prepare-run or --gen-run is required")
    run = ExperimentRun(name=f"attr_steer_eval_{args.run_name or cfg.run_name}", config=cfg.to_dict(),
                        results_root=cfg.results_root, existing_dir=args.resume,
                        description=f"Global-attribute steering judging (judge validation {bool(args.prepare_run)}, generation "
                                    f"{[d.name for d in gen_dirs]}, {len(sources)} images)")
    if args.emit_run_dir:
        Path(args.emit_run_dir).write_text(f"{run.dir}\n", encoding="utf-8")

    def key(d: Path, r: dict) -> str:
        return str(d / r["image"])

    lpath = run.dir / "labels.jsonl"
    labels = {l["key"]: l for l in read_jsonl(lpath)}
    todo = [(d, r) for d, r in sources if key(d, r) not in labels]
    logger.info("Judging %d images (%d already judged)", len(todo), len(labels))
    if todo:
        vlm = make_label_vlm(cfg, "api", args.keys, provider=args.provider, use_batch=args.batch)
        reqs = [judge_request(d / r["image"], fill_subject(tasks[r["task"]].judge, r.get("subject")),
                              locality_of(tasks[r["task"]], r.get("subject"))) for d, r in todo]
        resps = vlm.generate_many(reqs, max_concurrency=cfg.api.max_concurrency, desc="attr steer judge")
        new = []
        for (d, r), resp in zip(todo, resps):
            lab = parse_judge(resp, tasks[r["task"]].locality)
            if lab is not None:
                new.append({"key": key(d, r), **lab})
        append_jsonl(lpath, new)
        labels.update({l["key"]: l for l in new})
        run.add_note("VLM usage", f"{vlm.model} {vlm.usage_summary()}")

    # Preservation metrics (LPIPS / DreamSim vs none of the same group, CLIP score vs the original prompt)
    mpath = run.dir / "preserve.jsonl"
    pres = {m["key"]: m for m in read_jsonl(mpath)}
    gen_rows = [(d, r) for d, r in sources if r["kind"] == "gen"]
    ref_img = {ref_key(r): d / r["image"] for d, r in gen_rows if r["method"] == "none"}
    mtodo = [(d, r) for d, r in gen_rows if r["method"] != "none" and key(d, r) not in pres and ref_key(r) in ref_img]
    if mtodo and args.metrics:
        import torch
        from PIL import Image

        from diffusion_ao.steering.attr.metrics import PreserveMetrics

        pm = PreserveMetrics("cuda" if torch.cuda.is_available() else "cpu", cfg.hf_home)
        new = []
        for i in range(0, len(mtodo), 16):
            chunk = mtodo[i:i + 16]
            ims = [Image.open(d / r["image"]).convert("RGB") for d, r in chunk]
            refs_ = [Image.open(ref_img[ref_key(r)]).convert("RGB") for d, r in chunk]
            lp, ds = pm.pairs(ims, refs_)
            cs = pm.clip_scores(ims, [r.get("base_text") or r["text"] for _, r in chunk])
            new += [{"key": key(d, r), "lpips": a, "dreamsim": b, "clip": c}
                    for (d, r), a, b, c in zip(chunk, lp, ds, cs)]
        append_jsonl(mpath, new)
        pres.update({m["key"]: m for m in new})
        del pm
    ref0_img = {ref_key(r): d / r["image"] for d, r in gen_rows if r["method"] == "shift" and r["alpha"] == 0}
    m0todo = [(d, r) for d, r in gen_rows if r["method"] == "shift" and r["alpha"] and ref_key(r) in ref0_img
              and key(d, r) + "#s0" not in pres]
    if m0todo and args.metrics:
        import torch
        from PIL import Image

        from diffusion_ao.steering.attr.metrics import PreserveMetrics

        pm = PreserveMetrics("cuda" if torch.cuda.is_available() else "cpu", cfg.hf_home)
        new = []
        for i in range(0, len(m0todo), 16):
            chunk = m0todo[i:i + 16]
            ims = [Image.open(d / r["image"]).convert("RGB") for d, r in chunk]
            refs_ = [Image.open(ref0_img[ref_key(r)]).convert("RGB") for d, r in chunk]
            lp, ds = pm.pairs(ims, refs_)
            new += [{"key": key(d, r) + "#s0", "lpips": a, "dreamsim": b} for (d, r), a, b in zip(chunk, lp, ds)]
        append_jsonl(mpath, new)
        pres.update({m["key"]: m for m in new})
        del pm

    # Judge validation
    jc = [(d, r) for d, r in sources if r["kind"] == "judge_check"]
    if jc:
        rows = []
        for name in tasks:
            sub = [(r, labels.get(key(d, r))) for d, r in jc if r["task"] == name]
            sub = [(r, l) for r, l in sub if l is not None]
            if not sub:
                continue
            pos = [l["target"] == "yes" for r, l in sub if r["label"] == "pos"]
            neg = [l["target"] == "no" for r, l in sub if r["label"] == "neg"]
            rows.append({"task": name, "question": tasks[name].judge, "positive images": len(pos),
                         "yes rate (positive)": round(float(np.mean(pos)), 3) if pos else None,
                         "negative images": len(neg), "no rate (negative)": round(float(np.mean(neg)), 3) if neg else None,
                         "accuracy": round(float(np.mean(pos + neg)), 3)})
        run.add_result_table("Judge validation (images of prompts with the positive / negative phrase)", rows)

    # Aggregate generations
    gen = [(d, r) for d, r in sources if r["kind"] == "gen"]
    if gen:
        checks, ops = {}, {}
        for d in gen_dirs:
            for c in read_jsonl(d / "checks.jsonl"):
                checks[str(d / c["image"])] = c
            op_path = d / "operating_points.json"
            if op_path.exists():
                ops[str(d)] = json.loads(op_path.read_text(encoding="utf-8"))
        refs = {}
        for d, r in gen:
            if r["method"] == "none":
                refs[ref_key(r)] = labels.get(key(d, r))
        acc: dict[tuple, dict[str, list]] = defaultdict(lambda: defaultdict(list))
        for d, r in gen:
            lab = labels.get(key(d, r))
            if lab is None:
                continue
            g = acc[(r["set"], r["task"], r["direction"], r["method"], r["alpha"])]
            ok = success(r["direction"], lab["target"])
            g["success"].append(ok)
            ref = refs.get(ref_key(r))
            if ref is not None and r["method"] != "none":
                ch = changed_fraction(lab, ref)
                if ch is not None:
                    g["changed"].append(ch)
                lc = local_changed(lab, ref, [k for k, _, _ in tasks[r["task"]].locality])
                if lc is not None:
                    g["local"].append(lc)
            pm_ = pres.get(key(d, r))
            if pm_ is not None:
                for k in ("lpips", "dreamsim", "clip"):
                    g[k].append(pm_[k])
                if 0.15 <= pm_["dreamsim"] <= 0.30:
                    g["band_success"].append(ok)
            p0 = pres.get(key(d, r) + "#s0")
            if p0 is not None:
                g["lpips_s0"].append(p0["lpips"])
                g["dreamsim_s0"].append(p0["dreamsim"])
            c = checks.get(key(d, r))
            thr = (ops.get(str(d)) or {}).get("grid_threshold")
            flag = False
            if c is not None and thr is not None:
                flag = bool(c["collapsed"] or c["grid_ratio"] > thr)
                g["flag"].append(flag)
            g["success_ok"].append(bool(ok and not flag))
        has_local = any(g["local"] for g in acc.values())
        table = []
        for (s, task, direction, method, alpha), g in sorted(
                acc.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2], kv[0][3], kv[0][4] or 0)):
            n, k = len(g["success"]), int(sum(g["success"]))
            k_ok = int(sum(g["success_ok"]))
            lo, hi = wilson(k_ok, n)
            table.append({"set": s, "task": task, "direction": direction, "method": method,
                          "alpha": alpha if alpha is not None else "-", "images": n,
                          "success": round(k_ok / n, 3) if n else None,
                          "95% CI": f"[{lo:.2f}, {hi:.2f}]" if n else None,
                          "success (judge only)": round(k / n, 3) if n else None,
                          "spillover (changed)": round(float(np.mean(g["changed"])), 3) if g["changed"] else None,
                          **({"locality (changed)": round(float(np.mean(g["local"])), 3) if g["local"] else None}
                             if has_local else {}),
                          "collapse or aliasing": round(float(np.mean(g["flag"])), 3) if g["flag"] else None,
                          "LPIPS": round(float(np.mean(g["lpips"])), 3) if g["lpips"] else None,
                          "DreamSim": round(float(np.mean(g["dreamsim"])), 3) if g["dreamsim"] else None,
                          "CLIP": round(float(np.mean(g["clip"])), 2) if g["clip"] else None})
            run.log_metric({"set": s, "task": task, "direction": direction, "method": method,
                            "alpha": alpha if alpha is not None else "", "n": n, "success": k / n if n else "",
                            "success_ok": k_ok / n if n else "",
                            "changed": float(np.mean(g["changed"])) if g["changed"] else "",
                            "local_changed": float(np.mean(g["local"])) if g["local"] else "",
                            "flagged": float(np.mean(g["flag"])) if g["flag"] else ""})
        run.add_result_table("task x direction x method x alpha (success = fraction of images judged with the attribute for add / "
                             "without it for cancel and not collapsed / aliased; CI is its 95% interval)", table)
        s0 = [{"set": k[0], "task": k[1], "direction": k[2], "alpha": k[4], "images": len(g["lpips_s0"]),
               "LPIPS (vs strength 0)": round(float(np.mean(g["lpips_s0"])), 3),
               "DreamSim (vs strength 0)": round(float(np.mean(g["dreamsim_s0"])), 3)}
              for k, g in sorted(acc.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2], kv[0][4] or 0))
              if k[3] == "shift" and g["lpips_s0"]]
        if s0:
            run.add_result_table("SHIFT preservation (relative to SHIFT's own strength-0 image; strength 0 vs none is the shift alpha 0 row above)",
                                 s0)
        band: dict[tuple, list[bool]] = defaultdict(list)
        for (s_, task, direction, method, alpha), g in acc.items():
            band[(s_, task, direction, method)] += g["band_success"]
        run.add_result_table("Success on images with DreamSim 0.15-0.30 (all strengths)",
                             [{"set": k[0], "task": k[1], "direction": k[2], "method": k[3], "images": len(v),
                               "success": round(float(np.mean(v)), 3) if v else None}
                              for k, v in sorted(band.items()) if k[3] not in ("none",)])
        op_rows = []
        for d, o in ops.items():
            for k2, v in sorted((o.get("points") or {}).items()):
                task, direction, method = k2.split("/")
                a = (v or {}).get("alpha")
                g = acc.get(("dev", task, direction, method, a)) if a is not None else None
                if o.get("alphas_used") or (a is not None and g is None):   # skip eval runs (strengths taken from dev)
                    continue
                op_rows.append({"task": task, "direction": direction, "method": method, "operating-point alpha": a if a is not None else "-",
                                "success (dev)": round(float(np.mean(g["success"])), 3) if g and g["success"] else None,
                                "collapse or aliasing (dev)": (v or {}).get("rate")})
        if op_rows:
            run.add_result_table("Success at operating points (103 rule)", op_rows)
        _plot(run, table)
    run.add_note("Judge", "One API VLM request asks the task question (yes / no) plus subject kind, art style, indoor / outdoor "
                 "and framing. Spillover = fraction changed from the no-steering (none) answer of the same group")
    run.add_note("Preservation", "LPIPS (AlexNet) and DreamSim vs none of the same group; CLIP score (ViT-L/14, cos x 100) vs the original prompt (no phrase)")
    loc = {name: [k for k, _, _ in t.locality] for name, t in tasks.items() if t.locality}
    if loc:
        run.add_note("Locality", f"per-task items {loc} asked in the judge request; fraction changed from the none answer of the same group")
    run.finalize(settings={"prepare_run": args.prepare_run, "gen_runs": [str(d) for d in gen_dirs],
                           "images": len(sources), "labels": len(labels)})
    logger.info("Done -> %s", run.dir)


def _plot(run, table: list[dict]) -> None:
    from diffusion_ao.block_roles.aggregate import GRID, INK, INK_2, _plt

    plt, _ = _plt()
    colors = {"ao": "#2a78d6", "diffmean": "#1baf7a", "random": "#eb6834", "ao_untrained": "#eda100",
              "shift": "#e87ba4", "slider": "#6250d6", "slider_all": "#a99be8", "vlm_grad": "#008300", "ao_opt": "#2a78d6",
              "ao_opt_untrained": "#eda100", "vlm_opt": "#008300"}
    keys = sorted({(r["set"], r["direction"]) for r in table})
    for s, direction in keys:
        sub = [r for r in table if r["set"] == s and r["direction"] == direction]
        names = sorted({r["task"] for r in sub})
        swept = any(len({r["alpha"] for r in sub if r["method"] == m and r["task"] == t and r["alpha"] != "-"
                         and not (m == "shift" and r["alpha"] == 0)}) > 1
                    for m in {r["method"] for r in sub} for t in names)
        if not swept:
            _bars(run, sub, names, s, direction, colors)
            continue
        fig, axes = plt.subplots(1, len(names), figsize=(3.6 * len(names), 3.2), squeeze=False)
        for ax, name in zip(axes[0], names):
            rs = [r for r in sub if r["task"] == name]
            for m in sorted({r["method"] for r in rs if r["alpha"] != "-"}):
                pts = sorted((r["alpha"], r["success"]) for r in rs if r["method"] == m and r["success"] is not None)
                if pts:
                    ax.plot([p[0] for p in pts], [p[1] for p in pts], marker="o", linewidth=2,
                            color=colors.get(m, INK), label=m)
            for m, ls in (("none", ":"), ("prompt", "--")):
                v = next((r["success"] for r in rs if r["method"] == m), None)
                if v is not None:
                    ax.axhline(v, color=INK_2, linestyle=ls, linewidth=1, label=m)
            ax.set_xscale("log", base=2)
            ax.set_ylim(-0.02, 1.02)
            ax.set_title(f"{name} ({direction})", color=INK, fontsize=10, loc="left")
            ax.set_xlabel("strength (vectors: ‖δ‖ / mean token norm)")
            ax.grid(axis="y", color=GRID, linewidth=0.8)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
        axes[0][0].set_ylabel("success rate")
        axes[0][-1].legend(frameon=False, fontsize=7, loc="upper left", bbox_to_anchor=(1.0, 1.0))
        fig.tight_layout()
        run.save_plot(fig, f"success_{s}_{direction}", f"{s} / {direction}: success vs strength (collapse excluded; dotted = no steering, "
                                                       "dashed = phrase appended (negative prompt for cancel); x units differ per method)")


def _bars(run, sub: list[dict], names: list[str], s: str, direction: str, colors: dict) -> None:
    """One strength per method (eval): bar chart of success (collapse excluded) and collapse / aliasing rate per method."""
    from diffusion_ao.block_roles.aggregate import GRID, INK, INK_2, _plt

    plt, _ = _plt()
    order = ["none", "prompt", "opposite", "ao_lora", "ao_lora3", "vlm_lora", "ao_lora_both", "vlm_lora_both",
             "ao_lora_same", "ao_lora_untrained", "ao_mdelta", "vlm_mdelta", "ao_opt", "vlm_opt", "ao", "diffmean",
             "ao_opt_untrained", "random", "slider", "slider_all", "shift"]
    rows = [r for r in sub if not (r["method"] == "shift" and r["alpha"] == 0)]
    methods = [m for m in order if any(r["method"] == m for r in rows)] + sorted(
        {r["method"] for r in rows} - set(order))
    fig, axes = plt.subplots(1, len(names), figsize=(4.2 * len(names), 3.4), squeeze=False)
    for ax, name in zip(axes[0], names):
        xs = range(len(methods))
        for i, m in enumerate(methods):
            r = next((r for r in rows if r["task"] == name and r["method"] == m), None)
            if r is None or r["success"] is None:
                continue
            ax.bar(i, r["success"], width=0.7, color=colors.get(m, INK_2))
            if r["collapse or aliasing"] is not None:
                ax.plot([i - 0.35, i + 0.35], [r["collapse or aliasing"]] * 2, color=INK, linewidth=1.5)
        ax.set_xticks(list(xs))
        ax.set_xticklabels(methods, rotation=60, ha="right", fontsize=7)
        ax.set_ylim(0, 1.02)
        ax.set_title(f"{name} ({direction})", color=INK, fontsize=10, loc="left")
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0][0].set_ylabel("success rate (bar) / collapse (line)")
    fig.tight_layout()
    run.save_plot(fig, f"success_{s}_{direction}", f"{s} / {direction}: success per method (bars; collapse / aliasing excluded) and "
                                                   "collapse-or-aliasing rate (lines)")


if __name__ == "__main__":
    main()
