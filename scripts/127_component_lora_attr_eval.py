#!/usr/bin/env python
"""[API, GPU] 127: run the component-restricted LoRA steering (125 --param lora) through the same
evaluation as whole-model steering.

Phases (--phase):
  prompts  : per attribute, have an LLM write --n-eval + --n-judge pairs of "a prompt that contains the target element
             but does not specify the attribute value" and "the same prompt with the value added"
             (`steering/attr/component_eval.py`). No judge-based filtering. As in whole-model steering (101), eval uses
             --eval-seeds images per pair (default 100 pairs x 2 = 200 images) and judge validation uses another 50
             pairs. Outputs in the run dir: items.jsonl (pairs per attribute), prompts.json (101 format; task =
             direction; eval / judge_check rows get pos = prompt with v_b added, neg = prompt with v_a added), and
             tasks.json (steering_attr.tasks for 104). API only.
  generate : generate the neutral prompts of --prompts-run with the LoRA of --lora-run (vectors.pt) for 8 directions x
             3 sets x --mults, added at all 28 steps. References (none = neutral prompt, prompt = v_b added, opposite =
             v_a added) use the same seed. Writes manifest.jsonl, checks.jsonl (grid_ratio and collapse; references
             none and prompt) and operating_points.json (aliasing threshold = 99th percentile of none grid_ratio) in
             the 103 format. For the judge-validation pairs (separate prompts from eval, as in 101), images of the
             prompts with v_b / v_a added are written to 104's judge_check/manifest.jsonl (pos / neg). `--resume` skips
             prompts already written. GPU.
Then run 104 (`--prepare-run <generate run> --gen-run <generate run>`) and 116 (`--source llm`) with
configs/component_steering_eval.yaml (steering_attr.tasks = tasks.json).

Examples:
    python scripts/127_component_lora_attr_eval.py --config configs/component_steering.yaml --phase prompts --n 100
    python scripts/127_component_lora_attr_eval.py --config ... --phase generate --prompts-run <prompts> --lora-run <125 lora run>
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import logging
import sys
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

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

MULTS = "0.25,0.5,0.75,1,1.25,1.5,1.75,2,3,4"     # fine grid up to 2, plus 3 / 4 to observe collapse
MANIFEST, JUDGE = "manifest.jsonl", "judge_check/manifest.jsonl"


def _script125():
    spec = importlib.util.spec_from_file_location("steer125", Path(__file__).resolve().parent / "125_component_steer_opt.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def read_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: Path, obj) -> None:
    retry_write(lambda: path.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8"), path)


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


# ---- prompts ------------------------------------------------------------------------------------


def run_prompts(args, cfg, run: ExperimentRun) -> None:
    from diffusion_ao.api.clients import create_client
    from diffusion_ao.steering.attr.component_eval import eval_tasks, neutral_requests, parse_neutral, task_items
    from diffusion_ao.steering.attr.component_opt import DIRECTIONS, THEMES

    attrs = args.attributes.split(",") if args.attributes else list(DIRECTIONS)
    provider = args.provider or cfg.api.provider
    client = create_client(provider, cfg.api.model_for(provider), keys_path=args.keys, cache_dir=cfg.api_cache_dir,
                           reasoning_effort=cfg.api.reasoning_effort, use_batch=False)
    prompts, all_rows, table, examples = {}, [], [], []
    for attr in attrs:
        need = args.n_eval + args.n_judge
        rows, reasons, seen, offset, tries = [], {}, set(), 0, 0
        while len(rows) < need and tries < args.tries:
            n_req = int(np.ceil((need - len(rows)) * 1.5 / args.per_request))
            resps = client.generate_many(neutral_requests(attr, n_req, args.per_request, offset),
                                         max_concurrency=cfg.api.max_concurrency, desc=f"127 prompts {attr}")
            themes = [THEMES[i % len(THEMES)] for i in range(offset, offset + n_req)]
            new, why = parse_neutral(attr, resps, themes, seen)
            rows += new[:need - len(rows)]
            for k, v in why.items():
                reasons[k] = reasons.get(k, 0) + v
            offset += n_req
            tries += 1
        if len(rows) < need:
            raise SystemExit(f"{attr}: only {len(rows)} pairs produced (need {need}; rejection reasons {reasons})")
        prompts.update(task_items(attr, rows, args.n_eval, args.eval_seeds))
        all_rows += [{"attribute": attr, "index": i, **r} for i, r in enumerate(rows)]
        table.append({"attribute": attr, "pairs (eval + judge check)": f"{args.n_eval} + {len(rows) - args.n_eval}", "requests": offset, "themes": len({r["theme"] for r in rows}),
                      "rejection reasons": ", ".join(f"{k} {v}" for k, v in sorted(reasons.items())) or "-"})
        examples += [{"attribute": attr, "neutral prompt": r["text"][:110], "subject": r.get("subject") or "-",
                      **{f"{v}": r["values"][v][:110] for v in r["values"]}} for r in rows[:2]]
        logger.info("[127 prompts] %s %d pairs (rejected %s)", attr, len(rows), reasons)
    append_jsonl(run.dir / "items.jsonl", all_rows)
    write_json(run.dir / "prompts.json", prompts)
    write_json(run.dir / "tasks.json", eval_tasks(attrs))
    run.add_result_table("Pairs per attribute", table)
    run.add_result_table("Pair examples (first 2 per attribute)", examples)
    run.add_note("LLM usage", f"{client.model} {client.usage_summary()}")
    run.add_note("Outputs", "items.jsonl (pairs per attribute), prompts.json (101 format; task = direction), tasks.json (steering_attr.tasks for 104)")


# ---- generate -----------------------------------------------------------------------------------


def run_checks(run_dir: Path, rows: list[dict], workers: int = 16) -> list[dict]:
    """grid_ratio and collapse check of every image (same as 103's `run_checks`; add only, so references are none and prompt of the same group)."""
    from collections import defaultdict
    from concurrent.futures import ThreadPoolExecutor

    from PIL import Image

    from diffusion_ao.steering.attr.aliasing import collapse_check, grid_ratio

    groups: dict[tuple, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        groups[(r["set"], r["direction"], r["task"], r["prompt_id"], r["seed"])][r["method"]].append(r)

    def one(item):
        key, by = item
        try:
            refs = [Image.open(run_dir / by[n][0]["image"]).convert("RGB") for n in ("none", "prompt") if by.get(n)]
            return [{"image": r["image"], "grid_ratio": grid_ratio(im), **collapse_check(im, refs)}
                    for rs in by.values() for r in rs for im in [Image.open(run_dir / r["image"]).convert("RGB")]]
        except OSError as e:
            logger.warning("Cannot read images for the check %s: %s", key, e)
            return []

    with ThreadPoolExecutor(workers) as ex:
        return [c for cs in ex.map(one, groups.items()) for c in cs]


def run_generate(args, cfg, run: ExperimentRun) -> None:
    from diffusion_ao.steering.attr.aliasing import threshold_from_base
    from diffusion_ao.steering.attr.component_eval import judge_plan, plan_item, task_name
    from diffusion_ao.steering.attr.component_opt import DIRECTIONS

    s125 = _script125()
    lora_run = Path(args.lora_run)
    param = read_json(lora_run / "param.json")
    if param.get("param") != "lora":
        raise SystemExit(f"{lora_run} is not a LoRA run: {param}")
    vectors = torch.load(lora_run / s125.VECTORS)
    prompts = read_json(Path(args.prompts_run) / "prompts.json")
    attrs = args.attributes.split(",") if args.attributes else list(DIRECTIONS)
    mults = [float(x) for x in args.mults.split(",")]
    plans, jplans = [], []                       # (attribute, (prompt id, seed), batches, rows) / (attribute, prompts, rows)
    for attr in attrs:
        (va, vb), _ = DIRECTIONS[attr]
        t1, t2 = task_name(attr, va, vb), task_name(attr, vb, va)
        if t1 not in prompts or t2 not in prompts:
            raise SystemExit(f"prompts.json of {args.prompts_run} has no tasks for {attr}")
        for split in ("eval", "judge_check"):
            by = {t: {(x["id"], x["seed"]): x for x in prompts[t][split]} for t in (t1, t2)}
            for k in [(x["id"], x["seed"]) for x in prompts[t1][split]][:args.limit or None]:
                if split == "eval":
                    plans.append((attr, k, *plan_item(attr, {t1: by[t1][k], t2: by[t2][k]}, s125.SETS, mults)))
                else:
                    jplans.append((attr, *judge_plan(attr, {t1: by[t1][k], t2: by[t2][k]})))
    man = run.dir / MANIFEST
    done = Counter((r["task"], r["prompt_id"]) for r in read_jsonl(man))   # rows of one prompt are written together

    def finished(rows: list[dict]) -> bool:
        return all(done[k] >= v for k, v in Counter((r["task"], r["prompt_id"]) for r in rows).items())

    todo = [p for p in plans if not finished(p[3])]
    jdone = {r["image"] for r in read_jsonl(run.dir / JUDGE)}
    jtodo = [p for p in jplans if not all(r["image"] in jdone for r in p[2])]
    logger.info("[127 generate] eval %d prompts (%d done), %d images each; judge check %d prompts (%d done)", len(plans),
                len(plans) - len(todo), len(plans[0][3]) if plans else 0, len(jplans), len(jplans) - len(jtodo))
    if todo or jtodo:
        texts = list(dict.fromkeys([t for _, _, bs, _ in todo for b in bs for t in b["texts"]]
                                   + [t for _, ts, _ in jtodo for t in ts]))
        backend = s125.load_backend(args, cfg, texts)
        sargs = SimpleNamespace(param="lora", device=args.device)
        steers = {}                              # direction -> steering matching the batch rows (row layout does not depend on the prompt)
        retry_mkdir(run.dir / "judge_check")
        for attr, ts, rows in jtodo:              # judge validation (no steering; prompts with v_a / v_b added)
            ims = s125.generate_rows(backend, ts, int(rows[0]["seed"]), lambda sl: None, chunk=args.chunk)
            for r in rows:
                path = run.dir / r["image"]
                retry_mkdir(path.parent)
                retry_write(lambda im=ims[r["gen"]], path=path: im.save(path), path)
            append_jsonl(run.dir / JUDGE, [{k: v for k, v in r.items() if k != "gen"} for r in rows])
        t0 = time.time()
        for n, (attr, pid, batches, rows) in enumerate(todo):
            ims = []
            for b in batches:
                sk = (b["key"], len(b["rows"]))
                if sk not in steers:
                    steers[sk] = s125.row_steer(sargs, cfg, backend, vectors, b["key"], b["rows"])
                ims.append(s125.generate_rows(backend, b["texts"], int(rows[0]["seed"]), steers[sk], chunk=args.chunk))
            out = []
            for r in rows:
                path = run.dir / r["image"]
                retry_mkdir(path.parent)
                im = ims[r["gen"][0]][r["gen"][1]]
                retry_write(lambda im=im, path=path: im.save(path), path)
                out.append({k: v for k, v in r.items() if k != "gen"})
            append_jsonl(man, out)
            if (n + 1) % 10 == 0:
                el = time.time() - t0
                logger.info("[127 generate] %d/%d prompts %.0f s (ETA %.0f min)", n + 1, len(todo), el,
                            el / (n + 1) * (len(todo) - n - 1) / 60)
        del backend
        torch.cuda.empty_cache()
    rows = read_jsonl(man)
    checks = run_checks(run.dir, rows)
    retry_write(lambda: (run.dir / "checks.jsonl").write_text(
        "".join(json.dumps(c, ensure_ascii=False) + "\n" for c in checks), encoding="utf-8"), run.dir / "checks.jsonl")
    cmap = {c["image"]: c for c in checks}
    thr = threshold_from_base([cmap[r["image"]]["grid_ratio"] for r in rows if r["method"] == "none" and r["image"] in cmap])
    write_json(run.dir / "operating_points.json", {"grid_threshold": thr, "points": {}, "alphas_used": None})
    tab = Counter((r["task"], r["method"]) for r in rows)
    run.add_result_table("Images per task x method (all strengths)",
                         [{"task": t, "method": m, "images": n} for (t, m), n in sorted(tab.items())])
    run.add_note("LoRA", f"{lora_run} ({param}). sets {list(s125.SETS)} x strengths {mults}, conditional CFG branch only, all 28 steps")
    run.add_note("Aliasing threshold", f"grid_ratio > {thr:.3f} (99th percentile of none images)")
    run.add_note("Prompts", f"prompts.json of {args.prompts_run} (steering on neutral prompts; prompt = v_b added, opposite = v_a added)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--phase", choices=["prompts", "generate"], required=True)
    ap.add_argument("--attributes", default=None, help="Comma-separated (default: all 4 attributes)")
    ap.add_argument("--n-eval", type=int, default=100, help="prompts: eval pairs per attribute (corresponds to 101's heldout 50 + COCO 50)")
    ap.add_argument("--eval-seeds", type=int, default=2, help="prompts: seeds per eval pair (same as 101's eval_seeds)")
    ap.add_argument("--n-judge", type=int, default=50, help="prompts: judge-validation pairs per attribute (same as 101's n_judge_check)")
    ap.add_argument("--per-request", type=int, default=20, help="prompts: prompts requested per LLM request")
    ap.add_argument("--tries", type=int, default=6, help="prompts: max number of request rounds")
    ap.add_argument("--prompts-run", default=None, help="generate: run dir of the prompts phase")
    ap.add_argument("--lora-run", default=None, help="generate: trained 125 --param lora run dir (vectors.pt, param.json)")
    ap.add_argument("--mults", default=MULTS, help="generate: strengths (comma-separated)")
    ap.add_argument("--limit", type=int, default=None, help="generate (reduced run): max eval / judge-validation prompts per attribute")
    ap.add_argument("--chunk", type=int, default=8, help="generate: rows per generation batch")
    ap.add_argument("--keys", default="configs/api_keys.json")
    ap.add_argument("--provider", default=None)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--emit-run-dir", default=None)
    ap.add_argument("--device", default="cuda")
    add_path_args(ap)
    args = ap.parse_args()
    apply_path_args(args)
    if args.phase == "generate" and not (args.prompts_run and args.lora_run):
        raise SystemExit("generate requires --prompts-run and --lora-run")
    cfg = load_config(args.config)
    run = ExperimentRun(name=f"component_lora_attr_eval_{args.phase}_{args.run_name or cfg.run_name}", config=cfg.to_dict(),
                        results_root=cfg.results_root, existing_dir=args.resume,
                        description=("Component-restricted LoRA steering evaluated like whole-model steering"
                                     f" ({args.phase})"))
    if args.emit_run_dir:
        Path(args.emit_run_dir).write_text(f"{run.dir}\n", encoding="utf-8")
    t0 = time.time()
    (run_prompts if args.phase == "prompts" else run_generate)(args, cfg, run)
    run.finalize(settings={**{k: v for k, v in vars(args).items() if k not in ("keys", "emit_run_dir")},
                           "seconds": round(time.time() - t0)})
    logger.info("Done -> %s", run.dir)


if __name__ == "__main__":
    main()
