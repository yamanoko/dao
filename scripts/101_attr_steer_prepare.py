#!/usr/bin/env python
"""[GPU] 101: Prepare global-attribute steering.

- Per task, select prompts that do not specify the attribute (create 50, dev 32, judge check 50,
  eval 100 x 2 seeds).
- Generate the create prompts with the positive / negative phrase appended up to the AO step, and use the
  AO answers as target / contrast (following LatentQA).
- For judge validation, generate images of the prompts with the positive / negative phrase appended
  (50 + 50 per task).
- Measure the delta strength unit s (mean image-token norm at block inject_layer).
- Object-attribute tasks (edit): use per-prompt LLM-rewritten prompts (subject, pos, neg in prompts.json)
  and measure whether the AO separates presence / absence of the attribute (gate 0, auc.json).
- `--auc-from <101 run>`: only compute the gate-0 AUC on that run's prompts (to check the threshold).
- `--vlm-auc`: also add to auc.json the AUC of a same-size VLM reading the step's x0-hat of the same
  prompts (vlm_auc, vlm_auc_mean). scale.json also records per-block s (block_scales) for multi-block deltas.
Outputs in the run dir: prompts.json, targets.jsonl, scale.json, auc.json, judge_check/manifest.jsonl and images.

Examples:
    python scripts/101_attr_steer_prepare.py --config configs/steering.yaml
    python scripts/101_attr_steer_prepare.py --config ... --tasks night --limit 2      # reduced run
"""
from __future__ import annotations

import argparse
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

DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}


def resolve_ckpt(cfg, arg: str | None) -> str:
    ckpt = arg or cfg.steering_attr.checkpoint or cfg.minimal_pairs.checkpoint
    if not ckpt:
        raise SystemExit("Specify the AO checkpoint with --checkpoint or steering_attr.checkpoint")
    return str(ckpt)


def load_backend(cfg, texts: list[str], device: str):
    from diffusion_ao.steering.train import DiffusionBackend

    dtype = DTYPES[cfg.diffusion.dtype]
    if cfg.diffusion.is_flux2:
        from diffusion_ao.dm import flux2

        pipe = flux2.load_pipeline(cfg.diffusion.model_id, dtype, device)
    else:
        from diffusers import StableDiffusion3Pipeline

        pipe = StableDiffusion3Pipeline.from_pretrained(cfg.diffusion.model_id, torch_dtype=dtype)
        pipe.to(device)
        pipe.set_progress_bar_config(disable=True)
    backend = DiffusionBackend.from_pipe(pipe, cfg, list(dict.fromkeys(texts)), device)
    pipe.transformer.requires_grad_(False)
    pipe.transformer.eval()
    torch.cuda.empty_cache()
    return backend


def load_reader(cfg, ckpt: str, step: int, backend, variant: str, device: str):
    from diffusion_ao.block_roles.ao import AoReader
    from diffusion_ao.steering.objective import AoScorer, load_oracle

    oracle = load_oracle(ckpt, cfg.training.decoder_model_id, variant, DTYPES[cfg.diffusion.dtype], device,
                         ao_checkpointing=False)
    return AoReader(AoScorer(oracle, device=device, stream="img"), float(backend.sigmas[step]), step)


def resolve_step(ckpt: str) -> int:
    from diffusion_ao.steering.objective import selector_from_checkpoint

    steps = [int(s) for s in selector_from_checkpoint(ckpt).get("step_indices", [])]
    if len(steps) != 1:
        raise SystemExit(f"checkpoint step_indices {steps} is not a single step")
    return steps[0]


def write_json(path: Path, obj) -> None:
    retry_write(lambda: path.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8"), path)


def write_auc(run, auc: dict, gate: float) -> None:
    """Write gate-0 results (auc.json and table). pass = mean AUC over questions >= gate."""
    for v in auc.values():
        v["pass"] = bool(v["auc_mean"] >= gate)
    write_json(run.dir / "auc.json", {"gate_auc": gate, "tasks": auc})
    run.add_result_table(f"gate 0: AUC of AO answers (attribute prompt vs opposite prompt, step activations; pass if mean >= {gate})", [
        {"task": name, "prompts": v["n"], **{f"Q{j + 1}": a for j, a in enumerate(v["auc"])}, "mean": v["auc_mean"],
         "pass": v["pass"], **({"VLM mean": v["vlm_auc_mean"], "AO - VLM": round(v["auc_mean"] - v["vlm_auc_mean"], 4)}
                              if "vlm_auc_mean" in v else {})} for name, v in auc.items()])
    logger.info("gate 0: %s", {k: (v["auc_mean"], v["pass"]) for k, v in auc.items()})


def auc_only(cfg, args, run, tasks, ckpt: str, step: int) -> None:
    """`--auc-from`: compute only the gate-0 AUC on the create prompts of an existing 101 run."""
    from diffusion_ao.steering.attr.tasks import PromptSets
    from diffusion_ao.steering.attr.vectors import answer_auc

    sa = cfg.steering_attr
    src = json.loads((Path(args.auc_from) / "prompts.json").read_text(encoding="utf-8"))
    tasks = [t for t in tasks if t.name in src and len(t.answers) == len(t.questions)]
    sets = {t.name: PromptSets.from_dict(src[t.name]) for t in tasks}
    if args.limit:
        sets = {k: PromptSets(create=v.create[:args.limit]) for k, v in sets.items()}
    texts = [f(x) for t in tasks for x in sets[t.name].create for f in (t.pos_of, t.neg_of)]
    backend = load_backend(cfg, texts, args.device)
    reader = load_reader(cfg, ckpt, step, backend, "trained", args.device)
    t0 = time.time()
    auc = {t.name: answer_auc(backend, reader, t, sets[t.name].create, step, sa.read_layer) for t in tasks}
    write_auc(run, auc, sa.gate_auc)
    run.add_note("Prompts", f"create prompts of {args.auc_from} (attribute: positive phrase appended; opposite: negative phrase appended)")
    run.finalize(settings={"auc_from": args.auc_from, "tasks": [t.name for t in tasks], "step": step,
                           "read_layer": sa.read_layer, "limit": args.limit, "seconds": round(time.time() - t0)})
    logger.info("Done -> %s", run.dir)


def main() -> None:
    from diffusion_ao.steering.attr.tasks import load_pools, parse_tasks, select_prompts, subject_of

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--tasks", default=None, help="Comma-separated (default: all of steering_attr.tasks)")
    ap.add_argument("--limit", type=int, default=None, help="Reduced run: truncate each set to this many items")
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--emit-run-dir", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--keys", default="configs/api_keys.json")
    ap.add_argument("--provider", default=None, help="LLM for edit tasks (default: api.provider)")
    ap.add_argument("--auc-from", default=None, help="Existing 101 run (compute only the gate-0 AUC on its prompts)")
    ap.add_argument("--vlm-auc", action="store_true", help="Also compute the AUC of a same-size VLM reading the step's x0-hat")
    add_path_args(ap)
    args = ap.parse_args()
    apply_path_args(args)

    cfg = load_config(args.config)
    sa = cfg.steering_attr
    ckpt = resolve_ckpt(cfg, args.checkpoint)
    step = resolve_step(ckpt)
    tasks = parse_tasks(sa.tasks, args.tasks.split(",") if args.tasks else None)
    run = ExperimentRun(name=f"attr_steer_prepare_{args.run_name or cfg.run_name}", config=cfg.to_dict(),
                        results_root=cfg.results_root,
                        description=f"Global-attribute steering preparation (tasks {[t.name for t in tasks]}, AO {ckpt}, step {step})")
    if args.emit_run_dir:
        Path(args.emit_run_dir).write_text(f"{run.dir}\n", encoding="utf-8")

    t0 = time.time()
    if args.auc_from:
        auc_only(cfg, args, run, tasks, ckpt, step)
        return
    pools = load_pools(cfg)
    annotate, client = None, None
    if any(t.edit is not None for t in tasks):
        from diffusion_ao.api.clients import create_client
        from diffusion_ao.steering.attr.edit import Annotator

        provider = args.provider or cfg.api.provider
        client = create_client(provider, cfg.api.model_for(provider), keys_path=args.keys,
                               cache_dir=cfg.api_cache_dir, reasoning_effort=cfg.api.reasoning_effort,
                               thinking_budget=cfg.api.gemini_thinking_budget)
        annotate = Annotator(client, cfg.api.max_concurrency)
    sets = {}
    for t in tasks:
        s = select_prompts(t, *pools, n_create=sa.n_create, n_dev=sa.n_dev, n_judge=sa.n_judge_check,
                           n_eval_heldout=sa.n_eval_heldout, n_eval_coco=sa.n_eval_coco, eval_seeds=sa.eval_seeds,
                           max_words=sa.max_words, seed=sa.seed, annotate=annotate, max_factor=sa.edit_max_factor)
        if args.limit:
            s = type(s)(**{k: v[:args.limit] for k, v in s.as_dict().items()})
        sets[t.name] = s
    write_json(run.dir / "prompts.json", {name: s.as_dict() for name, s in sets.items()})
    logger.info("Prompt selection %.0f s: %s", time.time() - t0,
                {n: {k: len(v) for k, v in s.as_dict().items()} for n, s in sets.items()})
    if annotate is not None:
        run.add_note("LLM rewriting", f"{client.model}, {annotate.requests} prompts, {client.usage_summary()}")
        run.add_result_table("Rewritten prompt examples (first 3 create prompts per task)", [
            {"task": t.name, "subject": x.get("subject"), "original": x["text"][:80], "attribute": x.get("pos", "")[:90],
             "opposite": (x.get("neg") or "(original)")[:90]}
            for t in tasks if t.edit is not None for x in sets[t.name].create[:3]])

    texts = []
    for t in tasks:
        s = sets[t.name]
        texts += [x["text"] for x in s.create]
        texts += [f(x) for x in s.create + s.judge_check for f in (t.pos_of, t.neg_of)]
    backend = load_backend(cfg, texts, args.device)

    from diffusion_ao.steering.attr.vectors import answer_auc, block_scales, generate_images, target_answers

    scale, bscale = {}, {}
    from diffusion_ao.dm.ops import n_blocks as _n_blocks

    n_blocks = _n_blocks(backend.transformer)
    multi = [b for b in sa.multi.blocks if b < n_blocks]             # s for multi-block deltas (skip missing blocks)
    layers = sorted(set(multi) | {sa.inject_layer})
    for t in tasks:
        cr = sets[t.name].create
        bs = block_scales(backend, [x["text"] for x in cr], [x["seed"] for x in cr], step, layers)
        scale[t.name] = bs[sa.inject_layer]
        bscale[t.name] = {str(b): round(bs[b], 4) for b in multi}
    write_json(run.dir / "scale.json", {"inject_layer": sa.inject_layer, "step": step, "scale": scale,
                                        "block_scales": bscale})
    logger.info("delta unit s: %s", scale)

    # Judge-validation images (positive / negative phrase)
    jdir = run.dir / "judge_check"
    retry_mkdir(jdir)
    rows = []
    for t in tasks:
        items = [(x, sign, f(x)) for x in sets[t.name].judge_check
                 for sign, f in (("pos", t.pos_of), ("neg", t.neg_of))]
        for i in range(0, len(items), sa.batch_size):
            chunk = items[i:i + sa.batch_size]
            ims = generate_images(backend, None, [c[2] for c in chunk], [c[0]["seed"] for c in chunk])
            for (x, sign, text), im in zip(chunk, ims):
                d = jdir / t.name / sign
                retry_mkdir(d)
                path = d / f"{x['id']}_{x['seed']}.png"
                retry_write(lambda im=im, path=path: im.save(path), path)
                rows.append({"task": t.name, "label": sign, "prompt_id": x["id"], "seed": x["seed"], "text": text,
                             "image": str(path.relative_to(run.dir)), **subject_of(x)})
        logger.info("[%s] %d judge-validation images", t.name, len(items))
    retry_write(lambda: (jdir / "manifest.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8"), jdir / "manifest.jsonl")

    # Target answers (AO)
    reader = load_reader(cfg, ckpt, step, backend, "trained", args.device)
    out = []
    for t in tasks:
        res = target_answers(backend, reader, t, sets[t.name].create, step, sa.read_layer, sa.max_new_tokens)
        for r in res:
            out.append({"task": t.name, **r})
        same = sum(qa["target"].strip() == qa["contrast"].strip() for r in res for qa in r["qa"])
        logger.info("[%s] %d target answer pairs (%d with target == contrast)", t.name, sum(len(r["qa"]) for r in res), same)
    retry_write(lambda: (run.dir / "targets.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out), encoding="utf-8"), run.dir / "targets.jsonl")
    auc = {t.name: answer_auc(backend, reader, t, sets[t.name].create, step, sa.read_layer) for t in tasks
           if len(t.answers) == len(t.questions)}
    if args.vlm_auc:
        import gc

        from diffusion_ao.eval.local_vlm import matched_vlm_for
        from diffusion_ao.steering.attr.vlm_grad import VlmScorer, vlm_answer_auc

        del reader
        gc.collect()
        torch.cuda.empty_cache()
        scorer = VlmScorer(matched_vlm_for(cfg.training.decoder_model_id, cfg.eval.x0_vlm.local.model_id),
                           device=args.device)
        tv = time.time()
        for t in tasks:
            if t.name in auc:
                v = vlm_answer_auc(backend, scorer, t, sets[t.name].create, step)
                auc[t.name].update({"vlm_auc": v["auc"], "vlm_auc_mean": v["auc_mean"],
                                    "vlm_margin_pos": v["margin_pos"], "vlm_margin_neg": v["margin_neg"]})
        logger.info("VLM AUC %.0f s: %s", time.time() - tv, {k: v.get("vlm_auc_mean") for k, v in auc.items()})
        del scorer
        run.add_note("VLM AUC", "A same-size VLM reads the step's x0-hat (from the CFG velocity) of the same create prompts "
                     "(attribute and opposite); AUC of the same margin as the AO, m = l(a+) - logsumexp l(a-)")
    write_auc(run, auc, sa.gate_auc)

    table = []
    for t in tasks:
        rs = [r for r in out if r["task"] == t.name]
        pairs = [qa for r in rs for qa in r["qa"]]
        table.append({"task": t.name, "create": len(sets[t.name].create), "dev": len(sets[t.name].dev),
                      "judge check": len(sets[t.name].judge_check), "eval (images)": len(sets[t.name].eval),
                      "target pairs": len(pairs),
                      "target == contrast": sum(qa["target"].strip() == qa["contrast"].strip() for qa in pairs),
                      "s (mean token norm)": round(scale[t.name], 3)})
    run.add_result_table("Preparation per task", table)
    examples = []
    for t in tasks:
        r = next(r for r in out if r["task"] == t.name)
        for qa in r["qa"]:
            examples.append({"task": t.name, "prompt": r["text"][:60], "question": qa["question"],
                             "target (positive)": qa["target"][:120], "contrast (negative)": qa["contrast"][:120]})
    run.add_result_table("Target answer examples (first create prompt)", examples)
    run.add_note("AO checkpoint", f"{ckpt} (step {step}, read block {sa.read_layer})")
    run.add_note("Outputs", "prompts.json (id, text, seed per set; edit tasks also subject, pos, neg, kind), targets.jsonl "
                 "(target and contrast per create prompt x question), scale.json, auc.json (gate 0), "
                 "judge_check/manifest.jsonl and images")
    run.finalize(settings={"tasks": [t.name for t in tasks], "step": step, "read_layer": sa.read_layer,
                           "inject_layer": sa.inject_layer, "limit": args.limit, "seconds": round(time.time() - t0)})
    logger.info("Done -> %s", run.dir)


if __name__ == "__main__":
    main()
