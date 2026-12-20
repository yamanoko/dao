#!/usr/bin/env python
"""[GPU, API] 125: steering of attribution-map components, with the direction optimized against the AO loss.

Phases (--phase):
  pairs   : per direction (attribute, v_a -> v_b), have an LLM write a prompt whose attribute phrase is v_a and the same
            prompt with only that phrase changed to v_b; pairs that pass the checks are appended to pairs.jsonl of
            config pairs_name (up to --n-pairs per direction; append-only). API only.
            --directions restricts the directions; --request-offset starts request numbering after the previous run
            (so cached responses of previous requests are not reused).
  (Between pairs and train, run 108 (a / b images and local-VLM scores) and 124 --by-direction (eval pairs).)
  train   : per component set (ao_top, rand, other_top; k = --k), learn delta (added only at step 6, AO loss). Train /
            dev prompts are pairs not selected by 124 with s(a) < 0, in rank order (--n-train, --n-dev).
  dev     : add the learned delta with multipliers --mults at every step to the dev prompts, measure success and choose
            a multiplier per set.
  eval    : add it with the chosen multiplier to the a prompts of the eval pairs (same seed). a / b are generated in
            the same batch, and distances to a / b are measured.
  Success = the API VLM answers v_b in a two-way choice between v_a and v_b (`component_steps.ab_judge_request`; same
  form as 104, a single image without references, option order shuffled per image), and the API VLM does not judge
  the image broken (same question as 123, with a / b shown as references; in eval the same call also asks about scene
  preservation, keep). Success by local-VLM s > 0 is for reference.
  On dev, LPIPS / DreamSim against the unsteered image are also measured, and the multiplier with the highest success
  among those under each DreamSim cap is reported.
  summary : tables and plots.
  all     : train -> dev -> eval -> summary (pairs is run separately).
--param lora: instead of delta, train and add a component-restricted LoRA (`component_lora`).
  --lora-input residual (input = normalized residual; output = the dims of V head h for a head, fc1 for an MLP) or
  inner (input = the component's inner representation; head V_h -> V_h, MLP fc2). Training, dev, eval and judging
  are the same as for delta. param.json in the run dir pins the setting.
--vectors-from <run dir>: copy vectors.pt / train.csv of a finished run into the new run dir, skip training and redo
  dev / eval on the --mults grid. Stops if the settings, prompts or component sets differ.
--fixed-mult <m>: skip dev and fix the eval multiplier to m for every direction and set (written to chosen.json). Use
  with --vectors-from and --phase eval.
--eval-mults <m1,m2,...>: skip dev and generate / judge the eval pairs for every set x these multipliers (results per
  strength on the eval pairs). The summary eval tables are split by multiplier.

Examples:
    python scripts/125_component_steer_opt.py --config configs/component_steering.yaml --phase pairs --n-pairs 140
    python scripts/125_component_steer_opt.py --config ... --phase all --neutral-run <108> --eval-run <124> --map-spec map.json
    python scripts/125_component_steer_opt.py --config ... --phase all ... --param lora --lora-input inner --mults 0.5,1,2,4,8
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

import numpy as np
import pandas as pd
import torch

from diffusion_ao.block_roles.io import load_meta, save_prompt
from diffusion_ao.config import load_config
from diffusion_ao.io_retry import retry_mkdir, retry_write
from diffusion_ao.paths import add_path_args, apply_path_args
from diffusion_ao.reporting import ExperimentRun

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
SETS = ("ao_top", "rand", "other_top")
PER_PAIR, IMAGES, VLM = "per_pair", "images", "vlm"
VECTORS = "checkpoints/vectors.pt"
AB = "ab_labels.jsonl"              # v_a vs v_b two-way choice (yes / no gives too many yes on images mixing a and b)
DS_LEVELS = (0.3, 0.4, 0.5)          # DreamSim caps for the preservation-matched comparison
CHOSEN = "chosen.json"
KEEP_SKIP = {"render_style": "Does the image look like"}   # excluded from the keep questions (the question about the attribute itself)


def read_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: Path, obj) -> None:
    retry_write(lambda: path.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8"), path)


def adopt_vectors(run_dir: Path, src: Path, param: dict) -> bool:
    """--vectors-from: copy vectors.pt / train.csv of another finished run (to redo dev / eval with a different multiplier grid).
    Does nothing if the run dir already has vectors.pt (--resume). Stops if the settings (param.json), prompts (items.json)
    or components (sets.json) differ."""
    if (run_dir / VECTORS).exists():
        return False
    if not (src / "train.csv").exists():
        raise SystemExit(f"Training of {src} has not finished (no train.csv)")
    src_param = read_json(src / "param.json") if (src / "param.json").exists() else {"param": "delta"}
    if src_param != param:
        raise SystemExit(f"settings {src_param} of {src} differ from --param etc. {param}")
    for name in ("items.json", "sets.json"):
        if read_json(src / name) != read_json(run_dir / name):
            raise SystemExit(f"{name} differs from {src}")
    retry_mkdir((run_dir / VECTORS).parent)
    for name in (VECTORS, "train.csv"):
        data = (src / name).read_bytes()
        retry_write(lambda: (run_dir / name).write_bytes(data), run_dir / name)
    return True


# ---- pairs --------------------------------------------------------------------------------------


def run_pairs(args, cfg, run: ExperimentRun) -> None:
    from diffusion_ao.api.clients import create_client
    from diffusion_ao.minimal_pairs.attributes import attribute
    from diffusion_ao.minimal_pairs.build import load_pairs, pairs_dir
    from diffusion_ao.steering.attr.component_opt import all_directions, direction_key, pair_requests, parse_pairs

    out = pairs_dir(cfg)
    retry_mkdir(out)
    path = out / "pairs.jsonl"
    have = load_pairs(path) if path.exists() else []
    seen = {p["text_a"].strip().lower() for p in have}
    provider = args.provider or cfg.minimal_pairs.provider or cfg.api.provider
    client = create_client(provider, cfg.api.model_for(provider), keys_path=args.keys, cache_dir=cfg.api_cache_dir,
                           reasoning_effort=cfg.api.reasoning_effort, use_batch=False)
    rows = []
    dirs = all_directions(args.attributes.split(",") if args.attributes else None)
    if args.directions:
        want = [d for d in args.directions.split(",") if d]
        unknown = set(want) - {direction_key(*d) for d in dirs}
        if unknown:
            raise SystemExit(f"Unknown directions in --directions: {sorted(unknown)}")
        dirs = [d for d in dirs if direction_key(*d) in want]
    for attr, va, vb in dirs:
        key = direction_key(attr, va, vb)
        cur = [p for p in have if p.get("direction") == key]
        need = args.n_pairs - len(cur)
        reasons: dict[str, int] = {}
        added: list[dict] = []
        offset = args.request_offset if args.request_offset is not None else len(cur) // max(1, args.per_request)
        tries = 0
        a = attribute(attr)
        while need > len(added) and tries < args.tries:
            n_req = int(np.ceil((need - len(added)) * 1.4 / args.per_request))
            resps = client.generate_many(pair_requests(attr, a.description, va, vb, n_req, args.per_request, offset),
                                         max_concurrency=cfg.api.max_concurrency, desc=f"125 pairs {key}")
            new, why = parse_pairs(attr, va, vb, resps, a.tier, a.group, a.question_id,
                                   start_rank=len(cur) + len(added), seen=seen)
            added += new[:need - len(added)]
            for k, v in why.items():
                reasons[k] = reasons.get(k, 0) + v
            offset += n_req
            tries += 1
        if added:
            def _w(added=added):
                with open(path, "a", encoding="utf-8") as f:
                    for p in added:
                        f.write(json.dumps(p, ensure_ascii=False) + "\n")
            retry_write(_w, path)
        have += added
        rows.append({"direction": key, "v_a": va, "v_b": vb, "existing": len(cur), "added": len(added),
                     "rejection reasons": ", ".join(f"{k} {v}" for k, v in sorted(reasons.items())) or "-"})
        logger.info("[125 pairs] %s existing %d, added %d (rejected %s)", key, len(cur), len(added), reasons)
    run.add_result_table("Pairs per direction", rows)
    run.add_note("Pairs", f"`{path}` (append-only; up to {args.n_pairs} per direction)")
    run.add_note("LLM usage", f"{client.model} {client.usage_summary()}")


# ---- pairs and component sets -----------------------------------------------------------------


def direction_items(args, cfg) -> dict[str, dict]:
    """direction -> {"attr", "va", "vb", "eval": [meta], "train": [meta], "dev": [meta]} (meta = 108's per_pair plus s(a), s(b))."""
    from diffusion_ao.steering.attr.component_opt import all_directions, direction_key

    neutral = Path(args.neutral_run)
    metas = load_meta(neutral, PER_PAIR, "pair_id")
    vlms = load_meta(neutral, VLM, "pair_id")
    eval_ids = set(read_json(Path(args.eval_run) / "selected_pairs.json")["pair_ids"])
    out = {}
    for attr, va, vb in all_directions(args.attributes.split(",") if args.attributes else None):
        key = direction_key(attr, va, vb)
        ms = []
        for pid, m in metas.items():
            if m["attribute"] != attr or m["value_a"] != va or m["value_b"] != vb or pid not in vlms:
                continue
            sc = vlms[pid]["scores"]
            m = {**m, "s_a": sc["a"][vb] - sc["a"][va], "s_b": sc["b"][vb] - sc["b"][va]}
            ms.append(m)
        ms.sort(key=lambda m: m["rank"])
        ev_all = [m for m in ms if m["pair_id"] in eval_ids]
        ev = ev_all[:args.n_eval]                       # only the head in a reduced run
        rest = [m for m in ms if m["pair_id"] not in eval_ids and m["s_a"] < 0]
        tr, dv = rest[:args.n_train], rest[args.n_train:args.n_train + args.n_dev]
        if len(ev) != args.n_eval or len(tr) != args.n_train or len(dv) != args.n_dev:
            raise SystemExit(f"{key}: eval {len(ev)}, train {len(tr)}, dev {len(dv)} pairs (need {args.n_eval}, {args.n_train}, "
                             f"{args.n_dev})")
        out[key] = {"attr": attr, "va": va, "vb": vb, "eval": ev, "train": tr, "dev": dv}
    return out


def component_sets(args) -> tuple[dict[str, dict], list[str]]:
    """attribute -> {"ao_top", "rand", "other_top", "other_attr"} (k = args.k). The map is the mean AO map over the --map-spec pairs."""
    from diffusion_ao.minimal_pairs.aggregate import PER_PAIR as MAP_PER_PAIR, pair_vectors
    from diffusion_ao.steering.attr.component import select_sets

    spec = read_json(args.map_spec)
    maps, names = {}, None
    for attr, s in spec.items():
        metas = load_meta(s["ao_run"], MAP_PER_PAIR, "pair_id")
        inc = {p: metas[p] for p in s["pairs"]}
        vecs, nm = pair_vectors(s["ao_run"], inc)
        if set(vecs) != set(s["pairs"]):
            raise SystemExit(f"Map pairs missing for {attr}: {sorted(set(s['pairs']) - set(vecs))[:3]}")
        if names is not None and nm != names:
            raise SystemExit(f"Component order of the {attr} map differs")
        names = nm
        maps[attr] = np.mean([vecs[p] for p in s["pairs"]], axis=0)
    out = {}
    for attr in maps:
        sel = select_sets(maps, names, attr, [args.k], {}, seed=0)
        out[attr] = {"ao_top": sel["ao_top"][args.k], "rand": sel["rand"][args.k], "other_top": sel["other_top"][args.k],
                     "other_attr": sel["other_attr"][args.k], "overlap": sel["overlap"][args.k]}
    return out, names


def load_backend(args, cfg, texts: list[str]):
    from diffusion_ao.steering.train import DiffusionBackend

    from diffusion_ao.dm.ops import load_pipeline

    pipe = load_pipeline(cfg, args.device, DTYPES[cfg.diffusion.dtype])
    backend = DiffusionBackend.from_pipe(pipe, cfg, list(dict.fromkeys(texts)), args.device)
    pipe.transformer.requires_grad_(False)
    pipe.transformer.eval()
    torch.cuda.empty_cache()
    return backend


# ---- train --------------------------------------------------------------------------------------


def run_train(args, cfg, run: ExperimentRun, dirs: dict, sets: dict) -> None:
    from diffusion_ao.block_roles.ao import AoReader
    from diffusion_ao.minimal_pairs.attributes import attribute, question_text
    from diffusion_ao.steering.attr.component_lora import ComponentLora, lora_stats
    from diffusion_ao.steering.attr.component_opt import ComponentDelta, component_scales, train_component_delta
    from diffusion_ao.steering.forward import read_activations
    from diffusion_ao.steering.objective import AoScorer, load_oracle

    vec_path = run.dir / VECTORS
    vectors = torch.load(vec_path) if vec_path.exists() else {}
    todo = [(k, s) for k in dirs for s in SETS if f"{k}|{s}" not in vectors]
    if not todo:
        return
    mpc, sa = cfg.minimal_pairs, cfg.steering_attr
    step, layer = args.step, mpc.readout
    backend = load_backend(args, cfg, [m["text_a"] for d in dirs.values() for m in d["train"]])
    oracle = load_oracle(mpc.checkpoint, cfg.training.decoder_model_id, "trained", DTYPES[cfg.diffusion.dtype], args.device,
                         ao_checkpointing=False)
    reader = AoReader(AoScorer(oracle, device=args.device, stream="img"), float(backend.sigmas[step]), step)
    train_rows, info_rows = [], []
    dt = backend.transformer.dtype
    for key in dict.fromkeys(k for k, _ in todo):
        d = dirs[key]
        attr = d["attr"]
        question = question_text(attribute(attr))
        keep_qs = [q for q in sa.keep_questions if not (attr in KEEP_SKIP and q.startswith(KEEP_SKIP[attr]))]
        t0 = time.time()
        items = []
        for m in d["train"]:
            emb = tuple(t.to(dt) for t in backend.embeds_for([m["text_a"]]))
            x_t = backend.prefix(backend.initial([int(m["seed"])]).to(dt), emb, step)
            with torch.no_grad():
                acts = read_activations(backend.pipe, x_t, backend.sigmas[step], emb, [layer], mode="none")[layer]["img"]
                ans = reader.answers(acts.expand(len(keep_qs), -1, -1), layer, keep_qs, mpc.answer_max_new_tokens)
                ans = [a if a.strip() else "?" for a in ans]
                lp = reader.logprob(acts.expand(len(keep_qs), -1, -1), [layer] * len(keep_qs), keep_qs, ans)
            items.append({"text": m["text_a"], "seed": m["seed"], "x_t": x_t, "emb": emb, "keep_answers": ans,
                          "keep_lp": [float(x) for x in lp]})
        logger.info("[125 train] %s x_%d and keep answers for %d prompts %.0f s", key, step, len(items), time.time() - t0)
        for sel in SETS:
            if f"{key}|{sel}" in vectors:
                continue
            comps = sets[attr][sel]
            src = [{"text": m["text_a"], "seed": m["seed"]} for m in d["train"]]
            if args.param == "lora":
                stats = lora_stats(backend, src, comps, args.lora_input, step)
                delta = ComponentLora(backend.transformer, comps, stats, args.lora_input, args.lora_rank, args.device,
                                      seed_key=f"{key}/{sel}")
                del stats
            else:
                delta = ComponentDelta(backend.transformer, comps, component_scales(backend, src, comps, step), args.device)
            rows, info = train_component_delta(backend, reader, delta, items, question, d["vb"], d["va"], keep_qs,
                                               step=step, read_layer=layer, steps=args.steps, lr=args.lr,
                                               micro_batch=args.micro_batch, keep_weight=args.keep_weight,
                                               keep_per_step=args.keep_per_step, seed_key=key, tag=f"{key}/{sel}")
            vectors[f"{key}|{sel}"] = {**delta.state(), "info": info}
            torch.save(vectors, vec_path)
            train_rows += [{"direction": key, "sel": sel, **r} for r in rows]
            info_rows.append({"direction": key, "sel": sel, **info})
            del delta
        del items
        torch.cuda.empty_cache()
    if train_rows:
        old = pd.read_csv(run.dir / "train.csv") if (run.dir / "train.csv").exists() else pd.DataFrame()
        pd.concat([old, pd.DataFrame(train_rows)], ignore_index=True).to_csv(run.dir / "train.csv", index=False)


def delta_rows(cfg, backend, vectors: dict, key: str, rows: list[tuple[str | None, float]]):
    """Rows (set, multiplier) (set None = no steering) -> ComponentSteerer deltas {(block, module): [R, D]}."""
    from diffusion_ao.steering.attr.component_opt import ComponentDelta, row_deltas_from

    cache = {}
    out = []
    for sel, mult in rows:
        if sel is None:
            out.append(None)
            continue
        if sel not in cache:
            st = vectors[f"{key}|{sel}"]
            dl = ComponentDelta(backend.transformer, st["comps"], st["scales"], "cpu")
            dl.load(st)
            cache[sel] = dl
        with torch.no_grad():
            out.append(cache[sel].deltas(mult))
    return row_deltas_from(out)


def row_steer(args, cfg, backend, vectors: dict, key: str, rows: list[tuple[str | None, float]]):
    """Rows (set, multiplier) -> a function taking a row slice and returning a steering hook (with `close()`) or None."""
    from diffusion_ao.steering.attr.component import ComponentSteerer
    from diffusion_ao.steering.attr.component_lora import ComponentLora, LoraSteerer

    tr = backend.transformer
    if args.param == "lora":
        cache, objs = {}, []
        for sel, mult in rows:
            if sel is None:
                objs.append(None)
                continue
            if sel not in cache:
                cache[sel] = ComponentLora.from_state(tr, vectors[f"{key}|{sel}"], args.device)
            objs.append((cache[sel], float(mult)))
        return lambda sl: LoraSteerer(tr, objs[sl]) if any(objs[sl]) else None
    deltas = delta_rows(cfg, backend, vectors, key, rows)
    return lambda sl: ComponentSteerer(tr, {k: v[sl] for k, v in deltas.items()}) if deltas else None


def generate_rows(backend, text_rows: list[str], seed: int, make_steer, chunk: int = 8):
    """PIL images generated with the same seed, one per row (prompt, steering applied at every step). make_steer is the return value of `row_steer`."""
    from diffusion_ao.activations.x0_decode import decode_latents_to_images
    from diffusion_ao.steering.forward import denoise

    dt = backend.transformer.dtype
    out = []
    for i in range(0, len(text_rows), chunk):
        sl = slice(i, i + chunk)
        texts = text_rows[sl]
        emb = tuple(t.to(dt) for t in backend.embeds_for(texts))
        x0 = backend.initial([int(seed)]).expand(len(texts), -1, -1, -1).to(dt)
        steer = make_steer(sl)
        try:
            with torch.no_grad():
                x_end = denoise(backend.pipe, x0, backend.sigmas, emb, backend.guidance_scale)
        finally:
            if steer is not None:
                steer.close()
        out += decode_latents_to_images(backend.pipe.vae, x_end)
    return out


def save_images(run_dir: Path, pid: str, names: list[str], images) -> dict[str, str]:
    d = run_dir / IMAGES / pid
    retry_mkdir(d)
    rel = {}
    for n, im in zip(names, images):
        path = d / f"{n}.png"
        retry_write(lambda im=im, path=path: im.save(path), path)
        rel[n] = str(path.relative_to(run_dir))
    return rel


def cond_name(sel: str, mult: float) -> str:
    return f"{sel}_m{mult:g}"


# ---- dev / eval generation and judging ----------------------------------------------------------


def eval_conditions(key: str, chosen: dict | None, eval_mults: list[float] | None) -> list[tuple[str, float]]:
    """(set, multiplier) generated for the eval pairs: every set x --eval-mults if given, else chosen.json (dev choice or --fixed-mult)."""
    if eval_mults:
        return [(s, mu) for s in SETS for mu in eval_mults]
    return [(s, chosen[key][s]) for s in SETS]


def run_generate(args, cfg, run: ExperimentRun, dirs: dict, split: str) -> int:
    """split = dev (all multipliers) or eval (chosen multiplier or --eval-mults, plus a / b). Writes images, ref_images, split to per_pair/<pid>.json."""
    vectors = torch.load(run.dir / VECTORS)
    chosen = read_json(run.dir / CHOSEN) if split == "eval" and not args.eval_mults else None
    metas_done = load_meta(run.dir, PER_PAIR, "pair_id")
    todo = [(k, m) for k, d in dirs.items() for m in d[split] if m["pair_id"] not in metas_done]
    if not todo:
        return 0
    texts = [m[t] for _k, m in todo for t in ("text_a", "text_b")]
    backend = load_backend(args, cfg, texts)
    neutral = Path(args.neutral_run)
    n = 0
    for key, m in todo:
        if split == "dev":
            rows = [(None, 1.0)] + [(s, mu) for s in SETS for mu in args.mults]
            names = ["a"] + [cond_name(s, mu) for s in SETS for mu in args.mults]
            texts_r = [m["text_a"]] * len(rows)
        else:
            conds = eval_conditions(key, chosen, args.eval_mults)
            rows = [(None, 1.0), (None, 1.0)] + conds
            names = ["a", "b"] + [cond_name(s, mu) for s, mu in conds]
            texts_r = [m["text_a"], m["text_b"]] + [m["text_a"]] * len(conds)
        ims = generate_rows(backend, texts_r, int(m["seed"]), row_steer(args, cfg, backend, vectors, key, rows))
        rel = save_images(run.dir, m["pair_id"], names, ims)
        ref_b = rel["b"] if split == "eval" else str(neutral / m["images"]["b"])
        meta = {k: m[k] for k in ("pair_id", "attribute", "rank", "seed", "text_a", "text_b", "value_a", "value_b",
                                  "question_id", "s_a", "s_b")}
        meta.update({"direction": key, "split": split, "images": rel, "ref_b": ref_b,
                     "conditions": [{"name": nm, "sel": s, "mult": mu} for nm, (s, mu) in zip(names, rows) if s]})
        save_prompt(run.dir, m["pair_id"], [], meta, subdir=PER_PAIR, id_key="pair_id")
        n += 1
        if n % 10 == 0:
            logger.info("[125 %s] %d/%d pairs", split, n, len(todo))
    return n


def run_local_vlm(args, cfg, run: ExperimentRun) -> int:
    from diffusion_ao.eval.local_vlm import LocalVlm, matched_vlm_for
    from diffusion_ao.minimal_pairs.swap import score_swap_images

    mpc, local = cfg.minimal_pairs, cfg.eval.x0_vlm.local
    model_id = matched_vlm_for(cfg.training.decoder_model_id, mpc.final_check.vlm_model or local.model_id)
    metas = load_meta(run.dir, PER_PAIR, "pair_id")
    vlm = LocalVlm(model_id, device=args.device, dtype=local.dtype, batch_size=mpc.swap.vlm_batch_size, max_new_tokens=16,
                   cache_dir=cfg.api_cache_dir)
    try:
        return score_swap_images(vlm, metas, run.dir, all_values=False)
    finally:
        vlm.close()


def _read_jsonl(path: Path) -> dict[tuple[str, str], dict]:
    out = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                out[(r["pair_id"], r["image"])] = r
    return out


def _append_jsonl(path: Path, rows: list[dict]) -> None:
    def _w():
        with open(path, "a", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    retry_write(_w, path)


def run_api(args, cfg, run: ExperimentRun) -> int:
    """Add the two API-VLM judgments.
    - labels.jsonl: collapse of steered images (same as 123, with a / b as references; eval also asks scene preservation keep)
    - ab_labels.jsonl: v_a vs v_b choice for every image incl. a / b (`component_steps.ab_judge_request`; single image, no references)"""
    from diffusion_ao.minimal_pairs.swap import swap_question
    from diffusion_ao.minimal_pairs.vlm_validity import parse_validity, validity_request
    from diffusion_ao.steering.attr.component_steps import ab_judge_request, judge_values, parse_choice_judge
    from diffusion_ao.t3.label import make_label_vlm

    v_path, c_path = run.dir / "labels.jsonl", run.dir / AB
    v_done, c_done = set(_read_jsonl(v_path)), set(_read_jsonl(c_path))
    metas = load_meta(run.dir, PER_PAIR, "pair_id")
    v_todo, c_todo = [], []
    for pid, m in sorted(metas.items()):
        va, vb = str(m["value_a"]), str(m["value_b"])
        refs = [run.dir / m["images"]["a"], Path(m["ref_b"]) if Path(m["ref_b"]).is_absolute() else run.dir / m["ref_b"]]
        tgt = {"question": swap_question(m["attribute"], va, vb), "values": judge_values(m["attribute"], va, vb),
               "ref_values": [va, vb]}
        for c in m["conditions"]:
            if (pid, c["name"]) not in v_done:
                v_todo.append((pid, c["name"], run.dir / m["images"][c["name"]], refs, tgt, m["split"] == "eval"))
        for name, rel in m["images"].items():
            if (pid, name) not in c_done:
                c_todo.append((pid, name, run.dir / rel, m["attribute"], va, vb))
    if not v_todo and not c_todo:
        return 0
    vlm = make_label_vlm(cfg, "api", args.keys, provider=args.provider, use_batch=None)
    reqs = [validity_request(p, refs, tgt, keep=keep) for _pid, _n, p, refs, tgt, keep in v_todo] \
        + [ab_judge_request(p, a, va, vb, key=f"{pid}/{n}") for pid, n, p, a, va, vb in c_todo]
    resps = vlm.generate_many(reqs, max_concurrency=cfg.api.max_concurrency, desc="125 judge")
    v_rows, c_rows = [], []
    for (pid, name, _p, _r, tgt, keep), resp in zip(v_todo, resps[:len(v_todo)]):
        lab = parse_validity(resp, tgt["values"], keep=keep)
        if lab is not None:
            v_rows.append({"pair_id": pid, "image": name, **lab})
    for (pid, name, _p, a, va, vb), resp in zip(c_todo, resps[len(v_todo):]):
        lab = parse_choice_judge(resp, [va, vb])
        if lab is not None:
            c_rows.append({"pair_id": pid, "image": name, **lab})
    _append_jsonl(v_path, v_rows)
    _append_jsonl(c_path, c_rows)
    run.add_note("API VLM usage", f"{vlm.model} {vlm.usage_summary()} (this run: collapse {len(v_todo)} images, choice {len(c_todo)} images; "
                 f"parsed {len(v_rows)} / {len(c_rows)})")
    return len(v_rows) + len(c_rows)


def run_preserve(args, cfg, run: ExperimentRun) -> int:
    from PIL import Image

    from diffusion_ao.steering.attr.metrics import PreserveMetrics

    path = run.dir / "preserve.csv"
    done = set(pd.read_csv(path, usecols=["pair_id"])["pair_id"]) if path.exists() else set()
    metas = {p: m for p, m in load_meta(run.dir, PER_PAIR, "pair_id").items() if p not in done}
    if not metas:
        return 0
    pm = PreserveMetrics(args.device, cfg.hf_home)
    rows = []
    for pid, m in sorted(metas.items()):
        ims = {n: Image.open(run.dir / rel).convert("RGB") for n, rel in m["images"].items()}
        names = list(ims)
        out = {n: {"pair_id": pid, "image": n} for n in names}
        for ref in [r for r in ("a", "b") if r in ims]:
            lp, ds = pm.pairs([ims[n] for n in names], [ims[ref]] * len(names))
            for n, x, y in zip(names, lp, ds):
                out[n].update({f"lpips_{ref}": x, f"ds_{ref}": y})
        rows += list(out.values())
    out = pd.DataFrame(rows).reindex(columns=["pair_id", "image", "lpips_a", "ds_a", "lpips_b", "ds_b"])
    retry_write(lambda: out.to_csv(path, mode="a", header=not path.exists(), index=False), path)
    return len(metas)


def frame(run_dir: Path) -> pd.DataFrame:
    """Long format of pair x condition (s, collapse, API answer, keep, success)."""
    metas = load_meta(run_dir, PER_PAIR, "pair_id")
    vlms = load_meta(run_dir, VLM, "pair_id")
    labels = _read_jsonl(run_dir / "labels.jsonl")
    choice = _read_jsonl(run_dir / AB)
    rows = []
    for pid, m in metas.items():
        va, vb = m["value_a"], m["value_b"]
        sc = (vlms.get(pid) or {}).get("scores", {})
        for c in m["conditions"]:
            s = sc.get(c["name"], {})
            lab = labels.get((pid, c["name"]), {})
            verdict = lab.get("verdict")
            broken = verdict == "broken"
            sval = s[vb] - s[va] if vb in s and va in s else None
            keep = lab.get("keep")
            ch = choice.get((pid, c["name"]), {})
            rows.append({"pair_id": pid, "attribute": m["attribute"], "direction": m["direction"], "split": m["split"],
                         "sel": c["sel"], "mult": c["mult"], "condition": c["name"], "s": sval, "verdict": verdict,
                         "broken": broken, "api_target": ch.get("target"),
                         "api_hit": ch.get("target") == vb, "judged": bool(ch) and verdict is not None,
                         "api_target_ref": lab.get("target"), "keep": keep, "keep_a": keep in ("1", "both"),
                         "success_local": sval is not None and sval > 0 and verdict is not None and not broken})
    f = pd.DataFrame(rows)
    if len(f):
        f["success"] = f["api_hit"] & f["judged"] & ~f["broken"]          # main: v_b in the two-way choice and not broken
        f["success_keep"] = f["success"] & f["keep_a"]
    return f


def run_choose(args, run: ExperimentRun, dirs: dict) -> dict:
    from diffusion_ao.steering.attr.component_opt import choose_mult

    f = frame(run.dir)
    dev = f[f["split"] == "dev"]
    chosen, rows = {}, []
    for key in dirs:
        chosen[key] = {}
        for sel in SETS:
            g = dev[(dev["direction"] == key) & (dev["sel"] == sel)]
            if not g["judged"].all():
                raise SystemExit(f"{key}/{sel}: dev API judgments missing ({int((~g['judged']).sum())} images)")
            mu = choose_mult(g[["mult", "success"]].to_dict("records"))
            chosen[key][sel] = mu
            for m2, h in g.groupby("mult"):
                rows.append({"direction": key, "sel": sel, "mult": m2, "n": len(h), "success": float(h["success"].mean()),
                             "broken": float(h["broken"].mean()), "success_local": float(h["success_local"].mean()),
                             "chosen": m2 == mu})
    write_json(run.dir / CHOSEN, chosen)
    dv = pd.DataFrame(rows)
    pres = run.dir / "preserve.csv"
    if pres.exists():
        pr = pd.read_csv(pres).drop_duplicates(["pair_id", "image"], keep="last")
        d2 = dev.merge(pr[["pair_id", "image", "lpips_a", "ds_a"]], left_on=["pair_id", "condition"],
                       right_on=["pair_id", "image"], how="left")
        ds = d2.groupby(["direction", "sel", "mult"])[["ds_a", "lpips_a"]].mean().reset_index()
        dv = dv.merge(ds, on=["direction", "sel", "mult"], how="left")
        # highest success among multipliers with mean DreamSim <= cap (no steering = multiplier 0 is also a candidate)
        base = base_success(run.dir, "dev")
        mrows = []
        for lv in DS_LEVELS:
            for key in dirs:
                for sel in SETS:
                    g = dv[(dv["direction"] == key) & (dv["sel"] == sel) & (dv["ds_a"] <= lv)]
                    cands = [(0.0, base.get(key, float("nan")), 0.0)] + [(r.mult, r.success, r.ds_a) for r in g.itertuples()]
                    mu, sc, dsv = max(cands, key=lambda c: (c[1], -c[0]))
                    mrows.append({"level": lv, "direction": key, "sel": sel, "mult": mu, "success": sc, "dreamsim": dsv})
        pd.DataFrame(mrows).to_csv(run.dir / "dev_matched.csv", index=False)
    dv.to_csv(run.dir / "dev.csv", index=False)
    return chosen


def fix_chosen(run_dir: Path, keys, mult: float) -> dict:
    """--fixed-mult: write chosen.json with multiplier mult for every direction and set (no dev selection).
    Stops if the run dir has a different chosen.json (so --resume does not mix multipliers)."""
    fixed = {k: {s: float(mult) for s in SETS} for k in keys}
    path = run_dir / CHOSEN
    if path.exists():
        if read_json(path) != fixed:
            raise SystemExit(f"Multipliers in {path} differ from --fixed-mult {mult:g}")
        return fixed
    write_json(path, fixed)
    return fixed


def base_success(run_dir: Path, split: str) -> dict[str, float]:
    """direction -> fraction of unsteered a images for which the API VLM answered v_b in the two-way choice."""
    ab = _read_jsonl(run_dir / AB)
    acc: dict[str, list[bool]] = {}
    for pid, m in load_meta(run_dir, PER_PAIR, "pair_id").items():
        if m["split"] == split and (pid, "a") in ab:
            acc.setdefault(m["direction"], []).append(ab[(pid, "a")]["target"] == m["value_b"])
    return {k: float(np.mean(v)) for k, v in acc.items()}


# ---- summary ------------------------------------------------------------------------------------


def paired(f: pd.DataFrame, a: str, b: str, col: str, n_boot: int, seed: int = 0) -> dict:
    w = f.pivot_table(index="pair_id", columns="sel", values=col, aggfunc="first").dropna()
    d = (w[a].astype(float) - w[b].astype(float)).to_numpy()
    rng = np.random.default_rng(seed)
    boots = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n_boot)] if len(d) else [np.nan]
    return {"n": len(d), "rate_a": float(w[a].astype(float).mean()), "rate_b": float(w[b].astype(float).mean()),
            "diff": float(d.mean()) if len(d) else np.nan, "lo": float(np.percentile(boots, 2.5)),
            "hi": float(np.percentile(boots, 97.5))}


def run_summary(args, cfg, run: ExperimentRun, dirs: dict, sets: dict) -> None:
    f = frame(run.dir)
    ev = f[f["split"] == "eval"].copy()
    pres = run.dir / "preserve.csv"
    if pres.exists() and len(ev):
        pr = pd.read_csv(pres).drop_duplicates(["pair_id", "image"], keep="last")
        ab = pr[pr["image"] == "b"].set_index("pair_id")["lpips_a"]
        ev = ev.merge(pr, left_on=["pair_id", "condition"], right_on=["pair_id", "image"], how="left")
        ev["rho_lpips"] = ev["lpips_a"] / ev["pair_id"].map(ab)
        ev["near_a"] = ev["lpips_a"] < ev["lpips_b"]
    ev.to_csv(run.dir / "metrics.csv", index=False)
    run.add_result_table("Component sets (k = %d)" % args.k, [
        {"attribute": a, "ao_top": ", ".join(s["ao_top"]), "other_top": f"{s['other_attr']}: " + ", ".join(s["other_top"]),
         "overlap with ao_top": s["overlap"], "rand": ", ".join(s["rand"])} for a, s in sets.items() if a in {d["attr"] for d in dirs.values()}])
    vec_path = run.dir / VECTORS
    if vec_path.exists():
        vectors = torch.load(vec_path)
        run.add_result_table("Training (direction x set)", [{"direction": k.split("|")[0], "set": k.split("|")[1], **v["info"]}
                                                  for k, v in vectors.items()])
    if (run.dir / "dev.csv").exists():
        dv = pd.read_csv(run.dir / "dev.csv")
        run.add_result_table("dev: success per direction x set x multiplier (success = API VLM; chosen multiplier marked *)",
                             [{"direction": r.direction, "set": r.sel, "multiplier": r.mult, "success": round(r.success, 3),
                               "broken": round(r.broken, 3), "DreamSim": round(r.ds_a, 3) if "ds_a" in dv and pd.notna(r.ds_a) else None,
                               "success by local VLM (reference)": round(r.success_local, 3),
                               "chosen": "*" if r.chosen else ""} for r in dv.itertuples()])
    if (run.dir / "dev_matched.csv").exists():
        mt = pd.read_csv(run.dir / "dev_matched.csv")
        run.add_result_table("dev: best success per DreamSim cap (multiplier 0 = no steering is also a candidate; mean over directions)",
                             [{"DreamSim cap": lv, "set": sel, "success (mean over directions)": round(float(g["success"].mean()), 3),
                               "chosen multipliers": ", ".join(f"{x:g}" for x in g["mult"])}
                              for (lv, sel), g in mt.groupby(["level", "sel"], sort=True)])
    if not len(ev):
        run.finalize(settings=vars_settings(args))
        return
    # with --eval-mults, split by multiplier (set differences pair up pairs within the same multiplier)
    by_mult = [(mu, ev[ev["mult"] == mu]) for mu in args.eval_mults] if args.eval_mults else [(None, ev)]
    rows, drows = [], []
    for mu, evm in by_mult:
        head = {"multiplier": mu} if mu is not None else {}
        for key in list(dirs) + ["(all directions)"]:
            g0 = evm if key == "(all directions)" else evm[evm["direction"] == key]
            for sel in SETS:
                g = g0[g0["sel"] == sel]
                row = {**head, "direction": key, "set": sel, "pairs": len(g), "success": round(float(g["success"].mean()), 3),
                       "broken": round(float(g["broken"].mean()), 3), "success by local VLM (reference)": round(float(g["success_local"].mean()), 3),
                       "scene is a (keep)": round(float(g["keep_a"].mean()), 3), "attribute-only success": round(float(g["success_keep"].mean()), 3)}
                if "rho_lpips" in g:
                    row["median rho LPIPS"] = round(float(g["rho_lpips"].median()), 3)
                    row["closer to a"] = round(float(g["near_a"].mean()), 3)
                rows.append(row)
        for group, g in [("(all directions)", evm)] + [(a, evm[evm["attribute"] == a]) for a in sorted(evm["attribute"].unique())]:
            for b in ("rand", "other_top"):
                for col, lab in (("success", "success (API VLM)"), ("success_keep", "attribute-only success"), ("success_local", "success by local VLM (reference)")):
                    d = paired(g, "ao_top", b, col, args.bootstrap)
                    drows.append({**head, "group": group, "difference": f"ao_top - {b}", "success measure": lab, "pairs": d["n"],
                                  "ao_top": round(d["rate_a"], 3), b: round(d["rate_b"], 3),
                                  "Δ [95%]": f"{d['diff']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}]"})
    how = ("per multiplier (--eval-mults)" if args.eval_mults else
           f"multiplier fixed at {args.fixed_mult:g}" if args.fixed_mult is not None else "multiplier chosen on dev")
    run.add_result_table(f"eval: success per direction x set ({how})", rows)
    run.add_result_table("eval: ao_top - rand, ao_top - other_top (paired bootstrap)", drows)
    run.finalize(settings=vars_settings(args))


def vars_settings(args) -> dict:
    return {k: v for k, v in vars(args).items() if k not in ("keys", "emit_run_dir")}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--phase", choices=["pairs", "train", "dev", "eval", "summary", "all"], required=True)
    ap.add_argument("--attributes", default=None, help="Comma-separated (default: all 4 attributes)")
    ap.add_argument("--n-pairs", type=int, default=140, help="pairs: target number of pairs per direction")
    ap.add_argument("--per-request", type=int, default=20, help="pairs: pairs requested per LLM request")
    ap.add_argument("--directions", default=None, help="pairs: restrict directions (comma-separated, e.g. wetness:wet2dry)")
    ap.add_argument("--request-offset", type=int, default=None, help="pairs: first request index (default: existing pairs / --per-request)")
    ap.add_argument("--tries", type=int, default=4, help="pairs: max number of request rounds")
    ap.add_argument("--neutral-run", default=None, help="108 run dir (a / b images and local-VLM log-likelihoods)")
    ap.add_argument("--eval-run", default=None, help="124 --by-direction run dir (eval pairs)")
    ap.add_argument("--map-spec", default=None, help="Map JSON ({attribute: {ao_run, pairs}})")
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--n-train", type=int, default=50)
    ap.add_argument("--n-dev", type=int, default=32)
    ap.add_argument("--n-eval", type=int, default=16)
    ap.add_argument("--step", type=int, default=6)
    ap.add_argument("--steps", type=int, default=200, help="train: number of Adam steps")
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--micro-batch", type=int, default=2)
    ap.add_argument("--keep-weight", type=float, default=1.0)
    ap.add_argument("--keep-per-step", type=int, default=2)
    ap.add_argument("--param", choices=["delta", "lora"], default="delta", help="What is added to the components (delta, or lora = component-restricted LoRA)")
    ap.add_argument("--lora-input", choices=["residual", "inner"], default="residual", help="--param lora: LoRA input")
    ap.add_argument("--lora-rank", type=int, default=4)
    ap.add_argument("--vectors-from", default=None,
                    help="Finished run dir; copy its vectors.pt / train.csv and skip training (redo dev / eval with another multiplier grid)")
    ap.add_argument("--mults", default="0.25,0.5,0.75,1,1.5,2,3")
    ap.add_argument("--fixed-mult", type=float, default=None,
                    help="Skip dev and fix the eval multiplier to this value for every direction and set (use with --vectors-from, --phase eval)")
    ap.add_argument("--eval-mults", default=None,
                    help="Skip dev and generate / judge the eval pairs for every set x these multipliers (comma-separated; not with --fixed-mult)")
    ap.add_argument("--bootstrap", type=int, default=10000)
    ap.add_argument("--keys", default="configs/api_keys.json")
    ap.add_argument("--provider", default=None)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--emit-run-dir", default=None)
    ap.add_argument("--device", default="cuda")
    add_path_args(ap)
    args = ap.parse_args()
    apply_path_args(args)
    args.mults = [float(x) for x in args.mults.split(",")]
    args.eval_mults = [float(x) for x in args.eval_mults.split(",")] if args.eval_mults else None
    if args.eval_mults and args.fixed_mult is not None:
        raise SystemExit("--eval-mults and --fixed-mult are mutually exclusive")
    cfg = load_config(args.config)
    run = ExperimentRun(name=f"component_steer_opt_{args.run_name or cfg.run_name}", config=cfg.to_dict(),
                        results_root=cfg.results_root,
                        description=("Steering of k attribution-map components. Direction optimized against the AO loss (added only at step 6), "
                                     "strength chosen on dev. Compared sets: ao_top, rand, other_top"
                                     + (f". Component-restricted LoRA (input {args.lora_input}, rank {args.lora_rank})"
                                        if args.param == "lora" else "")), existing_dir=args.resume)
    if args.emit_run_dir:
        Path(args.emit_run_dir).write_text(f"{run.dir}\n", encoding="utf-8")
    if args.phase == "pairs":
        run_pairs(args, cfg, run)
        run.finalize(settings=vars_settings(args))
        return
    for need in ("neutral_run", "eval_run", "map_spec"):
        if not getattr(args, need):
            raise SystemExit(f"--{need.replace('_', '-')} is required")
    param = {"param": args.param, **({"lora_input": args.lora_input, "lora_rank": args.lora_rank} if args.param == "lora" else {})}
    if (run.dir / "param.json").exists() and read_json(run.dir / "param.json") != param:
        raise SystemExit(f"run dir settings {read_json(run.dir / 'param.json')} differ from --param etc. {param}")
    write_json(run.dir / "param.json", param)
    dirs = direction_items(args, cfg)
    sets, _names = component_sets(args)
    write_json(run.dir / "sets.json", {a: s for a, s in sets.items()})
    write_json(run.dir / "items.json", {k: {s: [m["pair_id"] for m in d[s]] for s in ("train", "dev", "eval")}
                                        for k, d in dirs.items()})
    if args.vectors_from and adopt_vectors(run.dir, Path(args.vectors_from), param):
        logger.info("Copied trained parameters from %s", args.vectors_from)
    run.add_note("Directions", ", ".join(dirs))
    what = (f"component-restricted LoRA dy = s_y * B A (x / s_x) (input {args.lora_input}, rank {args.lora_rank}, RMS norm of dy <= s_y)"
            if args.param == "lora" else "delta_c = s_c * u_c (||u_c|| <= 1)")
    run.add_note("Training", f"{what} added only in the step-{args.step} forward; loss = AO (block {cfg.minimal_pairs.readout}) "
                 f"softplus(l(v_a) - l(v_b)) + keep term (weight {args.keep_weight}, {args.keep_per_step} questions per prompt). Adam lr {args.lr}, "
                 f"{args.steps} steps, {args.micro_batch} prompts per step. Per direction: {args.n_train} train prompts, {args.n_dev} dev prompts, {args.n_eval} eval pairs")
    run.add_note("Success", "the API VLM answers v_b in a two-way choice between v_a and v_b (`component_steps.ab_judge_request`; same form as 104, "
                 "single image without references, option order shuffled per image), and the API VLM does not judge it broken (same question as 123, "
                 "with a / b as references). Success by local-VLM s > 0 is for reference")
    if args.fixed_mult is not None or args.eval_mults:
        if args.phase == "dev":
            raise SystemExit("--fixed-mult / --eval-mults skip dev (use --phase eval or all)")
        run.add_note("Strength", f"multiplier fixed at {args.fixed_mult:g} (not selected on dev)" if args.fixed_mult is not None
                     else f"every multiplier in {args.eval_mults} applied to the eval pairs (not selected on dev)")
    else:
        run.add_note("Strength", f"multiplier from {args.mults} with the highest dev success (API VLM; ties go to the smaller one)")
    if args.vectors_from:
        run.add_note("Trained parameters", f"vectors.pt / train.csv copied from {args.vectors_from} (no training in this run)")
    if args.phase in ("train", "all"):
        run_train(args, cfg, run, dirs, sets)
    if args.phase in ("dev", "all") and args.fixed_mult is None and not args.eval_mults:
        run_generate(args, cfg, run, dirs, "dev")
        run_local_vlm(args, cfg, run)
        run_api(args, cfg, run)
        run_preserve(args, cfg, run)
        run_choose(args, run, dirs)
    if args.phase in ("eval", "all"):
        if args.fixed_mult is not None:
            fix_chosen(run.dir, dirs, args.fixed_mult)
        elif args.eval_mults:
            pass                                       # eval_conditions uses every set x --eval-mults
        elif not (run.dir / CHOSEN).exists():
            run_choose(args, run, dirs)
        run_generate(args, cfg, run, dirs, "eval")
        run_local_vlm(args, cfg, run)
        run_api(args, cfg, run)
        run_preserve(args, cfg, run)
    run_summary(args, cfg, run, dirs, sets)
    logger.info("Done -> %s", run.dir / "summary.md")


if __name__ == "__main__":
    main()
