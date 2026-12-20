#!/usr/bin/env python
"""[GPU] 110: success rate of final-image changes when components are swapped (activation patching of components
from b into a over the denoising trajectory).

--design steps: swap all components and the top k of the AO map at a single step (--steps), over ranges (--ranges), and
  at all steps.
--design detect: swap at all steps the top k of the AO map (--ao-run), the top k of the x̂0 -> VLM map (--x0-run), and
  kind-matched random components.
  --spec adds the top k of both maps' spec (map minus the mean map of the evaluated attributes) and random components
  kind-matched to the AO spec (randms). --lambdas adds partial swaps with fraction lambda for k = --lambda-k. If the x̂0
  map extends to block 23 (109 --probe-last 23), it is aligned by component name to the AO map (blocks 0-20) before
  selection, and the share of later blocks is reported in the summary. --strata (attribute -> readout difference) also
  reports Delta split into two attribute groups.
  --exclude-kinds mlp removes MLPs from the candidates so only attention components are swapped.
  --from-steps changes the step s at which swapping starts (from s to the last step; rows are named
  f<ss>_<selection><k>, s = 0 is all_...). --allp adds an all-components row; `@s,s` in --extra-ao restricts the start
  steps of that map's rows. --attributes restricts pair attributes. --preserve computes LPIPS / DreamSim to a and b
  (preserve.csv).
--design late: swap at all steps the top k of the AO map reading the final block (--ao-run), the top k of the block-20
  AO map (--ref-run), kind-matched random components, and the top k / random k / all components restricted to blocks
  >= --late-from.
Pairs come from 108's selected_pairs.json (independent of the AO and of x̂0). The AO is not loaded.

--phase gen: generate pairs pair_batch at a time as batches [b, a, swapped rows ...] (per_pair/, images/; --resume continues).
--phase vlm: measure l(v_a | image) and l(v_b | image) for all images with the matched-size local VLM (vlm/).
--phase preserve: LPIPS / DreamSim of all images to a and b (preserve.csv; GPU, resumable).
--phase summary: tables and figures of success rates (CPU; numbers only, no interpretation).
--phase all: gen -> vlm -> (preserve if --preserve) -> summary.

Example:
    python scripts/110_swap_success.py --config configs/attribution_v1.yaml --design steps --neutral-run <108>
    python scripts/110_swap_success.py --config ... --design detect --neutral-run <108> --x0-run <109> --step 6
    python scripts/110_swap_success.py --config ... --design late --neutral-run <108> --ao-run <97 own, b23> --ref-run <97 own>
"""
from __future__ import annotations

import argparse
import gc
import json
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from diffusion_ao.api.clients import configure_hf

configure_hf()

import numpy as np
import torch

from diffusion_ao.block_roles.io import done_ids, load_meta
from diffusion_ao.config import load_config
from diffusion_ao.paths import add_path_args, apply_path_args
from diffusion_ao.reporting import ExperimentRun

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
SELECTED = "selected_pairs.json"
SEL_COLORS = {"ao": "#2a78d6", "x0": "#eb6834", "randm": "#8a8984", "top": "#2a78d6", "allp": "#1baf7a",
              "ao_spec": "#1baf7a", "x0_spec": "#e87ba4", "randms": "#b5b3ad", "diffnorm": "#9b59b6",
              "ao23": "#2a78d6", "ao20": "#eb6834", "late": "#1baf7a", "laterand": "#b5b3ad",
              "t13ao": "#1baf7a", "t21ao": "#e87ba4", "common": "#3b3a37"}
PRESERVE = "preserve.csv"
SEL_LABELS = {"ao": "AO", "x0": "x̂0 → VLM", "randm": "random (matched)", "top": "top 64", "allp": "all components",
              "ao_spec": "AO spec", "x0_spec": "x̂0 → VLM spec", "randms": "random (matched to AO spec)",
              "diffnorm": "largest write difference",
              "ao23": "AO (block 23)", "ao20": "AO (block 20)", "late": "blocks 21-23, top",
              "laterand": "blocks 21-23, random", "t13ao": "AO (step 13 map)", "t21ao": "AO (step 21 map)",
              "common": "common 4 MLPs"}


def neutral_items(neutral_run: str) -> list[dict]:
    """Meta of the pairs selected by 108 (in selected_pairs.json order)."""
    ids = json.loads((Path(neutral_run) / SELECTED).read_text(encoding="utf-8"))["pair_ids"]
    metas = load_meta(neutral_run, "per_pair", "pair_id")
    missing = [p for p in ids if p not in metas]
    if missing:
        raise SystemExit(f"pairs not in {neutral_run}/per_pair: {missing[:3]}")
    return [metas[p] for p in ids]


def load_map(ig_run: str, only: set[str] | None = None) -> tuple[dict, list[str], dict]:
    """Map of a 97 / 109 run (included pairs; only those in `only` if given). Returns (pair -> vector, component names,
    pair -> attribute). ig_run may be several comma-separated runs (duplicate pairs use the first run; runs with
    different component orders, e.g. 109 --probe-last up to block 23, are aligned by name to the components common
    to all runs)."""
    from diffusion_ao.minimal_pairs.aggregate import PER_PAIR, pair_vectors

    vectors: dict = {}
    names: list[str] = []
    attr: dict = {}
    for one in [r for r in str(ig_run).split(",") if r]:
        metas = load_meta(one, PER_PAIR, "pair_id")
        if not metas:
            raise SystemExit(f"no completed pairs in {one}/{PER_PAIR}")
        contrasts = {m.get("contrast") for m in metas.values()}
        if contrasts != {"own"}:
            raise SystemExit(f"expected a run with contrast latent own: {one} {contrasts}")
        inc = {pid: m for pid, m in metas.items()
               if m["included"] and (only is None or pid in only) and pid not in vectors}
        vec, nm = pair_vectors(one, inc)
        if names and nm and nm != names:
            keep = set(nm) & set(names)
            common = [n for n in (names if len(names) <= len(nm) else nm) if n in keep]
            vectors = align_map(vectors, names, common)
            vec = align_map(vec, nm, common)
            names = common
        names = names or nm
        vectors.update(vec)
        attr.update({pid: inc[pid]["attribute"] for pid in vec})
    return vectors, names, attr


def run_meta_ids(ig_run: str) -> set[str]:
    """Pairs processed in 97 / 109 runs (comma-separated)."""
    from diffusion_ao.minimal_pairs.aggregate import PER_PAIR

    return {pid for one in str(ig_run).split(",") if one for pid in load_meta(one, PER_PAIR, "pair_id")}


def check_map_pairs(map_pairs: dict[str, list[str]], maps: dict[str, dict], attrs: set[str], pids: list[str]) -> None:
    """--map-pairs: for each evaluated attribute, every map must be built from exactly the given pairs, and no evaluated
    pair may be in the maps."""
    used = {p for v in map_pairs.values() for p in v}
    both = sorted(set(pids) & used)
    if both:
        raise SystemExit(f"evaluated pairs are in --map-pairs: {both[:3]}")
    for a in sorted(attrs):
        want = set(map_pairs.get(a, []))
        if not want:
            raise SystemExit(f"--map-pairs has no pairs for attribute {a}")
        for label, (vec, attr_of) in maps.items():
            got = {p for p in vec if attr_of.get(p) == a}
            if got != want:
                raise SystemExit(f"{label} map pairs for {a} differ from --map-pairs (missing or not included: "
                                 f"{sorted(want - got)[:3]})")


def parse_ranges(text: str) -> list[tuple[int, int]]:
    out = []
    for part in text.split(","):
        a, b = part.split("-")
        out.append((int(a), int(b)))
    return out


def plan_steps(pairs: list[dict], ao_run: str, steps: list[int], ranges: list[tuple[int, int]], k: int, seed: int):
    """Design steps. Returns (list of SwapItem, list of conditions, step_modes)."""
    from diffusion_ao.minimal_pairs.swap import SwapCondition, SwapItem, select_components, swap_candidates

    vectors, names, attr_of = load_map(ao_run)
    attr_of = {**attr_of, **{p["pair_id"]: p["attribute"] for p in pairs}}
    every = [names[i] for i in swap_candidates(names)]
    sel = select_components(vectors, names, attr_of, [p["pair_id"] for p in pairs], k, seed, random=False)
    step_modes: dict[str, set[int]] = {f"s{s:02d}": {s} for s in steps}
    step_modes.update({f"r{a:02d}_{b:02d}": set(range(a, b + 1)) for a, b in ranges})
    modes = [*step_modes, "all"]
    conds = [SwapCondition(m, "allp", len(every)) for m in modes] + [SwapCondition(m, "top", k) for m in modes]
    items = []
    for p in pairs:
        s = sel.get(p["pair_id"])
        missing = [] if s else ["top"]
        top = (s or {}).get("top", [])
        comps = {c.name: every if c.sel == "allp" else top for c in conds}
        items.append(SwapItem(p, comps, {c.name: None for c in conds}, {"top": top, "missing": missing}))
    return items, conds, step_modes


def align_map(vectors: dict, names: list[str], target: list[str]) -> dict:
    """Align a map by component name to the order of target (e.g. restrict an x̂0 map up to block 23 to AO blocks 0-20)."""
    pos = {n: i for i, n in enumerate(names)}
    missing = [n for n in target if n not in pos]
    if missing:
        raise SystemExit(f"AO components missing from the x̂0 map: {missing[:3]}")
    idx = np.asarray([pos[n] for n in target])
    return {pid: v[idx] for pid, v in vectors.items()}


def start_mode(s: int) -> str:
    """Swap mode for a start step (s = 0 is all, i.e. all steps)."""
    return "all" if int(s) == 0 else f"f{int(s):02d}"


def start_of(mode: str) -> int | None:
    """Inverse of start_mode (all -> 0, f<ss> -> ss, other modes -> None)."""
    if mode == "all":
        return 0
    return int(mode[1:]) if mode.startswith("f") and mode[1:].isdigit() else None


def parse_starts(text: str | None, n_steps: int) -> tuple[int, ...]:
    """--from-steps (comma-separated; default is 0 only = all steps)."""
    if not text:
        return (0,)
    starts = tuple(sorted({int(x) for x in text.split(",") if x.strip()}))
    if not starts or starts[0] < 0 or starts[-1] >= n_steps:
        raise SystemExit(f"--from-steps must be steps in 0-{n_steps - 1}: {text!r}")
    return starts


def plan_detect(pairs: list[dict], ao_run: str, x0_run: str, ks: list[int], seed: int, spec: bool = False,
                lams: list[float] | None = None, lam_k: int = 16, exclude_kinds: tuple[str, ...] = (),
                diffnorm: bool = False, extra_ao: tuple[tuple[str, str, tuple[int, ...]], ...] = (),
                fixed: tuple[tuple[str, tuple[str, ...]], ...] = (), max_k: int | None = None,
                starts: tuple[int, ...] = (0,), n_steps: int = 28, allp: bool = False,
                extra_starts: dict[str, tuple[int, ...]] | None = None, map_pairs: dict[str, list[str]] | None = None):
    """Design detect. Pairs whose attribute has no map get empty component lists (the row stays a and counts as failure).

    The AO map is restricted to the pairs processed by 109, so that a partially finished 109 run does not leave the x̂0
    map with fewer pairs. The common map for spec is the mean over the attributes present in that map (= processed by
    109; same pairs and attributes for AO and x̂0).
    diffnorm: write-difference magnitudes from 109's npz (dn_*, all pairs with arrays), aligned to the AO candidates and
    ranked by the mean over other pairs of the same attribute.
    extra_ao: for each (row name, 97 own run of an AO at another step, k), add the top k of that map built on the same
    pairs as the AO (pairs processed by 109). fixed: (row name, components) swaps a fixed set in all pairs (e.g. the
    common 4 MLPs as a control).
    max_k: length of the selected lists (default max of ks). The randm list depends on its length, so matching the
    length of an earlier run makes rows with smaller k prefixes of that run's lists.
    starts: steps at which swapping starts (from s to n_steps - 1). Rows for ao / x0 / randm (and spec / diffnorm) and
    extra_ao are built per s (rows in extra_starts only for those s). allp adds an all-components row per s. fixed and
    lambda rows are all-steps only. With starts = (0,) and no allp, rows and return values are those of a plain
    all-steps run.
    map_pairs: {attribute: [pair_id, ...]}. AO and x̂0 maps are built from these pairs only (they must be included in
    both maps) and evaluated pairs must not be among them (every pair's map is then the mean over the same pairs)."""
    from diffusion_ao.minimal_pairs.aggregate import PER_PAIR
    from diffusion_ao.minimal_pairs.swap import SwapCondition, SwapItem, select_components, swap_candidates

    mk = max(max(ks), max_k or 0)
    pids = [p["pair_id"] for p in pairs]
    pair_attr = {p["pair_id"]: p["attribute"] for p in pairs}
    if map_pairs:
        only = {p for v in map_pairs.values() for p in v}
        vec_ao, names_ao, attr_ao = load_map(ao_run, only)
        vec_x0, names_x0, attr_x0 = load_map(x0_run, only)
        check_map_pairs(map_pairs, {"AO": (vec_ao, attr_ao), "x̂0": (vec_x0, attr_x0)}, set(pair_attr.values()), pids)
    else:
        vec_ao, names_ao, attr_ao = load_map(ao_run, run_meta_ids(x0_run))
        vec_x0, names_x0, attr_x0 = load_map(x0_run)
    if not names_ao:                                       # no included pairs in the AO map (reduced run); rows are empty
        names_ao = names_x0
    if names_ao != names_x0:
        vec_x0 = align_map(vec_x0, names_x0, names_ao)       # map measured up to block 23 with 109 --probe-last
    sel_ao = select_components(vec_ao, names_ao, {**attr_ao, **pair_attr}, pids, mk, seed, random=False, matched=True,
                               specific=spec, matched_spec=spec, exclude_kinds=exclude_kinds)
    sel_x0 = select_components(vec_x0, names_ao, {**attr_x0, **pair_attr}, pids, mk, seed, random=False, specific=spec,
                               exclude_kinds=exclude_kinds)
    sel_dn: dict = {}
    if diffnorm:
        from diffusion_ao.minimal_pairs.aggregate import pair_diffnorms

        metas_x0 = load_meta(x0_run, PER_PAIR, "pair_id")
        vec_dn, names_dn = pair_diffnorms(x0_run, sorted(metas_x0))
        if not vec_dn:
            raise SystemExit(f"{x0_run} has no write-difference arrays (dn_*); run 109 with diffnorm output")
        if names_dn != names_ao:
            vec_dn = align_map(vec_dn, names_dn, names_ao)
        attr_dn = {pid: metas_x0[pid]["attribute"] for pid in vec_dn}
        sel_dn = select_components(vec_dn, names_ao, {**attr_dn, **pair_attr}, pids, mk, seed, random=False,
                                   exclude_kinds=exclude_kinds)
    extra_sel: dict[str, dict] = {}
    for name, run_dir, eks in extra_ao:
        vec_e, names_e, attr_e = load_map(run_dir, run_meta_ids(x0_run))
        if names_e and names_e != names_ao:
            vec_e = align_map(vec_e, names_e, names_ao)
        extra_sel[name] = select_components(vec_e, names_ao, {**attr_e, **pair_attr}, pids, max(eks), seed,
                                            random=False, exclude_kinds=exclude_kinds)
    for name, comps in fixed:
        bad = [c for c in comps if c not in names_ao]
        if bad:
            raise SystemExit(f"--fixed {name} components are not candidates: {bad}")
    sels = ("ao", "x0", "randm") + (("ao_spec", "x0_spec", "randms") if spec else ()) + (("diffnorm",) if diffnorm else ())
    extra_starts = extra_starts or {}
    bad = {n: s for n, ss in extra_starts.items() for s in ss if s not in starts}
    if bad or set(extra_starts) - {name for name, _run, _k in extra_ao}:
        raise SystemExit(f"--extra-ao @ steps must be in --from-steps {list(starts)} and names must be --extra-ao rows: {extra_starts}")
    modes = [start_mode(s) for s in starts]
    conds = [SwapCondition(m, sel, int(k)) for m in modes for sel in sels for k in sorted(ks)]
    conds += [SwapCondition(m, name, int(k)) for name, _run, eks in extra_ao
              for m in ([start_mode(s) for s in extra_starts[name]] if name in extra_starts else modes) for k in sorted(eks)]
    conds += [SwapCondition("all", name, len(comps)) for name, comps in fixed]
    every = [names_ao[i] for i in swap_candidates(names_ao)] if allp else []
    conds += [SwapCondition(m, "allp", len(every)) for m in modes] if allp else []
    lam_sels = ("ao", "x0", "randm") + (("ao_spec", "x0_spec") if spec else ())
    conds += [SwapCondition("all", sel, int(lam_k), lam=float(lam)) for sel in lam_sels for lam in sorted(lams or [])
              if float(lam) != 1.0]
    items = []
    for p in pairs:
        pid = p["pair_id"]
        a, x = sel_ao.get(pid), sel_x0.get(pid)
        lists = {"ao": (a or {}).get("top", []), "x0": (x or {}).get("top", []), "randm": (a or {}).get("randm", [])}
        if diffnorm:
            lists["diffnorm"] = (sel_dn.get(pid) or {}).get("top", [])
        for name, sel_e in extra_sel.items():
            lists[name] = (sel_e.get(pid) or {}).get("top", [])
        for name, comps in fixed:
            lists[name] = list(comps)
        if allp:
            lists["allp"] = every
        if spec:
            lists.update({"ao_spec": (a or {}).get("spec", []), "x0_spec": (x or {}).get("spec", []),
                          "randms": (a or {}).get("randms", [])})
        comps = {c.name: lists[c.sel][:c.k] for c in conds}
        missing = [k for k, v in lists.items() if not v]
        items.append(SwapItem(p, comps, {c.name: None for c in conds},
                              {**lists, "missing": missing, "loo_pairs": {"ao": (a or {}).get("loo_pairs"),
                                                                          "x0": (x or {}).get("loo_pairs")}}))
    step_modes = {start_mode(s): set(range(s, n_steps)) for s in starts if s > 0}
    return items, conds, step_modes or None


def parse_extra_ao(items: list[str], ks: list[int]) -> tuple[tuple[str, str, tuple[int, ...]], ...]:
    """`row name=run dir[:k,k][@s,s]` (k defaults to --ks; @ start steps are parsed by `parse_extra_starts`). The row name
    must not end in a digit (the condition name all_<name><k> would be ambiguous)."""
    out = []
    for item in items:
        name, _, rest = item.partition("=")
        run_dir, _, kpart = rest.partition("@")[0].partition(":")
        if not name or not run_dir or name[-1].isdigit():
            raise SystemExit(f"--extra-ao must be name=run dir[:k,k] with a name not ending in a digit: {item!r}")
        out.append((name, run_dir, tuple(int(k) for k in kpart.split(",")) if kpart else tuple(ks)))
    return tuple(out)


def parse_extra_starts(items: list[str]) -> dict[str, tuple[int, ...]]:
    """`@s,s` of --extra-ao (start steps for that map's rows; default all of --from-steps)."""
    out = {}
    for item in items:
        name, _, rest = item.partition("=")
        _, at, spart = rest.partition("@")
        if at:
            out[name] = tuple(sorted({int(s) for s in spart.split(",") if s.strip()}))
    return out


def parse_fixed(items: list[str]) -> tuple[tuple[str, tuple[str, ...]], ...]:
    out = []
    for item in items:
        name, _, comps = item.partition("=")
        if not name or not comps or name[-1].isdigit():
            raise SystemExit(f"--fixed must be name=component,component,... with a name not ending in a digit: {item!r}")
        out.append((name, tuple(c.strip() for c in comps.split(",") if c.strip())))
    return tuple(out)


def plan_late(pairs: list[dict], ao_run: str, ref_run: str, ks: list[int], late_from: int, seed: int):
    """Design late. Pairs whose attribute has no map get empty component lists (the row stays a and counts as failure)."""
    from diffusion_ao.minimal_pairs.final_block import block_of
    from diffusion_ao.minimal_pairs.swap import SwapCondition, SwapItem, select_components, swap_candidates

    mk = max(ks)
    pids = [p["pair_id"] for p in pairs]
    pair_attr = {p["pair_id"]: p["attribute"] for p in pairs}
    vec, names, attr = load_map(ao_run)
    vec_ref, names_ref, attr_ref = load_map(ref_run)
    tail = [i for i, n in enumerate(names) if block_of(n) >= late_from]
    if not tail:
        raise SystemExit(f"no components at block >= {late_from} in the map: {ao_run}")
    names_late = [names[i] for i in tail]
    vec_late = {p: v[tail] for p, v in vec.items()}
    every = [names_late[i] for i in swap_candidates(names_late)]
    sel = select_components(vec, names, {**attr, **pair_attr}, pids, mk, seed, random=False, matched=True)
    sel_ref = select_components(vec_ref, names_ref, {**attr_ref, **pair_attr}, pids, mk, seed, random=False)
    sel_late = select_components(vec_late, names_late, {**attr, **pair_attr}, pids, mk, seed, random=True)
    conds = [SwapCondition("all", s, int(k)) for s in ("ao23", "ao20", "randm", "late", "laterand") for k in sorted(ks)]
    conds.append(SwapCondition("all", "lateall", len(every)))
    items = []
    for p in pairs:
        pid = p["pair_id"]
        a, r, t = sel.get(pid), sel_ref.get(pid), sel_late.get(pid)
        lists = {"ao23": (a or {}).get("top", []), "ao20": (r or {}).get("top", []), "randm": (a or {}).get("randm", []),
                 "late": (t or {}).get("top", []), "laterand": (t or {}).get("rand", []), "lateall": every}
        comps = {c.name: lists[c.sel][:c.k] for c in conds}
        missing = [k for k, v in lists.items() if not v]
        items.append(SwapItem(p, comps, {c.name: None for c in conds}, {**lists, "missing": missing}))
    return items, conds, None


def run_gen(args, cfg, run: ExperimentRun, items, conds, step_modes) -> dict:
    from diffusion_ao.minimal_pairs.swap import PER_PAIR, SwapJob, save_result
    from diffusion_ao.steering.train import DiffusionBackend

    mpc = cfg.minimal_pairs
    sc = mpc.swap
    done = done_ids(run.dir, PER_PAIR, "pair_id")
    todo = [it for it in items if it.pair_id not in done]
    logger.info("run dir %s (%d pairs done, %d remaining)", run.dir, len(items) - len(todo), len(todo))
    if not todo:
        return {"new": 0, "timing": [], "seconds": 0.0}
    from diffusion_ao.dm.ops import load_pipeline

    pipe = load_pipeline(cfg, args.device, DTYPES[cfg.diffusion.dtype])
    texts = list(dict.fromkeys(t for it in todo for t in (it.pair["text_a"], it.pair["text_b"])))
    backend = DiffusionBackend.from_pipe(pipe, cfg, texts, args.device)
    pipe.transformer.requires_grad_(False)
    pipe.transformer.eval()
    torch.cuda.empty_cache()
    job = SwapJob(backend, None, args.step, mpc.readout, conds, run.dir, cfg_both=sc.cfg_both, attn_chunk=sc.attn_chunk,
                  ao_batch=mpc.ao_batch, step_modes=step_modes)
    batch = args.pair_batch or sc.pair_batch
    t_start = time.time()
    n_new, timing_rows = 0, []
    for start in range(0, len(todo), batch):
        chunk = todo[start:start + batch]
        t0 = time.time()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        results = job.run(chunk)
        for meta, rows in results:
            save_result(run.dir, meta, rows)
        n_new += len(results)
        sec = time.time() - t0
        peak = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0.0
        timing_rows.append({"pairs": len(results), "seconds": round(sec, 1), "peak_gib": round(peak, 1),
                            **{f"t_{k}": v for k, v in results[0][0]["timing_sec"].items()}})
        logger.info("[110 gen] %d/%d pairs %.0f s (peak %.1f GiB)", start + len(chunk), len(todo), sec, peak)
        torch.cuda.empty_cache()
    del job, backend, pipe
    gc.collect()
    torch.cuda.empty_cache()
    return {"new": n_new, "timing": timing_rows, "seconds": time.time() - t_start}


def run_vlm(args, cfg, run: ExperimentRun) -> int:
    from diffusion_ao.eval.local_vlm import LocalVlm, matched_vlm_for
    from diffusion_ao.minimal_pairs.swap import PER_PAIR, score_swap_images

    mpc = cfg.minimal_pairs
    local = cfg.eval.x0_vlm.local
    model_id = matched_vlm_for(cfg.training.decoder_model_id, args.vlm_model or mpc.final_check.vlm_model
                               or local.model_id)
    metas = load_meta(run.dir, PER_PAIR, "pair_id")
    vlm = LocalVlm(model_id, device=args.device, dtype=local.dtype, batch_size=mpc.swap.vlm_batch_size,
                   max_new_tokens=16, cache_dir=cfg.api_cache_dir)
    try:
        n = score_swap_images(vlm, metas, run.dir, all_values=False)
    finally:
        vlm.close()
    run.add_note("local VLM", model_id)
    return n


PRESERVE_COLUMNS = ["pair_id", "image", "lpips_a", "lpips_b", "ds_a", "ds_b", "pix_a", "pix_b"]


def run_preserve(args, cfg, run: ExperimentRun, batch: int = 16) -> int:
    """Append LPIPS (AlexNet), DreamSim and mean pixel difference (0-1) to a and b for all images to preserve.csv
    (pairs already written are skipped). Returns the number of new pairs."""
    import pandas as pd
    from PIL import Image

    from diffusion_ao.io_retry import retry_write
    from diffusion_ao.minimal_pairs.swap import PER_PAIR
    from diffusion_ao.steering.attr.metrics import PreserveMetrics

    metas = load_meta(run.dir, PER_PAIR, "pair_id")
    path = run.dir / PRESERVE
    done = set(pd.read_csv(path, usecols=["pair_id"])["pair_id"]) if path.exists() else set()
    todo = [(pid, m) for pid, m in sorted(metas.items()) if pid not in done]
    if not todo:
        return 0
    pm = PreserveMetrics(args.device, cfg.hf_home)
    buf: list[dict] = []

    def flush() -> None:
        if not buf:
            return
        frame = pd.DataFrame(buf, columns=PRESERVE_COLUMNS)
        retry_write(lambda: frame.to_csv(path, mode="a", header=not path.exists(), index=False), path)
        buf.clear()

    for j, (pid, m) in enumerate(todo):
        ims = {n: Image.open(run.dir / rel).convert("RGB") for n, rel in m["images"].items()}
        arr = {n: np.asarray(im, dtype=np.float32) / 255.0 for n, im in ims.items()}
        names = list(ims)
        out = {n: {"pair_id": pid, "image": n} for n in names}
        for ref in ("a", "b"):
            for i in range(0, len(names), batch):
                chunk = names[i:i + batch]
                lp, ds = pm.pairs([ims[n] for n in chunk], [ims[ref]] * len(chunk))
                for n, x, y in zip(chunk, lp, ds):
                    out[n].update({f"lpips_{ref}": x, f"ds_{ref}": y, f"pix_{ref}": float(np.abs(arr[n] - arr[ref]).mean())})
        buf += list(out.values())
        if (j + 1) % 10 == 0:
            flush()
            logger.info("[110 preserve] %d/%d pairs", j + 1, len(todo))
    flush()
    del pm
    gc.collect()
    torch.cuda.empty_cache()
    run.add_note(PRESERVE, "per-image LPIPS (AlexNet), DreamSim and mean pixel difference (RGB 0-1) to a and b")
    return len(todo)


# ---- summary -----------------------------------------------------------------------------------


def _pct(x: float) -> float | None:
    return None if x is None or not np.isfinite(x) else round(float(x), 3)


def rate_rows(frame, keys: list[str]) -> list[dict]:
    from diffusion_ao.minimal_pairs.success import rate_row

    rows = []
    for vals, sub in frame.groupby(keys, sort=False):
        vals = vals if isinstance(vals, tuple) else (vals,)
        r = rate_row(sub)
        rows.append({**dict(zip(keys, vals)), "pairs": r["n"], "successes": r["success"], "rate": _pct(r["rate"]),
                     "95% CI": f"[{r['lo']:.3f}, {r['hi']:.3f}]", "VLM shift": _pct(r["moved"]), "broken": r["broken"]})
    return rows


def plot_steps(frame, steps: list[int]):
    from diffusion_ao.block_roles.aggregate import GRID, INK, INK_2, _plt
    from diffusion_ao.minimal_pairs.success import rate_row

    plt, _ = _plt()
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    pos = {s: i for i, s in enumerate(steps)}
    for off, sel in ((-0.12, "allp"), (0.12, "top")):
        sub = frame[frame["sel"] == sel]
        xs, ys, lo, hi = [], [], [], []
        for s in steps:
            r = rate_row(sub[sub["mode"] == f"s{s:02d}"])
            xs.append(pos[s] + off)
            ys.append(r["rate"])
            lo.append(max(0.0, r["rate"] - r["lo"]))
            hi.append(max(0.0, r["hi"] - r["rate"]))
        ax.errorbar(xs, ys, yerr=[lo, hi], fmt="o", color=SEL_COLORS[sel], markersize=8, capsize=0, elinewidth=1.4,
                    label=SEL_LABELS[sel])
        whole = rate_row(sub[sub["mode"] == "all"])["rate"]
        ax.axhline(whole / 28, color=SEL_COLORS[sel], linewidth=1.2, linestyle=":")
    ax.axhline(0.20, color=INK_2, linewidth=1.0, linestyle="--")
    ax.set_xticks(range(len(steps)))
    ax.set_xticklabels([str(s) for s in steps])
    ax.set_xlabel("swapped step")
    ax.set_ylabel("success rate")
    ax.set_title("Swapping one step (dotted = all-step rate / 28, dashed = 0.20)", color=INK, fontsize=10, loc="left")
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    return fig


def plot_detect(frame, ks: list[int], sels: tuple[str, ...] = ("ao", "x0", "randm")):
    from diffusion_ao.block_roles.aggregate import GRID, INK, _plt
    from diffusion_ao.minimal_pairs.success import rate_row

    plt, _ = _plt()
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    for sel in sels:
        sub = frame[frame["sel"] == sel]
        rs = [rate_row(sub[sub["k"] == k]) for k in ks]
        y = np.array([r["rate"] for r in rs])
        ax.errorbar(ks, y, yerr=[np.maximum(y - [r["lo"] for r in rs], 0), np.maximum(np.array([r["hi"] for r in rs]) - y, 0)],
                    color=SEL_COLORS[sel], marker="o", markersize=8, linewidth=2, elinewidth=1.2, capsize=0,
                    label=SEL_LABELS[sel])
    ax.set_xscale("log", base=2)
    ax.set_xticks(ks)
    ax.set_xticklabels([str(k) for k in ks])
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("k (swapped components)")
    ax.set_ylabel("success rate")
    ax.set_title("All-step swap of the detected components", color=INK, fontsize=10, loc="left")
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    return fig


def write_summary(args, cfg, run: ExperimentRun, steps: list[int], ks: list[int]) -> None:
    from diffusion_ao.minimal_pairs.success import overlap_rows, paired_difference, success_frame
    from diffusion_ao.minimal_pairs.swap import PER_PAIR, VLM
    from diffusion_ao.minimal_pairs.swap_summary import image_checks

    metas = load_meta(run.dir, PER_PAIR, "pair_id")
    vlms = load_meta(run.dir, VLM, "pair_id")
    if not vlms:
        return
    checks = image_checks(run.dir, metas)
    frame = success_frame(metas, vlms, checks)
    frame.to_csv(run.dir / "metrics.csv", index=False)
    checks.to_csv(run.dir / "image_checks.csv", index=False)
    n_boot = args.bootstrap or cfg.minimal_pairs.bootstrap * 10
    run.add_note("metrics.csv", "s, s_a, s_b, broken and success per pair x condition (long format)")
    from diffusion_ao.minimal_pairs.validity import rule_text

    run.add_note("broken-image rule", rule_text() + ". The older simple rule is broken_old in image_checks.csv")
    run.add_note("success", "l(v_b | image) > l(v_a | image) on the swapped image and not broken. Intervals are Wilson 95%. "
                 "VLM shift is sum(s(I) - s(a)) / sum(s(b) - s(a))")
    if frame.empty:
        return
    full = frame
    frame = frame[frame["lam"] == 1.0]                     # main tables use only lambda = 1 (full swap) rows
    if args.design == "detect" and frame["mode"].nunique() > 1:
        write_start_summary(run, frame, ks, n_boot)
        return
    if args.design == "steps":
        run.add_result_table("success rate per swap mode x components", rate_rows(frame, ["mode", "sel"]))
        run.save_plot(plot_steps(frame, steps), "steps",
                      "success rate and 95% CI of single-step swaps (dotted = all-step rate / 28, dashed = 0.20)")
        return
    run.add_result_table("success rate per selection x k", rate_rows(frame, ["sel", "k"]))
    if args.design == "late":
        rows = []
        for a, b in (("ao23", "randm"), ("ao23", "ao20"), ("late", "laterand")):
            for label, kw in (("resample pairs", {}), ("resample attributes", {"cluster": True})):
                d = paired_difference(frame, a, b, ks, n_boot, **kw)
                rows.append({"diff": f"{a} - {b}", "aggregation": label, "pairs": d["n"], "first": _pct(d["rate_a"]),
                             "second": _pct(d["rate_b"]), "Δ": _pct(d["diff"]), "95% CI": f"[{d['lo']:.3f}, {d['hi']:.3f}]"})
        run.add_result_table(f"difference of mean success rate over k {ks} (bootstrap {n_boot} resamples)", rows)
        run.add_result_table("top-k component overlap (block-23 vs block-20 maps)", overlap_rows(metas, "ao23", "ao20", ks))
        run.save_plot(plot_detect(frame, ks, ("ao23", "ao20", "randm", "late", "laterand")), "late",
                      "success rate and 95% CI when swapping detected components at all steps")
        return
    rows = []
    for label, kw in (("main: pairs with both maps, resample pairs", {}),
                      ("sensitivity: resample attributes", {"cluster": True}),
                      ("sensitivity: pairs without a map count as failures", {"include_missing": True})):
        d = paired_difference(frame, "ao", "x0", ks, n_boot, **kw)
        rows.append({"aggregation": label, "pairs": d["n"], "AO": _pct(d["rate_a"]), "x̂0 -> VLM": _pct(d["rate_b"]),
                     "Δ": _pct(d["diff"]), "95% CI": f"[{d['lo']:.3f}, {d['hi']:.3f}]"})
    run.add_result_table(f"main metric Δ = difference of mean success rate over k {ks} (AO - x̂0 -> VLM; bootstrap "
                         f"{n_boot} resamples)", rows)
    run.add_result_table("difference per k (AO - x̂0 -> VLM)",
                         [{"k": k, **{a: _pct(b) if isinstance(b, float) else b
                                      for a, b in paired_difference(frame, "ao", "x0", [k], n_boot).items()}} for k in ks])
    run.add_result_table("top-k component overlap (AO vs x̂0 -> VLM)", overlap_rows(metas, "ao", "x0", ks))
    run.save_plot(plot_detect(frame, ks), "detect", "success rate and 95% CI when swapping detected components at all steps")
    if "diffnorm" in set(frame["sel"]):
        rows = []
        for a, b in (("ao", "diffnorm"), ("x0", "diffnorm")):
            for kk in (ks, *[[k] for k in ks]):
                rows.append(_diff_row(paired_difference(frame, a, b, kk, n_boot), diff=f"{a} - {b}", k=",".join(map(str, kk))))
        run.add_result_table(f"difference from the magnitude baseline (diffnorm) (success rate; bootstrap {n_boot} resamples)", rows)
        run.add_result_table("top-k component overlap (AO vs diffnorm)", overlap_rows(metas, "ao", "diffnorm", ks))
        run.add_result_table("top-k component overlap (x̂0 -> VLM vs diffnorm)", overlap_rows(metas, "x0", "diffnorm", ks))
        run.save_plot(plot_detect(frame, ks, ("ao", "x0", "diffnorm", "randm")), "detect_diffnorm",
                      "success rate and 95% CI when swapping AO / x̂0 -> VLM / diffnorm / random components at all steps")
    write_detect_extra(args, cfg, run, full, frame, metas, ks, n_boot)


def start_preserve(run_dir: Path, frame):
    """Add the start step (start), ρ = d(I, a) / d(b, a) (LPIPS, DreamSim) from preserve.csv and whether I is closer to a
    (LPIPS) to frame."""
    import pandas as pd

    f = frame.assign(start=[start_of(m) for m in frame["mode"]])
    path = Path(run_dir) / PRESERVE
    if not path.exists():
        return f, False
    p = pd.read_csv(path)
    ab = p[p["image"] == "b"].set_index("pair_id")
    p = p.assign(rho_lpips=p["lpips_a"] / p["pair_id"].map(ab["lpips_a"]),
                 rho_ds=p["ds_a"] / p["pair_id"].map(ab["ds_a"]), near_a=p["lpips_a"] < p["lpips_b"])
    p = p.rename(columns={"image": "condition"})[["pair_id", "condition", "rho_lpips", "rho_ds", "near_a"]]
    return f.merge(p, on=["pair_id", "condition"], how="left"), True


def write_start_summary(run: ExperimentRun, frame, ks: list[int], n_boot: int) -> None:
    """Tables and figures for --from-steps runs. All steps (all) is start step 0."""
    from diffusion_ao.minimal_pairs.success import paired_difference

    f, has_p = start_preserve(run.dir, frame)
    f = f[f["start"].notna()].astype({"start": int})
    starts = sorted(int(s) for s in f["start"].unique())
    rows = rate_rows(f.sort_values(["start", "sel", "k"], kind="stable"), ["start", "sel", "k"])
    if has_p:
        for r in rows:
            g = f[(f["start"] == r["start"]) & (f["sel"] == r["sel"]) & (f["k"] == r["k"])]
            ok = g[g["success"]]
            r.update({"median ρ LPIPS": _pct(g["rho_lpips"].median()), "median ρ DreamSim": _pct(g["rho_ds"].median()),
                      "near a (LPIPS)": _pct(g["near_a"].astype(float).mean()),
                      "median ρ LPIPS of successes": _pct(ok["rho_lpips"].median()) if len(ok) else None})
    run.add_result_table("start step x selection x k: success rate" + (" and distance from a (ρ = d(I, a) / d(b, a))" if has_p else ""),
                         rows)
    diffs = []
    for s in starts:
        sub = f[f["start"] == s]
        for a, b in (("ao", "x0"), ("ao", "randm")):
            if {a, b} <= set(sub["sel"]):
                diffs.append(_diff_row(paired_difference(sub, a, b, ks, n_boot), start_step=s, diff=f"{a} - {b}"))
    run.add_result_table(f"per start step: difference of mean success rate over k {ks} (paired bootstrap, {n_boot} resamples)",
                         diffs)
    vs0 = []
    for sel in [x for x in ("ao", "x0", "randm", "allp") if x in set(f["sel"])]:
        g = f[f["sel"] == sel]
        kk = sorted({int(k) for k in g["k"]} & set(ks)) if sel != "allp" else sorted({int(k) for k in g["k"]})
        g = g.assign(sel=[f"s{int(s)}" for s in g["start"]])
        for s in starts[1:]:
            if {f"s{s}", "s0"} <= set(g["sel"]):
                vs0.append(_diff_row(paired_difference(g, f"s{s}", "s0", kk, n_boot), selection=sel, start_step=s))
    run.add_result_table(f"start step s - all steps (s = 0): success rate (mean over k; paired bootstrap, {n_boot} resamples)",
                         vs0)
    run.save_plot(plot_starts(f, ks, "success"), "start_steps",
                  "success rate and 95% CI per start step (per k; dashed = all components)")
    if has_p:
        run.save_plot(plot_starts(f, ks, "rho_lpips"), "start_steps_rho",
                      "median ρ LPIPS = d(I, a) / d(b, a) per start step (per k; dashed = all components)")


def plot_starts(f, ks: list[int], what: str):
    """x = start step, panel = k, line = selection (ao, x0, randm). All components (allp) dashed in every panel.
    what is success or rho_lpips."""
    from diffusion_ao.block_roles.aggregate import GRID, INK, INK_2, _plt
    from diffusion_ao.minimal_pairs.success import rate_row

    plt, _ = _plt()
    starts = sorted(int(s) for s in f["start"].unique())
    fig, axes = plt.subplots(1, len(ks), figsize=(3.4 * len(ks), 3.4), sharey=True, squeeze=False)

    def line(ax, sub, color, label, dashed=False):
        ys, lo, hi = [], [], []
        for s in starts:
            g = sub[sub["start"] == s]
            if what == "success":
                r = rate_row(g)
                ys.append(r["rate"])
                lo.append(max(0.0, r["rate"] - r["lo"]))
                hi.append(max(0.0, r["hi"] - r["rate"]))
            else:
                ys.append(float(g[what].median()) if len(g) else np.nan)
        kw = {"color": color, "label": label, "linewidth": 1.6 if dashed else 2, "linestyle": "--" if dashed else "-"}
        if what == "success" and not dashed:
            ax.errorbar(starts, ys, yerr=[lo, hi], marker="o", markersize=6, elinewidth=1.0, capsize=0, **kw)
        else:
            ax.plot(starts, ys, marker="o" if not dashed else None, markersize=6, **kw)

    for ax, k in zip(axes[0], ks):
        for sel in ("ao", "x0", "randm"):
            sub = f[(f["sel"] == sel) & (f["k"] == k)]
            if len(sub):
                line(ax, sub, SEL_COLORS[sel], SEL_LABELS[sel])
        if "allp" in set(f["sel"]):
            line(ax, f[f["sel"] == "allp"], INK_2, SEL_LABELS["allp"], dashed=True)
        ax.set_title(f"k = {k}", color=INK, fontsize=10, loc="left")
        ax.set_xticks(starts)
        ax.set_xlabel("first swapped step")
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for s_ in ("top", "right"):
            ax.spines[s_].set_visible(False)
    axes[0][0].set_ylabel("success rate" if what == "success" else "median d(I, a) / d(b, a) (LPIPS)")
    if what == "success":
        axes[0][0].set_ylim(-0.02, 1.02)
    axes[0][0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    return fig


def _diff_row(d: dict, **keys) -> dict:
    return {**keys, "pairs": d["n"], "first": _pct(d["rate_a"]), "second": _pct(d["rate_b"]), "Δ": _pct(d["diff"]),
            "95% CI": f"[{d['lo']:.3f}, {d['hi']:.3f}]" if np.isfinite(d["lo"]) else None}


def write_detect_extra(args, cfg, run: ExperimentRun, full, frame, metas: dict, ks: list[int], n_boot: int) -> None:
    """Extra detect tables: spec, lambda, Delta split by readout difference, and the share of later blocks in the x̂0 map."""
    from diffusion_ao.minimal_pairs.success import lam_slopes, late_share, overlap_rows, paired_difference, slope_difference

    sels = set(frame["sel"])
    if {"ao_spec", "x0_spec"} <= sels:
        rows = []
        for a, b in (("ao_spec", "x0_spec"), ("ao_spec", "randms"), ("ao", "ao_spec"), ("x0", "x0_spec")):
            for label, kw in (("resample pairs", {}), ("resample attributes", {"cluster": True})):
                rows.append(_diff_row(paired_difference(frame, a, b, ks, n_boot, **kw), diff=f"{a} - {b}", aggregation=label))
        run.add_result_table(f"spec components (difference of mean success rate over k {ks}; bootstrap {n_boot} resamples)",
                             rows)
        run.add_result_table("top-k component overlap (AO spec vs x̂0 -> VLM spec)", overlap_rows(metas, "ao_spec", "x0_spec", ks))
        run.save_plot(plot_detect(frame, ks, ("ao", "x0", "ao_spec", "x0_spec", "randm", "randms")), "detect_spec",
                      "success rate and 95% CI when swapping top and spec components at all steps")
    lam_rows = full[full["lam"] != 1.0]
    if not lam_rows.empty:
        from diffusion_ao.minimal_pairs.success import rate_row

        k = int(lam_rows["k"].iloc[0])
        sub = full[full["k"] == k]
        lams = sorted(set(sub["lam"]))
        table = []
        for sel in [s for s in ("ao", "x0", "ao_spec", "x0_spec", "randm") if s in set(lam_rows["sel"])]:
            row = {"selection": sel, "k": k}
            for lam in lams:
                r = rate_row(sub[(sub["sel"] == sel) & (sub["lam"] == lam) & ~sub["missing"]])
                row[f"λ={lam:g} rate"] = _pct(r["rate"])
                row[f"λ={lam:g} shift"] = _pct(r["moved"])
            table.append(row)
        run.add_result_table(f"success rate and VLM shift per λ (k = {k}, pairs with both maps)", table)
        sl = lam_slopes(sub, k)
        rows = []
        for a, b in (("ao", "x0"), ("ao_spec", "x0_spec"), ("ao", "randm"), ("ao_spec", "randm")):
            d = slope_difference(sl, a, b, n_boot)
            if d["n"]:
                rows.append({"diff": f"{a} - {b}", "pairs": d["n"], "first slope": _pct(d["a"]), "second slope": _pct(d["b"]),
                             "mean diff": _pct(d["diff"]), "95% CI": f"[{d['lo']:.3f}, {d['hi']:.3f}]"})
        run.add_result_table(f"slope of VLM shift vs λ (per pair, through the origin; k = {k})", rows)
        run.save_plot(plot_lambda(sub, k), "lambda", f"VLM shift vs λ (k = {k}, pooled ratio over pairs; λ = 0 is a)")
    if getattr(args, "strata", None):
        strata = json.loads(Path(args.strata).read_text(encoding="utf-8"))
        gaps = {a: v.get("gap") for a, v in strata.items() if v.get("gap") is not None}
        present = sorted(set(frame["attribute"]))
        known = [a for a in present if a in gaps]
        if known:
            med = float(np.median([gaps[a] for a in known]))
            hi_attrs = {a for a in known if gaps[a] >= med}
            lo_attrs = set(known) - hi_attrs
            rows = []
            for label, attrs in ((f"attributes with large readout difference (>= {med:.3f})", hi_attrs),
                                 (f"small (< {med:.3f})", lo_attrs)):
                for a, b in (("ao", "x0"), ("ao_spec", "x0_spec")):
                    if a in sels and b in sels:
                        rows.append(_diff_row(paired_difference(frame, a, b, ks, n_boot, attrs=attrs), group=label,
                                              attribute=", ".join(sorted(attrs)), diff=f"{a} - {b}"))
            run.add_result_table(f"Δ split by readout difference (AUC of AO - AUC of x̂0 -> VLM) ({args.strata})", rows)
        per = []
        for a in present:
            sub = frame[(frame["attribute"] == a)]
            d = paired_difference(frame, "ao", "x0", ks, 0, attrs={a})
            row = {"attribute": a, "readout difference": _pct(gaps.get(a)) if gaps.get(a) is not None else None,
                   "AO AUC": (strata.get(a) or {}).get("ao"), "VLM AUC": (strata.get(a) or {}).get("vlm"),
                   "pairs": d["n"], "AO": _pct(d["rate_a"]), "x̂0": _pct(d["rate_b"]), "Δ": _pct(d["diff"])}
            if "ao_spec" in sels:
                ds = paired_difference(frame, "ao_spec", "x0_spec", ks, 0, attrs={a})
                row.update({"AO spec": _pct(ds["rate_a"]), "x̂0 spec": _pct(ds["rate_b"]), "Δ spec": _pct(ds["diff"])})
            per.append(row)
        run.add_result_table("success rate per attribute (mean over k) and readout difference", per)
    if getattr(args, "x0_run", None):
        vec_x0, names_x0, attr_x0 = load_map(args.x0_run)
        last = max(int(n[1:3]) for n in names_x0)
        ao_run = getattr(args, "ao_run", None) or cfg.minimal_pairs.swap.ig_run
        ao_last = max(int(n[1:3]) for n in load_map(ao_run)[1]) if ao_run else cfg.minimal_pairs.readout
        if last > ao_last:
            share = late_share(vec_x0, names_x0, ao_last)
            by: dict[str, list[float]] = {}
            for pid, v in share.items():
                by.setdefault(attr_x0[pid], []).append(v)
            run.add_result_table(f"share of |AtP-IG| of x̂0 -> VLM in blocks {ao_last + 1}-{last} (not measurable by the AO; "
                                 "mean over pairs)",
                                 [{"attribute": a, "pairs": len(v), "share": _pct(float(np.mean(v)))} for a, v in sorted(by.items())]
                                 + [{"attribute": "(all)", "pairs": len(share),
                                     "share": _pct(float(np.nanmean(list(share.values()))))}])


def plot_lambda(sub, k: int):
    from diffusion_ao.block_roles.aggregate import GRID, INK, _plt
    from diffusion_ao.minimal_pairs.success import rate_row

    plt, _ = _plt()
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    lams = sorted(set(sub["lam"]))
    for sel in [s for s in ("ao", "x0", "ao_spec", "x0_spec", "randm") if s in set(sub["sel"])]:
        ys = [0.0] + [rate_row(sub[(sub["sel"] == sel) & (sub["lam"] == lam) & ~sub["missing"]])["moved"] for lam in lams]
        ax.plot([0.0, *lams], ys, color=SEL_COLORS[sel], marker="o", markersize=7, linewidth=2, label=SEL_LABELS[sel])
    ax.axhline(0.0, color=GRID, linewidth=0.8)
    ax.axhline(1.0, color=GRID, linewidth=0.8, linestyle=":")
    ax.set_xlabel("λ (fraction of b's write)")
    ax.set_ylabel("VLM shift (a = 0, b = 1)")
    ax.set_title(f"Graded swap of the detected components (k = {k})", color=INK, fontsize=10, loc="left")
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    return fig


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--design", choices=["steps", "detect", "late"], required=True)
    ap.add_argument("--neutral-run", required=False, default=None, help="108 run dir")
    ap.add_argument("--ao-run", default=None, help="run dir of the AO AtP-IG (97 own) (default: minimal_pairs.swap.ig_run)")
    ap.add_argument("--x0-run", default=None, help="run dir of the x̂0 -> VLM AtP-IG (109) (required for detect)")
    ap.add_argument("--ref-run", default=None, help="late: run dir of the block-20 AO AtP-IG (97 own) to compare")
    ap.add_argument("--late-from", type=int, default=21, help="late: blocks from this one on are late candidates")
    ap.add_argument("--step", type=int, default=6, help="map step (recorded in the summary; for steps, the step of the top-k map)")
    ap.add_argument("--steps", default="0,1,2,3,6,13,24", help="steps: steps for single-step swaps")
    ap.add_argument("--ranges", default="0-5,6-27,13-27", help="steps: step ranges to swap (inclusive)")
    ap.add_argument("--top-k", type=int, default=64, help="steps: number of top map components")
    ap.add_argument("--ks", default=None, help="detect: k values (default: minimal_pairs.swap.ks)")
    ap.add_argument("--max-k", type=int, default=None,
                    help="detect: length of selected lists (default: max of --ks; set to an earlier run's max k to make randm lists prefixes of it)")
    ap.add_argument("--spec", action="store_true", help="detect: also swap spec components (both maps) and randms")
    ap.add_argument("--diffnorm", action="store_true",
                    help="detect: also swap the write-difference-magnitude baseline (109 dn_*, mean over other pairs of the same attribute)")
    ap.add_argument("--lambdas", default=None, help="detect: fractions λ added for k = --lambda-k (e.g. 0.25,0.5,0.75)")
    ap.add_argument("--lambda-k", type=int, default=16, help="detect: k of the λ rows")
    ap.add_argument("--exclude-kinds", default=None, help="detect: component kinds excluded from candidates (comma-separated, e.g. mlp)")
    ap.add_argument("--extra-ao", action="append", default=[],
                    help="detect: also swap the top k of an AO map at another step (row name=97 own run dir[:k,k]; repeatable)")
    ap.add_argument("--fixed", action="append", default=[],
                    help="detect: swap a fixed component set in all pairs (row name=component,component,...; repeatable; e.g. common=b00.mlp,b01.mlp)")
    ap.add_argument("--strata", default=None, help="detect: json attribute -> readout difference (reports Δ for two attribute groups)")
    ap.add_argument("--from-steps", default=None,
                    help="detect: steps at which swapping starts (comma-separated; from s to the last step; default 0 = all steps only)")
    ap.add_argument("--allp", action="store_true", help="detect: also add an all-components (all candidates) row per start step")
    ap.add_argument("--attributes", default=None, help="use only pairs of these attributes (comma-separated)")
    ap.add_argument("--map-pairs", default=None,
                    help="detect: JSON of map pairs ({attribute: [pair_id, ...]}); AO and x̂0 maps are built from these only (no evaluated pairs)")
    ap.add_argument("--preserve", action="store_true", help="with --phase all, also measure LPIPS / DreamSim to a and b (preserve.csv)")
    ap.add_argument("--limit", type=int, default=None, help="use only the first pairs (reduced run)")
    ap.add_argument("--phase", choices=["gen", "vlm", "preserve", "summary", "all"], default="all")
    ap.add_argument("--pair-batch", type=int, default=None)
    ap.add_argument("--vlm-model", default=None)
    ap.add_argument("--bootstrap", type=int, default=None, help="number of bootstrap resamples (default: minimal_pairs.bootstrap x 10)")
    ap.add_argument("--resume", default=None, help="run dir of an interrupted run (completed pairs are skipped)")
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--emit-run-dir", default=None, help="file to write the created run dir to")
    ap.add_argument("--device", default="cuda")
    add_path_args(ap)
    args = ap.parse_args()
    apply_path_args(args)

    cfg = load_config(args.config)
    sc = cfg.minimal_pairs.swap
    steps = [int(x) for x in args.steps.split(",")]
    ks = [int(x) for x in args.ks.split(",")] if args.ks else list(sc.ks)
    if args.phase in ("vlm", "preserve", "summary") and not args.resume:
        raise SystemExit(f"--phase {args.phase} requires --resume <110 run dir>")
    starts = parse_starts(args.from_steps, cfg.diffusion.num_inference_steps)
    if (len(starts) > 1 or starts != (0,) or args.allp) and args.design != "detect":
        raise SystemExit("--from-steps / --allp are only for --design detect")
    items, conds, step_modes = [], [], None
    excl = tuple(x for x in (args.exclude_kinds or "").split(",") if x)
    if set(excl) - {"attn.txt", "attn.img", "attn2", "attn_bias", "attn2_bias", "mlp"}:
        raise SystemExit(f"unknown kinds in --exclude-kinds: {excl}")
    if cfg.diffusion.is_flux2:
        # FLUX.2 has no attention biases and no dual attention: those map entries are identically 0 and
        # must not be drawn by the random selections
        from diffusion_ao.minimal_pairs.swap import FLUX2_ABSENT_KINDS

        excl = tuple(dict.fromkeys(excl + FLUX2_ABSENT_KINDS))
    ao_run = args.ao_run or sc.ig_run
    if args.phase in ("gen", "all"):
        if not args.neutral_run or not ao_run:
            raise SystemExit("specify --neutral-run and --ao-run (or swap.ig_run)")
        pairs = neutral_items(args.neutral_run)
        if args.attributes:
            want = {a.strip() for a in args.attributes.split(",") if a.strip()}
            unknown = want - {p["attribute"] for p in pairs}
            if unknown:
                raise SystemExit(f"no pairs for --attributes in {args.neutral_run}: {sorted(unknown)}")
            pairs = [p for p in pairs if p["attribute"] in want]
        pairs = pairs[:args.limit]
        if args.design == "steps":
            items, conds, step_modes = plan_steps(pairs, ao_run, steps, parse_ranges(args.ranges), args.top_k, sc.seed)
        elif args.design == "late":
            if not args.ref_run:
                raise SystemExit("--design late requires --ref-run")
            items, conds, step_modes = plan_late(pairs, ao_run, args.ref_run, ks, args.late_from, sc.seed)
        else:
            if not args.x0_run:
                raise SystemExit("--design detect requires --x0-run")
            lams = [float(x) for x in args.lambdas.split(",")] if args.lambdas else None
            if lams and args.lambda_k not in ks:
                raise SystemExit(f"--lambda-k {args.lambda_k} must be one of --ks {ks}")
            items, conds, step_modes = plan_detect(pairs, ao_run, args.x0_run, ks, sc.seed, spec=args.spec, lams=lams,
                                                   lam_k=args.lambda_k, exclude_kinds=excl, diffnorm=args.diffnorm,
                                                   extra_ao=parse_extra_ao(args.extra_ao, ks), fixed=parse_fixed(args.fixed),
                                                   max_k=args.max_k, starts=starts,
                                                   n_steps=cfg.diffusion.num_inference_steps, allp=args.allp,
                                                   extra_starts=parse_extra_starts(args.extra_ao),
                                                   map_pairs=(json.loads(Path(args.map_pairs).read_text(encoding="utf-8"))
                                                              if args.map_pairs else None))

    suffix = args.run_name or cfg.run_name
    run = ExperimentRun(
        name=f"swap_success_{args.design}_t{args.step}_{suffix}", config=cfg.to_dict(), results_root=cfg.results_root,
        description=(f"success rate of final-image changes under component swaps ({args.design}, map step {args.step}, "
                     f"AO {ao_run}, x̂0 {args.x0_run}, pairs {args.neutral_run})"),
        existing_dir=args.resume)
    if args.emit_run_dir:
        Path(args.emit_run_dir).write_text(f"{run.dir}\n", encoding="utf-8")

    gen = {"new": 0, "timing": [], "seconds": 0.0}
    if args.phase in ("gen", "all"):
        logger.info("pairs %d conditions %s", len(items), [c.name for c in conds])
        gen = run_gen(args, cfg, run, items, conds, step_modes)
    n_vlm = run_vlm(args, cfg, run) if args.phase in ("vlm", "all") else 0
    if args.phase == "preserve" or (args.phase == "all" and args.preserve):
        n_pre = run_preserve(args, cfg, run)
        if n_pre:
            run.add_note("distance to a / b", f"{n_pre} pairs this run ({PRESERVE})")
    write_summary(args, cfg, run, steps, ks)
    run.add_note("swap", "the image-side writes of the selected components are replaced by the writes of the same component "
                 "at the same step of the partner p_b generated in the same batch (same seed, from step 0; "
                 f"both CFG branches: {sc.cfg_both})")
    run.add_note("generation", f"{gen['new']} pairs this run, {gen['seconds']:.0f} s")
    if args.map_pairs:
        mp = json.loads(Path(args.map_pairs).read_text(encoding="utf-8"))
        run.add_note("map pairs", f"`{args.map_pairs}` (" + ", ".join(f"{a} {len(v)} pairs" for a, v in mp.items())
                     + "; AO and x̂0 maps are means over the same pairs, evaluated pairs excluded)")
    if n_vlm:
        run.add_note("VLM scoring", f"{n_vlm} pairs this run (vlm/)")
    if gen["timing"]:
        keys = list(dict.fromkeys(k for r in gen["timing"] for k in r))
        run.add_result_table("time per batch (s, this run)",
                             [{"item": k, "mean per batch": round(float(np.mean([r.get(k, 0) for r in gen["timing"]])), 2),
                               "batches": len(gen["timing"])} for k in keys])
    run.finalize(settings={"design": args.design, "step": args.step, "steps": steps, "ranges": args.ranges,
                           "top_k": args.top_k, "ks": ks, "neutral_run": args.neutral_run, "ao_run": ao_run,
                           "x0_run": args.x0_run, "ref_run": args.ref_run, "late_from": args.late_from,
                           "phase": args.phase, "limit": args.limit, "spec": args.spec, "lambdas": args.lambdas,
                           "lambda_k": args.lambda_k, "strata": args.strata, "exclude_kinds": list(excl),
                           "diffnorm": args.diffnorm, "extra_ao": args.extra_ao, "fixed": args.fixed,
                           "max_k": args.max_k, "from_steps": list(starts), "allp": args.allp,
                           "attributes": args.attributes, "preserve": args.preserve, "map_pairs": args.map_pairs})
    logger.info("done -> %s", run.dir / "summary.md")


if __name__ == "__main__":
    main()
