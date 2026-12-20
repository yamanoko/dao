#!/usr/bin/env python
"""[API / CPU] 124: select evaluation pairs for swaps, keeping pairs whose difference is clearly visible in the images,
with the same number per attribute.

Reads 108 runs (images a, b and local-VLM log-likelihoods l) and keeps pairs that satisfy
  1. local VLM: s(a) < 0 < s(b) and s(b) - s(a) >= --min-gap (same as 108's select; s = l(v_b | I) - l(v_a | I))
  2. API VLM: asked about a and b one image at a time with the attribute question (same `swap_question` and options as
     the local VLM and 123), answers v_a for a and v_b for b, and neither is broken (same `validity_request` as 123)
  3. not in --exclude (the map pairs)
taking --n-per-attr pairs per attribute in rank order. Stops if any attribute falls short.
Output has the same layout as 108 (selected_pairs.json and per_pair/<pair_id>.json), so it can be passed to 110's
--neutral-run directly.
--by-direction: select --n-per-attr pairs per (attribute, v_a -> v_b) instead of per attribute.

Example:
    python scripts/124_eval_pairs.py --config configs/attribution_v1.yaml --neutral-runs <108>,<108> \
        --attributes render_style,saturation --exclude map_pairs.json --n-per-attr 16
"""
from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from diffusion_ao.block_roles.io import load_meta
from diffusion_ao.config import load_config
from diffusion_ao.paths import add_path_args, apply_path_args
from diffusion_ao.reporting import ExperimentRun

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

SELECTED = "selected_pairs.json"


def local_scores(neutral_run: Path) -> dict[str, tuple[float, float]]:
    """108's vlm/<pair_id>.json -> {pair_id: (s(a), s(b))}."""
    out = {}
    for f in sorted((neutral_run / "vlm").glob("*.json")):
        j = json.loads(f.read_text(encoding="utf-8"))
        sc, va, vb = j["scores"], j["value_a"], j["value_b"]
        out[j["pair_id"]] = (sc["a"][vb] - sc["a"][va], sc["b"][vb] - sc["b"][va])
    return out


def candidates(runs: list[Path], attrs: list[str], exclude: set[str], min_gap: float) -> list[dict]:
    """Pairs with their local-VLM condition and map membership (rank order; a pair in several runs comes from the first)."""
    seen, out = set(), []
    for run in runs:
        metas = load_meta(run, "per_pair", "pair_id")
        scores = local_scores(run)
        for pid, m in metas.items():
            if pid in seen or m["attribute"] not in attrs or pid not in scores:
                continue
            seen.add(pid)
            sa, sb = scores[pid]
            out.append({"pair_id": pid, "attribute": m["attribute"], "rank": m["rank"], "run": str(run), "meta": m,
                        "s_a": sa, "s_b": sb, "gap": sb - sa, "in_map": pid in exclude,
                        "local_ok": sa < 0 < sb and sb - sa >= min_gap})
    return sorted(out, key=lambda c: (attrs.index(c["attribute"]), c["rank"]))


def api_check(args, cfg, cands: list[dict]) -> None:
    """Ask the API VLM about a and b one at a time (same question as 123). Adds api_a, api_b, verdict_a, verdict_b, api_ok to c."""
    from diffusion_ao.minimal_pairs.swap import swap_question
    from diffusion_ao.minimal_pairs.vlm_validity import parse_validity, validity_request
    from diffusion_ao.steering.attr.component_steps import judge_values
    from diffusion_ao.t3.label import make_label_vlm

    todo = [c for c in cands if c["local_ok"] and not c["in_map"]]
    reqs, keys = [], []
    for c in todo:
        m = c["meta"]
        tgt = {"question": swap_question(m["attribute"], m["value_a"], m["value_b"]),
               "values": judge_values(m["attribute"], m["value_a"], m["value_b"])}
        c["values"] = tgt["values"]
        for n in ("a", "b"):
            reqs.append(validity_request(Path(c["run"]) / m["images"][n], None, tgt))
            keys.append((c, n))
    if not reqs:
        return
    vlm = make_label_vlm(cfg, "api", args.keys, provider=args.provider, use_batch=False)
    resps = vlm.generate_many(reqs, max_concurrency=cfg.api.max_concurrency, desc="124 eval pairs")
    for (c, n), resp in zip(keys, resps):
        lab = parse_validity(resp, c["values"])
        c[f"api_{n}"] = (lab or {}).get("target")
        c[f"verdict_{n}"] = (lab or {}).get("verdict")
    for c in todo:
        m = c["meta"]
        c["api_ok"] = (c.get("api_a") == str(m["value_a"]).lower() and c.get("api_b") == str(m["value_b"]).lower()
                       and c.get("verdict_a") not in (None, "broken") and c.get("verdict_b") not in (None, "broken"))
    return vlm


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--neutral-runs", required=True, help="108 run dirs (comma-separated; duplicate pairs use the first run)")
    ap.add_argument("--attributes", required=True, help="comma-separated")
    ap.add_argument("--exclude", default=None, help="JSON of pairs to exclude (map pairs): {attribute: [pair_id, ...]} or [pair_id, ...]")
    ap.add_argument("--n-per-attr", type=int, default=16)
    ap.add_argument("--by-direction", action="store_true", help="select --n-per-attr pairs per (attribute, v_a -> v_b)")
    ap.add_argument("--min-gap", type=float, default=None, help="lower bound on s(b) - s(a) (default: minimal_pairs.swap.vlm_min_gap)")
    ap.add_argument("--keys", default="configs/api_keys.json")
    ap.add_argument("--provider", default=None)
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--emit-run-dir", default=None, help="file to write the created run dir to")
    add_path_args(ap)
    args = ap.parse_args()
    apply_path_args(args)

    cfg = load_config(args.config)
    attrs = [a.strip() for a in args.attributes.split(",") if a.strip()]
    runs = [Path(r) for r in args.neutral_runs.split(",") if r]
    min_gap = args.min_gap if args.min_gap is not None else cfg.minimal_pairs.swap.vlm_min_gap
    exclude: set[str] = set()
    if args.exclude:
        ex = json.loads(Path(args.exclude).read_text(encoding="utf-8"))
        exclude = set(ex) if isinstance(ex, list) else {p for v in ex.values() for p in v}
    cands = candidates(runs, attrs, exclude, min_gap)
    missing = [a for a in attrs if not any(c["attribute"] == a for c in cands)]
    if missing:
        raise SystemExit(f"attributes with no pairs in the 108 runs: {missing}")

    run = ExperimentRun(name=f"eval_pairs_{args.run_name or cfg.run_name}", config=cfg.to_dict(), results_root=cfg.results_root,
                        description=f"evaluation pairs for swaps ({args.n_per_attr} pairs per attribute with a clearly visible difference)")
    if args.emit_run_dir:
        Path(args.emit_run_dir).write_text(f"{run.dir}\n", encoding="utf-8")
    vlm = api_check(args, cfg, cands)
    group = (lambda c: (c["attribute"], c["meta"]["value_a"], c["meta"]["value_b"])) if args.by_direction \
        else (lambda c: c["attribute"])
    groups = list(dict.fromkeys(group(c) for c in cands))
    chosen: list[dict] = []
    for g in groups:
        ok = [c for c in cands if group(c) == g and c.get("api_ok")]
        chosen += ok[:args.n_per_attr]
    short = {" -> ".join(g) if isinstance(g, tuple) else g: sum(group(c) == g for c in chosen) for g in groups}
    (run.dir / "per_pair").mkdir(exist_ok=True)
    for c in chosen:
        c["selected"] = True
        shutil.copyfile(Path(c["run"]) / "per_pair" / f"{c['pair_id']}.json", run.dir / "per_pair" / f"{c['pair_id']}.json")
    (run.dir / SELECTED).write_text(json.dumps({"pair_ids": [c["pair_id"] for c in chosen], "n_per_attr": args.n_per_attr,
                                                "min_gap": min_gap, "api_check": True, "neutral_runs": [str(r) for r in runs]},
                                               ensure_ascii=False, indent=1), encoding="utf-8")
    cols = ["pair_id", "attribute", "rank", "run", "s_a", "s_b", "gap", "in_map", "local_ok", "api_a", "api_b",
            "verdict_a", "verdict_b", "api_ok", "selected"]
    run.write_metrics([{k: c.get(k) for k in cols} for c in cands], "candidates.csv")
    run.add_note("108 runs", ", ".join(f"`{r}`" for r in runs))
    run.add_note("local VLM condition", f"s(a) < 0 < s(b) and s(b) - s(a) >= {min_gap} (s = l(v_b | I) - l(v_a | I), scored by 108)")
    run.add_note("API VLM condition", "a and b asked one at a time with the same question and options as 123; "
                 "answers v_a for a and v_b for b, neither broken")
    run.add_note("map pairs", f"excluded {len(exclude)} pairs (`{args.exclude}`)" if args.exclude else "none excluded")
    if vlm is not None:
        run.add_note("API VLM usage", f"{vlm.model} {vlm.usage_summary()}")
    rows = []
    for g in groups:
        cs = [c for c in cands if group(c) == g]
        sel = [c for c in cs if c.get("selected")]
        rows.append({"attribute": " -> ".join(g) if isinstance(g, tuple) else g, "candidates": len(cs),
                     "map pairs": sum(c["in_map"] for c in cs),
                     "local VLM ok": sum(c["local_ok"] and not c["in_map"] for c in cs),
                     "API VLM ok": sum(bool(c.get("api_ok")) for c in cs), "selected": len(sel),
                     "median s(b) - s(a) of selected": round(float(sorted(c["gap"] for c in sel)[len(sel) // 2]), 3) if sel else None})
    run.add_result_table("pairs per attribute", rows)
    run.finalize(settings={"neutral_runs": [str(r) for r in runs], "attributes": attrs, "n_per_attr": args.n_per_attr,
                           "min_gap": min_gap, "exclude": args.exclude, "selected": len(chosen), "by_direction": args.by_direction})
    lack = {a: n for a, n in short.items() if n < args.n_per_attr}
    if lack:
        raise SystemExit(f"attributes with too few qualifying pairs: {lack} ({run.dir})")
    logger.info("done -> %s (%d pairs)", run.dir / "summary.md", len(chosen))


if __name__ == "__main__":
    main()
