#!/usr/bin/env python
"""[CPU / API] 98: aggregate AtP-IG on minimal pairs.

From the 97 trained run (required), the 97 untrained run (optional) and a comparison run (optional, e.g. contrast
latent own), build tables and figures: pair table, readout, maps (AtP-IG / activation patching), breakdowns, heads,
B group separation, approximating A by B, and checks. The LLM judge of the readout (whether a_c / a_b indicates value
X or Y) uses the API and is saved to judge.jsonl in the run dir (cached). Pixel statistics of the final images go to
image_stats.csv. The summary only embeds numbers, without interpretation.

Example:
    python scripts/98_pair_summary.py --config configs/attribution_v1.yaml --ig-run <97 trained> \\
        --untrained-run <97 untrained> --compare-run <97 own>
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from diffusion_ao.config import load_config
from diffusion_ao.minimal_pairs.aggregate import PairSummary, compute_image_stats, judge_pairs
from diffusion_ao.minimal_pairs.build import load_pairs, pairs_dir, read_jsonl
from diffusion_ao.paths import add_path_args, apply_path_args
from diffusion_ao.reporting import ExperimentRun

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def _latest(results_root: str, name: str) -> str | None:
    p = Path(results_root) / name
    return p.read_text(encoding="utf-8").strip() if p.exists() else None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--ig-run", default=None, help="97 trained run dir (default: latest_pair_atp_trained_run.txt)")
    ap.add_argument("--untrained-run", default=None, help="97 untrained run dir (optional)")
    ap.add_argument("--compare-run", default=None, help="97 run dir to compare with (e.g. contrast latent own; optional)")
    ap.add_argument("--no-judge", action="store_true", help="skip the LLM judge (no API calls)")
    ap.add_argument("--provider", default=None, help="LLM provider (default: minimal_pairs.provider -> api.provider)")
    ap.add_argument("--keys", default="configs/api_keys.json")
    ap.add_argument("--run-name", default=None)
    add_path_args(ap)
    args = ap.parse_args()
    apply_path_args(args)

    cfg = load_config(args.config)
    mpc = cfg.minimal_pairs
    ig_run = args.ig_run or _latest(cfg.results_root, "latest_pair_atp_trained_run.txt")
    if not ig_run:
        raise SystemExit("specify --ig-run (a 97 trained run dir)")
    suffix = args.run_name or cfg.run_name
    run = ExperimentRun(
        name=f"pair_summary_{suffix}", config=cfg.to_dict(), results_root=cfg.results_root,
        description=("Aggregation of component-level AtP-IG on minimal pairs (maps, breakdowns, heads, B group "
                     "separation, approximating A by B, checks)"))
    out = pairs_dir(cfg)
    s0 = PairSummary(cfg, ig_run)
    judge = []
    if not args.no_judge:
        from diffusion_ao.api.clients import create_client

        provider = args.provider or mpc.provider or cfg.api.provider
        client = create_client(provider, cfg.api.model_for(provider), keys_path=args.keys, cache_dir=cfg.api_cache_dir,
                               reasoning_effort=cfg.api.reasoning_effort,
                               thinking_budget=cfg.api.gemini_thinking_budget, use_batch=False)
        judge = judge_pairs(client, list(s0.meta.values()), cfg.api.max_concurrency)
        with open(run.dir / "judge.jsonl", "w", encoding="utf-8") as f:
            for r in judge:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        run.add_note("LLM judge", f"{provider} / {cfg.api.model_for(provider)} ({len(judge)} pairs, [judge.jsonl](judge.jsonl))")
    stats = compute_image_stats(s0.meta)
    if not stats.empty:
        stats.to_csv(run.dir / "image_stats.csv")
        run.add_note("pixel statistics of final images", "[image_stats.csv](image_stats.csv)")
    s = PairSummary(cfg, ig_run, untrained_run=args.untrained_run, compare_run=args.compare_run,
                    pairs=load_pairs(out / "pairs.jsonl"), rejected=read_jsonl(out / "rejected.jsonl"),
                    judge=judge, image_stats=None if stats.empty else stats)

    contrast = next(iter(s.meta.values())).get("contrast")
    run.add_note("97 trained", f"`{ig_run}` ({len(s.meta)} pairs, contrast latent {contrast})")
    if args.untrained_run:
        run.add_note("97 untrained", f"`{args.untrained_run}`")
    if args.compare_run:
        run.add_note("comparison run", f"`{args.compare_run}`")
    run.add_note("pairs", f"`{out / 'pairs.jsonl'}`")
    run.add_note("sign convention", "all values are \"original - contrast\" (positive = makes the original answer a_c "
                 "more likely than the contrast answer a_b). Map values are per-pair ratios divided by ΔM, using only "
                 f"aggregated pairs (different answers, ΔM >= {mpc.min_delta_m})")
    run.add_note("map types", "AtP-IG (component level; interpolate the text condition, and the latent for own, from "
                 "contrast to original; gradient averaged over the component output positions x output difference), "
                 "activation patching, denoising (one original block write patched into the contrast state), "
                 "activation patching, noising (one block write of the original state replaced by the contrast's)")

    run.add_result_table("Pair table (per attribute)", s.pair_table())
    run.add_result_table("Readout: answer-change rate, ΔM, LLM judge (fraction naming the value)", s.readout())
    run.add_result_table(f"Maps: depth centroid and top blocks of AtP-IG/ΔM (readout block {mpc.readout}, emb excluded)", s.maps())
    run.add_result_table("Input-path breakdown (share of ΔM from the latent x, text enc and pooled differences = "
                         "input-side IG / ΔM; the emb AtP-IG equals the latent x term)", s.input_paths())
    run.add_result_table("Breakdown (AtP-IG/ΔM, sum over blocks)", s.breakdown())
    conc, tops = s.heads()
    run.add_result_table("Head concentration", conc)
    run.add_result_table("Heads with the largest mean AtP-IG/ΔM (top 5)", tops)
    sim_rows, sim = s.similarity()
    run.add_result_table("B group separation (within- minus between-group similarity, permutation test)", sim_rows)
    fit, weights, resid = s.approximate_a_by_b()
    run.add_result_table("Approximating A by B (component-level maps, non-negative weights fit on half of the pairs, "
                         "explained fraction measured on the other half. B rows: baseline approximated by the remaining B. "
                         "Noise ceiling: cos between half maps. Common shape only: approximation by the single mean B map. "
                         "Specific part: map minus the all-attribute mean)", fit)
    run.add_result_table("Weights approximating A by B (all pairs)", weights)
    run.add_result_table("Largest residual components (top 10 per A attribute)", resid)
    run.add_result_table("Check: integration error", s.integration())
    run.add_result_table("Check: reliability (split half)", s.reliability())
    run.add_result_table("Check: specificity (d_q / d of the changed attribute, mean over pairs)", s.specificity())
    run.add_result_table("Check: agreement with activation patching", s.patch_agreement())
    un = s.untrained()
    if un:
        run.add_result_table("Check: untrained AO (same pairs, same answers)", un)
    run.add_result_table("Check: did the images actually change (B)", s.image_change())
    cmp_rows = s.compare()
    if cmp_rows:
        run.add_result_table("Comparison with the comparison run (same pairs)", cmp_rows)

    for name, caption, fig in s.figures:
        run.save_plot(fig, name, caption)
    s.df.to_csv(run.dir / "rows_pairs.csv.gz", index=False, compression="gzip")
    run.add_note("per-pair values", "[rows_pairs.csv.gz](rows_pairs.csv.gz) (all 97 pairs concatenated, long format)")
    run.finalize(settings={"readout": mpc.readout, "min_delta_m": mpc.min_delta_m, "bootstrap": mpc.bootstrap,
                           "split_half_repeats": mpc.split_half_repeats, "permutations": mpc.permutations,
                           "pairs": len(s.meta), "included": len(s.inc), "contrast_latent": contrast})
    logger.info("done -> %s", run.dir / "summary.md")



if __name__ == "__main__":
    main()
