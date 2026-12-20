#!/usr/bin/env python
"""[GPU] LoRA training of the Diffusion Activation Oracle.

The activation selector specifies which features to train on (layers x timesteps x streams).
Both a single setting and a mixture of settings are supported.

Examples:
    # train with the selector from the config
    python scripts/50_train_oracle.py --config configs/reading.yaml
    # single setting (block 14, step 6, image stream)
    python scripts/50_train_oracle.py --config configs/reading.yaml \
        --layers 14 --timesteps 6 --stream-mode img --run-name train_l14_t6
    # mixed setting (img + txt concatenated into one example)
    python scripts/50_train_oracle.py --config configs/reading.yaml \
        --layers 8,14,20 --timesteps 1,6,13,21 --stream-mode both
    # swap the activation input module (width resolved from the config's param_budget)
    python scripts/50_train_oracle.py --config configs/reading.yaml --adapter-type attn
    # quick smoke test
    python scripts/50_train_oracle.py --config configs/reading.yaml --max-steps 20 --limit 200
    # skip the held-out validation loss / limit its size
    python scripts/50_train_oracle.py --config configs/reading.yaml --no-val
    python scripts/50_train_oracle.py --config configs/reading.yaml --val-examples 64

During training, the teacher-forced loss on held-out data (dataset/validation_t{1,2}) is measured
every training.val_every_steps (and at the final step) and stored in the run dir's
val_metrics.csv / loss curve / summary.md.
    # also log to Weights & Biases (overrides config training.wandb)
    python scripts/50_train_oracle.py --config configs/reading.yaml \
        --wandb --wandb-project diffusion-ao --wandb-group adapter_ablation --wandb-tags a,b
    python scripts/50_train_oracle.py --config configs/reading.yaml --no-wandb
Multi-GPU:
    accelerate launch --num_processes 4 scripts/50_train_oracle.py --config ...
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from diffusion_ao.api.clients import configure_hf

configure_hf()  # HF_TOKEN / HF_HOME must be set before importing huggingface_hub

from diffusion_ao.config import load_config
from diffusion_ao.dataset.cache_io import read_jsonl
from diffusion_ao.dataset.torch_dataset import ActivationSelector
from diffusion_ao.model.adapter import ADAPTERS
from diffusion_ao.paths import add_path_args, apply_path_args
from diffusion_ao.train.trainer import load_validation_records, train_oracle

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def _int_list(s: str) -> list[int]:
    return [int(x) for x in s.split(",") if x.strip() != ""]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--layers", type=_int_list, default=None,
                    help="DiT blocks to use (comma-separated; default: config selector)")
    ap.add_argument("--timesteps", type=_int_list, default=None,
                    help="step indices to use (comma-separated)")
    ap.add_argument("--stream-mode", default=None, choices=["img", "txt", "both"],
                    help="tokens to use: img=image / txt=text / both=concatenated into one example")
    ap.add_argument("--mix-strategy", default=None, choices=["uniform", "proportional"])
    ap.add_argument("--system-prompt", action=argparse.BooleanOptionalAction, default=None,
                    help="add/omit the system prompt describing the activations"
                         " (default: config training.prompt_style.system_prompt)")
    ap.add_argument("--activation-header", action=argparse.BooleanOptionalAction, default=None,
                    help="add/omit the 'Block: N, Timestep: T, Stream: S' condition header"
                         " (default: config training.prompt_style.activation_header)")
    ap.add_argument("--adapter-type", default=None, choices=sorted(ADAPTERS),
                    help="module mapping activations to the decoder dimension"
                         " (default: config training.adapter.type)")
    ap.add_argument("--adapter-hidden", type=int, default=None,
                    help="adapter hidden width h. If given, param_budget is matched via the LoRA rank r"
                         " (default: config; if unset, h is resolved from the budget)")
    ap.add_argument("--max-steps", type=int, default=None, help="override the number of training steps (for debugging)")
    ap.add_argument("--limit", type=int, default=None, help="limit on training records (for debugging)")
    ap.add_argument("--val-examples", type=int, default=None,
                    help="max held-out QA for the validation loss (default: config training.val_examples)")
    ap.add_argument("--no-val", action="store_true",
                    help="do not measure the held-out validation loss")
    ap.add_argument("--run-name", default=None,
                    help="run dir name (default: config training.run_name, else generated"
                         " from the selector)")
    ap.add_argument("--desc", default="", help="experiment description for summary.md")
    ap.add_argument("--wandb", action=argparse.BooleanOptionalAction, default=None,
                    help="log training to Weights & Biases or not"
                         " (default: config training.wandb.enabled)")
    ap.add_argument("--wandb-project", default=None, help="wandb project (default: config)")
    ap.add_argument("--wandb-entity", default=None, help="wandb entity (team; default: config)")
    ap.add_argument("--wandb-group", default=None,
                    help="wandb run group (default: config training.wandb.group, else"
                         " cfg.run_name)")
    ap.add_argument("--wandb-tags", default=None, help="wandb tags (comma-separated, appended to the config)")
    ap.add_argument("--wandb-mode", default=None, choices=["online", "offline", "disabled"],
                    help="wandb mode (default: config)")
    ap.add_argument("--emit-run-dir", default=None,
                    help="write the created run dir path to this file (for chaining training ->"
                         " evaluation). Also written at the start of training (resume source on a crash)")
    ap.add_argument("--resume", default=None,
                    help="previous training run dir; continue from the latest of checkpoints/resume_{a,b} in the"
                         " same run dir (only with training.epochs; saved every training.resume_every_steps)")
    add_path_args(ap)
    args = ap.parse_args()
    apply_path_args(args)

    cfg = load_config(args.config)
    # prompt style overrides (written into cfg so they appear in the run dir's config snapshot)
    ps = cfg.training.prompt_style
    if args.system_prompt is not None:
        ps.system_prompt = args.system_prompt
    if args.activation_header is not None:
        ps.activation_header = args.activation_header
    # adapter (activation input module) overrides, written into cfg for the config snapshot
    ad = cfg.training.adapter
    if args.adapter_type is not None:
        ad.type = args.adapter_type
        # on type change, let the new type's budget resolve the width (do not inherit the old one)
        if args.adapter_hidden is None:
            ad.hidden = None
    if args.adapter_hidden is not None:
        ad.hidden = args.adapter_hidden
    # wandb (overrides config training.wandb; kept in the config snapshot)
    wb = cfg.training.wandb
    if args.wandb is not None:
        wb.enabled = args.wandb
    if args.wandb_project:
        wb.project = args.wandb_project
    if args.wandb_entity:
        wb.entity = args.wandb_entity
    if args.wandb_group:
        wb.group = args.wandb_group
    if args.wandb_tags:
        wb.tags = list(wb.tags) + [t.strip() for t in args.wandb_tags.split(",") if t.strip()]
    if args.wandb_mode:
        wb.mode = args.wandb_mode
    sel_cfg = cfg.training.selector
    selector = ActivationSelector(
        layers=args.layers or sel_cfg.layers,
        step_indices=args.timesteps or sel_cfg.step_indices,
        stream_mode=args.stream_mode or sel_cfg.stream_mode,
        mix_strategy=args.mix_strategy or sel_cfg.mix_strategy,
    )

    # preconditions for grid adapters (conv): fail before training rather than wasting hours on a
    # misconfiguration (the adapter also checks in forward; this is the first line of defense)
    if ADAPTERS[ad.type].grid_input:
        if selector.stream_mode != "img":
            raise SystemExit(
                f"adapter type={ad.type} requires the full img-stream grid"
                f" (stream_mode={selector.stream_mode} is not supported)"
            )
        if cfg.training.token_sampling.enabled:
            raise SystemExit(
                f"adapter type={ad.type} needs all tokens"
                " (set training.token_sampling.enabled: false; the cache must also be stored"
                " in full with capture.store_tokens: null)"
            )
        if cfg.training.adapter.param_budget.is_active():
            raise SystemExit(
                f"adapter type={ad.type} does not support param_budget matching"
                " (set adapter.param_budget: null)"
            )

    # dataset text lives under derived_root, activations under data_root (trainer uses cfg.data_root)
    records = read_jsonl(Path(cfg.derived_root) / "dataset" / "train.jsonl")
    if args.limit:
        records = records[: args.limit]

    # held-out QA for the validation loss (not trained on; same validation set as 60's evaluation)
    if args.no_val:
        cfg.training.val_every_steps = 0  # also recorded in the config snapshot
    val_records: list[dict] = []
    if cfg.training.val_every_steps > 0:
        val_records = load_validation_records(
            cfg.derived_root,
            limit=args.val_examples or cfg.training.val_examples,
            seed=cfg.training.seed,
        )
        if not val_records:
            logger.warning(
                "no held-out validation data found; validation loss will not be recorded"
                " (%s/dataset/validation_t1.jsonl / validation_t2.jsonl)", cfg.derived_root
            )

    # make prompt-style ablations distinguishable by run name
    # (default = AO-style: no system prompt, with header -> no suffix)
    ps_parts = (["sys"] if ps.system_prompt else []) + ([] if ps.activation_header else ["bare"])
    ps_suffix = ("_" + "_".join(ps_parts)) if ps_parts else ""
    # include the adapter type in the name unless it is the default (linear), to avoid collisions
    ad_suffix = "" if ad.type == "linear" else f"_{ad.type}"
    # run name priority: CLI (--run-name) > config (training.run_name) > generated from selector
    run_name = cfg.training.run_name_for(
        args.run_name,
        f"train_{cfg.run_name}"
        f"_l{'-'.join(map(str, selector.layers))}"
        f"_t{'-'.join(map(str, selector.step_indices))}"
        f"_{selector.stream_mode}{ps_suffix}{ad_suffix}",
    )
    desc = args.desc or (
        f"Oracle LoRA training: layers={selector.layers} steps={selector.step_indices} "
        f"stream_mode={selector.stream_mode} mix={selector.mix_strategy} "
        f"token_k_range={cfg.training.token_sampling.k_range()} "
        f"prompt_style(system={ps.system_prompt}, header={ps.activation_header}) "
        # width is resolved from the budget, so only write it when given explicitly (the resolved
        # value appears in the summary's adapter section)
        f"adapter={ad.type}" + (f"(hidden={ad.hidden})" if ad.hidden else "")
    )
    run_dir = train_oracle(
        cfg, records, selector,
        run_name=run_name, description=desc, max_steps=args.max_steps,
        val_records=val_records, resume=args.resume, emit_run_dir=args.emit_run_dir,
    )
    if run_dir:
        logger.info("Result: %s", run_dir)
        if args.emit_run_dir:
            # hand off the checkpoint location to the next stage (evaluation); main process only
            Path(args.emit_run_dir).write_text(f"{run_dir}\n", encoding="utf-8")


if __name__ == "__main__":
    main()
