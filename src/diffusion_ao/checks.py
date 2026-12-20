"""Offline input checks run before GPU stages.

GPU stages (20/50/60) need the inputs produced by the earlier API stages (prompts, QA,
dataset) and the HF cache. Allocating a GPU without noticing a missing input wastes GPU time.
Run this at the start of each job; if something is missing it prints what to do and exits
non-zero.

An unmounted storage volume (i.e. an empty data_root) is a typical failure cause and is
detected as well.

Usage:
    python -m diffusion_ao.checks --config configs/reading.yaml --stage cache
    python -m diffusion_ao.checks --config configs/reading.yaml --stage train
    python -m diffusion_ao.checks --config configs/reading.yaml --stage eval --checkpoint <dir>
    python -m diffusion_ao.checks --config configs/reading.yaml --stage baseline --eval-run <dir>
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from .config import REAL_IMAGE_SINGLE_KINDS, Config, load_config
from .paths import add_path_args, apply_path_args
from .qa.templates import load_templates, load_templates_v3


def _hf_cached(model_id: str, hf_home: str | Path) -> bool:
    """Whether the HF cache holds a snapshot of the model (checked without network access)."""
    snap = Path(hf_home) / "hub" / ("models--" + model_id.replace("/", "--")) / "snapshots"
    return snap.is_dir() and any(snap.iterdir())


def _jsonl_rows(path: Path, limit: int | None = None) -> list[dict] | None:
    """Return the first limit rows of a jsonl; None if missing or empty."""
    if not path.exists():
        return None
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
            if limit is not None and len(rows) >= limit:
                break
    return rows or None


def dataset_root_warnings(cfg: Config) -> list[str]:
    """Whether the derived dataset was built from a different data_root than the current one.

    Only a warning (not fatal: merely moving the mount point keeps the same data).
    act_file in the dataset is relative to data_root, so if the data really differ, the
    train/eval checks fail separately on missing activations.
    """
    derived_root, data_root = Path(cfg.derived_root), Path(cfg.data_root)
    if derived_root == data_root:
        return []
    stats_path = derived_root / "dataset" / "stats.json"
    if not stats_path.exists():
        return []
    try:
        with open(stats_path, encoding="utf-8") as f:
            built_with = json.load(f).get("data_root")
    except (OSError, json.JSONDecodeError):
        return []
    if built_with and Path(built_with) != data_root:
        return [f"the dataset in {stats_path} was built with data_root={built_with}"
                f" (current: {data_root}); check that the activations correspond"]
    return []


def train_eval_warnings(cfg: Config) -> list[str]:
    """Missing train-split evaluation subsets (train_eval_t{1,2}.jsonl) mean a dataset built in a
    legacy format. Evaluation still works on heldout alone, so this is only a warning."""
    dataset_dir = Path(cfg.derived_root) / "dataset"
    if not (dataset_dir / "validation_t1.jsonl").exists():
        return []  # a missing dataset is reported by check_stage
    if any((dataset_dir / f"train_eval_{t}.jsonl").exists() for t in ("t1", "t2")):
        return []
    return [f"{dataset_dir}/train_eval_t1.jsonl / train_eval_t2.jsonl are missing, so accuracy "
            "on training data is not evaluated (heldout only). "
            "To measure it, rerun `python scripts/40_build_dataset.py`"]


def validation_loss_warnings(cfg: Config) -> list[str]:
    """Missing held-out data for the validation loss during training (50) means only training loss is logged.

    Training still works, so this is only a warning (silent when `training.val_every_steps: 0`
    disables the measurement).
    """
    if cfg.training.val_every_steps <= 0:
        return []
    dataset_dir = Path(cfg.derived_root) / "dataset"
    candidates = ["validation_t1.jsonl", "validation_t2.jsonl", "heldout.jsonl"]
    if any(_jsonl_rows(dataset_dir / name, limit=1) is not None for name in candidates):
        return []
    return [f"{dataset_dir}/validation_t1.jsonl / validation_t2.jsonl are missing or empty, so the "
            "held-out validation loss is not logged during training. "
            "To measure it, run `python scripts/40_build_dataset.py`"]


def adapter_budget_problems(cfg: Config, d_act: int = 1536) -> list[str]:
    """Check that the adapter configuration and parameter budget resolve, without loading the decoder.

    Settings that cannot meet the budget (e.g. residual above the tolerance) would fail in `build`
    after allocating a GPU, so they are caught here. The decoder structure is counted on the meta
    device, so no weights are loaded. Skipped if the model config is not in the HF cache (that is
    reported separately).
    """
    from .model.budget import DEFAULT_TOL, check_residual, decoder_capacity, resolve_for_type

    tcfg = cfg.training
    adapter_cfg = tcfg.adapter.as_dict()
    budget = adapter_cfg.pop("param_budget")
    try:
        per_r, d_model = decoder_capacity(tcfg.decoder_model_id)
    except Exception:  # noqa: BLE001 - a missing model config is an HF cache problem
        return []
    try:
        report = resolve_for_type(adapter_cfg["type"], adapter_cfg, budget, d_act, d_model,
                                  per_r, tcfg.lora.r, tcfg.lora.alpha)
        check_residual(report, budget.get("tol") or DEFAULT_TOL)
    except ValueError as e:
        return [f"cannot resolve the training.adapter settings: {e}"]
    return []


def check_stage(cfg: Config, stage: str, checkpoint: str | None = None,
                eval_run: str | None = None, x0_vlm: str | None = None,
                vlm_model: str | None = None, bucket: bool = False, ft: bool = False,
                steer_run: str | None = None, gen_run: str | None = None,
                source: str | None = None) -> list[str]:
    """Return messages for missing offline inputs required by stage (empty = pass).

    stage=baseline (61) checks the evaluation run dirs in `eval_run` (comma-separated allowed),
    resolution of the matched local VLM, and the HF cache (`x0_vlm` / `vlm_model` are the same
    overrides as 61's CLI). `ft` checks the few-shot finetuning namespace and settings.
    """
    data_root = Path(cfg.data_root)          # prompts.jsonl / activations
    derived_root = Path(cfg.derived_root)    # qa / dataset (same as data_root if paths.derived is unset)
    problems: list[str] = []

    # for the real-image path, data_root is per source (real_image.sources[].data) and created by the
    # import step, so paths.data (the default for 40) legitimately may not exist yet; leave it to
    # real_image_stage_problems
    if stage not in REAL_STAGES and not data_root.is_dir():
        problems.append(
            f"data_root does not exist: {data_root} (storage not mounted, or wrong "
            "paths.root / --root)"
        )
    if derived_root != data_root and not derived_root.is_dir():
        problems.append(
            f"derived_root does not exist: {derived_root} (wrong paths.derived / "
            "--derived-root?)"
        )

    if stage in ("train", "eval"):
        # template-QA question texts come from the paraphrase asset; a broken asset would fail
        # mid-training/evaluation (after allocating a GPU), so check it here
        try:
            load_templates()
            if cfg.qa.template_version == 3:
                load_templates_v3()
        except (OSError, ValueError) as e:
            problems.append(f"cannot read the paraphrase templates: {e}")

    if stage == "cache":
        if _jsonl_rows(data_root / "prompts.jsonl", limit=1) is None:
            problems.append(
                f"{data_root}/prompts.jsonl is missing or empty. "
                "Run `python scripts/10_generate_prompts.py --config <cfg>`"
            )
        if not _hf_cached(cfg.diffusion.model_id, cfg.hf_home):
            problems.append(
                f"{cfg.diffusion.model_id} is not in the HF cache ({cfg.hf_home}). "
                "Download it beforehand (e.g. `huggingface-cli download`)"
            )

    elif stage == "train":
        rows = _jsonl_rows(derived_root / "dataset" / "train.jsonl", limit=8)
        if rows is None:
            problems.append(
                f"{derived_root}/dataset/train.jsonl is missing or empty. "
                "Run `scripts/30_generate_qa.py` -> `scripts/40_build_dataset.py`"
            )
        else:
            missing = [r["act_file"] for r in rows
                       if not (data_root / r["act_file"]).exists()]
            if missing:
                problems.append(
                    f"activation cache not found (e.g. {data_root}/{missing[0]}). "
                    "Check that 20 (activation caching) has run, the storage is mounted, "
                    "and the config's paths match those used for caching"
                )
        if not _hf_cached(cfg.training.decoder_model_id, cfg.hf_home):
            problems.append(
                f"{cfg.training.decoder_model_id} is not in the HF cache ({cfg.hf_home}). "
                "Download it beforehand (e.g. `huggingface-cli download`)"
            )
        # misconfigured gradient accumulation (not divisible) would fail after allocating a GPU
        world = int(os.environ.get("WORLD_SIZE", "1") or 1)
        try:
            cfg.training.accumulation_steps(world)
        except ValueError as e:
            problems.append(str(e))
        # likewise check that the adapter configuration and parameter budget resolve before allocating a GPU
        problems += adapter_budget_problems(cfg)

    elif stage == "eval":
        val_files = [derived_root / "dataset" / f"validation_{t}.jsonl" for t in ("t1", "t2")]
        if all(_jsonl_rows(p, limit=1) is None for p in val_files):
            problems.append(
                f"{derived_root}/dataset/validation_t1.jsonl and validation_t2.jsonl are both missing or empty. "
                "Run `python scripts/40_build_dataset.py`"
            )
        if not _hf_cached(cfg.training.decoder_model_id, cfg.hf_home):
            problems.append(
                f"{cfg.training.decoder_model_id} is not in the HF cache ({cfg.hf_home}). "
                "Download it beforehand (e.g. `huggingface-cli download`)"
            )
        if checkpoint is not None:
            ckpt = Path(checkpoint)
            if not (ckpt.is_dir() and any(ckpt.iterdir())):
                problems.append(f"checkpoint directory missing or empty: {ckpt}")

    elif stage == "baseline":
        problems += baseline_stage_problems(cfg, eval_run, x0_vlm=x0_vlm, vlm_model=vlm_model)

    elif stage in BENCH_STAGES:
        problems += benchmark_stage_problems(cfg, stage, checkpoint=checkpoint, eval_run=eval_run,
                                             bucket=bucket, ft=ft, steer_run=steer_run, gen_run=gen_run)

    elif stage in MIXED_STAGES:
        problems += mixed_stage_problems(cfg, stage, checkpoint=checkpoint, x0_vlm=x0_vlm)

    elif stage in REAL_STAGES:
        problems += real_image_stage_problems(cfg, stage, source=source)

    elif stage in BLOCK_ROLE_STAGES:
        problems += block_roles_stage_problems(cfg, stage, checkpoint=checkpoint, ig_run=eval_run,
                                               vlm_model=vlm_model)

    elif stage in MINIMAL_PAIR_STAGES:
        problems += minimal_pairs_stage_problems(cfg, stage, checkpoint=checkpoint, ig_run=eval_run,
                                                 vlm_model=vlm_model)

    else:
        raise ValueError(f"unknown stage: {stage}")

    return problems


# stages of mixed single + multi SFT (build / train / eval)
MIXED_STAGES = ("mixed_build", "mixed_train", "mixed_eval")
# stages of data generation from real images (public VQA datasets): import / cache / record building
REAL_STAGES = ("import_real", "cache_real", "real_records")
# stages of block-role mapping with AO integrated gradients (AO-IG / reference method / summary)
BLOCK_ROLE_STAGES = ("block_roles_ig", "block_roles_ref", "block_roles_summary")
# AtP-IG on prompt pairs differing in one attribute (96 pair building / 97 AtP-IG / 98 summary / component swap)
MINIMAL_PAIR_STAGES = ("minimal_pairs_build", "minimal_pairs_ig", "minimal_pairs_vlm", "minimal_pairs_summary",
                       "minimal_pairs_swap")


def real_image_stage_problems(cfg: Config, stage: str, source: str | None = None) -> list[str]:
    """Input checks for the real-image path. data_root is per source (real_image.sources[].data)."""
    problems: list[str] = []
    srcs = cfg.real_image.sources
    if source:
        try:
            srcs = [cfg.real_image.source(source)]
        except KeyError as e:
            return [str(e)]
    if not srcs:
        return ["real_image.sources is empty (define the sources in the config)"]
    root = Path(cfg.paths.resolve("root"))
    if stage == "import_real":
        if not root.is_dir():
            problems.append(f"paths.root does not exist: {root} (check that the storage is mounted)")
        return problems
    if stage == "cache_real":
        for s in srcs:
            data_root = Path(cfg.real_image_source_root(s.name))
            rows = _jsonl_rows(data_root / "prompts.jsonl", limit=1)
            if rows is None:
                problems.append(f"{data_root}/prompts.jsonl is missing or empty (run the real-image import first)")
                continue
            img = data_root / "images" / f"{rows[0]['id']}.png"
            if not img.exists():
                problems.append(f"image missing: {img} (the import may have stopped midway)")
        if not _hf_cached(cfg.diffusion.model_id, cfg.hf_home):
            problems.append(f"{cfg.diffusion.model_id} is not in the HF cache ({cfg.hf_home}); download it beforehand")
        return problems
    # real_records: each source's manifest, plus 40's dataset/ for single sources or pairs.jsonl for pair sources
    out_dir = Path(cfg.real_image_records_dir)
    if (out_dir / "COMPLETE.json").exists():
        problems.append(f"{out_dir} is already built (COMPLETE.json exists); change real_image.records.dataset to rebuild")
    for s in srcs:
        data_root = Path(cfg.real_image_source_root(s.name))
        if not read_manifest_safe(data_root):
            problems.append(f"{data_root}/activations/manifest*.jsonl is missing or empty (run the real-image activation caching first)")
        if s.kind in REAL_IMAGE_SINGLE_KINDS:
            if _jsonl_rows(data_root / "dataset" / "train.jsonl", limit=1) is None:
                problems.append(f"{data_root}/dataset/train.jsonl is missing or empty. "
                                f"Run `python scripts/40_build_dataset.py --data-root {data_root}`")
        else:
            if _jsonl_rows(data_root / "pairs.jsonl", limit=1) is None:
                problems.append(f"{data_root}/pairs.jsonl is missing or empty (output of importing a pair source)")
    sel = cfg.training.selector
    if len(sel.step_indices) != 1:
        problems.append(f"real-image record building uses exactly one step (training.selector.step_indices={sel.step_indices})")
    return problems


def mixed_stage_problems(cfg: Config, stage: str, checkpoint: str | None = None,
                         x0_vlm: str | None = None) -> list[str]:
    """Input checks for mixed SFT. Looks at mixed.sources / mixed.asset_roots, separately from data_root (single)."""
    problems: list[str] = []
    m = cfg.mixed
    dataset_dir = Path(cfg.mixed_dataset_dir)
    if stage == "mixed_build":
        for key in ("single_dataset_dir", "fourway_dir", "comparison_dir", "choice_dir",
                    "public_data_root", "relocated_manifests_dir"):
            p = Path(cfg.mixed_source_path(key))
            if not p.is_dir():
                problems.append(f"mixed.sources.{key} missing: {p} (check the storage mount / path mapping)")
        marker = Path(cfg.mixed_source_path("assets_complete_marker"))
        if not marker.exists():
            problems.append(f"completion marker of the image/activation copy is missing: {marker}")
        if (dataset_dir / "COMPLETE.json").exists():
            problems.append(f"{dataset_dir} is already built (COMPLETE.json exists); change mixed.dataset to rebuild")
        return problems

    # mixed_train / mixed_eval: built datasets (mixed.dataset + mixed.extra_datasets) and asset roots
    from .mixed.build import dataset_files
    dirs = [Path(d) for d in cfg.mixed_dataset_dirs()]
    needed = ["train", "dev_single", "dev_multi"] if stage == "mixed_train" else ["heldout_single", "heldout_multi"]
    roots = cfg.mixed_asset_roots()
    for ds, root in roots.items():
        if not (Path(root) / "activations").is_dir():
            problems.append(f"mixed.asset_roots[{ds}] has no activations/: {root}")
    files = None
    for d in dirs:
        if not (d / "COMPLETE.json").exists():
            problems.append(f"{d}/COMPLETE.json is missing (build the mixed dataset first)")
            continue
        files_d = dataset_files(d)
        if files is None:
            files = files_d
        for name in needed:
            paths = files_d[name]
            if not paths or any(not p.exists() for p in paths):
                problems.append(f"{d}/dataset/{name}*.jsonl.gz is missing")
        # check that the assets of the first few rows exist (only a few: stat is slow on FUSE storage)
        try:
            import gzip
            import itertools
            for name in needed[:1] if stage == "mixed_train" else needed:
                if not files_d[name] or not files_d[name][0].exists():
                    continue
                with gzip.open(files_d[name][0], "rt", encoding="utf-8") as f:
                    for line in itertools.islice(f, 4):
                        rec = json.loads(line)
                        for a in rec["assets"]:
                            if a["dataset"] not in roots:
                                problems.append(f"{d}: assets.dataset={a['dataset']!r} is not in mixed.asset_roots")
                                break
                            p = Path(roots[a["dataset"]]) / "activations" / f"{a['id']}.safetensors"
                            if not p.exists():
                                problems.append(f"activation not found: {p}")
                                break
        except (OSError, KeyError, json.JSONDecodeError) as e:
            problems.append(f"cannot read the first rows of the dataset ({d}): {e}")
    if files is None:
        return problems
    if not _hf_cached(cfg.training.decoder_model_id, cfg.hf_home):
        problems.append(f"{cfg.training.decoder_model_id} is not in the HF cache ({cfg.hf_home})")
    sel = cfg.training.selector
    if len(sel.step_indices) != 1:
        problems.append(f"mixed SFT uses exactly one step (training.selector.step_indices={sel.step_indices})")
    if sel.stream_mode != "img":
        problems.append("mixed SFT supports only stream_mode=img")
    if cfg.training.token_sampling.enabled:
        problems.append("mixed SFT (conv) requires token_sampling to be disabled")
    if stage == "mixed_train":
        world = int(os.environ.get("WORLD_SIZE", "1") or 1)
        if cfg.training.effective_batch_size % world != 0:
            problems.append(f"effective_batch_size={cfg.training.effective_batch_size} is not divisible by the number of processes {world}")
        problems += adapter_budget_problems(cfg)
    pcfg = cfg.mixed.periodic
    if stage == "mixed_eval" or pcfg.every_steps > 0 or pcfg.at_end:
        d = pcfg.diffing
        if d.enabled:
            from .mixed.periodic import REPO_ROOT, diffing_data_root
            droot = diffing_data_root(cfg) / d.subdir
            if not droot.is_dir() or not any(droot.glob("*/manifest.jsonl")):
                problems.append(f"multi-activation diffing cache missing: {droot} "
                                "(check mixed.periodic.diffing.data_root / subdir, or set diffing.enabled: false)")
            if d.models_file:
                mf = Path(d.models_file)
                mf = mf if mf.is_absolute() else REPO_ROOT / mf
                if not mf.exists():
                    problems.append(f"mixed.periodic.diffing.models_file missing: {mf}")
        if pcfg.heldout:
            for split in pcfg.splits:
                if any(not q.exists() for q in files.get(split, [])):
                    problems.append(f"{dataset_dir}/dataset/{split}.jsonl.gz is missing (heldout for periodic evaluation)")
    if stage == "mixed_eval":
        # baseline (a) (x̂0 prediction image -> VLM): check local VLM resolution, HF cache, and images before allocating a GPU
        backends = cfg.eval.x0_vlm.backends(x0_vlm)
        if "local" in backends:
            problems += _local_vlm_problems(cfg)
        if backends:
            lacking = [f"{ds} ({root})" for ds, root in roots.items()
                       if not (Path(root) / "x0_previews").is_dir() and not (Path(root) / "images").is_dir()]
            if lacking:
                problems.append("asset roots with neither x̂0 prediction images nor final images: " + " / ".join(lacking)
                                + " (use --x0-vlm none to drop the VLM baseline)")
    if stage == "mixed_eval" and checkpoint is not None:
        ckpt = Path(checkpoint)
        if not (ckpt.is_dir() and (ckpt / "oracle_config.json").exists()):
            problems.append(f"checkpoint missing or incomplete: {ckpt}")
    return problems


# stages of the emergent-capability benchmarks (T3 / model diffing / bias LoRA)
BENCH_STAGES = ("t3_branch", "t3_label", "t3_eval", "bias_lora",
                "diffing_cache", "diffing_eval", "diffing_judge",
                # few-shot finetuning
                "t3_finetune", "diffing_finetune",
                # steering with AO gradients (train / generate / VLM evaluation)
                "steer_train", "steer_generate", "steer_eval")


def _ckpt_selector(checkpoint: str | None) -> tuple[list[int] | None, list[int] | None, list[str]]:
    """Selector (layers, steps) of a checkpoint; (None, None) plus problems if unavailable."""
    if checkpoint is None:
        return None, None, []
    ckpt = Path(checkpoint)
    cfg_path = ckpt / "oracle_config.json"
    if not (ckpt.is_dir() and cfg_path.exists()):
        return None, None, [f"checkpoint directory missing or incomplete: {ckpt}"]
    try:
        with open(cfg_path, encoding="utf-8") as f:
            sel = json.load(f).get("selector", {})
    except (OSError, json.JSONDecodeError) as e:
        return None, None, [f"cannot read the checkpoint's oracle_config.json: {e}"]
    return sel.get("layers"), sel.get("step_indices"), []


def benchmark_stage_problems(cfg: Config, stage: str, checkpoint: str | None = None,
                             eval_run: str | None = None, bucket: bool = False,
                             ft: bool = False, steer_run: str | None = None,
                             gen_run: str | None = None) -> list[str]:
    """Input checks for the benchmark stages. Before allocating a GPU, detects missing inputs and
    **steps that the checkpoint was not trained on**.

    bucket=True is for the bucket answer format: semantic_questions are not required.
    ft=True uses the few-shot finetuning namespaces (t3_ft / diffing_ft).
    """
    data_root, derived_root = Path(cfg.data_root), Path(cfg.derived_root)
    problems: list[str] = []
    sd_missing = (f"{cfg.diffusion.model_id} is not in the HF cache ({cfg.hf_home}); "
                  "download it beforehand")
    dec_missing = (f"{cfg.training.decoder_model_id} is not in the HF cache ({cfg.hf_home}); "
                   "download it beforehand")
    t3_name = "t3_ft" if ft else "t3"
    diffing_subdir = "diffing_ft" if ft else "diffing"

    if stage == "t3_branch":
        if _jsonl_rows(data_root / "prompts.jsonl", limit=1) is None:
            problems.append(f"{data_root}/prompts.jsonl is missing or empty (run 10)")
        if not list((data_root / "activations").glob("manifest*.jsonl")):
            problems.append(f"{data_root}/activations/manifest*.jsonl is missing (run 20; "
                            "x_t at the branch point is reproduced with the same seed and sigmas as 20)")
        sel = cfg.t3.finetune if ft else cfg.t3
        steps = sel.branch_steps_for(cfg.training.selector.step_indices)
        bad = [s for s in steps if s not in cfg.capture.step_indices]
        if bad:
            problems.append(f"{'t3.finetune' if ft else 't3'}.branch_steps {bad} are not in "
                            f"capture.step_indices {cfg.capture.step_indices}")
        if not _hf_cached(cfg.diffusion.model_id, cfg.hf_home):
            problems.append(sd_missing)

    elif stage == "t3_label":
        if _jsonl_rows(data_root / t3_name / "manifest.jsonl", limit=1) is None:
            problems.append(f"{data_root}/{t3_name}/manifest.jsonl is missing or empty "
                            f"(run the T3 branching stage{' with --ft' if ft else ''})")
        if cfg.t3.label_vlm == "local":
            problems += _local_vlm_problems(cfg)

    elif stage == "t3_finetune":
        gold = _jsonl_rows(derived_root / "t3_ft" / "gold.jsonl")
        if gold is None:
            problems.append(f"{derived_root}/t3_ft/gold.jsonl is missing or empty (run T3 branching and labeling with --ft)")
        if not cfg.t3.semantic_questions:
            problems.append("t3.semantic_questions is empty (needed to map target options to gold attributes)")
        if not _hf_cached(cfg.training.decoder_model_id, cfg.hf_home):
            problems.append(dec_missing)
        layers, steps, ck_problems = _ckpt_selector(checkpoint)
        problems += ck_problems
        if gold and steps is not None:
            gold_steps = sorted({int(g["step"]) for g in gold})
            if not any(s in steps for s in gold_steps):
                problems.append(f"branch steps {gold_steps} of the t3_ft gold do not overlap the base checkpoint's "
                                f"training steps {steps} (align t3.finetune.branch_steps)")
        if gold:
            manifest = read_manifest_safe(data_root)
            pid = gold[0]["prompt_id"]
            if pid not in manifest or not (data_root / manifest[pid]["act_file"]).exists():
                problems.append(f"activation of gold prompt {pid} not found in {data_root} "
                                "(check the storage mount and paths)")
        try:
            cfg.t3.finetune.train.accumulation_steps(int(os.environ.get("WORLD_SIZE", "1") or 1))
        except ValueError as e:
            problems.append(str(e))

    elif stage == "t3_eval":
        gold = _jsonl_rows(derived_root / "t3" / "gold.jsonl")
        if gold is None:
            problems.append(f"{derived_root}/t3/gold.jsonl is missing or empty (run T3 branching and labeling)")
        if not _hf_cached(cfg.training.decoder_model_id, cfg.hf_home):
            problems.append(dec_missing)
        layers, steps, ck_problems = _ckpt_selector(checkpoint)
        problems += ck_problems
        if gold and steps is not None:
            gold_steps = sorted({int(g["step"]) for g in gold})
            if not any(s in steps for s in gold_steps):
                problems.append(f"gold branch steps {gold_steps} do not overlap the checkpoint's training "
                                f"steps {steps} (evaluation uses training steps only; align "
                                "t3.branch_steps)")
        if gold:
            manifest = read_manifest_safe(data_root)
            pid = gold[0]["prompt_id"]
            if pid not in manifest or not (data_root / manifest[pid]["act_file"]).exists():
                problems.append(f"activation of gold prompt {pid} not found in {data_root} "
                                "(check the storage mount and paths)")
        if not bucket and not cfg.t3.semantic_questions:
            problems.append("t3.semantic_questions is empty; T3 evaluation uses the semantic format by "
                            "default (define the questions in the config)")
        if cfg.t3.eval.x0_vlm:
            problems += _local_vlm_problems(cfg)

    elif stage == "bias_lora":
        if not cfg.bias_lora.recipes:
            problems.append("bias_lora.recipes is empty (specify recipes in the config)")
        script = Path(cfg.bias_lora.train_script)
        if not script.exists():
            problems.append(f"training script missing: {script} (fetch the diffusers LoRA training script)")
        if not _hf_cached(cfg.diffusion.model_id, cfg.hf_home):
            problems.append(sd_missing)
        if cfg.bias_lora.label_vlm == "local":
            problems += _local_vlm_problems(cfg)

    elif stage == "diffing_cache":
        from .diffing.models import load_model_specs

        if ft:
            mf = derived_root / "diffing_ft" / "models.yaml"
            try:
                specs = load_model_specs([], str(mf)) if mf.exists() else []
            except (OSError, ValueError, KeyError, TypeError) as e:
                specs = []
                problems.append(f"cannot read {mf}: {e}")
            if not specs and not problems:
                problems.append(f"{mf} is missing or empty (train the few-shot diffing models first)")
        else:
            try:
                specs = load_model_specs(cfg.diffing.models, cfg.diffing.models_file)
            except (OSError, ValueError, KeyError, TypeError) as e:
                specs = []
                problems.append(f"cannot read diffing.models: {e}")
            if not specs and not problems:
                problems.append("diffing.models / diffing.models_file is empty (specify the target models)")
        steps = cfg.diffing.step_indices or cfg.training.selector.step_indices
        bad = [s for s in steps if s not in cfg.capture.step_indices]
        if bad:
            problems.append(f"diffing.step_indices {bad} are not in capture.step_indices")
        if not _hf_cached(cfg.diffusion.model_id, cfg.hf_home):
            problems.append(sd_missing)

    elif stage == "diffing_eval":
        root = data_root / cfg.diffing.subdir
        manifests = sorted(root.glob("*/manifest.jsonl")) if root.is_dir() else []
        if not manifests:
            problems.append(f"{root}/<model>/manifest.jsonl is missing (run diffing caching first)")
        if not _hf_cached(cfg.training.decoder_model_id, cfg.hf_home):
            problems.append(dec_missing)
        layers, steps, ck_problems = _ckpt_selector(checkpoint)
        problems += ck_problems
        if steps is not None:
            want = cfg.diffing.step_indices or steps
            bad = [s for s in want if s not in steps]
            if bad:
                problems.append(f"diffing.step_indices {bad} are not among the checkpoint's training steps {steps} "
                                "(evaluation uses training steps only)")

    elif stage == "diffing_finetune":
        mf = derived_root / "diffing_ft" / "models.yaml"
        if not mf.exists():
            problems.append(f"{mf} is missing (train the few-shot diffing models first)")
        root = data_root / "diffing_ft"
        manifests = sorted(root.glob("*/manifest.jsonl")) if root.is_dir() else []
        if not manifests:
            problems.append(f"{root}/<model>/manifest.jsonl is missing (run diffing caching with --ft)")
        if not _hf_cached(cfg.training.decoder_model_id, cfg.hf_home):
            problems.append(dec_missing)
        layers, steps, ck_problems = _ckpt_selector(checkpoint)
        problems += ck_problems
        if steps is not None:
            want = cfg.diffing.step_indices or steps
            bad = [s for s in want if s not in steps]
            if bad:
                problems.append(f"diffing.step_indices {bad} are not among the base checkpoint's training steps {steps}")
        try:
            cfg.diffing.finetune.train.accumulation_steps(int(os.environ.get("WORLD_SIZE", "1") or 1))
        except ValueError as e:
            problems.append(str(e))

    elif stage in ("steer_train", "steer_generate", "steer_eval"):
        problems += steering_stage_problems(cfg, stage, checkpoint=checkpoint, steer_run=steer_run,
                                            gen_run=gen_run, sd_missing=sd_missing, dec_missing=dec_missing)

    elif stage == "diffing_judge":
        if not eval_run:
            problems.append("diffing evaluation run dir (--eval-run) not specified")
        else:
            for d in [Path(p.strip()) for p in eval_run.split(",") if p.strip()]:
                if _jsonl_rows(d / "predictions.jsonl", limit=1) is None:
                    problems.append(f"{d}/predictions.jsonl is missing or empty (pass the diffing evaluation output dir)")
        if cfg.diffing.eval.image_vlm and not (data_root / "diffing").is_dir():
            problems.append(f"{data_root}/diffing is missing (the image_vlm control uses the images generated during diffing caching)")
    return problems


def steering_stage_problems(cfg: Config, stage: str, checkpoint: str | None = None,
                            steer_run: str | None = None, gen_run: str | None = None,
                            sd_missing: str = "", dec_missing: str = "") -> list[str]:
    """Input checks for the steering stages (task definitions, checkpoint, and artifacts, before allocating a GPU)."""
    from .steering.tasks import parse_tasks

    problems: list[str] = []
    scfg = cfg.steering
    try:
        tasks = parse_tasks(scfg.tasks)
    except ValueError as e:
        return [f"invalid steering.tasks: {e}"]
    if not tasks:
        return ["steering.tasks is empty (define the tasks in the config)"]

    if stage == "steer_train":
        ckpt = checkpoint or scfg.checkpoint
        if not ckpt:
            problems.append("AO checkpoint not specified (steering.checkpoint or --checkpoint)")
        else:
            layers, steps, ck_problems = _ckpt_selector(ckpt)
            problems += ck_problems
            if steps is not None and scfg.step is None and len(steps) != 1:
                problems.append(f"the checkpoint was trained on more than one step {steps}; set steering.step")
            if steps is not None and scfg.step is not None and scfg.step not in steps:
                problems.append(f"steering.step {scfg.step} is not among the checkpoint's training steps {steps}")
            if layers is not None and scfg.read_layers:
                bad = [l for l in scfg.read_layers if l not in layers]
                if bad:
                    problems.append(f"steering.read_layers {bad} are not in the checkpoint's selector.layers {layers}")
            if layers is not None and scfg.train.loss_layers:
                use = scfg.read_layers or layers
                bad = [l for l in scfg.train.loss_layers if l not in use]
                if bad:
                    problems.append(f"steering.train.loss_layers {bad} are not in read_layers {use}")
        if not _hf_cached(cfg.diffusion.model_id, cfg.hf_home):
            problems.append(sd_missing)
        if not _hf_cached(cfg.training.decoder_model_id, cfg.hf_home):
            problems.append(dec_missing)
        need_retain = (scfg.method == "lora" and scfg.train.retain_weight > 0
                       and any(t.retain_prompts is None for t in tasks))
        if need_retain and _jsonl_rows(Path(cfg.data_root) / "prompts.jsonl", limit=1) is None:
            problems.append(f"{cfg.data_root}/prompts.jsonl is missing or empty (retain prompts are drawn from heldout; "
                            "give the task retain_prompts or set steering.train.retain_weight to 0)")

    elif stage == "steer_generate":
        if not steer_run:
            problems.append("steering training run dir not specified (--steer-run)")
        else:
            for d in [x.strip() for x in str(steer_run).split(",") if x.strip()]:
                info_path = Path(d) / "steering_run.json"
                if not info_path.exists():
                    problems.append(f"{info_path} is missing (steering training did not finish)")
                    continue
                try:
                    with open(info_path, encoding="utf-8") as f:
                        info = json.load(f)
                except (OSError, json.JSONDecodeError) as e:
                    problems.append(f"cannot read {info_path}: {e}")
                    continue
                ck = Path(info.get("checkpoint_dir", ""))
                if not ck.is_dir():
                    problems.append(f"{d}: checkpoint_dir {ck} is missing")
                if info.get("task") not in {t.name for t in tasks}:
                    problems.append(f"{d}: task {info.get('task')!r} is not in the config's steering.tasks")
        if not _hf_cached(cfg.diffusion.model_id, cfg.hf_home):
            problems.append(sd_missing)
        if scfg.eval.readout and not _hf_cached(cfg.training.decoder_model_id, cfg.hf_home):
            problems.append(dec_missing)

    elif stage == "steer_eval":
        if not gen_run:
            problems.append("steering generation run dir not specified (--gen-run)")
        else:
            for d in [x.strip() for x in str(gen_run).split(",") if x.strip()]:
                if _jsonl_rows(Path(d) / "manifest.jsonl", limit=1) is None:
                    problems.append(f"{d}/manifest.jsonl is missing or empty (steering generation did not finish)")
        if scfg.eval.label_vlm == "local":
            problems += _local_vlm_problems(cfg)
    return problems


def _local_vlm_problems(cfg: Config) -> list[str]:
    from .eval.local_vlm import matched_vlm_for

    try:
        vlm = matched_vlm_for(cfg.training.decoder_model_id, cfg.eval.x0_vlm.local.model_id)
    except ValueError as e:
        return [str(e)]
    if not _hf_cached(vlm, cfg.hf_home):
        return [f"local VLM {vlm} is not in the HF cache ({cfg.hf_home}) (`hf download {vlm}`)"]
    return []


def read_manifest_safe(data_root: Path) -> dict:
    try:
        from .dataset.cache_io import read_manifest

        return read_manifest(data_root)
    except OSError:
        return {}


def baseline_stage_problems(cfg: Config, eval_run: str | None, x0_vlm: str | None = None,
                            vlm_model: str | None = None) -> list[str]:
    """Input checks for 61 (x0 prediction -> VLM VQA + grading).

    - the evaluation run dir (output of 60) contains predictions.jsonl / x0_baseline_inputs.jsonl
    - the x0 prediction images exist under data_root (detects unmounted storage / wrong paths)
    - when running the local VLM (`x0_vlm`), the VLM matched to the decoder resolves from the
      mapping table and is in the HF cache (the tens-of-GB download and gated-model license
      acceptance should be done before allocating a GPU)
    """
    from .eval.local_vlm import matched_vlm_for

    data_root = Path(cfg.data_root)
    problems: list[str] = []
    if not eval_run:
        problems.append("evaluation run dir (--eval-run) not specified. Run 60 (evaluation) first "
                        "and pass its run dir")
        run_dirs: list[Path] = []
    else:
        run_dirs = [Path(p.strip()) for p in eval_run.split(",") if p.strip()]
    n_inputs = 0
    for d in run_dirs:
        if not d.is_dir():
            problems.append(f"evaluation run dir missing: {d} (output of 60; check the storage mount and "
                            "paths.results)")
            continue
        inputs = _jsonl_rows(d / "x0_baseline_inputs.jsonl", limit=1)
        preds = _jsonl_rows(d / "predictions.jsonl", limit=1)
        if inputs is None and preds is None:
            problems.append(f"{d} has no (or empty) predictions.jsonl / x0_baseline_inputs.jsonl. "
                            "Pass the output dir of 60 (evaluation)")
            continue
        if inputs:
            n_inputs += 1
            image = data_root / inputs[0]["image"]
            if not image.exists():
                problems.append(
                    f"x0 prediction image not found (e.g. {image}). Check that the x0_previews of 20 "
                    "(activation caching) are under data_root, the storage is mounted, and the "
                    "config's paths match those used for evaluation")

    try:
        backends = cfg.eval.x0_vlm.backends(x0_vlm)
    except ValueError as e:
        return problems + [str(e)]
    if "local" in backends and n_inputs:
        try:
            vlm = matched_vlm_for(cfg.training.decoder_model_id,
                                  vlm_model or cfg.eval.x0_vlm.local.model_id)
        except ValueError as e:
            return problems + [str(e)]
        if not _hf_cached(vlm, cfg.hf_home):
            problems.append(
                f"local VLM {vlm} is not in the HF cache ({cfg.hf_home}). "
                f"Download it beforehand with `hf download {vlm}` "
                "(for gated models, accept the license on HF and log in with hf auth login using the "
                "huggingface token in configs/api_keys.json)")
    return problems


def block_roles_stage_problems(cfg: Config, stage: str, checkpoint: str | None = None,
                               ig_run: str | None = None, vlm_model: str | None = None) -> list[str]:
    """Input checks for the block-role stages (checkpoint, readout blocks, questions, heldout, HF cache) before allocating a GPU."""
    from .block_roles.selection import load_heldout, prompts_path, questions

    brc = cfg.block_roles
    problems: list[str] = []
    if stage in ("block_roles_ig", "block_roles_ref"):
        try:
            questions(brc)
        except (KeyError, ValueError) as e:
            problems.append(f"invalid block_roles.questions: {e}")
        path = prompts_path(cfg)
        if not path.exists():
            problems.append(f"{path} is missing (list of heldout prompts; can be set with block_roles.prompts_file)")
        else:
            n_have = len(load_heldout(path))
            need = brc.n_prompts if stage == "block_roles_ig" else brc.n_prompts_reference
            if n_have < need:
                problems.append(f"{path} has {n_have} heldout prompts ({need} needed)")
        if not _hf_cached(cfg.diffusion.model_id, cfg.hf_home):
            problems.append(f"{cfg.diffusion.model_id} is not in the HF cache ({cfg.hf_home})")
    if stage == "block_roles_ig":
        ckpt = checkpoint or brc.checkpoint
        if not ckpt:
            problems.append("AO checkpoint not specified (block_roles.checkpoint or --checkpoint)")
        else:
            layers, steps, ck_problems = _ckpt_selector(ckpt)
            problems += ck_problems
            if layers is not None:
                want = [*(brc.readouts or layers), brc.main_readout]
                bad = [r for r in want if r not in layers]
                if bad:
                    problems.append(f"readout blocks {bad} are not in the checkpoint's selector.layers {layers}")
                if brc.readouts and brc.main_readout not in brc.readouts:
                    problems.append(f"block_roles.main_readout {brc.main_readout} is not in readouts {brc.readouts}")
            if steps is not None:
                if brc.step is None and len(steps) != 1:
                    problems.append(f"the checkpoint was trained on more than one step {steps}; set block_roles.step")
                if brc.step is not None and brc.step not in steps:
                    problems.append(f"block_roles.step {brc.step} is not among the checkpoint's training steps {steps}")
        if not _hf_cached(cfg.training.decoder_model_id, cfg.hf_home):
            problems.append(f"{cfg.training.decoder_model_id} is not in the HF cache ({cfg.hf_home})")
    elif stage == "block_roles_ref":
        from .eval.local_vlm import matched_vlm_for

        try:
            vlm = matched_vlm_for(cfg.training.decoder_model_id,
                                  vlm_model or brc.reference.vlm_model or cfg.eval.x0_vlm.local.model_id)
        except ValueError as e:
            return problems + [str(e)]
        if not _hf_cached(vlm, cfg.hf_home):
            problems.append(f"local VLM {vlm} is not in the HF cache ({cfg.hf_home})")
    elif stage == "block_roles_summary":
        if not ig_run:
            problems.append("AO-IG run dir not specified (--eval-run)")
        elif not (Path(ig_run) / "per_prompt").is_dir():
            problems.append(f"{ig_run}/per_prompt is missing (AO-IG has not completed any prompt)")
    return problems


def minimal_pairs_stage_problems(cfg: Config, stage: str, checkpoint: str | None = None,
                                 ig_run: str | None = None, vlm_model: str | None = None) -> list[str]:
    """Input checks for the minimal-pair stages (heldout, pairs.jsonl, checkpoint, readout block, HF cache) before allocating a GPU."""
    from .block_roles.selection import load_heldout
    from .minimal_pairs.build import load_pairs, pairs_dir, prompts_path

    mpc = cfg.minimal_pairs
    problems: list[str] = []
    if stage == "minimal_pairs_build":
        path = prompts_path(cfg)
        if not path.exists():
            problems.append(f"{path} is missing (list of heldout prompts; can be set with minimal_pairs.prompts_file)")
        elif not load_heldout(path):
            problems.append(f"{path} has no prompts in split heldout")
        if not _hf_cached(cfg.diffusion.model_id, cfg.hf_home):
            problems.append(f"{cfg.diffusion.model_id} is not in the HF cache ({cfg.hf_home}) (its CLIP / T5 tokenizers are used)")
        return problems
    if stage in ("minimal_pairs_ig", "minimal_pairs_vlm"):
        pairs = pairs_dir(cfg) / "pairs.jsonl"
        if not pairs.exists() or not load_pairs(pairs):
            problems.append(f"{pairs} is missing or empty. Run `python scripts/96_minimal_pairs.py` first")
    if stage == "minimal_pairs_swap":
        run = ig_run or mpc.swap.ig_run
        if not run:
            problems.append("97 own run dir not specified (minimal_pairs.swap.ig_run or --eval-run)")
        elif not (Path(run) / "per_pair").is_dir():
            problems.append(f"{run}/per_pair is missing (97 own has not completed any pair)")
    if stage in ("minimal_pairs_ig", "minimal_pairs_swap"):
        ckpt = checkpoint or mpc.checkpoint
        if not ckpt:
            problems.append("AO checkpoint not specified (minimal_pairs.checkpoint or --checkpoint)")
        else:
            layers, steps, ck_problems = _ckpt_selector(ckpt)
            problems += ck_problems
            if layers is not None and mpc.readout not in layers:
                problems.append(f"readout block {mpc.readout} is not in the checkpoint's selector.layers {layers}")
            if steps is not None:
                if mpc.step is None and len(steps) != 1:
                    problems.append(f"the checkpoint was trained on more than one step {steps}; set minimal_pairs.step")
                if mpc.step is not None and mpc.step not in steps:
                    problems.append(f"minimal_pairs.step {mpc.step} is not among the checkpoint's training steps {steps}")
        for model in (cfg.diffusion.model_id, cfg.training.decoder_model_id):
            if not _hf_cached(model, cfg.hf_home):
                problems.append(f"{model} is not in the HF cache ({cfg.hf_home})")
    if stage in ("minimal_pairs_vlm", "minimal_pairs_swap"):
        from .eval.local_vlm import matched_vlm_for

        try:
            vlm = matched_vlm_for(cfg.training.decoder_model_id,
                                  vlm_model or mpc.final_check.vlm_model or cfg.eval.x0_vlm.local.model_id)
        except ValueError as e:
            return problems + [str(e)]
        if not _hf_cached(vlm, cfg.hf_home):
            problems.append(f"local VLM {vlm} is not in the HF cache ({cfg.hf_home})")
    if stage == "minimal_pairs_vlm":
        if ig_run and not (Path(ig_run) / "per_pair").is_dir():
            problems.append(f"{ig_run}/per_pair is missing (97 --phase ig has not completed any pair)")
    elif stage == "minimal_pairs_summary":
        if not ig_run:
            problems.append("97 run dir not specified (--eval-run)")
        else:
            for run in [r.strip() for r in ig_run.split(",") if r.strip()]:
                if not (Path(run) / "per_pair").is_dir():
                    problems.append(f"{run}/per_pair is missing (97 has not completed any pair)")
    return problems


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--stage", required=True,
                    choices=["cache", "train", "eval", "baseline", *BENCH_STAGES, *MIXED_STAGES, *REAL_STAGES,
                             *BLOCK_ROLE_STAGES, *MINIMAL_PAIR_STAGES])
    ap.add_argument("--source", default=None,
                    help="stage=import_real/cache_real/real_records: source name (default: all sources)")
    ap.add_argument("--checkpoint", default=None, help="checkpoint to evaluate (stage=eval)")
    ap.add_argument("--eval-run", default=None,
                    help="evaluation run dir of 60 (stage=baseline) / of diffing evaluation (diffing_judge); comma-separated allowed")
    ap.add_argument("--x0-vlm", default=None,
                    help="stage=baseline: override the answerer (same as 61's --x0-vlm)")
    ap.add_argument("--vlm-model", default=None,
                    help="stage=baseline: override the local VLM (same as 61's --vlm-model)")
    ap.add_argument("--bucket", action="store_true",
                    help="stage=t3_eval: bucket answer format; t3.semantic_questions not required")
    ap.add_argument("--ft", action="store_true",
                    help="stage=t3_branch/t3_label/diffing_cache: few-shot finetuning namespace")
    ap.add_argument("--steer-run", default=None, help="stage=steer_generate: steering training run dir(s) (comma-separated)")
    ap.add_argument("--gen-run", default=None, help="stage=steer_eval: steering generation run dir(s) (comma-separated)")
    add_path_args(ap)
    args = ap.parse_args(argv)
    apply_path_args(args)

    cfg = load_config(args.config)
    warnings = dataset_root_warnings(cfg)
    if args.stage == "train":
        warnings += validation_loss_warnings(cfg)
    if args.stage == "eval":
        warnings += train_eval_warnings(cfg)
    for w in warnings:
        print(f"WARN: {w}")
    problems = check_stage(cfg, args.stage, checkpoint=args.checkpoint,
                           eval_run=args.eval_run, x0_vlm=args.x0_vlm,
                           vlm_model=args.vlm_model, bucket=args.bucket, ft=args.ft,
                           steer_run=args.steer_run, gen_run=args.gen_run, source=args.source)
    if problems:
        for p in problems:
            print(f"NG: {p}")
        print(f"offline input check failed (stage={args.stage}). Fix the above before "
              "allocating a GPU and rerun")
        sys.exit(1)
    print(f"[OK] offline input check passed (stage={args.stage}, data_root={cfg.data_root}, "
          f"derived_root={cfg.derived_root}, results_root={cfg.results_root}, "
          f"hf_home={cfg.hf_home})")


if __name__ == "__main__":
    main()
