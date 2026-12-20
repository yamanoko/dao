"""LoRA training loop (accelerate, bf16, AO-style hyperparameters).

- Trained: LoRA parameters + the whole adapter (structure chosen by `training.adapter.type`).
  With `adapter.param_budget`, `DiffusionOracle.build` solves for the hidden width or LoRA r so
  that the adapter + LoRA total parameter count matches across types.
- Asserts on the first training step that gradients reach the adapter
  (copying the detach from the public AO code would block them; this detects that).
- Every `training.val_every_steps`, measures the teacher-forced loss on held-out data
  (dataset/validation_t{1,2}.jsonl) and plots it with the training loss in the summary.
- If `training.wandb.enabled`, the same values are also logged to Weights & Biases
  (`wandb_logger.py`; the run dir is the source of truth, wandb a copy for sharing).
- If `training.token_mask.enabled`, the adapter output token mask ratio follows a per-step
  curriculum (`mask_ratio_at` in `model/token_mask.py`); the `mask_ratio` column of `metrics.csv`
  and validation losses without mask / at the current ratio (`val_loss` / `val_loss_masked`) are recorded.
"""
from __future__ import annotations

import logging
import math
import os
import random
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from ..config import Config
from ..dataset.cache_io import infer_d_act, read_jsonl
from ..dataset.torch_dataset import ActivationSelector, OracleQADataset
from ..model.oracle import DiffusionOracle, PromptStyle
from ..model.token_mask import mask_schedule_at
from ..reporting import ExperimentRun
from .resume import (
    EpochSampler,
    epoch_boundary_steps,
    find_resume_state,
    next_slot,
    records_fingerprint,
    rng_state,
    save_resume_state,
    set_rng_state,
    steps_for_epochs,
)
from .wandb_logger import WandbLogger

logger = logging.getLogger(__name__)

VALIDATION_FILES = ("validation_t1.jsonl", "validation_t2.jsonl")
TASK_CODES = {"t1": 0, "t2": 1}
# template vs specific QA. The validation loss is also reported per method (template questions
# are not image-specific, so whether activations are read shows up directly in the loss)
METHOD_CODES = {"template": 0, "specific": 1}


def _fmt_opt(v: float | None) -> str:
    return "-" if v is None else f"{v:.4f}"


def _describe_token_mask(tm) -> str:
    """One-line description of the token mask settings for the summary / notes."""
    if tm.site != "input":
        site = "site=output (replaced per adapter output token right before injection)"
    elif tm.block_size == 1:
        site = "site=input (adapter-input activations replaced per grid cell)"
    else:
        site = (f"site=input (adapter-input activations replaced per block of {tm.block_size}x{tm.block_size} "
                "cells)")
    ramp = f"0 until step {tm.ramp_start_step}, reached at step {tm.ramp_end_step} and fixed afterwards"
    if tm.distribution == "fixed":
        return f"{site}, fixed: ratio_max={tm.ratio_max}, {ramp}"
    a0, b0 = tm.beta_start
    a1, b1 = tm.beta_end
    return (f"{site}, beta: per-example p~{tm.ratio_max}*Beta(a,b), (a,b)=({a0:g},{b0:g})->({a1:g},{b1:g}), "
            f"E[p] {tm.ratio_max * a0 / (a0 + b0):.3f}->{tm.ratio_max * a1 / (a1 + b1):.3f}, {ramp}")


def cosine_warmup_lambda(warmup_steps: int, total_steps: int):
    """LambdaLR factor with the same formula as transformers' `get_cosine_schedule_with_warmup`.

    Implemented here to give the two groups (adapter / LoRA) separate schedules. With warmup=0
    and a single group it matches the transformers scheduler numerically.
    """
    def fn(step: int) -> float:
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))
    return fn


def lora_schedule_lambda(total_steps: int, warmup_ratio: float, freeze_steps: int):
    """LambdaLR factor for LoRA. 0 (frozen) for the first `freeze_steps`; afterwards cosine +
    warmup is evaluated from (step - freeze_steps) over the remaining steps
    (the LR does not jump after unfreezing but rises from LoRA's own warmup ramp).
    Same as the adapter's when freeze_steps=0."""
    if freeze_steps <= 0:
        return cosine_warmup_lambda(int(total_steps * warmup_ratio), total_steps)
    remain = max(1, total_steps - freeze_steps)
    inner = cosine_warmup_lambda(int(remain * warmup_ratio), remain)

    def fn(step: int) -> float:
        if step < freeze_steps:
            return 0.0
        return inner(step - freeze_steps)
    return fn


def _stable_score(seed: int, key: str) -> float:
    """Deterministic per-id score (same idea as the sampling in build.py).

    Not taking the first n because ids are clustered by source. With an independent per-id
    score, appending QA does not change the scores of existing ids, so the validation set is not
    replaced wholesale (val losses stay comparable across experiments).
    """
    return random.Random(f"{seed}:{key}").random()


def load_validation_records(
    derived_root: str | Path, limit: int | None = None, seed: int = 0
) -> list[dict]:
    """Read QA records for the validation loss from `<derived_root>/dataset/`.

    Uses validation_t1 / validation_t2, sampled per task from held-out prompts (the same set as
    60's evaluation; never used for training), falling back to heldout.jsonl if both are
    missing. Returns an empty list if neither exists (training continues without
    recording validation loss).

    Records beyond limit are subsampled deterministically via `_stable_score`, preserving the
    per-task ratio so the T1/T2 validation losses are also tracked on fixed sets.
    """
    dataset_dir = Path(derived_root) / "dataset"
    rows: list[dict] = []
    for name in VALIDATION_FILES:
        path = dataset_dir / name
        if path.exists():
            rows += read_jsonl(path)
    if not rows and (dataset_dir / "heldout.jsonl").exists():
        rows = read_jsonl(dataset_dir / "heldout.jsonl")
    if not rows or limit is None or len(rows) <= limit:
        return rows

    by_task: dict[str, list[dict]] = {}
    for r in rows:
        by_task.setdefault(r.get("task", "t2"), []).append(r)
    kept: list[dict] = []
    remaining = limit
    tasks = sorted(by_task)
    for i, task in enumerate(tasks):
        # give the last task all remaining slots so the total is exactly limit
        share = remaining if i == len(tasks) - 1 else min(
            remaining, max(1, int(limit * len(by_task[task]) / len(rows)))
        )
        kept += sorted(by_task[task], key=lambda r: (_stable_score(seed, r["id"]), r["id"]))[:share]
        remaining = limit - len(kept)
    return kept


def _per_example_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Per-example mean CE over answer tokens (shape [B]).

    Unlike the batch-wide token mean (`out.loss`), averaging per example keeps long answers from
    dominating. With a fixed validation set, values are directly comparable.
    """
    shift_logits = logits[:, :-1, :].float()
    shift_labels = labels[:, 1:]
    ce = torch.nn.functional.cross_entropy(
        shift_logits.transpose(1, 2), shift_labels, ignore_index=-100, reduction="none"
    )
    n_tokens = (shift_labels != -100).sum(dim=1)
    return ce.sum(dim=1) / n_tokens.clamp(min=1)


def val_group_codes(records: list[dict]) -> dict[str, int]:
    """`val_group` (eval-set tag) of validation records -> integer code. Empty if no tags."""
    return {g: i for i, g in enumerate(sorted({r["val_group"] for r in records
                                                if r.get("val_group")}))}


@torch.no_grad()
def validation_loss(accelerator, oracle, loader, mask_ratio: float | None = None,
                    mask_seed: int = 0,
                    group_codes: dict[str, int] | None = None) -> dict[str, float]:
    """Return the validation loss as {"val_loss", "val_loss_t1/t2", "val_loss_template/specific", "val_n"}.

    With `group_codes` (`val_group_codes()`), also returns `val_loss_<group>` per eval set.

    Computed in shards across all processes and aggregated with `gather_for_metrics` (which drops
    duplicated tail samples in distributed runs). Injection stays on to match the training loss;
    only dropout is disabled (eval()). With `mask_ratio`, adapter output tokens are masked at that
    ratio (deterministic per example; for monitoring token-mask training).
    """
    was_training = oracle.training
    oracle.eval()
    unwrapped = accelerator.unwrap_model(oracle)
    if mask_ratio:
        unwrapped.set_eval_mask(mask_ratio, seed=mask_seed)
    rows: list[torch.Tensor] = []
    try:
        for batch in loader:
            out = oracle(batch)
            per_ex = _per_example_loss(out.logits, batch["labels"]).float()
            codes = torch.tensor(
                [TASK_CODES.get(t, -1) for t in batch["tasks"]],
                device=per_ex.device, dtype=per_ex.dtype,
            )
            method_codes = torch.tensor(
                [METHOD_CODES.get(m, -1) for m in batch.get("methods", [])]
                or [-1] * len(per_ex),
                device=per_ex.device, dtype=per_ex.dtype,
            )
            group_col = torch.tensor(
                [(group_codes or {}).get(g, -1) for g in batch.get("val_groups", [])]
                or [-1] * len(per_ex),
                device=per_ex.device, dtype=per_ex.dtype,
            )
            rows.append(accelerator.gather_for_metrics(
                torch.stack([per_ex, codes, method_codes, group_col], dim=1)).cpu())
    finally:
        if was_training:
            oracle.train()
        unwrapped.set_eval_mask(None)
        unwrapped.clear_injection()
    if not rows:
        return {}
    table = torch.cat(rows, dim=0)
    losses, codes, method_codes, group_col = table[:, 0], table[:, 1], table[:, 2], table[:, 3]
    metrics = {"val_loss": losses.mean().item(), "val_n": int(losses.numel())}
    for name, code in list(TASK_CODES.items()) + list(METHOD_CODES.items()):
        mask = (codes if name in TASK_CODES else method_codes) == code
        if bool(mask.any()):
            metrics[f"val_loss_{name}"] = losses[mask].mean().item()
    for name, code in (group_codes or {}).items():
        mask = group_col == code
        if bool(mask.any()):
            metrics[f"val_loss_{name}"] = losses[mask].mean().item()
    return metrics


def _reload_history(run: ExperimentRun, max_step: int
                    ) -> tuple[list[tuple[int, float]], list[dict[str, float]]]:
    """Reload history up to the resume step from metrics.csv / val_metrics.csv of a resumed run."""
    losses = [(int(float(r["step"])), float(r["loss"]))
              for r in run.resume_metric("metrics.csv", max_step) if r.get("loss")]
    val_history = []
    for r in run.resume_metric("val_metrics.csv", max_step):
        row: dict[str, float] = {}
        for k, v in r.items():
            if v not in ("", None):
                row[k] = int(float(v)) if k in ("step", "val_n") else float(v)
        val_history.append(row)
    run.resume_metric("epoch_checkpoints.csv", max_step)
    return losses, val_history


def train_oracle(
    cfg: Config,
    records: list[dict],
    selector: ActivationSelector,
    run_name: str,
    description: str = "",
    max_steps: int | None = None,
    val_records: list[dict] | None = None,
    resume: str | Path | None = None,
    emit_run_dir: str | Path | None = None,
) -> Path | None:
    """Run training; returns the run dir path (on the main process).

    If val_records (held-out QA records) are given, the validation loss is measured every
    `training.val_every_steps` and stored in `val_metrics.csv` and the loss curve (if None, they are
    read from dataset/ via `load_validation_records`; with 0 records no validation is done).

    With `training.epochs`, training examples are iterated as per-epoch permutations without
    duplicates (`train/resume.py`). Passing a previous run dir as `resume` continues training in the
    same run dir from the latest of its `checkpoints/resume_{a,b}` (saved every `training.resume_every_steps`).
    `emit_run_dir` receives the run dir at the start (so the resume source is known after a crash).
    """
    from accelerate import Accelerator
    from accelerate.utils import set_seed

    tcfg = cfg.training
    # fix adapter / LoRA initialization by seed (overwritten by the saved RNG when resuming)
    set_seed(int(tcfg.seed))
    resume_state: dict | None = None
    resume_weights: Path | None = None
    if resume is not None:
        found = find_resume_state(resume)
        if found is None:
            raise FileNotFoundError(f"no resume state: {resume}/checkpoints/resume_{{a,b}}")
        resume_state, resume_weights = found
        logger.info("Resuming: %s (step %d)", resume_weights, resume_state["step"])

    # WORLD_SIZE set by the launcher is the true process count (visible GPUs != processes).
    # Unset (= 1) for single-process runs.
    world = int(os.environ.get("WORLD_SIZE", "1") or 1)
    accum_steps = tcfg.accumulation_steps(world)  # errors here if not divisible
    accelerator = Accelerator(
        gradient_accumulation_steps=accum_steps,
        mixed_precision="bf16" if torch.cuda.is_available() else "no",
    )
    is_main = accelerator.is_main_process
    if accelerator.num_processes != world:
        raise RuntimeError(
            f"process count mismatch (WORLD_SIZE={world} / accelerate={accelerator.num_processes}). "
            "Stopping since the accumulation steps would not match the effective batch size. "
            "Launch with `accelerate launch --num_processes N` or set WORLD_SIZE correctly"
        )
    logger.info(
        "batch: micro=%d x accum %d steps x %d processes = effective %d",
        tcfg.micro_batch_size, accum_steps, world, tcfg.effective_batch_size,
    )

    run: ExperimentRun | None = None
    wb = WandbLogger()  # no-op on non-main processes / when disabled
    if is_main:
        run = ExperimentRun(
            name=run_name,
            config=cfg.to_dict(),
            results_root=cfg.results_root,
            description=description,
            # resuming continues writing in the same run dir (metrics.csv and checkpoints stay in one place)
            existing_dir=Path(resume) if resume is not None else None,
        )
        if emit_run_dir:
            Path(emit_run_dir).write_text(f"{run.dir}\n", encoding="utf-8")
        # name the wandb run like the local run dir so they can be matched
        wb = WandbLogger.start(
            tcfg.wandb,
            run_name=run.dir.name,
            run_dir=run.dir,
            config={**cfg.to_dict(), "_selector": vars(selector)},
            group=cfg.run_name,
            notes=description,
            tags=[f"adapter:{tcfg.adapter.type}", f"stream:{selector.stream_mode}"],
        )
        wb.define_metrics()
        if wb.url:
            run.add_note("wandb", wb.url)
        run.add_note("selector", str(selector))
        run.add_note("training records", str(len(records)))
        run.add_note(
            "prompt style",
            f"system_prompt={tcfg.prompt_style.system_prompt} "
            f"activation_header={tcfg.prompt_style.activation_header}",
        )
        run.add_note(
            "batch layout",
            f"micro={tcfg.micro_batch_size} x accum {accum_steps} steps x {world} processes "
            f"= effective {tcfg.effective_batch_size}",
        )

    dataset = OracleQADataset(
        records,
        cfg.data_root,
        selector,
        token_k_range=tcfg.token_sampling.k_range(),
        seed=tcfg.seed,
    )
    if len(dataset) == 0:
        raise RuntimeError("no training examples match the selector (check --layers/--timesteps/--stream-mode)")
    logger.info("Training examples: %d (after selector)", len(dataset))
    epoch_mode = tcfg.epochs is not None
    if epoch_mode:
        planned = steps_for_epochs(len(dataset), tcfg.epochs, tcfg.effective_batch_size)
        max_steps = min(max_steps, planned) if max_steps else planned
        boundaries = epoch_boundary_steps(len(dataset), tcfg.epochs, tcfg.effective_batch_size)
        logger.info("Epoch training: %s epochs x %d examples / effective batch %d = %d steps (epoch boundaries %s)",
                    tcfg.epochs, len(dataset), tcfg.effective_batch_size, max_steps, boundaries)
    else:
        max_steps = max_steps or tcfg.max_steps
        boundaries = {}
    fingerprint = records_fingerprint(records)
    if resume_state is not None:
        if resume_state.get("records_sha256") != fingerprint:
            raise RuntimeError("training records (id order) differ from the resume source; it points to a different dataset")
        if resume_state.get("max_steps") != max_steps:
            raise RuntimeError(f"total steps of the resume source {resume_state.get('max_steps')} differ from the current {max_steps}")

    # validation (held-out) data. Same selector and token-count distribution as training, sampled
    # deterministically per example (fixed_combo + id-based rng), so inputs are identical across steps
    val_every = tcfg.val_every_steps
    val_dataset: OracleQADataset | None = None
    group_codes: dict[str, int] = {}
    if val_every > 0:
        if val_records is None:
            val_records = load_validation_records(
                cfg.derived_root, limit=tcfg.val_examples, seed=tcfg.seed
            )
        group_codes = val_group_codes(val_records)
        val_dataset = OracleQADataset(
            val_records, cfg.data_root, selector,
            token_k_range=tcfg.token_sampling.k_range(),
            seed=tcfg.seed,
            fixed_combo=True,
        )
        if len(val_dataset) == 0:
            logger.warning(
                "no held-out examples usable for the validation loss; skipping"
                " (check dataset/validation_t{1,2}.jsonl and the selector)"
            )
            val_dataset = None
        else:
            logger.info("Validation examples: %d (evaluated every %d steps)", len(val_dataset), val_every)
    if is_main:
        run.add_note(
            "validation data",
            f"held-out {len(val_dataset)} examples (dataset/validation_t1+t2, teacher-forced loss every"
            f" {val_every} steps)" if val_dataset is not None
            else "none (validation loss not recorded)",
        )

    if resume_weights is not None:
        # resume: load the saved weights (LoRA / adapter / mask vector) in a trainable state
        oracle = DiffusionOracle.load_checkpoint(
            resume_weights, tcfg.decoder_model_id, trainable=True,
            gradient_checkpointing=tcfg.gradient_checkpointing)
    else:
        oracle = DiffusionOracle.build(
            tcfg.decoder_model_id,
            lora={"r": tcfg.lora.r, "alpha": tcfg.lora.alpha, "dropout": tcfg.lora.dropout},
            injection_layer=tcfg.injection.layer,
            injection_mode=tcfg.injection.mode,
            placeholder_token=tcfg.placeholder_token,
            prompt_style=PromptStyle(
                system_prompt=tcfg.prompt_style.system_prompt,
                activation_header=tcfg.prompt_style.activation_header,
            ),
            # adapter type and the budget equalizing adapter + LoRA total parameters (`model/budget.py`)
            adapter_config=tcfg.adapter.as_dict(),
            gradient_checkpointing=tcfg.gradient_checkpointing,
            # adapter output token mask training (off by default)
            token_mask=tcfg.token_mask.as_dict(),
            # activation width read from the cache
            d_act=infer_d_act(cfg.data_root, records),
        )
    capacity = oracle.capacity_report
    tm = tcfg.token_mask
    if is_main:
        run.add_note("adapter", capacity.describe())
        if hasattr(oracle.adapter, "describe_locality"):
            run.add_note("adapter locality", oracle.adapter.describe_locality())
        run.add_note(
            "token mask",
            (f"enabled: {_describe_token_mask(tm)} (disabled at evaluation)")
            if oracle.masker is not None else "disabled",
        )
        wb.summary({
            "adapter": capacity.spec.type,
            "adapter_params_M": round(capacity.module_params / 1e6, 2),
            "lora_params_M": round(capacity.lora_params / 1e6, 2),
            "examples": len(dataset),
            "val_examples": len(val_dataset) if val_dataset is not None else 0,
        })
    collator = oracle.make_collator(for_training=True)

    start_step = int(resume_state["step"]) if resume_state is not None else 0
    if epoch_mode:
        # no-duplicate epoch permutations. On resume, skip consumed examples (step x effective batch)
        sampler = EpochSampler(len(dataset), tcfg.seed, tcfg.epochs,
                               start=start_step * tcfg.effective_batch_size)
    else:
        if resume_state is not None:
            raise RuntimeError("resuming is only supported for epoch training (training.epochs set)")
        sampler = WeightedRandomSampler(
            dataset.task_weights(tcfg.t1_ratio), num_samples=len(dataset), replacement=True
        )
    loader = DataLoader(
        dataset,
        batch_size=tcfg.micro_batch_size,
        sampler=sampler,
        collate_fn=collator,
        num_workers=tcfg.num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=tcfg.num_workers > 0,
        prefetch_factor=4 if tcfg.num_workers > 0 else None,
        drop_last=True,
    )
    val_loader = None
    if val_dataset is not None:
        # fewer workers since these processes run alongside the training workers; persistent to avoid restarting per evaluation
        val_workers = min(2, tcfg.num_workers)
        val_loader = DataLoader(
            val_dataset,
            batch_size=tcfg.micro_batch_size,
            shuffle=False,
            collate_fn=collator,
            num_workers=val_workers,
            pin_memory=torch.cuda.is_available(),
            persistent_workers=val_workers > 0,
            drop_last=False,
        )

    # optimizer has two groups: adapter / LoRA. Without adapter_lr both use lr, and with
    # adapter_warmup_steps=0 both schedules coincide (equivalent to a single group)
    adapter_params = [p for p in oracle.adapter.parameters() if p.requires_grad]
    if oracle.masker is not None:
        # the mask vector belongs to the adapter group (adapter_lr; not affected by LoRA freezing)
        adapter_params += [p for p in oracle.masker.parameters() if p.requires_grad]
    adapter_ids = {id(p) for p in adapter_params}
    lora_params = [p for p in oracle.parameters()
                   if p.requires_grad and id(p) not in adapter_ids]
    params = adapter_params + lora_params
    n_trainable = sum(p.numel() for p in params)
    adapter_lr = tcfg.adapter_lr if tcfg.adapter_lr is not None else tcfg.lr
    logger.info("Trainable parameters: %.1fM (adapter lr=%.1e / LoRA lr=%.1e, "
                "adapter_warmup=%dstep)",
                n_trainable / 1e6, adapter_lr, tcfg.lr, tcfg.adapter_warmup_steps)
    optimizer = torch.optim.AdamW(
        [{"params": adapter_params, "lr": adapter_lr},
         {"params": lora_params, "lr": tcfg.lr}],
        lr=tcfg.lr, weight_decay=tcfg.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        [cosine_warmup_lambda(int(max_steps * tcfg.warmup_ratio), max_steps),
         lora_schedule_lambda(max_steps, tcfg.warmup_ratio, tcfg.adapter_warmup_steps)],
    )
    if resume_state is not None:
        optimizer.load_state_dict(resume_state["optimizer"])
        scheduler.load_state_dict(resume_state["scheduler"])

    oracle, optimizer, loader, scheduler = accelerator.prepare(
        oracle, optimizer, loader, scheduler
    )
    if val_loader is not None:
        val_loader = accelerator.prepare(val_loader)  # device placement and process sharding
    unwrapped = accelerator.unwrap_model(oracle)

    step = start_step
    grad_checked = resume_state is not None
    mask_checked = resume_state is not None
    mask_ratio = 0.0
    mask_sched = mask_schedule_at(step, **tm.as_dict())
    losses: list[tuple[int, float]] = []
    val_history: list[dict[str, float]] = []  # {"step", "val_loss", "val_loss_t1/t2", "val_n"}
    if resume_state is not None:
        set_rng_state(resume_state["rng"])
        if is_main:
            # drop rows with step > resume step written before the crash and rewrite the CSVs (no duplicated curves)
            losses, val_history = _reload_history(run, start_step)
            run.add_note("resumed", f"{resume_weights} (from step {start_step}; "
                                 f"resume #{resume_state.get('resumed', 0) + 1})")

    def _save_resume() -> None:
        if not is_main:
            return
        slot = next_slot(run.checkpoints_dir)
        unwrapped.save_checkpoint(run.checkpoints_dir / slot,
                                  extra_config={"selector": vars(selector), "step": step})
        save_resume_state(
            run.checkpoints_dir, slot, step=step, max_steps=max_steps,
            optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(), rng=rng_state(),
            records_sha256=fingerprint, n_examples=len(dataset), epochs=tcfg.epochs,
            resumed=resume_state.get("resumed", 0) + 1 if resume_state else 0,
        )
        logger.info("Saved resume state: %s (step %d)", run.checkpoints_dir / slot, step)
    micro_losses: list[torch.Tensor] = []  # micro-batch losses within the accumulation window (one optimizer step)
    t0 = time.time()
    try:
        while step < max_steps:
            for batch in loader:
                if step >= max_steps:
                    break
                # token mask ratio curriculum (always 0 if disabled; in beta mode the ratio is
                # drawn per example and mask_ratio is its expectation)
                mask_sched = mask_schedule_at(step, **tm.as_dict())
                mask_ratio = mask_sched.ratio
                unwrapped.set_mask_schedule(mask_sched)
                with accelerator.accumulate(oracle):
                    out = oracle(batch)
                    loss = out.loss
                    accelerator.backward(loss)
                    micro_losses.append(loss.detach())
                    if accelerator.sync_gradients:
                        if not grad_checked:
                            # check, independent of adapter type, that all trainable parameters
                            # receive finite gradients (copying the AO public code's detach blocks them)
                            grads = [p.grad for p in unwrapped.adapter.parameters()
                                     if p.requires_grad]
                            assert grads and all(
                                g is not None and torch.isfinite(g).all() for g in grads
                            ), (
                                "no gradients reach the adapter"
                                " (check for a detach in the injection hook and the injection positions)"
                            )
                            grad_checked = True
                            norm = torch.stack([g.norm() for g in grads]).norm()
                            logger.info("Adapter gradient check OK (||grad||=%.3e)", norm.item())
                        if (not mask_checked and unwrapped.masker is not None
                                and unwrapped.masker.last_masked > 0):
                            # at the first step where tokens are actually masked (right after the ramp
                            # round(p*M)=0 replaces nothing), check that the mask vector gets a non-zero
                            # gradient (evidence that the replacement is on the injection path)
                            g = unwrapped.masker.mask_vector.grad
                            assert (g is not None and torch.isfinite(g).all()
                                    and bool(g.abs().sum() > 0)), (
                                "no gradients reach the mask vector"
                                " (check that TokenMasker is on the injection path)"
                            )
                            mask_checked = True
                            logger.info("Mask vector gradient check OK (%s, masked=%d, "
                                        "||grad||=%.3e)", mask_sched.describe(),
                                        unwrapped.masker.last_masked, g.norm().item())
                        accelerator.clip_grad_norm_(params, 1.0)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()
                if accelerator.sync_gradients:
                    step += 1
                    # mean over the accumulation window = loss of one effective batch (not the last micro batch)
                    step_loss = torch.stack(micro_losses).mean()
                    micro_losses.clear()
                    if step % cfg.training.log_every_steps == 0:
                        loss_val = accelerator.gather(step_loss).mean().item()
                        losses.append((step, loss_val))
                        if is_main:
                            elapsed = time.time() - t0
                            # group 0 = adapter / 1 = LoRA. "lr" is LoRA's (identical with default settings)
                            lr_adapter, lr_lora = scheduler.get_last_lr()[:2]
                            logger.info("step %d/%d loss=%.4f lr=%.2e(adapter %.2e) "
                                        "mask=%.3f %.1fs",
                                        step, max_steps, loss_val,
                                        lr_lora, lr_adapter, mask_ratio, elapsed)
                            run.log_metric({"step": step, "loss": round(loss_val, 5),
                                            "lr": lr_lora, "lr_adapter": lr_adapter,
                                            # expectation in beta mode; alpha/beta give the distribution shape
                                            "mask_ratio": round(mask_ratio, 5),
                                            "mask_alpha": (round(mask_sched.alpha, 4)
                                                           if mask_sched.alpha is not None else ""),
                                            "mask_beta": (round(mask_sched.beta, 4)
                                                          if mask_sched.beta is not None else ""),
                                            "elapsed_sec": round(elapsed, 1)})
                            wb.log({"train/loss": loss_val, "train/lr": lr_lora,
                                    "train/lr_adapter": lr_adapter,
                                    "train/mask_ratio": mask_ratio,
                                    **({"train/mask_alpha": mask_sched.alpha,
                                        "train/mask_beta": mask_sched.beta}
                                       if mask_sched.alpha is not None else {}),
                                    "elapsed_sec": elapsed}, step=step)
                    if (cfg.training.save_every_steps > 0
                            and step % cfg.training.save_every_steps == 0 and is_main):
                        unwrapped.save_checkpoint(
                            run.checkpoints_dir / f"step{step}",
                            extra_config={"selector": vars(selector), "step": step},
                        )
                    epoch_done = boundaries.get(step)
                    if (epoch_done and tcfg.save_every_epochs > 0 and step < max_steps
                            and epoch_done % tcfg.save_every_epochs == 0 and is_main):
                        # the last epoch is saved as final
                        unwrapped.save_checkpoint(
                            run.checkpoints_dir / f"epoch{epoch_done}",
                            extra_config={"selector": vars(selector), "step": step,
                                          "epoch": epoch_done},
                        )
                        run.log_metric({"epoch": epoch_done, "step": step},
                                       filename="epoch_checkpoints.csv")
                        logger.info("Saved epoch %d checkpoint (step %d)", epoch_done, step)
                    if (tcfg.resume_every_steps > 0 and step % tcfg.resume_every_steps == 0
                            and step < max_steps):
                        _save_resume()
                    # validation loss; always measured at the final step so the curve ends with the training loss
                    if val_loader is not None and (
                        step % val_every == 0 or step >= max_steps
                    ):
                        metrics = validation_loss(accelerator, oracle, val_loader,
                                                  group_codes=group_codes)
                        if metrics and unwrapped.masker is not None and mask_ratio > 0:
                            # validation loss with the current mask ratio (expectation in beta mode) fixed
                            # (monitors the gap to the unmasked loss)
                            masked = validation_loss(accelerator, oracle, val_loader,
                                                     mask_ratio=mask_ratio,
                                                     mask_seed=tcfg.seed)
                            if masked:
                                metrics["val_loss_masked"] = masked["val_loss"]
                        if metrics and is_main:
                            row = {"step": step, **{
                                k: (round(v, 5) if k != "val_n" else v)
                                for k, v in metrics.items()
                            }}
                            val_history.append(row)
                            run.log_metric(row, filename="val_metrics.csv")
                            wb.log({f"val/{k}": v for k, v in metrics.items()}, step=step)
                            logger.info(
                                "step %d/%d val_loss=%.4f (t1=%s t2=%s / template=%s "
                                "specific=%s / masked=%s, n=%d)",
                                step, max_steps, metrics["val_loss"],
                                _fmt_opt(metrics.get("val_loss_t1")),
                                _fmt_opt(metrics.get("val_loss_t2")),
                                _fmt_opt(metrics.get("val_loss_template")),
                                _fmt_opt(metrics.get("val_loss_specific")),
                                _fmt_opt(metrics.get("val_loss_masked")),
                                metrics["val_n"],
                            )

    except BaseException:
        # aborted runs (exception / Ctrl-C) are also marked failed in wandb (training stops)
        wb.finish(exit_code=1)
        raise

    accelerator.wait_for_everyone()
    if is_main:
        unwrapped.save_checkpoint(
            run.checkpoints_dir / "final",
            extra_config={"selector": vars(selector), "step": step},
        )
        if losses or val_history:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            ys: tuple[float, ...] = ()
            fig, ax = plt.subplots(figsize=(6, 3.5))
            if losses:
                xs, ys = zip(*losses)
                ax.plot(xs, ys, label="train")
            if val_history:
                ax.plot([r["step"] for r in val_history],
                        [r["val_loss"] for r in val_history],
                        marker="o", label="validation (held-out)")
                masked_rows = [r for r in val_history if "val_loss_masked" in r]
                if masked_rows:
                    ax.plot([r["step"] for r in masked_rows],
                            [r["val_loss_masked"] for r in masked_rows],
                            marker="x", linestyle="--",
                            label="validation (token mask @ current ratio)")
            ax.set_xlabel("step")
            ax.set_ylabel("loss")
            ax.set_title(f"loss ({run_name})")
            ax.legend()
            wb.log_image("plots/loss_curve", run.save_plot(
                fig, "loss_curve", "Training loss and held-out validation loss (same scale)"),
                "Training loss and held-out validation loss")

            # validation loss per T1/T2 and per method (to see where it decreases)
            for name, keys, caption in (
                ("val_loss_by_task", ("val_loss_t1", "val_loss_t2"),
                 "Held-out validation loss by task"),
                ("val_loss_by_method", ("val_loss_template", "val_loss_specific"),
                 "Held-out validation loss by method (template / specific QA)"),
            ):
                present = [k for k in keys if any(k in r for r in val_history)]
                if not (val_history and present):
                    continue
                fig, ax = plt.subplots(figsize=(6, 3.5))
                for key in present:
                    rows = [r for r in val_history if key in r]
                    ax.plot([r["step"] for r in rows], [r[key] for r in rows],
                            marker="o", label=key.replace("val_loss_", ""))
                ax.set_xlabel("step")
                ax.set_ylabel("validation loss")
                ax.set_title(f"held-out validation loss ({run_name})")
                ax.legend()
                wb.log_image(f"plots/{name}", run.save_plot(fig, name, caption), caption)

            row = {
                "steps": step,
                "final_loss": ys[-1] if ys else "-",
                "min_loss": min(ys) if ys else "-",
                "adapter": capacity.spec.type,
                "adapter_params_M": round(capacity.module_params / 1e6, 2),
                "lora_params_M": round(capacity.lora_params / 1e6, 2),
                "trainable_params_M": round(n_trainable / 1e6, 1),
                "examples": len(dataset),
            }
            if val_history:
                row["val_examples"] = val_history[-1]["val_n"]
                row["final_val_loss"] = val_history[-1]["val_loss"]
                row["min_val_loss"] = min(r["val_loss"] for r in val_history)
                if "val_loss_masked" in val_history[-1]:
                    row["final_val_loss_masked"] = val_history[-1]["val_loss_masked"]
                    row["final_mask_ratio"] = round(mask_ratio, 4)
            run.add_result_table("Training results", [row])
            wb.summary({k: v for k, v in row.items() if v != "-"})
        if val_history:
            run.add_result_table("Held-out validation loss (per step)", [
                {"step": r["step"], "val_loss": r["val_loss"],
                 "val_loss_t1": r.get("val_loss_t1", "-"),
                 "val_loss_t2": r.get("val_loss_t2", "-"),
                 "val_loss_template": r.get("val_loss_template", "-"),
                 "val_loss_specific": r.get("val_loss_specific", "-"),
                 "val_loss_masked": r.get("val_loss_masked", "-"),
                 "n": r["val_n"]}
                for r in val_history
            ])
        run.finalize(settings={
            "decoder": tcfg.decoder_model_id,
            # r may have been solved by budget matching, so report the resolved value, not the config's
            "lora": f"r={capacity.lora_r} alpha={capacity.lora_alpha}",
            "adapter": capacity.describe(),
            "lr": tcfg.lr,
            "adapter_lr": adapter_lr,
            "adapter_warmup_steps": tcfg.adapter_warmup_steps,
            "effective_batch": tcfg.effective_batch_size,
            "micro_batch": tcfg.micro_batch_size,
            "grad_accum_steps": accum_steps,
            "num_processes": world,
            "injection": f"layer={tcfg.injection.layer} mode={tcfg.injection.mode}",
            "selector_layers": selector.layers,
            "selector_steps": selector.step_indices,
            "stream_mode": selector.stream_mode,
            "token_k_range": tcfg.token_sampling.k_range(),
            "adapter_locality": (unwrapped.adapter.describe_locality()
                                 if hasattr(unwrapped.adapter, "describe_locality") else "-"),
            "token_mask": (_describe_token_mask(tm) if unwrapped.masker is not None else "disabled"),
            "t1_ratio": tcfg.t1_ratio,
            "max_steps": max_steps,
            "val_every_steps": val_every if val_dataset is not None else "disabled (no validation data)",
            "val_examples": len(val_dataset) if val_dataset is not None else 0,
        })
        wb.summary({"run_dir": str(run.dir), "steps": step})
        wb.finish()
        logger.info("Training done -> %s", run.dir)
        return run.dir
    return None
