"""Shared training loop for few-shot finetuning (distribution loss over options / CE on descriptions).

Loads a checkpoint trained on T1/T2 **in a trainable state** (`DiffusionOracle.load_checkpoint(
trainable=True)`) and continues training on a small amount of task data. It is separate from
`train/trainer.py` (base training) because it handles a different loss (KL over the option
distribution) and data format, but run dir / wandb / checkpoint conventions are the same.

Examples (dicts returned by the Dataset's `__getitem__`) have the common keys the collator reads
(acts / stream / k_img / k_txt / layer / step / sigma / question / answer / task / method / qa_id /
prompt_id), plus `loss` giving the kind:
    ce   : teacher-forced CE on the answer text (descriptions, T1/T2 replay)
    dist : has `options` (option strings) / `prefix` (start of the declarative sentence) / `gold_probs`
           (option -> probability); the loss is the distance between gold and the softmax-normalized
           distribution of per-option sequence log-likelihoods
Batches contain **only examples of the same kind** (dist: also the same option list) via
`GroupedBatchSampler`. Examples with `skip: True` (non-finite activations, etc.) are dropped by the collator.
"""
from __future__ import annotations

import logging
import math
import os
import random
import time
from collections.abc import Iterator
from pathlib import Path

import torch
from torch.utils.data import ConcatDataset, DataLoader, Dataset, Sampler

from ..config import Config, FewShotTrainConfig
from ..dataset.cache_io import read_jsonl
from ..dataset.torch_dataset import ActivationSelector, OracleQADataset
from ..model.oracle import DiffusionOracle
from ..reporting import ExperimentRun
from .trainer import _per_example_loss, cosine_warmup_lambda
from .wandb_logger import WandbLogger

logger = logging.getLogger(__name__)

LOSS_TYPES = ("ce", "dist")
DIST_LOSSES = ("kl", "jsd")
#: columns of metrics.csv / val_metrics.csv (metrics not available for a format are left empty)
TRAIN_COLUMNS = ("step", "loss", "loss_ce", "loss_dist", "kl", "jsd", "argmax_correct", "mae_p",
                 "lr", "lr_adapter", "elapsed_sec")
VAL_COLUMNS = ("step", "val_loss", "val_loss_ce", "val_loss_dist", "val_kl", "val_jsd",
               "val_argmax_correct", "val_mae_p", "val_n", "val_n_ce", "val_n_dist")


# ---- splits, sampler, collator ---------------------------------------------------------------


def stable_fraction(key: str, seed: int = 0) -> float:
    """Deterministic score in [0, 1) (independent of PYTHONHASHSEED). Used for the val split."""
    return random.Random(f"{seed}:{key}").random()


def split_keys(keys: list[str], val_fraction: float, seed: int = 0) -> tuple[set[str], set[str]]:
    """Deterministically split keys into (train, val). If val_fraction > 0, val has at least one."""
    uniq = sorted(set(keys))
    if val_fraction <= 0.0 or len(uniq) < 2:
        return set(uniq), set()
    ranked = sorted(uniq, key=lambda k: (stable_fraction(k, seed), k))
    n_val = max(1, int(round(len(uniq) * val_fraction)))
    n_val = min(n_val, len(uniq) - 1)
    val = set(ranked[:n_val])
    return set(uniq) - val, val


class GroupedBatchSampler(Sampler[list[int]]):
    """Sampler that builds each batch from a single group (same loss kind / same option list).

    For each batch, a group is chosen by `weights` (proportional to size by default) and
    `batch_size` items are taken from its shuffled queue (reshuffled when exhausted).
    Each `__iter__` call advances the RNG, so the same batch sequence is not repeated across loops.
    """

    def __init__(self, groups: dict[str, list[int]], batch_size: int, num_batches: int,
                 weights: dict[str, float] | None = None, seed: int = 0) -> None:
        self.groups = {k: list(v) for k, v in groups.items() if v}
        if not self.groups:
            raise ValueError("GroupedBatchSampler: no examples")
        self.keys = sorted(self.groups)
        total = sum(len(v) for v in self.groups.values())
        w = dict(weights or {})
        self.weights = [float(w.get(k, len(self.groups[k]) / total)) for k in self.keys]
        if sum(self.weights) <= 0:
            raise ValueError("GroupedBatchSampler: group weights sum to 0")
        self.batch_size = int(batch_size)
        self.num_batches = int(num_batches)
        self.seed = int(seed)
        self._pass = 0

    def __len__(self) -> int:
        return self.num_batches

    def __iter__(self) -> Iterator[list[int]]:
        rng = random.Random((self.seed << 16) ^ self._pass)
        self._pass += 1
        queues: dict[str, list[int]] = {k: [] for k in self.keys}
        for _ in range(self.num_batches):
            key = rng.choices(self.keys, weights=self.weights)[0]
            batch: list[int] = []
            while len(batch) < self.batch_size:
                if not queues[key]:
                    q = list(self.groups[key])
                    rng.shuffle(q)
                    queues[key] = q
                batch.append(queues[key].pop())
            yield batch


def sequential_group_batches(groups: dict[str, list[int]], batch_size: int) -> list[list[int]]:
    """For validation: per-group index lists cut in order into batch_size chunks (deterministic)."""
    out: list[list[int]] = []
    for key in sorted(groups):
        idxs = list(groups[key])
        for i in range(0, len(idxs), batch_size):
            out.append(idxs[i: i + batch_size])
    return out


class _LossTagged(Dataset):
    """Wrapper adding `loss` to examples of an existing Dataset (for T1/T2 replay)."""

    def __init__(self, base: Dataset, loss: str) -> None:
        self.base = base
        self.loss = loss

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, idx: int) -> dict:
        ex = self.base[idx]
        ex["loss"] = self.loss
        return ex


class FewShotCollator:
    """Switch collators by `loss` (DataLoader collate_fn; picklable).

    ce   -> training collator (right padding + labels)
    dist -> generation collator (left padding) + options / prefix / gold ([B, n_opt])
    """

    def __init__(self, train_collator, gen_collator) -> None:
        self.train_collator = train_collator
        self.gen_collator = gen_collator

    def __call__(self, examples: list[dict]) -> dict:
        examples = [e for e in examples if not e.get("skip")]
        if not examples:
            return {"empty": True}
        kinds = {e["loss"] for e in examples}
        if len(kinds) != 1:
            raise RuntimeError(f"mixed loss kinds in one batch: {kinds} (use GroupedBatchSampler)")
        kind = kinds.pop()
        if kind == "ce":
            batch = self.train_collator(examples)
            batch["loss_type"] = "ce"
            return batch
        if kind != "dist":
            raise ValueError(f"unknown loss kind: {kind!r} ({LOSS_TYPES})")
        options = list(examples[0]["options"])
        prefix = examples[0].get("prefix") or ""
        for e in examples[1:]:
            if list(e["options"]) != options or (e.get("prefix") or "") != prefix:
                raise RuntimeError("options / prefix differ within a dist batch")
        batch = self.gen_collator(examples)
        batch["loss_type"] = "dist"
        batch["options"] = options
        batch["prefix"] = prefix
        batch["gold"] = torch.tensor(
            [[float(e["gold_probs"][o]) for o in options] for e in examples], dtype=torch.float32)
        return batch


# ---- option-distribution loss (with gradients) -----------------------------------------------

_BATCH_META_KEYS = ("loss_type", "options", "prefix", "gold", "labels", "input_ids", "attention_mask",
                    "empty")


def _encode(tokenizer, text: str) -> list[int]:
    return tokenizer.encode(text, add_special_tokens=False)


def option_scores(oracle, batch: dict, options: list[str], prefix: str = "",
                  inject: bool = True) -> torch.Tensor:
    """log p(option | prompt, prefix) for each example x option ([B, n_opt], fp32, **with gradients**).

    Computes the same quantity as `eval/logits.py: option_logprobs` in **a single forward** by
    replicating each example n_opt times and appending "prefix + option" on the right (a forward per
    option would need the graphs of all options for the softmax coupling). The left-padded inputs
    get tails of different lengths and are right-padded; RoPE is relative and the causal mask hides
    padding, so computation between real tokens is unchanged.
    """
    tok = oracle.tokenizer
    input_ids, attn = batch["input_ids"], batch["attention_mask"]
    b, L = input_ids.shape
    device = input_ids.device
    n = len(options)
    pre = _encode(tok, prefix) if prefix else []
    opt_ids = []
    for o in options:
        ids = _encode(tok, (" " + o) if prefix else o)
        if not ids:
            raise ValueError(f"option cannot be tokenized: {o!r}")
        opt_ids.append(ids)
    tails = [pre + ids for ids in opt_ids]
    t_max = max(len(t) for t in tails)
    o_max = max(len(ids) for ids in opt_ids)
    pad_id = tok.pad_token_id
    ext_ids = torch.full((b * n, L + t_max), pad_id, dtype=input_ids.dtype, device=device)
    ext_attn = torch.zeros((b * n, L + t_max), dtype=attn.dtype, device=device)
    ext_ids[:, :L] = input_ids.repeat_interleave(n, dim=0)
    ext_attn[:, :L] = attn.repeat_interleave(n, dim=0)
    for j, tail in enumerate(tails):
        rows = torch.arange(j, b * n, n, device=device)
        ext_ids[rows, L: L + len(tail)] = torch.tensor(tail, dtype=input_ids.dtype, device=device)
        ext_attn[rows, L: L + len(tail)] = 1
    ext: dict = {}
    for k, v in batch.items():
        if k in _BATCH_META_KEYS:
            continue
        if torch.is_tensor(v) and v.dim() >= 1 and v.shape[0] == b:
            ext[k] = v.repeat_interleave(n, dim=0)
        elif isinstance(v, list) and len(v) == b:
            ext[k] = [x for x in v for _ in range(n)]
        else:
            ext[k] = v
    ext["input_ids"], ext["attention_mask"] = ext_ids, ext_attn
    logits = oracle(ext, inject=inject).logits
    start = L + len(pre)
    lp = torch.log_softmax(logits[:, start - 1: start - 1 + o_max].float(), dim=-1)
    target = torch.zeros((n, o_max), dtype=torch.long, device=device)
    mask = torch.zeros((n, o_max), dtype=torch.bool, device=device)
    for j, ids in enumerate(opt_ids):
        target[j, : len(ids)] = torch.tensor(ids, device=device)
        mask[j, : len(ids)] = True
    target = target.repeat(b, 1)   # row order i*n + j (options listed per example)
    mask = mask.repeat(b, 1)
    tok_lp = lp.gather(-1, target.unsqueeze(-1)).squeeze(-1)
    return (tok_lp * mask).sum(dim=-1).view(b, n)


def distribution_loss(scores: torch.Tensor, gold: torch.Tensor, kind: str = "kl"
                      ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Distance between the predicted distribution p = softmax(scores) and the gold distribution g.

    kind=kl : KL(g||p) = -sum g log p - H(g) (same gradient as soft CE; 0 when equal)
    kind=jsd: Jensen-Shannon divergence (base 2, in [0, 1])
    Returns (batch-mean loss, per-example metrics {kl, jsd, argmax_correct, mae_p, loss}).
    """
    if kind not in DIST_LOSSES:
        raise ValueError(f"distribution loss must be one of {DIST_LOSSES}: {kind!r}")
    eps = 1e-12
    logp = torch.log_softmax(scores.float(), dim=-1)
    g = gold.float().clamp(min=0.0)
    g = g / g.sum(dim=-1, keepdim=True).clamp(min=eps)
    ce = -(g * logp).sum(dim=-1)
    ent = -(g * torch.log(g.clamp(min=eps))).sum(dim=-1)
    kl = ce - ent
    p = logp.exp()
    m = 0.5 * (p + g)
    jsd = (0.5 * (g * (torch.log(g.clamp(min=eps)) - torch.log(m.clamp(min=eps)))).sum(dim=-1)
           + 0.5 * (p * (logp - torch.log(m.clamp(min=eps)))).sum(dim=-1)) / math.log(2.0)
    gmax = g.max(dim=-1, keepdim=True).values
    top = p.argmax(dim=-1, keepdim=True)
    argmax_correct = (g.gather(-1, top) >= gmax - 1e-9).squeeze(-1).float()
    mae_p = (p - g).abs().mean(dim=-1)
    per = kl if kind == "kl" else jsd
    return per.mean(), {"loss": per.detach(), "kl": kl.detach(), "jsd": jsd.detach(),
                        "argmax_correct": argmax_correct, "mae_p": mae_p.detach()}


def batch_loss(oracle, batch: dict, kind: str = "kl") -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Batch loss and per-example metrics (branching on loss_type). ce is the per-example mean CE over answer tokens."""
    if batch["loss_type"] == "ce":
        out = oracle(batch)
        per = _per_example_loss(out.logits, batch["labels"]).float()
        return per.mean(), {"loss": per.detach()}
    scores = option_scores(oracle, batch, batch["options"], batch["prefix"])
    return distribution_loss(scores, batch["gold"], kind)


def _mean(values: list[float]) -> float | None:
    return (sum(values) / len(values)) if values else None


def _fmt(v: float | None) -> str:
    return "-" if v is None else f"{v:.4f}"


def _round(v: float | None, nd: int = 5):
    return "" if v is None else round(v, nd)


# ---- validation -------------------------------------------------------------------------------


@torch.no_grad()
def validation_metrics(accelerator, oracle, loader, kind: str = "kl") -> dict[str, float]:
    """Validation-set metrics (aggregated per example, gathered in distributed runs). {} if empty."""
    was_training = oracle.training
    oracle.eval()
    unwrapped = accelerator.unwrap_model(oracle)
    rows: list[torch.Tensor] = []
    try:
        for batch in loader:
            if batch.get("empty"):
                continue
            _, per = batch_loss(oracle, batch, kind)
            n = per["loss"].shape[0]
            is_dist = float(batch["loss_type"] == "dist")
            fill = lambda k: per[k].float() if k in per else torch.full((n,), float("nan"),  # noqa: E731
                                                                          device=per["loss"].device)
            table = torch.stack([per["loss"].float(), fill("kl"), fill("jsd"),
                                 fill("argmax_correct"), fill("mae_p"),
                                 torch.full((n,), is_dist, device=per["loss"].device)], dim=1)
            rows.append(accelerator.gather_for_metrics(table).cpu())
    finally:
        if was_training:
            oracle.train()
        unwrapped.clear_injection()
    if not rows:
        return {}
    t = torch.cat(rows, dim=0)
    is_dist = t[:, 5] > 0.5
    out: dict[str, float] = {"val_loss": float(t[:, 0].mean()), "val_n": int(t.shape[0]),
                             "val_n_ce": int((~is_dist).sum()), "val_n_dist": int(is_dist.sum())}
    if bool((~is_dist).any()):
        out["val_loss_ce"] = float(t[~is_dist, 0].mean())
    if bool(is_dist.any()):
        d = t[is_dist]
        out.update({"val_loss_dist": float(d[:, 0].mean()), "val_kl": float(d[:, 1].mean()),
                    "val_jsd": float(d[:, 2].mean()), "val_argmax_correct": float(d[:, 3].mean()),
                    "val_mae_p": float(d[:, 4].mean())})
    return out


# ---- replay (mixing in T1/T2 training data) ---------------------------------------------------


def load_replay_dataset(cfg: Config, selector: ActivationSelector, limit: int, seed: int
                        ) -> Dataset | None:
    """Take `limit` T1/T2 examples (deterministically) from `<derived_root>/dataset/train.jsonl`."""
    path = Path(cfg.derived_root) / "dataset" / "train.jsonl"
    if not path.exists():
        logger.warning("no training data for replay: %s (continuing without replay)", path)
        return None
    records = read_jsonl(path)
    if limit and len(records) > limit:
        records = sorted(records, key=lambda r: (stable_fraction(r["id"], seed), r["id"]))[:limit]
    ds = OracleQADataset(records, cfg.data_root, selector,
                         token_k_range=cfg.training.token_sampling.k_range(), seed=seed)
    if len(ds) == 0:
        logger.warning("replay training data does not match the selector (continuing without replay)")
        return None
    return _LossTagged(ds, "ce")


def _read_selector(ckpt: str | Path) -> dict:
    import json

    with open(Path(ckpt) / "oracle_config.json", encoding="utf-8") as f:
        return dict(json.load(f).get("selector", {}))


# ---- training loop ----------------------------------------------------------------------------


def finetune_oracle(
    cfg: Config,
    fcfg: FewShotTrainConfig,
    *,
    init_checkpoint: str | Path,
    train_dataset,
    val_dataset=None,
    run_name: str,
    task: str,
    description: str = "",
    dist_loss: str = "kl",
    system_prompt: str | None = None,
    max_steps: int | None = None,
    notes: dict[str, str] | None = None,
    settings: dict | None = None,
    extra_config: dict | None = None,
    after_training=None,
) -> Path | None:
    """Run few-shot finetuning from a base checkpoint; returns the run dir (on the main process).

    train_dataset / val_dataset are Datasets with `groups()` (group name -> index list) that return
    examples with `loss`. `after_training(oracle, run)` is called on the main process after the
    final checkpoint is saved and before the summary is generated (e.g. to record generated samples).
    """
    from accelerate import Accelerator

    init_checkpoint = Path(init_checkpoint)
    selector_dict = _read_selector(init_checkpoint)
    selector = ActivationSelector(
        layers=list(selector_dict.get("layers", cfg.training.selector.layers)),
        step_indices=list(selector_dict.get("step_indices", cfg.training.selector.step_indices)),
        stream_mode=selector_dict.get("stream_mode", cfg.training.selector.stream_mode),
    )
    world = int(os.environ.get("WORLD_SIZE", "1") or 1)
    accum_steps = fcfg.accumulation_steps(world)
    accelerator = Accelerator(gradient_accumulation_steps=accum_steps,
                              mixed_precision="bf16" if torch.cuda.is_available() else "no")
    is_main = accelerator.is_main_process
    if accelerator.num_processes != world:
        raise RuntimeError(f"process count mismatch (WORLD_SIZE={world} / "
                           f"accelerate={accelerator.num_processes})")

    n_train = len(train_dataset)
    if n_train == 0:
        raise RuntimeError("no training examples for finetuning")
    max_steps = fcfg.steps_for(n_train, max_steps)

    run: ExperimentRun | None = None
    wb = WandbLogger()
    if is_main:
        run = ExperimentRun(name=run_name, config=cfg.to_dict(), results_root=cfg.results_root,
                            description=description)
        wb = WandbLogger.start(
            cfg.training.wandb, run_name=run.dir.name, run_dir=run.dir,
            config={**cfg.to_dict(), "_finetune": {"task": task, "init_checkpoint": str(init_checkpoint),
                                                  **vars(fcfg)}},
            group=fcfg.wandb_group or f"{cfg.run_name}_ft", notes=description,
            tags=[f"finetune:{task}", f"stream:{selector.stream_mode}"],
        )
        wb.define_metrics()
        if wb.url:
            run.add_note("wandb", wb.url)
        run.add_note("base checkpoint", str(init_checkpoint))
        run.add_note("selector", str(selector))
        run.add_note("training examples", str(n_train))
        for k, v in (notes or {}).items():
            run.add_note(k, v)

    logger.info("Loading base checkpoint (trainable): %s", init_checkpoint)
    oracle = DiffusionOracle.load_checkpoint(
        init_checkpoint, cfg.training.decoder_model_id, trainable=True,
        gradient_checkpointing=fcfg.gradient_checkpointing)
    # even for token-mask checkpoints, no masking during finetuning by default (mask_ratio sets a fixed ratio)
    oracle.set_mask_ratio(fcfg.mask_ratio)
    if fcfg.freeze == "adapter":
        for p in oracle.adapter.parameters():
            p.requires_grad_(False)
    elif fcfg.freeze == "lora":
        adapter_ids = {id(p) for p in oracle.adapter.parameters()}
        if oracle.masker is not None:
            adapter_ids |= {id(p) for p in oracle.masker.parameters()}
        for p in oracle.parameters():
            if id(p) not in adapter_ids:
                p.requires_grad_(False)

    # ---- data ----
    groups = {f"task/{k}": list(v) for k, v in train_dataset.groups().items()}
    dataset: Dataset = train_dataset
    weights: dict[str, float] | None = None
    replay_note = "none"
    if fcfg.replay_ratio > 0:
        replay = load_replay_dataset(cfg, selector, fcfg.replay_examples, fcfg.seed)
        if replay is not None:
            dataset = ConcatDataset([train_dataset, replay])
            groups["replay"] = list(range(n_train, n_train + len(replay)))
            total = sum(len(v) for k, v in groups.items() if k != "replay")
            weights = {k: (1.0 - fcfg.replay_ratio) * len(v) / total
                       for k, v in groups.items() if k != "replay"}
            weights["replay"] = fcfg.replay_ratio
            replay_note = f"{len(replay)} T1/T2 training examples mixed in at ratio {fcfg.replay_ratio}"
    collator = FewShotCollator(oracle.make_collator(for_training=True),
                               oracle.make_collator(for_training=False, system_prompt=system_prompt))
    sampler = GroupedBatchSampler(groups, fcfg.micro_batch_size,
                                  num_batches=max(1, max_steps * accum_steps), weights=weights,
                                  seed=fcfg.seed)
    loader = DataLoader(dataset, batch_sampler=sampler, collate_fn=collator,
                        num_workers=fcfg.num_workers, pin_memory=torch.cuda.is_available(),
                        persistent_workers=fcfg.num_workers > 0,
                        prefetch_factor=4 if fcfg.num_workers > 0 else None)
    val_loader = None
    if val_dataset is not None and len(val_dataset) > 0 and fcfg.val_every_steps > 0:
        val_groups = val_dataset.groups()
        if fcfg.val_examples is not None:
            # subsample deterministically across groups (proportionally from the head of each group)
            total = sum(len(v) for v in val_groups.values())
            if total > fcfg.val_examples:
                kept: dict[str, list[int]] = {}
                for k in sorted(val_groups):
                    share = max(1, int(fcfg.val_examples * len(val_groups[k]) / total))
                    kept[k] = list(val_groups[k])[:share]
                val_groups = kept
        val_workers = min(2, fcfg.num_workers)
        val_loader = DataLoader(val_dataset,
                                batch_sampler=sequential_group_batches(val_groups, fcfg.micro_batch_size),
                                collate_fn=collator, num_workers=val_workers,
                                pin_memory=torch.cuda.is_available(),
                                persistent_workers=val_workers > 0)
        n_val = sum(len(v) for v in val_groups.values())
    else:
        n_val = 0
    if is_main:
        run.add_note("replay", replay_note)
        run.add_note("validation data", f"{n_val} examples (every {fcfg.val_every_steps} steps)" if val_loader else "none")
        run.add_note("frozen", fcfg.freeze or "none (adapter + LoRA)")
        run.add_note("token mask", f"fixed ratio {fcfg.mask_ratio}" if (oracle.masker is not None
                                                               and fcfg.mask_ratio > 0)
                     else "disabled")

    # ---- optimizer (two groups: adapter / LoRA) ----
    adapter_params = [p for p in oracle.adapter.parameters() if p.requires_grad]
    if oracle.masker is not None:
        adapter_params += [p for p in oracle.masker.parameters() if p.requires_grad]
    adapter_ids = {id(p) for p in adapter_params}
    lora_params = [p for p in oracle.parameters() if p.requires_grad and id(p) not in adapter_ids]
    params = adapter_params + lora_params
    if not params:
        raise RuntimeError("no trainable parameters (check the freeze setting)")
    n_trainable = sum(p.numel() for p in params)
    adapter_lr = fcfg.adapter_lr if fcfg.adapter_lr is not None else fcfg.lr
    logger.info("Trainable: %.1fM (adapter %.1fM lr=%.1e / LoRA %.1fM lr=%.1e) steps=%d accum=%d",
                n_trainable / 1e6, sum(p.numel() for p in adapter_params) / 1e6, adapter_lr,
                sum(p.numel() for p in lora_params) / 1e6, fcfg.lr, max_steps, accum_steps)
    param_groups = [g for g in ({"params": adapter_params, "lr": adapter_lr},
                                {"params": lora_params, "lr": fcfg.lr}) if g["params"]]
    optimizer = torch.optim.AdamW(param_groups, lr=fcfg.lr, weight_decay=fcfg.weight_decay)
    warm = int(max_steps * fcfg.warmup_ratio)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, [cosine_warmup_lambda(warm, max_steps)] * len(param_groups))

    oracle, optimizer, loader, scheduler = accelerator.prepare(oracle, optimizer, loader, scheduler)
    if val_loader is not None:
        val_loader = accelerator.prepare(val_loader)
    unwrapped = accelerator.unwrap_model(oracle)
    oracle.train()

    def _save(name: str, step: int) -> None:
        unwrapped.save_checkpoint(run.checkpoints_dir / name, extra_config={
            "selector": vars(selector), "step": step, "init_checkpoint": str(init_checkpoint),
            "finetune": task, **(extra_config or {})})

    # ---- loop ----
    step = 0
    grad_checked = False
    losses: list[dict] = []
    val_history: list[dict] = []
    best_val: float | None = None
    best_step = 0
    stale = 0            # consecutive validations without a new best loss (for early stopping)
    stop_reason = ""
    micro: list[dict[str, torch.Tensor]] = []
    t0 = time.time()

    def _run_validation(step: int) -> bool:
        """Run one validation. Returns True if early stopping should stop training."""
        nonlocal best_val, best_step, stale, stop_reason
        metrics = validation_metrics(accelerator, oracle, val_loader, dist_loss)
        if not metrics:
            return False
        improved = best_val is None or metrics["val_loss"] < best_val
        if improved:
            best_val, best_step, stale = metrics["val_loss"], step, 0
        else:
            stale += 1
        stop = bool(fcfg.early_stopping_patience and stale >= fcfg.early_stopping_patience)
        if stop:
            stop_reason = (f"early stopping: validation loss did not improve on the best (step {best_step}, "
                           f"{best_val:.4f}) for {stale} consecutive validations")
        if not is_main:
            return stop
        row = {"step": step, **{k: (_round(v) if isinstance(v, float) else v)
                                for k, v in metrics.items()}}
        val_history.append(row)
        run.log_metric({c: row.get(c, "") for c in VAL_COLUMNS}, filename="val_metrics.csv")
        wb.log({f"val/{k}": v for k, v in metrics.items()}, step=step)
        logger.info("step %d/%d val_loss=%s (kl=%s jsd=%s argmax=%s mae_p=%s ce=%s, n=%d)",
                    step, max_steps, _fmt(metrics.get("val_loss")), _fmt(metrics.get("val_kl")),
                    _fmt(metrics.get("val_jsd")), _fmt(metrics.get("val_argmax_correct")),
                    _fmt(metrics.get("val_mae_p")), _fmt(metrics.get("val_loss_ce")),
                    metrics["val_n"])
        if fcfg.save_best and improved:
            _save("best", step)
        if stop:
            logger.info("%s -> stopping training", stop_reason)
        return stop

    try:
        if val_loader is not None:
            _run_validation(0)   # record the value before finetuning (base checkpoint) as the curve's start
        while step < max_steps and not stop_reason:
            for batch in loader:
                if step >= max_steps:
                    break
                if batch.get("empty"):
                    logger.warning("skipped a batch that became empty (non-finite activations, etc.)")
                    continue
                with accelerator.accumulate(oracle):
                    loss, per = batch_loss(oracle, batch, dist_loss)
                    accelerator.backward(loss)
                    micro.append({"type": batch["loss_type"], **{k: v.float().mean().detach()
                                                                  for k, v in per.items()}})
                    if accelerator.sync_gradients:
                        if not grad_checked:
                            grads = [p.grad for p in params if p.grad is not None]
                            assert grads and all(torch.isfinite(g).all() for g in grads), \
                                "trainable parameters did not receive finite gradients"
                            grad_checked = True
                            logger.info("Gradient check OK (%d tensors)", len(grads))
                        accelerator.clip_grad_norm_(params, 1.0)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()
                if accelerator.sync_gradients:
                    step += 1
                    agg: dict[str, float | None] = {}
                    for key in ("loss", "kl", "jsd", "argmax_correct", "mae_p"):
                        vals = [m[key] for m in micro if key in m]
                        agg[key] = float(torch.stack(vals).mean()) if vals else None
                    for kind in ("ce", "dist"):
                        vals = [m["loss"] for m in micro if m["type"] == kind]
                        agg[f"loss_{kind}"] = float(torch.stack(vals).mean()) if vals else None
                    micro.clear()
                    if step % fcfg.log_every_steps == 0 or step == max_steps:
                        loss_val = accelerator.gather(torch.tensor(agg["loss"], device=accelerator.device)
                                                      ).mean().item()
                        if is_main:
                            elapsed = time.time() - t0
                            lrs = scheduler.get_last_lr()
                            lr_adapter = lrs[0] if adapter_params else None
                            lr_lora = lrs[-1] if lora_params else None
                            row = {"step": step, "loss": round(loss_val, 5),
                                   "loss_ce": _round(agg["loss_ce"]), "loss_dist": _round(agg["loss_dist"]),
                                   "kl": _round(agg["kl"]), "jsd": _round(agg["jsd"]),
                                   "argmax_correct": _round(agg["argmax_correct"]),
                                   "mae_p": _round(agg["mae_p"]),
                                   "lr": _round(lr_lora, 10), "lr_adapter": _round(lr_adapter, 10),
                                   "elapsed_sec": round(elapsed, 1)}
                            losses.append(row)
                            run.log_metric(row)
                            wb.log({f"train/{k}": v for k, v in row.items()
                                    if k not in ("step",) and v != ""}, step=step)
                            logger.info("step %d/%d loss=%.4f kl=%s jsd=%s argmax=%s ce=%s %.1fs",
                                        step, max_steps, loss_val, _fmt(agg["kl"]), _fmt(agg["jsd"]),
                                        _fmt(agg["argmax_correct"]), _fmt(agg["loss_ce"]), elapsed)
                    if fcfg.save_every_steps and step % fcfg.save_every_steps == 0 and is_main:
                        _save(f"step{step}", step)
                    if val_loader is not None and (step % fcfg.val_every_steps == 0
                                                   or step >= max_steps):
                        if _run_validation(step):
                            break
    except BaseException:
        wb.finish(exit_code=1)
        raise

    accelerator.wait_for_everyone()
    if not is_main:
        return None
    _save("final", step)
    if after_training is not None:
        unwrapped.eval()
        after_training(unwrapped, run)

    # ---- plots / tables ----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if losses or val_history:
        fig, ax = plt.subplots(figsize=(6, 3.5))
        if losses:
            ax.plot([r["step"] for r in losses], [r["loss"] for r in losses], label="train")
        if val_history:
            ax.plot([r["step"] for r in val_history], [r["val_loss"] for r in val_history],
                    marker="o", label="validation (held-out)")
        ax.set_xlabel("step")
        ax.set_ylabel(f"loss ({dist_loss} / ce)")
        ax.set_title(f"few-shot finetune loss ({run_name})")
        ax.legend()
        wb.log_image("plots/loss_curve", run.save_plot(fig, "loss_curve", "Training and validation loss"),
                     "Training and validation loss")
    dist_keys = [k for k in ("val_kl", "val_jsd", "val_argmax_correct", "val_mae_p")
                 if any(r.get(k) not in ("", None) for r in val_history)]
    if dist_keys:
        fig, ax = plt.subplots(figsize=(6, 3.5))
        for key in dist_keys:
            rows = [r for r in val_history if r.get(key) not in ("", None)]
            ax.plot([r["step"] for r in rows], [r[key] for r in rows], marker="o",
                    label=key.replace("val_", ""))
        ax.set_xlabel("step")
        ax.set_title(f"validation distribution metrics ({run_name})")
        ax.legend()
        wb.log_image("plots/val_dist_metrics", run.save_plot(fig, "val_dist_metrics",
                                                              "Validation distribution metrics (kl / jsd / argmax / mae_p)"),
                     "Validation distribution metrics")
    epochs = step * fcfg.effective_batch_size / max(1, n_train)
    result = {"steps": step, "planned_steps": max_steps, "epochs": round(epochs, 2),
              "train_examples": n_train, "val_examples": n_val,
              "trainable_params_M": round(n_trainable / 1e6, 2),
              "final_loss": losses[-1]["loss"] if losses else "-",
              "min_loss": min(r["loss"] for r in losses) if losses else "-"}
    if val_history:
        first, last = val_history[0], val_history[-1]
        result.update({"val_loss_before": first["val_loss"], "val_loss_final": last["val_loss"],
                       "val_loss_best": min(r["val_loss"] for r in val_history),
                       "val_loss_best_step": best_step,
                       "val_loss_best_epochs": round(best_step * fcfg.effective_batch_size
                                                     / max(1, n_train), 2)})
        for key in ("val_kl", "val_jsd", "val_argmax_correct", "val_mae_p", "val_loss_ce"):
            if first.get(key) not in ("", None):
                result[f"{key}_before"] = first[key]
                result[f"{key}_final"] = last.get(key, "")
    run.add_result_table("Training results", [result])
    run.add_note("epochs",
                 f"{epochs:.2f} ({step} steps x effective batch {fcfg.effective_batch_size} / {n_train} training examples)"
                 + (f". Best validation loss at step {best_step}"
                    f" ({best_step * fcfg.effective_batch_size / max(1, n_train):.2f} epochs, "
                    f"checkpoints/best)" if val_history else ""))
    run.add_note("stop reason", stop_reason or f"completed the planned {max_steps} steps")
    wb.summary({k: v for k, v in result.items() if v != "-"})
    if val_history:
        run.add_result_table("Validation metrics (per step; step 0 = base checkpoint)",
                             [{c: r.get(c, "-") for c in VAL_COLUMNS} for r in val_history])
    run.finalize(settings={
        "task": task, "init_checkpoint": str(init_checkpoint), "decoder": cfg.training.decoder_model_id,
        "selector_layers": selector.layers, "selector_steps": selector.step_indices,
        "stream_mode": selector.stream_mode, "dist_loss": dist_loss if task == "t3" else "-",
        "system_prompt": system_prompt, "lr": fcfg.lr, "adapter_lr": adapter_lr,
        "freeze": fcfg.freeze, "effective_batch": fcfg.effective_batch_size,
        "micro_batch": fcfg.micro_batch_size, "grad_accum_steps": accum_steps,
        "max_steps": max_steps, "warmup_ratio": fcfg.warmup_ratio, "replay_ratio": fcfg.replay_ratio,
        "early_stopping_patience": fcfg.early_stopping_patience or "disabled",
        "mask_ratio": fcfg.mask_ratio, "val_fraction": fcfg.val_fraction,
        "val_every_steps": fcfg.val_every_steps, "save_best": fcfg.save_best,
        **(settings or {}),
    })
    wb.summary({"run_dir": str(run.dir), "steps": step})
    wb.finish()
    logger.info("finetuning done -> %s", run.dir)
    return run.dir


__all__ = ["FewShotCollator", "GroupedBatchSampler", "batch_loss", "distribution_loss",
           "finetune_oracle", "option_scores", "sequential_group_batches", "split_keys",
           "stable_fraction", "validation_metrics"]
