"""Steering training loop (method A: LoRA / method B: steering vector).

One step:
  seed -> x_0 -> ODE prefix (no_grad; with `prefix: live` the current steering is applied) -> x_t (t = read-out step)
  -> cond-only partial forward (A: gradients through LoRA / B: gradients through blocks after adding delta)
  -> read-layer activations -> frozen-AO loss (`AoScorer`) (+ A: activation preservation term on retain prompts)
  -> update (B is projected)

The diffusion side is wrapped in `DiffusionBackend` (pipe, sigma schedule, embeddings, initial latents); tests run
the same loop with a fake pipe around a tiny transformer.
"""
from __future__ import annotations

import dataclasses
import json
import logging
import math
import random
import time
from pathlib import Path

import torch

from ..activations.sampler import (
    detach_text_encoders, encode_prompts_cpu, initial_latents, schedule_sigmas,
)
from ..config import Config, SteeringConfig
from ..io_retry import retry_write
from ..reporting import ExperimentRun
from ..train.wandb_logger import WandbLogger
from .forward import SteerController, VectorInjector, batch_embeds, denoise, read_activations
from .lora import add_steer_lora, lora_param_count, remove_steer_lora, save_steer_lora
from .objective import AoScorer
from .tasks import SteeringTask, steer_seed
from .vector import SteeringVector, difference_of_means, measure_scale

logger = logging.getLogger(__name__)

RUN_INFO = "steering_run.json"
TRAIN_COLUMNS = ("step", "loss", "loss_ao", "loss_retain", "p_target", "rel_norm", "grad_norm", "lr",
                 "elapsed_sec")


# ---- diffusion side ----------------------------------------------------------------------------


class DiffusionBackend:
    """Bundles the pipe (transformer / scheduler / vae), sigma schedule, embeddings and initial latents."""

    def __init__(self, pipe, sigmas: torch.Tensor, guidance_scale: float, resolution: int, device: str,
                 embeds: dict[str, tuple] | None = None) -> None:
        self.pipe = pipe
        self.sigmas = sigmas
        self.guidance_scale = float(guidance_scale)
        self.resolution = int(resolution)
        self.device = device
        self.dtype = pipe.transformer.dtype
        self._embeds: dict[str, tuple] = dict(embeds or {})

    @classmethod
    def from_pipe(cls, pipe, cfg: Config, texts: list[str], device: str) -> "DiffusionBackend":
        """Compute all prompt embeddings on CPU, then offload the text encoders (saves VRAM)."""
        sigmas = schedule_sigmas(pipe, cfg.diffusion.num_inference_steps, device, cfg.diffusion.resolution)
        seq_len = (cfg.diffusion.max_text_sequence_length if cfg.diffusion.is_flux2
                   else cfg.diffusion.max_t5_sequence_length)
        embeds = dict(zip(texts, encode_prompts_cpu(pipe, texts, device, seq_len)))
        detach_text_encoders(pipe)
        return cls(pipe, sigmas, cfg.diffusion.guidance_scale, cfg.diffusion.resolution, device, embeds)

    @property
    def transformer(self):
        return self.pipe.transformer

    @property
    def do_cfg(self) -> bool:
        return self.guidance_scale > 1.0

    def has(self, text: str) -> bool:
        return text in self._embeds

    def embeds_for(self, texts: list[str]) -> tuple:
        missing = [t for t in texts if t not in self._embeds]
        if missing:
            raise KeyError(f"prompts without precomputed embeddings: {missing[:3]}")
        return batch_embeds([tuple(x.to(self.device) for x in self._embeds[t]) for t in texts])

    def initial(self, seeds: list[int]) -> torch.Tensor:
        return torch.cat([initial_latents(self.pipe, s, self.resolution, self.device, self.dtype)
                          for s in seeds])

    def prefix(self, x0: torch.Tensor, embeds: tuple, end: int,
               controller: SteerController | None = None) -> torch.Tensor:
        return denoise(self.pipe, x0, self.sigmas, embeds, self.guidance_scale, 0, end, controller=controller)


# ---- training ------------------------------------------------------------------------------------


@dataclasses.dataclass
class SteerSetup:
    """Trainable object (LoRA or delta) for one task plus its inference-time controller."""
    method: str
    params: list[torch.nn.Parameter]
    controller: SteerController
    vector: SteeringVector | None = None
    injector: VectorInjector | None = None
    inject_layer: int | None = None
    inject_stream: str = "img"
    max_block: int | None = None

    def close(self, transformer) -> None:
        if self.injector is not None:
            self.injector.close()
        if self.method == "lora":
            remove_steer_lora(transformer)


def resolve_layers(scfg: SteeringConfig, selector: dict) -> tuple[list[int], int]:
    """Determine (read_layers, step) from the config and the checkpoint's selector."""
    layers = list(scfg.read_layers) if scfg.read_layers else [int(x) for x in selector.get("layers", [])]
    if not layers:
        raise ValueError("cannot determine read_layers (checkpoint selector.layers is empty)")
    ck_layers = [int(x) for x in selector.get("layers", layers)]
    bad = [l for l in layers if l not in ck_layers]
    if bad:
        raise ValueError(f"read_layers {bad} not in checkpoint selector.layers {ck_layers}")
    if scfg.step is not None:
        step = int(scfg.step)
    else:
        steps = [int(s) for s in selector.get("step_indices", [])]
        if len(steps) != 1:
            raise ValueError(f"checkpoint step_indices {steps} is not a single step; set steering.step")
        step = steps[0]
    return sorted(layers), step


def _warmup_lambda(warm: int):
    def f(s: int) -> float:
        return min(1.0, (s + 1) / warm) if warm > 0 else 1.0
    return f


def _sigma_at(backend: DiffusionBackend, step: int) -> float:
    return float(backend.sigmas[step])


def _cache_base(backend: DiffusionBackend, items, seeds: list[int], step: int, read_layers: list[int],
                stream: str) -> tuple[torch.Tensor, dict[int, torch.Tensor]]:
    """Unsteered prefix and activations (CPU bf16), used for retain / scale / dom."""
    texts = [it.prompt for it in items]
    emb = backend.embeds_for(texts)
    x_t = backend.prefix(backend.initial(seeds), emb, step, controller=None)
    acts = read_activations(backend.pipe, x_t, backend.sigmas[step], emb, read_layers, mode="none")
    return x_t.detach().cpu(), {l: acts[l][stream].detach().to("cpu", torch.bfloat16) for l in read_layers}


def build_setup(backend: DiffusionBackend, scfg: SteeringConfig, method: str, read_layers: list[int],
                loss_layers: list[int], step: int, task: SteeringTask, seed: int) -> SteerSetup:
    tr = backend.transformer
    if method == "lora":
        max_block = scfg.lora.max_block if scfg.lora.max_block is not None else max(read_layers)
        if max_block < max(loss_layers):
            raise ValueError(f"steering.lora.max_block {max_block} is before the last loss block {max(loss_layers)}")
        params = add_steer_lora(tr, scfg.lora.r, scfg.lora.alpha, scfg.lora.dropout, scfg.lora.target_modules,
                                max_block)
        controller = SteerController(scfg.apply_steps, transformer=tr, lora=True)
        controller.before_step(None)
        return SteerSetup("lora", params, controller, max_block=max_block)
    layer = scfg.vector.inject_layer if scfg.vector.inject_layer is not None else min(read_layers)
    if layer > min(loss_layers):
        raise ValueError(f"steering.vector.inject_layer {layer} must be <= the first loss block {min(loss_layers)}"
                         " (read layers before it are not affected by delta)")
    stream = scfg.vector.inject_stream
    # delta scale = mean token norm at the inject layer (measured on a few training-prompt samples)
    items = task.train_prompts[: min(4, len(task.train_prompts))]
    seeds = [steer_seed(task.name, "scale", i, 0, str(seed)) for i in range(len(items))]
    _, base = _cache_base(backend, items, seeds, step, [layer], stream)
    ref = base[layer]
    n_tokens = ref.shape[1] if scfg.vector.per_token else None
    vec = SteeringVector(ref.shape[-1], n_tokens, measure_scale(ref), scfg.vector.max_rel_norm, layer, stream
                         ).to(backend.device)
    injector = VectorInjector(tr, layer, stream, do_cfg=backend.do_cfg,
                              apply_to_uncond=scfg.vector.apply_to_uncond)
    controller = SteerController(scfg.apply_steps, injector=injector)
    return SteerSetup("vector", [vec.u], controller, vector=vec, injector=injector, inject_layer=layer,
                      inject_stream=stream)


def train_steering(
    backend: DiffusionBackend,
    scorer: AoScorer,
    task: SteeringTask,
    cfg: Config,
    *,
    method: str,
    read_layers: list[int],
    step: int,
    run: ExperimentRun,
    ao_checkpoint: str,
    ao_variant: str = "trained",
    max_steps: int | None = None,
    controls_seeds: int = 2,
) -> Path:
    """Train steering for one task and write checkpoints, metrics, plots and summary to the run dir."""
    scfg = cfg.steering
    tcfg = scfg.train
    tr = backend.transformer
    device = backend.device
    loss_kind = task.loss or tcfg.loss
    loss_layers = sorted(tcfg.loss_layers) if tcfg.loss_layers else list(read_layers)
    bad = [l for l in loss_layers if l not in read_layers]
    if bad:
        raise ValueError(f"steering.train.loss_layers {bad} not in read_layers {read_layers}")
    max_steps = int(max_steps or tcfg.max_steps)
    sigma = _sigma_at(backend, step)
    rng = random.Random(f"steer/{task.name}/{tcfg.seed}")
    stream = scorer.stream

    setup = build_setup(backend, scfg, method, read_layers, loss_layers, step, task, tcfg.seed)
    n_params = sum(p.numel() for p in setup.params)
    lr = tcfg.lora_lr if method == "lora" else tcfg.vector_lr
    optimizer = (torch.optim.AdamW(setup.params, lr=lr, weight_decay=0.0) if method == "lora"
                 else torch.optim.Adam(setup.params, lr=lr))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _warmup_lambda(int(max_steps * tcfg.warmup_ratio)))

    # retain (method A): cache base x_t and activations
    retain_x: torch.Tensor | None = None
    retain_acts: dict[int, torch.Tensor] | None = None
    retain_items: list = []
    if method == "lora" and tcfg.retain_weight > 0 and task.retain_prompts:
        pool = task.retain_prompts
        retain_items = [pool[i % len(pool)] for i in range(min(tcfg.retain_pairs, max(len(pool), 1) * 4))]
        seeds = [steer_seed(task.name, "retain_train", i, 0, str(tcfg.seed)) for i in range(len(retain_items))]
        retain_x, retain_acts = _cache_base(backend, retain_items, seeds, step, loss_layers, stream)
        logger.info("retain: cached base activations for %d pairs", len(retain_items))

    wb = WandbLogger.start(
        cfg.training.wandb, run_name=run.dir.name, run_dir=run.dir,
        config={**cfg.to_dict(), "_steering": {"task": task.name, "method": method, "ao_variant": ao_variant,
                                                "ao_checkpoint": ao_checkpoint}},
        group=tcfg.wandb_group or f"{cfg.run_name}_steer", notes=run.description,
        tags=[f"steer:{method}", f"task:{task.name}"])
    wb.define_metrics()
    if wb.url:
        run.add_note("wandb", wb.url)
    run.add_note("AO checkpoint", f"{ao_checkpoint} ({ao_variant})")
    run.add_note("read layers / step", f"{read_layers} / step {step} (sigma={sigma:.3f}), loss layers {loss_layers}")
    run.add_note("trainable", f"{method}: {n_params / 1e6:.2f}M parameters"
                 + (f" (LoRA r={scfg.lora.r} blocks 0..{setup.max_block})" if method == "lora"
                    else f" (delta: inject block {setup.inject_layer} {setup.inject_stream}, "
                         f"per_token={scfg.vector.per_token}, scale={float(setup.vector.scale):.2f})"))
    run.add_note("loss", f"{loss_kind}: question {task.question!r} -> "
                 + (f"answers {task.targets or [task.target]} (teacher-forced CE)" if loss_kind == "ce"
                    else f"target {task.target!r} (softmax over options {task.options})"))
    run.add_note("training prompts", f"{len(task.train_prompts)} x a new seed every step, "
                                     f"micro batch {tcfg.micro_batch_size}, prefix={tcfg.prefix}")
    run.add_note("retain", f"{len(retain_items)} pairs (weight {tcfg.retain_weight})" if retain_items else "none")

    rows: list[dict] = []
    t0 = time.time()
    grad_checked = False
    p_first: dict[int, float] | None = None
    p_last: dict[int, float] | None = None

    def _acts_for(x_t: torch.Tensor, emb: tuple, layers: list[int]) -> dict[int, torch.Tensor]:
        if method == "lora":
            # Recomputation in backward (checkpointing) must run blocks in the same state, so keep the
            # adapter enabled until backward (the prefix controller toggles it per step)
            tr.enable_adapters()
            acts = read_activations(backend.pipe, x_t, backend.sigmas[step], emb, layers, mode="lora",
                                    use_checkpoint=tcfg.gradient_checkpointing)
        else:
            acts = read_activations(backend.pipe, x_t, backend.sigmas[step], emb, layers, mode="vector",
                                    inject=(setup.inject_layer, setup.inject_stream, setup.vector.delta()),
                                    use_checkpoint=tcfg.gradient_checkpointing)
        return {l: acts[l][stream] for l in layers}

    try:
        for it in range(max_steps):
            items = [task.train_prompts[rng.randrange(len(task.train_prompts))]
                     for _ in range(tcfg.micro_batch_size)]
            seeds = [steer_seed(task.name, "train", it, k, str(tcfg.seed)) for k in range(len(items))]
            emb = backend.embeds_for([x.prompt for x in items])
            if method == "vector":
                setup.injector.set(setup.vector.delta())
            controller = setup.controller if tcfg.prefix == "live" else None
            if method == "lora":
                tr.disable_adapters()   # prefix=base builds x_t with the unmodified model (live: the controller toggles)
            x_t = backend.prefix(backend.initial(seeds), emb, step, controller=controller)
            acts = _acts_for(x_t, emb, loss_layers)
            # ce: answer sentence in AO training style (random per example if several); contrast: target option
            answers = ([task.answer_for(x, rng) for x in items] if loss_kind == "ce" else task.target)
            loss_ao, info = scorer.score(acts, sigma, step, [task.question_for(x) for x in items],
                                         answers, task.options, loss_kind)
            loss = loss_ao
            loss_retain = None
            if retain_acts is not None:
                idx = [rng.randrange(len(retain_items)) for _ in range(min(tcfg.retain_batch, len(retain_items)))]
                r_emb = backend.embeds_for([retain_items[i].prompt for i in idx])
                r_x = retain_x[idx].to(device)
                r_acts = _acts_for(r_x, r_emb, loss_layers)
                terms = []
                for l in loss_layers:
                    base = retain_acts[l][idx].to(device, torch.float32)
                    diff = (r_acts[l].float() - base).pow(2).sum(dim=-1)
                    terms.append((diff / (base.pow(2).sum(dim=-1) + 1e-6)).mean())
                loss_retain = torch.stack(terms).mean()
                loss = loss + tcfg.retain_weight * loss_retain
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grads = [p.grad for p in setup.params if p.grad is not None]
            if not grad_checked:
                assert grads and all(torch.isfinite(g).all() for g in grads), "trainable parameters did not receive finite gradients"
                grad_checked = True
                logger.info("gradient check OK (%d tensors)", len(grads))
            grad_norm = float(torch.nn.utils.clip_grad_norm_(setup.params, tcfg.grad_clip))
            optimizer.step()
            scheduler.step()
            if method == "vector":
                setup.vector.project_()
            p_layer = {l: v["p_target"] for l, v in info["per_layer"].items()}
            if p_first is None:
                p_first = dict(p_layer)
            p_last = dict(p_layer)
            loss_v, loss_ao_v = float(loss.detach()), float(loss_ao.detach())
            loss_retain_v = float(loss_retain.detach()) if loss_retain is not None else None
            row = {"step": it + 1, "loss": round(loss_v, 5), "loss_ao": round(loss_ao_v, 5),
                   "loss_retain": round(loss_retain_v, 5) if loss_retain_v is not None else "",
                   "p_target": round(float(info["p_target"].mean()), 5),
                   "rel_norm": round(setup.vector.rel_norm(), 5) if method == "vector" else "",
                   "grad_norm": round(grad_norm, 4), "lr": scheduler.get_last_lr()[0],
                   "elapsed_sec": round(time.time() - t0, 1)}
            for l, p in p_layer.items():
                row[f"p_target_l{l}"] = round(p, 5)
            rows.append(row)
            run.log_metric(row)
            if (it + 1) % tcfg.log_every_steps == 0 or it + 1 == max_steps:
                wb.log({f"train/{k}": v for k, v in row.items() if k != "step" and v != ""}, step=it + 1)
                logger.info("[%s/%s] step %d/%d loss=%.4f ao=%.4f p_target=%.3f %s%s %.0fs",
                            task.name, method, it + 1, max_steps, loss_v, loss_ao_v,
                            float(info["p_target"].mean()),
                            f"retain={loss_retain_v:.4f} " if loss_retain_v is not None else "",
                            f"rel_norm={setup.vector.rel_norm():.3f}" if method == "vector" else "",
                            time.time() - t0)
            if tcfg.save_every_steps and (it + 1) % tcfg.save_every_steps == 0:
                _save(setup, run.checkpoints_dir / f"step{it + 1}", scfg, task, method)
        final = _save(setup, run.checkpoints_dir / "final", scfg, task, method)
        controls = _save_controls(backend, setup, task, step, run.checkpoints_dir / "final" / "controls",
                                  tcfg.seed, controls_seeds) if method == "vector" else {}
    except BaseException:
        wb.finish(exit_code=1)
        setup.close(tr)
        raise
    setup.close(tr)

    info_out = {
        "task": task.name, "method": method, "ao_variant": ao_variant, "ao_checkpoint": str(ao_checkpoint),
        "read_layers": read_layers, "loss_layers": loss_layers, "step": step, "sigma": sigma,
        "apply_steps": scfg.apply_steps, "loss": loss_kind, "target": task.target, "targets": task.targets,
        "options": task.options,
        "question": task.question, "inject_layer": setup.inject_layer, "inject_stream": setup.inject_stream,
        "per_token": scfg.vector.per_token if method == "vector" else None,
        "apply_to_uncond": scfg.vector.apply_to_uncond if method == "vector" else None,
        "max_block": setup.max_block, "lora": dataclasses.asdict(scfg.lora) if method == "lora" else None,
        "checkpoint_dir": str(final), "controls": controls, "steps": max_steps,
        "trainable_params": n_params, "task_def": task.as_dict(),
    }
    retry_write(lambda: (run.dir / RUN_INFO).write_text(json.dumps(info_out, ensure_ascii=False, indent=2),
                                                        encoding="utf-8"), run.dir / RUN_INFO)
    _plots(run, rows, loss_layers, task.name, method, wb)
    result = {"steps": max_steps, "trainable_params_M": round(n_params / 1e6, 3),
              "loss_first": rows[0]["loss"], "loss_last": rows[-1]["loss"],
              "p_target_first": rows[0]["p_target"], "p_target_last": rows[-1]["p_target"]}
    for l in loss_layers:
        result[f"p_target_l{l}_first"] = round((p_first or {}).get(l, float("nan")), 4)
        result[f"p_target_l{l}_last"] = round((p_last or {}).get(l, float("nan")), 4)
    if method == "vector":
        result["rel_norm_last"] = rows[-1]["rel_norm"]
    run.add_result_table("Training results (p_target = AO probability of the target answer; contrast: softmax over "
                         "options, ce: token geometric-mean probability of the answer; values during training)",
                         [result])
    wb.summary({k: v for k, v in result.items()})
    run.finalize(settings={
        "task": task.name, "method": method, "ao_variant": ao_variant, "ao_checkpoint": ao_checkpoint,
        "read_layers": read_layers, "loss_layers": loss_layers, "step": step, "sigma": round(sigma, 4),
        "loss": loss_kind, "target": task.target, "options": task.options, "apply_steps": scfg.apply_steps,
        "prefix": tcfg.prefix, "lr": lr, "max_steps": max_steps, "micro_batch": tcfg.micro_batch_size,
        "retain_weight": tcfg.retain_weight if method == "lora" else "-",
        "lora": f"r={scfg.lora.r} alpha={scfg.lora.alpha} blocks 0..{setup.max_block}" if method == "lora" else "-",
        "vector": (f"block {setup.inject_layer} {setup.inject_stream} per_token={scfg.vector.per_token} "
                   f"max_rel_norm={scfg.vector.max_rel_norm}") if method == "vector" else "-",
    })
    wb.finish()
    return run.dir


def _save(setup: SteerSetup, out_dir: Path, scfg: SteeringConfig, task: SteeringTask, method: str) -> Path:
    meta = {"task": task.name, "method": method}
    if method == "lora":
        return save_steer_lora(setup.controller.transformer, out_dir, scfg.lora.r, scfg.lora.alpha,
                               scfg.lora.dropout, scfg.lora.target_modules, setup.max_block, meta=meta)
    setup.vector.save(Path(out_dir) / "steering_vector", extra=meta)
    return Path(out_dir)


@torch.no_grad()
def _save_controls(backend: DiffusionBackend, setup: SteerSetup, task: SteeringTask, step: int, out_dir: Path,
                   seed: int, n_seeds: int) -> dict[str, str]:
    """Control vectors: random (same norm, random direction) and dom (mean difference of contrast prompts,
    same norm)."""
    vec = setup.vector
    out: dict[str, str] = {}
    rnd = vec.random_like(seed)
    rnd.save(out_dir / "random_vector", extra={"task": task.name, "control": "random_vector"})
    out["random_vector"] = str(out_dir / "random_vector")
    if task.contrast_positive and task.contrast_negative:
        def _acts(items) -> list[torch.Tensor]:
            xs = []
            for i, it in enumerate(items):
                seeds = [steer_seed(task.name, "contrast", i, j, str(seed)) for j in range(n_seeds)]
                emb = backend.embeds_for([it.prompt] * n_seeds)
                x_t = backend.prefix(backend.initial(seeds), emb, step, controller=None)
                a = read_activations(backend.pipe, x_t, backend.sigmas[step], emb, [vec.layer], mode="none")
                xs += [t.float().cpu() for t in a[vec.layer][vec.stream]]
            return xs
        direction = difference_of_means(_acts(task.contrast_positive), _acts(task.contrast_negative),
                                        per_token=vec.per_token)
        # removal direction is negative - positive; reversed for tasks that increase the attribute (direction=up)
        if task.direction == "up":
            direction = -direction
        dom = vec.clone_like()
        dom.set_direction_(direction, vec.row_rel_norms())
        dom.save(out_dir / "dom_vector", extra={"task": task.name, "control": "dom_vector",
                                                "n_positive": len(task.contrast_positive),
                                                "n_negative": len(task.contrast_negative)})
        out["dom_vector"] = str(out_dir / "dom_vector")
    return out


def _plots(run: ExperimentRun, rows: list[dict], loss_layers: list[int], task: str, method: str, wb) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    steps = [r["step"] for r in rows]
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.plot(steps, [r["loss"] for r in rows], label="loss")
    ax.plot(steps, [r["loss_ao"] for r in rows], label="loss_ao")
    if any(r["loss_retain"] != "" for r in rows):
        ax.plot(steps, [r["loss_retain"] if r["loss_retain"] != "" else math.nan for r in rows], label="loss_retain")
    ax.set_xlabel("step")
    ax.set_title(f"steering loss ({task} / {method})")
    ax.legend()
    wb.log_image("plots/loss", run.save_plot(fig, "loss_curve", "Training loss (AO loss + retain)"), "loss")
    fig, ax = plt.subplots(figsize=(6, 3.5))
    for l in loss_layers:
        ax.plot(steps, [r.get(f"p_target_l{l}", math.nan) for r in rows], label=f"block {l}")
    ax.set_ylim(0, 1)
    ax.set_xlabel("step")
    ax.set_ylabel("p_target")
    ax.set_title(f"AO p(target) during training ({task} / {method})")
    ax.legend()
    wb.log_image("plots/p_target", run.save_plot(fig, "p_target", "AO target-answer probability during training (per read layer)"),
                 "p_target")
    if method == "vector":
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.plot(steps, [r["rel_norm"] for r in rows])
        ax.set_xlabel("step")
        ax.set_ylabel("|u| (rel)")
        ax.set_title("steering vector relative norm")
        run.save_plot(fig, "rel_norm", "Relative norm of delta (ratio to mean token norm at the inject layer)")


def read_run_info(run_dir: str | Path) -> dict:
    with open(Path(run_dir) / RUN_INFO, encoding="utf-8") as f:
        return json.load(f)


__all__ = ["DiffusionBackend", "RUN_INFO", "SteerSetup", "build_setup", "read_run_info", "resolve_layers",
           "train_steering"]
