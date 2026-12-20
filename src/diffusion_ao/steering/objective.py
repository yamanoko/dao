"""Use a frozen AO as a differentiable loss (activation -> question -> likelihood of the target answer).

- contrast: softmax-normalize the sequence log-likelihoods of the options (default yes / no) and use
  -log p of the target option as the loss (reuses `train/finetune.py: option_scores`; T2 specific-QA answers
  start with yes / no, so contrasting the leading tokens matches the training distribution).
- ce: teacher-forced CE on the target answer text (same format as AO training).
- Activations are swapped into `batch["acts"]` as a gradient-carrying tensor after `OracleCollator`
  (the collator copies into CPU zeros). The conv adapter's conditioning (layer, sigma) comes from the collator's
  `layer_idx` / `sigma`.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import torch
import torch.nn as nn

from ..model.oracle import DiffusionOracle, PromptStyle
from ..train.finetune import option_scores
from ..train.trainer import _per_example_loss

logger = logging.getLogger(__name__)

AO_VARIANTS = ("trained", "untrained")


def selector_from_checkpoint(ckpt_dir: str | Path) -> dict:
    with open(Path(ckpt_dir) / "oracle_config.json", encoding="utf-8") as f:
        return dict(json.load(f).get("selector", {}))


def freeze(oracle: nn.Module) -> None:
    for p in oracle.parameters():
        p.requires_grad_(False)


def enable_ao_checkpointing(oracle: DiffusionOracle) -> None:
    """Reduce memory for input-gradient computation through the frozen AO with gradient checkpointing.

    HF checkpointing only works when `model.training` is set, so the decoder is put in train mode and Dropout p
    is set to 0 for determinism (all parameters are frozen, so nothing else is affected).
    """
    dec = oracle.decoder
    if hasattr(dec, "gradient_checkpointing_enable"):
        dec.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if hasattr(dec, "enable_input_require_grads"):
        dec.enable_input_require_grads()
    dec.train()
    for m in dec.modules():
        if isinstance(m, nn.Dropout):
            m.p = 0.0
    oracle.adapter.eval()


def load_oracle(ckpt_dir: str | Path, decoder_model_id: str, ao_variant: str = "trained",
                torch_dtype: torch.dtype = torch.bfloat16, device: str = "cuda",
                ao_checkpointing: bool = True) -> DiffusionOracle:
    """Load the AO frozen. `untrained` uses the same architecture with a freshly initialized adapter and no
    LoRA (control)."""
    if ao_variant not in AO_VARIANTS:
        raise ValueError(f"ao_variant must be one of {AO_VARIANTS}: {ao_variant!r}")
    ckpt_dir = Path(ckpt_dir)
    if ao_variant == "trained":
        oracle = DiffusionOracle.load_checkpoint(ckpt_dir, decoder_model_id, torch_dtype=torch_dtype,
                                                 trainable=False, gradient_checkpointing=ao_checkpointing)
    else:
        with open(ckpt_dir / "oracle_config.json", encoding="utf-8") as f:
            config = json.load(f)
        oracle = DiffusionOracle.build(
            decoder_model_id, lora=None, injection_layer=config["injection_layer"],
            injection_mode=config["injection_mode"], placeholder_token=config["placeholder_token"],
            prompt_style=PromptStyle.from_dict(config.get("prompt_style")),
            adapter_config=config.get("adapter"), d_act=config.get("d_act", 1536),
            torch_dtype=torch_dtype, gradient_checkpointing=ao_checkpointing)
    oracle.to(device)
    oracle.eval()
    freeze(oracle)
    if ao_checkpointing:
        enable_ao_checkpointing(oracle)
    return oracle


class AoScorer:
    """activation [B, N, d] (may carry gradients) x question -> loss and probability of the target answer
    (per read layer)."""

    def __init__(self, oracle: DiffusionOracle, device: str = "cuda", stream: str = "img") -> None:
        self.oracle = oracle
        self.device = device
        self.stream = stream
        self.train_collator = oracle.make_collator(for_training=True)
        self.gen_collator = oracle.make_collator(for_training=False)
        self.d_act = int(getattr(oracle.adapter, "d_act", 1536))

    def _examples(self, layer: int, sigma: float, step: int, n_tokens: int,
                  questions: list[str], answers: list[str]) -> list[dict]:
        k_img = n_tokens if self.stream == "img" else 0
        k_txt = n_tokens if self.stream == "txt" else 0
        return [{
            "acts": torch.zeros(n_tokens, self.d_act), "stream": self.stream,
            "k_img": k_img, "k_txt": k_txt, "layer": int(layer), "step": int(step), "sigma": float(sigma),
            "question": q, "answer": a, "task": "t2", "method": "specific",
            "qa_id": f"steer-l{layer}-{i}", "prompt_id": f"steer-{i}",
        } for i, (q, a) in enumerate(zip(questions, answers))]

    def score(self, acts: dict[int, torch.Tensor], sigma: float, step: int, questions: list[str],
              target: str | list[str], options: list[str], loss: str = "contrast", inject: bool = True
              ) -> tuple[torch.Tensor, dict]:
        """acts: {layer: [B, N, d]} (same B and N for all layers). Returns (scalar loss, info).

        target is either one shared value or a per-example list (length B). For contrast it is an element of
        options; for ce it is an answer sentence (same style as the AO training data, e.g. "No, there is no
        weapon visible in the image.").
        info = {"p_target": [n_layers*B] (ordered by layer), "per_layer": {layer: {"loss", "p_target"}}}
        """
        layers = sorted(acts)
        b = next(iter(acts.values())).shape[0]
        n_tokens = next(iter(acts.values())).shape[1]
        if len(questions) != b:
            raise ValueError(f"number of questions {len(questions)} differs from batch {b}")
        targets = [target] * b if isinstance(target, str) else list(target)
        if len(targets) != b:
            raise ValueError(f"number of targets {len(targets)} differs from batch {b}")
        examples = []
        for layer in layers:
            examples += self._examples(layer, sigma, step, n_tokens, questions, targets)
        stacked = torch.cat([acts[layer] for layer in layers], dim=0).float()
        if loss == "contrast":
            bad = [t for t in targets if t not in options]
            if bad:
                raise ValueError(f"target {bad[:2]} not in options {options}")
            batch = self.oracle.move_batch(self.gen_collator(examples), self.device)
            batch["acts"] = stacked.to(self.device)
            scores = option_scores(self.oracle, batch, list(options), prefix="", inject=inject)
            logp = torch.log_softmax(scores.float(), dim=-1)
            tidx = torch.tensor([list(options).index(t) for t in targets] * len(layers), device=logp.device)
            picked = logp.gather(-1, tidx.unsqueeze(-1)).squeeze(-1)
            per = -picked
            p = picked.exp()
        elif loss == "ce":
            batch = self.oracle.move_batch(self.train_collator(examples), self.device)
            batch["acts"] = stacked.to(self.device)
            out = self.oracle(batch, inject=inject)
            per = _per_example_loss(out.logits, batch["labels"]).float()
            p = (-per).exp()
        else:
            raise ValueError(f"loss must be contrast | ce: {loss!r}")
        per_d, p_d = per.detach(), p.detach()
        per_layer = {}
        for k, layer in enumerate(layers):
            sl = slice(k * b, (k + 1) * b)
            per_layer[layer] = {"loss": float(per_d[sl].mean()), "p_target": float(p_d[sl].mean())}
        return per.mean(), {"p_target": p_d, "per_layer": per_layer, "layers": layers, "batch": b}

    @torch.no_grad()
    def generate_answers(self, acts: dict[int, torch.Tensor], sigma: float, step: int, questions: list[str],
                         max_new_tokens: int = 48) -> dict[int, list[str]]:
        """{layer: [B] free-form answers} (no gradients; for AO read-out).

        The answer format is not constrained (the AO often does not follow a yes / no format). The read-out
        keeps the generated text rather than option probabilities, so an LLM judge can decide attribute
        presence from the meaning of the answer."""
        layers = sorted(acts)
        b = next(iter(acts.values())).shape[0]
        n_tokens = next(iter(acts.values())).shape[1]
        if len(questions) != b:
            raise ValueError(f"number of questions {len(questions)} differs from batch {b}")
        examples = []
        for layer in layers:
            examples += self._examples(layer, sigma, step, n_tokens, questions, [""] * b)
        batch = self.oracle.move_batch(self.gen_collator(examples), self.device)
        batch["acts"] = torch.cat([acts[layer] for layer in layers], dim=0).float().to(self.device)
        texts = self.oracle.generate(batch, max_new_tokens=max_new_tokens, inject=True)
        return {layer: texts[k * b:(k + 1) * b] for k, layer in enumerate(layers)}


__all__ = ["AO_VARIANTS", "AoScorer", "enable_ao_checkpointing", "freeze", "load_oracle",
           "selector_from_checkpoint"]
