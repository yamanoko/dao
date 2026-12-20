"""Reading with the frozen AO: mean log-likelihood m of a reference answer (differentiable) and greedy answers.

Reuses the collator, example construction and generation of `steering/objective.py: AoScorer` (same input format as
AO training and steering; header "Block: L, Timestep: 913, Stream: img"). m is the mean log-likelihood of the answer
tokens = -(per-example mean CE).
"""
from __future__ import annotations

import torch

from ..steering.objective import AoScorer
from ..train.trainer import _per_example_loss


class AoReader:
    """activation [B, N, d] x (read block, question, answer) -> m [B].

    told_layer is the block reported to the AO (header and FiLM embedding); None means the read block itself.
    Set it to have the AO read an untrained block as if it were a trained one (OOD reading)."""

    def __init__(self, scorer: AoScorer, sigma: float, step: int, told_layer: int | None = None) -> None:
        self.scorer = scorer
        self.sigma = float(sigma)
        self.step = int(step)
        self.told_layer = told_layer

    def _told(self, layer: int) -> int:
        return int(layer) if self.told_layer is None else int(self.told_layer)

    @property
    def device(self) -> str:
        return self.scorer.device

    def _batch(self, n_tokens: int, layers: list[int], questions: list[str], answers: list[str],
               for_training: bool) -> dict:
        examples: list[dict] = []
        for layer, q, a in zip(layers, questions, answers):
            examples += self.scorer._examples(self._told(layer), self.sigma, self.step, n_tokens, [q], [a])
        collator = self.scorer.train_collator if for_training else self.scorer.gen_collator
        return self.scorer.oracle.move_batch(collator(examples), self.device)

    def logprob(self, acts: torch.Tensor, layers: list[int], questions: list[str], answers: list[str]
                ) -> torch.Tensor:
        """Mean log-likelihood of the answer [B] (gradients flow if acts requires grad)."""
        b = acts.shape[0]
        if not (len(layers) == len(questions) == len(answers) == b):
            raise ValueError(f"batch size {b} does not match the lengths of layers / questions / answers")
        batch = self._batch(acts.shape[1], layers, questions, answers, for_training=True)
        batch["acts"] = acts.float().to(self.device)
        out = self.scorer.oracle(batch, inject=True)
        return -_per_example_loss(out.logits, batch["labels"]).float()

    @torch.no_grad()
    def answers(self, acts: torch.Tensor, layer: int, questions: list[str], max_new_tokens: int) -> list[str]:
        """Greedy answers (acts [B, N, d], same read block for all examples).

        With the decoder in train mode (gradient checkpointing, for input gradients), HF disables the KV cache.
        Generation from `inputs_embeds` relies on the cache; without it the prompt (activation) is lost from the
        second token on and answers break. So switch to eval mode during generation only.
        """
        told = self._told(layer)
        dec = self.scorer.oracle.decoder
        was_training = dec.training
        dec.eval()
        try:
            got = self.scorer.generate_answers({told: acts}, self.sigma, self.step, list(questions),
                                               max_new_tokens=max_new_tokens)
        finally:
            if was_training:
                dec.train()
        return [t.strip() for t in got[told]]


__all__ = ["AoReader"]
