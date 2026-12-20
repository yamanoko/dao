"""Inference for the Oracle / no-activation control / shuffled-activation control.

- Evaluation runs all held-out QA for each (stream, layer, step) combination (for per-timestep curves).
- All QA are free-form. This only generates and saves predictions; scoring is done by the LLM judge (61).
- The shuffled control swaps activations between samples **within the same (stream, layer, step)**
  (breaks only the correspondence while keeping marginal statistics).
"""
from __future__ import annotations

import logging

import torch

from ..dataset.torch_dataset import ActivationSelector, OracleQADataset
from .qualitative import collapse_placeholders

logger = logging.getLogger(__name__)

VARIANTS = ("oracle", "no_act", "shuffled")


def _rotate_acts(examples: list[dict]) -> list[dict]:
    """Shift activations by one within the batch to break the correspondence (shuffled control)."""
    if len(examples) < 2:
        return examples
    rotated = []
    for i, ex in enumerate(examples):
        src = examples[(i + 1) % len(examples)]
        ex2 = dict(ex)
        ex2["acts"] = src["acts"]
        ex2["k_img"] = src["k_img"]
        ex2["k_txt"] = src["k_txt"]
        rotated.append(ex2)
    return rotated


@torch.no_grad()
def evaluate_combos(
    oracle,
    records: list[dict],
    data_root,
    combos: list[tuple[str, int, int]],
    variants: list[str] = list(VARIANTS),
    batch_size: int = 8,
    max_new_tokens: int = 64,
    token_k_range: tuple[int, int] | None = None,
    device: str = "cuda",
    told_layer: int | None = None,
) -> list[dict]:
    """Return a list of prediction rows. Row: qa_id, prompt_id, split, task, kind, method, q_id, variant,
    stream, layer, step, sigma, question, input_text, prompt, image, x0_preview, gold_free, pred
    (input_text is the user turn the model actually saw, with activation placeholders collapsed to
    `<act×K>`; prompt/image/x0_preview are for matching against images in qualitative evaluation).
    The combo stream is a stream_mode (img | txt | both). token_k_range passes the same token subsampling
    setting as training (fixed seed, so variants see the same samples).
    told_layer is the block told to the AO (`OracleQADataset`); the row's layer stays the block read."""
    collator = oracle.make_collator(for_training=False)
    rows: list[dict] = []

    for stream, layer, step in combos:
        sel = ActivationSelector(layers=[layer], step_indices=[step], stream_mode=stream)
        ds = OracleQADataset(
            records, data_root, sel,
            token_k_range=token_k_range,
            fixed_combo=True,
            told_layer=told_layer,
        )
        if len(ds) == 0:
            logger.warning("combo %s_l%d_t%d: no matching eval examples", stream, layer, step)
            continue
        logger.info("eval combo=%s_l%d_t%d: %d examples x %s", stream, layer, step, len(ds), variants)

        for variant in variants:
            for start in range(0, len(ds), batch_size):
                idxs = list(range(start, min(start + batch_size, len(ds))))
                examples = [ds[i] for i in idxs]
                if variant == "shuffled":
                    examples = _rotate_acts(examples)
                batch = collator(examples)
                batch = oracle.move_batch(batch, device)
                preds = oracle.generate(
                    batch, max_new_tokens=max_new_tokens, inject=(variant != "no_act")
                )
                for pos, (i, pred) in enumerate(zip(idxs, preds)):
                    rec = ds.record(i)
                    ex = examples[pos]
                    row = {
                        "qa_id": rec["id"],
                        "prompt_id": rec["prompt_id"],
                        # aggregation splits train vs held-out by this (to check overfitting)
                        "split": rec.get("split"),
                        "task": rec["task"],
                        "kind": rec.get("kind"),
                        # template / specific QA method (normalized column for comparison across tasks)
                        "method": ex["method"],
                        "q_id": ex["q_id"],
                        "variant": variant,
                        "stream": stream,
                        "layer": layer,
                        "step": step,
                        "sigma": ex["sigma"],
                        # question text the model actually saw (a paraphrase for the template method).
                        # The LLM judge gets the same text
                        "question": ex["question"],
                        # for qualitative evaluation: the input the model actually saw (activations collapsed to <act×K>)
                        "input_text": collapse_placeholders(
                            collator.user_text(ex), oracle.placeholder_token
                        ),
                        "prompt": rec.get("prompt"),
                        "image": rec.get("image"),
                        "x0_preview": rec.get("x0_previews", {}).get(str(step)),
                        "gold_free": rec["answer_free"],
                        "pred": pred,
                    }
                    if variant == "shuffled" and len(idxs) > 1:
                        # source of the injected activation (to confirm the correspondence is broken)
                        row["act_source_qa_id"] = ds.record(idxs[(pos + 1) % len(idxs)])["id"]
                    if told_layer is not None:
                        row["told_layer"] = told_layer
                    rows.append(row)
    return rows
