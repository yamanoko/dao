"""Probability-word buckets: yes rate p_hat -> word, soft gold distribution from the Beta posterior, and choice-distribution metrics."""
from __future__ import annotations

import math

import numpy as np

from ..config import T3Bucket


def bucket_bounds(buckets: list[T3Bucket]) -> list[tuple[str, float, float]]:
    """Expand buckets sorted by descending min into (label, lo, hi) (hi is the next-higher bucket's min; 1.0 for the top)."""
    out = []
    hi = 1.0
    for b in buckets:  # descending min
        out.append((b.label, b.min, hi))
        hi = b.min
    return out


def assign_bucket(p: float, buckets: list[T3Bucket]) -> str:
    """The bucket with the largest min such that p_hat >= min."""
    for b in buckets:  # descending min
        if p >= b.min:
            return b.label
    return buckets[-1].label


def soft_distribution(n_yes: int, n_no: int, buckets: list[T3Bucket],
                      grid: int = 4001) -> dict[str, float]:
    """Probability of each bucket interval under the posterior Beta(k+1, N-k+1) of the true yes rate.

    Integrated numerically with the trapezoidal rule over `grid` points, without scipy (error < 1e-6 is enough).
    The top bucket is a closed interval including p=1, others are [lo, hi) (boundaries have measure 0).
    """
    k, n = int(n_yes), int(n_yes) + int(n_no)
    a, b = k + 1, n - k + 1
    x = np.linspace(0.0, 1.0, grid)
    # compute in log density to avoid overflow
    log_beta = math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
    with np.errstate(divide="ignore", invalid="ignore"):
        logpdf = (a - 1) * np.log(x) + (b - 1) * np.log(1 - x) - log_beta
    pdf = np.exp(logpdf)
    pdf[~np.isfinite(pdf)] = 0.0
    cdf = np.concatenate([[0.0], np.cumsum((pdf[1:] + pdf[:-1]) * 0.5 * (x[1] - x[0]))])
    cdf = cdf / cdf[-1]

    def _cdf(v: float) -> float:
        return float(np.interp(v, x, cdf))

    out = {}
    for label, lo, hi in bucket_bounds(buckets):
        out[label] = max(_cdf(hi) - _cdf(lo), 0.0)
    total = sum(out.values()) or 1.0
    return {k_: v / total for k_, v in out.items()}


def bucket_midpoints(buckets: list[T3Bucket]) -> dict[str, float]:
    return {label: (lo + hi) / 2.0 for label, lo, hi in bucket_bounds(buckets)}


def bucket_index(label: str, buckets: list[T3Bucket]) -> int:
    """Index for ordinal error (0 = top, "very likely")."""
    return [b.label for b in buckets].index(label)


def softmax(logps: list[float]) -> list[float]:
    m = max(logps)
    ex = [math.exp(v - m) for v in logps]
    s = sum(ex)
    return [v / s for v in ex]


def distribution_metrics(pred_probs: dict[str, float], gold_label: str,
                         gold_soft: dict[str, float] | None, p_hat: float,
                         buckets: list[T3Bucket], eps: float = 1e-9) -> dict[str, float]:
    """Metrics for a choice distribution (logit format).

    - kl_soft: KL(soft_gold || pred)
    - nll_onehot: -log pred[gold]
    - abs_err_p: |sum pred * midpoint - p_hat| (calibration error of the expected yes rate from bucket midpoints)
    - pred_label / correct / within1 / mae_bucket: discrete metrics from the argmax
    """
    labels = [b.label for b in buckets]
    pred = {l: float(pred_probs.get(l, 0.0)) for l in labels}
    nll = -math.log(max(pred[gold_label], eps))
    kl = 0.0
    if gold_soft:
        for l in labels:
            g = float(gold_soft.get(l, 0.0))
            if g > 0:
                kl += g * (math.log(g) - math.log(max(pred[l], eps)))
    mids = bucket_midpoints(buckets)
    exp_p = sum(pred[l] * mids[l] for l in labels)
    pred_label = max(labels, key=lambda l: pred[l])
    d = abs(bucket_index(pred_label, buckets) - bucket_index(gold_label, buckets))
    return {
        "pred_label": pred_label, "correct": float(pred_label == gold_label),
        "within1": float(d <= 1), "mae_bucket": float(d),
        "kl_soft": kl, "nll_onehot": nll, "expected_p": exp_p, "abs_err_p": abs(exp_p - p_hat),
    }


def choice_metrics(pred_label: str | None, gold_label: str, buckets: list[T3Bucket]) -> dict:
    """Discrete metrics for generated answers (mc_gen). Parse failures count as wrong with maximal ordinal error."""
    n = len(buckets)
    if pred_label is None:
        return {"correct": 0.0, "within1": 0.0, "mae_bucket": float(n - 1), "parse_fail": 1.0}
    d = abs(bucket_index(pred_label, buckets) - bucket_index(gold_label, buckets))
    return {"correct": float(pred_label == gold_label), "within1": float(d <= 1),
            "mae_bucket": float(d), "parse_fail": 0.0}
