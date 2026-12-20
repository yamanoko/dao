"""Evaluation variant names for mixed SFT (shared by config checks and mixed/ evaluation; does not import torch)."""
from __future__ import annotations

#: variants of the quick heldout evaluation (same as VARIANTS in mixed/eval.py)
QUICK_VARIANTS = ("oracle", "no_act", "shuffled", "partner_swap", "ab_swap")
#: variants of multi-activation diffing (mixed/diffing_eval.py)
DIFFING_VARIANTS = ("oracle", "ab_swap", "same_model", "model_shuffled", "no_act")
