"""Readability gate for OOD readout at the final block, and attribution-map comparison. CPU only.

- Condition choice: the one with the larger oracle - control on E_v3 (ties go to the one listed first).
- Readable: averaged over 3 eval sets, oracle - control >= ctrl_min and oracle - (x0-hat -> VLM) >= x0_min.
- Map comparison: correlation of per-attribute mean AtP-IG/dM maps (`pair_vectors`), and per-block sums.
"""
from __future__ import annotations

import numpy as np

#: half of the block-14 3-set mean gaps (0.262, 0.250)
CTRL_MIN = 0.13
X0_MIN = 0.125
#: tolerance relative to the block-20 oracle
SAME_MARGIN = 0.05


def choose_condition(table: dict[str, dict]) -> str:
    """{condition: `summarize_variants` on E_v3} -> chosen condition (dict order breaks ties)."""
    best = None
    for name, s in table.items():
        if best is None or s["oracle_minus_ctrl"] > table[best]["oracle_minus_ctrl"]:
            best = name
    if best is None:
        raise ValueError("no conditions")
    return best


def read_gate(sets: dict[str, dict], x0: dict[str, float], ref_oracle_v3: float, v3: str = "E_v3",
              ctrl_min: float = CTRL_MIN, x0_min: float = X0_MIN, margin: float = SAME_MARGIN) -> dict:
    """{eval set: metrics}, {eval set: x0-hat -> VLM accuracy}, block-20 oracle on E_v3 -> verdict."""
    missing = sorted(set(sets) - set(x0))
    if missing or not sets:
        raise ValueError(f"eval sets without an x0-hat -> VLM value: {missing}")
    ctrl = float(np.mean([s["oracle_minus_ctrl"] for s in sets.values()]))
    x0_diff = float(np.mean([s["oracle"] - x0[k] for k, s in sets.items()]))
    oracle = float(np.mean([s["oracle"] for s in sets.values()]))
    return {"oracle": round(oracle, 4), "oracle_minus_ctrl": round(ctrl, 4), "oracle_minus_x0_vlm": round(x0_diff, 4),
            "readable": bool(ctrl >= ctrl_min and x0_diff >= x0_min), "ctrl_min": ctrl_min, "x0_min": x0_min,
            "oracle_v3": sets[v3]["oracle"], "ref_oracle_v3": ref_oracle_v3,
            "same_as_block20": bool(sets[v3]["oracle"] >= ref_oracle_v3 - margin), "margin": margin}


def block_of(name: str) -> int:
    """Block index of a component name (e.g. `b07.attn.h03.txt`)."""
    return int(name[1:name.index(".")])


def block_profile(vectors: dict[str, np.ndarray], names: list[str]) -> dict[int, float]:
    """Per-block sum of the pair-mean AtP-IG/dM."""
    mean = np.mean(list(vectors.values()), axis=0)
    out: dict[int, float] = {}
    for n, v in zip(names, mean):
        b = block_of(n)
        out[b] = out.get(b, 0.0) + float(v)
    return dict(sorted(out.items()))


def tail_share(profile: dict[int, float], first: int) -> float:
    """Share of the absolute per-block sums that falls in blocks >= first."""
    total = sum(abs(v) for v in profile.values())
    return sum(abs(v) for b, v in profile.items() if b >= first) / total if total > 0 else float("nan")


def attribute_means(vectors: dict[str, np.ndarray], attr_of: dict[str, str], only: set[str] | None = None
                    ) -> dict[str, np.ndarray]:
    groups: dict[str, list[np.ndarray]] = {}
    for pid, v in vectors.items():
        if only is None or pid in only:
            groups.setdefault(attr_of[pid], []).append(v)
    return {a: np.mean(vs, axis=0) for a, vs in groups.items()}


def map_agreement(vec_a: dict[str, np.ndarray], names_a: list[str], attr_a: dict[str, str],
                  vec_b: dict[str, np.ndarray], names_b: list[str]) -> list[dict]:
    """Pearson/Spearman correlation of per-attribute mean maps over pairs and components present in both maps (e.g. blocks 0-20)."""
    from scipy.stats import spearmanr

    common = set(vec_a) & set(vec_b)
    pos = {n: i for i, n in enumerate(names_a)}
    idx = [i for i, n in enumerate(names_b) if n in pos]
    ia = [pos[names_b[i]] for i in idx]
    means_a = attribute_means(vec_a, attr_a, common)
    means_b = attribute_means(vec_b, attr_a, common)
    rows = []
    for a in sorted(means_a):
        x, y = means_a[a][ia], means_b[a][idx]
        n = sum(1 for p in common if attr_a[p] == a)
        rows.append({"attribute": a, "pairs": n, "Pearson": round(float(np.corrcoef(x, y)[0, 1]), 3),
                     "Spearman": round(float(spearmanr(x, y)[0]), 3)})
    return rows


__all__ = ["CTRL_MIN", "SAME_MARGIN", "X0_MIN", "attribute_means", "block_of", "block_profile", "choose_condition",
           "map_agreement", "read_gate", "tail_share"]
