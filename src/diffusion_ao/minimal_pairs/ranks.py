"""Rank window for selecting pairs.

96 assigns pairs appended later the next ranks within each attribute, so pairs added after the exploration pairs (the
first ranks) can be separated by a lower rank bound. 97, 108 and 109 use pairs with `lo <= rank < lo + n` (lo defaults
to 0, i.e. rank < n).
"""
from __future__ import annotations

import argparse
from collections.abc import Callable


def add_rank_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--min-rank", type=int, default=0, help="lower rank bound (default 0; set it to use only newly appended pairs)")
    ap.add_argument("--min-rank-attrs", default=None,
                    help="per-attribute lower rank bound (comma-separated attr=floor; overrides --min-rank for the listed attributes)")


def rank_floor(min_rank: int = 0, per_attr: str | None = None) -> Callable[[str], int]:
    """attribute -> lower rank bound."""
    table: dict[str, int] = {}
    for item in (per_attr or "").split(","):
        if not item.strip():
            continue
        attr, _, lo = item.partition("=")
        if not lo.strip():
            raise ValueError(f"--min-rank-attrs entries must be attr=floor: {item!r}")
        table[attr.strip()] = int(lo)
    return lambda attr: table.get(attr, int(min_rank))


def in_window(pair: dict, n: int | None, floor: Callable[[str], int]) -> bool:
    """floor(attr) <= rank < floor(attr) + n (no upper bound if n is None)."""
    lo = floor(pair["attribute"])
    return pair["rank"] >= lo and (n is None or pair["rank"] < lo + n)


def floor_from_args(args) -> Callable[[str], int]:
    return rank_floor(getattr(args, "min_rank", 0) or 0, getattr(args, "min_rank_attrs", None))


__all__ = ["add_rank_args", "floor_from_args", "in_window", "rank_floor"]
