"""QA scoring: grade all free-form QA answers with an LLM-as-a-judge and aggregate by split x condition."""
from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path

# Defaults for rows lacking a column (re-aggregating legacy eval run dirs).
# no split column = held-out evaluation / no method column = specific QA method
DEFAULT_SPLIT = "heldout"
_KEY_DEFAULTS = {"split": DEFAULT_SPLIT, "method": "specific"}

SPLITS = ("heldout", "train")
METHODS = ("template", "specific")
VARIANTS = ("oracle", "no_act", "shuffled", "x0_vlm", "x0_vlm_api")


def row_value(row: dict, key: str) -> object:
    """Read a row's split / method (missing values get the legacy defaults; same convention as aggregation)."""
    v = row.get(key)
    return _KEY_DEFAULTS.get(key, v) if v in (None, "") else v


def filter_rows(rows: list[dict], splits: list[str] | None = None,
                methods: list[str] | None = None) -> list[dict]:
    """Filter eval rows by split / method (None = no filter).

    Shared by 60 (prediction) and 61 (scoring/aggregation) so both use the same convention. Used to run only
    a newly added method without resubmitting methods that are already scored.
    """
    return [r for r in rows
            if (splits is None or row_value(r, "split") in splits)
            and (methods is None or row_value(r, "method") in methods)]

JUDGE_SCHEMA = {
    "type": "object",
    "properties": {"correct": {"type": "boolean"},
                   "reason": {"type": "string"}},
    "required": ["correct"],
}

_JUDGE_SYSTEM = """You judge whether a model's answer to a question is correct, given the
reference answer. Judge semantic equivalence, not wording. Minor paraphrases are correct;
missing or contradicting key facts is incorrect."""


def build_judge_requests(rows: list[dict]) -> list[dict]:
    """rows: list of {"question","gold","pred"} -> LLM judge requests."""
    reqs = []
    for r in rows:
        user = (f"Question: {r['question']}\n"
                f"Reference answer: {r['gold']}\n"
                f"Model answer: {r['pred']}\n\nIs the model answer correct?")
        reqs.append({
            "messages": [{"role": "system", "content": _JUDGE_SYSTEM},
                         {"role": "user", "content": user}],
            "schema": JUDGE_SCHEMA,
        })
    return reqs


def parse_judge_responses(responses: list) -> list[bool | None]:
    out = []
    for resp in responses:
        if resp is None or not isinstance(resp.parsed, dict):
            out.append(None)
        else:
            out.append(bool(resp.parsed.get("correct")))
    return out


def _sort_key(key: tuple):
    """Sort key robust to mixed numeric/string keys (numbers such as step sort numerically)."""
    return tuple((0, v, "") if isinstance(v, (int, float)) and not isinstance(v, bool)
                 else (1, 0, str(v)) for v in key)


def accuracy_table(rows: list[dict],
                   keys: tuple[str, ...] = ("split", "task", "method", "variant", "step")
                   ) -> list[dict]:
    """Aggregate prediction rows with judge_correct by keys, returning n and accuracy.

    Rows without `split` / `method` (legacy run dirs) use `_KEY_DEFAULTS`.
    """
    acc: dict[tuple, list[bool]] = defaultdict(list)
    for r in rows:
        if r.get("judge_correct") is None:
            continue
        # apply defaults only when missing (None/empty string); falsy values such as step=0 are kept
        key = tuple(_KEY_DEFAULTS.get(k, r.get(k)) if r.get(k) in (None, "") else r.get(k)
                    for k in keys)
        acc[key].append(bool(r["judge_correct"]))
    return [
        {**dict(zip(keys, key)), "n": len(vals),
         "accuracy": round(sum(vals) / len(vals), 4)}
        for key, vals in sorted(acc.items(), key=lambda kv: _sort_key(kv[0]))
    ]


def train_heldout_gap(table: list[dict]) -> list[dict]:
    """Compute the train - heldout accuracy gap (degree of overfitting) from accuracy_table output.

    Returns only (task, method, variant, step) with both splits (empty list if only one was evaluated).
    """
    keys = ("task", "method", "variant", "step")
    indexed = {tuple([r["split"]] + [r.get(k) for k in keys]): r for r in table}
    gap = []
    for key, tr in sorted(indexed.items(), key=lambda kv: _sort_key(kv[0])):
        split, rest = key[0], key[1:]
        ho = indexed.get(("heldout",) + rest)
        if split != "train" or ho is None:
            continue
        gap.append({**dict(zip(keys, rest)),
                    "train": tr["accuracy"], "heldout": ho["accuracy"],
                    "gap(train-heldout)": round(tr["accuracy"] - ho["accuracy"], 4),
                    "n_train": tr["n"], "n_heldout": ho["n"]})
    return gap


def find_baseline_runs(results_root: str | Path) -> dict[str, Path]:
    """{eval run dir from 60: baseline run dir from 61} (the newest if an eval run has several)."""
    out: dict[str, Path] = {}
    for d in sorted(Path(results_root).glob("*_baseline_*")):
        cfg = d / "config.yaml"
        if not (cfg.exists() and (d / "metrics.csv").exists()):
            continue
        m = re.search(r"--eval-run\s+(\S+)", cfg.read_text(encoding="utf-8"))
        if m:
            out[m.group(1).rstrip("/")] = d
    return out


def summarize_variants(rows: list[dict]) -> dict[str, float]:
    """metrics.csv rows (one eval set) -> per-variant accuracy (weighted by n) and two differences."""
    acc: dict[str, list[float]] = defaultdict(lambda: [0.0, 0])
    for r in rows:
        a = acc[r["variant"]]
        a[0] += float(r["accuracy"]) * int(r["n"])
        a[1] += int(r["n"])
    v = {k: s / n for k, (s, n) in acc.items() if n}
    out = {k: round(v[k], 4) for k in VARIANTS if k in v}
    if "oracle" in v:
        out["oracle_minus_ctrl"] = round(v["oracle"] - max(v.get("no_act", 0.0), v.get("shuffled", 0.0)), 4)
        if "x0_vlm" in v:
            out["oracle_minus_x0_vlm"] = round(v["oracle"] - v["x0_vlm"], 4)
    out["n"] = int(acc["oracle"][1]) if "oracle" in acc else 0
    return out
