#!/usr/bin/env python
"""Build the prompts.jsonl of a FLUX.2 data root from the prompts.jsonl of one or more SD3.5 data roots.

Text and noise seed of every prompt are kept, so FLUX.2 generates from the same prompts as SD3.5. Rows are written
held-out first so that the evaluation data is cached first. Ids are kept, except that an id of a later source that
collides with an earlier one gets that source's prefix (`path:prefix`, e.g. p000123 -> b_p000123); `orig_id` /
`orig_source` keep the link to the SD3.5 data. Append-only: refuses to write if the output exists.

    python tools/build_flux2_prompts.py --out /mnt/dao/data_flux2k/prompts.jsonl \
        --source a=/mnt/dao/data_v1/prompts.jsonl --source b=/mnt/dao/data_v2/prompts.jsonl:b_
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True)
    ap.add_argument("--source", action="append", required=True,
                    help="tag=path/to/prompts.jsonl[:id_prefix_on_collision]")
    args = ap.parse_args()
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"{out} exists (prompts are append-only; use a new data root)")
    heldout, train, seen = [], [], set()
    for spec in args.source:
        tag, rest = spec.split("=", 1)
        path, _, prefix = rest.partition(":")
        n = 0
        for line in open(path, encoding="utf-8"):
            row = json.loads(line)
            orig = row["id"]
            new_id = orig if orig not in seen else f"{prefix}{orig}"
            if not prefix and orig in seen:
                raise SystemExit(f"id collision {orig} in {tag} and no prefix given")
            if new_id in seen:
                raise SystemExit(f"id collision after prefixing: {new_id}")
            seen.add(new_id)
            row = {**row, "id": new_id, "orig_id": orig, "orig_source": tag}
            (heldout if row.get("split") == "heldout" else train).append(row)
            n += 1
        print(f"{tag}: {n} rows from {path}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for row in heldout + train:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"wrote {out}: heldout {len(heldout)} + train {len(train)}")


if __name__ == "__main__":
    main()
