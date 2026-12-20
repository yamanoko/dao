"""Select the pairs used to build the attribution maps (16 pairs per attribute; Sec. "Component swapping").

For each attribute, the map pairs are the pairs that are readable by both DAO (97) and the VLM baseline (109),
taken in rank order: first the pairs listed as ``both`` in the spec, then the ``candidates`` that the new 109 run
included in its aggregation. Writes ``map_pairs_<set>.json`` ({attribute: [pair_id, ...]}) and ``maps_<set>.env``
(AO=<97 run dir>, X0=<109 run dirs>) for 110_swap_success.py.

usage:
    python tools/select_map_pairs.py --spec map_existing.json --x0-run v1=<109 run dir> [--x0-run v2=...] --out <dir>

``map_existing.json``: {attribute: {"set": "v1", "ao_run": <97 run>, "x0_runs": [<109 runs>], "both": [pair_id, ...],
                                     "candidates": [pair_id, ...]}}
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from diffusion_ao.block_roles.io import load_meta  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--spec", required=True, help="map_existing.json")
    ap.add_argument("--x0-run", action="append", default=[], help="<set>=<109 run dir> (repeatable)")
    ap.add_argument("--n", type=int, default=16, help="pairs per attribute")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    ex = json.loads(Path(args.spec).read_text(encoding="utf-8"))
    runs = dict(x.split("=", 1) for x in args.x0_run)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for s in sorted({v["set"] for v in ex.values()}):
        new = runs.get(s, "")
        metas = load_meta(new, "per_pair", "pair_id") if new else {}
        mp, info = {}, {}
        for a, v in ex.items():
            if v["set"] != s:
                continue
            added = [p for p in v["candidates"] if p in metas and metas[p]["included"]]
            pick = (v["both"] + added)[: args.n]
            if len(pick) < args.n:
                raise SystemExit(f"{a}: only {len(pick)} map pairs available (need {args.n})")
            mp[a] = pick
            info[a] = {"existing_both": len(v["both"]), "x0_new_measured": sum(p in metas for p in v["candidates"]),
                       "x0_new_included": len(added)}
        (out / f"map_pairs_{s}.json").write_text(json.dumps(mp, indent=1), encoding="utf-8")
        olds = [r for v in ex.values() if v["set"] == s for r in v["x0_runs"]]
        x0_runs = ",".join(dict.fromkeys(olds + ([new] if metas else [])))
        ao_run = next(v["ao_run"] for v in ex.values() if v["set"] == s)
        (out / f"maps_{s}.env").write_text(f"AO={ao_run}\nX0={x0_runs}\n", encoding="utf-8")
        print(s, info)


if __name__ == "__main__":
    main()
