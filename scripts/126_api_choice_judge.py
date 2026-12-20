#!/usr/bin/env python
"""[API] 126: judge the attribute value of swap images (110) with the API VLM, asked the same way as the attribute
LoRA steering (104) and component steering evaluations.

--mode yesno (default): same `judge.judge_request` as 104 (single image, no reference image) with a yes / no question about
v_b (`judge.value_question`) plus classification of 4 unchanged attributes (subject type, render style, indoor/outdoor,
viewpoint). yes = success. Results go to <list>/<KEY>/yesno_labels.jsonl (a and b get the same v_b question; a should be
no, b yes).
--ask a (with yesno): the same question about v_a. Since a swap replaces a with b, yes/no on v_b alone tends to say yes
to images mixing a and b. Results go to yesno_a_labels.jsonl (for counting "yes to v_b and no to v_a" as success).
--mode choice: `component_steps.choice_judge_request` (multiple-choice attribute question). Results: choice_labels.jsonl.
--mode ab: two-way choice between v_a and v_b (`component_steps.ab_judge_request`; same format as 104 with the options
reduced to two, order alternated by pair and image). Results: ab_labels.jsonl.
Source run dirs are only read. Resumable (already judged images are skipped).

Example:
    python scripts/126_api_choice_judge.py --config configs/attribution_v2_obj.yaml --runs <runs file>:SW_v1,SW_v2,SW_v3
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from diffusion_ao.block_roles.io import load_meta
from diffusion_ao.config import load_config
from diffusion_ao.io_retry import retry_write
from diffusion_ao.paths import add_path_args, apply_path_args
from diffusion_ao.reporting import ExperimentRun

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)
LABELS = {"yesno": "yesno_labels.jsonl", "yesno_a": "yesno_a_labels.jsonl", "choice": "choice_labels.jsonl", "ab": "ab_labels.jsonl"}


def read_runs(spec: str) -> list[tuple[str, str, Path]]:
    """<KEY=VALUE list file>:<KEY>,<KEY>... -> [(list name, KEY, run dir)]."""
    path, _, keys = spec.rpartition(":")
    runs = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        k, _, v = line.partition("=")
        if k and v and not v.startswith("FAILED"):
            runs[k.strip()] = v.strip()
    want = [k for k in keys.split(",") if k] or list(runs)
    missing = [k for k in want if k not in runs]
    if missing:
        raise SystemExit(f"KEYs not in {path}: {missing}")
    return [(Path(path).stem, k, Path(runs[k])) for k in want]


def read_labels(path: Path) -> dict[tuple[str, str], dict]:
    out = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                out[(r["pair_id"], r["image"])] = r
    return out


def main() -> None:
    from diffusion_ao.steering.attr.component_steps import (ab_judge_request, choice_judge_request, judge_values,
                                                             parse_choice_judge)
    from diffusion_ao.steering.attr.judge import judge_request, parse_judge, value_question
    from diffusion_ao.t3.label import make_label_vlm

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--runs", required=True, help="<KEY=VALUE list file>:<KEY>,<KEY>... (110 run dirs)")
    ap.add_argument("--mode", choices=["yesno", "choice", "ab"], default="yesno")
    ap.add_argument("--ask", choices=["a", "b"], default="b", help="yesno: which value to ask about (default v_b)")
    ap.add_argument("--keys", default="configs/api_keys.json")
    ap.add_argument("--provider", default=None)
    ap.add_argument("--no-batch", dest="batch", action="store_false", default=None)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--emit-run-dir", default=None)
    add_path_args(ap)
    args = ap.parse_args()
    apply_path_args(args)
    cfg = load_config(args.config)
    run = ExperimentRun(name=f"api_choice_judge_{args.run_name or cfg.run_name}", config=cfg.to_dict(),
                        results_root=cfg.results_root, existing_dir=args.resume,
                        description="API VLM judgment of attribute values in swap images, asked as in the steering evaluations (source runs read only)")
    if args.emit_run_dir:
        Path(args.emit_run_dir).write_text(f"{run.dir}\n", encoding="utf-8")
    label_key = "yesno_a" if args.mode == "yesno" and args.ask == "a" else args.mode
    targets = read_runs(args.runs)
    todo = []
    for lst, key, src in targets:
        sub = run.dir / lst / key
        sub.mkdir(parents=True, exist_ok=True)
        (sub / "source.txt").write_text(f"{src}\n", encoding="utf-8")
        done = read_labels(sub / LABELS[label_key])
        for pid, m in sorted(load_meta(src, "per_pair", "pair_id").items()):
            va, vb = str(m["value_a"]), str(m["value_b"])
            for name, rel in m["images"].items():
                if (pid, name) not in done:
                    todo.append((sub, pid, name, src / rel, m["attribute"], va, vb))
    logger.info("judging %d images", len(todo))
    if todo:
        vlm = make_label_vlm(cfg, "api", args.keys, provider=args.provider, use_batch=args.batch)
        if args.mode == "yesno":
            reqs = [judge_request(p, value_question(a, va if args.ask == "a" else vb)) for _s, _pid, _n, p, a, va, vb in todo]
        elif args.mode == "ab":
            reqs = [ab_judge_request(p, a, va, vb, key=f"{pid}/{n}") for _s, pid, n, p, a, va, vb in todo]
        else:
            reqs = [choice_judge_request(p, a, va, vb) for _s, _pid, _n, p, a, va, vb in todo]
        resps = vlm.generate_many(reqs, max_concurrency=cfg.api.max_concurrency, desc=f"126 {args.mode} judge")
        new: dict[Path, list[dict]] = {}
        for (sub, pid, name, _p, a, va, vb), resp in zip(todo, resps):
            lab = parse_judge(resp) if args.mode == "yesno" else parse_choice_judge(
                resp, [va, vb] if args.mode == "ab" else judge_values(a, va, vb))
            if lab is not None:
                new.setdefault(sub, []).append({"pair_id": pid, "image": name, **lab})
        for sub, rows in new.items():
            path = sub / LABELS[label_key]

            def _w(path=path, rows=rows):
                with open(path, "a", encoding="utf-8") as f:
                    for r in rows:
                        f.write(json.dumps(r, ensure_ascii=False) + "\n")
            retry_write(_w, path)
        run.add_note("API VLM usage", f"{vlm.model} {vlm.usage_summary()} ({len(todo)} images this run, "
                     f"{sum(len(v) for v in new.values())} parsed)")
    rows = []
    for lst, key, src in targets:
        labels = read_labels(run.dir / lst / key / LABELS[label_key])
        metas = load_meta(src, "per_pair", "pair_id")
        for name in ("a", "b"):
            if args.mode == "yesno":
                want_yes = (name == "b") != (args.ask == "a")
                hit = [labels[(p, name)]["target"] == ("yes" if want_yes else "no") for p in metas if (p, name) in labels]
                lab = "frac yes for b / no for a" if args.ask == "b" else "frac yes for a / no for b (about v_a)"
            else:
                hit = [labels[(p, name)]["target"] == str(m[f"value_{name}"]) for p, m in metas.items() if (p, name) in labels]
                lab = "frac answering the image's own value"
            rows.append({"run": f"{lst}.{key}", "image": name, "judged": len(hit), lab: round(sum(hit) / len(hit), 3) if hit else None})
    run.add_result_table("answers on images a / b (judge sanity check)", rows)
    run.add_note("question format", {
        "yesno": "yes / no (`judge.judge_request` as in 104; single image, no reference, `judge.value_question` "
                 "+ classification of 4 attributes)",
        "choice": "`component_steps.choice_judge_request` (multiple-choice attribute question + classification of 4 attributes)",
        "ab": "two-way v_a vs v_b (`component_steps.ab_judge_request`; format as in 104, option order alternated by "
              "pair and image)"}[args.mode])
    run.finalize(settings={"runs": args.runs, "provider": args.provider, "batch": args.batch, "mode": args.mode, "ask": args.ask})
    logger.info("done -> %s", run.dir / "summary.md")


if __name__ == "__main__":
    main()
