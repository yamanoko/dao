#!/usr/bin/env python
"""[CPU / API] 123: judge broken images from swaps (110) and component steering with an API VLM and recount success rates.

The local VLM score s (comparison of two values) has no reliable sign on broken images, and the pixel rules
(`minimal_pairs/validity`) miss mosaics and collages, so each image is asked separately whether it holds together as an
image (`minimal_pairs/vlm_validity`).

Source run dirs are not written. The new run dir gets, under `<list name>/<KEY>/`, vlm_labels.jsonl (pair, image,
verdict, reason), image_checks.csv (current / old pixel rules and the VLM answer) and metrics.csv (`success_frame` /
`steps_frame` with broken = VLM broken; other broken definitions as columns), plus `<list name>.runs`, the list with the
recounted KEYs pointing to the new dirs.

--phase judge: send all unjudged images of all runs to the API VLM at once (Batch API; responses cached in api_cache).
--phase summary: success and broken rates under 4 broken definitions (VLM broken, VLM not ok, current rule, old rule),
  ao - x̂0 and ao - randm, and VLM-rule agreement. --merge also tabulates two runs over the same pairs combined.
--phase all: judge -> summary.

--keep: in the same call, also ask which scene (a or b) the condition image follows apart from the attribute (keep), and
count "attribute-only success" (success and keep is a or both). Runs with several swap modes (110 --from-steps) get
tables split by mode (start step), plus the difference start step s - all steps.

Example:
    python scripts/123_vlm_broken_judge.py --config configs/attribution_v2_obj.yaml \\
        --runs <repo>/<runs file>:KEY1,KEY2 --runs <repo>/<runs file>:KEY3
    python scripts/123_vlm_broken_judge.py --config ... --runs ... --phase summary --resume <123 run dir> \\
        --merge v2=<list>.<KEY>+<list>.<KEY>
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

from diffusion_ao.block_roles.io import load_meta
from diffusion_ao.config import load_config
from diffusion_ao.io_retry import retry_write
from diffusion_ao.paths import add_path_args, apply_path_args
from diffusion_ao.reporting import ExperimentRun

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

LABELS = "vlm_labels.jsonl"
BASE_IMAGES = ("a", "b", "n")
MODES = {"vlm": "VLM broken", "vlm_loose": "VLM not ok", "rule": "current rule", "old": "old rule"}
API_MODES = {"api": "API answer + VLM broken", "api_loose": "API answer + VLM not ok"}
KEEP_MODES = {"keep": "attribute only (VLM broken, scene a)", "api_keep": "attribute only (API answer, scene a)"}
ALL_MODES = {**MODES, **API_MODES, **KEEP_MODES}


def start_of(mode: str) -> int | None:
    """110 swap mode -> start step (all -> 0, f<ss> -> ss, otherwise None)."""
    if mode == "all":
        return 0
    return int(mode[1:]) if isinstance(mode, str) and mode.startswith("f") and mode[1:].isdigit() else None


def _r(x, nd=3):
    return None if x is None or not np.isfinite(x) else round(float(x), nd)


def read_runs(path: str) -> list[tuple[str, str]]:
    out = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        k, _, v = line.partition("=")
        if k.strip() and v.strip():
            out.append((k.strip(), v.strip()))
    return out


def parse_spec(spec: str) -> tuple[str, list[str]]:
    """`<list>:<KEY>,<KEY>...` (no KEYs = all non-FAILED KEYs in the list)."""
    path, _, keys = spec.partition(":")
    return path, [k for k in keys.split(",") if k]


def targets_of(specs: list[tuple[str, list[str]]]) -> tuple[list[dict], dict[str, list[tuple[str, str]]]]:
    """Runs to judge (list name, KEY, source run dir) and the original lines of each list."""
    out, entries_of = [], {}
    for path, keys in specs:
        entries = read_runs(path)
        name = Path(path).stem
        entries_of[path] = entries
        latest = dict(entries)
        for key in keys or [k for k, v in entries if not v.startswith("FAILED")]:
            rd = latest.get(key)
            if not rd or rd.startswith("FAILED") or not Path(rd).is_dir():
                logger.warning("run dir for %s in %s not found (%s)", key, path, rd)
                continue
            out.append({"path": path, "list": name, "key": key, "label": f"{name}.{key}", "src": Path(rd)})
    return out, entries_of


def limit_per_attr(metas: dict[str, dict], n: int | None) -> dict[str, dict]:
    """First n pairs per attribute in pair-id order (for quick checks)."""
    if not n:
        return metas
    seen: dict[str, int] = {}
    out = {}
    for pid in sorted(metas):
        a = metas[pid]["attribute"]
        if seen.get(a, 0) < n:
            out[pid] = metas[pid]
            seen[a] = seen.get(a, 0) + 1
    return out


def read_labels(sub: Path) -> dict[tuple[str, str], dict]:
    path = sub / LABELS
    if not path.exists():
        return {}
    rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    return {(r["pair_id"], r["image"]): r for r in rows}


def kind_of(metas: dict[str, dict]) -> str:
    first = next(iter(metas.values()))
    return "steer" if "alpha" in first["conditions"][0] else "swap"


def target_of(m: dict, refs: list[str]) -> dict:
    """Attribute question asked in the same call (same `swap_question` and options as the local VLM)."""
    from diffusion_ao.minimal_pairs.swap import swap_question
    from diffusion_ao.steering.attr.component_steps import judge_values

    va, vb = str(m["value_a"]), str(m["value_b"])
    vals = {"a": va, "b": vb}
    return {"question": swap_question(m["attribute"], va, vb), "values": judge_values(m["attribute"], va, vb),
            "ref_values": [vals[r] for r in refs] if set(refs) <= set(vals) else None}


def run_judge(args, cfg, run: ExperimentRun, targets: list[dict]) -> int:
    """Send all unjudged images of all runs in one generate_many call (resumable)."""
    from diffusion_ao.minimal_pairs.swap import PER_PAIR
    from diffusion_ao.minimal_pairs.vlm_validity import parse_validity, validity_request
    from diffusion_ao.t3.label import make_label_vlm

    refs = [x for x in (args.refs or "").split(",") if x]
    keep = bool(getattr(args, "keep", False))
    todo = []
    tgts: dict[tuple[Path, str], dict] = {}
    for t in targets:
        sub = run.dir / t["list"] / t["key"]
        sub.mkdir(parents=True, exist_ok=True)
        (sub / "source.txt").write_text(f"{t['src']}\n", encoding="utf-8")
        metas = limit_per_attr(load_meta(t["src"], PER_PAIR, "pair_id"), args.per_attr)
        done = read_labels(sub)
        n0 = len(todo)
        todo += [(sub, pid, n, t["src"] / rel,
                  [] if n in BASE_IMAGES else [r for r in refs if r in m["images"]],
                  [t["src"] / m["images"][r] for r in refs if r in m["images"]])
                 for pid, m in sorted(metas.items()) for n, rel in m["images"].items() if (pid, n) not in done]
        if args.target:
            tgts.update({(sub, pid): target_of(m, refs) for pid, m in metas.items()})
        logger.info("[%s] judging %d images (%d already judged)", t["label"], len(todo) - n0, len(done))
    if not todo:
        return 0
    vlm = make_label_vlm(cfg, "api", args.keys, provider=args.provider, use_batch=args.batch)
    resps = vlm.generate_many([validity_request(p, rp if names else None, tgts.get((sub, pid)),
                                                keep=keep and len(names) == 2 and (sub, pid) in tgts)
                               for sub, pid, _, p, names, rp in todo],
                              max_concurrency=cfg.api.max_concurrency, desc="123 judge")
    new: dict[Path, list[dict]] = {}
    for (sub, pid, n, _, names, _), resp in zip(todo, resps):
        tg = tgts.get((sub, pid))
        lab = parse_validity(resp, tg["values"] if tg else None, keep=keep and len(names) == 2 and tg is not None)
        if lab is not None:
            new.setdefault(sub, []).append({"pair_id": pid, "image": n, "refs": names, **lab})
    for sub, rows in new.items():
        path = sub / LABELS

        def _w(path=path, rows=rows):
            with open(path, "a", encoding="utf-8") as f:
                for r in rows:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")

        retry_write(_w, path)
    n_new = sum(len(v) for v in new.values())
    run.add_note("API VLM usage", f"{vlm.model} {vlm.usage_summary()} ({len(todo)} images this run, {n_new} parsed)")
    return n_new


def frames(src: Path, metas: dict[str, dict], labels: dict[tuple[str, str], dict], workers: int):
    """(kind, long frame of pair x condition, per-image judgments). success / broken in long use VLM broken; other
    definitions are success_<mode> columns."""
    from diffusion_ao.minimal_pairs.success import success_frame
    from diffusion_ao.minimal_pairs.swap import VLM
    from diffusion_ao.minimal_pairs.swap_summary import image_checks
    from diffusion_ao.minimal_pairs.validity import image_validity
    from diffusion_ao.minimal_pairs.vlm_validity import vlm_checks
    from diffusion_ao.steering.attr.component_steps import steps_frame

    kind = kind_of(metas)
    vlms = load_meta(src, VLM, "pair_id")
    rule = image_checks(src, metas, workers) if kind == "swap" else image_validity(src, metas, workers=workers)
    verdict = {k: r["verdict"] for k, r in labels.items()}
    checks = {"vlm": vlm_checks(verdict, True), "vlm_loose": vlm_checks(verdict, False), "rule": rule}
    if "broken_old" in rule:
        checks["old"] = rule.assign(broken=rule["broken_old"])
    fn = success_frame if kind == "swap" else steps_frame
    out = {mode: fn(metas, vlms, c) for mode, c in checks.items()}
    keys = ["pair_id", "condition"]
    long = out["vlm"].copy()
    for mode, f in out.items():
        long = long.merge(f[keys + ["success", "broken"]].rename(
            columns={"success": f"success_{mode}", "broken": f"broken_{mode}"}), on=keys, how="left")
    long["verdict"] = [verdict.get((p, c)) for p, c in zip(long["pair_id"], long["condition"])]
    if any("target" in r for r in labels.values()):
        vb = {p: str(m["value_b"]) for p, m in metas.items()}
        long["api_target"] = [(labels.get((p, c)) or {}).get("target") for p, c in zip(long["pair_id"], long["condition"])]
        long["api_hit"] = [t is not None and t == vb[p] for p, t in zip(long["pair_id"], long["api_target"])]
        long["success_api"] = long["api_hit"] & ~long["broken_vlm"].astype(bool)
        long["success_api_loose"] = long["api_hit"] & ~long["broken_vlm_loose"].astype(bool)
    if any("keep" in r for r in labels.values()):
        def side(r: dict | None):                        # keep "1" / "2" -> reference image name (refs order)
            k = (r or {}).get("keep")
            if k in ("1", "2"):
                names = r.get("refs") or []
                return names[int(k) - 1] if len(names) >= int(k) else None
            return k

        long["api_keep"] = [side(labels.get((p, c))) for p, c in zip(long["pair_id"], long["condition"])]
        long["keep_a"] = long["api_keep"].isin(["a", "both"])
        long["success_keep"] = long["success"].astype(bool) & long["keep_a"]
        if "success_api" in long:
            long["success_api_keep"] = long["success_api"].astype(bool) & long["keep_a"]
    cols = ["pair_id", "image", "verdict", "subject", "reason", "target", "keep"]
    image = rule.merge(pd.DataFrame([{"pair_id": p, "image": i, **{c: r.get(c) for c in cols[2:]}}
                                     for (p, i), r in labels.items()], columns=cols), on=["pair_id", "image"], how="left")
    vals = {p: (str(m["value_a"]), str(m["value_b"])) for p, m in metas.items()}
    image["target_is"] = [None if not isinstance(t, str) else "a" if t == vals[p][0] else "b" if t == vals[p][1] else "other"
                          for p, t in zip(image["pair_id"], image["target"])]
    return kind, long, image


def present(f: pd.DataFrame) -> pd.DataFrame:
    """Drop rows of selections without a map and rows with lambda != 1."""
    if "lam" in f:
        f = f[f["lam"] == 1.0]
    return f[~f["missing"].astype(bool)] if "missing" in f else f


def image_rows(label: str, image: pd.DataFrame) -> dict:
    base = image["image"].isin(BASE_IMAGES)
    cond = image[~base]
    lab = cond[cond["verdict"].notna()]
    row = {"run": label, "images": len(image), "judged": int(image["verdict"].notna().sum())}
    for v in ("ok", "degraded", "broken"):
        row[f"condition images: {v}"] = _r((lab["verdict"] == v).mean()) if len(lab) else None
    row["a/b/n: broken"] = int((image.loc[base, "verdict"] == "broken").sum())
    row["a/b/n: degraded"] = int((image.loc[base, "verdict"] == "degraded").sum())
    for n in ("a", "b"):
        t = image.loc[(image["image"] == n) & image["target_is"].notna(), "target_is"]
        if len(t):
            row[f"API answer: {n} is v_{n}"] = _r((t == n).mean())
    for col, name in (("broken", "current rule"), ("broken_old", "old rule")):
        if col in lab:
            b = lab[col].astype(bool)
            vb = lab["verdict"] == "broken"
            row[f"{name} broken -> VLM broken"] = _r(vb[b].mean()) if b.any() else None
            row[f"{name} not broken -> VLM broken"] = _r(vb[~b].mean()) if (~b).any() else None
    return row


def multi_mode(long: pd.DataFrame) -> bool:
    """Whether the run has several swap modes (110 --from-steps)."""
    return "mode" in long and long["mode"].nunique() > 1


def swap_rate_rows(label: str, long: pd.DataFrame) -> list[dict]:
    f = present(long)
    by = ["mode", "sel", "k"] if multi_mode(f) else ["sel", "k"]
    if by[0] == "mode":
        f = f.assign(_start=[start_of(m) for m in f["mode"]]).sort_values(["_start", "sel", "k"], kind="stable")
    rows = []
    for keys, g in f.groupby(by, sort=by[0] != "mode"):
        r = {"run": label}
        if by[0] == "mode":
            r["start step"] = start_of(keys[0])
        sel, k = keys[-2:]
        r.update({"selection": sel, "k": int(k), "pairs": len(g), "s > 0": _r((g["s"] > 0).mean())})
        for mode, name in ALL_MODES.items():
            if f"success_{mode}" in g:
                r[f"success ({name})"] = _r(g[f"success_{mode}"].astype(float).mean())
        if "keep_a" in g:
            r["scene a or both"] = _r(g["keep_a"].astype(float).mean())
        for mode, name in MODES.items():
            if f"broken_{mode}" in g:
                r[f"broken ({name})"] = _r(g[f"broken_{mode}"].astype(float).mean())
        rows.append(r)
    return rows


def k_sets(ks: list[int]) -> list[tuple[str, list[int]]]:
    out = [(str(k), [k]) for k in ks]
    if len(ks) > 1:
        out.append(("mean " + "/".join(map(str, ks)), ks))
    if {4, 8, 16, 32} <= set(ks) and len(ks) > 4:
        out.append(("mean 4/8/16/32", [4, 8, 16, 32]))
    return out


def diff_rows(label: str, long: pd.DataFrame, n_boot: int) -> list[dict]:
    """ao - x̂0 and ao - randm (per k and averaged over k; paired bootstrap) under VLM broken, VLM not ok, current rule
    (and API answer)."""
    from diffusion_ao.minimal_pairs.success import paired_difference

    rows = []
    if multi_mode(long):                                     # split by start step (each selection x k appears once per start step)
        for m in sorted(long["mode"].unique(), key=lambda m: (start_of(m) is None, start_of(m) or 0, m)):
            for r in diff_rows(label, long[long["mode"] == m], n_boot):
                rows.append({"run": r.pop("run"), "start step": start_of(m), **r})
        return rows
    sels = set(long["sel"])
    for a, b in (("ao", "x0"), ("ao", "randm")):
        if not {a, b} <= sels:
            continue
        ks = sorted({int(k) for k in long.loc[long["sel"] == a, "k"]} & {int(k) for k in long.loc[long["sel"] == b, "k"]})
        for name, kk in k_sets(ks):
            r = {"run": label, "diff": f"{a} - {b}", "k": name}
            for mode in ("vlm", "vlm_loose", "rule", "api", "keep", "api_keep"):
                if f"success_{mode}" not in long:
                    continue
                name = ALL_MODES[mode]
                d = paired_difference(long.assign(success=long[f"success_{mode}"].astype(bool)), a, b, kk, n_boot)
                r["pairs"] = d["n"]
                r[f"{name}: first"] = _r(d["rate_a"])
                r[f"{name}: second"] = _r(d["rate_b"])
                r[f"{name}: Δ [95%]"] = (f"{d['diff']:+.3f} [{d['lo']:.3f}, {d['hi']:.3f}]"
                                         if np.isfinite(d["diff"]) else None)
            rows.append(r)
    return rows


def start_rows(label: str, long: pd.DataFrame, n_boot: int) -> list[dict]:
    """Success-rate difference start step s - all steps (s = 0), per selection, averaged over k (paired bootstrap)."""
    from diffusion_ao.minimal_pairs.success import paired_difference

    f = present(long)
    f = f.assign(start=[start_of(m) for m in f["mode"]])
    f = f[f["start"].notna()].astype({"start": int})
    starts = sorted(f["start"].unique())
    if len(starts) < 2 or starts[0] != 0:
        return []
    rows = []
    for sel in [x for x in ("ao", "x0", "randm", "allp", "t13ao", "t21ao") if x in set(f["sel"])]:
        g = f[f["sel"] == sel]
        g = g.assign(sel=[f"s{s}" for s in g["start"]])
        for s in starts[1:]:
            # selections without an all-steps row (t13ao / t21ao, map step = start step) are compared with ao over all steps
            base = g if "s0" in set(g["sel"]) else f[(f["sel"] == "ao") & (f["start"] == 0)].assign(sel="s0")
            h = pd.concat([g[g["sel"] == f"s{s}"], base[base["sel"] == "s0"]], ignore_index=True)
            kk = sorted({int(k) for k in g.loc[g["sel"] == f"s{s}", "k"]} & {int(k) for k in base.loc[base["sel"] == "s0", "k"]})
            if not kk:
                continue
            r = {"run": label, "selection": sel, "start step": int(s), "all-steps baseline": sel if base is g else "ao",
                 "k": "/".join(map(str, kk))}
            for mode in ("vlm", "api", "keep", "api_keep"):
                if f"success_{mode}" not in h:
                    continue
                d = paired_difference(h.assign(success=h[f"success_{mode}"].astype(bool)), f"s{s}", "s0", kk, n_boot)
                r["pairs"] = d["n"]
                r[f"{ALL_MODES[mode]}: s"] = _r(d["rate_a"])
                r[f"{ALL_MODES[mode]}: all steps"] = _r(d["rate_b"])
                r[f"{ALL_MODES[mode]}: Δ [95%]"] = (f"{d['diff']:+.3f} [{d['lo']:.3f}, {d['hi']:.3f}]"
                                                    if np.isfinite(d["diff"]) else None)
            rows.append(r)
    return rows


def steer_rate_rows(label: str, long: pd.DataFrame) -> list[dict]:
    rows = []
    for keys, g in long.groupby(["prompt", "dir", "sel", "k", "alpha"], sort=True):
        r = {"run": label, **dict(zip(["prompt", "direction", "set", "k", "α"], keys)), "pairs": len(g)}
        for mode in ("vlm", "rule", "api"):
            if f"success_{mode}" in g:
                r[f"success ({ {**MODES, **API_MODES}[mode]})"] = _r(g[f"success_{mode}"].astype(float).mean())
        for mode in ("vlm", "vlm_loose", "rule"):
            r[f"broken ({MODES[mode]})"] = _r(g[f"broken_{mode}"].astype(float).mean())
        rows.append(r)
    return rows


def parse_merge(items: list[str]) -> list[tuple[str, list[str]]]:
    out = []
    for it in items:
        name, _, labels = it.partition("=")
        if not name or "+" not in labels:
            raise SystemExit(f"--merge must be <name>=<list>.<KEY>+<list>.<KEY>: {it}")
        out.append((name, labels.split("+")))
    return out


def merged_frame(longs: dict[str, pd.DataFrame], labels: list[str]) -> pd.DataFrame:
    """Combine runs over the same pairs (if a pair x condition is in both, the first run's row wins)."""
    missing = [x for x in labels if x not in longs]
    if missing:
        raise SystemExit(f"--merge runs not found: {missing} (add them to --runs)")
    f = pd.concat([longs[x].assign(source=x) for x in labels], ignore_index=True)
    return f.drop_duplicates(["pair_id", "condition"], keep="first")


def run_summary(args, run: ExperimentRun, targets: list[dict], entries_of: dict) -> None:
    from diffusion_ao.minimal_pairs.swap import PER_PAIR
    from diffusion_ao.minimal_pairs.vlm_validity import REF_NOTE, REF_SYSTEM, SYSTEM, USER

    run.add_note("VLM prompt (system)", SYSTEM.replace("\n", " "))
    run.add_note("VLM prompt (user)", USER.replace("\n", " "))
    if args.refs:
        run.add_note("reference images", f"condition images are sent after {args.refs} (system: "
                     f"{REF_SYSTEM.replace(chr(10), ' ')}; prepended to user: {REF_NOTE.replace(chr(10), ' ')}). "
                     "a / b / n are sent alone")
    run.add_note("success", "swap (110): s > 0 on the swapped image and not broken. component steering: s > 0 on the "
                 "steered image and not broken (s is the source run's local VLM). 4 broken definitions: "
                 + ", ".join(MODES.values()) + ". API answer: the attribute value chosen in the same call is v_b and the "
                 "VLM does not say broken (a success count independent of the local VLM's s)")
    if getattr(args, "keep", False):
        from diffusion_ao.minimal_pairs.vlm_validity import KEEP

        run.add_note("scene preservation (keep)", "asked in the same call for condition images (with 2 references): "
                     + KEEP.replace("\n", " ") + ". attribute-only success = success and keep is a (first reference) or both")
    img_t, rate_t, diff_t, steer_t = [], [], [], []
    start_rate_t, start_diff_t, start_t = [], [], []
    longs: dict[str, pd.DataFrame] = {}
    remap: dict[str, dict[str, str]] = {}
    for t in targets:
        sub = run.dir / t["list"] / t["key"]
        sub.mkdir(parents=True, exist_ok=True)
        (sub / "source.txt").write_text(f"{t['src']}\n", encoding="utf-8")
        metas = load_meta(t["src"], PER_PAIR, "pair_id")
        labels = read_labels(sub)
        if args.per_attr:
            metas = limit_per_attr(metas, args.per_attr)
        kind, long, image = frames(t["src"], metas, labels, args.workers)
        image.to_csv(sub / "image_checks.csv", index=False)
        long.to_csv(sub / "metrics.csv", index=False)
        longs[t["label"]] = long
        remap.setdefault(t["path"], {})[t["key"]] = str(sub)
        img_t.append(image_rows(t["label"], image))
        if kind == "swap" and multi_mode(long):
            start_rate_t += swap_rate_rows(t["label"], long)
            start_diff_t += diff_rows(t["label"], long, args.bootstrap)
            start_t += start_rows(t["label"], long, args.bootstrap)
        elif kind == "swap":
            rate_t += swap_rate_rows(t["label"], long)
            diff_t += diff_rows(t["label"], long, args.bootstrap)
        else:
            steer_t += steer_rate_rows(t["label"], long)
        logger.info("[%s] %s, judged %d / %d images", t["label"], kind, len(labels), len(image))
    merge_rate, merge_diff = [], []
    for name, labels in parse_merge(args.merge):
        f = merged_frame(longs, labels)
        f.to_csv(run.dir / f"merged_{name}.csv", index=False)
        run.add_note(f"merged_{name}.csv", f"pair x condition of {' + '.join(labels)} combined")
        merge_rate += swap_rate_rows(name, f)
        merge_diff += diff_rows(name, f, args.bootstrap)
    for path, keys in remap.items():
        latest = dict(entries_of[path])
        lines = [f"{k}={keys[k] if k in keys and v == latest[k] else v}" for k, v in entries_of[path]]
        (run.dir / f"{Path(path).stem}.runs").write_text("\n".join(lines) + "\n", encoding="utf-8")
    run.add_result_table("VLM answers per run (fractions of condition images; counts for a / b / n) and agreement with pixel rules", img_t)
    if rate_t:
        run.add_result_table("swap (110): success and broken rates per selection x k (4 broken definitions)", rate_t)
    if diff_t:
        run.add_result_table(f"swap (110): success-rate differences (paired bootstrap, {args.bootstrap} resamples)", diff_t)
    if start_rate_t:
        run.add_result_table("swap by start step (110 --from-steps): success and broken rates per start step x selection x k",
                             start_rate_t)
        run.add_result_table(f"swap by start step: success-rate differences per start step (paired bootstrap, "
                             f"{args.bootstrap} resamples)", start_diff_t)
        run.add_result_table(f"swap by start step: success rate start step s - all steps (s = 0) (mean over k; bootstrap "
                             f"{args.bootstrap} resamples)", start_t)
    if merge_rate:
        run.add_result_table("merged runs: success and broken rates per selection x k", merge_rate)
        run.add_result_table(f"merged runs: success-rate differences (paired bootstrap, {args.bootstrap} resamples)", merge_diff)
    if steer_t:
        run.add_result_table("component steering: success and broken rates per prompt x direction x set x k x α", steer_t)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--runs", action="append", required=True,
                    help="<KEY=VALUE list file>:<KEY>,<KEY>... (repeatable; no KEYs = all KEYs)")
    ap.add_argument("--phase", choices=["judge", "summary", "all"], default="all")
    ap.add_argument("--per-attr", type=int, default=None, help="only the first pairs per attribute (for quick checks)")
    ap.add_argument("--target", action=argparse.BooleanOptionalAction, default=True,
                    help="also ask for the attribute value in the same call")
    ap.add_argument("--refs", default="a,b",
                    help="reference images sent with condition images (comma-separated; empty = single image; a / b / n are always judged alone)")
    ap.add_argument("--keep", action="store_true",
                    help="also ask which scene (a or b) the condition image follows apart from the attribute (needs --target and 2 references)")
    ap.add_argument("--merge", action="append", default=[], help="<name>=<list>.<KEY>+<list>.<KEY> (table combining runs over the same pairs)")
    ap.add_argument("--keys", default="configs/api_keys.json")
    ap.add_argument("--provider", default=None)
    ap.add_argument("--batch", action=argparse.BooleanOptionalAction, default=None, help="Batch API (default: api.use_batch)")
    ap.add_argument("--bootstrap", type=int, default=10_000)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--resume", default=None, help="123 run dir to resume")
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--emit-run-dir", default=None)
    add_path_args(ap)
    args = ap.parse_args()
    apply_path_args(args)
    if args.keep and not (args.target and len([x for x in (args.refs or "").split(",") if x]) == 2):
        raise SystemExit("--keep needs --target and 2 reference images (--refs a,b)")
    cfg = load_config(args.config)
    targets, entries_of = targets_of([parse_spec(s) for s in args.runs])
    if not targets:
        raise SystemExit("no runs to judge")
    run = ExperimentRun(name=f"vlm_broken_judge_{args.run_name or cfg.run_name}", config=cfg.to_dict(),
                        results_root=cfg.results_root, existing_dir=args.resume,
                        description="recount of swap / component-steering results with API VLM broken-image judgments (source runs read only)")
    if args.emit_run_dir:
        Path(args.emit_run_dir).write_text(f"{run.dir}\n", encoding="utf-8")
    n_new = run_judge(args, cfg, run, targets) if args.phase in ("judge", "all") else 0
    if n_new:
        run.add_note("API VLM judgments", f"{n_new} images this run (<list>/<KEY>/{LABELS})")
    if args.phase in ("summary", "all"):
        run_summary(args, run, targets, entries_of)
    run.finalize(settings={"runs": args.runs, "phase": args.phase, "per_attr": args.per_attr, "merge": args.merge,
                           "refs": args.refs, "target": args.target, "keep": args.keep,
                           "bootstrap": args.bootstrap, "provider": args.provider, "batch": args.batch})
    logger.info("done -> %s", run.dir / "summary.md")


if __name__ == "__main__":
    main()
