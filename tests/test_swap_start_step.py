"""Varying the step at which the swap starts: 110 --from-steps / --allp / preserve,
123 --keep, and the per-start-step tables."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from diffusion_ao.api.clients import ChatResponse
from diffusion_ao.block_roles.io import save_prompt
from diffusion_ao.minimal_pairs.swap import PER_PAIR, VLM, SwapController, swap_candidates
from diffusion_ao.minimal_pairs.vlm_validity import KEEP_VALUES, SCHEMA, parse_validity, validity_request
from diffusion_ao.reporting import ExperimentRun
from test_ao_vs_x0 import _own_run, _pairs, _script
from test_vlm_broken_judge import CONFIG, VALS, _load_123, _smooth


@pytest.fixture(autouse=True)
def _clean_path_env(monkeypatch):
    from diffusion_ao.paths import PATH_ENV

    for var in PATH_ENV.values():
        monkeypatch.delenv(var, raising=False)


def test_parse_starts_and_extra_starts():
    mod = _script("110_swap_success")
    assert mod.parse_starts(None, 28) == (0,) and mod.parse_starts("13,0,6,6", 28) == (0, 6, 13)
    for bad in ("28", "-1", ","):
        with pytest.raises(SystemExit):
            mod.parse_starts(bad, 28)
    assert [mod.start_mode(s) for s in (0, 3, 21)] == ["all", "f03", "f21"]
    assert [mod.start_of(m) for m in ("all", "f03", "f21", "s06", "r06_27")] == [0, 3, 21, None, None]
    items = ["t13ao=/r13:4,16@13", "t21ao=/r21@21,13", "t6ao=/r6:4"]
    assert mod.parse_extra_ao(items, [4, 64]) == (("t13ao", "/r13", (4, 16)), ("t21ao", "/r21", (4, 64)),
                                                   ("t6ao", "/r6", (4,)))
    assert mod.parse_extra_starts(items) == {"t13ao": (13,), "t21ao": (13, 21)}


def test_controller_from_step_modes():
    ctrl = SwapController([], 6, None, {"f13": set(range(13, 28))})
    assert ctrl.modes(12) == {"all"} and ctrl.modes(6) == {"all", "single"}
    assert ctrl.modes(13) == {"all", "f13"} and ctrl.modes(27) == {"all", "f13"} and ctrl.modes(None) == frozenset()


def test_plan_detect_from_steps_rows(tmp_path):
    mod = _script("110_swap_success")
    ao, x0 = _own_run(tmp_path, "ao"), _own_run(tmp_path, "x0")
    _i0, conds0, modes0 = mod.plan_detect(_pairs(), str(ao), str(x0), [2, 4], 0)
    items, conds, modes = mod.plan_detect(_pairs(), str(ao), str(x0), [2, 4], 0, starts=(0, 6), n_steps=28, allp=True,
                                          extra_ao=(("t13ao", str(ao), (2,)),), extra_starts={"t13ao": (6,)})
    assert modes0 is None and modes == {"f06": set(range(6, 28))}
    names = [c.name for c in conds]
    k_all = len(swap_candidates(mod.load_map(str(ao))[1]))
    assert names[:6] == [c.name for c in conds0]                       # all-step rows keep the same order as before
    assert names[6:12] == ["f06_ao2", "f06_ao4", "f06_x02", "f06_x04", "f06_randm2", "f06_randm4"]
    assert "f06_t13ao2" in names and "all_t13ao2" not in names          # only the @ steps
    assert names[-2:] == [f"all_allp{k_all}", f"f06_allp{k_all}"]
    it = items[0]
    for sel in ("ao4", "x04", "randm4"):
        assert it.components[f"f06_{sel}"] == it.components[f"all_{sel}"]
    assert len(it.components[f"f06_allp{k_all}"]) == k_all and "allp" not in it.selection["missing"]
    with pytest.raises(SystemExit):                                     # the @ steps must be within --from-steps
        mod.plan_detect(_pairs(), str(ao), str(x0), [2], 0, starts=(0, 6), extra_ao=(("t13ao", str(ao), (2,)),),
                        extra_starts={"t13ao": (13,)})


def _frame(pids: list[str], starts: list[int], ks: list[int]) -> pd.DataFrame:
    """ao fails for s >= 6, x0 always fails, randm always fails, allp always succeeds."""
    rows = []
    for pid in pids:
        for s in starts:
            m = "all" if s == 0 else f"f{s:02d}"
            for sel, kk in (("ao", ks), ("x0", ks), ("randm", ks), ("allp", [99])):
                for k in kk:
                    ok = sel == "allp" or (sel == "ao" and s < 6)
                    rows.append({"pair_id": pid, "attribute": pid.split("-")[0], "condition": f"{m}_{sel}{k}", "mode": m,
                                 "sel": sel, "k": k, "lam": 1.0, "s": 1.0 if ok else -1.0, "s_a": -1.0, "s_b": 1.0,
                                 "broken": False, "success": ok, "missing": False})
    return pd.DataFrame(rows)


def test_write_start_summary_tables(tmp_path):
    mod = _script("110_swap_success")
    pids = [f"door_color-p{i}" for i in range(4)]
    run = ExperimentRun(name="t", results_root=str(tmp_path))
    frame = _frame(pids, [0, 3, 6], [2, 4])
    pre = [{"pair_id": p, "image": c, "lpips_a": 0.2 if c.startswith("f") else 0.5, "lpips_b": 0.4, "ds_a": 0.1,
            "ds_b": 0.2, "pix_a": 0.1, "pix_b": 0.1} for p in pids for c in [*frame["condition"].unique(), "a"]]
    pre += [{"pair_id": p, "image": "b", "lpips_a": 0.5, "lpips_b": 0.0, "ds_a": 0.2, "ds_b": 0.0, "pix_a": 0.1,
             "pix_b": 0.0} for p in pids]
    pd.DataFrame(pre).to_csv(run.dir / mod.PRESERVE, index=False)
    mod.write_start_summary(run, frame, [2, 4], 50)
    tables = dict(run._tables)
    rates = next(v for t, v in tables.items() if t.startswith("start step x selection"))
    r = {(x["start"], x["sel"], x["k"]): x for x in rates}
    assert r[(3, "ao", 2)]["rate"] == 1.0 and r[(6, "ao", 2)]["rate"] == 0.0 and r[(0, "allp", 99)]["rate"] == 1.0
    assert r[(3, "ao", 2)]["median ρ LPIPS"] == 0.4 and r[(0, "ao", 2)]["median ρ LPIPS"] == 1.0
    assert r[(3, "ao", 2)]["near a (LPIPS)"] == 1.0 and r[(0, "ao", 2)]["near a (LPIPS)"] == 0.0
    vs0 = next(v for t, v in tables.items() if t.startswith("start step s - all steps"))
    d = {(x["selection"], x["start_step"]): x for x in vs0}
    assert d[("ao", 6)]["Δ"] == -1.0 and d[("ao", 3)]["Δ"] == 0.0 and d[("allp", 6)]["Δ"] == 0.0
    diffs = next(v for t, v in tables.items() if t.startswith("per start step"))
    assert {(x["start_step"], x["diff"]) for x in diffs} >= {(0, "ao - x0"), (6, "ao - randm")}
    assert (run.dir / "plots" / "start_steps.png").exists() and (run.dir / "plots" / "start_steps_rho.png").exists()


def test_run_preserve_appends_and_skips(tmp_path, monkeypatch):
    import diffusion_ao.steering.attr.metrics as metrics

    mod = _script("110_swap_success")

    class _Fake:
        def __init__(self, *a, **k):
            pass

        def pairs(self, imgs, refs):
            d = [float(np.abs(np.asarray(i, np.float32) - np.asarray(r, np.float32)).mean()) for i, r in zip(imgs, refs)]
            return d, [x / 2 for x in d]

    monkeypatch.setattr(metrics, "PreserveMetrics", _Fake)
    run = ExperimentRun(name="t", results_root=str(tmp_path))
    for pid in ("p0", "p1"):
        names = ["b", "a", "f06_ao2"]
        (run.dir / "images" / pid).mkdir(parents=True)
        for i, n in enumerate(names):
            _smooth(run.dir / "images" / pid / f"{n}.png", 10 * i)
        save_prompt(run.dir, pid, [{"x": 1}], {"pair_id": pid, "images": {n: f"images/{pid}/{n}.png" for n in names}},
                    subdir=PER_PAIR, id_key="pair_id")

    class _Args:
        device = "cpu"

    cfg = type("C", (), {"hf_home": str(tmp_path)})()
    assert mod.run_preserve(_Args, cfg, run) == 2 and mod.run_preserve(_Args, cfg, run) == 0
    p = pd.read_csv(run.dir / mod.PRESERVE)
    assert len(p) == 6 and set(p.columns) == set(mod.PRESERVE_COLUMNS)
    a = p[p["image"] == "a"]
    assert (a["lpips_a"] == 0).all() and (a["pix_a"] == 0).all() and (a["lpips_b"] > 0).all()


def test_validity_request_keep():
    tg = {"question": "What color is the door?", "values": ["red", "blue"], "ref_values": ["red", "blue"]}
    base = validity_request("x.png", ["a.png", "b.png"], tg)
    req = validity_request("x.png", ["a.png", "b.png"], tg, keep=True)
    assert "keep" not in base["schema"]["properties"] and base["messages"][1]["content"] in req["messages"][1]["content"]
    assert req["schema"]["properties"]["keep"]["enum"] == list(KEEP_VALUES) and "keep" in req["schema"]["required"]
    assert validity_request("x.png")["schema"] == SCHEMA
    with pytest.raises(ValueError):
        validity_request("x.png", ["a.png"], tg, keep=True)
    resp = ChatResponse(text="", parsed={"subject": "x", "verdict": "ok", "reason": "r", "target": "Blue", "keep": "Both"})
    assert parse_validity(resp, ["red", "blue"], keep=True) == {"verdict": "ok", "subject": "x", "reason": "r",
                                                               "target": "blue", "keep": "both"}
    assert "keep" not in parse_validity(resp, ["red", "blue"])
    assert parse_validity(ChatResponse(text="", parsed={"verdict": "ok", "keep": "3"}), keep=True)["keep"] is None


def _start_run(root: Path, pids: list[str]) -> Path:
    """all-step (all) and f06 for ao / x0 x k 2, all components. Every s is > 0."""
    for pid in pids:
        d = root / "images" / pid
        d.mkdir(parents=True, exist_ok=True)
        conds = [{"name": f"{m}_{s}{k}", "mode": m, "sel": s, "k": k, "repl": "b", "lam": 1.0}
                 for m in ("all", "f06") for s, k in (("ao", 2), ("x0", 2), ("allp", 9))]
        names = ["b", "a", *[c["name"] for c in conds]]
        for i, n in enumerate(names):
            _smooth(d / f"{n}.png", i)
        attr = pid.split("-")[0]
        va, vb = VALS[attr]
        meta = {"pair_id": pid, "attribute": attr, "value_a": va, "value_b": vb, "conditions": conds,
                "images": {n: f"images/{pid}/{n}.png" for n in names}, "selection": {"missing": []}}
        save_prompt(root, pid, [{"x": 1}], meta, subdir=PER_PAIR, id_key="pair_id")
        scores = {n: {va: 0.0, vb: -1.0 if n == "a" else 1.0} for n in names}
        save_prompt(root, pid, [{"x": 1}], {"pair_id": pid, "scores": scores}, subdir=VLM, id_key="pair_id")
    return root


class _KeepVlm:
    """Condition images: all rows show scene b ("2"), f06 rows show a ("1"); x0 shows b even for f06. The target is always v_b."""
    model = "fake"

    def __init__(self):
        self.n, self.keep_reqs = 0, 0

    def generate_many(self, reqs, max_concurrency=1, desc=""):
        self.n += len(reqs)
        out = []
        for r in reqs:
            path = Path(r["images"][-1])
            name, (_va, vb) = path.stem, VALS[path.parent.name.split("-")[0]]
            parsed = {"subject": "x", "verdict": "ok", "reason": "r", "target": vb}
            if "keep" in r["schema"]["properties"]:
                self.keep_reqs += 1
                parsed["keep"] = "1" if name.startswith("f06") and "_x0" not in name else "2"
            out.append(ChatResponse(text="", parsed=parsed))
        return out

    def usage_summary(self):
        return {"requests": self.n}


def test_123_keep_and_start_tables(tmp_path, monkeypatch):
    import diffusion_ao.t3.label as label

    pids = [f"{a}-p{i}" for a in VALS for i in range(3)]
    src = _start_run(tmp_path / "src", pids)
    runs = tmp_path / "fake.runs"
    runs.write_text(f"S={src}\n", encoding="utf-8")
    fake = _KeepVlm()
    monkeypatch.setattr(label, "make_label_vlm", lambda *a, **k: fake)
    s123 = _load_123()
    emit = tmp_path / "emit"
    monkeypatch.setattr(sys, "argv", ["123", "--config", str(CONFIG), "--runs", f"{runs}:S", "--results-root",
                                      str(tmp_path / "res"), "--bootstrap", "50", "--workers", "2", "--keep",
                                      "--emit-run-dir", str(emit)])
    s123.main()
    rd = Path(emit.read_text().strip())
    assert fake.n == 6 * 8 and fake.keep_reqs == 6 * 6                   # keep is not asked for a / b
    m = pd.read_csv(rd / "fake" / "S" / "metrics.csv")
    assert m["success"].all() and m["success_api"].all()
    keep = m.set_index("condition").groupby(level=0)["api_keep"].first().to_dict()
    assert keep["f06_ao2"] == "a" and keep["all_ao2"] == "b" and keep["f06_x02"] == "b"
    assert m.loc[m["condition"] == "f06_ao2", "success_keep"].all() and not m.loc[m["condition"] == "all_ao2", "success_keep"].any()
    text = (rd / "summary.md").read_text(encoding="utf-8")
    assert "swap by start step" in text and "attribute only (VLM broken, scene a)" in text and "scene a or both" in text
    labs = [json.loads(x) for x in (rd / "fake" / "S" / s123.LABELS).read_text().splitlines()]
    assert {r.get("keep") for r in labs if r["image"] not in ("a", "b")} == {"1", "2"}
    with pytest.raises(SystemExit):                                       # keep needs 2 reference images
        monkeypatch.setattr(sys, "argv", ["123", "--config", str(CONFIG), "--runs", f"{runs}:S", "--keep", "--refs", "a"])
        s123.main()
