"""Alternative attribute task sets, gamma matched on preservation (DreamSim cap), and image quality (FID / KID)."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from diffusion_ao.config import ATTR_TASK_SETS, SCREEN_ATTR_TASKS, Config, SteeringAttrConfig
from diffusion_ao.steering.attr.quality import fid, kid
from diffusion_ao.steering.attr.tasks import has_any_word, parse_tasks


@pytest.fixture(autouse=True)
def _clean_path_env(monkeypatch):
    from diffusion_ao.paths import PATH_ENV

    for var in PATH_ENV.values():
        monkeypatch.delenv(var, raising=False)


def _load_script(name: str, mod_name: str):
    path = Path(__file__).resolve().parents[1] / "scripts" / name
    spec = importlib.util.spec_from_file_location(mod_name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


# ---- candidate task sets ----------------------------------------------------------------------------


def test_screen2_tasks():
    tasks = parse_tasks(ATTR_TASK_SETS["screen2"])
    names = [t.name for t in tasks]
    assert len(names) == 10 and len(set(names)) == 10 and names[0] == "style_pencil"
    old = {t["name"]: t for t in ATTR_TASK_SETS["screen"]}
    assert not set(names[1:]) & set(old)                                    # the 9 new tasks do not reuse existing names
    assert next(t for t in SCREEN_ATTR_TASKS if t["name"] == "style_pencil") is ATTR_TASK_SETS["screen2"][0]
    judges = [t.judge for t in parse_tasks(ATTR_TASK_SETS["screen"])] + [t.judge for t in tasks[1:]]
    assert len(set(judges)) == len(judges)
    for t in tasks:
        assert len(t.answers) == len(t.questions) == 3 and t.directions == ("add",)
        assert has_any_word(t.positive, t.exclude)                          # sentences containing the phrase's words are excluded from build/eval sets
        assert t.positive != t.negative and t.positive.startswith(", ")
    sa = SteeringAttrConfig(task_set="screen2")
    assert [t["name"] for t in sa.tasks] == names


def test_screen3_tasks():
    tasks = parse_tasks(ATTR_TASK_SETS["screen3"])                         # 8 candidate tasks
    names = [t.name for t in tasks]
    assert names == ["cluttered", "high_key", "silhouette", "mono", "view_topdown", "style_pencil", "style_pixel", "night"]
    others = [t for k, ts in ATTR_TASK_SETS.items() if k != "screen3" for t in ts]
    by_name = {t["name"]: t for t in others}
    for t in ATTR_TASK_SETS["screen3"][3:]:                                # the 5 existing tasks reuse their definitions (same judge prompt)
        assert by_name[t["name"]] is t
    new = tasks[:3]
    assert not {t.name for t in new} & set(by_name)
    assert not {t.judge for t in new} & {t["judge"] for t in others}
    for t in new:
        assert len(t.answers) == len(t.questions) == 3 and t.directions == ("add",)
        assert has_any_word(t.positive, t.exclude) and t.positive != t.negative and t.positive.startswith(", ")
    assert len(SteeringAttrConfig(task_set="screen3").tasks) == 8


def test_screen4_tasks():
    tasks = parse_tasks(ATTR_TASK_SETS["screen4"])                         # 8 candidate attributes that are not global image tone
    names = [t.name for t in tasks]
    assert names == ["color_red", "age", "smile", "night", "winter", "rain", "add_dog", "bg_ocean"]
    others = {t["name"]: t for k, ts in ATTR_TASK_SETS.items() if k != "screen4" for t in ts}
    for t in ATTR_TASK_SETS["screen4"][:6]:                                # the 6 existing tasks reuse their definitions
        assert others[t["name"]] is t
    new = tasks[6:]
    assert not {t.name for t in new} & set(others)
    assert not {t.judge for t in new} & {t["judge"] for t in others.values()}
    for t in new:
        assert len(t.answers) == len(t.questions) == 3 and t.directions == ("add",) and t.edit is None
        assert has_any_word(t.positive, t.exclude) and t.positive != t.negative and t.positive.startswith(", ")
    dog = new[0]
    assert dog.negative == "" and dog.neg_of({"text": "a cottage by a lake."}) == "a cottage by a lake"
    assert len(SteeringAttrConfig(task_set="screen4").tasks) == 8
    with pytest.raises(ValueError, match="negative"):                      # a missing negative-phrase key is rejected (empty is allowed)
        SteeringAttrConfig(tasks=[{k: v for k, v in ATTR_TASK_SETS["screen4"][7].items() if k != "negative"}])


# ---- gamma matched on preservation --------------------------------------------------------------------


def _dev(tmp_path: Path):
    """dev runs of 103 (gd) and 104 (ev). ao_lora has gamma 0.5, 1, 2 (DreamSim 0.1, 0.25, 0.5); vlm_lora exceeds the cap at every gamma."""
    gd, ev = tmp_path / "gd", tmp_path / "ev"
    gd.mkdir()
    ev.mkdir()
    man, pres, met = [], [], []
    for m, alphas, dss, oks in (("ao_lora", (0.5, 1.0, 2.0), (0.1, 0.25, 0.5), (0.2, 0.4, 0.9)),
                                ("vlm_lora", (0.5, 1.0), (0.4, 0.6), (0.1, 0.3))):
        for a, ds, ok in zip(alphas, dss, oks):
            for i in range(2):
                img = f"images/dev/add/minimal/{m}/a{a:g}/p{i}_0.png"
                man.append({"task": "minimal", "direction": "add", "method": m, "alpha": a, "image": img})
                pres.append({"key": f"/x/{gd.name}/{img}", "lpips": 0.1, "dreamsim": ds + (0.02 if i else -0.02)})
            met.append(f"dev,minimal,add,{m},{a},2,{ok},{ok},,,0\n")
    man.append({"task": "minimal", "direction": "add", "method": "none", "alpha": None,
                "image": "images/dev/add/minimal/none/p0_0.png"})
    met.append("dev,minimal,add,none,,2,0.1,0.1,,,0\n")
    _jsonl(gd / "manifest.jsonl", man)
    _jsonl(ev / "preserve.jsonl", pres + [{"key": f"/x/{gd.name}/images/dev/add/minimal/ao_lora/a1/p0_0.png#s0",
                                           "lpips": 0.0, "dreamsim": 9.0}])
    (ev / "metrics.csv").write_text("set,task,direction,method,alpha,n,success,success_ok,changed,local_changed,flagged\n"
                                    + "".join(met))
    (gd / "operating_points.json").write_text(json.dumps({"points": {}}))
    return gd, ev


def test_alpha_max_dreamsim(tmp_path):
    gen = _load_script("103_attr_steer_generate.py", "attr_steer_gen103_alt")
    gd, ev = _dev(tmp_path)
    ds = gen.mean_dreamsim(ev, gd, "ao_lora")
    assert ds[("minimal", "add", 1.0)] == pytest.approx(0.25) and len(ds) == 3      # "#s0" rows are not used
    free = gen.best_success_ok(ev, "ao_lora")
    assert free[("minimal", "add")]["alpha"] == 2.0
    cap = gen.best_success_ok(ev, "ao_lora", ds, 0.30)[("minimal", "add")]
    assert cap["alpha"] == 1.0 and cap["capped"] and cap["dreamsim"] == pytest.approx(0.25)
    v = gen.best_success_ok(ev, "vlm_lora", gen.mean_dreamsim(ev, gd, "vlm_lora"), 0.30)[("minimal", "add")]
    assert v["alpha"] == 0.5 and not v["capped"]                                       # cap not met -> smallest DreamSim
    tasks = parse_tasks(ATTR_TASK_SETS["screen"], ["minimal"])
    al, used = gen.alphas_from(gd, "ao_lora", tasks, ["add"], "success_ok", ev, 0.30)
    assert al[("minimal", "add")] == [1.0] and "mean DreamSim <= 0.3" in used[0]["how"]
    al, used = gen.alphas_from(gd, "vlm_lora", tasks, ["add"], "success_ok", ev, 0.30)
    assert al[("minimal", "add")] == [0.5] and "lowest mean" in used[0]["how"]
    al, _ = gen.alphas_from(gd, "ao_lora", tasks, ["add"], "success_ok", ev)          # without a cap: unchanged behavior
    assert al[("minimal", "add")] == [2.0]


def test_own_alpha_methods(tmp_path):
    gen = _load_script("103_attr_steer_generate.py", "attr_steer_gen103_own")
    variants = {"ao_lora": {"kind": "lora"}, "vlm_lora": {"kind": "lora"}}
    methods = ["ao_lora", "vlm_lora", "ao_opt", "diffmean", "random"]
    assert gen.own_alpha_methods(methods, variants, True, None) == ["ao_lora", "vlm_lora"]
    assert gen.own_alpha_methods(methods, variants, True, "diffmean,shift") == ["ao_lora", "vlm_lora", "diffmean"]
    assert gen.own_alpha_methods(methods, variants, False, "diffmean") == ["diffmean"]
    gd, ev = _dev(tmp_path)                    # vector methods can also pick alpha from their own dev rows in 104
    with open(ev / "metrics.csv", "a") as f:
        f.write("dev,minimal,add,diffmean,0.01,2,0.3,0.3,,,0\ndev,minimal,add,diffmean,0.02,2,0.5,0.4,,,0\n")
    al, used = gen.alphas_from(gd, "diffmean", parse_tasks(ATTR_TASK_SETS["screen"], ["minimal"]), ["add"], "success_ok", ev)
    assert al[("minimal", "add")] == [0.02] and "diffmean" in used[0]["how"]


def test_reuse_rows(tmp_path):
    gen = _load_script("103_attr_steer_generate.py", "attr_steer_gen103_reuse")
    old = tmp_path / "old"
    old.mkdir()
    _jsonl(old / "manifest.jsonl", [{"image": "images/eval/add/t/none/p0_100.png"},
                                     {"image": "images/eval/add/t/ao_lora/a1.5/p0_100.png"}])
    rows = [{"method": "none", "image": "images/eval/add/t/none/p0_100.png"},
            {"method": "ao_lora", "image": "images/eval/add/t/ao_lora/a1/p0_100.png"}]
    man = tmp_path / "new" / "manifest.jsonl"
    man.parent.mkdir()
    out, n = gen.reuse_rows(rows, old, man)
    assert n == 1 and out[0]["image"] == str(old / rows[0]["image"]) and out[1]["image"] == rows[1]["image"]
    assert [r["image"] for r in gen.read_jsonl(man)] == [str(old / rows[0]["image"])]
    assert Path(man.parent / out[0]["image"]) == old / rows[0]["image"]                # d / absolute path = absolute path
    gen.reuse_rows(rows, old, man)                                                     # no duplicates on a second run (--resume)
    assert len(gen.read_jsonl(man)) == 1


# ---- FID / KID ---------------------------------------------------------------------------------------


def test_fid_kid():
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=(400, 16)), rng.normal(size=(400, 16))
    c = rng.normal(loc=1.0, size=(400, 16))
    assert fid(a, b) < 0.5 < 5 < fid(a, c)
    km, ks = kid(a, b, n_subsets=20, subset_size=100)
    kc, _ = kid(a, c, n_subsets=20, subset_size=100)
    assert abs(km) < 0.05 and kc > 0.5 and ks >= 0


def test_quality_pooled_groups():
    q = _load_script("116_attr_steer_quality.py", "attr_steer_q116")
    rows = [{"task": "a", "method": "ao_lora", "alpha": 1.0}, {"task": "b", "method": "ao_lora", "alpha": 2.0},
            {"task": "a", "method": "shift", "alpha": 0.0}, {"task": "a", "method": "shift", "alpha": 1.0},
            {"task": "b", "method": "shift", "alpha": 1.0}, {"task": "a", "method": "none", "alpha": None}]
    g = q.pooled_groups(rows)
    assert g[("ao_lora", "eval gamma")] == [0, 1]                    # one alpha per task -> pooled
    assert g[("shift", 0.0)] == [2] and g[("shift", 1.0)] == [3, 4]  # two alphas for a task -> per alpha
    assert g[("none", "eval gamma")] == [5]


def test_quality_gen_rows_dedup(tmp_path):
    q = _load_script("116_attr_steer_quality.py", "attr_steer_q116b")
    d1, d2 = tmp_path / "g1", tmp_path / "g2"
    d1.mkdir()
    d2.mkdir()
    base = {"task": "t", "direction": "add", "prompt_id": "coco-1", "seed": 100, "source": "coco"}
    _jsonl(d1 / "manifest.jsonl", [{**base, "method": "none", "alpha": None, "image": "a.png"},
                                    {**base, "method": "ao_lora", "alpha": 1.0, "image": "b.png"},
                                    {**base, "source": "heldout", "method": "ao_lora", "alpha": 1.0, "image": "c.png"}])
    _jsonl(d2 / "manifest.jsonl", [{**base, "method": "none", "alpha": None, "image": str(d1 / "a.png")},
                                    {**base, "method": "shift", "alpha": 1.0, "image": "d.png"}])
    rows = q.gen_rows([d1, d2], "coco", None)
    assert [r["method"] for _, r in rows] == ["none", "ao_lora", "shift"]
    assert q.gen_rows([d1, d2], "coco", {"x"}) == []
    assert Config().steering_attr.task_set == "global"
