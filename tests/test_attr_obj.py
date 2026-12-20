"""Object-attribute tasks: task fields, LLM rewrites, multiple controls, gate 0, judge locality,
and the 101-107 end-to-end run. Also checks the existing 4 tasks behave unchanged."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from diffusion_ao.block_roles.ao import AoReader
from diffusion_ao.config import Config, SteeringAttrConfig
from diffusion_ao.steering.attr.edit import assemble, check_phrase, edit_for, edit_request, fix_article
from diffusion_ao.steering.attr.judge import SCHEMA, fill_subject, judge_request, local_changed, parse_judge
from diffusion_ao.steering.attr.opt import AoObjective, contrast, negatives
from diffusion_ao.steering.attr.tasks import DIRECTIONS, parse_tasks, select_prompts
from diffusion_ao.steering.objective import AoScorer
from test_steering import fake_backend, tiny_oracle

TEXTS = ["a cat", "a red cat", "a dog", "a red dog"]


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


def _obj_tasks():
    return {t.name: t for t in parse_tasks(SteeringAttrConfig(task_set="object").tasks)}


# ---- config and tasks -------------------------------------------------------------------------------


def test_object_task_set_and_global_unchanged():
    g = Config().steering_attr
    assert g.task_set == "global" and [t["name"] for t in g.tasks] == ["night", "winter", "dark", "rain"]
    for t in parse_tasks(g.tasks):
        assert t.edit is None and t.directions == DIRECTIONS and t.keep == () and t.locality == ()
        x = {"id": "p", "text": "a cat."}
        assert t.pos_of(x) == t.with_positive("a cat.") and t.neg_of(x) == t.with_negative("a cat.")
        assert t.base_text(x, "add") == "a cat." and t.base_text(x, "cancel") == t.with_positive("a cat.")
        assert t.cancel_negative_prompt() == t.positive.strip(" ,")
    ob = _obj_tasks()
    assert list(ob) == ["color_red", "color_blue", "age", "smile"]
    red = ob["color_red"]
    assert red.edit == ("color", "red", None) and red.directions == ("add",) and red.dirs(["add", "cancel"]) == ["add"]
    assert isinstance(red.answers[0][1], tuple) and "Blue." in red.answers[0][1] and "Red." not in red.answers[0][1]
    assert "{subject}" in red.judge and red.locality[0][0] == "background_color"
    assert ob["age"].dirs(["add", "cancel"]) == ["add", "cancel"] and ob["age"].cancel_negative_prompt() == "elderly, old"
    x = {"id": "p", "text": "a car", "pos": "a red car", "subject": "car"}
    assert red.pos_of(x) == "a red car" and red.neg_of(x) == "a car" and red.base_text(x, "add") == "a car"
    with pytest.raises(KeyError):
        red.pos_of({"id": "q", "text": "a car"})
    with pytest.raises(ValueError):
        SteeringAttrConfig(task_set="bogus")
    with pytest.raises(ValueError):
        SteeringAttrConfig(tasks=[{"name": "x", "edit": {"family": "shape", "pos": "round"}, "questions": ["q"],
                                   "judge": "j"}])
    with pytest.raises(ValueError):
        SteeringAttrConfig(tasks=[{"name": "x", "edit": {"family": "color", "pos": "red"}, "questions": ["q"],
                                   "judge": "j", "directions": ["sideways"]}])
    with pytest.raises(ValueError):                       # empty a⁻ list
        SteeringAttrConfig(tasks=[{"name": "x", "edit": {"family": "color", "pos": "red"}, "questions": ["q"],
                                   "judge": "j", "answers": [["a", []]]}])


# ---- LLM rewrites -------------------------------------------------------------------------------------


def test_edit_phrase_checks_and_assemble():
    assert check_phrase("vintage car", "red vintage car", "red")
    assert not check_phrase("vintage car", "red car", "red")                 # dropped the original word
    assert not check_phrase("car", "blue car", "red")                         # value word missing
    assert not check_phrase("car", "shiny bright cherry red sports car", "red")   # too many added words
    assert check_phrase("woman", "woman with a neutral expression", "neutral")
    assert check_phrase("woman", "old woman", "elderly") and check_phrase("man", "smiling man", "smiling")
    assert fix_article("a ", "elderly woman") == "an " and fix_article("An ", "young man") == "A "
    assert fix_article("the ", "elderly woman") == "the "
    assert assemble("A woman reads a book", "woman", "elderly woman") == "An elderly woman reads a book"
    assert assemble("a car by the river", "truck", "red truck") is None
    assert edit_request("color", "a car")["schema"]["required"][:2] == ["kind", "subject"]
    with pytest.raises(ValueError):
        edit_request("shape", "a car")


def test_edit_for_conditions():
    ob = _obj_tasks()
    ann = {"kind": "vehicle", "subject": "car", "states_color": False, "usual_colors": [], "red": "red car",
           "blue": "blue car"}
    got = edit_for(ob["color_red"], "a car by the river", ann)
    assert got == {"subject": "car", "kind": "vehicle", "neg": None, "pos": "a red car by the river"}
    assert edit_for(ob["color_red"], "a car by the river", {**ann, "kind": "animal"}) is None
    assert edit_for(ob["color_red"], "a car by the river", {**ann, "states_color": True}) is None
    assert edit_for(ob["color_red"], "a car by the river", {**ann, "usual_colors": ["red"]}) is None   # e.g. fire engines
    assert edit_for(ob["color_blue"], "a car by the river", {**ann, "usual_colors": ["red"]})["pos"] == \
        "a blue car by the river"
    assert edit_for(ob["color_red"], "a car by the river", {**ann, "subject": "bus"}) is None
    assert edit_for(ob["color_red"], "a car by the river", None) is None
    pa = {"single_person": True, "face_visible": True, "subject": "woman", "states_age": False,
          "states_expression": False, "elderly": "elderly woman", "young": "young woman", "smiling": "smiling woman",
          "neutral": "woman with a neutral expression"}
    got = edit_for(ob["age"], "a woman reads a book", pa)
    assert got["pos"] == "an elderly woman reads a book" and got["neg"] == "a young woman reads a book"
    assert edit_for(ob["smile"], "a woman reads a book", pa)["neg"] == \
        "a woman with a neutral expression reads a book"
    assert edit_for(ob["age"], "a woman reads a book", {**pa, "states_age": True}) is None
    assert edit_for(ob["smile"], "a woman reads a book", {**pa, "states_age": True}) is not None   # irrelevant to the expression task
    assert edit_for(ob["smile"], "a woman reads a book", {**pa, "states_expression": True}) is None
    assert edit_for(ob["age"], "a woman reads a book", {**pa, "face_visible": False}) is None
    assert edit_for(ob["age"], "a woman reads a book", {**pa, "young": "woman"}) is None          # the opposite value is also required


def _pool(n: int, prefix: str, **kw) -> list[dict]:
    return [{"id": f"{prefix}{i}", "text": f"a shiny car number {i} parked outside", "seed": i, **kw} for i in range(n)]


def test_select_prompts_edit_and_global():
    ob = _obj_tasks()
    calls = []

    def annotate(family, texts):
        calls.append((family, len(texts)))
        out = []
        for t in texts:
            k = int(t.split()[4])
            ok = k % 3 != 0                                          # multiples of 3 have no subject
            out.append({"kind": "vehicle", "subject": "car" if ok else "", "states_color": False, "usual_colors": [],
                        "red": "red car", "blue": "blue car"})
        return out

    kw = dict(n_create=4, n_dev=2, n_judge=2, n_eval_heldout=3, n_eval_coco=2, eval_seeds=2, max_words=40, seed=0)
    s = select_prompts(ob["color_red"], _pool(40, "c", split="train"), _pool(60, "h"), {}, _pool(30, "k"),
                       annotate=annotate, **kw)
    assert len(s.create) == 4 and len(s.dev) == 2 and len(s.judge_check) == 2 and len(s.eval) == (3 + 2) * 2
    for x in s.create + s.dev + s.eval:
        assert x["subject"] == "car" and x["pos"] == x["text"].replace("car", "red car", 1)
        assert x["neg"] is None and x["kind"] == "vehicle" and int(x["text"].split()[4]) % 3 != 0
    assert all(f == "color" for f, _ in calls)
    with pytest.raises(ValueError):                        # still not enough at the LLM query cap (8x the required count)
        select_prompts(ob["color_red"], _pool(40, "c", split="train"), _pool(60, "h"), {}, _pool(30, "k"),
                       annotate=lambda f, ts: [None] * len(ts), **kw)
    with pytest.raises(ValueError):
        select_prompts(ob["color_red"], _pool(40, "c", split="train"), _pool(60, "h"), {}, _pool(30, "k"), **kw)

    def boom(*a):
        raise AssertionError("LLM was called for an existing task")

    night = parse_tasks(Config().steering_attr.tasks, ["night"])[0]
    a = select_prompts(night, _pool(40, "c", split="train"), _pool(60, "h"), {}, _pool(30, "k"), **kw)
    b = select_prompts(night, _pool(40, "c", split="train"), _pool(60, "h"), {}, _pool(30, "k"), annotate=boom, **kw)
    assert a.as_dict() == b.as_dict() and set(a.create[0]) == {"id", "text", "seed", "source"}


# ---- multiple controls ---------------------------------------------------------------------------------


def test_contrast_multi_negative():
    lp = torch.tensor([-1.0, -2.0, -0.5, -3.0, -1.5])
    got = contrast(lp, [2, 3])
    assert torch.allclose(got[0], torch.tensor(1.0))
    assert torch.allclose(got[1], torch.tensor(-0.5) - torch.logsumexp(torch.tensor([-3.0, -1.5]), 0))
    assert negatives("x") == ["x"] and negatives(("a", "b")) == ["a", "b"]


def test_ao_objective_single_negative_list_matches_string():
    be = fake_backend(TEXTS, guidance=3.0, n_steps=6)
    be.transformer.requires_grad_(False)
    reader = AoReader(AoScorer(tiny_oracle(), device="cpu", stream="img"), float(be.sigmas[3]), 3)
    obj = AoObjective(reader, step=3, read_layer=2, inject_layer=1)
    emb = be.embeds_for(["a cat"])
    x_t = be.prefix(be.initial([1]), emb, 3)
    grads, infos = [], []
    for neg in (["day", "dusk"], [("day",), ("dusk",)]):
        u = torch.zeros(1, 16, requires_grad=True)
        infos.append(obj.main_backward(be, x_t, emb, u * 2.0 + 0.1, ["what time ?", "when ?"], ["night", "dark"], neg,
                                       1.0, 1.0))
        grads.append(u.grad.clone())
    assert torch.allclose(grads[0], grads[1]) and abs(infos[0]["loss"] - infos[1]["loss"]) < 1e-6
    u = torch.zeros(1, 16, requires_grad=True)
    info = obj.main_backward(be, x_t, emb, u * 2.0 + 0.1, ["what time ?"], ["night"], [("day", "dusk", "noon")],
                             -1.0, 1.0)
    assert np.isfinite(info["loss"]) and float(u.grad.abs().sum()) > 0


def test_vlm_objective_multi_negative_matches_direct():
    import torch.nn.functional as F

    from diffusion_ao.steering.attr.vlm_grad import VlmObjective
    from test_attr_steer_sgd import _FakeVlmScorer

    be = fake_backend(TEXTS, guidance=3.0, n_steps=6)
    be.transformer.requires_grad_(False)
    sc = _FakeVlmScorer()
    obj = VlmObjective(sc, step=3, inject_layer=1, guidance_scale=be.guidance_scale)
    emb = be.embeds_for(["a cat"])
    x_t = be.prefix(be.initial([1]), emb, 3)
    u = (0.3 * torch.randn(1, 16, generator=torch.Generator().manual_seed(2))).requires_grad_(True)
    obj.main_backward(be, x_t, emb, u * 2.0, ["q1"], ["aa"], [("c", "dddd", "ee")], 1.0, 0.5)
    g_two = u.grad.clone()
    u.grad = None
    with obj.injecting(be, u * 2.0):
        img, _ = obj._image(be, x_t, emb)
        lp = sc.row_logprobs(sc.encode(img), "q1", ["aa", "c", "dddd", "ee"])
        (F.softplus(-(lp[0] - torch.logsumexp(lp[1:], 0))) * 0.5).backward()
    assert torch.allclose(g_two, u.grad, rtol=1e-4, atol=1e-6) and float(g_two.abs().sum()) > 0


# ---- gate 0 -----------------------------------------------------------------------------------------


def test_answer_auc():
    from diffusion_ao.steering.attr.vectors import _auc, answer_auc

    assert _auc(np.array([2.0, 3.0]), np.array([0.0, 1.0])) == 1.0
    assert _auc(np.array([1.0, 1.0]), np.array([1.0, 1.0])) == 0.5
    assert _auc(np.array([0.0]), np.array([1.0])) == 0.0
    be = fake_backend(TEXTS, guidance=3.0, n_steps=6)
    reader = AoReader(AoScorer(tiny_oracle(), device="cpu", stream="img"), float(be.sigmas[3]), 3)
    task = parse_tasks([{"name": "c", "edit": {"family": "color", "pos": "red"}, "questions": ["what color ?"],
                         "answers": [["red", ["blue", "green"]]], "judge": "j"}])[0]
    items = [{"id": "1", "text": "a cat", "pos": "a red cat", "seed": 1},
             {"id": "2", "text": "a dog", "pos": "a red dog", "seed": 2}]
    got = answer_auc(be, reader, task, items, 3, 2)
    assert got["n"] == 2 and len(got["auc"]) == 1 and 0 <= got["auc_mean"] <= 1


# ---- judge ---------------------------------------------------------------------------------------------


def test_judge_locality_and_subject():
    old = judge_request("x.png", "Is it night?")
    assert old["schema"] is SCHEMA and "background_color" not in old["messages"][1]["content"]
    assert judge_request("x.png", "Is it night?", ())["messages"] == old["messages"]       # no locality = same request as before
    loc = (("background_color", "the dominant color of the background (not the car)", ("red", "blue")),)
    req = judge_request("x.png", fill_subject("Is the {subject} red?", "car"), loc)
    assert "Is the car red?" in req["messages"][1]["content"] and "background_color" in req["schema"]["required"]
    assert req["schema"]["properties"]["background_color"]["enum"] == ["red", "blue"]
    assert fill_subject("Is the {subject} red?", None) == "Is the main subject red?"
    resp = SimpleNamespace(parsed={"target": "Yes", "subject": "vehicle", "style": "photograph", "setting": "outdoor",
                                   "shot": "wide", "background_color": "Blue"}, text="")
    lab = parse_judge(resp, loc)
    assert lab["target"] == "yes" and lab["background_color"] == "blue"
    assert "background_color" not in parse_judge(resp)
    assert local_changed(lab, {**lab, "background_color": "red"}, ["background_color"]) == 1.0
    assert local_changed(lab, lab, ["background_color"]) == 0.0 and local_changed(lab, lab, []) is None


def test_raw_name_with_underscore_task():
    opt = _load_script("107_attr_steer_opt.py", "attr_steer_opt107_raw")
    assert opt.parse_raw_name("ao_opt_color_red_add") == ("ao_opt", "color_red", "add")
    assert opt.parse_raw_name("ao_opt_untrained_night_cancel") == ("ao_opt_untrained", "night", "cancel")
    assert opt.parse_raw_name("vlm_opt_age_add") == ("vlm_opt", "age", "add")
    with pytest.raises(ValueError):
        opt.parse_raw_name("ao_night_add")


def test_plan_rows_object_tasks():
    gen = _load_script("103_attr_steer_generate.py", "attr_steer_gen103_obj")
    ob = _obj_tasks()
    tasks = [ob["color_red"], ob["age"]]
    prompts = {"color_red": {"dev": [{"id": "d1", "text": "a car", "pos": "a red car", "subject": "car", "seed": 0}]},
               "age": {"dev": [{"id": "d2", "text": "a woman", "pos": "an elderly woman", "neg": "a young woman",
                                "subject": "woman", "seed": 1}]}}
    rows = gen.plan_rows(tasks, prompts, "dev", ["add", "cancel"], ["ao_opt"], [0.01])
    assert not [r for r in rows if r["task"] == "color_red" and r["direction"] == "cancel"]
    red = {r["method"]: r for r in rows if r["task"] == "color_red"}
    assert red["prompt"]["text"] == "a red car" and red["none"]["text"] == "a car" and red["ao_opt"]["subject"] == "car"
    canc = {r["method"]: r for r in rows if r["task"] == "age" and r["direction"] == "cancel"}
    assert canc["none"]["text"] == "an elderly woman" and canc["prompt"]["neg_text"] == "elderly, old"
    assert canc["opposite"]["text"] == "a young woman" and canc["ao_opt"]["text"] == "an elderly woman"
    night = parse_tasks(Config().steering_attr.tasks, ["night"])
    old = gen.plan_rows(night, {"night": {"dev": [{"id": "n", "text": "a cat", "seed": 0}]}}, "dev",
                        ["add", "cancel"], ["ao"], [0.01])
    assert all("subject" not in r for r in old) and len(old) == (2 + 1) + (3 + 1)


# ---- 101 -> 107 -> 103 -> 104 end to end (object-attribute tasks) ----------------------------------------


class _FakeJudge:
    model = "fake"

    def __init__(self):
        self.reqs = []

    def generate_many(self, reqs, max_concurrency=8, desc=""):
        self.reqs += reqs
        out = []
        for r in reqs:
            name = Path(r["images"][0]).as_posix()
            parsed = {"target": "yes" if ("/prompt/" in name or "ao_opt/" in name) else "no", "subject": "vehicle",
                      "style": "photograph", "setting": "outdoor", "shot": "wide"}
            if "background_color" in r["schema"]["properties"]:
                parsed["background_color"] = "red" if "ao_opt/" in name else "blue"
            out.append(SimpleNamespace(parsed=parsed, text=""))
        return out

    def usage_summary(self):
        return "{}"


def test_object_scripts_end_to_end(tmp_path, monkeypatch):
    cfg_path = tmp_path / "c.yaml"
    cfg_path.write_text(f"""run_name: t
paths:
  root: {tmp_path}
steering_attr:
  checkpoint: dummy
  read_layer: 2
  inject_layer: 1
  batch_size: 3
  inject_mode: norm
  keep_questions: ["what ?"]
  opt:
    rho: 0.5
    lr: 0.05
    steps: 2
    micro_batch: 1
    keep_pool: 1
    keep_per_step: 1
    max_new_tokens: 3
    gammas: [0.2, 0.8]
  tasks:
    - name: color_red
      edit: {{family: color, pos: red, neg: null}}
      kinds: [vehicle]
      directions: [add]
      questions: ["what color ?", "is it red ?"]
      answers: [["red", ["blue", "green"]], ["yes", "no"]]
      judge: "Is the {{subject}} red?"
      keep: ["what background ?"]
      locality:
        - {{name: background_color, description: "background (not the {{subject}})", values: [red, blue]}}
""", encoding="utf-8")
    p_run = tmp_path / "prep"
    p_run.mkdir()

    def it(i, text, seed, src):
        return {"id": i, "text": text, "seed": seed, "source": src, "subject": text.split()[-1],
                "pos": text.replace("a ", "a red ", 1), "neg": None, "kind": "vehicle"}

    sets = {"create": [it("c1", "a cat", 1, "train"), it("c2", "a dog", 2, "train")],
            "dev": [it("d1", "a cat", 0, "heldout")], "judge_check": [], "eval": [it("e1", "a dog", 100, "heldout")]}
    (p_run / "prompts.json").write_text(json.dumps({"color_red": sets}))
    (p_run / "scale.json").write_text(json.dumps({"scale": {"color_red": 2.0}}))

    def load_backend(cfg, texts, device):
        be = fake_backend(list(dict.fromkeys(texts + TEXTS)), guidance=3.0, n_steps=6)
        be.transformer.requires_grad_(False)
        return be

    oracle = tiny_oracle()
    prep = _load_script("101_attr_steer_prepare.py", "attr_steer_prep101")
    monkeypatch.setitem(sys.modules, "attr_steer_prep101", prep)
    monkeypatch.setattr(prep, "load_backend", load_backend)
    monkeypatch.setattr(prep, "resolve_step", lambda ckpt: 3)
    monkeypatch.setattr(prep, "load_reader", lambda cfg, ckpt, step, backend, variant, device: AoReader(
        AoScorer(oracle if variant == "trained" else tiny_oracle(), device="cpu", stream="img"),
        float(backend.sigmas[step]), step))
    emit = tmp_path / "emit.txt"
    # 101 --auc-from (gate 0 only)
    monkeypatch.setattr(sys, "argv", ["101", "--config", str(cfg_path), "--auc-from", str(p_run), "--device", "cpu",
                                      "--emit-run-dir", str(emit)])
    prep.main()
    a_run = Path(emit.read_text().strip())
    auc = json.loads((a_run / "auc.json").read_text())
    assert set(auc["tasks"]) == {"color_red"} and len(auc["tasks"]["color_red"]["auc"]) == 2
    assert "gate 0" in (a_run / "summary.md").read_text(encoding="utf-8")

    seen = []
    from diffusion_ao.steering.attr import opt as opt_mod

    real_keep_pool = opt_mod.keep_pool

    def spy_keep_pool(backend, objective, injector, items, questions, *a):
        seen.append(list(questions))
        return real_keep_pool(backend, objective, injector, items, questions, *a)

    opt = _load_script("107_attr_steer_opt.py", "attr_steer_opt107_obj")
    monkeypatch.setattr(opt, "keep_pool", spy_keep_pool, raising=False)
    monkeypatch.setattr(opt_mod, "keep_pool", spy_keep_pool)
    monkeypatch.setattr(sys, "argv", ["107", "--config", str(cfg_path), "--prepare-run", str(p_run), "--device", "cpu",
                                      "--methods", "ao_opt", "--emit-run-dir", str(emit)])
    opt.main()
    o_run = Path(emit.read_text().strip())
    vecs = torch.load(o_run / "checkpoints" / "vectors.pt")
    assert set(vecs["color_red"]) == {"ao_opt@add"}                         # color: add only
    assert seen and seen[0] == ["what ?", "what background ?"]

    gen = _load_script("103_attr_steer_generate.py", "attr_steer_gen103_obj2")
    monkeypatch.setattr(sys, "argv", ["103", "--config", str(cfg_path), "--prepare-run", str(p_run), "--vectors-run",
                                      str(o_run), "--set", "dev", "--methods", "ao_opt", "--alphas", "0.2,0.8",
                                      "--device", "cpu", "--emit-run-dir", str(emit)])
    gen.main()
    g_dev = Path(emit.read_text().strip())
    man = [json.loads(l) for l in (g_dev / "manifest.jsonl").read_text().splitlines()]
    assert len(man) == 2 + 2 and {r["direction"] for r in man} == {"add"}
    assert {r["text"] for r in man if r["method"] == "prompt"} == {"a red cat"}
    assert all(r["subject"] == "cat" for r in man)

    from diffusion_ao.steering.attr import metrics as metrics_mod
    from diffusion_ao.t3 import label as label_mod

    judge = _FakeJudge()
    monkeypatch.setattr(label_mod, "make_label_vlm", lambda *a, **k: judge)

    class _FakeMetrics:
        def __init__(self, *a, **k):
            pass

        def pairs(self, imgs, refs):
            return [0.1] * len(imgs), [0.2] * len(imgs)

        def clip_scores(self, imgs, texts):
            return [25.0] * len(imgs)

    monkeypatch.setattr(metrics_mod, "PreserveMetrics", _FakeMetrics)
    ev = _load_script("104_attr_steer_eval.py", "attr_steer_eval104_obj")
    monkeypatch.setattr(sys, "argv", ["104", "--config", str(cfg_path), "--gen-run", str(g_dev),
                                      "--emit-run-dir", str(emit)])
    ev.main()
    e_run = Path(emit.read_text().strip())
    assert all("Is the cat red?" in r["messages"][1]["content"] for r in judge.reqs)
    assert all("background (not the cat)" in r["messages"][1]["content"] for r in judge.reqs)
    import pandas as pd

    m = pd.read_csv(e_run / "metrics.csv")
    row = m[(m["method"] == "ao_opt") & (m["alpha"] == 0.2)].iloc[0]
    assert row["local_changed"] == 1.0 and row["success"] == 1.0
    summary = (e_run / "summary.md").read_text(encoding="utf-8")
    assert "locality (changed)" in summary and "Locality" in summary


def test_slider_uses_edited_texts(monkeypatch):
    """The 3 Concept Sliders training prompts are the original, the rewritten one (pos), and the opposite-value one (else the original)."""
    from diffusion_ao.steering.attr import slider as slider_mod

    be = fake_backend(TEXTS, guidance=3.0, n_steps=6)
    be.transformer.requires_grad_(False)
    task = parse_tasks([{"name": "c", "edit": {"family": "color", "pos": "red"}, "questions": ["q"], "judge": "j"}])[0]
    items = [{"text": "a cat", "pos": "a red cat", "seed": 1}, {"text": "a dog", "pos": "a red dog", "seed": 2}]
    seen = []
    real = be.embeds_for

    def spy(texts):
        seen.append(list(texts))
        return real(texts)

    monkeypatch.setattr(be, "embeds_for", spy)
    info = slider_mod.train_slider(be, task, items, iters=2, log_every=1)
    assert np.isfinite(info["loss_first"])
    trip = [s for s in seen if len(s) == 3]
    assert trip and all(s[1] == s[0].replace("a ", "a red ", 1) and s[2] == s[0] for s in trip)


def test_global_directions_restriction():
    """steering_attr.directions (e.g. add only) restricts every task's directions, and 103's rows and alphas_from become add-only too."""
    sa = SteeringAttrConfig(directions=["add"])
    tasks = parse_tasks(sa.tasks)
    assert all(t.directions == ("add",) for t in tasks)
    assert [t["name"] for t in sa.tasks] == ["night", "winter", "dark", "rain"]
    base = Config().steering_attr.tasks
    assert [{k: v for k, v in t.items() if k != "directions"} for t in sa.tasks] == base   # identical apart from directions
    assert all("directions" not in t for t in base)                                      # default (None) is unchanged
    gen = _load_script("103_attr_steer_generate.py", "attr_steer_gen103_dirs")
    rows = gen.plan_rows(tasks[:1], {"night": {"eval": [{"id": "e", "text": "a cat", "seed": 100}]}}, "eval",
                         ["add", "cancel"], ["ao_opt"], [0.01])
    assert {r["direction"] for r in rows} == {"add"} and len(rows) == 3
    with pytest.raises(ValueError):
        SteeringAttrConfig(directions=[])
    with pytest.raises(ValueError):
        SteeringAttrConfig(task_set="object", directions=["cancel"])     # the color task becomes empty
