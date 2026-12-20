"""Prompt pairs, tasks and generation planning for 127 (`steering/attr/component_eval.py`)."""
from types import SimpleNamespace

from diffusion_ao.steering.attr.component_eval import (check_neutral, eval_tasks, judge_plan, neutral_requests, parse_neutral,
                                                       plan_item, task_items, task_name)
from diffusion_ao.steering.attr.component_opt import DIRECTIONS


def test_check_neutral_subject_mode():
    ok = {"prompt": "A quiet village street at dawn with a wooden front door beside a stone wall and flower pots",
          "subject": "wooden front door", "blue": "blue wooden front door", "red": "red wooden front door"}
    row, why = check_neutral("door_color", ok)
    assert why is None
    assert row["values"]["red door"] == ok["prompt"].replace("wooden front door", "red wooden front door")
    assert row["values"]["blue door"].count("blue") == 1
    assert check_neutral("door_color", {**ok, "prompt": ok["prompt"] + " under a blue sky"})[1] == "value_word"
    assert check_neutral("door_color", {**ok, "prompt": ok["prompt"].replace("front door", "gate"),
                                        "subject": "wooden gate"})[1] == "no_element"
    assert check_neutral("door_color", {**ok, "red": "red front door"})[1] == "value_phrase"      # dropped the original word
    assert check_neutral("door_color", {**ok, "subject": "iron door"})[1] == "subject"


def test_check_neutral_article_and_suffix_mode():
    it = {"prompt": "A golden retriever sits on the porch of a farmhouse in the late afternoon sun, looking at the camera",
          "subject": "golden retriever", "dry": "completely dry golden retriever", "wet": "soaking wet golden retriever"}
    row, why = check_neutral("wetness", it)
    assert why is None and row["values"]["wet"].startswith("A soaking wet golden retriever")
    assert check_neutral("wetness", {**it, "prompt": it["prompt"] + " after the rain"})[1] == "value_word"
    row, why = check_neutral("render_style", {"prompt": "A crowded night market with lanterns and food stalls along a narrow alley."})
    assert why is None
    assert row["values"]["oil painting"].endswith("alley, as an oil painting") and row["subject"] is None
    assert check_neutral("render_style", {"prompt": "A cinematic shot of a crowded night market with lanterns"})[1] == "value_word"


def test_parse_neutral_dedups_and_records_theme():
    resp = SimpleNamespace(parsed={"prompts": [{"prompt": "A crowded night market with lanterns and food stalls along an alley"},
                                               {"prompt": "A crowded night market with lanterns and food stalls along an alley"},
                                               {"prompt": "too short"}]})
    rows, why = parse_neutral("saturation", [resp], ["night scenes"])
    assert len(rows) == 1 and rows[0]["theme"] == "night scenes"
    assert why == {"duplicate": 1, "length": 1}
    reqs = neutral_requests("door_color", 2, 5, offset=3)
    assert len(reqs) == 2 and reqs[0]["messages"][1]["content"] != reqs[1]["messages"][1]["content"]
    assert set(reqs[0]["schema"]["properties"]["prompts"]["items"]["properties"]) == {"prompt", "subject", "blue", "red"}


def test_eval_tasks_and_items():
    tasks = {t["name"]: t for t in eval_tasks()}
    assert len(tasks) == 8 and set(tasks) == {task_name(a, va, vb) for a, ds in DIRECTIONS.items() for va, vb in ds}
    t = tasks["door_color_blue2red"]
    assert t["edit"] == {"family": "component", "pos": "red door", "neg": "blue door"} and "red?" in t["judge"]
    assert t["locality"][0]["name"] == "background_color" and "locality" not in tasks["wetness_dry2wet"]
    assert "{subject}" in tasks["wetness_dry2wet"]["judge"]
    rows = [{"text": f"t{i}", "subject": None, "values": {"blue door": f"b{i}", "red door": f"r{i}"}} for i in range(3)]
    items = task_items("door_color", rows, n_eval=2, eval_seeds=2)
    a, b = items["door_color_blue2red"]["eval"], items["door_color_red2blue"]["eval"]
    assert [(x["id"], x["seed"]) for x in a] == [(x["id"], x["seed"]) for x in b]
    assert [x["seed"] for x in a] == [100, 101, 102, 103] and [x["text"] for x in a] == ["t0", "t0", "t1", "t1"]   # same seeds as 101
    assert (a[2]["pos"], a[2]["neg"]) == ("r1", "b1") and (b[2]["pos"], b[2]["neg"]) == ("b1", "r1")
    jc = items["door_color_blue2red"]["judge_check"]
    assert [(x["id"], x["seed"], x["text"]) for x in jc] == [("door_color-0002", 1000, "t2")]          # prompts separate from evaluation


def test_plan_item_maps_images_and_keeps_ref_paths_per_task():
    rows = [{"text": "t0", "subject": "door", "values": {"blue door": "b0", "red door": "r0"}}]
    items = {k: v["eval"][0] for k, v in task_items("door_color", rows, n_eval=1).items()}
    batches, plan = plan_item("door_color", items, ("ao_top", "rand", "other_top"), [0.5, 1.0])
    assert [b["key"] for b in batches] == ["door_color:blue2red", "door_color:red2blue"]
    assert batches[0]["texts"][:3] == ["t0", "b0", "r0"] and len(batches[0]["rows"]) == 3 + 6 and len(batches[1]["rows"]) == 6
    by = {(r["task"], r["method"], r["alpha"]): r for r in plan}
    p1, p2 = by[("door_color_blue2red", "prompt", None)], by[("door_color_red2blue", "prompt", None)]
    assert batches[p1["gen"][0]]["texts"][p1["gen"][1]] == "r0" == p1["text"]          # the blue -> red prompt is the red text
    assert batches[p2["gen"][0]]["texts"][p2["gen"][1]] == "b0" == p2["text"]
    s = by[("door_color_red2blue", "comp_rand", 1.0)]
    assert batches[s["gen"][0]]["rows"][s["gen"][1]] == ("rand", 1.0) and s["gen"][0] == 1
    s = by[("door_color_blue2red", "comp_other_top", 0.5)]
    assert batches[0]["rows"][s["gen"][1]] == ("other_top", 0.5)
    assert len({r["image"] for r in plan}) == len(plan)                                  # references also get a separate path per task
    assert by[("door_color_blue2red", "none", None)]["image"].startswith("images/eval/add/door_color_blue2red/none/-/")


def test_judge_plan_labels_per_task():
    rows = [{"text": "t0", "subject": None, "values": {"dry": "d0", "wet": "w0"}}]
    items = {k: v["judge_check"][0] for k, v in task_items("wetness", rows, n_eval=0).items()}
    texts, plan = judge_plan("wetness", items)
    assert texts == ["d0", "w0"]
    by = {(r["task"], r["label"]): r for r in plan}
    assert texts[by[("wetness_dry2wet", "pos")]["gen"]] == "w0" == by[("wetness_dry2wet", "pos")]["text"]
    assert texts[by[("wetness_wet2dry", "pos")]["gen"]] == "d0" == by[("wetness_wet2dry", "pos")]["text"]
    assert len({r["image"] for r in plan}) == 4 and all(r["seed"] == 1000 for r in plan)
