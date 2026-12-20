"""110 with explicit map pairs, 109 iterating over candidates, and 124 selecting evaluation pairs."""
import json
import shutil
from pathlib import Path

import pytest

from test_ao_vs_x0 import _own_run, _pairs, _script


def _set_included(run: Path, pid: str, value: bool) -> None:
    p = run / "per_pair" / f"{pid}.json"
    m = json.loads(p.read_text(encoding="utf-8"))
    m["included"] = value
    p.write_text(json.dumps(m), encoding="utf-8")


def test_map_pairs_fix_the_map_and_runs_can_be_merged(tmp_path):
    mod = _script("110_swap_success")
    ao, x0 = _own_run(tmp_path, "ao"), _own_run(tmp_path, "x0")
    mp = {"hue": ["hue-p2", "hue-p3"]}
    items, _c, _m = mod.plan_detect(_pairs(), str(ao), str(x0), [2], 0, map_pairs=mp)
    assert all(it.selection["loo_pairs"] == {"ao": 2, "x0": 2} for it in items)
    # splitting the x̂0 map across 2 runs selects the same components (a pair already in the earlier run uses it)
    x0b = tmp_path / "x0b"
    shutil.copytree(x0, x0b)
    for f in (x0 / "per_pair").glob("hue-p3.*"):
        f.unlink()
    items2, _c2, _m2 = mod.plan_detect(_pairs(), str(ao), f"{x0},{x0b}", [2], 0, map_pairs=mp)
    assert [it.components for it in items2] == [it.components for it in items]
    vec, names, attr = mod.load_map(f"{x0},{x0b}")
    assert "hue-p3" in vec and attr["hue-p3"] == "hue" and names
    assert mod.run_meta_ids(f"{x0},{x0b}") >= {"hue-p0", "hue-p3"}
    # evaluation pair is in the map, or a map pair is missing from the aggregate -> abort
    with pytest.raises(SystemExit):
        mod.plan_detect(_pairs(), str(ao), str(x0b), [2], 0, map_pairs={"hue": ["hue-p0", "hue-p2"]})
    _set_included(x0b, "hue-p3", False)
    with pytest.raises(SystemExit):
        mod.plan_detect(_pairs(), str(ao), str(x0b), [2], 0, map_pairs=mp)
    with pytest.raises(SystemExit):
        mod.plan_detect(_pairs(), str(ao), str(x0), [2], 0, map_pairs={"brightness": ["brightness-p0"]})
    # default: mean over the other pairs of the same attribute (excluding itself)
    items3, _c3, _m3 = mod.plan_detect(_pairs(), str(ao), str(x0b), [2], 0)
    assert items3[0].selection["loo_pairs"]["ao"] == 3


def test_pair_plan_interleaves_attributes(monkeypatch):
    mod = _script("109_x0_pair_attribution")
    pool = [{"pair_id": f"{a}-p{k}", "attribute": a, "rank": k} for a in ("hue", "mood") for k in range(4)]
    monkeypatch.setattr(mod, "load_pairs", lambda path: pool)
    monkeypatch.setattr(mod, "pairs_dir", lambda cfg: Path("/nowhere"))
    plan = {"hue": {"candidates": ["hue-p3", "hue-p1", "hue-p2"], "need": 1}, "mood": {"candidates": ["mood-p0"], "need": 1}}
    assert [p["pair_id"] for p in mod.plan_pairs(None, plan)] == ["hue-p3", "mood-p0", "hue-p1", "hue-p2"]
    with pytest.raises(SystemExit):
        mod.plan_pairs(None, {"hue": {"candidates": ["hue-p9"], "need": 1}})


def _neutral(tmp_path, name, rows):
    """A run in 108's layout (per_pair/<pid>.json and vlm/<pid>.json). rows are (pair_id, rank, s(a), s(b))."""
    d = tmp_path / name
    (d / "per_pair").mkdir(parents=True)
    (d / "vlm").mkdir()
    for pid, rank, sa, sb in rows:
        m = {"pair_id": pid, "attribute": pid.split("-")[0], "rank": rank, "value_a": "red", "value_b": "blue",
             "images": {"a": f"images/{pid}/a.png", "b": f"images/{pid}/b.png"}}
        (d / "per_pair" / f"{pid}.json").write_text(json.dumps(m), encoding="utf-8")
        v = {"pair_id": pid, "value_a": "red", "value_b": "blue",
             "scores": {"a": {"red": 0.0, "blue": sa}, "b": {"red": 0.0, "blue": sb}}}
        (d / "vlm" / f"{pid}.json").write_text(json.dumps(v), encoding="utf-8")
    return d


def test_eval_candidates_use_local_gap_rank_order_and_exclusion(tmp_path):
    mod = _script("124_eval_pairs")
    r1 = _neutral(tmp_path, "n1", [("hue-p0", 5, -1.0, 1.0), ("hue-p1", 1, -0.1, 0.2), ("mood-p0", 0, -1.0, 1.0)])
    r2 = _neutral(tmp_path, "n2", [("hue-p0", 5, 1.0, 1.0), ("hue-p2", 0, -2.0, 0.5), ("hue-p3", 3, -1.0, 1.0)])
    cs = mod.candidates([r1, r2], ["hue", "mood"], {"hue-p3"}, 0.5)
    by = {c["pair_id"]: c for c in cs}
    assert [c["pair_id"] for c in cs] == ["hue-p2", "hue-p1", "hue-p3", "hue-p0", "mood-p0"]
    assert by["hue-p0"]["run"] == str(r1) and by["hue-p0"]["local_ok"]          # same pair -> earlier run
    assert not by["hue-p1"]["local_ok"] and by["hue-p2"]["gap"] == pytest.approx(2.5)
    assert by["hue-p3"]["in_map"] and by["hue-p3"]["local_ok"]
