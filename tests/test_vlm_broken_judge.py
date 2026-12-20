"""123: judging broken images with an API VLM and recounting success rates (fake VLM and a small 110 run dir)."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from diffusion_ao.api.clients import ChatResponse
from diffusion_ao.block_roles.io import save_prompt
from diffusion_ao.minimal_pairs.swap import PER_PAIR, VLM
from diffusion_ao.minimal_pairs.vlm_validity import SCHEMA, parse_validity, validity_request, vlm_checks

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "smoke.yaml"


@pytest.fixture(autouse=True)
def _clean_path_env(monkeypatch):
    from diffusion_ao.paths import PATH_ENV

    for var in PATH_ENV.values():
        monkeypatch.delenv(var, raising=False)


def _load_123():
    path = Path(__file__).resolve().parents[1] / "scripts" / "123_vlm_broken_judge.py"
    spec = importlib.util.spec_from_file_location("s123", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_validity_request_and_parse():
    req = validity_request("x.png")
    assert req["images"] == ["x.png"] and req["schema"] == SCHEMA
    assert "NOT" in req["messages"][1]["content"] and req["messages"][0]["role"] == "system"
    assert parse_validity(ChatResponse(text="", parsed={"subject": "none", "verdict": "Broken", "reason": " tiles "})) == \
        {"verdict": "broken", "subject": "none", "reason": "tiles"}
    assert parse_validity(ChatResponse(text='{"verdict": "ok", "reason": "fine"}', parsed=None))["verdict"] == "ok"
    assert parse_validity(ChatResponse(text="", parsed={"verdict": "maybe"})) is None
    assert parse_validity(None) is None
    labels = {("p", "a"): "ok", ("p", "x"): "degraded", ("p", "y"): "broken"}
    strict, loose = vlm_checks(labels, True), vlm_checks(labels, False)
    assert strict.set_index("image")["broken"].to_dict() == {"a": False, "x": False, "y": True}
    assert loose.set_index("image")["broken"].to_dict() == {"a": False, "x": True, "y": True}


def _smooth(path: Path, shift: int) -> None:
    y, x = np.mgrid[0:64, 0:64]
    g = ((x + y + shift) % 128 * 2).astype(np.uint8)
    Image.fromarray(np.stack([g, g[::-1], g.T], -1)).save(path)


VALS = {"thickness": ("thin", "thick"), "subject_color": ("white", "yellow")}


def _fake_run(root: Path, ks: list[int], pids: list[str]) -> Path:
    """Per pair, rows for a, b and ao / x0 / randm x ks. s is ao > 0, x0 > 0, randm < 0 (the x0 image at the smallest k is made broken by the VLM)."""
    for pid in pids:
        d = root / "images" / pid
        d.mkdir(parents=True, exist_ok=True)
        conds = [{"name": f"all_{s}{k}", "mode": "all", "sel": s, "k": k, "repl": "b", "lam": 1.0}
                 for s in ("ao", "x0", "randm") for k in ks]
        names = ["b", "a", *[c["name"] for c in conds]]
        for i, n in enumerate(names):
            _smooth(d / f"{n}.png", i)
        attr = pid.split("-")[0]
        va, vb = VALS[attr]
        meta = {"pair_id": pid, "attribute": attr, "value_a": va, "value_b": vb, "conditions": conds,
                "images": {n: f"images/{pid}/{n}.png" for n in names}, "selection": {"missing": []}}
        save_prompt(root, pid, [{"x": 1}], meta, subdir=PER_PAIR, id_key="pair_id")
        scores = {n: {va: 0.0, vb: (1.0 if n == "b" or "_ao" in n or "_x0" in n else -1.0)} for n in names}
        save_prompt(root, pid, [{"x": 1}], {"pair_id": pid, "scores": scores}, subdir=VLM, id_key="pair_id")
    return root


class _FakeVlm:
    model = "fake"

    def __init__(self, broken: str):
        self.broken, self.n = broken, 0

    def generate_many(self, reqs, max_concurrency=1, desc=""):
        self.n += len(reqs)
        out = []
        for r in reqs:
            path = Path(r["images"][-1])
            name, (va, vb) = path.stem, VALS[path.parent.name.split("-")[0]]
            assert len(r["images"]) == (1 if name in ("a", "b") else 3)          # condition images are sent together with a and b
            assert r["schema"]["properties"]["target"]["enum"][0] in (va, "red")  # the attribute question is in the same call
            v = "broken" if name == self.broken else "degraded" if name == "all_randm4" else "ok"
            t = va if name == "a" or "randm" in name or name == "all_ao16" else vb
            out.append(ChatResponse(text="", parsed={"subject": "x", "verdict": v, "reason": "r", "target": t}))
        return out

    def usage_summary(self):
        return {"requests": self.n}


def test_123_judge_summary_and_merge(tmp_path, monkeypatch):
    import diffusion_ao.t3.label as label

    pids = [f"{a}-p{i}" for a in VALS for i in range(3)]
    r1 = _fake_run(tmp_path / "r1", [4, 16], pids)
    r2 = _fake_run(tmp_path / "r2", [8, 32], pids)
    runs = tmp_path / "fake.runs"
    runs.write_text(f"OLD={r1}\nOLD={r1}\nNEW={r2}\nBAD=FAILED:\n", encoding="utf-8")
    fake = _FakeVlm("all_x04")
    monkeypatch.setattr(label, "make_label_vlm", lambda *a, **k: fake)
    s123 = _load_123()
    emit = tmp_path / "emit"
    base = ["123", "--config", str(CONFIG), "--runs", f"{runs}:OLD,NEW", "--results-root", str(tmp_path / "res"),
            "--bootstrap", "50", "--workers", "2", "--emit-run-dir", str(emit)]
    monkeypatch.setattr(sys, "argv", [*base, "--phase", "judge", "--per-attr", "1"])
    s123.main()
    rd = Path(emit.read_text().strip())
    assert fake.n == 2 * 2 * 8                                     # 2 runs x 1 pair per attribute x 8 images
    monkeypatch.setattr(sys, "argv", [*base, "--phase", "all", "--resume", str(rd), "--merge", "m=fake.OLD+fake.NEW"])
    s123.main()
    assert fake.n == 2 * 6 * 8                                     # resumes (already judged images are not sent)
    labs = [json.loads(x) for x in (rd / "fake" / "OLD" / s123.LABELS).read_text().splitlines()]
    assert len(labs) == 6 * 8 and len({(r["pair_id"], r["image"]) for r in labs}) == len(labs)
    assert all(r["refs"] == ([] if r["image"] in ("a", "b") else ["a", "b"]) for r in labs)
    m = __import__("pandas").read_csv(rd / "fake" / "OLD" / "metrics.csv")
    x04 = m[m["condition"] == "all_x04"]
    assert (x04["s"] > 0).all() and not x04["success"].any() and x04["success_rule"].all()   # the rule misses it, the VLM flags it broken
    r4 = m[m["condition"] == "all_randm4"]
    assert r4["broken_vlm_loose"].all() and not r4["broken_vlm"].any()
    assert m.loc[m["sel"] == "ao", "success"].all()
    assert not m.loc[m["condition"] == "all_ao16", "success_api"].any() and m.loc[m["condition"] == "all_ao4", "success_api"].all()
    assert not x04["success_api"].any() and m.loc[m["condition"] == "all_x016", "success_api"].all()
    ic = __import__("pandas").read_csv(rd / "fake" / "OLD" / "image_checks.csv")
    assert set(ic.loc[ic["image"] == "b", "target_is"]) == {"b"} and set(ic.loc[ic["image"] == "a", "target_is"]) == {"a"}
    merged = __import__("pandas").read_csv(rd / "merged_m.csv")
    assert sorted(merged["k"].unique()) == [4, 8, 16, 32] and len(merged) == 6 * 12
    text = (rd / "summary.md").read_text(encoding="utf-8")
    assert "mean 4/8/16/32" in text and "VLM broken" in text and "API answer + VLM broken: Δ" in text
    lines = (rd / "fake.runs").read_text().splitlines()
    assert lines[0] == f"OLD={rd / 'fake' / 'OLD'}" and lines[3] == "BAD=FAILED:"
