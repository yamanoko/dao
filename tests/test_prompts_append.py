"""10 (prompt generation) append mode: adds only the missing rows without touching existing ones (API stubbed)."""
from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path

import pytest

from diffusion_ao.api.clients import ChatResponse
from diffusion_ao.prompts.public_sets import norm_text

REPO = Path(__file__).resolve().parents[1]
_BATCH_NO = re.compile(r"batch #(\d+)")


class FakeClient:
    """Stub that returns different prompts per batch number.

    The same request (same batch number) returns the same content, mimicking the API response cache.
    Reproduces that appending without shifting batch numbers would only yield the previous prompts.
    """

    def __init__(self) -> None:
        self.seen_batches: list[int] = []

    def generate_many(self, requests, max_concurrency=8, desc="api"):
        out = []
        for req in requests:
            user = req["messages"][1]["content"]
            n = int(re.search(r"Generate (\d+) prompts", user).group(1))
            batch = int(_BATCH_NO.search(user).group(1))
            self.seen_batches.append(batch)
            payload = {"prompts": [{"text": f"llm prompt b{batch} i{i}",
                                    "underspecified": ["gender"]} for i in range(n)]}
            out.append(ChatResponse(text=json.dumps(payload), parsed=payload))
        return out

    def usage_summary(self):
        return {"input_tokens": 1, "output_tokens": 1}


def _fake_public_set(tag: str):
    """Stub public-set loader that honors exclude (assumes a sufficiently large population)."""

    def loader(n, seed=0, exclude=None, **kw):
        exclude = exclude or set()
        rows = []
        i = 0
        while len(rows) < n:
            text = f"{tag} prompt {i}"
            i += 1
            if norm_text(text) in exclude:
                continue
            rows.append({"text": text, "category": tag, "underspecified": []})
        return rows

    return loader


def _load_script():
    spec = importlib.util.spec_from_file_location(
        "gen10", REPO / "scripts" / "10_generate_prompts.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def mod(monkeypatch):
    m = _load_script()
    monkeypatch.setattr(m, "load_parti_prompts", _fake_public_set("parti"))
    monkeypatch.setattr(m, "load_diffusiondb_prompts", _fake_public_set("ddb"))
    return m


def _write_cfg(tmp_path: Path, name: str, train: int, heldout: int) -> Path:
    cfg = tmp_path / name
    cfg.write_text(json.dumps({  # JSON is a subset of YAML
        "run_name": "t", "paths": {"root": str(tmp_path)},
        "prompts": {"train": train, "heldout": heldout, "llm_batch_size": 4,
                    "mix": {"llm": 0.5, "diffusiondb": 0.25, "parti": 0.25},
                    "llm_categories": ["occupation", "person"], "base_seed": 7},
    }), encoding="utf-8")
    return cfg


def _run(mod, monkeypatch, cfg: Path, client: FakeClient | None = None) -> FakeClient:
    client = client or FakeClient()
    monkeypatch.setattr(mod, "create_client", lambda *a, **kw: client)
    monkeypatch.setattr("sys.argv", ["10_generate_prompts.py", "--config", str(cfg)])
    mod.main()
    return client


def _rows(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines()]


def test_first_round_then_append_keeps_existing_bytes(tmp_path, monkeypatch, mod):
    out = tmp_path / "data" / "prompts.jsonl"

    _run(mod, monkeypatch, _write_cfg(tmp_path, "a.yaml", train=6, heldout=2))
    first_bytes = out.read_bytes()
    first = _rows(out)
    assert len(first) == 8
    assert [r["id"] for r in first] == [f"p{i:06d}" for i in range(8)]
    assert sum(r["split"] == "heldout" for r in first) == 2

    # rerun with a larger target -> only the 4 missing rows are appended
    _run(mod, monkeypatch, _write_cfg(tmp_path, "b.yaml", train=9, heldout=3))
    after = _rows(out)
    assert len(after) == 12
    # existing rows are byte-identical (id, text, seed and split unchanged)
    assert out.read_bytes()[: len(first_bytes)] == first_bytes
    assert [r["id"] for r in after[8:]] == [f"p{i:06d}" for i in range(8, 12)]
    assert sum(r["split"] == "heldout" for r in after) == 3
    # no duplicate texts overall (none across rounds either)
    assert len({norm_text(r["text"]) for r in after}) == 12


def test_no_write_when_target_reached(tmp_path, monkeypatch, mod):
    out = tmp_path / "data" / "prompts.jsonl"
    cfg = _write_cfg(tmp_path, "a.yaml", train=6, heldout=2)
    _run(mod, monkeypatch, cfg)
    before = out.read_bytes()
    stats_before = (tmp_path / "data" / "prompts.stats.json").read_bytes()

    client = _run(mod, monkeypatch, cfg)  # rerun with the same target
    assert out.read_bytes() == before
    assert (tmp_path / "data" / "prompts.stats.json").read_bytes() == stats_before
    assert client.seen_batches == []  # no API calls either


def test_batch_numbers_do_not_repeat_across_rounds(tmp_path, monkeypatch, mod):
    """If batch numbers overlap the previous round, the API cache returns the same prompts and nothing is added."""
    c1 = _run(mod, monkeypatch, _write_cfg(tmp_path, "a.yaml", train=6, heldout=2))
    c2 = _run(mod, monkeypatch, _write_cfg(tmp_path, "b.yaml", train=9, heldout=3))
    assert c1.seen_batches and c2.seen_batches
    assert not set(c1.seen_batches) & set(c2.seen_batches)


def test_stats_rounds_accumulate(tmp_path, monkeypatch, mod):
    stats_path = tmp_path / "data" / "prompts.stats.json"
    _run(mod, monkeypatch, _write_cfg(tmp_path, "a.yaml", train=6, heldout=2))
    _run(mod, monkeypatch, _write_cfg(tmp_path, "b.yaml", train=9, heldout=3))

    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    assert stats["total"] == 12 and stats["train"] == 9 and stats["heldout"] == 3
    assert [r["added"] for r in stats["rounds"]] == [8, 4]
    assert stats["rounds"][1]["id_range"] == ["p000008", "p000011"]


def test_legacy_stats_without_rounds_is_restored(tmp_path, monkeypatch, mod):
    """Appending works without migration even from a legacy stats.json that has no rounds."""
    stats_path = tmp_path / "data" / "prompts.stats.json"
    _run(mod, monkeypatch, _write_cfg(tmp_path, "a.yaml", train=6, heldout=2))
    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    del stats["rounds"]
    stats_path.write_text(json.dumps(stats), encoding="utf-8")

    _run(mod, monkeypatch, _write_cfg(tmp_path, "b.yaml", train=9, heldout=3))
    rounds = json.loads(stats_path.read_text(encoding="utf-8"))["rounds"]
    assert [r["added"] for r in rounds] == [8, 4]
    assert rounds[0]["at"] is None and "restored" in rounds[0]["note"]


def test_unexpected_id_format_is_rejected(tmp_path, mod):
    """Refuses to append to a file whose ids break the numbering rule, to avoid colliding with existing ids."""
    with pytest.raises(ValueError, match="unexpected prompt ID format"):
        mod.next_index([{"id": "custom-1"}])
