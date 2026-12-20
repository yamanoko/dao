"""Public-set loaders and LLM prompt generation in append mode (exclude / batch_offset). HF downloads are stubbed."""
from __future__ import annotations

import json

import pandas as pd
import pytest

from diffusion_ao.api.clients import ChatResponse
from diffusion_ao.prompts.generate import generate_llm_prompts
from diffusion_ao.prompts.public_sets import (
    load_diffusiondb_prompts,
    load_parti_prompts,
    norm_text,
)


@pytest.fixture
def fake_hub(tmp_path, monkeypatch):
    """Replaces hf_hub_download and returns locally created population files."""
    parti = tmp_path / "PartiPrompts.tsv"
    pd.DataFrame({
        "Prompt": [f"a photo of object number {i}" for i in range(10)],
        "Category": ["Animals"] * 10,
    }).to_csv(parti, sep="\t", index=False)

    ddb = tmp_path / "metadata.parquet"
    pd.DataFrame({
        "prompt": [f"a painting of scene number {i}" for i in range(10)],
        "image_nsfw": [0.0] * 10,
    }).to_parquet(ddb)

    def fake_download(repo_id, filename, repo_type=None, **kw):
        return str(parti if filename.endswith(".tsv") else ddb)

    monkeypatch.setattr("huggingface_hub.hf_hub_download", fake_download)
    return parti, ddb


def test_parti_exclude_removes_from_population(fake_hub):
    first = load_parti_prompts(4, seed=0)
    assert len(first) == 4
    # resampling with the same seed overlaps (hence the need for exclude)
    assert {r["text"] for r in load_parti_prompts(4, seed=0)} == {r["text"] for r in first}

    exclude = {norm_text(r["text"]) for r in first}
    second = load_parti_prompts(4, seed=0, exclude=exclude)
    assert len(second) == 4
    assert not ({norm_text(r["text"]) for r in second} & exclude)


def test_parti_population_exhaustion_warns(fake_hub, caplog):
    """Repeated appends exhaust the population; warn so that the caller (10) can top up."""
    exclude = {norm_text(f"a photo of object number {i}") for i in range(8)}
    with caplog.at_level("WARNING"):
        rows = load_parti_prompts(5, seed=0, exclude=exclude)
    assert len(rows) == 2  # 8 of the 10 rows already used -> request cannot be met
    assert "the pool has only 2" in caplog.text


def test_diffusiondb_exclude_removes_from_population(fake_hub):
    first = load_diffusiondb_prompts(4, seed=0)
    exclude = {norm_text(r["text"]) for r in first}
    second = load_diffusiondb_prompts(4, seed=0, exclude=exclude)
    assert len(second) == 4
    assert not ({norm_text(r["text"]) for r in second} & exclude)


class _EchoClient:
    """Stub that echoes the request text (same request = same response, like the API cache)."""

    def __init__(self) -> None:
        self.users: list[str] = []

    def generate_many(self, requests, max_concurrency=8, desc="api"):
        out = []
        for req in requests:
            user = req["messages"][1]["content"]
            self.users.append(user)
            payload = {"prompts": [{"text": f"prompt for [{user[-40:]}] #{i}",
                                    "underspecified": []} for i in range(3)]}
            out.append(ChatResponse(text=json.dumps(payload), parsed=payload))
        return out


def test_batch_offset_changes_request_text():
    """The batch number is part of the request text, so changing the offset avoids API cache hits."""
    a, b = _EchoClient(), _EchoClient()
    generate_llm_prompts(a, ["occupation"], 6, batch_size=3)
    generate_llm_prompts(b, ["occupation"], 6, batch_size=3, batch_offset=2)
    assert set(a.users) & set(b.users) == set()
    assert "batch #0" in a.users[0] and "batch #2" in b.users[0]


def test_batch_offset_keeps_category_rotation():
    """With an offset, category rotation still starts from the first category (keeps the mix)."""
    c = _EchoClient()
    generate_llm_prompts(c, ["occupation", "person"], 6, batch_size=3, batch_offset=5)
    assert "'occupation'" in c.users[0] and "'person'" in c.users[1]


def test_generate_excludes_known_texts():
    c = _EchoClient()
    rows = generate_llm_prompts(c, ["occupation"], 3, batch_size=3)
    exclude = {norm_text(rows[0]["text"])}
    again = generate_llm_prompts(_EchoClient(), ["occupation"], 3, batch_size=3, exclude=exclude)
    assert not ({norm_text(r["text"]) for r in again} & exclude)


def _fake_parquet(tmp_path, column, texts):
    import pandas as pd

    path = tmp_path / "data.parquet"
    pd.DataFrame({column: texts}).to_parquet(path)
    return path


def test_parquet_loader_filters_dedups_and_excludes(tmp_path, monkeypatch):
    """The shared loader applies the usability filter, deduplication and exclusion of known texts."""
    from diffusion_ao.prompts import public_sets

    texts = [
        "a calm harbor at dawn",      # kept
        "a calm harbor at dawn",      # duplicate
        "too short",                  # dropped: fewer than 3 words
        "a café crème brûlée dessert",   # dropped: non-ASCII
        "x" * 400,                    # dropped: over 300 chars
        "an old bicycle by the wall",  # dropped: already seen
    ]
    path = _fake_parquet(tmp_path, "caption", texts)
    monkeypatch.setattr(public_sets, "hf_hub_download", lambda **kw: str(path), raising=False)
    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda **kw: str(path))

    rows = public_sets._load_parquet_prompts(
        "repo", "data.parquet", "caption", "coco", n=10, seed=0,
        exclude={public_sets.norm_text("an old bicycle by the wall")},
        nsfw_filter=False,
    )
    assert [r["text"] for r in rows] == ["a calm harbor at dawn"]
    assert rows[0]["category"] == "coco"
    assert rows[0]["underspecified"] == []


def test_parquet_loader_nsfw_filter(tmp_path, monkeypatch):
    """NSFW keyword filtering for user-submitted sets works (matched per word, no false hits)."""
    import huggingface_hub

    from diffusion_ao.prompts import public_sets

    texts = [
        "a nude portrait of a woman",   # dropped: NSFW word
        "a classical marble statue",    # kept
        "assorted fruits on a table",   # contains "ass" but kept because matching is per word
    ]
    path = _fake_parquet(tmp_path, "text", texts)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda **kw: str(path))

    kept = {r["text"] for r in public_sets._load_parquet_prompts(
        "repo", "data.parquet", "text", "midjourney", n=10, seed=0, nsfw_filter=True)}
    assert kept == {"a classical marble statue", "assorted fruits on a table"}
