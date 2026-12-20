"""Offline tests for the local VLM answerer (eval/local_vlm.py); no HF / GPU needed."""
from __future__ import annotations

import io
import json

import pytest
import torch
from PIL import Image

from diffusion_ao.eval.local_vlm import (
    MATCHED_VLM, LocalVlm, build_conversation, matched_vlm_for,
)


def test_matched_vlm_for_default_and_override():
    assert matched_vlm_for("meta-llama/Llama-3.1-8B-Instruct") == \
        "meta-llama/Llama-3.2-11B-Vision-Instruct"
    assert matched_vlm_for("Qwen/Qwen2.5-7B-Instruct") == "Qwen/Qwen2.5-VL-7B-Instruct"
    # explicit model overrides the mapping (works even for decoders not in it)
    assert matched_vlm_for("foo/bar", "Qwen/Qwen2.5-VL-3B-Instruct") == \
        "Qwen/Qwen2.5-VL-3B-Instruct"


def test_matched_vlm_for_unknown_decoder_raises_with_table():
    """A decoder missing from the mapping aborts and shows the mapping instead of silently using another scale."""
    with pytest.raises(ValueError) as e:
        matched_vlm_for("meta-llama/Llama-3.2-3B-Instruct")
    msg = str(e.value)
    assert "eval.x0_vlm.local.model_id" in msg
    for k, v in MATCHED_VLM.items():
        assert f"{k} -> {v}" in msg


def test_build_conversation_attaches_images_to_last_user_message():
    conv = build_conversation(
        [{"role": "system", "content": "sys"},
         {"role": "user", "content": "first"},
         {"role": "assistant", "content": "ok"},
         {"role": "user", "content": "What color?"}], n_images=2)
    assert [m["role"] for m in conv] == ["system", "user", "assistant", "user"]
    assert conv[0]["content"] == [{"type": "text", "text": "sys"}]
    assert conv[1]["content"] == [{"type": "text", "text": "first"}]   # image only on the last user turn
    assert conv[3]["content"] == [{"type": "image"}, {"type": "image"},
                                  {"type": "text", "text": "What color?"}]


# ---- fake processor / model (mimic only the HF calling conventions) ----------------------

class _Inputs(dict):
    def to(self, *args, **kwargs):
        return self


class FakeProcessor:
    def __init__(self) -> None:
        self.seen_images: list[list[Image.Image]] = []

    def apply_chat_template(self, conv, add_generation_prompt=False, tokenize=False):
        assert add_generation_prompt and not tokenize
        assert conv[-1]["content"][0] == {"type": "image"}
        return "PROMPT:" + conv[-1]["content"][-1]["text"]

    def __call__(self, text, images, return_tensors="pt", padding=True):
        self.seen_images.append(images)
        assert len(text) == len(images) and all(len(ims) == 1 for ims in images)
        # like left padding: dummy input_ids of the same length (=3) for every row
        return _Inputs(input_ids=torch.zeros((len(text), 3), dtype=torch.long),
                       prompts=list(text))

    def batch_decode(self, gen, skip_special_tokens=True):
        return [" ".join("tok" for _ in range(int((row != 0).sum()))) + " " for row in gen]


class FakeModel:
    def __init__(self, fail_on: str | None = None) -> None:
        self.calls = 0
        self.fail_on = fail_on

    def generate(self, input_ids=None, prompts=None, max_new_tokens=8, do_sample=True, **kw):
        assert do_sample is False   # deterministic (greedy)
        self.calls += 1
        if self.fail_on and any(self.fail_on in p for p in prompts):
            raise RuntimeError("boom")
        b = input_ids.shape[0]
        # pretend to generate as many tokens as the question length (different output per row)
        out = torch.zeros((b, input_ids.shape[1] + max_new_tokens), dtype=torch.long)
        for i, p in enumerate(prompts):
            n = min(max_new_tokens, len(p.split()))
            out[i, input_ids.shape[1]: input_ids.shape[1] + n] = 1
        return out


def _png_bytes(color: tuple[int, int, int]) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (8, 8), color).save(buf, format="PNG")
    return buf.getvalue()


def _vlm(tmp_path, monkeypatch, model: FakeModel | None = None, **kw) -> LocalVlm:
    vlm = LocalVlm("fake/vlm", device="cpu", batch_size=kw.pop("batch_size", 2),
                   max_new_tokens=8, cache_dir=tmp_path / "cache", **kw)
    proc, mdl = FakeProcessor(), model or FakeModel()
    loads: list[int] = []

    def _load(self):
        loads.append(1)
        self._processor, self._model = proc, mdl

    monkeypatch.setattr(LocalVlm, "load", _load)
    vlm._loads = loads   # type: ignore[attr-defined]
    vlm._fake_model = mdl  # type: ignore[attr-defined]
    return vlm


def _requests(tmp_path, questions: list[str]) -> list[dict]:
    reqs = []
    for i, q in enumerate(questions):
        img = tmp_path / f"img{i}.png"
        img.write_bytes(_png_bytes((i * 40 % 255, 0, 0)))
        reqs.append({"messages": [{"role": "system", "content": "sys"},
                                  {"role": "user", "content": q}],
                     "images": [str(img)]})
    return reqs


def test_generate_many_batches_in_order_and_caches(tmp_path, monkeypatch):
    vlm = _vlm(tmp_path, monkeypatch, batch_size=2)
    reqs = _requests(tmp_path, ["one", "two words", "three words here"])
    out = vlm.generate_many(reqs, desc="t")
    assert [r.text for r in out] == ["tok", "tok tok", "tok tok tok"]   # input order, per-row outputs
    assert vlm._fake_model.calls == 2                                   # 3 items with batch size 2 -> 2 calls
    assert vlm.usage_summary()["requests"] == 3 and vlm.usage_summary()["cache_hits"] == 0
    assert len(list((tmp_path / "cache" / "local_vlm").glob("*.json"))) == 3
    # cache format matches the API client: {"text", "usage"}
    data = json.loads(next((tmp_path / "cache" / "local_vlm").glob("*.json")).read_text())
    assert set(data) == {"text", "usage"}

    # second call: all cache hits, model not loaded
    vlm2 = _vlm(tmp_path, monkeypatch, batch_size=2)
    out2 = vlm2.generate_many(reqs, desc="t")
    assert [r.text for r in out2] == [r.text for r in out]
    assert all(r.cached for r in out2)
    assert vlm2._loads == [] and vlm2.usage_summary()["cache_hits"] == 3

    # a different image gives a different key (re-inferred even for the same question)
    reqs[0]["images"] = [str(tmp_path / "img2.png")]
    vlm3 = _vlm(tmp_path, monkeypatch, batch_size=2)
    vlm3.generate_many(reqs, desc="t")
    assert vlm3.usage_summary() == {**vlm3.usage_summary(), "requests": 1, "cache_hits": 2}


def test_batch_failure_retries_per_item_and_returns_none_for_failed(tmp_path, monkeypatch):
    vlm = _vlm(tmp_path, monkeypatch, model=FakeModel(fail_on="bad"), batch_size=3)
    reqs = _requests(tmp_path, ["good one", "bad one", "good two"])
    out = vlm.generate_many(reqs, desc="t")
    assert out[0].text == "tok tok" and out[2].text == "tok tok"
    assert out[1] is None                       # failed items are None (61 excludes them from judging)
    assert vlm.usage_summary()["failed"] == 1
    # failed items are not cached (re-inferred on rerun)
    assert len(list((tmp_path / "cache" / "local_vlm").glob("*.json"))) == 2


def test_rejects_unknown_dtype(tmp_path):
    with pytest.raises(ValueError):
        LocalVlm("fake/vlm", dtype="int8", cache_dir=tmp_path)


# ---- LocalLlm (text only; prompt_llm of stage 129) ------------------------------------

class _TokOut(dict):
    def to(self, *args, **kwargs):
        return self


class FakeTokenizer:
    pad_token_id = 0

    def __init__(self) -> None:
        self.seen: list[list[dict]] = []

    def apply_chat_template(self, messages, add_generation_prompt=False, tokenize=False):
        assert add_generation_prompt and not tokenize
        self.seen.append(messages)
        return "<bos>" + messages[-1]["content"]

    def __call__(self, text, return_tensors="pt", padding=True, add_special_tokens=True):
        assert add_special_tokens is False     # do not duplicate the template's BOS
        return _TokOut(input_ids=torch.zeros((len(text), 3), dtype=torch.long), prompts=list(text))

    def batch_decode(self, gen, skip_special_tokens=True):
        return [" ".join("tok" for _ in range(int((row != 0).sum()))) for row in gen]


def test_local_llm_text_only_and_separate_cache(tmp_path, monkeypatch):
    from diffusion_ao.eval.local_vlm import LocalLlm

    llm = LocalLlm("fake/llm", device="cpu", batch_size=2, max_new_tokens=8,
                   cache_dir=tmp_path / "cache")
    tok, mdl = FakeTokenizer(), FakeModel()
    monkeypatch.setattr(LocalLlm, "load",
                        lambda self: (setattr(self, "_processor", tok), setattr(self, "_model", mdl)))
    reqs = [{"messages": [{"role": "system", "content": "sys"}, {"role": "user", "content": q}]}
            for q in ["one", "two words", "three words here"]]
    out = llm.generate_many(reqs, desc="t")
    # FakeModel generates as many tokens as there are words in "<bos>question"
    assert [r.text for r in out] == ["tok", "tok tok", "tok tok tok"]
    assert tok.seen[0][0] == {"role": "system", "content": "sys"}   # system message is passed through
    # same messages but a different cache key from the VLM (provider=local)
    vlm = LocalVlm("fake/llm", device="cpu", max_new_tokens=8, cache_dir=tmp_path / "cache")
    assert vlm._cache_key(reqs[0]["messages"], []) != llm._cache_key(reqs[0]["messages"], [])
    # inputs with images are returned as failures (None)
    bad = llm.generate_many([{**reqs[0], "messages": [{"role": "user", "content": "x y"}],
                              "images": [_png_bytes((0, 0, 0))]}], desc="t")
    assert bad == [None]
