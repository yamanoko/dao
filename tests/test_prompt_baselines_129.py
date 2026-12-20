"""Tests for request construction in 129 (baselines given the generation prompt); no GPU / API needed."""
from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("s129", ROOT / "scripts" / "129_prompt_baselines.py")
s129 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s129)


def test_eval_set_of():
    assert s129.eval_set_of("full:new:p000000-t1-sp-01") == "new3"
    assert s129.eval_set_of("full:v1:p000000-t1-sp-00") == "v1"
    assert s129.eval_set_of("v3:p000000-t1-tpl-01") == "v3"
    assert s129.eval_set_of("p000000") == "-"


def test_build_requests_vlm_per_step_llm_per_qa():
    inputs = [
        {"qa_id": "a", "step": 6, "image": "x/p0_t6.jpg", "question": "Q1?"},
        {"qa_id": "a", "step": 13, "image": "x/p0_t13.jpg", "question": "Q1?"},
        {"qa_id": "b", "step": 6, "image": "x/p1_t6.jpg", "question": "Q2?"},
    ]
    prompts = {"a": "a red door", "b": "a cat"}
    vlm, llm, ids = s129.build_requests(inputs, prompts, Path("/root"))
    assert len(vlm) == 3 and ids == ["a", "b"] and len(llm) == 2
    # VLM: prompt + question + the image at that step
    assert vlm[1]["images"] == ["/root/x/p0_t13.jpg"]
    assert "a red door" in vlm[1]["messages"][-1]["content"]
    assert vlm[1]["messages"][-1]["content"].endswith("Question: Q1?")
    assert vlm[0]["messages"][0]["content"] == s129.VLM_PROMPT_SYSTEM
    # LLM: no image; prompt + question
    assert "images" not in llm[0]
    assert llm[1]["messages"][0]["content"] == s129.LLM_PROMPT_SYSTEM
    assert llm[1]["messages"][-1]["content"] == s129.user_message("a cat", "Q2?")
