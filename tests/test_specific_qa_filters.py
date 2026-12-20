"""Blind filter and absence questions for the specific-QA method."""
from __future__ import annotations

import json

import pytest

from diffusion_ao.api.clients import ChatResponse
from diffusion_ao.config import QaConfig
from diffusion_ao.qa.blind_filter import make_blind_screen
from diffusion_ao.qa.refill import refill_qa
from diffusion_ao.qa.t1_prompt_qa import build_t1_requests
from diffusion_ao.qa.t2_vlm_qa import absence_selected, build_t2_requests, parse_t2_responses


def _resp(payload) -> ChatResponse:
    return ChatResponse(text=json.dumps(payload), parsed=payload)


# ---- screen in refill_qa ---------------------------------------------------

def _refill(screen, questions_by_round):
    """Runs refill for p0 with target=1, returning questions_by_round[rnd] in each round."""
    asked: list[int] = []

    def parse(subset, resps):
        qs = questions_by_round[len(asked) - 1]
        return [{"prompt_id": "p0", "task": "t1", "question": q, "answer_free": "a"} for q in qs]

    def build(subset, n):
        asked.append(n)
        return [{} for _ in subset]

    res = refill_qa([{"id": "p0"}], target=1, build_requests=build,
                    generate=lambda reqs: [object() for _ in reqs], parse=parse,
                    max_rounds=len(questions_by_round), screen=screen)
    return res, asked


def test_refill_screen_rejects_and_refills():
    res, asked = _refill(lambda rows: [r["question"] != "bad" for r in rows],
                         [["bad"], ["bad", "good"]])
    assert asked == [1, 3]  # first round rejected and short -> re-requested
    assert [r["question"] for r in res.rows] == ["good"]
    assert [r["question"] for r in res.rejected] == ["bad"]  # the 2nd "bad" was already judged and is not counted again
    assert res.short == []


def test_refill_screen_none_is_not_accepted_nor_rejected():
    res, _ = _refill(lambda rows: [None] * len(rows), [["q"]])
    assert res.rows == [] and res.rejected == [] and res.n_unverified == 1
    assert res.short == ["p0"]


def test_refill_screen_only_sees_non_duplicate_candidates():
    seen_batches: list[list[str]] = []

    def screen(rows):
        seen_batches.append([r["question"] for r in rows])
        return [True] * len(rows)

    res, _ = _refill(screen, [["q", "Q!", "r"]])  # "Q!" is treated as identical to "q"
    assert seen_batches == [["q", "r"]]
    assert [r["question"] for r in res.rows] == ["q"]  # stops at target=1


# ---- Blind filter ------------------------------------------------------------

def test_blind_screen_drops_only_confident_correct_guesses():
    rows = [
        {"task": "t2", "question": "What color is the sky?", "answer_free": "blue"},     # high, match
        {"task": "t2", "question": "What color is her hair?", "answer_free": "brown"},   # low -> not judged
        {"task": "t1", "question": "What animal is it?", "answer_free": "a cat"},        # high, mismatch
        {"task": "t2", "question": "Broken?", "answer_free": "x"},                       # no response
    ]
    blind = {
        "What color is the sky?": {"answer": "blue", "confidence": "high"},
        "What color is her hair?": {"answer": "brown", "confidence": "low"},
        "What animal is it?": {"answer": "a dog", "confidence": "high"},
    }
    calls: list[str] = []

    def generate(reqs, desc):
        calls.append(desc)
        if desc.endswith("blind"):
            for r in reqs:  # only the question is passed, not the image or the answer
                assert "images" not in r
                assert r["messages"][1]["content"].startswith("Question: ")
                assert all("brown" not in m["content"] for m in r["messages"])
            out = []
            for r in reqs:
                q = r["messages"][1]["content"].removeprefix("Question: ")
                out.append(_resp(blind[q]) if q in blind else None)
            return out
        # judge: semantic match approximated by naive string match
        return [_resp({"correct": ("Reference answer: blue" in r["messages"][1]["content"])})
                for r in reqs]

    verdicts = make_blind_screen(generate, min_confidence="high", label="test")(rows)
    assert verdicts == [False, True, True, None]
    assert len(calls) == 2  # 1 blind + 1 judge call (low rows are not judged)
    assert rows[0]["blind_correct"] is True and rows[1]["blind_correct"] is None
    assert rows[2]["blind_answer"] == "a dog"


def test_blind_screen_rejects_unknown_confidence_level():
    with pytest.raises(ValueError):
        make_blind_screen(lambda r, d: [], min_confidence="very")


# ---- absence questions (T2) ----------------------------------------------------------

def test_absence_selection_is_deterministic_and_rare():
    ids = [f"p{i:06d}" for i in range(20000)]
    picked = [absence_selected(i, 0.03) for i in ids]
    assert picked == [absence_selected(i, 0.03) for i in ids]
    assert 0.02 < sum(picked) / len(ids) < 0.04
    assert not any(absence_selected(i, 0.0) for i in ids[:100])


def _ids_by_selection(rate=0.03):
    ids = [f"p{i:06d}" for i in range(1000)]
    return (next(i for i in ids if absence_selected(i, rate)),
            next(i for i in ids if not absence_selected(i, rate)))


def test_build_t2_requests_asks_absence_only_for_selected_prompts():
    sel, unsel = _ids_by_selection()
    reqs = build_t2_requests([{"id": sel, "text": "a"}, {"id": unsel, "text": "b"}],
                             ["x.png", "y.png"], 2, absence_rate=0.03)
    assert "Exactly ONE" in reqs[0]["messages"][1]["content"]
    assert "Exactly ONE" not in reqs[1]["messages"][1]["content"]
    assert "is_absence" in reqs[0]["schema"]["properties"]["qas"]["items"]["required"]


def test_parse_t2_caps_absence_questions():
    sel, unsel = _ids_by_selection()

    def payload(n_abs):
        qas = [{"question": f"abs{i}", "answer_free": "no", "attribute": "x", "is_absence": True}
               for i in range(n_abs)]
        qas.append({"question": "hair", "answer_free": "black", "attribute": "hair_color",
                    "is_absence": False})
        return _resp({"qas": qas})

    rows = parse_t2_responses([{"id": sel}, {"id": unsel}], [payload(2), payload(1)],
                              absence_rate=0.03)
    by_pid = {}
    for r in rows:
        by_pid.setdefault(r["prompt_id"], []).append((r["question"], r["is_absence"]))
    assert by_pid[sel] == [("abs0", True), ("hair", False)]  # 2nd and later absence questions are dropped
    assert by_pid[unsel] == [("hair", False)]                # dropped when not assigned


# ---- T1 (image attached) / config ---------------------------------------------------

def test_build_t1_requests_attaches_image():
    reqs = build_t1_requests([{"id": "p0", "text": "a red car"}], ["img.png"], 2)
    assert reqs[0]["images"] == ["img.png"]
    assert "a red car" in reqs[0]["messages"][1]["content"]


def test_qa_config_validates_new_keys():
    assert QaConfig().blind_filter and QaConfig().t2_absence_rate == 0.03
    with pytest.raises(ValueError):
        QaConfig(blind_filter_min_confidence="sure")
    with pytest.raises(ValueError):
        QaConfig(blind_filter_min_confidence={"t3": "high"})


def test_blind_min_confidence_per_task():
    # default: T1 drops QA guessable from context at medium; T2 uses high to keep majority answers
    assert QaConfig().blind_min_confidence("t1") == "medium"
    assert QaConfig().blind_min_confidence("t2") == "high"
    assert QaConfig(blind_filter_min_confidence="low").blind_min_confidence("t2") == "low"
    assert QaConfig(blind_filter_min_confidence={"t1": "low"}).blind_min_confidence("t2") == "high"
    with pytest.raises(ValueError):
        QaConfig(t2_absence_rate=1.5)
