"""template v3 (all v1 questions + additional questions, answers as long as needed). Also checks that v1 behavior is unchanged."""
from __future__ import annotations

from diffusion_ao.api.clients import ChatResponse
from diffusion_ao.qa.template_qa import (
    build_template_requests,
    parse_template_responses,
    system_prompt,
)
from diffusion_ao.qa.templates import (
    CANONICAL,
    CANONICAL_V3_EXTRA,
    assign_q_ids,
    canonical,
    load_templates_v3,
    paraphrases,
    q_ids,
    question_for_record,
)


def _resp(payload) -> ChatResponse:
    return ChatResponse(text="", parsed=payload)


def test_v3_q_ids_extend_v1_without_changing_it():
    for task in ("t1", "t2"):
        assert q_ids(task) == tuple(CANONICAL[task])
        assert q_ids(task, 3) == tuple(CANONICAL[task]) + tuple(CANONICAL_V3_EXTRA[task])
    assert set(CANONICAL_V3_EXTRA["t1"]) == {"verbatim_prompt", "most_detailed_part"}
    assert set(CANONICAL_V3_EXTRA["t2"]) == {"three_words", "detailed_description"}
    # v1 assignment is unaffected by the added version argument
    assert assign_q_ids("p1", "t2", 3) == assign_q_ids("p1", "t2", 3, version=1)
    assert set(q_ids("t2", 3)) >= set(assign_q_ids("p1", "t2", 18, version=3))
    assert len(assign_q_ids("p1", "t2", 99, version=3)) == len(q_ids("t2", 3))


def test_v3_paraphrase_asset_is_valid_and_resolves():
    tpl = load_templates_v3()
    for task, entries in CANONICAL_V3_EXTRA.items():
        assert set(tpl[task]) == set(entries)
    assert canonical("t2", "three_words") == CANONICAL_V3_EXTRA["t2"]["three_words"]
    assert len(paraphrases("t1", "verbatim_prompt")) == 50
    q = question_for_record({"task": "t2", "q_id": "detailed_description", "id": "x"})
    assert q in paraphrases("t2", "detailed_description")
    # v1 questions still come from the v1 asset
    q = question_for_record({"task": "t2", "q_id": "lighting", "id": "x"})
    assert q in paraphrases("t2", "lighting")


def test_v3_system_prompt_drops_short_answer_rule_only_in_v3():
    for task in ("t1", "t2"):
        assert "Keep answers short" in system_prompt(task, 1)
        assert "Keep answers short" not in system_prompt(task, 3)
        assert "as long as needed" in system_prompt(task, 3)
    recs = [{"id": "p1", "text": "a red fox in snow"}]
    reqs = build_template_requests("t1", recs, 8, version=3)
    assert reqs[0]["messages"][0]["content"] == system_prompt("t1", 3)
    assert set(reqs[0]["schema"]["properties"]["answers"]["items"]["properties"]["q_id"]["enum"]) \
        <= set(q_ids("t1", 3))
    v1 = build_template_requests("t1", recs, 8)
    assert v1[0]["messages"][0]["content"] == system_prompt("t1", 1)


def test_v3_verbatim_answer_is_replaced_by_prompt_text():
    recs = [{"id": "p1", "text": "a red fox in snow, golden hour"}]
    payload = {"answers": [
        {"q_id": "verbatim_prompt", "answer_free": "a red fox in the snow"},   # mistranscribed
        {"q_id": "most_detailed_part", "answer_free": "the fox"},
    ]}
    rows = parse_template_responses("t1", recs, [_resp(payload)], version=3)
    by_q = {r["q_id"]: r for r in rows}
    assert by_q["verbatim_prompt"]["answer_free"] == "a red fox in snow, golden hour"
    assert by_q["verbatim_prompt"]["question"] == "Repeat the prompt word for word."
    assert by_q["most_detailed_part"]["answer_free"] == "the fox"
    # under v1, v3 q_ids are invalid and dropped
    assert parse_template_responses("t1", recs, [_resp(payload)]) == []
