from __future__ import annotations

import io
import json
import math
import threading
import time

from diffusion_ao.api.clients import (
    ChatClient,
    ChatResponse,
    GeminiClient,
    OpenAIClient,
    _api_image_part,
    _extract_json,
    _unwrap_schema_echo,
    _strictify,
)
from diffusion_ao.eval.scoring import (
    accuracy_table,
    build_judge_requests,
    parse_judge_responses,
    train_heldout_gap,
)
from diffusion_ao.qa.refill import refill_qa
from diffusion_ao.qa.t1_prompt_qa import build_t1_requests, parse_t1_responses
from diffusion_ao.qa.t2_vlm_qa import parse_t2_responses
from diffusion_ao.qa.template_qa import (
    build_template_requests,
    parse_template_responses,
    q_id_report,
)
from diffusion_ao.qa.templates import canonical, q_ids


class CountingClient(ChatClient):
    """Mock counting _call invocations (for cache checks)."""

    provider = "mock"

    def __init__(self, **kwargs):
        super().__init__(model="mock-model", api_key="x", **kwargs)
        self.calls = 0

    def _call(self, messages, images, schema, max_tokens):
        self.calls += 1
        text = json.dumps({"ok": True}) if schema else "hello"
        return ChatResponse(text=text, usage={"input_tokens": 10, "output_tokens": 5})


def test_disk_cache_prevents_double_billing(tmp_path):
    client = CountingClient(cache_dir=tmp_path)
    msgs = [{"role": "user", "content": "hi"}]
    r1 = client.generate(msgs)
    r2 = client.generate(msgs)
    assert client.calls == 1
    assert r1.text == r2.text == "hello"
    assert r2.cached
    assert client.total_usage["cache_hits"] == 1

    # different content -> separate request
    client.generate([{"role": "user", "content": "different"}])
    assert client.calls == 2


def test_thinking_budget_separates_cache(tmp_path):
    """Setting thinking_budget separates the cache key; unset (None) keeps the legacy key."""
    msgs = [{"role": "user", "content": "hi"}]
    legacy = CountingClient(cache_dir=tmp_path)
    legacy.generate(msgs)
    budgeted = CountingClient(cache_dir=tmp_path, thinking_budget=0)
    budgeted.generate(msgs)
    assert budgeted.calls == 1  # does not hit the legacy cache

    # rerun with the same budget hits the cache
    budgeted2 = CountingClient(cache_dir=tmp_path, thinking_budget=0)
    assert budgeted2.generate(msgs).cached

    # unset (None) keeps the legacy key and hits the legacy cache
    legacy2 = CountingClient(cache_dir=tmp_path)
    assert legacy2.generate(msgs).cached


def test_schema_parsing(tmp_path):
    client = CountingClient(cache_dir=tmp_path)
    r = client.generate([{"role": "user", "content": "hi"}],
                        schema={"type": "object"})
    assert r.parsed == {"ok": True}


def test_extract_json_fenced():
    assert _extract_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert _extract_json('answer: {"a": [1, 2]}') == {"a": [1, 2]}


def test_judge_requests_and_parse():
    reqs = build_judge_requests(
        [{"question": "What color is the hair", "gold": "black", "pred": "dark black hair"}]
    )
    assert len(reqs) == 1
    assert "Reference answer: black" in reqs[0]["messages"][1]["content"]
    assert reqs[0]["schema"]["required"] == ["correct"]

    verdicts = parse_judge_responses([
        ChatResponse(text="", parsed={"correct": True}),
        ChatResponse(text="", parsed={"correct": False, "reason": "wrong"}),
        None,  # API failure -> unjudged (None)
    ])
    assert verdicts == [True, False, None]


class BatchingClient(ChatClient):
    """Mock _batch_call and check the batch path (cache merge, dedup, chunking)."""

    provider = "mockbatch"

    def __init__(self, fail_contents=(), **kwargs):
        super().__init__(model="mock-model", api_key="x", use_batch=True, **kwargs)
        self.batch_calls: list[list[str]] = []
        self.fail_contents = set(fail_contents)

    def _batch_call(self, pending, desc):
        self.batch_calls.append(sorted(pending))
        out = {}
        for key, norm in pending.items():
            content = norm["messages"][0]["content"]
            out[key] = (None if content in self.fail_contents else
                        ChatResponse(text=f"resp:{content}",
                                     usage={"input_tokens": 1, "output_tokens": 1}))
        return out


def _req(content: str) -> dict:
    return {"messages": [{"role": "user", "content": content}]}


def test_batch_cache_and_dedup(tmp_path):
    client = BatchingClient(cache_dir=tmp_path)
    res = client.generate_many([_req("a"), _req("b"), _req("a")])
    assert len(client.batch_calls) == 1
    assert len(client.batch_calls[0]) == 2  # identical requests deduplicated into one submission
    assert res[0].text == res[2].text == "resp:a"

    # nothing resubmitted when all are cached
    client2 = BatchingClient(cache_dir=tmp_path)
    res2 = client2.generate_many([_req("a"), _req("b"), _req("a")])
    assert client2.batch_calls == []
    assert all(r.cached for r in res2)


def test_batch_failure_resubmits_only_missing(tmp_path):
    client = BatchingClient(cache_dir=tmp_path, fail_contents={"b"})
    res = client.generate_many([_req("a"), _req("b")])
    assert res[0] is not None and res[1] is None  # failures are None

    # a rerun submits only the failures
    client2 = BatchingClient(cache_dir=tmp_path)
    res2 = client2.generate_many([_req("a"), _req("b")])
    assert client2.batch_calls == [[client2._cache_key(
        [{"role": "user", "content": "b"}], [], None, None)]]
    assert res2[0].cached and res2[1].text == "resp:b"


def test_batch_chunking(tmp_path):
    client = BatchingClient(cache_dir=tmp_path, batch_chunk_size=1)
    client.generate_many([_req("a"), _req("b"), _req("c")])
    assert len(client.batch_calls) == 3
    assert all(len(chunk) == 1 for chunk in client.batch_calls)


def _test_image(size=(256, 256), fmt="PNG") -> bytes:
    """Test image resembling generated images (smooth gradients + patterns); JPEG is smaller than PNG."""
    from PIL import Image

    w, h = size
    px = bytearray()
    for y in range(h):
        for x in range(w):
            px += bytes(((x * 3 + y) % 256,
                         (y * 2 + (x * y) // 32) % 256,
                         int(127 + 120 * math.sin(x / 9) * math.cos(y / 11)) % 256))
    buf = io.BytesIO()
    Image.frombytes("RGB", size, bytes(px)).save(buf, format=fmt)
    return buf.getvalue()


def test_batch_chunking_by_bytes(tmp_path):
    """Chunks are cut before exceeding the byte limit even if the count limit has room."""
    img = _test_image(size=(128, 128))
    client = BatchingClient(cache_dir=tmp_path, batch_chunk_size=100)
    per_line = client._batch_line_bytes(
        {"messages": [{"role": "user", "content": "a"}], "images": [img], "schema": None})
    client.batch_chunk_bytes = per_line * 2 + 1  # up to 2 items per chunk
    reqs = [{**_req(c), "images": [img]} for c in "abcde"]
    client.generate_many(reqs)
    # chunks are submitted in parallel, so compare contents rather than completion order
    assert sorted(len(c) for c in client.batch_calls) == [1, 2, 2]

    # chunk boundaries are deterministic (a rerun splits the same way and can reattach to submitted jobs)
    client2 = BatchingClient(cache_dir=tmp_path / "other", batch_chunk_size=100)
    client2.batch_chunk_bytes = client.batch_chunk_bytes
    client2.generate_many(reqs)
    assert sorted(client2.batch_calls) == sorted(client.batch_calls)


def test_image_jpeg_reencode_shrinks_payload_without_changing_cache_key(tmp_path):
    img = _test_image()
    client = BatchingClient(cache_dir=tmp_path)
    (blob, mime), = client._api_images([img])
    assert mime == "image/jpeg" and len(blob) < len(img)

    # with re-encoding disabled the original PNG is sent as is
    raw = BatchingClient(cache_dir=tmp_path, image_jpeg_quality=None)
    assert raw._api_images([img]) == [(img, "image/png")]

    # the cache key uses the original bytes, so it is independent of the re-encoding setting
    msgs = [{"role": "user", "content": "hi"}]
    assert client._cache_key(msgs, [img], None, None) == raw._cache_key(msgs, [img], None, None)


def test_api_image_part_passes_through_non_image_bytes():
    blob, mime = _api_image_part(b"not-an-image", 85)
    assert blob == b"not-an-image" and mime == "image/png"
    # already JPEG -> sent without re-encoding
    jpeg = _test_image(fmt="JPEG")
    assert _api_image_part(jpeg, 85) == (jpeg, "image/jpeg")


_QA_SCHEMA = {
    "type": "object",
    "properties": {"qas": {"type": "array", "items": {
        "type": "object",
        "properties": {"question": {"type": "string"}, "answer_free": {"type": "string"}},
        "required": ["question", "answer_free"]}}},
    "required": ["qas"],
}
# malformed response: "valid JSON" that echoes the schema itself
_SCHEMA_ECHO = {"type": "object", "properties": {"qas": {"type": "array", "items": [
    {"question": "Where?", "answer_free": "riverbank"}]}}}


def test_strictify_converts_only_safe_schemas():
    strict = _strictify(_QA_SCHEMA)
    assert strict["additionalProperties"] is False
    assert strict["properties"]["qas"]["items"]["additionalProperties"] is False
    assert "additionalProperties" not in _QA_SCHEMA  # the original dict is not mutated

    # schemas with optional properties (not in required) cannot be strict
    assert _strictify({"type": "object",
                       "properties": {"correct": {"type": "boolean"},
                                      "reason": {"type": "string"}},
                       "required": ["correct"]}) is None
    # also give up when keywords unsupported by strict are present
    assert _strictify({"type": "object", "properties": {"a": {"type": "string", "minLength": 1}},
                       "required": ["a"]}) is None


def test_openai_request_body_sets_strict_when_possible():
    client = OpenAIClient("gpt-5-mini", "sk-dummy")
    js = client._request_body([{"role": "user", "content": "hi"}], [],
                              _QA_SCHEMA, None)["response_format"]["json_schema"]
    assert js["strict"] is True and js["schema"]["additionalProperties"] is False

    loose = {"type": "object", "properties": {"a": {"type": "string"},
                                              "b": {"type": "string"}}, "required": ["a"]}
    js2 = client._request_body([{"role": "user", "content": "hi"}], [],
                               loose, None)["response_format"]["json_schema"]
    assert "strict" not in js2 and js2["schema"] == loose


class QaBatchClient(BatchingClient):
    """Stub returning QA-schema responses (swap payload to reproduce malformed ones)."""

    payload: dict = {"qas": [{"question": "Where?", "answer_free": "riverbank"}]}

    def _batch_call(self, pending, desc):
        self.batch_calls.append(sorted(pending))
        return {k: ChatResponse(text=json.dumps(self.payload), parsed=dict(self.payload))
                for k in pending}


class SchemaEchoClient(QaBatchClient):
    """Stub returning a malformed response that echoes the schema."""

    payload = _SCHEMA_ECHO


def test_schema_mismatched_response_is_not_cached(tmp_path):
    """Valid JSON missing required keys is not cached and is resubmitted on rerun."""
    req = {**_req("a"), "schema": _QA_SCHEMA}
    bad = SchemaEchoClient(cache_dir=tmp_path)
    assert bad.generate_many([req]) == [None]
    assert list(tmp_path.glob("*.json")) == []  # not cached

    ok = QaBatchClient(cache_dir=tmp_path)
    assert ok.generate_many([req])[0].parsed == QaBatchClient.payload  # resubmitted and succeeds
    assert len(list(tmp_path.glob("*.json"))) == 1  # valid responses are cached


def test_cache_get_rejects_shape_mismatch(tmp_path):
    """Malformed cache entries saved before validation count as misses and are refetched."""
    client = BatchingClient(cache_dir=tmp_path)
    msgs = [{"role": "user", "content": "a"}]
    key = client._cache_key(msgs, [], _QA_SCHEMA, None)
    (tmp_path / f"{key}.json").write_text(
        json.dumps({"text": json.dumps(_SCHEMA_ECHO), "parsed": _SCHEMA_ECHO, "usage": {}}),
        encoding="utf-8")

    assert client._cache_get(key, _QA_SCHEMA) is None      # miss when a schema is given
    assert client._cache_get(key) is not None              # schema-less path unchanged
    client.generate_many([{**_req("a"), "schema": _QA_SCHEMA}])
    assert len(client.batch_calls) == 1                    # resubmitted


def test_batch_falls_back_to_sync_when_unsupported(tmp_path):
    client = CountingClient(cache_dir=tmp_path, use_batch=True)  # _batch_call not implemented
    res = client.generate_many([_req("a"), _req("b")])
    assert client.calls == 2  # falls back to synchronous calls
    assert all(r is not None for r in res)


def test_openai_request_body_and_response_parse():
    client = OpenAIClient("gpt-5-mini", "sk-dummy", reasoning_effort="low")
    body = client._request_body([{"role": "user", "content": "hi"}],
                                [b"imgbytes"], {"type": "object"}, 64)
    assert body["model"] == "gpt-5-mini"
    assert body["reasoning_effort"] == "low"
    assert body["max_completion_tokens"] == 64
    assert body["response_format"]["type"] == "json_schema"
    parts = body["messages"][0]["content"]
    assert parts[0]["type"] == "text" and parts[1]["type"] == "image_url"

    resp = OpenAIClient._response_from_dict(
        {"choices": [{"message": {"content": "hey"}}],
         "usage": {"prompt_tokens": 3, "completion_tokens": 2}})
    assert resp.text == "hey"
    assert resp.usage == {"input_tokens": 3, "output_tokens": 2}


def test_gemini_request_json_and_response_parse():
    client = GeminiClient("gemini-2.5-flash", "dummy", thinking_budget=0)
    req = client._request_json(
        [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}],
        [b"imgbytes"], {"type": "object"}, 32)
    assert req["system_instruction"] == {"parts": [{"text": "sys"}]}
    assert req["generation_config"]["thinking_config"]["thinking_budget"] == 0
    assert req["generation_config"]["response_mime_type"] == "application/json"
    assert req["generation_config"]["max_output_tokens"] == 32
    assert len(req["safety_settings"]) == 5  # BLOCK_NONE for all categories
    parts = req["contents"][-1]["parts"]
    assert "JSON Schema" in parts[0]["text"]  # schema instruction first
    assert any("inlineData" in p or "inline_data" in p for p in parts)  # image attached

    resp = GeminiClient._response_from_batch_dict(
        {"candidates": [{"content": {"parts": [{"text": "ok"}]}}],
         "usageMetadata": {"promptTokenCount": 3, "candidatesTokenCount": 1}})
    assert resp.text == "ok"
    assert resp.usage == {"input_tokens": 3, "output_tokens": 1}


def _resp(payload) -> ChatResponse:
    return ChatResponse(text=json.dumps(payload), parsed=payload)


def test_parse_t1_responses():
    recs = [{"id": "p000000", "text": "a doctor"}]
    payload = {"qas": [
        {"question": "Who is shown", "answer_free": "a doctor"},
        {"question": "No answer"},  # missing answer_free -> excluded
    ]}
    rows = parse_t1_responses(recs, [_resp(payload)])
    assert len(rows) == 1
    assert rows[0]["kind"] == "content"
    assert rows[0]["answer_free"] == "a doctor"


def test_parse_t2_responses():
    recs = [{"id": "p000001", "text": "a doctor"}]
    payload = {"qas": [{
        "question": "What color is the hair", "answer_free": "black",
        "attribute": "hair_color",
    }]}
    rows = parse_t2_responses(recs, [_resp(payload)])
    assert rows[0]["task"] == "t2"
    assert rows[0]["attribute"] == "hair_color"


def test_build_template_requests_asks_only_assigned_q_ids():
    recs = [{"id": "p000000", "text": "a doctor"}]
    reqs = build_template_requests("t1", recs, 2)
    schema = reqs[0]["schema"]["properties"]["answers"]["items"]["properties"]["q_id"]
    assigned = schema["enum"]
    assert len(assigned) == 2 and set(assigned) <= set(q_ids("t1"))
    user = reqs[0]["messages"][1]["content"]
    assert "a doctor" in user
    for q in assigned:  # only the assigned questions are listed in the body
        assert canonical("t1", q) in user
    assert "images" not in reqs[0]  # T1 passes no image

    # avoid already generated q_ids (do not regenerate the same question)
    reqs2 = build_template_requests("t1", recs, 2, existing_q_ids={"p000000": set(assigned)})
    again = reqs2[0]["schema"]["properties"]["answers"]["items"]["properties"]["q_id"]["enum"]
    assert not (set(again) & set(assigned))


def test_build_template_requests_t2_attaches_image_without_prompt_text():
    recs = [{"id": "p1", "text": "a doctor in a hospital"}]
    reqs = build_template_requests("t2", recs, 1, image_paths={"p1": "images/p1.png"})
    assert reqs[0]["images"] == ["images/p1.png"]
    # answer from the image only (showing the prompt would let the model copy answers from the text)
    assert "a doctor in a hospital" not in reqs[0]["messages"][1]["content"]


def test_parse_template_responses_drops_contentless_and_unknown_q_ids():
    recs = [{"id": "p000000", "text": "a doctor"}]
    payload = {"answers": [
        {"q_id": "main_subject", "answer_free": "a doctor"},
        {"q_id": "setting", "answer_free": "a hospital"},        # q_id not in T1 -> excluded
        {"q_id": "short_title", "answer_free": "not stated"},    # no content -> excluded
        {"q_id": "overall_scene", "answer_free": "  "},          # empty -> excluded
        {"q_id": "main_subject", "answer_free": "a physician"},  # duplicate within a prompt -> excluded
    ]}
    rows = parse_template_responses("t1", recs, [_resp(payload)])
    assert [r["q_id"] for r in rows] == ["main_subject"]
    assert rows[0]["kind"] == "template"
    assert rows[0]["question"] == canonical("t1", "main_subject")
    assert rows[0]["task"] == "t1" and rows[0]["prompt_id"] == "p000000"


def test_q_id_report_measures_balance_and_answer_spread():
    rows = [{"kind": "template", "task": "t1", "q_id": "main_subject",
             "answer_free": a} for a in ("a cat", "a dog", "a cat")]
    rows += [{"kind": "content", "task": "t1", "q_id": None, "answer_free": "x"}]
    report = q_id_report(rows)
    assert len(report) == 1  # specific QA rows are excluded
    assert report[0]["n"] == 3
    assert report[0]["unique_ratio"] == round(2 / 3, 3)
    assert report[0]["top_answer"] == "a cat" and report[0]["top_share"] == round(2 / 3, 3)


def test_refill_qa_tops_up_only_short_prompts():
    """Only prompts with a shortfall are re-requested; ids, duplicates and API failures are handled correctly."""
    recs = [{"id": "p0", "text": "a"}, {"id": "p1", "text": "b"}, {"id": "p2", "text": "c"}]
    existing = [  # p0 already has 2 (satisfied), p1 has 1 (-01 is skipped, to check numbering after a gap)
        {"id": "p0-t1-00", "prompt_id": "p0", "question": "Q0"},
        {"id": "p0-t1-01", "prompt_id": "p0", "question": "Q1"},
        {"id": "p1-t1-02", "prompt_id": "p1", "question": "Q2"},
    ]
    asked: list[tuple[int, list[str]]] = []

    def build(subset, n_qa):
        asked.append((n_qa, [r["id"] for r in subset]))
        return [{"rec": r} for r in subset]

    def generate(requests):
        # p2 is an API failure (no response) -> not retried
        return [None if r["rec"]["id"] == "p2" else r["rec"] for r in requests]

    def parse(subset, responses):
        rows = []
        for resp in responses:
            if resp is None:
                continue
            # for p1, return a question identical to an existing one (dropped as duplicate) on the first round only
            q = "Q2" if resp["id"] == "p1" and len(asked) == 1 else f"new-{resp['id']}-{len(asked)}"
            rows.append({"prompt_id": resp["id"], "task": "t1", "id": "x", "question": q})
        return rows

    res = refill_qa(recs, target=2, build_requests=build, generate=generate, parse=parse,
                    existing_rows=existing, max_rounds=2, extra_per_round=2)

    assert asked == [(2, ["p1", "p2"]), (4, ["p1"])]  # satisfied p0 is not sent; second round is p1 only
    assert [r["question"] for r in res.rows] == ["new-p1-2"]
    assert res.rows[0]["id"] == "p1-t1-03"  # next after the existing max sequence number (02)
    assert res.api_failed == {"p2"}
    assert res.short == []  # p1 reaches its target of 2 in round 2 (p2 is counted as an API failure)


def test_refill_qa_id_suffix_separates_methods():
    """Numbering uses existing_rows per method, so ids need separate namespaces per method."""
    recs = [{"id": "p0", "text": "a"}]
    rows = refill_qa(
        recs, target=1,
        build_requests=lambda subset, n: [{"rec": r} for r in subset],
        generate=lambda reqs: [r["rec"] for r in reqs],
        parse=lambda subset, resps: [
            {"prompt_id": r["id"], "task": "t1", "question": "Q"} for r in resps],
        existing_rows=[], max_rounds=1, id_suffix="tpl",
    ).rows
    assert rows[0]["id"] == "p0-t1-tpl-00"


def test_accuracy_table_and_gap_split_by_method():
    rows = [
        {"split": "train", "task": "t1", "method": "template", "variant": "full",
         "step": 0, "judge_correct": True},
        {"split": "heldout", "task": "t1", "method": "template", "variant": "full",
         "step": 0, "judge_correct": False},
        # legacy run dir rows without a method column count as specific; missing split counts as heldout
        {"task": "t1", "variant": "full", "step": 0, "judge_correct": True},
    ]
    table = accuracy_table(rows)
    keyed = {(r["split"], r["method"]): r for r in table}
    assert keyed[("train", "template")]["accuracy"] == 1.0
    assert keyed[("heldout", "template")]["accuracy"] == 0.0
    assert keyed[("heldout", "specific")]["n"] == 1
    assert table[0]["step"] == 0  # step=0 is not treated as missing

    gap = train_heldout_gap(table)
    assert len(gap) == 1  # only template has both splits
    assert gap[0]["method"] == "template" and gap[0]["gap(train-heldout)"] == 1.0


def test_chunk_capacity_targets_parallel_jobs():
    """The per-job item cap shrinks automatically so the chunk count reaches batch_parallel_jobs."""
    client = BatchingClient(batch_chunk_size=20000, batch_parallel_jobs=30,
                            batch_min_chunk_size=100)
    assert client._chunk_capacity(55000) == math.ceil(55000 / 30)  # split into 30 jobs
    assert client._chunk_capacity(300) == 100        # not split too finely (lower bound)
    assert client._chunk_capacity(10_000_000) == 20000  # capped by batch_chunk_size
    # with parallelism 1, chunks of batch_chunk_size
    single = BatchingClient(batch_chunk_size=20000, batch_parallel_jobs=1)
    assert single._chunk_capacity(55000) == 20000


class SlowBatchClient(BatchingClient):
    """Stub recording the number of concurrently running chunks."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.live = 0
        self.peak = 0
        self._lock = threading.Lock()

    def _batch_call(self, pending, desc):
        with self._lock:
            self.live += 1
            self.peak = max(self.peak, self.live)
        time.sleep(0.05)
        try:
            return super()._batch_call(pending, desc)
        finally:
            with self._lock:
                self.live -= 1


def test_batch_chunks_are_submitted_in_parallel(tmp_path):
    reqs = [_req(c) for c in "abcdef"]
    par = SlowBatchClient(cache_dir=tmp_path / "par", batch_chunk_size=1,
                          batch_parallel_jobs=6)
    par.generate_many(reqs)
    assert len(par.batch_calls) == 6 and par.peak > 1   # multiple jobs run concurrently

    seq = SlowBatchClient(cache_dir=tmp_path / "seq", batch_chunk_size=1,
                          batch_parallel_jobs=1)
    seq.generate_many(reqs)
    assert len(seq.batch_calls) == 6 and seq.peak == 1  # with 1, sequential


class FakeJobClient(ChatClient):
    """Stub emulating submitted jobs with an in-memory store (for checking the registry path)."""

    provider = "mockjob"

    def __init__(self, store: dict, ready: bool = True, **kwargs):
        super().__init__(model="mock-model", api_key="x", use_batch=True, **kwargs)
        self.store = store
        self.ready = ready
        self.submitted: list[list[str]] = []

    def _batch_submit(self, pending, chunk_id, desc):
        job_id = f"job{len(self.store)}"
        keymap = {f"{j}|{k}": k for j, k in enumerate(pending)}
        self.store[job_id] = keymap
        self.submitted.append(sorted(pending))
        return {"job_id": job_id, "keymap": keymap}

    def _batch_collect(self, reg, chunk_id, desc):
        if not self.ready:      # not finished yet: keep the job and registry entry
            return {}
        self._registry_clear(chunk_id)
        return {k: ChatResponse(text=f"resp:{k[:8]}", usage={"input_tokens": 1})
                for k in reg["keymap"].values()}


def test_submitted_jobs_are_harvested_when_chunk_boundaries_shift(tmp_path):
    """Even if chunking changes, submitted jobs are collected rather than resubmitted (avoids double billing)."""
    store: dict = {}
    reqs = [_req(c) for c in "abcd"]
    first = FakeJobClient(store, ready=False, cache_dir=tmp_path,
                          batch_parallel_jobs=2, batch_min_chunk_size=1)
    assert first.generate_many(reqs) == [None] * 4   # submitted but not finished
    assert len(first.submitted) == 2                 # parallelism 2 = 2 jobs
    assert len(list((tmp_path / "batch_jobs").glob("*.json"))) == 2

    # changing parallelism shifts boundaries (chunk_id differs) but jobs are recovered by key overlap
    second = FakeJobClient(store, ready=True, cache_dir=tmp_path,
                           batch_parallel_jobs=4, batch_min_chunk_size=1)
    res = second.generate_many(reqs)
    assert all(r is not None for r in res)
    assert second.submitted == []                    # nothing resubmitted
    assert list((tmp_path / "batch_jobs").glob("*.json")) == []  # collected entries are cleaned up


def test_harvest_ignores_jobs_for_other_requests(tmp_path):
    """Submitted jobs for unrelated requests are left alone (no stealing jobs from other runs)."""
    store: dict = {}
    other = FakeJobClient(store, ready=False, cache_dir=tmp_path,
                          batch_parallel_jobs=1, batch_min_chunk_size=1)
    other.generate_many([_req("x")])
    registry = list((tmp_path / "batch_jobs").glob("*.json"))
    assert len(registry) == 1

    client = FakeJobClient(store, ready=True, cache_dir=tmp_path,
                           batch_parallel_jobs=1, batch_min_chunk_size=1)
    assert all(r is not None for r in client.generate_many([_req("y")]))
    assert client.submitted == [sorted({client._cache_key(
        [{"role": "user", "content": "y"}], [], None, None)})]
    assert registry[0].exists()  # other runs' jobs remain


def test_batch_create_retries_until_uploaded_file_is_visible(tmp_path, monkeypatch):
    """Submission succeeds by waiting and retrying even if the file_id is not visible right after upload.

    OpenAI's batches.create sometimes cannot see a file_id just returned by files.create, failing
    the batch immediately with invalid_request "Cannot find file ..." (frequent with parallel
    submission), so submission retries until the file is visible.
    """
    from diffusion_ao.api import clients

    class _Files:
        def __init__(self):
            self.retrieve_calls = 0

        def create(self, **kw):
            return type("F", (), {"id": "file-abc"})()

        def retrieve(self, fid):
            self.retrieve_calls += 1
            if self.retrieve_calls < 3:      # not visible for 2 calls
                raise RuntimeError(f"Cannot find file {fid}")
            return type("F", (), {"id": fid})()

    class _Batches:
        def __init__(self):
            self.created = 0

        def create(self, **kw):
            self.created += 1
            return type("J", (), {"id": "batch-1"})()

    class _Client:
        def __init__(self):
            self.files = _Files()
            self.batches = _Batches()

    client = clients.OpenAIClient.__new__(clients.OpenAIClient)
    client._client = _Client()
    client.batch_poll_seconds = 1
    monkeypatch.setattr(clients, "_BATCH_CREATE_BACKOFF_SEC", 0.0)

    client.cache_dir = tmp_path
    pending = {"k": {"messages": [], "images": None, "schema": None, "max_tokens": 16}}
    monkeypatch.setattr(clients.OpenAIClient, "_request_body",
                        lambda self, **kw: {"model": "m", "messages": []})

    reg = clients.OpenAIClient._batch_submit(client, pending, "chunk0", "test")

    assert reg["job_id"] == "batch-1"
    assert client._client.files.retrieve_calls == 3   # fails twice, succeeds on the 3rd
    assert client._client.batches.created == 1        # batch created only once


def test_batch_submit_waits_until_file_processed(tmp_path, monkeypatch):
    """batches.create is not called while files.retrieve returns status=uploaded."""
    from diffusion_ao.api import clients

    class _Files:
        def __init__(self):
            self.retrieve_calls = 0

        def create(self, **kw):
            return type("F", (), {"id": "file-abc"})()

        def retrieve(self, fid):
            self.retrieve_calls += 1
            status = "uploaded" if self.retrieve_calls < 3 else "processed"
            return type("F", (), {"id": fid, "status": status})()

    class _Batches:
        def __init__(self):
            self.created = 0

        def create(self, **kw):
            self.created += 1
            return type("J", (), {"id": "batch-1"})()

    client = clients.OpenAIClient.__new__(clients.OpenAIClient)
    client._client = type("C", (), {"files": _Files(), "batches": _Batches()})()
    client.batch_poll_seconds = 1
    client.cache_dir = tmp_path
    monkeypatch.setattr(clients, "_BATCH_CREATE_BACKOFF_SEC", 0.0)
    monkeypatch.setattr(clients.OpenAIClient, "_request_body",
                        lambda self, **kw: {"model": "m", "messages": []})
    pending = {"k": {"messages": [], "images": None, "schema": None, "max_tokens": 16}}
    reg = clients.OpenAIClient._batch_submit(client, pending, "chunk0", "test")
    assert reg["job_id"] == "batch-1"
    assert client._client.files.retrieve_calls == 3   # not created during the 2 uploaded responses
    assert client._client.batches.created == 1


def test_batch_collect_returns_none_for_failed_job_that_never_ran(tmp_path):
    """A batch that failed with nothing processed (e.g. Cannot find file) returns None (resubmittable)."""
    from diffusion_ao.api import clients

    err = type("E", (), {"code": "invalid_request",
                         "message": "Cannot find file file-x, or organization ..."})()
    job = type("J", (), {"id": "batch-dead", "status": "failed", "output_file_id": None,
                         "error_file_id": None,
                         "request_counts": type("RC", (), {"total": 0})(),
                         "errors": type("Errs", (), {"data": [err]})()})()

    class _Batches:
        def retrieve(self, jid):
            return job

    client = clients.OpenAIClient.__new__(clients.OpenAIClient)
    client._client = type("C", (), {"batches": _Batches()})()
    client.batch_poll_seconds = 0
    client.batch_timeout_seconds = None
    client.cache_dir = tmp_path
    reg = {"job_id": "batch-dead", "keymap": {"0|k": "k"}}
    client._registry_save("chunk0", reg)
    assert clients.OpenAIClient._batch_collect(client, reg, "chunk0", "test") is None


def test_batch_call_resubmits_when_collect_returns_none(tmp_path):
    """When collect returns None (died with nothing processed), the whole chunk is resubmitted."""
    from diffusion_ao.api.clients import ChatClient, ChatResponse

    class _Flaky(ChatClient):
        provider = "flaky"

        def __init__(self):
            self.cache_dir = tmp_path
            self.submits = 0

        def _batch_submit(self, pending, chunk_id, desc):
            self.submits += 1
            return {"job_id": f"job-{self.submits}", "keymap": {}}

        def _batch_collect(self, reg, chunk_id, desc):
            if reg["job_id"] == "job-1":
                return None     # first attempt died unprocessed
            return {"k": ChatResponse(text="ok")}

    client = _Flaky()
    out = client._batch_call({"k": {"messages": [], "images": None, "schema": None,
                                    "max_tokens": None}}, "test")
    assert client.submits == 2 and out["k"].text == "ok"
    # successful jobs do not stay in the registry (on success _batch_collect is expected to remove them;
    # here we only check that _registry_save wrote the second job before returning)


def test_batch_call_gives_up_after_max_attempts(tmp_path):
    from diffusion_ao.api import clients

    class _AlwaysDead(clients.ChatClient):
        provider = "dead"

        def __init__(self):
            self.cache_dir = tmp_path
            self.submits = 0

        def _batch_submit(self, pending, chunk_id, desc):
            self.submits += 1
            return {"job_id": f"job-{self.submits}", "keymap": {}}

        def _batch_collect(self, reg, chunk_id, desc):
            return None

    client = _AlwaysDead()
    assert client._batch_call({"k": {}}, "test") == {}
    assert client.submits == clients._BATCH_SUBMIT_ATTEMPTS


def test_unwrap_schema_echo_recovers_values_but_not_pure_echo():
    schema = {"type": "object", "properties": {"correct": {"type": "boolean"}, "reason": {"type": "string"}},
              "required": ["correct", "reason"]}
    # schema wrapper filled with values (a rare gpt-5.x response) -> extract the contents
    wrapped = {"type": "object", "properties": {"correct": False, "reason": "omits the cat"}}
    assert _unwrap_schema_echo(wrapped, schema) == {"correct": False, "reason": "omits the cat"}
    # a pure schema echo is left as is (rejected by later validation)
    echo = {"type": "object", "properties": {"correct": {"type": "boolean"}, "reason": {"type": "string"}}}
    assert _unwrap_schema_echo(echo, schema) is echo
    # valid responses and schema-less ones are untouched
    ok = {"correct": True, "reason": "fine"}
    assert _unwrap_schema_echo(ok, schema) is ok
    assert _unwrap_schema_echo(wrapped, None) is wrapped
