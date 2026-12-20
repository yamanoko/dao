"""Behavior tests for 30 (QA generation); API calls are stubbed.

Checks that the template method (kind=template) and the specific-QA method (kind=content /
unspecified_attribute) run independently per task, and that runs only append without breaking existing QA.
"""
from __future__ import annotations

import importlib.util
import json
from collections import Counter
from pathlib import Path

import pytest

from diffusion_ao.api.clients import ChatResponse
from diffusion_ao.dataset.cache_io import activation_dir, write_jsonl
from diffusion_ao.qa.templates import q_ids

REPO = Path(__file__).resolve().parents[1]


def _assigned_q_ids(request: dict) -> list[str]:
    """q_ids assigned to a template-method request (the schema enum)."""
    items = request["schema"]["properties"]["answers"]["items"]
    return items["properties"]["q_id"]["enum"]


def _requested_n(request: dict) -> int:
    """Extracts N from "Generate N question-answer pairs" in a specific-QA request."""
    text = request["messages"][-1]["content"]
    return int(text.split("Generate ")[1].split(" ")[0])


class FakeClient:
    """Stub where T1 succeeds and T2 fails entirely (same as a whole batch failing).

    Returns answers for the assigned q_ids for the template method, and question + answer for specific QA.
    """

    def __init__(self, t2_ok: bool = False) -> None:
        self.t2_ok = t2_ok
        self.calls: list[tuple[str, int]] = []  # (desc, number of requests)

    def _payload(self, request: dict, desc: str, round_idx: int) -> dict:
        # desc is "T1 template"; when targets differ by split it becomes "T1 template [heldout]"
        if "template" in desc:
            return {"answers": [{"q_id": q, "answer_free": f"answer for {q}"}
                                for q in _assigned_q_ids(request)]}
        return {"qas": [{"question": "What color?", "answer_free": "black",
                         "attribute": "clothing_color"}]}

    def generate_many(self, requests, max_concurrency=8, desc="api"):
        round_idx = len([c for c in self.calls if c[0] == desc])
        self.calls.append((desc, len(requests)))
        if desc.startswith("T2") and not self.t2_ok:
            return [None] * len(requests)
        return [ChatResponse(text=json.dumps(p), parsed=p)
                for p in (self._payload(r, desc, round_idx) for r in requests)]

    def usage_summary(self):
        return {"input_tokens": 1, "output_tokens": 1}


def _load_script():
    spec = importlib.util.spec_from_file_location(
        "qa30", REPO / "scripts" / "30_generate_qa.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _setup(tmp_path, derived: str | None = None, qa: dict | None = None) -> Path:
    cfg = tmp_path / "cfg.yaml"
    paths: dict = {"root": str(tmp_path)}
    if derived:
        paths["derived"] = derived
    qa_cfg = {"t1_template_per_prompt": 1, "t1_specific_per_prompt": 1,
              "t2_template_per_prompt": 1, "t2_specific_per_prompt": 1,
              # Blind filter is tested in test_specific_qa_filters.py (here it is off to fix the call count)
              "blind_filter": False}
    qa_cfg.update(qa or {})
    cfg.write_text(json.dumps({
        "run_name": "t", "paths": paths,
        "api": {"provider": "openai"}, "qa": qa_cfg,
    }), encoding="utf-8")  # JSON is a subset of YAML

    data_root = tmp_path / "data"
    (data_root / "images").mkdir(parents=True)
    (data_root / "images" / "p0.png").write_bytes(b"png")
    write_jsonl(data_root / "prompts.jsonl",
                [{"id": "p0", "text": "a doctor", "underspecified": ["gender"]}])
    write_jsonl(activation_dir(data_root) / "manifest.jsonl",
                [{"id": "p0", "image": "images/p0.png"}])
    return cfg


def _run(mod, monkeypatch, cfg, tasks: str, client: FakeClient, extra: tuple = ("--parallel", "1")):
    # sequential by default (tests check the order of API calls); parallel runs are tested separately
    monkeypatch.setattr(mod, "create_client", lambda *a, **kw: client)
    monkeypatch.setattr("sys.argv", ["30_generate_qa.py", "--config", str(cfg),
                                     "--tasks", tasks, *extra])
    mod.main()


def _read(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines()]


def test_t2_total_failure_keeps_existing_file_and_exits_nonzero(tmp_path, monkeypatch):
    """When the whole batch fails, the existing t2.jsonl is not overwritten with 0 rows and the exit code is nonzero."""
    mod = _load_script()
    cfg = _setup(tmp_path)
    qa_dir = tmp_path / "data" / "qa"
    qa_dir.mkdir(parents=True)
    (qa_dir / "t2.jsonl").write_text('{"id": "keep-me"}\n', encoding="utf-8")

    with pytest.raises(SystemExit) as e:
        _run(mod, monkeypatch, cfg, "t2", FakeClient(t2_ok=False))
    assert e.value.code == 1
    assert "keep-me" in (qa_dir / "t2.jsonl").read_text(encoding="utf-8")


def test_success_writes_both_methods(tmp_path, monkeypatch):
    mod = _load_script()
    cfg = _setup(tmp_path)
    _run(mod, monkeypatch, cfg, "t1,t2", FakeClient(t2_ok=True))

    qa_dir = tmp_path / "data" / "qa"
    t1, t2 = _read(qa_dir / "t1.jsonl"), _read(qa_dir / "t2.jsonl")
    assert {r["kind"] for r in t1} == {"template", "content"}
    assert {r["kind"] for r in t2} == {"template", "unspecified_attribute"}
    # template-method rows carry a q_id, and the question is the canonical phrasing
    tpl = next(r for r in t1 if r["kind"] == "template")
    assert tpl["q_id"] and tpl["question"]
    # id namespaces are separated by method (same numbering does not collide)
    assert {r["id"] for r in t1} == {"p0-t1-tpl-00", "p0-t1-sp-00"}
    assert {r["id"] for r in t2} == {"p0-t2-tpl-00", "p0-t2-sp-00"}


def test_qa_goes_to_derived_root(tmp_path, monkeypatch):
    """With paths.derived: QA goes to the derived side, the data side (prompts/images) stays input-only."""
    mod = _load_script()
    cfg = _setup(tmp_path, derived="derived")
    _run(mod, monkeypatch, cfg, "t1,t2", FakeClient(t2_ok=True))

    assert (tmp_path / "derived" / "qa" / "t1.jsonl").exists()
    assert (tmp_path / "derived" / "qa" / "t2.jsonl").exists()
    assert not (tmp_path / "data" / "qa").exists()


def _add_prompt(tmp_path: Path, pid: str) -> None:
    """Adds one new prompt that has completed up to 20 (appended to prompts.jsonl / images / manifest)."""
    data_root = tmp_path / "data"
    (data_root / "images" / f"{pid}.png").write_bytes(b"png")
    with open(data_root / "prompts.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"id": pid, "text": f"a nurse {pid}", "underspecified": ["gender"]})
                + "\n")
    with open(activation_dir(data_root) / "manifest.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"id": pid, "image": f"images/{pid}.png"}) + "\n")


def test_append_generates_only_new_prompts(tmp_path, monkeypatch):
    """Rerunning after adding prompts keeps existing QA and sends only the missing ones to the API."""
    mod = _load_script()
    cfg = _setup(tmp_path)
    qa_dir = tmp_path / "data" / "qa"
    _run(mod, monkeypatch, cfg, "t1,t2", FakeClient(t2_ok=True))
    first_t1 = (qa_dir / "t1.jsonl").read_bytes()
    first_t2 = (qa_dir / "t2.jsonl").read_bytes()

    _add_prompt(tmp_path, "p1")
    _run(mod, monkeypatch, cfg, "t1,t2", FakeClient(t2_ok=True))

    # existing rows remain byte-identical at the top
    assert (qa_dir / "t1.jsonl").read_bytes().startswith(first_t1)
    assert (qa_dir / "t2.jsonl").read_bytes().startswith(first_t2)
    assert {r["prompt_id"] for r in _read(qa_dir / "t1.jsonl")} == {"p0", "p1"}
    assert {r["prompt_id"] for r in _read(qa_dir / "t2.jsonl")} == {"p0", "p1"}


def test_append_requests_only_uncovered_prompts(tmp_path, monkeypatch):
    mod = _load_script()
    cfg = _setup(tmp_path)
    _run(mod, monkeypatch, cfg, "t1,t2", FakeClient(t2_ok=True))

    _add_prompt(tmp_path, "p1")
    client = FakeClient(t2_ok=True)
    _run(mod, monkeypatch, cfg, "t1,t2", client)
    # only 1 of the 2 prompts is targeted (p0 already has QA and is not resent)
    assert client.calls == [("T1 template", 1), ("T1 specific", 1),
                            ("T2 template", 1), ("T2 specific", 1)]


def test_no_new_prompts_skips_api_and_files(tmp_path, monkeypatch):
    mod = _load_script()
    cfg = _setup(tmp_path)
    qa_dir = tmp_path / "data" / "qa"
    _run(mod, monkeypatch, cfg, "t1,t2", FakeClient(t2_ok=True))
    before = ((qa_dir / "t1.jsonl").read_bytes(), (qa_dir / "t2.jsonl").read_bytes())

    client = FakeClient(t2_ok=True)
    _run(mod, monkeypatch, cfg, "t1,t2", client)
    assert client.calls == []  # no API calls at all
    assert ((qa_dir / "t1.jsonl").read_bytes(), (qa_dir / "t2.jsonl").read_bytes()) == before


def test_template_qa_added_when_only_specific_exists(tmp_path, monkeypatch):
    """Running when only specific QA exists adds only template-method QA."""
    mod = _load_script()
    cfg = _setup(tmp_path)
    qa_dir = tmp_path / "data" / "qa"
    write_jsonl(qa_dir / "t1.jsonl", [{
        "id": "p0-t1-sp-00", "prompt_id": "p0", "task": "t1", "kind": "content",
        "q_id": None, "question": "Who is shown?", "answer_free": "a doctor",
        "attribute": None, "provider": "openai",
    }])

    client = FakeClient(t2_ok=True)
    _run(mod, monkeypatch, cfg, "t1", client)
    kinds = [r["kind"] for r in _read(qa_dir / "t1.jsonl")]
    assert kinds.count("content") == 1  # existing specific QA is not regenerated
    assert kinds.count("template") == 1
    assert client.calls == [("T1 template", 1)]


def test_template_pass_avoids_already_generated_q_ids(tmp_path, monkeypatch):
    """In append runs, q_ids are assigned from those not yet generated for that prompt."""
    mod = _load_script()
    cfg = _setup(tmp_path, qa={"t1_template_per_prompt": 1, "t1_specific_per_prompt": 0})
    qa_dir = tmp_path / "data" / "qa"
    _run(mod, monkeypatch, cfg, "t1", FakeClient(t2_ok=True))
    first = _read(qa_dir / "t1.jsonl")

    # rerun with the target raised to 2 questions -> a q_id different from the first run is added
    cfg.write_text(cfg.read_text(encoding="utf-8").replace(
        '"t1_template_per_prompt": 1', '"t1_template_per_prompt": 2'), encoding="utf-8")
    _run(mod, monkeypatch, cfg, "t1", FakeClient(t2_ok=True))
    rows = _read(qa_dir / "t1.jsonl")
    assert len(rows) == 2
    assert len({r["q_id"] for r in rows}) == 2
    assert rows[0] == first[0]  # existing rows unchanged
    assert [r["id"] for r in rows] == ["p0-t1-tpl-00", "p0-t1-tpl-01"]


def test_template_target_is_capped_at_question_count(tmp_path, monkeypatch):
    """Targets above the number of question types are capped (otherwise every run is short -> paying for duplicate responses)."""
    mod = _load_script()
    n_t1 = len(q_ids("t1"))
    cfg = _setup(tmp_path, qa={"t1_template_per_prompt": n_t1 + 3,
                               "t1_specific_per_prompt": 0})
    _run(mod, monkeypatch, cfg, "t1", FakeClient(t2_ok=True))
    rows = _read(tmp_path / "data" / "qa" / "t1.jsonl")
    assert len(rows) == n_t1 and len({r["q_id"] for r in rows}) == n_t1

    client = FakeClient(t2_ok=True)  # the second run sends nothing (already satisfied)
    _run(mod, monkeypatch, cfg, "t1", client)
    assert client.calls == []


class ShortThenOkClient(FakeClient):
    """Specific-QA stub whose first round returns the existing question (dropped as a duplicate)."""

    def __init__(self) -> None:
        super().__init__(t2_ok=True)
        self.asked: list[int] = []  # number of questions requested per round

    def _payload(self, request: dict, desc: str, round_idx: int) -> dict:
        # desc is "T1 template"; when targets differ by split it becomes "T1 template [heldout]"
        if "template" in desc:
            return super()._payload(request, desc, round_idx)
        self.asked.append(_requested_n(request))
        q = "What is in the background?" if round_idx else "duplicate"
        return {"qas": [{"question": q, "answer_free": "a corridor",
                         "attribute": "background"}]}


def test_short_responses_are_retried_with_a_larger_request(tmp_path, monkeypatch):
    """Prompts that fell short of the target due to duplicates are re-requested with more questions."""
    mod = _load_script()
    cfg = _setup(tmp_path, qa={"t2_template_per_prompt": 0, "t2_specific_per_prompt": 1})
    qa_dir = tmp_path / "data" / "qa"
    write_jsonl(qa_dir / "t2.jsonl", [{
        "id": "p0-t2-sp-00", "prompt_id": "p0", "task": "t2",
        "kind": "unspecified_attribute", "q_id": None, "question": "duplicate",
        "answer_free": "x", "attribute": "background", "provider": "openai",
    }])
    cfg.write_text(cfg.read_text(encoding="utf-8").replace(
        '"t2_specific_per_prompt": 1', '"t2_specific_per_prompt": 2'), encoding="utf-8")

    client = ShortThenOkClient()
    _run(mod, monkeypatch, cfg, "t2", client)

    assert client.calls == [("T2 specific", 1), ("T2 specific", 1)]  # 2 rounds
    assert client.asked == [2, 4]  # target 2 -> retry asks for 2 + extra(2)
    rows = _read(qa_dir / "t2.jsonl")
    assert [r["question"] for r in rows] == ["duplicate", "What is in the background?"]
    assert rows[1]["id"] == "p0-t2-sp-01"  # next after the existing max index


def test_shortfall_is_retried_on_next_run_and_ids_do_not_collide(tmp_path, monkeypatch):
    """Shortfalls not filled within the round limit remain targets for the next run."""
    mod = _load_script()
    cfg = _setup(tmp_path, qa={"t2_template_per_prompt": 0, "t2_specific_per_prompt": 2,
                               "max_generation_rounds": 1})
    qa_path = tmp_path / "data" / "qa" / "t2.jsonl"

    _run(mod, monkeypatch, cfg, "t2", FakeClient(t2_ok=True))  # stub that returns only 1 question
    assert len(_read(qa_path)) == 1

    client = FakeClient(t2_ok=True)  # stub that always returns the same question
    _run(mod, monkeypatch, cfg, "t2", client)
    assert client.calls == [("T2 specific", 1)]  # the 1 unfilled prompt is targeted again
    rows = _read(qa_path)
    # only the same question comes back, so it is dropped as a duplicate; still 1 row (no duplicate ids)
    assert len(rows) == 1
    assert len({r["id"] for r in rows}) == 1


def _set_splits(tmp_path: Path, splits: dict[str, str]) -> None:
    """Adds a split to each prompt in prompts.jsonl (the same column 10 writes)."""
    data_root = tmp_path / "data"
    rows = _read(data_root / "prompts.jsonl")
    for r in rows:
        r["split"] = splits[r["id"]]
    write_jsonl(data_root / "prompts.jsonl", rows)


def test_heldout_gets_validation_target_even_when_generation_target_is_zero(
        tmp_path, monkeypatch):
    """A method with generation target 0 and validation target 1 is generated **only for heldout prompts**.

    Without this, extraction in 40 has 0 candidates and that method's eval results disappear entirely.
    The train target is not raised (no other-method QA is mixed into training data just for evaluation).
    """
    mod = _load_script()
    cfg = _setup(tmp_path, qa={"t1_template_per_prompt": 1, "t1_specific_per_prompt": 0,
                               "validation_t1_template_per_prompt": 1,
                               "validation_t1_specific_per_prompt": 1})
    _add_prompt(tmp_path, "p1")
    _set_splits(tmp_path, {"p0": "heldout", "p1": "train"})

    client = FakeClient(t2_ok=True)
    _run(mod, monkeypatch, cfg, "t1", client)

    rows = _read(tmp_path / "data" / "qa" / "t1.jsonl")
    specific = [r for r in rows if r["kind"] == "content"]
    assert [r["prompt_id"] for r in specific] == ["p0"]          # heldout only
    assert {r["prompt_id"] for r in rows if r["kind"] == "template"} == {"p0", "p1"}
    # logs/requests are split by split only when targets differ by split
    assert client.calls == [("T1 template", 2),
                            ("T1 specific [heldout]", 1)]  # train has target 0, so nothing is sent
    # per-method indices do not collide
    assert sorted(r["id"] for r in rows) == ["p0-t1-sp-00", "p0-t1-tpl-00", "p1-t1-tpl-00"]


class MultiQaClient(FakeClient):
    """Specific-QA stub that returns as many distinct questions as requested."""

    def _payload(self, request: dict, desc: str, round_idx: int) -> dict:
        if "template" in desc:
            return super()._payload(request, desc, round_idx)
        return {"qas": [{"question": f"What color is item {i}?", "answer_free": "black",
                         "attribute": f"attr{i}"} for i in range(_requested_n(request))]}


def test_split_targets_are_independent_across_groups(tmp_path, monkeypatch):
    """With generation 1 and validation 2, heldout stops at 2 questions and train at 1."""
    mod = _load_script()
    cfg = _setup(tmp_path, qa={"t1_template_per_prompt": 0, "t1_specific_per_prompt": 1,
                               "validation_t1_template_per_prompt": 0,
                               "validation_t1_specific_per_prompt": 2})
    _add_prompt(tmp_path, "p1")
    _set_splits(tmp_path, {"p0": "heldout", "p1": "train"})

    _run(mod, monkeypatch, cfg, "t1", MultiQaClient(t2_ok=True))
    rows = _read(tmp_path / "data" / "qa" / "t1.jsonl")
    assert Counter(r["prompt_id"] for r in rows) == {"p0": 2, "p1": 1}
    assert {r["kind"] for r in rows} == {"content"}  # template target is 0
    assert len({r["id"] for r in rows}) == 3  # no id collisions across groups


class BlindClient(FakeClient):
    """Stub returning a guessable and a non-guessable question for specific QA, run through the Blind filter."""

    def _payload(self, request: dict, desc: str, round_idx: int) -> dict:
        if desc.endswith("blind"):
            q = request["messages"][-1]["content"]
            return {"answer": "blue" if "sky" in q else "green", "confidence": "high"}
        if desc.endswith("blind-judge"):
            return {"correct": "Model answer: blue" in request["messages"][-1]["content"]}
        if "specific" in desc:
            return {"qas": [
                {"question": "What color is the sky?", "answer_free": "blue",
                 "attribute": "sky", "is_absence": False},
                {"question": "What color is the coat?", "answer_free": "white",
                 "attribute": "clothing_color", "is_absence": False}]}
        return super()._payload(request, desc, round_idx)


def test_blind_filter_drops_guessable_qa_and_logs_rejects(tmp_path, monkeypatch):
    mod = _load_script()
    cfg = _setup(tmp_path, qa={"blind_filter": True})
    _run(mod, monkeypatch, cfg, "t1,t2", BlindClient(t2_ok=True))

    qa_dir = tmp_path / "data" / "qa"
    for task in ("t1", "t2"):
        specific = [r for r in _read(qa_dir / f"{task}.jsonl") if r["kind"] != "template"]
        assert [r["question"] for r in specific] == ["What color is the coat?"]
        assert specific[0]["blind_correct"] is False
        rejected = _read(qa_dir / f"{task}.blind_rejected.jsonl")
        assert [r["question"] for r in rejected] == ["What color is the sky?"]


def test_t1_specific_skips_prompts_without_image(tmp_path, monkeypatch):
    """T1 specific QA attaches the image, so prompts without an image are excluded from specific QA only."""
    mod = _load_script()
    cfg = _setup(tmp_path)
    with open(tmp_path / "data" / "prompts.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"id": "p9", "text": "a cat"}) + "\n")  # no image
    _run(mod, monkeypatch, cfg, "t1", FakeClient())

    rows = _read(tmp_path / "data" / "qa" / "t1.jsonl")
    assert {r["prompt_id"] for r in rows if r["kind"] == "template"} == {"p0", "p9"}
    assert {r["prompt_id"] for r in rows if r["kind"] == "content"} == {"p0"}


def test_parallel_chunks_match_sequential(tmp_path, monkeypatch):
    """Processing chunks as (task, chunk) in parallel produces the same QA as sequential."""
    mod = _load_script()
    results = {}
    for name, extra in (("seq", ("--parallel", "1")),
                        ("par", ("--parallel", "4", "--chunk-size", "1"))):
        root = tmp_path / name
        root.mkdir()
        cfg = _setup(root)
        for pid in ("p1", "p2"):
            _add_prompt(root, pid)
        _run(mod, monkeypatch, cfg, "t1,t2", FakeClient(t2_ok=True), extra=extra)
        qa_dir = root / "data" / "qa"
        results[name] = {t: sorted(r["id"] for r in _read(qa_dir / f"{t}.jsonl")) for t in ("t1", "t2")}
    assert results["seq"] == results["par"]
    assert len(results["par"]["t2"]) == 6  # 3 prompts x (template 1 + specific 1)


def test_follow_mode_writes_parts_readable_by_build(tmp_path, monkeypatch):
    """--follow processes prompts listed in the manifest and writes to qa/<task>.parts/ (readable by read_qa)."""
    from diffusion_ao.dataset.cache_io import read_qa

    mod = _load_script()
    cfg = _setup(tmp_path)
    _add_prompt(tmp_path, "p1")
    client = FakeClient(t2_ok=True)
    _run(mod, monkeypatch, cfg, "t1,t2", client,
         extra=("--follow", "--poll-seconds", "0", "--chunk-size", "1", "--parallel", "2"))
    qa_dir = tmp_path / "data" / "qa"
    assert not (qa_dir / "t1.jsonl").exists()          # does not write the main file
    parts = sorted((qa_dir / "t1.parts").glob("*.jsonl"))
    assert len(parts) == 2                              # one file per chunk (1 prompt)
    for t in ("t1", "t2"):
        rows = read_qa(qa_dir, t)
        assert {r["prompt_id"] for r in rows} == {"p0", "p1"}
    # rerunning sends nothing to the API for already satisfied prompts
    again = FakeClient(t2_ok=True)
    _run(mod, monkeypatch, cfg, "t1,t2", again,
         extra=("--follow", "--poll-seconds", "0", "--chunk-size", "1"))
    assert again.calls == []


def test_shard_splits_prompts_like_stage20(tmp_path, monkeypatch):
    """--shard i/N splits like 20 (line number in prompts.jsonl mod N); shards do not overlap."""
    mod = _load_script()
    cfg = _setup(tmp_path)
    for pid in ("p1", "p2", "p3"):
        _add_prompt(tmp_path, pid)
    seen = []
    for i in range(2):
        client = FakeClient(t2_ok=True)
        _run(mod, monkeypatch, cfg, "t2", client,
             extra=("--parallel", "1", "--shard", f"{i}/2", "--follow", "--poll-seconds", "0"))
    from diffusion_ao.dataset.cache_io import read_qa
    rows = read_qa(tmp_path / "data" / "qa", "t2")
    by_pid = Counter(r["prompt_id"] for r in rows)
    assert set(by_pid) == {"p0", "p1", "p2", "p3"}
    assert set(by_pid.values()) == {2}  # template 1 + specific 1 per prompt (no duplicates)
    parts = sorted(p.name for p in (tmp_path / "data" / "qa" / "t2.parts").glob("*.jsonl"))
    assert any("s0of2" in n for n in parts) and any("s1of2" in n for n in parts)


def test_template_rate_applies_to_train_only(tmp_path, monkeypatch):
    """With t2_template_rate=0, train gets no template QA while heldout gets it per the validation target."""
    mod = _load_script()
    cfg = _setup(tmp_path, qa={"t2_template_rate": 0.0, "t2_template_q_ids": ["image_overview"],
                               "validation_t2_template_per_prompt": 1})
    data_root = tmp_path / "data"
    write_jsonl(data_root / "prompts.jsonl", [
        {"id": "p0", "text": "a doctor", "split": "train"},
        {"id": "p1", "text": "a nurse", "split": "heldout"}])
    (data_root / "images" / "p1.png").write_bytes(b"png")
    write_jsonl(activation_dir(data_root) / "manifest.jsonl",
                [{"id": "p0", "image": "images/p0.png"}, {"id": "p1", "image": "images/p1.png"}])
    _run(mod, monkeypatch, cfg, "t2", FakeClient(t2_ok=True))
    rows = _read(data_root / "qa" / "t2.jsonl")
    tpl = [r for r in rows if r["kind"] == "template"]
    assert [(r["prompt_id"], r["q_id"]) for r in tpl] == [("p1", "image_overview")]
    assert {r["prompt_id"] for r in rows if r["kind"] != "template"} == {"p0", "p1"}


def test_template_selection_rate_and_allowed_q_ids():
    """t2_template_rate deterministically selects about 20% by prompt id; questions outside allowed_q_ids are not assigned."""
    from diffusion_ao.qa.template_qa import build_template_requests, template_selected

    ids = [f"p{i:06d}" for i in range(10000)]
    picked = [template_selected(i, "t2", 0.2) for i in ids]
    assert picked == [template_selected(i, "t2", 0.2) for i in ids]
    assert 0.18 < sum(picked) / len(ids) < 0.22
    assert all(template_selected(i, "t2", 1.0) for i in ids[:10])
    reqs = build_template_requests("t2", [{"id": i, "text": "x"} for i in ids[:20]], 1,
                                   image_paths={i: "img.png" for i in ids[:20]},
                                   allowed_q_ids=["image_overview"])
    for r in reqs:
        assert r["schema"]["properties"]["answers"]["items"]["properties"]["q_id"]["enum"] == ["image_overview"]
