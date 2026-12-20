"""Behavior tests for template QA v2 (extract -> synthesize -> verify -> append); API calls are stubbed.

The core of v2 is to programmatically synthesize, together with the answer, only closed-form questions with a unique answer.
Checks (1) validation of paraphrase assets, (2) that agreement merging and span matching drop ambiguous facts,
(3) synthesis preconditions (e.g. no attribute questions about absent objects), (4) yes/no balance in the balancer,
(5) append-only behavior with no double billing when integrated into 30.
"""
from __future__ import annotations

import importlib.util
import json
from collections import Counter
from pathlib import Path

import pytest

from diffusion_ao.api.clients import ChatResponse
from diffusion_ao.dataset.cache_io import activation_dir, write_jsonl
from diffusion_ao.qa import templates
from diffusion_ao.qa.extract_v2 import (
    T2_SEMANTIC_SCHEMA,
    merge_scene_facts,
    merge_semantic_facts,
    parse_prompt_facts,
    parse_scene_facts,
    parse_semantic_facts,
    parse_verify_response,
)
from diffusion_ao.qa.synth_v2 import (
    BalanceStats,
    VocabPool,
    t1_candidates,
    t2_candidates,
)
from diffusion_ao.qa.templates_v2 import (
    COLOR_VOCAB,
    SPECS,
    load_templates_v2,
    resolve_question_v2,
)

REPO = Path(__file__).resolve().parents[1]


def _resp(payload: dict) -> ChatResponse:
    return ChatResponse(text=json.dumps(payload), parsed=payload)


def _obj(name: str, plural: str | None = None, category: str = "animal", **kw) -> dict:
    o = {"name": name, "plural": plural or name + "s", "category": category,
         "count": None, "h_position": None, "v_position": None,
         "color": None, "hair_color": None}
    o.update(kw)
    return o


# ---------------------------------------------------------------- paraphrase assets / resolution


def test_v2_templates_json_is_valid():
    tpl = load_templates_v2()
    assert set(tpl["t1"]) == set(SPECS["t1"]) and set(tpl["t2"]) == set(SPECS["t2"])


def test_v2_template_validation_rejects_broken_assets(tmp_path):
    import copy
    with open(REPO / "src/diffusion_ao/qa/question_templates_v2.json",
              encoding="utf-8") as f:
        good = json.load(f)

    def check_raises(mutate, match):
        load_templates_v2.cache_clear()
        raw = copy.deepcopy(good)
        mutate(raw)
        p = tmp_path / "broken.json"
        p.write_text(json.dumps(raw), encoding="utf-8")
        with pytest.raises(ValueError, match=match):
            load_templates_v2(p)

    check_raises(lambda r: r["t2"]["object_presence"]["paraphrases"].pop(), "required")
    check_raises(lambda r: r["t2"]["object_presence"]["paraphrases"].__setitem__(
        0, "Is there a dog visible? Answer yes or no."), "paraphrase slots differ")
    check_raises(lambda r: r["t2"]["object_presence"]["paraphrases"].__setitem__(
        0, "Is there {a_object} visible in the image?"), "lacks required string")
    check_raises(lambda r: r["t1"].__delitem__("prompt_mentions"), "q_ids differ")
    load_templates_v2.cache_clear()


def test_question_for_record_routes_v1_v2_and_unknown():
    slots = {"object": "dog", "a_object": "a dog", "plural": "dogs", "category": "animal"}
    v2 = {"task": "t2", "q_id": "object_presence", "slots": slots,
          "id": "p0-t2-tpl-00", "question": "canonical text"}
    q = templates.question_for_record(v2)
    assert "a dog" in q and "yes" in q
    # deterministic for the same qa_id
    assert q == templates.question_for_record(dict(v2))
    # v1 q_ids are resolved with the v1 assets (slots are ignored)
    v1 = {"task": "t2", "q_id": "indoor_outdoor", "slots": {}, "id": "x", "question": "q"}
    assert "indoor" in templates.question_for_record(v1)
    # unknown q_ids fall back to the row's question
    unknown = {"task": "t2", "q_id": "no_such_q", "question": "stored", "id": "y"}
    assert templates.question_for_record(unknown) == "stored"


def test_resolve_question_v2_canonical_without_qa_id():
    q = resolve_question_v2("t2", "relation_verify",
                            {"subject": "cup", "relation": "on top of", "object": "table"})
    assert q == "Is the cup on top of the table in the image? Answer yes or no."


# ------------------------------------------------------------------ extraction / agreement / matching


def test_parse_scene_facts_drops_invalid_values():
    payload = {"objects": [
        _obj("dog", count=3, h_position="middle", color="crimson"),  # invalid enums become null
        _obj("cat", count=99),           # uncountable counts become null
        {"name": "", "plural": "", "category": "animal", "count": 1, "h_position": None,
         "v_position": None, "color": None, "hair_color": None},  # nameless objects are dropped
        _obj("thing", category="stuff"),  # invalid categories are dropped
    ], "setting": "outside", "style": "photograph", "time_of_day": "day", "sky": "x"}
    f = parse_scene_facts(_resp(payload))
    assert [o["name"] for o in f["objects"]] == ["dog", "cat"]
    assert f["objects"][0]["h_position"] is None and f["objects"][0]["color"] is None
    assert f["objects"][0]["count"] == 3 and f["objects"][1]["count"] is None
    assert f["setting"] is None and f["style"] == "photograph" and f["sky"] is None


def test_merge_scene_facts_keeps_only_agreement():
    f1 = parse_scene_facts(_resp({"objects": [
        _obj("dog", count=2, color="brown"), _obj("car", category="vehicle", count=1)],
        "setting": "outdoors", "style": "photograph", "time_of_day": "day", "sky": None}))
    f2 = parse_scene_facts(_resp({"objects": [
        _obj("dog", count=3, color="brown"), _obj("tree", category="plant")],
        "setting": "outdoors", "style": "painting", "time_of_day": "day", "sky": "clear"}))
    m = merge_scene_facts(f1, f2)
    # only dog is agreed on; count disagrees -> null, color agrees -> kept
    assert [o["name"] for o in m.objects] == ["dog"]
    assert m.objects[0]["count"] is None and m.objects[0]["color"] == "brown"
    # objects seen in only one pass still enter the negative-exclusion set
    assert {"car", "cars", "tree", "trees"} <= m.union_names
    assert set(m.union_by_category) == {"animal", "vehicle", "plant"}
    # global attributes only on agreement
    assert m.setting == "outdoors" and m.time_of_day == "day"
    assert m.style is None and m.sky is None
    assert merge_scene_facts(f1, None) is None


def test_parse_prompt_facts_requires_spans_in_text():
    rec = {"id": "p0", "text": "three red apples on a wooden table"}
    payload = {"objects": [
        {"name": "apple", "plural": "apples", "span": "apples", "category": "food",
         "count": 3, "count_span": "three", "color": "red", "color_span": "red"},
        {"name": "table", "plural": "tables", "span": "table", "category": "furniture",
         "count": 2, "count_span": "two",          # not in the text -> count dropped
         "color": "brown", "color_span": "brown"},  # "wooden" invented as brown -> dropped
        {"name": "vase", "plural": "vases", "span": "vase", "category": "other",
         "count": None, "count_span": None, "color": None, "color_span": None},  # invented span
    ], "main_subject_category": "food"}
    f = parse_prompt_facts(rec, _resp(payload))
    assert [o["name"] for o in f.objects] == ["apple", "table"]
    assert f.objects[0]["count"] == 3 and f.objects[0]["color"] == "red"
    assert f.objects[1]["count"] is None and f.objects[1]["color"] is None
    assert f.main_subject_category == "food"


def test_parse_verify_response_defaults_to_visible():
    ok = parse_verify_response(_resp({"answers": [
        {"index": 1, "visible": False}, {"index": 2, "visible": True}]}), 3)
    assert ok == [True, False, False]  # missing index 3 counts as "absence not confirmed"
    assert parse_verify_response(None, 2) == [False, False]


# ------------------------------------------------------------------------ synthesis conditions


def _merged(objects, **globals_):
    f = {"objects": objects, "setting": None, "style": None,
         "time_of_day": None, "sky": None}
    f.update(globals_)
    return merge_scene_facts(f, json.loads(json.dumps(f)))


def test_t2_candidates_respect_preconditions():
    m = _merged([
        _obj("dog", count=2, color="brown"),                      # count!=1
        _obj("car", category="vehicle", count=1, h_position="left", v_position="bottom",
             color="red"),
        _obj("bench", category="furniture", count=1, h_position="left"),  # same column
    ])
    cands = t2_candidates("p0", m, VocabPool(), BalanceStats())
    by_q = {}
    for c in cands:
        by_q.setdefault(c.q_id, []).append(c)
    # attribute questions only for present (agreed) objects (P4)
    assert {dict(c.slots)["object"] for c in by_q["object_color"]} == {"car"}  # dog has count!=1
    # q_ids whose answers are dominated by a prior (count "1", position "center", "daytime") are not generated
    assert not {"object_count", "object_position", "time_of_day"} & set(by_q)
    # no relative-position question for pairs in the same position bucket (car/bench: both left)
    rel_pairs = {frozenset((dict(c.slots)["object_a"], dict(c.slots)["object_b"]))
                 for c in by_q.get("relative_position_h", [])}
    assert frozenset(("car", "bench")) not in rel_pairs
    # pairs with the same count (car=1, bench=1) do not produce count_comparison
    cmp_pairs = {frozenset((dict(c.slots)["object_a"], dict(c.slots)["object_b"]))
                 for c in by_q.get("count_comparison", [])}
    assert frozenset(("car", "bench")) not in cmp_pairs
    assert all(frozenset(("dog", o)) in cmp_pairs for o in ("car", "bench"))
    # all negatives are verified and do not overlap present objects / categories
    negs = [c for c in by_q["object_presence"] if c.answer == "no"]
    assert negs and all(c.verify_label for c in negs)
    assert all(dict(c.slots)["object"] not in {"dog", "car", "bench"} for c in negs)
    neg_cats = [c for c in by_q["category_presence"] if c.answer == "no"]
    assert neg_cats and all(c.verify_label for c in neg_cats)
    assert {dict(c.slots)["category"] for c in neg_cats}.isdisjoint(
        {"animal", "vehicle", "furniture"})


def test_animal_species_requires_single_animal():
    vocab, stats = VocabPool(), BalanceStats()
    one = _merged([_obj("dog", count=1)])
    cands = [c for c in t2_candidates("p0", one, vocab, stats)
             if c.q_id == "animal_species"]
    assert len(cands) == 1 and cands[0].answer == "dog"
    opts = dict(cands[0].slots)["options"]
    assert "a dog" in opts and opts.count(",") >= 2  # answer + distractors
    two = _merged([_obj("dog", count=1), _obj("cat", count=1)])
    assert not [c for c in t2_candidates("p0", two, vocab, stats)
                if c.q_id == "animal_species"]


def test_semantic_merge_and_candidates():
    """Agreement merging of semantic extraction (actions, relations, location) and candidate preconditions."""
    f1 = parse_semantic_facts(_resp({
        "actions": [{"subject": "person", "action": "riding"},
                    {"subject": "person", "action": "sitting"}],
        "relations": [{"subject": "person", "relation": "riding", "object": "horse"}],
        "scene": "beach"}))
    f2 = parse_semantic_facts(_resp({
        "actions": [{"subject": "person", "action": "riding"},
                    {"subject": "person", "action": "invalid_verb"}],  # out-of-vocabulary is dropped
        "relations": [{"subject": "person", "relation": "riding", "object": "horse"},
                      {"subject": "dog", "relation": "next to", "object": "horse"}],
        "scene": "meadow"}))
    sem = merge_semantic_facts(f1, f2)
    # only facts agreed by both passes form the positive pool; scene disagrees -> None, the union is kept
    assert sem.actions == [("person", "riding")]
    assert sem.relations == [("person", "riding", "horse")]
    assert sem.scene is None and sem.union_scenes == {"beach", "meadow"}
    assert merge_semantic_facts(f1, None) is None

    m = _merged([_obj("person", "people", "person", count=1)])
    cands = t2_candidates("p0", m, VocabPool(), BalanceStats(), semantics=sem)
    acts = [c for c in cands if c.q_id == "action"]
    assert len(acts) == 1 and acts[0].answer == "riding"
    opts = dict(acts[0].slots)["options"]
    # actions seen in only one pass (sitting) are also banned as distractors; distractors need verification
    assert "riding" in opts and "sitting" not in opts
    assert len(acts[0].verify_labels) == 3

    rels = [c for c in cands if c.q_id == "relation_verify"]
    yes = [c for c in rels if c.answer == "yes"]
    no = [c for c in rels if c.answer == "no"]
    assert len(yes) == 1 and dict(yes[0].slots)["relation"] == "riding"
    assert yes[0].verify_labels == ()  # positives are agreed on, so no verification
    # relations not used as negatives: the true one, its implication (riding -> on top of), and ambiguous next to
    assert no and all(dict(c.slots)["relation"] not in {"riding", "on top of", "next to"}
                      for c in no)
    assert all(c.verify_labels for c in no)
    assert all(c.group == yes[0].group for c in no)  # one question per pair (group exclusive)
    # scene not agreed -> no scene_type candidate
    assert not [c for c in cands if c.q_id == "scene_type"]


def test_scene_type_distractors_come_from_other_groups():
    f = {"actions": [], "relations": [], "scene": "kitchen"}
    sem = merge_semantic_facts(f, dict(f))
    m = _merged([_obj("pot", category="other", count=1)])
    cands = [c for c in t2_candidates("p0", m, VocabPool(), BalanceStats(), semantics=sem)
             if c.q_id == "scene_type"]
    assert len(cands) == 1 and cands[0].answer == "kitchen"
    opts = dict(cands[0].slots)["options"]
    assert "kitchen" in opts and cands[0].verify_labels == ()
    # distractors only come from other, mutually exclusive groups (not indoor)
    for indoor in ("bedroom", "bathroom", "office", "restaurant", "vehicle interior"):
        assert indoor not in opts


def test_t1_negatives_exclude_synonyms_by_category_and_text():
    facts = parse_prompt_facts(
        {"id": "p0", "text": "three puppies next to a red bicycle"},
        _resp({"objects": [
            {"name": "puppy", "plural": "puppies", "span": "puppies", "category": "animal",
             "count": 3, "count_span": "three", "color": None, "color_span": None},
            {"name": "bicycle", "plural": "bicycles", "span": "bicycle",
             "category": "vehicle", "count": 1, "count_span": "a",
             "color": "red", "color_span": "red"}],
            "main_subject_category": "animal"}))
    cands = t1_candidates("p0", "three puppies next to a red bicycle", facts,
                          VocabPool(), BalanceStats())
    negs = {dict(c.slots)["object"] for c in cands
            if c.q_id == "prompt_mentions" and c.answer == "no"}
    # same-category objects (animal: dog/cat, vehicle: car) are not negatives, to avoid synonym misjudgments
    assert negs and all(dict(c.slots)["category"] not in {"animal", "vehicle"}
                        for c in cands if c.q_id == "prompt_mentions" and c.answer == "no")
    # T1 negatives need no verification (the text is fully observable)
    assert all(c.verify_label is None for c in cands)
    # closed form with answers; count==1 (from "a") is guessable and is not a candidate
    assert {c.answer for c in cands if c.q_id == "prompt_color"} == {"red"}
    assert {c.answer for c in cands if c.q_id == "prompt_count"} == {"3"}
    assert {c.answer for c in cands if c.q_id == "subject_category"} == {"animal"}


# ------------------------------------------------------------------------ balancer


def test_balancer_keeps_yes_no_parity_per_object():
    stats = BalanceStats()
    vocab = VocabPool()
    answers = Counter()
    # every prompt is an image "with a cat": negatives (no) are mixed in rather than only yes
    for i in range(40):
        m = _merged([_obj("cat", count=1)])
        picked = stats.pick(f"p{i:03d}", t2_candidates(f"p{i:03d}", m, vocab, stats), 1)
        assert len(picked) == 1
        c = picked[0]
        answers[(c.q_id, dict(c.slots).get("object", ""), c.answer)] += 1
    yes = answers[("object_presence", "cat", "yes")]
    no = sum(v for (q, o, a), v in answers.items()
             if q == "object_presence" and a == "no")
    assert yes > 0 and no > 0  # not biased to positives only


def test_balancer_respects_caps_groups_and_existing_pairs():
    stats = BalanceStats()
    m = _merged([
        _obj("dog", count=2),
        _obj("cat", count=1, h_position="left"),
        _obj("bird", count=3, h_position="right", v_position="top"),
    ])
    cands = t2_candidates("p0", m, VocabPool(), stats)
    picked = stats.pick("p0", cands, 50)
    qids = Counter(c.q_id for c in picked)
    assert max(qids.values()) <= 2  # at most 2 questions per q_id per prompt
    # reversed pairs (same group) are not picked together
    for q in ("relative_position_h", "count_comparison"):
        pairs = [frozenset((dict(c.slots).get("object_a", dict(c.slots).get("objects_a")),
                            dict(c.slots).get("object_b", dict(c.slots).get("objects_b"))))
                 for c in picked if c.q_id == q]
        assert len(pairs) == len(set(pairs))
    # (q_id, slots) identical to an existing row are not picked
    stats2 = BalanceStats()
    first = stats2.pick("p0", cands, 3)
    again = stats2.pick("p0", cands, 3,
                        existing_pairs={c.pair_key() for c in first})
    assert {c.pair_key() for c in again}.isdisjoint({c.pair_key() for c in first})


# -------------------------------------------------------------------- integration into 30 (stubbed)

SCENE = {"objects": [
    {"name": "doctor", "plural": "doctors", "category": "person", "count": 1,
     "h_position": "center", "v_position": "middle", "color": None, "hair_color": "brown"},
    {"name": "desk", "plural": "desks", "category": "furniture", "count": 1,
     "h_position": "left", "v_position": "bottom", "color": "brown", "hair_color": None},
], "setting": "indoors", "style": "photograph", "time_of_day": None, "sky": None}

TUPLES = {"objects": [
    {"name": "doctor", "plural": "doctors", "span": "doctor", "category": "person",
     "count": 1, "count_span": "a", "color": None, "color_span": None}],
    "main_subject_category": "person"}

SEMANTICS = {"actions": [{"subject": "doctor", "action": "sitting"}],
             "relations": [{"subject": "doctor", "relation": "holding",
                            "object": "clipboard"}],
             "scene": "office"}


class FakeV2Client:
    """Stub returning deterministic responses to v2 extraction and verification requests."""

    def __init__(self, verify_visible: bool = False) -> None:
        self.verify_visible = verify_visible  # True = all negatives judged "visible" and discarded
        self.calls: list[tuple[str, int]] = []

    def generate_many(self, requests, max_concurrency=8, desc="api"):
        self.calls.append((desc, len(requests)))
        out = []
        for req in requests:
            if "verify" in desc:
                n = req["messages"][-1]["content"].count("\n")
                out.append(_resp({"answers": [
                    {"index": i + 1, "visible": self.verify_visible} for i in range(n)]}))
            elif req.get("schema") is T2_SEMANTIC_SCHEMA:
                out.append(_resp(SEMANTICS))
            elif desc.startswith("T2"):
                out.append(_resp(SCENE))
            else:
                out.append(_resp(TUPLES))
        return out

    def usage_summary(self):
        return {"input_tokens": 1, "output_tokens": 1}


def _load_script():
    spec = importlib.util.spec_from_file_location(
        "qa30", REPO / "scripts" / "30_generate_qa.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _setup_v2(tmp_path) -> Path:
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(json.dumps({
        "run_name": "t", "paths": {"root": str(tmp_path)},
        "api": {"provider": "openai"},
        "qa": {"template_version": 2,
               "t1_template_per_prompt": 2, "t1_specific_per_prompt": 0,
               "t2_template_per_prompt": 3, "t2_specific_per_prompt": 0},
    }), encoding="utf-8")
    data_root = tmp_path / "data"
    (data_root / "images").mkdir(parents=True)
    (data_root / "images" / "p0.png").write_bytes(b"png")
    write_jsonl(data_root / "prompts.jsonl", [{"id": "p0", "text": "a doctor"}])
    write_jsonl(activation_dir(data_root) / "manifest.jsonl",
                [{"id": "p0", "image": "images/p0.png"}])
    return cfg


def _run(mod, monkeypatch, cfg, tasks: str, client):
    monkeypatch.setattr(mod, "create_client", lambda *a, **kw: client)
    monkeypatch.setattr("sys.argv", ["30_generate_qa.py", "--config", str(cfg),
                                     "--tasks", tasks])
    mod.main()


def _read(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines()]


def test_v2_pipeline_writes_normalized_closed_form_rows(tmp_path, monkeypatch):
    mod = _load_script()
    cfg = _setup_v2(tmp_path)
    _run(mod, monkeypatch, cfg, "t1,t2", FakeV2Client())

    qa_dir = tmp_path / "data" / "qa"
    t1, t2 = _read(qa_dir / "t1.jsonl"), _read(qa_dir / "t2.jsonl")
    assert len(t1) == 2 and len(t2) == 3
    for r in t1 + t2:
        assert r["kind"] == "template" and r["q_id"] and isinstance(r["slots"], dict)
        assert r["question"] and r["provider"] == "openai"
        # only closed, normalized answers are produced
        assert r["answer_free"] in (
            {"yes", "no", "indoors", "outdoors", "photograph",
             "left", "right", "above", "below", "person", "animal",
             "something abstract", "doctor", "desk", "sitting", "office"}
            | set(COLOR_VOCAB) | {str(i) for i in range(1, 7)}
            | {"black", "brown", "blond", "red", "gray", "white"})
    assert [r["id"] for r in t1] == ["p0-t1-tpl-00", "p0-t1-tpl-01"]
    assert [r["id"] for r in t2] == [f"p0-t2-tpl-{i:02d}" for i in range(3)]
        # question resolution at training time (paraphrase + slot filling) works
    for r in t1 + t2:
        assert templates.question_for_record(r)


def test_v2_rerun_is_fully_cached_and_appends_nothing(tmp_path, monkeypatch):
    mod = _load_script()
    cfg = _setup_v2(tmp_path)
    _run(mod, monkeypatch, cfg, "t1,t2", FakeV2Client())
    qa_dir = tmp_path / "data" / "qa"
    before = ((qa_dir / "t1.jsonl").read_bytes(), (qa_dir / "t2.jsonl").read_bytes())

    client = FakeV2Client()
    _run(mod, monkeypatch, cfg, "t1,t2", client)
    assert client.calls == []  # already satisfied: no API calls at all
    assert ((qa_dir / "t1.jsonl").read_bytes(), (qa_dir / "t2.jsonl").read_bytes()) == before


def test_v2_negatives_dropped_when_verification_sees_them(tmp_path, monkeypatch):
    """Candidates judged "visible" by negative verification do not become rows."""
    mod = _load_script()
    cfg = _setup_v2(tmp_path)
    _run(mod, monkeypatch, cfg, "t2", FakeV2Client(verify_visible=True))
    rows = _read(tmp_path / "data" / "qa" / "t2.jsonl")
    assert all(r["answer_free"] != "no" for r in rows)  # all negatives were dropped


def test_v2_extraction_total_failure_exits_nonzero(tmp_path, monkeypatch):
    class DeadClient(FakeV2Client):
        def generate_many(self, requests, max_concurrency=8, desc="api"):
            self.calls.append((desc, len(requests)))
            return [None] * len(requests)

    mod = _load_script()
    cfg = _setup_v2(tmp_path)
    qa_dir = tmp_path / "data" / "qa"
    qa_dir.mkdir(parents=True)
    (qa_dir / "t2.jsonl").write_text('{"id": "keep-me"}\n', encoding="utf-8")
    with pytest.raises(SystemExit) as e:
        _run(mod, monkeypatch, cfg, "t2", DeadClient())
    assert e.value.code == 1
    assert "keep-me" in (qa_dir / "t2.jsonl").read_text(encoding="utf-8")


def test_template_version_is_validated():
    from diffusion_ao.config import QaConfig
    with pytest.raises(ValueError, match="template_version"):
        QaConfig(template_version=4)
    assert QaConfig(template_version=2).template_version == 2
    assert QaConfig(template_version=3).template_version == 3
