"""Prompt pairs differing only in one attribute (96 / 97 / 98): assembly, checks, planning, batching, AtP-IG, pixel statistics, aggregation, config."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from diffusion_ao.block_roles.ao import AoReader
from diffusion_ao.block_roles.components import _head_dots, attention_parts, block_forward
from diffusion_ao.block_roles.selection import PromptItem
from diffusion_ao.block_roles.trace import Inputs, probed_forward, record_trace
from diffusion_ao.config import Config, MinimalPairsConfig, load_config
from diffusion_ao.minimal_pairs import build as B
from diffusion_ao.minimal_pairs.attributes import ATTRIBUTES, all_questions, attribute, question_text, select
from diffusion_ao.minimal_pairs.attribution import PairJob, PairSettings, PairTask, same_answer
from diffusion_ao.steering.forward import embed_inputs
from diffusion_ao.steering.objective import AoScorer
from test_steering import fake_backend, tiny_oracle, tiny_transformer


@pytest.fixture(autouse=True)
def _clean_path_env(monkeypatch):
    from diffusion_ao.paths import PATH_ENV

    for var in PATH_ENV.values():
        monkeypatch.delenv(var, raising=False)


# ---- attribute table -------------------------------------------------------------------------


def test_attribute_table_shape_and_questions():
    assert len(ATTRIBUTES) == 29
    assert sum(a.tier == "A" for a in ATTRIBUTES) == 14 and sum(a.tier == "B" for a in ATTRIBUTES) == 15
    qs = all_questions()
    assert len(qs) == 28 and len({q for q, _ in qs}) == 28          # hue and color_scheme share dominant_colors
    assert question_text(attribute("hue")) == question_text(attribute("color_scheme"))
    for a in ATTRIBUTES:
        assert question_text(a).endswith("?")
        if a.id != "main_subject":
            assert len(a.values) >= 2
        for name, _rank in a.order:
            assert a.has_value(name)
    assert [a.id for a in select(["symmetry", "hue"])] == ["hue", "symmetry"]


def test_value_keywords_match_word_starts():
    red = attribute("hue").value("red")
    assert red.matches("in shades of red") and red.matches("reddish tones")
    assert not red.matches("predominantly yellow")
    sym = attribute("symmetry")
    assert sym.value("symmetrical composition").matches("a symmetrical composition")
    assert not sym.value("symmetrical composition").matches("an asymmetrical composition")
    assert not attribute("shot_scale").value("close-up").matches("an extreme close-up")
    assert not attribute("saturation").value("vivid, saturated colors").matches("in desaturated colors")


# ---- 96: assembly, checks, planning ----------------------------------------------------------------


class WordCounter:
    """Stand-in for CLIP / T5 (word count + 2)."""

    def clip(self, text: str) -> int:
        return len(text.split()) + 2

    def t5(self, text: str) -> int:
        return len(text.split()) + 1


def _cand(**kw):
    base = dict(attribute="render_style", method="replace", source_id="p1", seed=3,
                text="an oil painting of a harbor at sunset", value_a="oil painting", value_b="watercolor",
                phrase_a="an oil painting")
    base.update(kw)
    return B.Candidate(**base)


def test_assemble_replace_differs_only_in_phrase():
    c = _cand()
    res = B.assemble(c, {"phrase": "a watercolor"}, WordCounter(), 8)
    assert res.reason is None
    p = res.pair
    assert p["text_a"] == c.text and p["text_b"] == "a watercolor of a harbor at sunset"
    (sa, ea), (sb, eb) = p["char_span"]["a"], p["char_span"]["b"]
    assert p["text_a"][:sa] == p["text_b"][:sb] and p["text_a"][ea:] == p["text_b"][eb:]
    assert p["pair_id"] == "render_style-p1" and p["tier"] == "A" and p["question_id"] == "render_style"


def test_assemble_fixes_indefinite_article():
    c = _cand(attribute="mood", text="photographed as an enigmatic still life", value_a="eerie", value_b="cheerful",
              phrase_a="enigmatic")
    res = B.assemble(c, {"phrase": "cheerful"}, WordCounter(), 8)
    assert res.pair["text_b"] == "photographed as a cheerful still life"


def test_assemble_insert_and_checks():
    c = B.Candidate("weather", "insert", "p2", 5, "a fox in a field.", "rainy", "sunny")
    res = B.assemble(c, {"anchor": "a fox", "phrase_a": ", on a rainy day", "phrase_b": ", on a sunny day"},
                     WordCounter(), 8)
    assert res.pair["text_a"] == "a fox, on a rainy day in a field." and res.pair["text_b"].startswith("a fox, on a sunny")
    end = B.assemble(c, {"anchor": "", "phrase_a": ", in the rain", "phrase_b": ", in the sunshine"}, WordCounter(), 8)
    assert end.pair["text_a"] == "a fox in a field, in the rain."
    bad = {
        "same_phrase": {"anchor": "a fox", "phrase_a": " rainy", "phrase_b": " rainy"},
        "anchor_not_found": {"anchor": "a wolf", "phrase_a": " rainy", "phrase_b": " sunny"},
        "value_word_missing": {"anchor": "a fox", "phrase_a": " wet", "phrase_b": " sunny"},
        "other_value_word": {"anchor": "a fox", "phrase_a": " rainy", "phrase_b": " sunny after rain"},
        "too_many_words": {"anchor": "a fox", "phrase_a": " on a very very very very very long rainy day",
                           "phrase_b": " sunny"},
    }
    for reason, resp in bad.items():
        assert B.assemble(c, resp, WordCounter(), 8).reason == reason, reason


def test_assemble_rejects_beyond_clip_window():
    long = " ".join(["word"] * 80) + "."
    c = B.Candidate("season", "insert", "p3", 1, long, "spring", "winter")
    res = B.assemble(c, {"anchor": "", "phrase_a": ", in spring", "phrase_b": ", in winter"}, WordCounter(), 8)
    assert res.reason == "beyond_clip_77"
    early = B.assemble(c, {"anchor": "word", "phrase_a": " in spring", "phrase_b": " in winter"}, WordCounter(), 8)
    assert early.reason is None


def test_assemble_subject():
    c = B.Candidate("main_subject", "replace", "p4", 1, "a dog on a sofa", "dog", "", "a dog", "dog", "animal")
    ok = B.assemble(c, {"phrase": "a cat", "noun": "cat"}, WordCounter(), 8)
    assert ok.pair["value_a"] == "dog" and ok.pair["value_b"] == "cat" and ok.pair["category_b"] == "animal"
    assert B.assemble(c, {"phrase": "a cat", "noun": "horse"}, WordCounter(), 8).reason == "noun_not_in_phrase"
    assert B.assemble(c, {"phrase": "", "noun": ""}, WordCounter(), 8).reason == "llm_declined"


def _detections(items):
    det = {}
    for it in items:
        found = {}
        if "oil painting" in it.text:
            found["render_style"] = {"phrase": "an oil painting", "raw": "", "value": "oil painting"}
        det[it.id] = {"prompt_id": it.id, "found": found,
                      "subject": {"phrase": "a harbor", "raw": "a harbor", "noun": "harbor", "category": "building"}}
    return det


def test_plan_is_deterministic_and_respects_uses():
    items = [PromptItem(f"p{i:02d}", ("an oil painting of a harbor" if i % 2 else "a harbor at dawn"), i)
             for i in range(12)]
    det = _detections(items)
    attrs = select(["render_style", "weather", "subject_category"])
    a = B.plan(attrs, items, det, [], set(), 4, 2, 0)
    b = B.plan(attrs, items, det, [], set(), 4, 2, 0)
    assert [x.key for x in a] == [x.key for x in b]
    rs = [x for x in a if x.attribute == "render_style"]
    assert all(x.method == "replace" for x in rs)                     # replacement candidates come first
    assert all(x.method == "insert" for x in a if x.attribute == "weather")
    assert max(__import__("collections").Counter(x.source_id for x in a).values()) <= 2
    # skip existing and rejected pairs, take only the missing count
    existing = [{"attribute": "weather", "source_id": a[1].source_id, "pair_id": "x"}]
    c = B.plan(attrs, items, det, existing, {rs[0].key}, 4, 2, 0)
    assert sum(x.attribute == "weather" for x in c) == 3 and rs[0].key not in {x.key for x in c}


class FakeChat:
    def __init__(self, fn):
        self.fn = fn
        self.calls = 0

    def generate_many(self, reqs, max_concurrency=8, desc=""):
        from diffusion_ao.api.clients import ChatResponse

        out = []
        for r in reqs:
            self.calls += 1
            parsed = self.fn(r["messages"][-1]["content"])
            out.append(None if parsed is None else ChatResponse(text=json.dumps(parsed), parsed=parsed))
        return out

    def usage_summary(self):
        return {"requests": self.calls}


def test_build_pairs_appends_only_and_refills(tmp_path):
    items = [PromptItem(f"p{i:02d}", f"a fox number {i} in a field.", i) for i in range(10)]
    B.append_jsonl(tmp_path / "detect.jsonl", [{"prompt_id": it.id, "found": {}, "subject": {}} for it in items])
    state = {"n": 0}

    def fn(text):
        state["n"] += 1
        if state["n"] == 1:      # first item lacks the value word -> rejected, filled by the next candidate
            return {"anchor": "a fox", "phrase_a": " wet", "phrase_b": " dry"}
        va, vb = [v for v in ("rainy", "sunny", "snowy", "foggy", "stormy") if f'"{v}"' in text][:2]
        i1, i2 = text.find(f'states "{va}"'), text.find(f'states "{vb}"')
        a, b = (va, vb) if i1 < i2 else (vb, va)
        return {"anchor": "a fox", "phrase_a": f" on a {a} day", "phrase_b": f" on a {b} day"}

    attrs = select(["weather"])
    B.build_pairs(FakeChat(fn), items, attrs, tmp_path, WordCounter(), 3, 3, 8, 0, 3, 4)
    pairs = B.load_pairs(tmp_path / "pairs.jsonl")
    assert len(pairs) == 3 and [p["rank"] for p in pairs] == [0, 1, 2]
    assert len(B.read_jsonl(tmp_path / "rejected.jsonl")) == 1
    before = (tmp_path / "pairs.jsonl").read_text()
    B.build_pairs(FakeChat(fn), items, attrs, tmp_path, WordCounter(), 5, 3, 8, 0, 3, 4)
    after = (tmp_path / "pairs.jsonl").read_text()
    assert after.startswith(before)
    pairs = B.load_pairs(tmp_path / "pairs.jsonl")
    assert len(pairs) == 5 and [p["rank"] for p in pairs] == [0, 1, 2, 3, 4]
    for p in pairs:
        assert attribute("weather").value(p["value_a"]).matches(p["phrase_a"])


def test_parse_detection_locates_phrases():
    it = PromptItem("p1", "An Oil Painting of a cat at night", 1)
    parsed = {"found": [{"attribute": "render_style", "phrase": "an oil painting", "value": "Oil Painting"},
                        {"attribute": "time_of_day", "phrase": "midnight", "value": "night"},
                        {"attribute": "bogus", "phrase": "x", "value": "y"}],
              "subject": {"phrase": "a cat", "noun": "cat", "category": "animal"}}
    d = B.parse_detection(it, parsed, list(ATTRIBUTES))
    assert d["found"]["render_style"] == {"phrase": "An Oil Painting", "raw": "an oil painting", "value": "oil painting"}
    assert d["found"]["time_of_day"]["phrase"] is None and "bogus" not in d["found"]
    assert d["subject"]["phrase"] == "a cat"


# ---- batching ----------------------------------------------------------------------------------------


def _batch_inputs(tr, p=3, seed=0):
    g = torch.Generator().manual_seed(seed)
    return Inputs(x=torch.randn(p, 4, 8, 8, generator=g), t=torch.full((p,), 700.0),
                  enc=torch.randn(p, 5, 16, generator=g), pooled=torch.randn(p, 16, generator=g))


def test_head_dots_paired_batch_matches_single():
    tr = tiny_transformer()
    inp = _batch_inputs(tr)
    blk = tr.transformer_blocks[1]
    with torch.no_grad():
        h, e, temb = embed_inputs(tr, inp.x, inp.t, inp.enc, inp.pooled)
        n1, gate, *_ = blk.norm1(h, emb=temb)
        ne = blk.norm1_context(e, emb=temb)[0]
        z_img, _ = attention_parts(blk.attn, n1, ne)
        g = torch.randn(3, *h.shape[1:])
        got = _head_dots(z_img, gate.float(), blk.attn, g)
        for i in range(3):
            one = _head_dots(z_img[i:i + 1], gate[i:i + 1].float(), blk.attn, g[i:i + 1])
            assert torch.allclose(got[i], one[0], rtol=1e-5, atol=1e-6)
    with pytest.raises(ValueError):
        _head_dots(z_img, gate.float(), blk.attn, g[:2])


def test_record_trace_and_probed_forward_batch_match_single():
    tr = tiny_transformer()
    inp = _batch_inputs(tr)
    tb = record_trace(tr, inp, 3)
    hb = probed_forward(tr, inp, 3, use_checkpoint=False)
    for i in range(3):
        one = Inputs(x=inp.x[i:i + 1], t=inp.t[i:i + 1], enc=inp.enc[i:i + 1], pooled=inp.pooled[i:i + 1])
        t1 = record_trace(tr, one, 3)
        for layer in range(4):
            assert torch.allclose(tb.outputs[layer][i], t1.outputs[layer][0], atol=1e-5)
        assert torch.allclose(hb[i], probed_forward(tr, one, 3, use_checkpoint=False)[0], atol=1e-5)


# ---- 97: AtP-IG (tiny) ---------------------------------------------------------------------------


def _pairs():
    return [
        {"pair_id": "hue-p1", "attribute": "hue", "tier": "B", "group": "color", "method": "insert", "rank": 0,
         "source_id": "p1", "seed": 3, "text_a": "a dog, in shades of red", "text_b": "a dog, in shades of blue",
         "value_a": "red", "value_b": "blue", "question_id": "dominant_colors"},
        {"pair_id": "mood-p2", "attribute": "mood", "tier": "A", "group": "mood", "method": "replace", "rank": 0,
         "source_id": "p2", "seed": 5, "text_a": "a gloomy street", "text_b": "a cheerful street",
         "value_a": "gloomy", "value_b": "cheerful", "question_id": "mood"},
    ]


def _pair_job(contrast="shared", n=48, spec=None, image_root=None):
    texts = [t for p in _pairs() for t in (p["text_a"], p["text_b"])]
    be = fake_backend(texts, n_steps=6)
    be.transformer.requires_grad_(False)
    scorer = AoScorer(tiny_oracle(), device="cpu", stream="img")
    reader = AoReader(scorer, float(be.sigmas[3]), 3)
    settings = PairSettings(readout=2, ig_steps=n, scan_points=4, answer_max_new_tokens=4, min_delta_m=-1e9,
                            contrast=contrast, use_checkpoint=False, ao_batch=8)
    return PairJob(be, reader, 3, settings, spec_questions=spec, image_root=image_root)


ANSWERS = [("mostly red and orange", "mostly blue"), ("gloomy and dark", "bright and cheerful")]


@pytest.mark.parametrize("contrast", ["shared", "own"])
def test_pair_job_completeness_and_emb(contrast):
    job = _pair_job(contrast)
    tasks = [PairTask(p, "which colors ?", convergence=True, answers=a) for p, a in zip(_pairs(), ANSWERS)]
    res = job.run(tasks)
    assert [r.pair_id for r in res] == ["hue-p1", "mood-p2"]
    for r in res:
        m = r.meta
        c = m["checks"]["input"]
        assert abs(c["x"] + c["enc"] + c["pooled"] - m["delta_m"]) <= 0.05 * abs(m["delta_m"]) + 1e-4, c
        assert abs(m["delta_m"] - (m["m_c"] - m["m_b"])) < 1e-6
        assert abs(m["m_c"] - (m["lp"]["c|a_c"] - m["lp"]["c|a_b"])) < 1e-6
        emb = [x["value"] for x in r.rows if x["kind"] == "atp_ig" and x["part"] == "emb"]
        if contrast == "shared":
            assert c["x"] == 0.0 and emb == [0.0]
        assert r.arrays["atp_attn"].shape == (3, 2, 2) and r.arrays["atp_attn2"].shape == (1, 2)
        kinds = {x["kind"] for x in r.rows}
        assert {"readout", "atp_ig", "atp_ig_half", "patch_denoise", "patch_noise"} <= kinds
        assert len([x for x in r.rows if x["kind"] == "patch_denoise"]) == 3
        # sum over components (all atp_ig rows) = sum over blocks + emb
        tot = sum(x["value"] for x in r.rows if x["kind"] == "atp_ig")
        arr = r.arrays["atp_attn"].sum() + r.arrays["atp_attn2"].sum() + r.arrays["atp_other"].sum() + r.arrays["atp_emb"].sum()
        assert abs(tot - arr) < 1e-4 * (1 + abs(tot))


def test_pair_job_batch_matches_single():
    job = _pair_job(n=8)
    tasks = [PairTask(p, "which colors ?", answers=a) for p, a in zip(_pairs(), ANSWERS)]
    both = job.run(tasks)
    one = job.run(tasks[1:])
    a = {(x["kind"], x["block"], x["part"]): x["value"] for x in both[1].rows if x["kind"] in ("atp_ig", "patch_noise")}
    b = {(x["kind"], x["block"], x["part"]): x["value"] for x in one[0].rows if x["kind"] in ("atp_ig", "patch_noise")}
    assert a.keys() == b.keys()
    for k in a:
        assert abs(a[k] - b[k]) <= 1e-4 * (1 + abs(a[k])), k


def test_final_image_root_separates_steps(tmp_path):
    from diffusion_ao.minimal_pairs.attribution import final_image_root

    assert final_image_root(tmp_path, "imgs", "v1", 6) == tmp_path / "imgs" / "v1"      # existing location unchanged
    assert final_image_root(tmp_path, "imgs", "v1", 13) == tmp_path / "imgs" / "v1_t13"


def test_pair_job_excludes_and_generates(tmp_path):
    job = _pair_job(n=4, spec=[("mood", "what mood ?"), ("dominant_colors", "which colors ?")], image_root=tmp_path)
    job.s.min_delta_m = 0.1
    tasks = [PairTask(_pairs()[0], "which colors ?", specificity=True, final=True, answers=("same", "Same!")),
             PairTask(_pairs()[1], "what mood ?", answers=ANSWERS[1])]
    res = job.run(tasks)
    assert res[0].meta["same_answer"] and not res[0].meta["included"]
    assert res[0].meta["excluded_reason"] == "same_answer"
    assert not any(x["kind"] == "atp_ig" for x in res[0].rows)
    assert set(res[0].meta["spec"]) == {"mood", "dominant_colors"}
    assert len([x for x in res[0].rows if x["kind"] == "spec"]) == 2
    assert all((tmp_path / "hue-p1" / f"{n}.png").exists() for n in ("a", "b6", "b0"))
    assert res[0].meta["settings"]["step"] == 3
    assert res[1].meta["spec"] is None and res[1].meta["images"] is None
    # generate the answers itself
    res2 = job.run([PairTask(_pairs()[1], "what mood ?")])
    assert res2[0].meta["answers_from"] == "self" and isinstance(res2[0].meta["answers"]["c"], str)


def test_same_answer_normalization():
    assert same_answer("Warm tones.", "warm  tones") and not same_answer("warm", "cool")


# ---- config and checks ---------------------------------------------------------------------------


def test_minimal_pairs_config_defaults_and_validation(tmp_path):
    cfg = Config()
    assert cfg.minimal_pairs.contrast_latent == "shared" and cfg.minimal_pairs.readout == 20
    assert cfg.minimal_pairs.final_check.tiers == ["B"]
    with pytest.raises(ValueError):
        MinimalPairsConfig(contrast_latent="bogus")
    with pytest.raises(ValueError):
        MinimalPairsConfig(attributes=["bogus"])
    p = tmp_path / "c.yaml"
    p.write_text("minimal_pairs:\n  n_pairs: 7\n  final_check:\n    n_per_attr: 2\n", encoding="utf-8")
    c = load_config(p)
    assert c.minimal_pairs.n_pairs == 7 and c.minimal_pairs.final_check.n_per_attr == 2
    p.write_text("minimal_pairs:\n  bogus: 1\n", encoding="utf-8")
    with pytest.raises(KeyError):
        load_config(p)


def test_checks_minimal_pairs_stages(tmp_path):
    from diffusion_ao.checks import MINIMAL_PAIR_STAGES, check_stage

    assert "minimal_pairs_ig" in MINIMAL_PAIR_STAGES
    cfg = Config()
    cfg.paths.root = str(tmp_path)
    probs = check_stage(cfg, "minimal_pairs_ig")
    assert any("pairs.jsonl" in p for p in probs) and any("checkpoint" in p for p in probs)
    probs = check_stage(cfg, "minimal_pairs_summary")
    assert any("run dir" in p for p in probs)


# ---- pixel statistics ------------------------------------------------------------------------------


def _img(arr):
    from PIL import Image

    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def test_pixel_stats_follow_value_order():
    from diffusion_ao.minimal_pairs.final_check import pixel_moved, pixel_stats

    rng = np.random.default_rng(0)
    base = rng.integers(60, 120, size=(32, 32, 3)).astype(float)
    dark, bright = pixel_stats(_img(base * 0.5)), pixel_stats(_img(base + 100))
    assert bright["brightness"] > dark["brightness"]
    br = attribute("brightness")
    assert pixel_moved(br, "dark, low-key", "bright, high-key", dark, bright) is True
    assert pixel_moved(br, "bright, high-key", "dark, low-key", dark, bright) is False
    gray = np.repeat(base.mean(-1, keepdims=True), 3, -1)
    vivid = base.copy()
    vivid[..., 0] += 120
    assert pixel_stats(_img(vivid))["saturation"] > pixel_stats(_img(gray))["saturation"]
    sym = np.concatenate([base[:, :16], base[:, :16][:, ::-1]], axis=1)
    assert pixel_stats(_img(sym))["symmetry"] > pixel_stats(_img(base))["symmetry"]
    red, blue = np.zeros((16, 16, 3)), np.zeros((16, 16, 3))
    red[..., 0], blue[..., 2] = 220, 220
    sr, sb = pixel_stats(_img(red)), pixel_stats(_img(blue))
    assert sr["hue_red"] > 0.9 and sb["hue_blue"] > 0.9
    assert pixel_moved(attribute("hue"), "red", "blue", sr, sb) is True
    # values of equal rank (motion blur and soft focus) are not judged
    assert pixel_moved(attribute("sharpness"), "motion blur", "soft focus", sr, sb) is None


def test_vlm_moved_sign():
    from diffusion_ao.minimal_pairs.final_check import vlm_moved

    sc = {"a": {"red": -1.0, "blue": -3.0}, "b6": {"red": -3.0, "blue": -1.0}, "b0": {"red": -1.0, "blue": -3.0}}
    assert vlm_moved(sc, "red", "blue", "b6") > 0 and vlm_moved(sc, "red", "blue", "b0") == 0
    assert vlm_moved(sc, "red", "green", "b6") is None


# ---- 98: aggregation ------------------------------------------------------------------------------


def test_nnls_recovers_weights_and_group_separation():
    from diffusion_ao.minimal_pairs.aggregate import explained, group_separation, nnls_fit

    rng = np.random.default_rng(0)
    x = rng.normal(size=(200, 4))
    w = np.array([0.5, 0.0, 2.0, 0.0])
    got = nnls_fit(x, x @ w)
    assert np.allclose(got, w, atol=1e-8) and explained(x @ w, x @ got) > 0.999999
    sim = np.full((8, 8), 0.1)
    for g in ((0, 1, 2, 3), (4, 5, 6, 7)):
        for i in g:
            for j in g:
                sim[i, j] = 0.9
    obs, p = group_separation(sim, list("ccccllll"), 2000)      # 35 possible splits, so p ≈ 1/35
    assert obs == pytest.approx(0.8) and p < 0.06
    obs2, p2 = group_separation(sim, list("clclclcl"), 500)
    assert obs2 < 0 and p2 > 0.5


def _synthetic_run(tmp_path, n=6):
    """Synthetic per_pair for 4 attributes (2 A, 2 B); component maps built from known weights."""
    from diffusion_ao.block_roles.io import save_prompt

    rng = np.random.default_rng(1)
    L, H, L2 = 3, 2, 1
    proto = {"hue": rng.normal(size=L * H * 2 + L2 * H + L * 4), "brightness": rng.normal(size=L * H * 2 + L2 * H + L * 4)}
    proto["color_scheme"] = 0.7 * proto["hue"] + 0.3 * proto["brightness"]
    proto["mood"] = rng.normal(size=proto["hue"].shape)
    run = tmp_path / "run"
    qs = [q for q, _ in all_questions()]
    for aid in ("color_scheme", "mood", "hue", "brightness"):
        a = attribute(aid)
        for k in range(n):
            pid = f"{aid}-p{k}"
            dm = 0.5 + 0.1 * k
            vec = (proto[aid] + 0.05 * rng.normal(size=proto[aid].shape)) * dm
            attn = vec[:L * H * 2].reshape(L, H, 2)
            attn2 = vec[L * H * 2:L * H * 2 + L2 * H].reshape(L2, H)
            other = vec[L * H * 2 + L2 * H:].reshape(L, 4)
            rows = []
            for layer in range(L):
                tot = attn[layer].sum() + other[layer].sum() + (attn2[layer].sum() if layer < L2 else 0.0)
                rows.append({"kind": "atp_ig", "q_id": a.question_id, "block": layer, "part": "attn.txt",
                             "value": float(tot)})
                for kind in ("patch_denoise", "patch_noise", "atp_ig_half"):
                    rows.append({"kind": kind, "q_id": a.question_id, "block": layer, "part": "block",
                                 "value": float(tot * (1.01 if kind == "atp_ig_half" else 1.0))})
            # make emb larger than any block (checks it is excluded from maps, top blocks, and reliability)
            rows.append({"kind": "atp_ig", "q_id": a.question_id, "block": -1, "part": "emb", "value": 0.6 * dm})
            rows.append({"kind": "atp_ig_half", "q_id": a.question_id, "block": -1, "part": "emb", "value": 0.6 * dm * 1.01})
            spec = {q: {"d": (dm if q == a.question_id else 0.05 * dm), "answer": "x", "lp_c": 0, "lp_b": 0} for q in qs}
            rows += [{"kind": "spec", "q_id": q, "block": "", "part": "", "value": v["d"]} for q, v in spec.items()]
            meta = {"pair_id": pid, "attribute": aid, "tier": a.tier, "group": a.group, "method": "insert", "rank": k,
                    "value_a": a.value_names[0], "value_b": a.value_names[1], "question": question_text(a),
                    "question_id": a.question_id, "answers": {"c": "x", "b": "y"}, "delta_m": dm,
                    "same_answer": False, "included": True, "excluded_reason": None, "contrast": "shared",
                    "checks": {"input": {"x": 0.6 * dm, "enc": dm * 0.42, "pooled": 0.0, "delta_m": dm}},
                    "spec": spec, "images": None}
            save_prompt(run, pid, rows, meta, {"atp_attn": attn.astype(np.float32), "atp_attn2": attn2.astype(np.float32),
                                               "atp_other": other.astype(np.float32),
                                               "atp_emb": np.zeros(1, np.float32)}, subdir="per_pair", id_key="pair_id")
    return run


def test_pair_summary_end_to_end(tmp_path):
    from diffusion_ao.minimal_pairs.aggregate import PairSummary

    run = _synthetic_run(tmp_path)
    cfg = Config()
    cfg.minimal_pairs.bootstrap = 50
    cfg.minimal_pairs.split_half_repeats = 10
    cfg.minimal_pairs.permutations = 50
    judge = [{"pair_id": "hue-p0", "attribute": "hue", "c": "a", "b": "b", "hit_c": True, "hit_b": True, "both": True}]
    s = PairSummary(cfg, run, compare_run=run, judge=judge)
    assert len(s.pair_table()) == 4
    rd = {r["attribute"]: r for r in s.readout()}
    assert rd["hue"]["both"] == 1.0
    maps = s.maps()
    assert {r["attribute"] for r in maps} == {"color_scheme", "mood", "hue", "brightness"}
    assert all("emb" not in r["top blocks"] and "emb ratio" not in r for r in maps)
    inp = {r["attribute"]: r for r in s.input_paths()}
    assert inp["hue"]["emb AtP-IG/ΔM"] == pytest.approx(0.6) and inp["hue"]["latent x"] == pytest.approx(0.6)
    assert inp["hue"]["sum of 3"] == pytest.approx(1.02)
    assert all("emb" not in r for r in s.breakdown())
    # reliability uses blocks only (with emb, a top-ranked emb in every pair would inflate agreement)
    from diffusion_ao.block_roles.aggregate import split_half

    rel = {(r["map"], r["attribute"]): r["split-half agreement (Spearman of block ranks)"] for r in s.reliability()}
    sub = s._profiles("atp_ig")["hue"][0]
    assert -1 in sub.columns
    assert rel[("AtP-IG/ΔM", "hue")] == pytest.approx(split_half(sub[[c for c in sub.columns if c >= 0]], 10), abs=1e-3)
    fit, weights, resid = s.approximate_a_by_b()
    by = {r["attribute"]: r for r in fit}
    assert by["color_scheme"]["explained (split-half mean)"] > 0.95
    assert by["mood"]["explained (split-half mean)"] < 0.5
    # the synthetic maps share no common shape, so the single B mean explains color_scheme less well than the B combination
    assert by["color_scheme"]["explained by common shape only"] < by["color_scheme"]["explained (split-half mean)"] - 0.05
    assert by["color_scheme"]["cos of specific part between halves"] > 0.9
    w = {r["A attribute"]: r for r in weights}
    assert w["color_scheme"]["hue"] == pytest.approx(0.7, abs=0.05)
    assert len(resid) == 20
    integ = s.integration()
    assert integ[0]["median"] == pytest.approx(0.02, abs=1e-3)
    assert integ[1]["median"] == pytest.approx(0.01 / 1.0, abs=1e-3)
    spec = {r["changed attribute"]: r for r in s.specificity()}
    assert spec["hue"]["median |d_q / d| of other questions"] == pytest.approx(0.05)
    for r in s.patch_agreement():
        assert r["Spearman (ranks of block means)"] == pytest.approx(1.0)
    sim_rows, _ = s.similarity()
    assert sim_rows
    assert s.compare()[0]["Spearman of AtP-IG block ranks"] == pytest.approx(1.0)
    assert s.figures
