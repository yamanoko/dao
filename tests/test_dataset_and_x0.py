from __future__ import annotations

import json

import torch

from diffusion_ao.activations.capture import (
    CaptureSession, _avg_pool_tokens, _select_store_indices, txt_nonpad_indices,
)
from diffusion_ao.activations.x0_decode import predict_x0
from diffusion_ao.dataset.build import build_dataset
from diffusion_ao.dataset.cache_io import (
    append_manifest, load_sample_acts, read_jsonl, save_sample, write_jsonl,
)
from diffusion_ao.dataset.torch_dataset import ActivationSelector, OracleQADataset
from diffusion_ao.qa.templates import canonical, paraphrases


def test_predict_x0_recovers_clean_latent():
    """Rectified Flow: with x_t=(1-σ)x0+σε and v=ε-x0, x0 = x_t - σv holds exactly."""
    x0 = torch.randn(1, 16, 8, 8)
    eps = torch.randn_like(x0)
    for sigma in (0.1, 0.5, 0.96):
        x_t = (1 - sigma) * x0 + sigma * eps
        v = eps - x0
        assert torch.allclose(predict_x0(x_t, v, sigma), x0, atol=1e-5)


def test_avg_pool_tokens():
    x = torch.arange(16.0).reshape(1, 16, 1)  # 4x4 grid
    out = _avg_pool_tokens(x, 2)
    assert out.shape == (1, 4, 1)
    assert out[0, 0, 0] == (0 + 1 + 4 + 5) / 4


def test_select_store_indices():
    # beyond k_max, sample without replacement: sorted, unique, in range, deterministic
    idx = _select_store_indices(1024, None, 64, seed_key="p000001/img")
    assert idx.shape == (64,)
    pos = idx.tolist()
    assert pos == sorted(set(pos)) and 0 <= pos[0] and pos[-1] < 1024
    assert torch.equal(idx, _select_store_indices(1024, None, 64, seed_key="p000001/img"))
    assert not torch.equal(idx, _select_store_indices(1024, None, 64, seed_key="p000002/img"))

    # None when all positions are kept (avoids copies and meta bloat)
    assert _select_store_indices(100, None, None, seed_key="s") is None
    assert _select_store_indices(32, None, 64, seed_key="s") is None
    assert _select_store_indices(5, list(range(5)), 64, seed_key="s") is None

    # keep narrows the candidates (out-of-range ignored; falls back to all positions if none remain)
    assert _select_store_indices(10, [7, 3, 5], 64, seed_key="s").tolist() == [3, 5, 7]
    assert _select_store_indices(10, [5, 200], 64, seed_key="s").tolist() == [5]
    assert _select_store_indices(4, [200], None, seed_key="s") is None

    # if still above k_max after keep, sample within keep
    idx = _select_store_indices(333, list(range(100)), 8, seed_key="s")
    assert idx.shape == (8,) and idx.max().item() < 100


class _FakeCaptureTokenizer:
    """Dummy returning input_ids of length word count + special tokens (for txt_nonpad_indices tests)."""

    def __init__(self, n_special: int) -> None:
        self.n_special = n_special

    def __call__(self, text: str, truncation: bool = True, max_length: int = 77):
        import types
        n = min(len(text.split()) + self.n_special, max_length)
        return types.SimpleNamespace(input_ids=list(range(n)))


def test_txt_nonpad_indices():
    # CLIP side: max length across tokenizers (incl. BOS/EOS); T5 side: actual length incl. EOS
    clip = [_FakeCaptureTokenizer(2), _FakeCaptureTokenizer(3)]
    t5 = _FakeCaptureTokenizer(1)
    keep = txt_nonpad_indices(clip, t5, "a dog on grass", max_t5_len=256)
    assert keep == list(range(7)) + [77 + i for i in range(5)]  # CLIP 4+3 words, T5 4+1 words

    # long text is capped at CLIP 77 / T5 max_t5_len
    long_text = " ".join(["word"] * 300)
    keep = txt_nonpad_indices(clip, t5, long_text, max_t5_len=256)
    assert keep == list(range(77)) + [77 + i for i in range(256)]

    # no tokenizer -> None (all positions)
    assert txt_nonpad_indices([None], None, "a dog", max_t5_len=256) is None


def test_capture_session_indices_shared_within_sample():
    """Within a sample all keys share the same kept positions (preserves correspondence across layers and steps)."""
    cap = CaptureSession.__new__(CaptureSession)
    cap.store_tokens = 4
    cap._txt_keep = [0, 1, 2, 77, 78, 79, 80, 81]
    cap._token_seed = 123
    cap._tok_idx = {}
    img_a = cap._indices_for("img", 1024)
    img_b = cap._indices_for("img", 1024)
    assert torch.equal(img_a, img_b)
    txt = cap._indices_for("txt", 333)
    assert txt.shape == (4,) and set(txt.tolist()) <= set(cap._txt_keep)

    # accessor for meta: {stream: position list | None}
    cap.streams = ["img", "txt"]
    ti = cap.token_indices()
    assert ti["img"] == img_a.tolist() and ti["txt"] == txt.tolist()


def _make_fake_cache(root, n=4):
    prompts = []
    for i in range(n):
        pid = f"p{i:06d}"
        acts = {
            "img_l14_t6": torch.randn(16, 8, dtype=torch.bfloat16),
            "img_l8_t1": torch.randn(16, 8, dtype=torch.bfloat16),
            "txt_l14_t6": torch.randn(12, 8, dtype=torch.bfloat16),
        }
        meta = {"id": pid, "sigmas": [round(1 - j / 28, 4) for j in range(29)],
                "captured_steps": [1, 6], "captured_layers": [8, 14]}
        save_sample(root, pid, acts, meta)
        append_manifest(root, {"id": pid, "act_file": f"activations/{pid}.safetensors",
                               "image": f"images/{pid}.png",
                               "x0_previews": {"6": f"x0_previews/{pid}_t6.jpg"},
                               "keys": sorted(acts.keys()), "seed": i})
        prompts.append({"id": pid, "text": f"a doctor number {i}", "source": "dbg",
                        "category": "dbg", "underspecified": [], "nsfw_score": 0.0,
                        "seed": i, "split": "heldout" if i == 0 else "train"})
    write_jsonl(root / "prompts.jsonl", prompts)
    qas = []
    for i in range(n):
        pid = f"p{i:06d}"
        # one template (with q_id) and one specific question per task
        qas.append({"id": f"{pid}-t1-tpl-00", "prompt_id": pid, "task": "t1",
                    "kind": "template", "q_id": "main_subject",
                    "question": canonical("t1", "main_subject"),
                    "answer_free": f"a doctor number {i}", "attribute": None})
        qas.append({"id": f"{pid}-t1-sp-00", "prompt_id": pid, "task": "t1",
                    "kind": "content", "q_id": None,
                    "question": "Who is shown in the requested image?",
                    "answer_free": "a doctor", "attribute": None})
        qas.append({"id": f"{pid}-t2-tpl-00", "prompt_id": pid, "task": "t2",
                    "kind": "template", "q_id": "background",
                    "question": canonical("t2", "background"),
                    "answer_free": "a hospital corridor", "attribute": None})
        qas.append({"id": f"{pid}-t2-sp-00", "prompt_id": pid, "task": "t2",
                    "kind": "unspecified_attribute", "q_id": None,
                    "question": "What color is the hair", "answer_free": "black",
                    "attribute": "hair_color"})
    write_jsonl(root / "qa" / "t1.jsonl", [q for q in qas if q["task"] == "t1"])
    write_jsonl(root / "qa" / "t2.jsonl", [q for q in qas if q["task"] == "t2"])
    return prompts


def test_cache_io_partial_load(tmp_path):
    _make_fake_cache(tmp_path)
    acts = load_sample_acts(tmp_path, "p000000", keys=["img_l14_t6"])
    assert set(acts.keys()) == {"img_l14_t6"}
    assert acts["img_l14_t6"].dtype == torch.bfloat16


def test_train_eval_subset_size_and_validation_unchanged(tmp_path):
    """train_eval_prompts controls the size of the train-side eval set without affecting validation."""
    _make_fake_cache(tmp_path)  # 3 train prompts / 1 heldout prompt
    base, _ = build_dataset(tmp_path, seed=0)

    for n, expected_prompts in ((0, 0), (2, 2), (99, 3)):  # 99 is capped at the number of train prompts
        splits, stats = build_dataset(tmp_path, train_eval_prompts=n, seed=0)
        assert stats["train_eval_prompts"] == expected_prompts
        # one template and one specific question per prompt
        assert stats["train_eval_t1"] == expected_prompts * 2
        # validation is independent of train_eval_prompts (keeps results comparable)
        for key in ("validation_t1", "validation_t2"):
            assert [r["id"] for r in splits[key]] == [r["id"] for r in base[key]]

    # selection uses an independent score per prompt ID, so increasing n never replaces existing picks
    picked = [
        {r["prompt_id"] for r in
         build_dataset(tmp_path, train_eval_prompts=n, seed=0)[0]["train_eval_t1"]}
        for n in (1, 2, 3)
    ]
    assert picked[0] < picked[1] < picked[2]


def test_build_and_dataset(tmp_path):
    _make_fake_cache(tmp_path)
    splits, stats = build_dataset(tmp_path)
    # (t1/t2 × template/specific) × (3 train / 1 heldout)
    assert stats["train"] == 12 and stats["heldout"] == 4
    assert stats["train_by_method"] == {"template": 6, "specific": 6}

    # validation: sample the configured count per heldout prompt for each task x method
    assert stats["validation_t1"] == 2 and stats["validation_t2"] == 2  # 1 prompt x 2 methods
    assert stats["validation_by_method"]["validation_t1"] == {"template": 1, "specific": 1}
    heldout_ids = {r["id"] for r in splits["heldout"]}
    assert {r["id"] for r in splits["validation_t1"]} <= heldout_ids
    assert all(r["task"] == "t1" for r in splits["validation_t1"])
    assert all(r["task"] == "t2" for r in splits["validation_t2"])
    # deterministic for the same seed
    splits_b, _ = build_dataset(tmp_path, seed=0)
    for key in ("validation_t1", "validation_t2"):
        assert [r["id"] for r in splits[key]] == [r["id"] for r in splits_b[key]]

    # train_eval: drawn from the train split in the same shape (default: same prompt count as heldout)
    assert stats["train_eval_prompts"] == 1  # matches the heldout prompt count of validation
    assert stats["train_eval_t1"] == 2 and stats["train_eval_t2"] == 2  # 1 prompt x 2 methods
    train_ids = {r["id"] for r in splits["train"]}
    for key, task in (("train_eval_t1", "t1"), ("train_eval_t2", "t2")):
        assert {r["id"] for r in splits[key]} <= train_ids
        assert all(r["task"] == task and r["split"] == "train" for r in splits[key])
        assert [r["id"] for r in splits[key]] == [r["id"] for r in splits_b[key]]  # deterministic
    # T1/T2 come from the same prompts (per-prompt view, as on the heldout side)
    assert ({r["prompt_id"] for r in splits["train_eval_t1"]}
            == {r["prompt_id"] for r in splits["train_eval_t2"]})

    sel = ActivationSelector(layers=[14], step_indices=[6], stream_mode="img")
    ds = OracleQADataset(splits["train"], tmp_path, sel, seed=0)
    assert len(ds) == 12
    ex = ds[0]
    assert ex["acts"].shape == (16, 8)
    assert ex["layer"] == 14 and ex["step"] == 6 and ex["stream"] == "img"
    assert ex["k_img"] == 16 and ex["k_txt"] == 0
    assert 0 < ex["sigma"] < 1

    # all QA is free-form: specific QA questions unchanged, answers from answer_free
    t2 = [ds[i] for i in range(len(ds))
          if ds[i]["task"] == "t2" and ds[i]["method"] == "specific"][0]
    assert t2["question"] == "What color is the hair"
    assert t2["answer"] == "black"

    # combinations not matching the selector are excluded
    sel_none = ActivationSelector(layers=[20], step_indices=[6], stream_mode="img")
    assert len(OracleQADataset(splits["train"], tmp_path, sel_none)) == 0

    # mixed selector: sampled from the available (layer, step) combinations
    sel_mix = ActivationSelector(layers=[8, 14], step_indices=[1, 6], stream_mode="img")
    ds_mix = OracleQADataset(splits["train"], tmp_path, sel_mix, seed=0)
    combos = {(ds_mix[i]["layer"], ds_mix[i]["step"])
              for i in range(len(ds_mix)) for _ in range(3)}
    assert len(combos) >= 2


def test_stream_mode_txt_and_both(tmp_path):
    _make_fake_cache(tmp_path)
    splits, _ = build_dataset(tmp_path)

    sel_txt = ActivationSelector(layers=[14], step_indices=[6], stream_mode="txt")
    ds_txt = OracleQADataset(splits["train"], tmp_path, sel_txt, seed=0)
    ex = ds_txt[0]
    assert ex["stream"] == "txt" and ex["acts"].shape == (12, 8)
    assert ex["k_img"] == 0 and ex["k_txt"] == 12

    # both: img(16)+txt(12) are concatenated and k_img/k_txt recorded
    sel_both = ActivationSelector(layers=[14], step_indices=[6], stream_mode="both")
    ds_both = OracleQADataset(splits["train"], tmp_path, sel_both, seed=0)
    ex = ds_both[0]
    assert ex["stream"] == "both"
    assert ex["k_img"] == 16 and ex["k_txt"] == 12
    assert ex["acts"].shape == (28, 8)

    # both requires (layer, step) with keys for both streams (l8_t1 is img only -> excluded)
    sel_none = ActivationSelector(layers=[8], step_indices=[1], stream_mode="both")
    assert len(OracleQADataset(splits["train"], tmp_path, sel_none)) == 0


def test_token_subsampling(tmp_path):
    _make_fake_cache(tmp_path)
    splits, _ = build_dataset(tmp_path)
    sel = ActivationSelector(layers=[14], step_indices=[6], stream_mode="both")
    ds = OracleQADataset(splits["train"], tmp_path, sel, seed=0, token_k_range=(2, 5))
    for i in range(len(ds)):
        ex = ds[i]
        # img(16) and txt(12) are each subsampled independently to K ~ Uniform[2,5]
        assert 2 <= ex["k_img"] <= 5
        assert 2 <= ex["k_txt"] <= 5
        assert ex["acts"].shape[0] == ex["k_img"] + ex["k_txt"]
    ks = {(ds[i]["k_img"], ds[i]["k_txt"]) for i in range(len(ds)) for _ in range(5)}
    assert len(ks) >= 2  # K varies randomly

    # all tokens used when k_max >= token count
    ds_all = OracleQADataset(splits["train"], tmp_path, sel, seed=0,
                             token_k_range=(100, 200))
    assert ds_all[0]["acts"].shape[0] == 28


def test_task_weights(tmp_path):
    _make_fake_cache(tmp_path)
    splits, _ = build_dataset(tmp_path)
    sel = ActivationSelector(layers=[14], step_indices=[6], stream_mode="img")
    ds = OracleQADataset(splits["train"], tmp_path, sel)
    w = ds.task_weights(t1_ratio=0.4)
    t1_share = sum(wi for i, wi in enumerate(w.tolist()) if ds.record(i)["task"] == "t1")
    assert abs(t1_share - 0.4) < 1e-6


def test_build_dataset_reads_qa_from_derived_root(tmp_path):
    """Separate derived root: QA is read from derived, while act_file etc. stay relative to data_root."""
    data_root, derived_root = tmp_path / "data", tmp_path / "derived"
    _make_fake_cache(data_root)
    (derived_root / "qa").mkdir(parents=True)
    for name in ("t1.jsonl", "t2.jsonl"):
        (data_root / "qa" / name).rename(derived_root / "qa" / name)

    splits, stats = build_dataset(data_root, derived_root)
    assert stats["train"] == 12 and stats["heldout"] == 4
    assert stats["data_root"] == str(data_root)  # used by checks for validation
    assert stats["n_prompts"] == 4
    # relative paths stay based on data_root (switching derived does not shift resolution)
    rec = splits["train"][0]
    assert rec["act_file"].startswith("activations/")
    assert (data_root / rec["act_file"]).exists()

    # QA exists only under derived, so data_root alone has nothing to join
    empty, _ = build_dataset(data_root)
    assert empty["train"] == [] and empty["heldout"] == []


def _append_prompt(root, idx: int) -> None:
    """Add one new prompt that has completed 20/30 (existing rows untouched)."""
    pid = f"p{idx:06d}"
    acts = {"img_l14_t6": torch.randn(16, 8, dtype=torch.bfloat16),
            "img_l8_t1": torch.randn(16, 8, dtype=torch.bfloat16),
            "txt_l14_t6": torch.randn(12, 8, dtype=torch.bfloat16)}
    save_sample(root, pid, acts, {"id": pid, "sigmas": [round(1 - j / 28, 4) for j in range(29)],
                                  "captured_steps": [1, 6], "captured_layers": [8, 14]})
    append_manifest(root, {"id": pid, "act_file": f"activations/{pid}.safetensors",
                           "image": f"images/{pid}.png", "x0_previews": {},
                           "keys": sorted(acts.keys()), "seed": idx})
    for path, rows in (
        (root / "prompts.jsonl", [{"id": pid, "text": f"a nurse number {idx}", "source": "dbg",
                                   "category": "dbg", "underspecified": [], "nsfw_score": 0.0,
                                   "seed": idx, "split": "heldout"}]),
        (root / "qa" / "t1.jsonl", [
            {"id": f"{pid}-t1-tpl-00", "prompt_id": pid, "task": "t1", "kind": "template",
             "q_id": "main_subject", "question": canonical("t1", "main_subject"),
             "answer_free": f"a nurse number {idx}", "attribute": None},
            {"id": f"{pid}-t1-sp-00", "prompt_id": pid, "task": "t1", "kind": "content",
             "q_id": None, "question": "Who is shown in the requested image?",
             "answer_free": "a nurse", "attribute": None}]),
        (root / "qa" / "t2.jsonl", [
            {"id": f"{pid}-t2-tpl-00", "prompt_id": pid, "task": "t2", "kind": "template",
             "q_id": "background", "question": canonical("t2", "background"),
             "answer_free": "a ward", "attribute": None},
            {"id": f"{pid}-t2-sp-00", "prompt_id": pid, "task": "t2",
             "kind": "unspecified_attribute", "q_id": None, "question": "What color?",
             "answer_free": "black", "attribute": "hair_color"}]),
    ):
        with open(path, "a", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")


def test_legacy_reconstruction_rows_are_dropped(tmp_path):
    """Rows of the removed Reconstruct task stay in the file but are excluded by 40."""
    _make_fake_cache(tmp_path)
    _, before = build_dataset(tmp_path, seed=0)
    with open(tmp_path / "qa" / "t1.jsonl", "a", encoding="utf-8") as f:
        for i in range(4):
            f.write(json.dumps({
                "id": f"p{i:06d}-t1-recon", "prompt_id": f"p{i:06d}", "task": "t1",
                "kind": "reconstruction", "question": "Recover the prompt.",
                "answer_free": f"a doctor number {i}", "attribute": None}) + "\n")

    splits, stats = build_dataset(tmp_path, seed=0)
    assert stats["qa_dropped_kind"] == 4
    assert stats["train"] == before["train"] and stats["heldout"] == before["heldout"]
    assert all(r["kind"] != "reconstruction" for r in splits["train"] + splits["heldout"])


def test_template_question_is_paraphrased_in_training_and_fixed_in_eval(tmp_path):
    """Template questions use a random paraphrase in training and a deterministic one in evaluation."""
    _make_fake_cache(tmp_path)
    splits, _ = build_dataset(tmp_path)
    sel = ActivationSelector(layers=[14], step_indices=[6], stream_mode="img")
    records = [r for r in splits["train"] if r["q_id"] == "main_subject"]
    variants = set(paraphrases("t1", "main_subject"))

    ds = OracleQADataset(records, tmp_path, sel, seed=0)
    seen = {ds[0]["question"] for _ in range(60)}
    assert len(seen) > 1 and seen <= variants  # training: redrawn every time

    ds_eval = OracleQADataset(records, tmp_path, sel, seed=0, fixed_combo=True)
    fixed = {ds_eval[0]["question"] for _ in range(10)}
    assert len(fixed) == 1 and fixed <= variants  # evaluation: same QA always gets the same paraphrase

    # specific QA (no q_id) questions are unchanged
    specific = [r for r in splits["train"] if r["method"] == "specific" and r["task"] == "t1"]
    ds_sp = OracleQADataset(specific, tmp_path, sel, seed=0)
    assert ds_sp[0]["question"] == "Who is shown in the requested image?"


def test_adding_prompts_keeps_existing_split_and_validation(tmp_path):
    """Rerunning 40 after appending prompts leaves existing prompts' splits and eval picks unchanged."""
    _make_fake_cache(tmp_path)
    before, _ = build_dataset(tmp_path, seed=0)
    before_split = {r["id"]: r["split"] for r in before["train"] + before["heldout"]}
    before_val = {k: [r["id"] for r in before[k]] for k in ("validation_t1", "validation_t2")}

    _append_prompt(tmp_path, 4)
    _append_prompt(tmp_path, 5)
    after, stats = build_dataset(tmp_path, seed=0)

    after_split = {r["id"]: r["split"] for r in after["train"] + after["heldout"]}
    assert {k: v for k, v in after_split.items() if k in before_split} == before_split
    for key, ids in before_val.items():
        # picks from existing prompts unchanged (only new prompts are appended)
        kept = [r["id"] for r in after[key] if r["prompt_id"] in {"p000000", "p000001",
                                                                 "p000002", "p000003"}]
        assert kept == ids
    assert stats["n_prompts"] == 6


def _add_extra_t1_templates(root, n_extra: int = 3) -> None:
    """Add more template candidates per prompt (gives the sampler room to choose)."""
    rows = read_jsonl(root / "qa" / "t1.jsonl")
    extra = [
        {"id": f"{pid}-t1-tpl-{j:02d}", "prompt_id": pid, "task": "t1", "kind": "template",
         "q_id": f"extra_{j}", "question": f"Extra question {j}?", "answer_free": "x",
         "attribute": None}
        for pid in sorted({r["prompt_id"] for r in rows}) for j in range(1, n_extra + 1)
    ]
    write_jsonl(root / "qa" / "t1.jsonl", rows + extra)


EVAL_SPLIT_KEYS = ("validation_t1", "validation_t2", "train_eval_t1", "train_eval_t2")


def test_existing_eval_rows_are_reused_when_a_method_is_added(tmp_path):
    """Adding a method later replaces none of the rows already used for evaluation.

    Otherwise the newly run and previously run methods would use different eval sets
    and could not be compared with already-judged results.
    """
    _make_fake_cache(tmp_path)
    _add_extra_t1_templates(tmp_path)
    only_tpl = {t: {"template": 1, "specific": 0} for t in ("t1", "t2")}
    both = {t: {"template": 1, "specific": 1} for t in ("t1", "t2")}

    first, _ = build_dataset(tmp_path, validation_per_prompt=only_tpl, seed=0)
    second, stats = build_dataset(
        tmp_path, validation_per_prompt=both, seed=0,
        existing_eval_splits={k: first[k] for k in EVAL_SPLIT_KEYS})

    kept = [r for r in second["validation_t1"] if r["method"] == "template"]
    assert [r["id"] for r in kept] == [r["id"] for r in first["validation_t1"]]
    # only the missing method grows
    assert stats["validation_by_method"]["validation_t1"] == {"template": 1, "specific": 1}
    assert stats["eval_reused_by_method"]["validation_t1"] == {"template": 1}

    # without reuse the picks are redrawn (as with --rebuild-validation)
    rebuilt, stats_rb = build_dataset(tmp_path, validation_per_prompt=both, seed=0)
    assert "validation_t1" not in stats_rb["eval_reused_by_method"]
    assert len(rebuilt["validation_t1"]) == 2


def test_reuse_drops_rows_whose_qa_disappeared_and_tops_up(tmp_path):
    """Rows gone from the pool are dropped and only the shortfall is redrawn (count returns to target)."""
    _make_fake_cache(tmp_path)
    _add_extra_t1_templates(tmp_path)
    per_prompt = {t: {"template": 2, "specific": 0} for t in ("t1", "t2")}
    first, _ = build_dataset(tmp_path, validation_per_prompt=per_prompt, seed=0)
    assert len(first["validation_t1"]) == 2

    stale = [dict(first["validation_t1"][0]), {**first["validation_t1"][1], "id": "gone"}]
    second, stats = build_dataset(
        tmp_path, validation_per_prompt=per_prompt, seed=0,
        existing_eval_splits={"validation_t1": stale})
    ids = [r["id"] for r in second["validation_t1"]]
    assert len(ids) == 2 and len(set(ids)) == 2
    assert ids[0] == first["validation_t1"][0]["id"]     # surviving rows are kept
    assert stats["eval_reused_by_method"]["validation_t1"] == {"template": 1}


def test_load_sample_acts_retries_transient_io_error(tmp_path, monkeypatch):
    """Reads are retried so transient I/O errors (e.g. on network filesystems) do not crash training."""
    import torch

    from diffusion_ao import io_retry
    from diffusion_ao.dataset import cache_io

    cache_io.save_sample(
        tmp_path, "p000000", {"img_l8_t13": torch.zeros(4, 8)}, {"seed": 0}
    )

    real = cache_io.safe_open
    calls = {"n": 0}

    def flaky(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:  # simulate a transient failure on the first call only
            raise OSError(2, "No such file or directory")
        return real(*args, **kwargs)

    monkeypatch.setattr(cache_io, "safe_open", flaky)
    monkeypatch.setattr(io_retry, "BACKOFF_SEC", 0.0)

    out = cache_io.load_sample_acts(tmp_path, "p000000", keys=["img_l8_t13"])
    assert out["img_l8_t13"].shape == (4, 8)
    assert calls["n"] == 2  # one failure -> succeeds on retry


def test_load_sample_acts_gives_up_after_retries(tmp_path, monkeypatch):
    """A persistent missing file exhausts the retries and raises (no infinite retry)."""
    import pytest
    import torch

    from diffusion_ao import io_retry
    from diffusion_ao.dataset import cache_io

    cache_io.save_sample(
        tmp_path, "p000000", {"img_l8_t13": torch.zeros(4, 8)}, {"seed": 0}
    )

    calls = {"n": 0}

    def always_fail(*args, **kwargs):
        calls["n"] += 1
        raise OSError(2, "No such file or directory")

    monkeypatch.setattr(cache_io, "safe_open", always_fail)
    monkeypatch.setattr(io_retry, "BACKOFF_SEC", 0.0)

    with pytest.raises(OSError):
        cache_io.load_sample_acts(tmp_path, "p000000", keys=["img_l8_t13"])
    assert calls["n"] == io_retry.RETRIES


def test_retry_write_recreates_parent_and_retries(tmp_path, monkeypatch):
    """If creation fails with ENOENT, the parent directory is recreated and the write retried."""
    from diffusion_ao import io_retry
    from diffusion_ao.dataset import cache_io

    target = tmp_path / "images" / "p000000.png"
    calls = {"n": 0}

    def flaky_save():
        calls["n"] += 1
        if calls["n"] == 1:
            raise FileNotFoundError(2, "No such file or directory")
        target.write_bytes(b"png")

    monkeypatch.setattr(io_retry, "BACKOFF_SEC", 0.0)
    io_retry.retry_write(flaky_save, target)

    assert calls["n"] == 2
    assert target.parent.is_dir()  # parent was recreated
    assert target.read_bytes() == b"png"


def test_manifest_writers_are_separate_files_and_merge_on_read(tmp_path):
    """Each writer writes its own file, and reads merge all files.

    Concurrent appends from multiple machines / GPUs to one file on shared storage lose records,
    so writers are separated. Readers (20's resume check, 40's dataset build) need no changes.
    """
    from diffusion_ao.dataset.cache_io import (
        activation_dir,
        append_manifest,
        manifest_path,
        read_manifest,
    )

    append_manifest(tmp_path, {"id": "p000000", "seed": 1})              # legacy single writer
    append_manifest(tmp_path, {"id": "p000001", "seed": 2}, writer="shard0of2.hostA")
    append_manifest(tmp_path, {"id": "p000002", "seed": 3}, writer="shard1of2.hostB")

    names = sorted(p.name for p in activation_dir(tmp_path).glob("manifest*.jsonl"))
    assert names == ["manifest.jsonl", "manifest.shard0of2.hostA.jsonl",
                     "manifest.shard1of2.hostB.jsonl"]
    assert manifest_path(tmp_path).name == "manifest.jsonl"

    merged = read_manifest(tmp_path)
    assert sorted(merged) == ["p000000", "p000001", "p000002"]
    assert merged["p000002"]["seed"] == 3


def test_manifest_read_skips_corrupt_lines(tmp_path):
    """Incomplete lines do not cause other records to be dropped."""
    from diffusion_ao.dataset.cache_io import activation_dir, append_manifest, read_manifest

    append_manifest(tmp_path, {"id": "p000000", "seed": 1}, writer="shard0of1.h")
    with open(activation_dir(tmp_path) / "manifest.shard0of1.h.jsonl", "a",
              encoding="utf-8") as f:
        f.write('{"id": "broken"\n')
    append_manifest(tmp_path, {"id": "p000001", "seed": 2}, writer="shard0of1.h")

    assert sorted(read_manifest(tmp_path)) == ["p000000", "p000001"]


def test_iter_prompt_embeds_is_chunked_and_lazy(monkeypatch):
    """Embeddings are computed lazily per chunk instead of all upfront.

    Computing all upfront uses ~5.5 MB of CPU memory per item and OOMs at tens of thousands of items.
    The call order checks that they are computed as the generation loop consumes them.
    """
    import importlib.util
    import sys
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(
        "cache_script", Path(__file__).parent.parent / "scripts" / "20_cache_activations.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["cache_script"] = mod
    spec.loader.exec_module(mod)

    calls = []

    def fake_encode(pipe, texts, device, max_seq_len, batch=8):
        calls.append(len(texts))
        return [f"emb:{t}" for t in texts]

    monkeypatch.setattr(mod, "encode_all_prompts", fake_encode)
    monkeypatch.setattr(mod, "detach_text_encoders", lambda pipe: {})

    texts = [f"p{i}" for i in range(25)]
    it = mod.iter_prompt_embeds(None, texts, "cpu", 256, encoders={}, chunk=10)

    assert calls == []                    # nothing computed when the generator is created
    assert next(it) == "emb:p0"
    assert calls == [10]                  # only the first chunk computed
    for _ in range(9):
        next(it)
    assert calls == [10]                  # no further computation until the chunk is consumed
    assert next(it) == "emb:p10"
    assert calls == [10, 10]              # computed only on entering the next chunk
    assert len(list(it)) == 14            # the rest (including the final partial chunk of 5)
    assert calls == [10, 10, 5]


def test_batch_capture_splits_per_sample_like_single():
    """The batched block hook splits per sample and saves with the same subsampled positions and keys as the single version."""
    from diffusion_ao.activations.capture import BatchCaptureSession

    def _bare(cls):
        cap = cls.__new__(cls)
        cap.streams, cap.pool_img, cap.store_tokens = ["img", "txt"], 1, 4
        cap.do_cfg, cap.step_indices = True, [6]
        return cap

    b, n_img, n_txt, d = 3, 16, 10, 8
    hid = torch.randn(2 * b, n_img, d)   # CFG: uncond first -> cond in the second half
    enc = torch.randn(2 * b, n_txt, d)
    seeds = [11, 22, 33]
    batch = _bare(BatchCaptureSession)
    batch.begin_batch(txt_keeps=[[0, 1, 2, 3, 4, 5]] * b, token_seeds=seeds)
    batch._step = 6  # inside the transformer call at denoising step 6
    batch._make_block_hook(14)(None, None, (enc, hid))

    for i in range(b):
        single = _bare(CaptureSession)
        single.begin_sample(txt_keep=[0, 1, 2, 3, 4, 5], token_seed=seeds[i])
        single._step = 6
        single._make_block_hook(14)(None, None, (enc[[i, b + i]], hid[[i, b + i]]))
        assert batch._acts_b[i].keys() == single._acts.keys() == {"img_l14_t6", "txt_l14_t6"}
        for k in single._acts:
            assert torch.equal(batch._acts_b[i][k], single._acts[k])
        assert batch.batch_token_indices(i) == single.token_indices()


def test_capture_x0_previews_selection():
    from diffusion_ao.config import CaptureConfig

    held, train, nosplit = {"split": "heldout"}, {"split": "train"}, {}
    assert all(CaptureConfig().wants_x0_preview(p) for p in (held, train, nosplit))  # default: previews for all
    c = CaptureConfig(x0_previews="heldout")
    assert c.wants_x0_preview(held) and not c.wants_x0_preview(train)
    assert not c.wants_x0_preview(nosplit)
    assert not CaptureConfig(x0_previews="none").wants_x0_preview(held)
    import pytest
    with pytest.raises(ValueError):
        CaptureConfig(x0_previews="train")


def test_manifest_tail_reads_only_new_complete_lines(tmp_path):
    from diffusion_ao.dataset.cache_io import ManifestTail, activation_dir

    d = activation_dir(tmp_path)
    d.mkdir(parents=True)
    tail = ManifestTail(tmp_path)
    assert tail.poll() == []
    (d / "manifest.jsonl").write_text('{"id": "a"}\n{"id": "b"}\n{"id": "c"', encoding="utf-8")
    assert [r["id"] for r in tail.poll()] == ["a", "b"]       # partially written lines are not read
    with open(d / "manifest.jsonl", "a", encoding="utf-8") as f:
        f.write('}\n')
    (d / "manifest.w2.jsonl").write_text('{"id": "d"}\n', encoding="utf-8")  # picks up newly added writers
    assert sorted(r["id"] for r in tail.poll()) == ["c", "d"]
    assert tail.poll() == []


def test_read_qa_merges_main_and_parts(tmp_path):
    from diffusion_ao.dataset.cache_io import qa_exists, qa_parts_dir, read_qa

    assert read_qa(tmp_path, "t1") == [] and not qa_exists(tmp_path, "t1")
    write_jsonl(qa_parts_dir(tmp_path, "t1") / "b.jsonl", [{"id": 3}])
    assert qa_exists(tmp_path, "t1")
    write_jsonl(tmp_path / "t1.jsonl", [{"id": 1}])
    write_jsonl(qa_parts_dir(tmp_path, "t1") / "a.jsonl", [{"id": 2}])
    assert [r["id"] for r in read_qa(tmp_path, "t1")] == [1, 2, 3]
