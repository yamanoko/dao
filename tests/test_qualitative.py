"""Tests for generating qualitative eval samples (the comparison documents under qualitative/)."""
from __future__ import annotations

from diffusion_ao.eval.qualitative import collapse_placeholders, write_qualitative_samples


def _rows(n_qa: int = 4, steps=(2, 6), layers=(14,), streams=("img",)) -> list[dict]:
    rows = []
    for i in range(n_qa):
        for step in steps:
            for layer in layers:
                for stream in streams:
                    base = {
                        "qa_id": f"qa{i}", "prompt_id": f"p{i}",
                        "task": "t1" if i % 2 else "t2",
                        "kind": "color", "stream": stream, "layer": layer, "step": step,
                        "sigma": 0.5,
                        "question": "What color is the cube?",
                        "input_text": f"Diffusion activations ..., img stream:<act×8> \nQ{i}",
                        "prompt": f"a red cube number {i}", "image": f"images/p{i}.png",
                        "x0_preview": f"x0_previews/p{i}_t{step}.jpg",
                        "gold_free": "red",
                    }
                    for variant, pred in (("oracle", "red"), ("no_act", "blue"),
                                          ("shuffled", "green")):
                        rows.append({**base, "variant": variant, "pred": pred})
    return rows


def _doc(path, name: str) -> str:
    return (path.parent / name).read_text(encoding="utf-8")


def test_collapse_placeholders():
    text = "img stream: ? ? ? \ntxt stream: ? ?\nquestion?"
    out = collapse_placeholders(text)
    assert "<act×3>" in out and "<act×2>" in out
    assert " ?" not in out.replace("question?", "")
    # a lone question mark (not a placeholder) may be collapsed, but the question text remains
    assert "question" in out


def test_samples_md_contains_input_gold_pred_and_images(tmp_path):
    data_root = tmp_path / "data"
    (data_root / "images").mkdir(parents=True)
    (data_root / "x0_previews").mkdir(parents=True)
    for i in range(4):
        (data_root / "images" / f"p{i}.png").write_bytes(b"png")
        for step in (2, 6):
            (data_root / "x0_previews" / f"p{i}_t{step}.jpg").write_bytes(b"jpg")

    out = tmp_path / "run" / "qualitative"
    path = write_qualitative_samples(_rows(), out, data_root, n_samples=4)
    assert path is not None and path.name == "samples.md"
    text = _doc(path, "by_qa.md")

    assert "a red cube number" in text            # image generation prompt
    assert "<act×8>" in text                      # input text to the model
    assert "**Gold label**: red" in text           # label
    for variant in ("oracle", "no_act", "shuffled"):
        assert f"| {variant} |" in text           # model output per variant
    assert "![x0](images/" in text and "![final](images/" in text
    # images are copied under the run dir and referenced by relative paths
    copied = sorted(p.name for p in (out / "images").iterdir())
    assert copied and all((out / "images" / c).exists() for c in copied)


def test_index_links_each_comparison_doc(tmp_path):
    """samples.md is an index to the per-axis comparison documents."""
    rows = _rows(n_qa=4, steps=(2, 6), layers=(8, 14), streams=("img", "txt"))
    path = write_qualitative_samples(rows, tmp_path / "q", tmp_path, n_samples=8)
    index = path.read_text(encoding="utf-8")
    for name in ("by_qa.md", "by_step.md", "by_layer.md", "by_stream.md"):
        assert f"[{name}]({name})" in index
        assert (path.parent / name).exists()


def test_by_qa_varies_sample_under_fixed_condition(tmp_path):
    """by_qa.md: fixes task/step/layer/stream and varies qa_id."""
    path = write_qualitative_samples(_rows(n_qa=4), tmp_path / "q", tmp_path, n_samples=4)
    text = _doc(path, "by_qa.md")
    assert len({f"qa{i}" for i in range(4) if f"qa{i}" in text}) == 4  # all 4 samples appear
    for task in ("task=t1", "task=t2"):
        assert task in text
    # fixed axes show a single value (step: representative value only)
    assert text.count("\n### ") == 4
    assert "step=6" in text and "step=2" not in text


def test_by_step_varies_step_for_fixed_sample(tmp_path):
    """by_step.md: fixes qa_id and varies task and step."""
    rows = _rows(n_qa=2, steps=(2, 6, 9))
    path = write_qualitative_samples(rows, tmp_path / "q", tmp_path, n_samples=6)
    text = _doc(path, "by_step.md")
    assert text.count("\n### ") == 6                       # 2 samples x 3 steps
    for step in ("step=2", "step=6", "step=9"):
        assert step in text
    assert "| step | gold |" in text                       # comparison table


def test_by_layer_and_by_stream_only_when_multiple_values(tmp_path):
    single = write_qualitative_samples(_rows(n_qa=2), tmp_path / "single", tmp_path, n_samples=4)
    assert not (single.parent / "by_layer.md").exists()
    assert not (single.parent / "by_stream.md").exists()

    rows = _rows(n_qa=2, steps=(2,), layers=(8, 14, 20), streams=("both", "img"))
    multi = write_qualitative_samples(rows, tmp_path / "multi", tmp_path, n_samples=6)
    layer_doc = _doc(multi, "by_layer.md")
    assert layer_doc.count("\n### ") == 6                  # 2 samples x 3 layers
    for layer in ("layer=8", "layer=14", "layer=20"):
        assert layer in layer_doc
    stream_doc = _doc(multi, "by_stream.md")
    assert stream_doc.count("\n### ") == 4                 # 2 samples x 2 streams
    assert "stream=both" in stream_doc and "stream=img" in stream_doc


def test_comparison_sets_are_not_truncated_midway(tmp_path):
    """Comparison sets that do not fit are dropped whole (a set cut midway along its axis is not a comparison)."""
    rows = _rows(n_qa=3, steps=(2, 6, 9))
    path = write_qualitative_samples(rows, tmp_path / "q", tmp_path, n_samples=5)
    text = _doc(path, "by_step.md")
    assert text.count("\n### ") == 3                       # only one 3-step set (does not fit in 5)


def test_judge_and_x0_vlm_rows_merged(tmp_path):
    rows = _rows(n_qa=1, steps=(2,))
    for r in rows:
        r["judge_correct"] = r["variant"] == "oracle"
    # x0_vlm has no stream/layer (image baseline) but appears on the same QA page
    rows.append({"qa_id": "qa0", "step": 2, "task": "t2", "variant": "x0_vlm",
                 "question": "What color is the cube?", "gold_free": "red",
                 "pred": "reddish", "judge_correct": True})
    path = write_qualitative_samples(rows, tmp_path / "q", tmp_path, n_samples=5)
    text = _doc(path, "by_qa.md")
    assert "| x0_vlm | reddish | ○ |" in text
    assert "| oracle | red | ○ |" in text
    assert "| no_act | blue | × |" in text
    # the summary table is comparison axis x variant, listing judged output summaries
    assert "| qa_id | gold | oracle | no_act | shuffled | x0_vlm |" in text
    assert "| qa0 (color) | red | ○ red | × blue | × green | ○ reddish |" in text


def test_no_rows_or_zero_samples_returns_none(tmp_path):
    assert write_qualitative_samples([], tmp_path / "q", tmp_path, n_samples=4) is None
    assert write_qualitative_samples(_rows(), tmp_path / "q", tmp_path, n_samples=0) is None
    assert not (tmp_path / "q").exists()


def test_evaluate_combos_records_input_and_images(tmp_path):
    """Eval rows carry the model input text, label, generated images and model output."""
    from test_dataset_and_x0 import _make_fake_cache
    from test_oracle_end_to_end import _tiny_oracle

    from diffusion_ao.dataset.build import build_dataset
    from diffusion_ao.eval.run_eval import evaluate_combos

    _make_fake_cache(tmp_path)
    splits, _ = build_dataset(tmp_path)
    oracle = _tiny_oracle()
    oracle.eval()

    rows = evaluate_combos(
        oracle, splits["train"], tmp_path, [("img", 14, 6)],
        variants=["oracle", "no_act", "shuffled"],
        batch_size=4, max_new_tokens=2, device="cpu",
    )
    assert rows
    r = rows[0]
    assert r["input_text"].count("<act×16>") == 1        # model input (activations collapsed)
    assert r["question"] in r["input_text"]
    assert r["gold_free"] and isinstance(r["pred"], str)  # label and model output
    assert r["prompt"].startswith("a doctor number")      # input to the image generation model
    assert r["image"] == f"images/{r['prompt_id']}.png"   # generated image
    assert r["x0_preview"] == f"x0_previews/{r['prompt_id']}_t6.jpg"

    # the shuffled control records that its activations come from a different QA
    shuffled = [x for x in rows if x["variant"] == "shuffled"]
    assert shuffled and all(x["act_source_qa_id"] != x["qa_id"] for x in shuffled)

    path = write_qualitative_samples(rows, tmp_path / "q", tmp_path, n_samples=2)
    assert path is not None and "<act×16>" in _doc(path, "by_qa.md")


def test_images_are_downscaled_copies(tmp_path):
    """Images are downscaled to JPEG with a 512px long side and copied into the run dir (keeps it portable)."""
    from PIL import Image

    data_root = tmp_path / "data"
    (data_root / "images").mkdir(parents=True)
    (data_root / "x0_previews").mkdir(parents=True)
    for i in range(4):
        Image.new("RGB", (1024, 1024), (200, 30, 30)).save(data_root / "images" / f"p{i}.png")
        for step in (2, 6):
            Image.new("RGB", (1024, 1024), (30, 30, 200)).save(
                data_root / "x0_previews" / f"p{i}_t{step}.jpg")

    out = tmp_path / "run" / "qualitative"
    write_qualitative_samples(_rows(), out, data_root, n_samples=4)
    copied = list((out / "images").iterdir())
    assert copied and all(p.suffix == ".jpg" for p in copied)
    for p in copied:
        with Image.open(p) as im:
            assert max(im.size) <= 512


def test_negative_n_samples_writes_all_groups(tmp_path):
    """-1 writes all eval samples (as specified in the config comment); 0 still disables."""
    rows = _rows(n_qa=3, steps=(2, 6))
    n_groups = len({(r["qa_id"], r["stream"], r["layer"], r["step"]) for r in rows})
    path = write_qualitative_samples(rows, tmp_path / "all", tmp_path, n_samples=-1)
    assert _doc(path, "by_step.md").count("\n### ") == n_groups == 6
    assert write_qualitative_samples(rows, tmp_path / "off", tmp_path, n_samples=0) is None
