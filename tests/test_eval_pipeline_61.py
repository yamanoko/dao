"""Wiring tests for 61 (baseline VLM + LLM judge + aggregation); API and local VLM are stubbed."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from diffusion_ao.api.clients import ChatResponse
from diffusion_ao.dataset.cache_io import write_jsonl

REPO = Path(__file__).resolve().parents[1]


class FakeClient:
    """Stub recording generate_many calls and their desc (API VLM / LLM judge)."""

    created: list["FakeClient"] = []

    def __init__(self, provider: str, model: str) -> None:
        self.provider, self.model = provider, model
        self.calls: list[str] = []
        FakeClient.created.append(self)

    def generate_many(self, requests, max_concurrency=8, desc="api"):
        self.calls.append(desc)
        out = []
        for r in requests:
            if r.get("schema"):  # judge (structured output)
                out.append(ChatResponse(text='{"correct": true}', parsed={"correct": True}))
            else:  # VLM-VQA (free-form answer)
                out.append(ChatResponse(text="black"))
        return out

    def usage_summary(self):
        return {"input_tokens": 1, "output_tokens": 1}


class FakeLocalVlm:
    """Stub for the local VLM answerer (does not load a model)."""

    created: list["FakeLocalVlm"] = []

    def __init__(self, model_id: str, **kwargs) -> None:
        self.model_id = self.model = model_id
        self.kwargs = kwargs
        self.calls: list[str] = []
        self.closed = False
        FakeLocalVlm.created.append(self)

    def generate_many(self, requests, max_concurrency=8, desc="local"):
        self.calls.append(desc)
        return [ChatResponse(text="dark") for _ in requests]

    def usage_summary(self):
        return {"requests": 1}

    def close(self):
        self.closed = True


def _load_script():
    spec = importlib.util.spec_from_file_location(
        "eval61", REPO / "scripts" / "61_eval_baseline_vlm.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _setup(tmp_path, extra_cfg: dict | None = None) -> tuple[Path, Path]:
    """Prepare a config and an eval run dir like 60's."""
    cfg = tmp_path / "cfg.yaml"
    body = {
        "run_name": "t", "paths": {"root": str(tmp_path)},
        "api": {"provider": "gemini"},
        "eval": {"judge_provider": "openai", "qualitative_samples": 2},
    }
    for k, v in (extra_cfg or {}).items():
        body.setdefault(k, {}).update(v)
    cfg.write_text(json.dumps(body), encoding="utf-8")  # JSON is a subset of YAML

    data_root = tmp_path / "data"
    (data_root / "x0_previews").mkdir(parents=True)
    (data_root / "x0_previews" / "p0_t6.jpg").write_bytes(b"jpg")
    eval_run = tmp_path / "eval_run"
    eval_run.mkdir()
    base = {"prompt_id": "p0", "task": "t2", "stream": "img",
            "layer": 14, "step": 6, "sigma": 0.5, "question": "What color?",
            "input_text": "img stream:<act×8> \nWhat color?", "prompt": "a doctor",
            "image": "images/p0.png", "x0_preview": "x0_previews/p0_t6.jpg",
            "gold_free": "black"}
    # include both template (with q_id) and specific QA (aggregation splits by method)
    methods = [{"qa_id": "qa0", "kind": "unspecified_attribute", "method": "specific",
                "q_id": None},
               {"qa_id": "qa1", "kind": "template", "method": "template",
                "q_id": "subject_color"}]
    write_jsonl(eval_run / "predictions.jsonl",
                [{**base, **m, "variant": v, "pred": "black"}
                 for m in methods for v in ("oracle", "no_act", "shuffled")])
    write_jsonl(eval_run / "x0_baseline_inputs.jsonl",
                [{**m, "step": 6, "image": "x0_previews/p0_t6.jpg",
                  "question": "What color?", "gold_free": "black", "task": "t2"}
                 for m in methods])
    return cfg, eval_run


def _run(mod, monkeypatch, argv: list[str]) -> list[FakeClient]:
    FakeClient.created.clear()
    FakeLocalVlm.created.clear()
    monkeypatch.setattr(mod, "create_client",
                        lambda provider, model, **kw: FakeClient(provider, model))
    monkeypatch.setattr(mod, "LocalVlm", FakeLocalVlm)
    monkeypatch.setattr(mod, "configure_hf", lambda **kw: None)   # do not touch env vars
    monkeypatch.setattr("sys.argv", ["61_eval_baseline_vlm.py", *argv])
    mod.main()
    return FakeClient.created


def _rows(run_dir: Path, name: str) -> list[dict]:
    return [json.loads(l) for l in
            (run_dir / name).read_text(encoding="utf-8").splitlines()]


def test_local_and_api_vlm_both_run_and_judge_uses_configured_provider(tmp_path, monkeypatch):
    """By default both local (same scale as the AO) and api (reference) run; judging goes to eval.judge_provider."""
    mod = _load_script()
    cfg, eval_run = _setup(tmp_path)
    clients = _run(mod, monkeypatch, ["--config", str(cfg), "--eval-run", str(eval_run)])

    assert [c.provider for c in clients] == ["gemini", "openai"]
    vlm, judge = clients
    assert vlm.calls == [f"x0 VLM-VQA (api: {vlm.model})"]   # on the API side only the VLM sees images
    assert judge.calls == ["LLM judge (openai)"]              # judging only on the judge side
    # the local VLM is resolved from the decoder (default Llama-3.1-8B) via the mapping and freed after inference
    (local,) = FakeLocalVlm.created
    assert local.model_id == "meta-llama/Llama-3.2-11B-Vision-Instruct"
    assert local.calls == [f"x0 VLM-VQA (local: {local.model_id})"] and local.closed
    assert local.kwargs["max_new_tokens"] == 64 and local.kwargs["batch_size"] == 8
    assert local.kwargs["cache_dir"] == str(tmp_path / "data" / "api_cache")

    run_dir = next((tmp_path / "results").iterdir())
    judged = _rows(run_dir, "predictions_judged.jsonl")
    assert all(r["judge_correct"] is True for r in judged)
    baseline = _rows(run_dir, "x0_baseline_predictions.jsonl")
    # 2 methods x 2 answerers, distinguished by variant; each row records which model answered
    assert sorted((r["variant"], r["qa_id"]) for r in baseline) == [
        ("x0_vlm", "qa0"), ("x0_vlm", "qa1"), ("x0_vlm_api", "qa0"), ("x0_vlm_api", "qa1")]
    assert {r["vlm_model"] for r in baseline if r["variant"] == "x0_vlm"} == {local.model_id}
    assert {r["pred"] for r in baseline if r["variant"] == "x0_vlm"} == {"dark"}
    assert {r["pred"] for r in baseline if r["variant"] == "x0_vlm_api"} == {"black"}
    assert all(r["judge_correct"] is True for r in baseline)

    assert (run_dir / "qualitative" / "samples.md").exists()
    summary = (run_dir / "summary.md").read_text(encoding="utf-8")
    assert "judge_provider" in summary and "openai" in summary
    assert "x0_vlm_local_model" in summary and local.model_id in summary
    assert "x0_vlm_api_model" in summary
    # both answerers appear in the same accuracy table
    assert "| x0_vlm |" in summary and "| x0_vlm_api |" in summary
    # a table and crossover plot per method (template / specific)
    assert "T2 / template /" in summary and "T2 / specific /" in summary
    assert (run_dir / "plots" / "crossover_heldout_t2_template.png").exists()
    assert (run_dir / "plots" / "crossover_heldout_t2_specific.png").exists()
    # the template method also gets a per-q_id accuracy table (with the no_act baseline)
    assert "template method per-question accuracy" in summary and "subject_color" in summary


def test_cli_overrides_judge_provider(tmp_path, monkeypatch):
    mod = _load_script()
    cfg, eval_run = _setup(tmp_path)
    clients = _run(mod, monkeypatch, ["--config", str(cfg), "--eval-run", str(eval_run),
                                      "--judge-provider", "gemini"])
    # if VLM and judge share a provider, one client is reused (single cache and usage count)
    assert [c.provider for c in clients] == ["gemini"]
    assert clients[0].calls == [f"x0 VLM-VQA (api: {clients[0].model})", "LLM judge (gemini)"]


def test_local_only_with_skip_judge_needs_no_api_client(tmp_path, monkeypatch):
    """`--x0-vlm local --skip-judge` creates no API client (GPU-only sanity check)."""
    mod = _load_script()
    cfg, eval_run = _setup(tmp_path)
    clients = _run(mod, monkeypatch, ["--config", str(cfg), "--eval-run", str(eval_run),
                                      "--x0-vlm", "local", "--skip-judge",
                                      "--vlm-model", "Qwen/Qwen2.5-VL-7B-Instruct",
                                      "--vlm-batch-size", "3", "--device", "cpu"])
    assert clients == []
    (local,) = FakeLocalVlm.created
    assert local.model_id == "Qwen/Qwen2.5-VL-7B-Instruct"     # explicit CLI value overrides the mapping
    assert local.kwargs["batch_size"] == 3 and local.kwargs["device"] == "cpu"
    run_dir = next((tmp_path / "results").iterdir())
    baseline = _rows(run_dir, "x0_baseline_predictions.jsonl")
    assert {r["variant"] for r in baseline} == {"x0_vlm"}
    assert all("judge_correct" not in r for r in baseline)
    summary = (run_dir / "summary.md").read_text(encoding="utf-8")
    assert "skipped (--skip-judge)" in summary and "x0_vlm_api_model" in summary


def test_api_only_backend_from_config(tmp_path, monkeypatch):
    """Disabling local in the config runs only the API VLM."""
    mod = _load_script()
    cfg, eval_run = _setup(tmp_path, {"eval": {"x0_vlm": {"local": {"enabled": False}}}})
    clients = _run(mod, monkeypatch, ["--config", str(cfg), "--eval-run", str(eval_run)])
    assert FakeLocalVlm.created == []
    assert [c.provider for c in clients] == ["gemini", "openai"]
    run_dir = next((tmp_path / "results").iterdir())
    assert {r["variant"] for r in _rows(run_dir, "x0_baseline_predictions.jsonl")} \
        == {"x0_vlm_api"}


def test_x0_vlm_none_only_judges_predictions(tmp_path, monkeypatch):
    mod = _load_script()
    cfg, eval_run = _setup(tmp_path)
    clients = _run(mod, monkeypatch, ["--config", str(cfg), "--eval-run", str(eval_run),
                                      "--x0-vlm", "none"])
    assert FakeLocalVlm.created == []
    assert [c.provider for c in clients] == ["openai"]     # judge only
    run_dir = next((tmp_path / "results").iterdir())
    assert _rows(run_dir, "x0_baseline_predictions.jsonl") == []
    assert len(_rows(run_dir, "predictions_judged.jsonl")) == 6


def test_unknown_decoder_without_mapping_exits_before_any_client(tmp_path, monkeypatch):
    """A decoder missing from the mapping aborts before any API cost or GPU allocation (no silent fallback to the API)."""
    mod = _load_script()
    cfg, eval_run = _setup(tmp_path, {"training": {"decoder_model_id": "foo/unknown-9B"}})
    with pytest.raises(SystemExit) as e:
        _run(mod, monkeypatch, ["--config", str(cfg), "--eval-run", str(eval_run)])
    assert "eval.x0_vlm.local.model_id" in str(e.value)
    assert FakeClient.created == [] and FakeLocalVlm.created == []


def test_unknown_backend_is_rejected(tmp_path, monkeypatch):
    mod = _load_script()
    cfg, eval_run = _setup(tmp_path)
    with pytest.raises(SystemExit):
        _run(mod, monkeypatch, ["--config", str(cfg), "--eval-run", str(eval_run),
                                "--x0-vlm", "remote"])
    assert FakeClient.created == [] and FakeLocalVlm.created == []


def test_methods_filter_limits_scoring_to_one_method(tmp_path, monkeypatch):
    """--methods specific runs only specific QA without re-submitting already-judged template rows."""
    mod = _load_script()
    cfg, eval_run = _setup(tmp_path)
    _run(mod, monkeypatch, ["--config", str(cfg), "--eval-run", str(eval_run),
                            "--splits", "heldout", "--methods", "specific"])

    run_dir = next((tmp_path / "results").iterdir())
    judged = _rows(run_dir, "predictions_judged.jsonl")
    assert {r["method"] for r in judged} == {"specific"}
    assert len(judged) == 3  # only oracle / no_act / shuffled for one method
    summary = (run_dir / "summary.md").read_text(encoding="utf-8")
    assert "T2 / specific /" in summary and "T2 / template /" not in summary


def test_multiple_eval_runs_are_merged_and_deduped(tmp_path, monkeypatch):
    """Eval runs done per method can be merged into one summary (duplicate rows counted once)."""
    mod = _load_script()
    cfg, eval_run = _setup(tmp_path)
    other = tmp_path / "eval_run_2"
    other.mkdir()
    for name in ("predictions.jsonl", "x0_baseline_inputs.jsonl"):
        (other / name).write_text((eval_run / name).read_text(encoding="utf-8"),
                                  encoding="utf-8")

    _run(mod, monkeypatch, ["--config", str(cfg),
                            "--eval-run", f"{eval_run},{other}"])
    run_dir = next((tmp_path / "results").iterdir())
    judged = _rows(run_dir, "predictions_judged.jsonl")
    assert len(judged) == 6  # 2 methods x 3 variants; identical (qa_id, variant, ...) are deduplicated
    assert len({(r["qa_id"], r["variant"]) for r in judged}) == 6
    # baseline inputs are also deduplicated by (qa_id, step)
    assert len(_rows(run_dir, "x0_baseline_predictions.jsonl")) == 4   # 2 items x 2 answerers
    summary = (run_dir / "summary.md").read_text(encoding="utf-8")
    assert "T2 / specific /" in summary and "T2 / template /" in summary


def test_empty_selection_exits_before_calling_the_api(tmp_path, monkeypatch):
    mod = _load_script()
    cfg, eval_run = _setup(tmp_path)
    with pytest.raises(SystemExit):
        _run(mod, monkeypatch, ["--config", str(cfg), "--eval-run", str(eval_run),
                                "--splits", "train"])
    assert all(c.calls == [] for c in FakeClient.created)
    assert FakeLocalVlm.created == []
