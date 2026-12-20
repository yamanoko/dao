"""Epoch training and resumption in 50 (train/resume.py, reporting.resume_metric)."""
from __future__ import annotations

import torch

from diffusion_ao.reporting import ExperimentRun
from diffusion_ao.train.resume import (
    EpochSampler,
    epoch_boundary_steps,
    find_resume_state,
    next_slot,
    save_resume_state,
    steps_for_epochs,
)


def test_epoch_sampler_covers_each_example_once_per_epoch_and_resumes():
    full = list(EpochSampler(10, seed=3, epochs=3))
    assert len(full) == 30
    for k in range(3):
        assert sorted(full[k * 10:(k + 1) * 10]) == list(range(10))
    assert full[:10] != full[10:20]                     # different permutation per epoch
    assert list(EpochSampler(10, seed=3, epochs=3, start=13)) == full[13:]   # same order when starting midway
    assert len(EpochSampler(10, seed=3, epochs=2.5)) == 25


def test_steps_and_epoch_boundaries():
    assert steps_for_epochs(160, 2, 16) == 20
    assert epoch_boundary_steps(160, 2, 16) == {10: 1, 20: 2}
    # not divisible: the last example of epoch 1 falls in step ceil(100/16)=7; total steps are floor(300/16)=18
    assert steps_for_epochs(100, 3, 16) == 18
    assert epoch_boundary_steps(100, 3, 16) == {7: 1, 13: 2, 18: 3}


def test_resume_slots_alternate_and_latest_is_found(tmp_path):
    ckpt = tmp_path / "checkpoints"
    assert find_resume_state(tmp_path) is None
    for step in (5, 10):
        slot = next_slot(ckpt)
        (ckpt / slot).mkdir(parents=True, exist_ok=True)
        (ckpt / slot / "oracle_config.json").write_text("{}")
        save_resume_state(ckpt, slot, step=step)
    state, weights = find_resume_state(tmp_path)
    assert state["step"] == 10 and weights.name == "resume_b"
    # even if the slot the pointer refers to is corrupted, resumption works from the other slot
    (ckpt / "resume_b" / "train_state.pt").write_bytes(b"broken")
    state, weights = find_resume_state(tmp_path)
    assert state["step"] == 5 and weights.name == "resume_a"
    assert isinstance(torch.load(ckpt / "resume_a" / "train_state.pt", weights_only=False), dict)


def test_resume_metric_drops_rows_after_resume_step(tmp_path):
    run = ExperimentRun("x", config={}, results_root=tmp_path)
    for step in (2, 4, 6, 8):
        run.log_metric({"step": step, "loss": step / 10})
    again = ExperimentRun("x", config={}, results_root=tmp_path, existing_dir=run.dir)
    kept = again.resume_metric("metrics.csv", 5)
    assert [r["step"] for r in kept] == ["2", "4"]
    again.log_metric({"step": 6, "loss": 0.5})
    lines = (run.dir / "metrics.csv").read_text().splitlines()
    assert lines == ["step,loss", "2,0.2", "4,0.4", "6,0.5"]


def test_append_manifest_many_writes_once_and_segments_are_read(tmp_path):
    from diffusion_ao.dataset.cache_io import ManifestTail, append_manifest_many, read_manifest
    append_manifest_many(tmp_path, [{"id": "a"}, {"id": "b"}], writer="shard0of2.h.T-000")
    append_manifest_many(tmp_path, [], writer="shard0of2.h.T-001")          # nothing is created when empty
    append_manifest_many(tmp_path, [{"id": "c"}], writer="shard0of2.h.T-001")
    assert set(read_manifest(tmp_path)) == {"a", "b", "c"}
    tail = ManifestTail(tmp_path)
    assert {r["id"] for r in tail.poll()} == {"a", "b", "c"}
    append_manifest_many(tmp_path, [{"id": "d"}], writer="shard0of2.h.T-002")   # new files are picked up too
    assert [r["id"] for r in tail.poll()] == ["d"]


def test_safetensors_io_error_is_retried(tmp_path, monkeypatch):
    """Transient safetensors I/O failures (not OSError) are also retried so that saving succeeds."""
    import torch
    from diffusion_ao import io_retry
    from diffusion_ao.dataset import cache_io

    monkeypatch.setattr(io_retry, "BACKOFF_SEC", 0.0)
    real = cache_io.save_file
    calls = {"n": 0}

    class FakeSafetensorError(Exception):
        pass

    def flaky(acts, path):
        calls["n"] += 1
        if calls["n"] == 1:
            raise FakeSafetensorError("Error while serializing: I/O error: No such file or directory (os error 2)")
        return real(acts, path)

    monkeypatch.setattr(cache_io, "save_file", flaky)
    path = cache_io.save_sample(tmp_path, "p0", {"img_l14_t6": torch.zeros(2, 3)}, {"sigmas": {}})
    assert path.exists() and calls["n"] == 2

    def broken(acts, path):
        raise FakeSafetensorError("Error while serializing: something else")

    monkeypatch.setattr(cache_io, "save_file", broken)
    import pytest
    with pytest.raises(FakeSafetensorError):     # non-I/O failures are not retried
        cache_io.save_sample(tmp_path, "p1", {"img_l14_t6": torch.zeros(2, 3)}, {"sigmas": {}})


def test_save_sample_retries_transient_mkdir_file_exists(tmp_path, monkeypatch):
    """Does not fail when mkdir on an existing directory raises a transient FileExistsError (seen on FUSE-mounted storage)."""
    import pathlib

    import torch

    from diffusion_ao import io_retry
    from diffusion_ao.dataset import cache_io

    monkeypatch.setattr(io_retry, "BACKOFF_SEC", 0.0)
    real_mkdir = pathlib.Path.mkdir
    calls = {"n": 0}

    def flaky_mkdir(self, *a, **k):
        if self.name == "activations" and calls["n"] == 0:
            calls["n"] += 1
            raise FileExistsError(17, "File exists", str(self))
        return real_mkdir(self, *a, **k)

    monkeypatch.setattr(pathlib.Path, "mkdir", flaky_mkdir)
    path = cache_io.save_sample(tmp_path, "p000001", {"img_l14_t6": torch.zeros(2)}, {"id": "p000001"})
    assert path.exists() and calls["n"] == 1


def test_manifest_tail_skips_transient_eio(tmp_path, monkeypatch):
    """A transient EIO while reading the manifest does not fail; the next poll reads from the same position."""
    import builtins
    import json

    from diffusion_ao.dataset import cache_io

    adir = tmp_path / "activations"
    adir.mkdir()
    (adir / "manifest.a.jsonl").write_text(json.dumps({"id": "p1"}) + "\n")
    tail = cache_io.ManifestTail(tmp_path)
    real_open = builtins.open
    state = {"fail": True}

    def flaky_open(path, *a, **k):
        if str(path).endswith("manifest.a.jsonl") and state["fail"]:
            state["fail"] = False
            raise OSError(5, "Input/output error")
        return real_open(path, *a, **k)

    monkeypatch.setattr(builtins, "open", flaky_open)
    assert tail.poll() == []
    assert [r["id"] for r in tail.poll()] == ["p1"]
