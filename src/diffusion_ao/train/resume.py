"""Epoch-based training and resumption for 50 (`train/trainer.py`).

- `EpochSampler`: a no-duplicate sampler that builds one permutation of the training examples per
  epoch (deterministic in seed and epoch number) and chains epochs. It can start at the `start`-th
  item, so resuming does not need to load the activations of skipped examples.
- Resume state (weights + optimizer / scheduler / RNG / step) is written alternately to
  `checkpoints/resume_{a,b}/`, and the finished slot name is written last to
  `checkpoints/resume_latest.txt`. This avoids directory renames (unreliable on FUSE-mounted storage),
  and the previous slot survives a crash during saving.
"""
from __future__ import annotations

import logging
import random
import time
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Sampler

from ..io_retry import retry_mkdir, retry_write

logger = logging.getLogger(__name__)

RESUME_SLOTS = ("resume_a", "resume_b")
RESUME_POINTER = "resume_latest.txt"
TRAIN_STATE_FILE = "train_state.pt"


def epoch_permutation(n: int, seed: int, epoch: int) -> np.ndarray:
    return np.random.default_rng([int(seed), int(epoch)]).permutation(int(n))


class EpochSampler(Sampler[int]):
    """Index sequence chaining per-epoch permutations (`n x epochs` items in total). Starts at the `start`-th item."""

    def __init__(self, n: int, seed: int, epochs: float, start: int = 0) -> None:
        if n < 1 or epochs <= 0:
            raise ValueError("n must be >= 1 and epochs positive")
        self.n, self.seed, self.epochs = int(n), int(seed), float(epochs)
        self.total = int(self.n * self.epochs)
        self.start = int(start)

    def __iter__(self) -> Iterator[int]:
        pos = self.start
        while pos < self.total:
            epoch, off = divmod(pos, self.n)
            perm = epoch_permutation(self.n, self.seed, epoch)
            for i in perm[off: min(self.n, off + self.total - pos)]:
                yield int(i)
            pos = (epoch + 1) * self.n

    def __len__(self) -> int:
        return max(0, self.total - self.start)


def steps_for_epochs(n_examples: int, epochs: float, effective_batch: int) -> int:
    """Number of optimizer steps for `epochs` passes (a trailing partial batch is dropped, like drop_last)."""
    return max(1, int(n_examples * float(epochs)) // int(effective_batch))


def epoch_boundary_steps(n_examples: int, epochs: float, effective_batch: int) -> dict[int, int]:
    """{step: completed epoch number}. The step containing the last example of epoch k (total steps for the last epoch)."""
    total = steps_for_epochs(n_examples, epochs, effective_batch)
    out = {}
    for k in range(1, int(epochs) + 1):
        out[min(total, -(-k * n_examples // effective_batch))] = k
    return out


def rng_state() -> dict:
    state = {"python": random.getstate(), "numpy": np.random.get_state(),
             "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def set_rng_state(state: dict) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if torch.cuda.is_available() and "cuda" in state:
        torch.cuda.set_rng_state_all(state["cuda"])


def next_slot(checkpoints_dir: Path) -> str:
    """The slot to write next (the one that was not written last)."""
    latest = read_pointer(checkpoints_dir)
    return RESUME_SLOTS[1] if latest == RESUME_SLOTS[0] else RESUME_SLOTS[0]


def read_pointer(checkpoints_dir: Path) -> str | None:
    p = Path(checkpoints_dir) / RESUME_POINTER
    try:
        name = p.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    return name if name in RESUME_SLOTS else None


def save_resume_state(checkpoints_dir: Path, slot: str, **state) -> None:
    """Write train_state.pt to the slot (the caller writes weights to the same slot first), then update the pointer."""
    slot_dir = Path(checkpoints_dir) / slot
    retry_mkdir(slot_dir)
    path = slot_dir / TRAIN_STATE_FILE
    retry_write(lambda: torch.save({**state, "saved_at": time.time()}, path), path)
    pointer = Path(checkpoints_dir) / RESUME_POINTER
    retry_write(lambda: pointer.write_text(f"{slot}\n", encoding="utf-8"), pointer)


def find_resume_state(run_dir: str | Path) -> tuple[dict, Path] | None:
    """Latest resume state in the run dir as (state, weights dir). None if absent.

    Prefers the slot the pointer refers to, falling back to the other slot if it is unreadable
    (crash right before the pointer update).
    """
    ckpt = Path(run_dir) / "checkpoints"
    first = read_pointer(ckpt)
    order = [first] + [s for s in RESUME_SLOTS if s != first] if first else list(RESUME_SLOTS)
    found = []
    for slot in order:
        path = ckpt / slot / TRAIN_STATE_FILE
        if not path.exists() or not (ckpt / slot / "oracle_config.json").exists():
            continue
        try:
            state = torch.load(path, map_location="cpu", weights_only=False)
        except Exception as e:  # partially written
            logger.warning("cannot read resume state (%s): %s", e, path)
            continue
        found.append((state, ckpt / slot))
        if slot == first:
            break
    if not found:
        return None
    return max(found, key=lambda x: x[0].get("step", -1))


def records_fingerprint(records: list[dict]) -> str:
    """Hash of the sequence of training record ids (checks that resuming uses the same dataset)."""
    import hashlib
    h = hashlib.sha256()
    for r in records:
        h.update(str(r.get("id", "")).encode())
        h.update(b"\n")
    return h.hexdigest()

