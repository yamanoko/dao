"""Retry helpers that absorb transient I/O failures on network storage.

On FUSE-mounted object storage (e.g. gcsfuse), file creation from long-running processes
occasionally fails with ENOENT (parent directory not found) even though the directory exists
and other processes can create the same path: metadata resolution fails transiently
(more likely in directories with tens of thousands of files).

Reads and writes are wrapped here so that a single glitch does not kill hours of training or
caching. Genuine missing paths or permission errors on local disk raise the same exception
after the retries, so behavior there is unchanged.
"""
from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Callable, TypeVar

logger = logging.getLogger(__name__)

RETRIES = 6          # waits 0.5 + 1 + 2 + 4 + 8 s (15.5 s total); 3 retries (1.5 s) were too few for multi-day runs
BACKOFF_SEC = 0.5

T = TypeVar("T")


def retry_io(op: Callable[[], T], what: str) -> T:
    """Retry with exponential backoff on (transient) I/O errors."""
    for attempt in range(RETRIES):
        try:
            return op()
        except OSError as e:
            if attempt == RETRIES - 1:
                raise
            wait = BACKOFF_SEC * (2 ** attempt)
            logger.warning("I/O failed, retrying %d/%d (in %.1fs): %s: %s",
                           attempt + 1, RETRIES - 1, wait, what, e)
            time.sleep(wait)
    raise AssertionError("unreachable")


def retry_write(op: Callable[[], T], path: str | Path) -> T:
    """Retry transient file-creation failures, re-creating the parent directory first.

    The ENOENT means "parent directory not found", so the parent is mkdir'ed again before
    retrying to make the FUSE layer re-resolve the directory.
    """
    parent = Path(path).parent

    def _attempt() -> T:
        try:
            return op()
        except FileNotFoundError:
            try:
                parent.mkdir(parents=True, exist_ok=True)
            except OSError:
                pass  # failure to re-create the parent (e.g. FileExistsError on FUSE) is left to the next attempt
            raise

    return retry_io(_attempt, str(path))


def retry_mkdir(path: str | Path) -> None:
    """Retry directory creation (e.g. run dirs that all later writes depend on).

    On FUSE storage, mkdir(exist_ok=True) on an existing directory can raise FileExistsError
    when the subsequent is_dir check fails transiently. This is retried as an OSError too.
    """
    p = Path(path)
    retry_io(lambda: p.mkdir(parents=True, exist_ok=True), str(p))
