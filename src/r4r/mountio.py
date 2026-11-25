"""File operations on the HF Jobs bucket mount (FUSE) that survive its drops: large assembles
died mid-read or mid-copy with `OSError: [Errno 107] Transport endpoint is not connected`
(sharpadex-n1-a1 copying `.parts` -> `data`, gr1-arms-and-waist rl-a1 in pyarrow's
`read_row_group`, agibot-world g2-cohort-01's assemble; 2026-11-25).

- `retry(fn, *args)`: `fn` again after a transient error (`transient`: errno 107, 5, 116, 11,
  104, or the same text from pyarrow, which loses the errno), with a backoff of 2, 4, 8 ... s;
  `fn` must open its files itself, so each attempt re-opens them.
- `copy(source, target)`: a streaming copy (read/write in 8 MiB blocks, never `sendfile`, which
  the mount drops on large files) to `.<name>.partial` beside the target, then renamed, so a
  stopped copy never leaves a short file under the final name; retried as a whole."""

from __future__ import annotations

import errno
import os
import time
from typing import TYPE_CHECKING, TypeVar

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

T = TypeVar("T")
TRANSIENT = {errno.ENOTCONN, errno.EIO, errno.ESTALE, errno.EAGAIN, errno.ECONNRESET}
MESSAGES = ("Transport endpoint is not connected", "Input/output error", "Stale file handle",
            "Resource temporarily unavailable", "Connection reset by peer")  # fmt: skip
TRIES = int(os.environ.get("R4R_MOUNT_TRIES", "6"))
BACKOFF = float(os.environ.get("R4R_MOUNT_BACKOFF", "2.0"))
BLOCK = 8 * 2**20


def transient(error: BaseException) -> bool:
    """Whether `error` is the mount dropping (worth another attempt), not a real failure."""

    if isinstance(error, OSError) and error.errno in TRANSIENT:
        return True
    return isinstance(error, OSError) and any(m in str(error) for m in MESSAGES)


def retry(fn: Callable[..., T], *args: object, tries: int = TRIES, what: str = "") -> T:
    for attempt in range(tries):
        try:
            return fn(*args)
        except OSError as error:
            if not transient(error) or attempt == tries - 1:
                raise
            wait = BACKOFF * 2**attempt
            print(f"mount: {what or getattr(fn, '__name__', fn)}: {error}; again in {wait:.0f} s",
                  flush=True)  # fmt: skip
            time.sleep(wait)
    raise AssertionError("unreachable")


def _copy_once(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(f".{target.name}.partial")
    with open(source, "rb") as reader, open(partial, "wb") as writer:
        while block := reader.read(BLOCK):
            writer.write(block)
    os.replace(partial, target)


def copy(source: Path, target: Path, tries: int = TRIES) -> None:
    retry(_copy_once, source, target, tries=tries, what=f"copy {source.name}")
