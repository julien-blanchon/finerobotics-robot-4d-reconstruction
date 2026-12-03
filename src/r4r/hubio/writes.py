"""Bucket writes through the API, batched, verified; never through the FUSE mount.

A FUSE write is a `.partial` upload + rename + lookups (several /api calls per file), it is
asynchronous (jobs had to `os.sync()` and wait 90 s, and still lost writes in a 403 window,
2026-12-02), and its cache counts against the pod's 50 GB disk (robocap's ~27 GB of meta copied
into the bucket evicted the job, 2026-12-03).

- `BucketWriter`: `put(local or bytes, remote)`; one `batch_bucket_files` call per `every_files`
  files or `every_s` seconds (`flush()`), then (`verify`) one `get_bucket_paths_info` call checks
  every file is there with its size; local files are deleted after a verified flush
  (`delete_local`). Use as a context manager: the last batch is flushed on exit.
- `bucket_exists()`: which of these bucket paths exist, one call per 500 (skip done work).
- `bucket_delete()`: one call per 1000 deletes."""

from __future__ import annotations

import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Self

from r4r.hubio import quota

if TYPE_CHECKING:
    from collections.abc import Iterable


class UploadNotVisible(RuntimeError):
    """A flushed file is missing (or has another size) in the bucket right after the batch."""


class BucketWriter:
    def __init__(self, bucket: str, every_files: int = 100, every_s: float = 120.0, verify: bool = True,
                 delete_local: bool = False, hub: Any = None) -> None:  # fmt: skip
        from huggingface_hub import HfApi

        self.bucket, self.every_files, self.every_s = bucket, every_files, every_s
        self.verify, self.delete_local = verify, delete_local
        self.hub = hub or HfApi()
        self.pending: list[tuple[Path | bytes, str]] = []
        self.last = time.monotonic()
        self.written = 0
        self.calls = 0

    def put(self, source: Path | str | bytes, remote: str) -> None:
        self.pending.append(
            (source if isinstance(source, bytes) else Path(source), remote.lstrip("/"))
        )
        if len(self.pending) >= self.every_files or time.monotonic() - self.last >= self.every_s:
            self.flush()

    def flush(self) -> int:
        """Upload the pending files in one call (retried on 429 / transient errors); returns how many."""
        if not self.pending:
            self.last = time.monotonic()
            return 0
        batch, self.pending = self.pending, []
        add = [(s if isinstance(s, bytes) else str(s), r) for s, r in batch]
        quota.call(
            lambda: self.hub.batch_bucket_files(self.bucket, add=add),
            f"bucket batch ({len(add)} files)",
        )
        self.calls += 1
        if self.verify:
            sizes = {r: len(s) if isinstance(s, bytes) else s.stat().st_size for s, r in batch}
            seen = {}
            names = list(sizes)
            for k in range(0, len(names), 500):
                infos = quota.call(lambda k=k: list(self.hub.get_bucket_paths_info(self.bucket, names[k : k + 500])),
                                   "bucket verify")  # fmt: skip
                seen |= {i.path: getattr(i, "size", None) for i in infos}
                self.calls += 1
            if bad := [r for r, n in sizes.items() if seen.get(r) != n]:
                raise UploadNotVisible(
                    f"{self.bucket}: {len(bad)} of {len(sizes)} files not in the bucket as written ({bad[:3]})"
                )
        if self.delete_local:
            for s, _ in batch:
                if isinstance(s, Path):
                    s.unlink(missing_ok=True)
        self.written += len(batch)
        self.last = time.monotonic()
        return len(batch)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, kind: object, value: object, tb: object) -> None:
        if kind is None:
            self.flush()


def bucket_exists(bucket: str, paths: Iterable[str], hub: Any = None) -> dict[str, int]:
    """{path: size} of the `paths` that exist in the bucket: one call per 500."""
    from huggingface_hub import HfApi

    hub = hub or HfApi()
    names = list(paths)
    found: dict[str, int] = {}
    for k in range(0, len(names), 500):
        infos = quota.call(
            lambda k=k: list(hub.get_bucket_paths_info(bucket, names[k : k + 500])),
            "bucket paths info",
        )
        found |= {i.path: getattr(i, "size", 0) for i in infos}
    return found


def bucket_delete(bucket: str, paths: Iterable[str], hub: Any = None, batch: int = 1000) -> int:
    from huggingface_hub import HfApi

    hub = hub or HfApi()
    names = list(paths)
    for k in range(0, len(names), batch):
        chunk = names[k : k + batch]
        quota.call(
            lambda chunk=chunk: hub.batch_bucket_files(bucket, delete=chunk), "bucket delete"
        )
    return len(names)
