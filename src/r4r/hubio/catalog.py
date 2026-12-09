"""Viewer catalog writes (bucket `finerobotics/finerobotics-index`: `index/catalog.json` and
`index/catalog.json.gz`), under the coordinator's rule of 2026-12-02 20:55:

- every write holds `flock` on `/tmp/blanchon1/merge/catalog.lock` (`catalog_lock`; the same
  lock as `flock(1)` and the merge tools; node-local `/tmp`: catalog writers run on one login node);
- json and gz are re-read inside the lock, must agree, and are written from ONE serialisation;
- the format is compact: separators (',', ':'), ensure_ascii=True, no trailing newline, strict
  JSON (allow_nan=False); a byte round trip (bytes -> object -> bytes) is checked before the upload;
- both files go up in one `batch_bucket_files` call only when their hashes did not change since
  the read, and are read back and compared after.

`update_catalog(mutate)` does all of it: `mutate(catalog)` edits the object in place (or returns
a new one); returns a summary. Backups of the read bytes go under `work`."""

from __future__ import annotations

import contextlib
import datetime
import fcntl
import gzip
import json
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

from r4r.hubio import quota
from r4r.hubio.strict import strict_loads

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

BUCKET = "finerobotics/finerobotics-index"
JSON, GZ = "index/catalog.json", "index/catalog.json.gz"
LOCK = Path("/tmp/blanchon1/merge/catalog.lock")
WORK = Path("/tmp/blanchon1/hubio/catalog")
FORMAT = {"separators": (",", ":"), "ensure_ascii": True, "allow_nan": False}


class CatalogError(RuntimeError):
    pass


@contextlib.contextmanager
def catalog_lock(
    path: Path = LOCK, timeout_s: float = 3600.0, poll_s: float = 2.0
) -> Iterator[None]:
    """Hold an exclusive flock on `path` (waiting up to `timeout_s`)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        began = time.monotonic()
        while True:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() - began > timeout_s:
                    raise CatalogError(f"{path}: not acquired in {timeout_s:.0f} s") from None
                time.sleep(poll_s)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def serialize(catalog: Any) -> bytes:
    """The one catalog serialisation (compact, ASCII, strict, no trailing newline), round-trip checked."""
    data = json.dumps(catalog, **FORMAT).encode("ascii")
    back = strict_loads(data)
    if back != catalog or json.dumps(back, **FORMAT).encode("ascii") != data:
        raise CatalogError("catalog does not survive a byte round trip")
    return data


def pack(data: bytes) -> bytes:
    """The gz file from the json bytes (mtime 0: the same bytes for the same catalog)."""
    gz = gzip.compress(data, mtime=0)
    if gzip.decompress(gz) != data:
        raise CatalogError("gzip round trip differs")
    return gz


def _hashes(hub: Any, bucket: str) -> dict[str, tuple]:
    infos = quota.call(
        lambda: list(hub.get_bucket_paths_info(bucket, [JSON, GZ])), "catalog paths info"
    )
    return {i.path: (getattr(i, "xet_hash", None), i.size) for i in infos}


def _read(hub: Any, bucket: str, into: Path) -> tuple[bytes, bytes]:
    into.mkdir(parents=True, exist_ok=True)
    pairs = [(JSON, str(into / "catalog.json")), (GZ, str(into / "catalog.json.gz"))]
    quota.call(
        lambda: hub.download_bucket_files(bucket, pairs, raise_on_missing_files=True),
        "catalog read",
    )
    return (into / "catalog.json").read_bytes(), (into / "catalog.json.gz").read_bytes()


def update_catalog(mutate: Callable[[Any], Any], bucket: str = BUCKET, work: Path = WORK, lock: Path = LOCK,
                   dry_run: bool = False, hub: Any = None) -> dict:  # fmt: skip
    """Read, `mutate`, check and write the catalog under the lock (module doc)."""
    from huggingface_hub import HfApi

    hub = hub or HfApi()
    stamp = datetime.datetime.now(datetime.UTC).strftime("%Y%m%dT%H%M%S%f")
    with catalog_lock(lock):
        before = _hashes(hub, bucket)
        raw, gz = _read(hub, bucket, work / f"backup-{stamp}")
        catalog = strict_loads(raw)
        if strict_loads(gzip.decompress(gz)) != catalog:
            raise CatalogError(
                "catalog.json and catalog.json.gz differ before the edit: fix by hand"
            )
        compact = serialize(catalog) == raw
        out = mutate(catalog)
        catalog = catalog if out is None else out
        data = serialize(catalog)
        summary = {
            "changed": data != raw,
            "bytes": len(data),
            "was_compact": compact,
            "backup": str(work / f"backup-{stamp}"),
        }
        if dry_run or (data == raw and compact):
            return summary | {"written": False}
        if _hashes(hub, bucket) != before:
            raise CatalogError(
                "catalog changed since it was read (a writer outside the lock?): nothing written"
            )
        quota.call(
            lambda: hub.batch_bucket_files(bucket, add=[(data, JSON), (pack(data), GZ)]),
            "catalog write",
        )
        check_raw, check_gz = _read(hub, bucket, work / f"verify-{stamp}")
        if check_raw != data or gzip.decompress(check_gz) != data:
            raise CatalogError(
                "catalog read back differs from what was written: restore from the backup"
            )
    return summary | {"written": True}
