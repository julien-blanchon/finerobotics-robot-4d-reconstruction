"""Local copies of a root's data and video files, fetched in bulk ahead of the episodes that read
them (`r4r produce --by-shard` on HF Jobs, where the root is a lazy Hub mount).

On a lazy mount every decoder seek and row-group read is a remote round trip: the steps of a
shard (setup, reconstruct, cross-hand, check, frozen, QA) each read the same files again, and
an HF produce job waited on the mount for more than half its wall time (RealOmni: 23 s of
waiting per episode for 18 CPU-s). Read whole, the same files stream at 130 MB/s per thread
(~400 MB/s for 8 threads); so each shard's files are copied to local disk before its steps,
the next shard's while this one runs, and removed once no later shard needs them.

Disk: a shard's files are fetched up to `R4R_PREFETCH_GB`, and a file is not fetched when the
copy would leave less than `R4R_PREFETCH_RESERVE_GB` free on the folder's filesystem (on HF CPU
jobs the host's disk, shared with the other jobs there); files left out are read from the root.

`R4R_PREFETCH` names the local folder; unset, nothing is fetched and every read goes to the
root (`local` returns the path unchanged). `LeRobotTables.files` maps every data and video path
through `local`, so all readers (including subprocesses, which inherit the variable) read a
fetched copy once it is complete (copies are written under a temporary name, then renamed).
"""

from __future__ import annotations

import os
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

VARIABLE = "R4R_PREFETCH"
# Bytes fetched per shard at most (`R4R_PREFETCH_GB`): files past it are read from the root
LIMIT_GB = 8.0
# Free bytes a fetch leaves on the folder's filesystem at least (`R4R_PREFETCH_RESERVE_GB`)
RESERVE_GB = 40.0
THREADS = 4  # parallel copies per fetch
BUFFER = 16 << 20


def folder() -> Path | None:
    value = os.environ.get(VARIABLE)
    return Path(value) if value else None


def local(path: Path, root: Path) -> Path:
    """The fetched copy of `path` (a file under `root`) when there is one, else `path`."""

    base = folder()
    if base is None:
        return path
    try:
        copy = base / path.relative_to(root)
    except ValueError:
        return path
    return copy if copy.exists() else path


def episode_files(root: Path, episodes: Iterable[int]) -> list[Path]:
    """The data and video files (under `root`, not mapped) the episodes' steps read: the
    data file and the videos of every camera the priors do not ignore, in first-use order."""

    from r4r.data.lerobot import _root, camera_name
    from r4r.data.priors import CameraPrior

    opened = _root(root)
    tables = opened.tables
    keys = [
        k
        for k in tables.video_keys
        if not tables.features[k].get("info", {}).get("is_depth_map", False)
        and not opened.priors.cameras.get(camera_name(k), CameraPrior()).ignore
    ]
    out: dict[Path, None] = {}
    for episode in episodes:
        try:
            files = tables.source_files(episode)
        except (IndexError, KeyError):  # an episode the tables lack: its steps report it
            continue
        out[files.data] = None
        for key in keys:
            if key in files.videos:
                out[files.videos[key][0]] = None
    return list(out)


class Prefetcher:
    """Fetches shards' files into `folder()` (one fetch at a time, in a background thread) and
    removes those no pending shard needs. Without `R4R_PREFETCH` every method does nothing."""

    def __init__(
        self, root: Path, limit_gb: float | None = None, reserve_gb: float | None = None
    ) -> None:
        self.root = root
        self.base = folder()
        gb = (
            limit_gb if limit_gb is not None else float(os.environ.get("R4R_PREFETCH_GB", LIMIT_GB))
        )
        self.limit = int(gb * 2**30)
        reserve = (
            reserve_gb
            if reserve_gb is not None
            else float(os.environ.get("R4R_PREFETCH_RESERVE_GB", RESERVE_GB))
        )
        self.reserve = int(reserve * 2**30)
        self.skipped = 0  # files left to the root for want of free disk
        self.wanted: dict[int, list[Path]] = {}  # shard -> its files
        self.threads: dict[int, threading.Thread] = {}
        self.seconds = 0.0
        self.bytes = 0

    def start(self, shard: int, episodes: Sequence[int]) -> None:
        """Begin fetching `shard`'s files (returns at once)."""

        if self.base is None or shard in self.threads:
            return
        self.wanted[shard] = episode_files(self.root, episodes)
        thread = threading.Thread(target=self._fetch, args=(self.wanted[shard],), daemon=True)
        self.threads[shard] = thread
        thread.start()

    def wait(self, shard: int) -> None:
        """Block until `shard`'s fetch is done."""

        thread = self.threads.get(shard)
        if thread is not None:
            thread.join()

    def done(self, shard: int) -> None:
        """`shard` no longer needs its files: those of no pending shard are removed."""

        if self.base is None:
            return
        self.wait(shard)
        self.threads.pop(shard, None)
        files = self.wanted.pop(shard, [])
        keep = {p for paths in self.wanted.values() for p in paths}
        for path in files:
            if path not in keep:
                (self.base / path.relative_to(self.root)).unlink(missing_ok=True)

    def _fetch(self, paths: list[Path]) -> None:
        began = time.perf_counter()
        todo, total = [], 0
        for path in paths:
            copy = self.base / path.relative_to(self.root)  # type: ignore[operator]
            if copy.exists():
                continue
            try:
                size = path.stat().st_size
            except OSError:
                continue
            if total + size > self.limit:
                continue
            total += size
            todo.append((path, copy, size))
        with ThreadPoolExecutor(THREADS) as pool:
            fetched = sum(pool.map(lambda item: self._copy_if_room(*item), todo))
        self.bytes += fetched
        self.seconds += time.perf_counter() - began

    def _copy_if_room(self, source: Path, target: Path, size: int) -> int:
        """`_copy` unless the copy would leave less than the reserve free (0: not copied)."""

        if _free(self.base) - size < self.reserve:  # type: ignore[arg-type]
            self.skipped += 1
            return 0
        return _copy(source, target)


def _free(path: Path) -> int:
    """Free bytes on the filesystem of `path` (its nearest existing parent)."""

    while not path.exists() and path != path.parent:
        path = path.parent
    state = os.statvfs(path)
    return state.f_bavail * state.f_frsize


def _copy(source: Path, target: Path) -> int:
    """`source` to `target` through a temporary name (readers see a whole file or none); the
    bytes copied (0 when the read failed: the root is read instead)."""

    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(f".{target.name}.{threading.get_ident()}.partial")
    try:
        with source.open("rb") as a, partial.open("wb") as b:
            shutil.copyfileobj(a, b, BUFFER)
        partial.replace(target)
        return target.stat().st_size
    except OSError as error:
        print(f"prefetch {source}: {error}", flush=True)
        partial.unlink(missing_ok=True)
        return 0
