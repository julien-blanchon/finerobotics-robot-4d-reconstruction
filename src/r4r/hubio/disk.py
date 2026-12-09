"""The pod's 50 GB ephemeral disk (every container's local storage, the bucket mount's cache
included) and a watchdog that stops the job cleanly before the eviction.

`shutil.disk_usage` in a job reports the shared node disk, not the pod's use, so usage is the
bytes allocated under the paths the job writes (`/work`, `/venv`, `/tmp`) plus the mount cache
directories (`HUBIO_MOUNT_CACHE`, `:`-separated: where the FUSE mount keeps what it read or
wrote). The robocap eviction of 2026-12-03 happened at a 29.7 GB watchdog peak because the mount
cache was not measured: the real fix is to never read/write through the mount (`reads`, `writes`);
`assert_not_mount()` makes such a path fail loudly.

- `disk_used(paths)`: bytes allocated (st_blocks) under `paths`, links not followed, one
  filesystem per path.
- `DiskWatchdog(limit_gb)`: a daemon thread logging `disk X GB (peak Y)` every `every_s`, and
  calling `on_exceed` (default: log, `os._exit(3)`: a diagnosable, resumable failure) above the limit.
- `mount_points()`: FUSE mounts of this process (`/proc/self/mounts`) and `R4R_MOUNTS`."""

from __future__ import annotations

import contextlib
import os
import threading
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

DEFAULT_PATHS = ("/work", "/venv", "/tmp")
DEFAULT_LIMIT_GB = 42.0  # the pod is evicted at 50 GB


def mount_cache_paths() -> tuple[str, ...]:
    return tuple(p for p in os.environ.get("HUBIO_MOUNT_CACHE", "").split(":") if p)


def disk_used(paths: Iterable[str | Path]) -> int:
    """Bytes allocated under `paths` (files only, symlinks not followed, no other filesystem)."""
    total = 0
    for top in paths:
        top = Path(top)
        if not top.exists():
            continue
        with contextlib.suppress(OSError):
            device = top.lstat().st_dev
        for base, dirs, names in os.walk(top):
            keep = []
            for d in dirs:
                with contextlib.suppress(OSError):
                    if (Path(base) / d).lstat().st_dev == device:
                        keep.append(d)
            dirs[:] = keep
            for name in names:
                with contextlib.suppress(OSError):  # deleted meanwhile
                    total += (Path(base) / name).lstat().st_blocks * 512
    return total


def _exit3(used_gb: float, limit_gb: float) -> None:
    print(
        f"disk {used_gb:.1f} GB > {limit_gb} GB: stopping before the pod's eviction (exit 3)",
        flush=True,
    )
    os._exit(3)


class DiskWatchdog:
    def __init__(self, limit_gb: float = DEFAULT_LIMIT_GB, paths: Iterable[str | Path] | None = None,
                 every_s: float = 60.0, on_exceed: Callable[[float, float], object] = _exit3,
                 log: Callable[[str], object] = lambda line: print(line, flush=True)) -> None:  # fmt: skip
        self.limit_gb, self.every_s, self.on_exceed, self.log = limit_gb, every_s, on_exceed, log
        self.paths = [*(paths if paths is not None else DEFAULT_PATHS), *mount_cache_paths()]
        self.peak = 0.0
        self.stopped = threading.Event()
        self.thread: threading.Thread | None = None

    def check(self) -> float:
        used = disk_used(self.paths) / 1e9
        self.peak = max(self.peak, used)
        self.log(f"disk {used:.1f} GB (peak {self.peak:.1f})")
        if used > self.limit_gb:
            self.on_exceed(used, self.limit_gb)
        return used

    def start(self) -> DiskWatchdog:
        def run() -> None:
            while not self.stopped.is_set():
                self.check()
                self.stopped.wait(self.every_s)

        self.thread = threading.Thread(target=run, daemon=True, name="disk-watchdog")
        self.thread.start()
        return self

    def stop(self) -> None:
        self.stopped.set()


def mount_points() -> list[str]:
    """FUSE mount points visible to this process, and the `R4R_MOUNTS` ones."""
    points = []
    with contextlib.suppress(OSError):
        for line in Path("/proc/self/mounts").read_text().splitlines():
            parts = line.split()
            if len(parts) > 2 and parts[2].startswith("fuse"):
                points.append(parts[1])
    points += [i.split("=", 1)[0] for i in os.environ.get("R4R_MOUNTS", "").split(";") if "=" in i]
    return sorted(set(points))


class MountPathError(RuntimeError):
    """A read or write through the bucket FUSE mount (its cache fills the pod's disk)."""


def assert_not_mount(path: str | Path, points: Iterable[str] | None = None) -> None:
    resolved = os.path.realpath(path)
    for m in points if points is not None else mount_points():
        m = m.rstrip("/") or "/"
        if m != "/" and (resolved == m or resolved.startswith(m + "/")):
            raise MountPathError(
                f"{path}: under the FUSE mount {m}; use r4r.hubio reads/writes (API) instead"
            )
