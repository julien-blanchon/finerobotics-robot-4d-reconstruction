"""File operations on the HF Jobs mounts (FUSE: the bucket at `/bucket`, the dataset repo at
`/delivery/<family>`) that survive their drops. Large assembles died mid-read or mid-copy with
`OSError: [Errno 107] Transport endpoint is not connected` (sharpadex-n1-a1 copying `.parts`
-> `data`, gr1-arms-and-waist rl-a1 in pyarrow's `read_row_group`, agibot-world g2-cohort-01;
2026-11-25), and once a mount's endpoint is gone it stays gone for the job's life
(gr1-arms-and-waist again, 6b070e9b: every retry of `file-484.parquet` failed for 20 min).

- `retry(fn, *args)`: `fn` again after a transient error (`transient`: errno 107, 5, 116, 11,
  104, or the same text from pyarrow, which loses the errno), with a short backoff; after
  `FALLBACK_AFTER` failures (or at once, when that mount already failed: `DEAD`), every
  argument that is a file on a mount (or a link to one) is replaced by a copy downloaded
  through the Hub's API (`fetch`: no FUSE), and `fn` runs on it.
- `copy(source, target)`: a streaming copy (8 MiB blocks, never `sendfile`) to
  `.<name>.partial` beside the target, then renamed; a source on a dead mount is fetched
  first, a target on a dead bucket mount is uploaded through the API (`hf buckets cp`).

The mounts come from `R4R_MOUNTS` (`jupiter/hf/r4r_hf.py submit`): `;`-separated
`<mount point>=<hub path>`, the hub path `buckets/<namespace>/<bucket>` or
`datasets/<repo>[@<revision>]`. Fetched copies go under `$WORK/mount-fallback/` (job-local
disk), one per mount path, removed when the job ends."""

from __future__ import annotations

import contextlib
import errno
import os
import shutil
import subprocess
import time
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, TypeVar

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

T = TypeVar("T")
TRANSIENT = {errno.ENOTCONN, errno.EIO, errno.ESTALE, errno.EAGAIN, errno.ECONNRESET}
MESSAGES = ("Transport endpoint is not connected", "Input/output error", "Stale file handle",
            "Resource temporarily unavailable", "Connection reset by peer")  # fmt: skip
TRIES = int(os.environ.get("R4R_MOUNT_TRIES", "6"))
BACKOFF = float(os.environ.get("R4R_MOUNT_BACKOFF", "2.0"))
FALLBACK_AFTER = int(os.environ.get("R4R_MOUNT_FALLBACK_AFTER", "2"))
BLOCK = 8 * 2**20
DEAD: set[str] = set()  # mount points that dropped in this process


def transient(error: BaseException) -> bool:
    """Whether `error` is a mount dropping, not a real failure."""

    if isinstance(error, OSError) and error.errno in TRANSIENT:
        return True
    return isinstance(error, OSError) and any(m in str(error) for m in MESSAGES)


def mounts() -> dict[str, str]:
    raw = os.environ.get("R4R_MOUNTS", "")
    return dict(p.split("=", 1) for p in raw.split(";") if "=" in p)


def _target(path: Path) -> Path:
    """`path` with its links followed, its own and its folders' (the delivery path a job links
    to `/delivery/<family>`), by `readlink` only: a dead mount answers no `islink` (False)."""

    path = Path(os.path.normpath(Path(path).absolute()))
    for _ in range(40):
        parts = path.parts
        for k in range(len(parts), 1, -1):
            prefix = Path(*parts[:k])
            if os.path.islink(prefix):
                link = Path(os.readlink(prefix))
                base = link if link.is_absolute() else prefix.parent / link
                path = Path(os.path.normpath(base.joinpath(*parts[k:])))
                break
        else:
            return path
    return path


def remote(path: Path) -> tuple[str, str, str] | None:
    """(mount point, hub path, path inside it) of a file on a mount, else None."""

    real = str(_target(Path(path)))
    for point, hub in sorted(mounts().items(), key=lambda kv: -len(kv[0])):
        if real == point or real.startswith(point.rstrip("/") + "/"):
            return point, hub, real[len(point.rstrip("/")) + 1 :]
    return None


def _work() -> Path:
    return Path(os.environ.get("WORK", "/tmp")) / "mount-fallback"


def _hf(*args: str) -> None:
    subprocess.run(["hf", *args], check=True, capture_output=True, text=True)


def _download(hub: str, inside: str, partial: Path) -> None:
    """The Hub file `hub`/`inside` to the local `partial`, through the API (no FUSE)."""

    partial.parent.mkdir(parents=True, exist_ok=True)
    if hub.startswith("buckets/"):
        _hf("buckets", "cp", f"hf://{hub}/{inside}", str(partial), "-q")
        return
    from huggingface_hub import hf_hub_download

    repo, _, revision = hub.removeprefix("datasets/").partition("@")
    staging = partial.parent / f".hub-{uuid.uuid4().hex}"
    try:
        got = hf_hub_download(repo, inside, repo_type="dataset", revision=revision or None,
                              local_dir=staging)  # fmt: skip
        shutil.move(got, partial)
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def fetch(path: Path) -> Path:
    """A job-local copy of the mount file `path`, downloaded through the API (cached)."""

    where = remote(path)
    if where is None:
        return Path(path)
    point, hub, inside = where
    local = _work() / point.strip("/").replace("/", "__") / inside
    if local.exists():
        return local
    partial = local.with_name(f".{local.name}.partial")
    _download(hub, inside, partial)
    os.replace(partial, local)
    print(f"mount: {point} gone, {inside} fetched through the API", flush=True)
    return local


@contextlib.contextmanager
def read_copy(path: Path, tries: int = TRIES) -> Iterator[Path]:
    """`path` to read once: a file on a mount is downloaded through the API to a job-local
    temporary copy, deleted on exit, so reading a root's files one after another holds one at
    a time on the job's disk; elsewhere `path` itself. The FUSE mount keeps what it reads on
    the pod's disk: realomni-r2038-gf3-x1 (2026-11-25) read its 508 GB of data files through
    `/delivery` in every post part and 178 of 183 parts were evicted at the 50 GB limit."""

    where = remote(path)
    if where is None:
        yield Path(path)
        return
    _, hub, inside = where
    local = _work() / "read" / uuid.uuid4().hex / Path(inside).name
    try:
        for attempt in range(tries):
            try:
                _download(hub, inside, local)
                break
            except (subprocess.CalledProcessError, OSError) as error:
                if attempt == tries - 1:
                    raise
                print(f"mount: download {inside}: {str(error)[:200]}; again", flush=True)
                time.sleep(BACKOFF * 2**attempt)
        yield local
    finally:
        shutil.rmtree(local.parent, ignore_errors=True)


def names(folder: Path) -> set[str]:
    """The file names in `folder` (not recursive); for a bucket mount folder, listed through
    the API (what other jobs wrote, not the mount's cached listing)."""

    where = remote(folder)
    if where is None or not where[1].startswith("buckets/"):
        folder = Path(folder)
        return {p.name for p in folder.iterdir() if p.is_file()} if folder.is_dir() else set()
    _, hub, inside = where
    out = subprocess.run(["hf", "buckets", "ls", f"hf://{hub}/{inside}", "-q"],
                         capture_output=True, text=True)  # fmt: skip
    if out.returncode:
        return set()  # not there yet
    prefix = inside.rstrip("/") + "/"
    found = set()
    for line in out.stdout.splitlines():
        line = line.strip()
        name = line[len(prefix):] if line.startswith(prefix) else line.rsplit("/", 1)[-1]
        if name and "/" not in name.rstrip("/") and not line.endswith("/"):
            found.add(name)
    return found


def upload(source: Path, target: Path) -> bool:
    """`source` to the bucket file `target` through the API; False when `target` is no bucket
    mount file."""

    where = remote(target)
    if where is None or not where[1].startswith("buckets/"):
        return False
    _hf("buckets", "cp", str(source), f"hf://{where[1]}/{where[2]}", "-q")
    return True


def remote_copy(source: Path, target: Path) -> bool:
    """`source` to `target`, both files of the same bucket mount, as a copy on the Hub
    (`hf buckets cp hf://... hf://...`): nothing goes through this machine, where the FUSE
    mount caches what it reads and writes on the job's disk (gr1-arms-and-waist's assemble,
    6b0718c3: copying its 326 re-laid files staging -> data filled the 50 GB disk). False
    when either is no bucket mount file, or the copy fails (copied through the mount then)."""

    a, b = remote(source), remote(target)
    if a is None or b is None or not a[1].startswith("buckets/") or a[1] != b[1]:
        return False
    try:
        _hf("buckets", "cp", f"hf://{a[1]}/{a[2]}", f"hf://{b[1]}/{b[2]}", "-q")
    except (subprocess.CalledProcessError, OSError) as error:
        print(f"mount: remote copy {a[2]}: {str(error)[:200]}; through the mount", flush=True)
        return False
    return True


def _on_dead(value: object) -> bool:
    where = remote(value) if isinstance(value, Path) else None
    return where is not None and where[0] in DEAD


def retry(fn: Callable[..., T], *args: object, tries: int = TRIES, what: str = "") -> T:
    """`fn(*args)` (module doc); the `Path` arguments are what `fn` reads."""

    def fetched() -> tuple[object, ...]:
        return tuple(fetch(a) if isinstance(a, Path) and remote(a) else a for a in args)

    if any(_on_dead(a) for a in args):
        args = fetched()
    for attempt in range(tries):
        try:
            return fn(*args)
        except OSError as error:
            if not transient(error) or attempt == tries - 1:
                raise
            on_mount = [remote(a) for a in args if isinstance(a, Path) and remote(a)]
            if on_mount and attempt + 1 >= FALLBACK_AFTER:
                DEAD.update(w[0] for w in on_mount)
                print(f"mount: {what or fn}: {error}; reading through the API", flush=True)
                args = fetched()
                continue
            wait = BACKOFF * 2**attempt
            print(f"mount: {what or getattr(fn, '__name__', fn)}: {error}; again in {wait:.0f} s",
                  flush=True)  # fmt: skip
            time.sleep(wait)
    raise AssertionError("unreachable")


def _stream(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(f".{target.name}.partial")
    with open(source, "rb") as reader, open(partial, "wb") as writer:
        while block := reader.read(BLOCK):
            writer.write(block)
    os.replace(partial, target)


def copy(source: Path, target: Path, tries: int = TRIES) -> None:
    """`source` to `target` (module doc)."""

    source, target = Path(source), Path(target)
    for attempt in range(tries):
        try:
            if _on_dead(source):
                source = fetch(source)
            where = remote(target)
            if where is not None and where[0] in DEAD and upload(source, target):
                return
            _stream(source, target)
            return
        except OSError as error:
            if not transient(error) or attempt == tries - 1:
                raise
            if attempt + 1 >= FALLBACK_AFTER:
                for path in (source, target):
                    where = remote(path)
                    if where is not None:
                        DEAD.add(where[0])
                print(f"mount: copy {source.name}: {error}; through the API", flush=True)
                continue
            time.sleep(BACKOFF * 2**attempt)
