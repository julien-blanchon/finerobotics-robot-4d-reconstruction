"""Reads that cost (almost) no /api calls, bounded on disk.

- Repo files: `resolve()` is one HEAD on the resolver (302 to the CDN, size in X-Linked-Size);
  then `fetch()` streams one GET, `RangeFile` / `footer_schema()` read byte ranges. Never
  `hf_hub_download` per xet file (an /api xet-token call per file) or `HfFileSystem.open`
  (a paths-info /api call per file). Resolver HEADs are spaced (`RESOLVE_INTERVAL`).
- Bucket files: `bucket_download()`: one `download_bucket_files` call per `batch` (≤ 1000) files.
  Never read through the bucket FUSE mount: its cache counts against the pod's 50 GB disk
  (robocap evicted three times, 2026-12-03) and a serial read costs ~0.4 s per file.
- `stream()`: fetch `batch` items, hand them to the caller, delete them, fetch the next batch
  (one batch ahead at most): disk use bounded by ~2 batches whatever the root's size.
- Listings: `repo_tree()` caches a listing on disk when the revision is a commit sha (immutable);
  `BucketListing` lists a bucket prefix once per process and refuses an empty / short listing
  (robocap 2026-12-02: an empty meta listing in an error window gave 20,541 all-failed parts)."""

from __future__ import annotations

import contextlib
import io
import json
import os
import re
import shutil
import struct
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

from r4r.hubio import quota

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator

HUB = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
RESOLVE_INTERVAL = float(os.environ.get("HUBIO_RESOLVE_INTERVAL", "0.05"))  # s between HEADs
_last_resolve = [0.0]
_resolve_lock = threading.Lock()
SHA = re.compile(r"^[0-9a-f]{40}$")


def _token() -> str:
    if token := os.environ.get("HF_TOKEN"):
        return token
    with contextlib.suppress(Exception):
        from huggingface_hub import get_token

        return get_token() or ""
    return ""


def _client():  # noqa: ANN202
    import httpx

    return httpx.Client(follow_redirects=False, timeout=300)


def resolve_url(repo: str, path: str, revision: str = "main", repo_type: str = "dataset") -> str:
    prefix = {"dataset": "datasets/", "model": "", "space": "spaces/"}[repo_type]
    return f"{HUB}/{prefix}{repo}/resolve/{revision}/{path}"


class Resolved:
    """Where a repo file's bytes are: `cdn` URL (signed, for xet/LFS; the Hub itself for small
    git files, then `auth` carries the token), and `size`."""

    def __init__(self, url: str, cdn: str, size: int, auth: dict[str, str]) -> None:
        self.url, self.cdn, self.size, self.auth = url, cdn, size, auth


def resolve(repo: str, path: str, revision: str = "main", repo_type: str = "dataset",
            client: Any = None, tries: int = 8) -> Resolved:  # fmt: skip
    """One HEAD on the resolver (no /api call), 429s waited out for every thread (`quota.PAUSE`)."""
    url = resolve_url(repo, path, revision, repo_type)
    auth = {"Authorization": f"Bearer {_token()}"}
    own = client is None
    client = client or _client()
    try:
        for attempt in range(tries):
            quota.PAUSE.wait()
            with _resolve_lock:
                wait = _last_resolve[0] + RESOLVE_INTERVAL - time.monotonic()
                if wait > 0:
                    time.sleep(wait)
                _last_resolve[0] = time.monotonic()
            quota.count("resolve")
            try:
                r = client.head(url, headers=auth)
            except Exception as error:
                if attempt == tries - 1 or not quota.transient(error):
                    raise
                time.sleep(5 * (attempt + 1))
                continue
            if r.status_code == 429:
                quota.count("429")
                quota.PAUSE.hit(quota.retry_after(r.headers))
                continue
            if r.status_code >= 500:
                time.sleep(5 * (attempt + 1))
                continue
            if r.status_code >= 400:
                raise FileNotFoundError(f"{url}: HTTP {r.status_code}")
            cdn = r.headers.get("Location") or url
            cdn = HUB + cdn if cdn.startswith("/") else cdn
            size = int(r.headers.get("X-Linked-Size") or r.headers.get("Content-Length") or -1)
            return Resolved(url, cdn, size, auth if cdn.startswith(HUB) else {})
        raise RuntimeError(f"{url}: resolve failed after {tries} attempts")
    finally:
        if own:
            client.close()


def fetch(repo: str, path: str, into: Path, revision: str = "main", repo_type: str = "dataset",
          tries: int = 8, client: Any = None) -> Path:  # fmt: skip
    """`path` at `revision` to `into/path`: a resolve HEAD + one streamed CDN GET into
    `.<name>.partial`, size checked, renamed. 0 /api calls."""
    out = into / path
    out.parent.mkdir(parents=True, exist_ok=True)
    partial = out.with_name(f".{out.name}.partial")
    own = client is None
    client = client or _client()
    try:
        for attempt in range(tries):
            try:
                where = resolve(repo, path, revision, repo_type, client=client)
                with client.stream("GET", where.cdn, headers=where.auth, follow_redirects=True) as r, \
                        partial.open("wb") as f:  # fmt: skip
                    if r.status_code == 429:
                        quota.PAUSE.hit(quota.retry_after(r.headers))
                        raise OSError("CDN 429")
                    r.raise_for_status()
                    for block in r.iter_bytes(2**23):
                        f.write(block)
                got = partial.stat().st_size
                if where.size >= 0 and got != where.size:
                    raise OSError(f"{path}: {got} bytes, not {where.size}")
                partial.rename(out)
                return out
            except FileNotFoundError:
                raise
            except Exception as error:
                partial.unlink(missing_ok=True)
                if attempt == tries - 1:
                    raise
                print(
                    f"fetch {path}: {type(error).__name__}: {str(error)[:120]}; again", flush=True
                )
                time.sleep(min(120, 5 * 2**attempt))
        raise AssertionError("unreachable")
    finally:
        if own:
            client.close()


class RangeFile(io.RawIOBase):
    """A read-only seekable file over byte ranges of a repo file (one resolve, then CDN ranges;
    a 401/403 re-resolves: signed URLs expire). Blocks of `block` bytes, `keep` cached."""

    def __init__(self, repo: str, path: str, revision: str = "main", block: int = 2**20,
                 keep: int = 64, repo_type: str = "dataset") -> None:  # fmt: skip
        super().__init__()
        self.repo, self.path, self.revision, self.repo_type = repo, path, revision, repo_type
        self.block, self.keep, self.pos = block, keep, 0
        self.cache: dict[int, bytes] = {}
        self.client = _client()
        self.where = resolve(repo, path, revision, repo_type, client=self.client)
        self.size = self.where.size

    def _get(self, k: int) -> bytes:
        if k in self.cache:
            return self.cache[k]
        start = k * self.block
        end = min(start + self.block, self.size) - 1
        for attempt in range(8):
            try:
                r = self.client.get(self.where.cdn, headers={"Range": f"bytes={start}-{end}", **self.where.auth},
                                    follow_redirects=True)  # fmt: skip
                if r.status_code in (401, 403):
                    self.where = resolve(
                        self.repo, self.path, self.revision, self.repo_type, client=self.client
                    )
                    continue
                if r.status_code == 429:
                    quota.PAUSE.hit(quota.retry_after(r.headers))
                    quota.PAUSE.wait()
                    continue
                if r.status_code >= 500:
                    time.sleep(5 * (attempt + 1))
                    continue
                r.raise_for_status()
                if len(r.content) != end - start + 1:
                    raise OSError("short read")
                break
            except OSError:
                time.sleep(5 * (attempt + 1))
        else:
            raise RuntimeError(f"{self.path}: range {start}-{end} failed")
        if len(self.cache) >= self.keep:
            self.cache.pop(next(iter(self.cache)))
        self.cache[k] = r.content
        return r.content

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = 0) -> int:
        self.pos = (
            offset if whence == 0 else self.pos + offset if whence == 1 else self.size + offset
        )
        return self.pos

    def readinto(self, buffer: Any) -> int:
        n = min(len(buffer), max(self.size - self.pos, 0))
        out, done = memoryview(buffer).cast("B"), 0
        while done < n:
            k, off = divmod(self.pos, self.block)
            chunk = self._get(k)[off : off + n - done]
            out[done : done + len(chunk)] = chunk
            done += len(chunk)
            self.pos += len(chunk)
        return done

    def close(self) -> None:
        with contextlib.suppress(Exception):
            self.client.close()
        super().close()


def footer_schema(repo: str, path: str, revision: str = "main", tail: int = 262144) -> Any:
    """A parquet file's arrow schema from one range read of its last `tail` bytes (a second
    only for a larger footer). 0 /api calls."""
    import pyarrow.parquet as pq

    with RangeFile(repo, path, revision, block=tail, keep=2) as f:
        size = f.size
        f.seek(max(0, size - tail))
        data = f.read()
        length = struct.unpack("<I", data[-8:-4])[0]
        if length + 8 > len(data):
            f.seek(size - length - 8)
            data = f.read()
    return pq.read_schema(io.BytesIO(b"PAR1" + data[-(length + 8) :]))


# -- buckets --------------------------------------------------------------------------------


def bucket_download(bucket: str, pairs: list[tuple[Any, Path]], batch: int = 1000,
                    hub: Any = None) -> None:  # fmt: skip
    """Bucket files (path or `BucketFile` from a listing) to local paths, one
    `download_bucket_files` call per `batch`, retried on 429 / transient errors."""
    from huggingface_hub import HfApi

    hub = hub or HfApi()
    for _, local in pairs:
        Path(local).parent.mkdir(parents=True, exist_ok=True)
    for k in range(0, len(pairs), batch):
        chunk = [(src, str(dst)) for src, dst in pairs[k : k + batch]]
        quota.call(lambda chunk=chunk: hub.download_bucket_files(bucket, chunk, raise_on_missing_files=True),
                   f"bucket download {k}")  # fmt: skip


class ListingError(RuntimeError):
    """A listing that is empty or shorter than expected: an error window, not the truth."""


class BucketListing:
    """A bucket prefix listed once (recursive, paginated by the client), {relative path: BucketFile}.
    `expect` names files that must be there, `min_count` a floor: a short listing raises."""

    def __init__(self, bucket: str, prefix: str, hub: Any = None, expect: Iterable[str] = (),
                 min_count: int = 1) -> None:  # fmt: skip
        from huggingface_hub import HfApi

        self.bucket, self.prefix = bucket, prefix.rstrip("/") + "/"
        self.hub = hub or HfApi()
        self.expect, self.min_count = list(expect), min_count
        self.files: dict[str, Any] = {}
        self.refresh()

    def refresh(self) -> None:
        listed = quota.call(lambda: list(self.hub.list_bucket_tree(self.bucket, prefix=self.prefix, recursive=True)),
                            f"list {self.prefix}")  # fmt: skip
        files = {
            i.path[len(self.prefix) :]: i
            for i in listed
            if hasattr(i, "size") and i.path.startswith(self.prefix)
        }
        if len(files) < self.min_count:
            raise ListingError(
                f"{self.bucket}/{self.prefix}: {len(files)} files listed, at least {self.min_count} expected"
            )
        if missing := [n for n in self.expect if n not in files]:
            raise ListingError(
                f"{self.bucket}/{self.prefix}: {len(missing)} expected files not listed ({missing[:3]})"
            )
        self.files = files

    def __contains__(self, name: str) -> bool:
        return name in self.files

    def __getitem__(self, name: str) -> Any:
        return self.files[name]

    def __len__(self) -> int:
        return len(self.files)


def repo_tree(repo: str, revision: str, path: str = "", cache: Path | None = None, hub: Any = None,
              repo_type: str = "dataset", recursive: bool = True) -> list[dict]:  # fmt: skip
    """Files under `path` at `revision`: [{path, size, sha256 (LFS) or blob_id}]. Cached on disk
    under `cache` when `revision` is a commit sha (immutable); a branch name is listed each time."""
    from huggingface_hub import HfApi

    key = f"{repo.replace('/', '--')}--{revision}--{path.strip('/').replace('/', '--') or 'ALL'}--{int(recursive)}.json"
    cached = cache / key if cache is not None and SHA.match(revision) else None
    if cached is not None and cached.exists():
        return json.loads(cached.read_text())
    hub = hub or HfApi()
    items = quota.call(lambda: list(hub.list_repo_tree(repo, path or None, recursive=recursive, repo_type=repo_type,
                                                       revision=revision)), f"tree {repo}/{path}@{revision[:8]}")  # fmt: skip
    out = []
    for i in items:
        if not hasattr(i, "size"):
            continue
        lfs = getattr(i, "lfs", None)
        sha = getattr(lfs, "sha256", None) if lfs else None
        out.append(
            {"path": i.path, "size": i.size, "sha256": sha, "blob_id": getattr(i, "blob_id", None)}
        )
    if cached is not None:
        cached.parent.mkdir(parents=True, exist_ok=True)
        tmp = cached.with_suffix(".partial")
        tmp.write_text(json.dumps(out))
        tmp.rename(cached)
    return out


def file_id(entry: dict) -> str:
    """`sha256:<hex>` for an LFS/xet file, `git:<blob id>` otherwise (as `push` compares)."""
    return f"sha256:{entry['sha256']}" if entry.get("sha256") else f"git:{entry.get('blob_id')}"


# -- streaming --------------------------------------------------------------------------------


def stream(items: list[Any], fetch_batch: Callable[[list[Any], Path], list[Path]], work: Path,
           batch: int = 64, prefetch: bool = True) -> Iterator[tuple[list[Any], list[Path]]]:  # fmt: skip
    """Yield (items, local paths) `batch` at a time; each batch's files are deleted when the caller
    asks for the next one (or stops). With `prefetch`, the next batch downloads while the caller
    works on this one: at most two batches on disk. `fetch_batch(items, dir)` writes into `dir`."""
    import concurrent.futures as cf

    chunks = [items[k : k + batch] for k in range(0, len(items), batch)]
    if not chunks:
        return
    pool = cf.ThreadPoolExecutor(1)

    def start(i: int) -> tuple[Path, cf.Future]:
        where = work / f"stream-{i}"
        where.mkdir(parents=True, exist_ok=True)
        return where, pool.submit(fetch_batch, chunks[i], where)

    try:
        pending = start(0)
        for i, chunk in enumerate(chunks):
            where, future = pending
            paths = future.result()
            if prefetch and i + 1 < len(chunks):
                pending = start(i + 1)
            try:
                yield chunk, paths
            finally:
                shutil.rmtree(where, ignore_errors=True)
            if not prefetch and i + 1 < len(chunks):
                pending = start(i + 1)
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
        for leftover in work.glob("stream-*"):
            shutil.rmtree(leftover, ignore_errors=True)


def repo_fetcher(
    repo: str, revision: str, workers: int = 4
) -> Callable[[list[str], Path], list[Path]]:
    """A `stream` fetcher for repo files (resolve + CDN, `workers` at a time)."""
    import concurrent.futures as cf

    def run(paths: list[str], into: Path) -> list[Path]:
        with cf.ThreadPoolExecutor(workers) as pool:
            return list(pool.map(lambda p: fetch(repo, p, into, revision), paths))

    return run


def bucket_fetcher(bucket: str, hub: Any = None) -> Callable[[list[Any], Path], list[Path]]:
    """A `stream` fetcher for bucket files (paths or listed `BucketFile`s): one API call per batch."""

    def run(files: list[Any], into: Path) -> list[Path]:
        pairs = [(f, into / (f if isinstance(f, str) else f.path)) for f in files]
        bucket_download(bucket, pairs, batch=len(pairs), hub=hub)
        return [p for _, p in pairs]

    return run
