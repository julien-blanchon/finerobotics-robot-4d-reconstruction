"""Read one episode of a LeRobot v3 root on the Hub: its episodes-table row, data rows and frames.

Small reads only: the episodes table is located by its `episode_index` column, the data parquet is
read through row-group filters, and frames are decoded from byte ranges of the shared mp4.
"""

from __future__ import annotations

import functools
import io
import json
from dataclasses import dataclass
from typing import TYPE_CHECKING

import av
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from fsspec.implementations.local import LocalFileSystem
from huggingface_hub import HfFileSystem

if TYPE_CHECKING:
    from collections.abc import Sequence

    import pandas as pd


@dataclass(frozen=True, slots=True, kw_only=True)
class Root:
    """A LeRobot v3 root inside a Hub dataset repo, pinned to a revision."""

    repo: str
    root: str
    revision: str = "main"
    # A local copy of the root's files at `revision` (the export's job-local mirror): read there
    local: str | None = None

    def path(self, relative: str) -> str:
        """`hf://` path of a file in the root (or its path in the local copy)."""
        if self.local is not None:
            return f"{self.local}/{relative}"
        return f"datasets/{self.repo}@{self.revision}/{self.root}/{relative}"

    def fs(self) -> HfFileSystem | LocalFileSystem:
        """The filesystem `path` lives on."""
        return LocalFileSystem() if self.local is not None else filesystem()


@functools.cache
def filesystem() -> HfFileSystem:
    return HfFileSystem()


@functools.cache
def info(root: Root) -> dict:
    """The root's `meta/info.json`."""
    with root.fs().open(root.path("meta/info.json")) as handle:
        return json.load(handle)


@functools.cache
def _episode_files(root: Root) -> tuple[tuple[str, int, int], ...]:
    """Each episodes-table file with its first and last `episode_index`."""
    files = sorted(root.fs().glob(root.path("meta/episodes/chunk-*/file-*.parquet")))
    spans = []
    for name in files:
        column = pq.read_table(name, columns=["episode_index"], filesystem=root.fs())[
            "episode_index"
        ]
        spans.append((name, pc.min(column).as_py(), pc.max(column).as_py()))
    return tuple(spans)


def episode_count(root: Root) -> int:
    """Episodes in the root."""
    return int(info(root)["total_episodes"])


@functools.cache
def episode_meta(root: Root, episode: int) -> pd.Series:
    """The episodes-table row of `episode`."""
    for name, first, last in _episode_files(root):
        if first <= episode <= last:
            if root.local is not None:  # a local copy: the file (bar `stats/*`) read once per process
                whole = _local_episodes(name)
                table = whole.filter(pc.equal(whole["episode_index"], episode))
            else:
                table = pq.read_table(
                    name, filters=[("episode_index", "=", episode)], filesystem=root.fs()
                )
            return table.to_pandas().iloc[0]
    message = f"episode {episode} not in {root}"
    raise KeyError(message)


def episode_rows(root: Root, episode: int, columns: Sequence[str] | None = None) -> pd.DataFrame:
    """The data rows of `episode` (all columns, or `columns`), in frame order."""
    meta = episode_meta(root, episode)
    name = root.path(
        f"data/chunk-{int(meta['data/chunk_index']):03d}/file-{int(meta['data/file_index']):03d}.parquet"
    )
    wanted = None if columns is None else sorted({"episode_index", "frame_index", *columns})
    if root.local is not None:  # a local copy: the file read once per process, episodes sliced
        whole, spans = _local_table(name, None if wanted is None else tuple(wanted))
        start, stop = spans[episode]
        table = whole.slice(start, stop - start)
    else:
        table = pq.read_table(
            name, columns=wanted, filters=[("episode_index", "=", episode)], filesystem=root.fs()
        )
    return table.to_pandas().sort_values("frame_index").reset_index(drop=True)


@functools.lru_cache(maxsize=2)
def _local_episodes(path: str) -> pa.Table:
    names = [n for n in pq.read_schema(path).names if not n.startswith("stats/")]
    return pq.read_table(path, columns=names)


@functools.lru_cache(maxsize=2)  # the adapter's columns of one file per process (egoverse aria OOM)
def _local_table(path: str, columns: tuple[str, ...] | None) -> tuple[pa.Table, dict[int, tuple[int, int]]]:
    table = pq.read_table(path, columns=None if columns is None else list(columns))
    order = table["episode_index"].to_numpy()
    cuts = np.flatnonzero(np.diff(order)) + 1
    starts, stops = [0, *cuts.tolist()], [*cuts.tolist(), len(order)]
    return table, {int(order[a]): (a, b) for a, b in zip(starts, stops, strict=True)}


def column(rows: pd.DataFrame, name: str, width: int | None = None) -> np.ndarray:
    """A list column as a float64 array [T, width] (or [T, ...] stacked as stored)."""
    values = np.stack([np.asarray(v, np.float64).reshape(-1) for v in rows[name]])
    return values if width is None else values.reshape(len(rows), width)


def frames(root: Root, episode: int, key: str, indices: Sequence[int]) -> list[np.ndarray]:
    """RGB frames (uint8 [H, W, 3]) of `episode` at frame `indices` of camera video `key`.

    Frame `i` is the first decoded frame whose time reaches `from_timestamp + i / fps`.
    """
    meta = episode_meta(root, episode)
    feature = f"observation.images.{key}"
    fps = float(info(root)["fps"])
    start = float(meta[f"videos/{feature}/from_timestamp"])
    name = root.path(
        info(root)["video_path"].format(
            video_key=feature,
            chunk_index=int(meta[f"videos/{feature}/chunk_index"]),
            file_index=int(meta[f"videos/{feature}/file_index"]),
        )
    )
    wanted = sorted(indices)
    out: dict[int, np.ndarray] = {}
    with root.fs().open(name, block_size=2**20) as handle, av.open(handle) as container:
        stream = container.streams.video[0]
        for index in wanted:
            target = start + index / fps
            container.seek(int(max(target - 1.0, 0.0) / stream.time_base), stream=stream)
            for frame in container.decode(stream):
                if frame.time is not None and frame.time >= target - 0.5 / fps:
                    out[index] = frame.to_ndarray(format="rgb24")
                    break
    return [out[i] for i in indices]


def frame_window(root: Root, episode: int, key: str, first: int, last: int) -> dict[int, np.ndarray]:
    """RGB frames `first..last` (inclusive) of `episode`'s camera video `key`, decoded in one pass
    after one seek. A job's local mirror holds no videos: they are read from the Hub at its revision."""
    hub = Root(repo=root.repo, root=root.root, revision=root.revision)
    meta = episode_meta(root, episode)
    feature = f"observation.images.{key}"
    fps = float(info(root)["fps"])
    start = float(meta[f"videos/{feature}/from_timestamp"])
    name = hub.path(
        info(root)["video_path"].format(
            video_key=feature,
            chunk_index=int(meta[f"videos/{feature}/chunk_index"]),
            file_index=int(meta[f"videos/{feature}/file_index"]),
        )
    )
    out: dict[int, np.ndarray] = {}
    with cdn_open(name) as handle, av.open(handle) as container:
        stream = container.streams.video[0]
        container.seek(int(max(start + first / fps - 1.0, 0.0) / stream.time_base), stream=stream)
        for frame in container.decode(stream):
            if frame.time is None:
                continue
            index = round((frame.time - start) * fps)
            if index > last:
                break
            if index >= first:
                out[index] = frame.to_ndarray(format="rgb24")
    return out


_CDN: dict[str, tuple[float, str, int]] = {}
CDN_TTL_S = 900.0


@functools.cache
def _client():  # noqa: ANN202 (httpx.Client)
    """One pooled HTTP client per process; a short connect timeout (a stuck connect is retried
    rather than waited on for minutes: seen on a CDN edge from a login node and an HF job)."""
    import httpx

    return httpx.Client(timeout=httpx.Timeout(60.0, connect=10.0), follow_redirects=False)


class _RangeFile(io.RawIOBase):
    """A read-only seekable view of a URL through HTTP range GETs (httpx, retried)."""

    def __init__(self, url: str, size: int) -> None:
        self.url, self.size, self.position = url, size, 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.position

    def seek(self, offset: int, whence: int = 0) -> int:
        base = {0: 0, 1: self.position, 2: self.size}[whence]
        self.position = max(0, base + offset)
        return self.position

    def readall(self) -> bytes:
        """The rest of the file in 16 MiB requests (RawIOBase's default reads 8 KiB at a time)."""
        parts = []
        while self.position < self.size:
            chunk = bytearray(min(2**24, self.size - self.position))
            got = self.readinto(chunk)
            if not got:
                break
            parts.append(bytes(chunk[:got]))
        return b"".join(parts)

    def readinto(self, buffer) -> int:  # noqa: ANN001
        import time

        import httpx

        if self.position >= self.size or len(buffer) == 0:
            return 0
        last = min(self.size, self.position + len(buffer)) - 1
        for attempt in range(8):
            try:
                reply = _client().get(self.url, headers={"Range": f"bytes={self.position}-{last}"})
                reply.raise_for_status()
                break
            except httpx.HTTPError:
                if attempt == 7:
                    raise
                time.sleep(min(30.0, 1.0 * 2**attempt))
        data = reply.content
        buffer[: len(data)] = data
        self.position += len(data)
        return len(data)


def cdn_open(path: str, block_size: int = 2**22) -> io.BufferedReader:
    """Open `datasets/<repo>@<revision>/<file>` for range reads without Hub API calls: one
    `/resolve/` request (the resolvers quota, 20k / 5 min, not the shared 3k API quota) gives the
    file's CDN URL and size, cached per process for 15 min; reads are ranged GETs on the CDN.
    Raises FileNotFoundError when the file does not exist."""
    import os
    import time

    import httpx

    now = time.time()
    hit = _CDN.get(path)
    if hit is None or now - hit[0] > CDN_TTL_S:
        kind, rest = path.split("/", 1)
        owner, name_rev, file = rest.split("/", 2)
        name, revision = name_rev.split("@")
        url = f"https://huggingface.co/{kind}/{owner}/{name}/resolve/{revision}/{file}"
        token = os.environ.get("HF_TOKEN")
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        for attempt in range(8):
            try:
                reply = _client().head(url, headers=headers)
            except httpx.HTTPError:
                time.sleep(min(30.0, 2.0 * 2**attempt))
                continue
            if reply.status_code != 429:
                break
            time.sleep(min(60.0, 5.0 * 2**attempt))
        if reply.status_code == 404:
            raise FileNotFoundError(path)
        if reply.status_code == 200:  # a small file kept in git (not xet/LFS): served directly
            whole = _client().get(url, headers=headers, follow_redirects=True)
            whole.raise_for_status()
            return io.BufferedReader(io.BytesIO(whole.content))
        if reply.status_code not in (301, 302, 307):
            raise OSError(f"{path}: resolve gave {reply.status_code} without a redirect")
        location = reply.headers["location"]
        if location.startswith("/"):  # a relative redirect (renamed repo): resolve it once more
            location = _client().head(f"https://huggingface.co{location}", headers=headers).headers["location"]
        size = int(reply.headers.get("x-linked-size") or reply.headers["content-length"])
        hit = _CDN[path] = (now, location, size)
    return io.BufferedReader(_RangeFile(hit[1], hit[2]), buffer_size=block_size)
