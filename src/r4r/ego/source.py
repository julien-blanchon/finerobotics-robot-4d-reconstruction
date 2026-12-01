"""Read one episode of a LeRobot v3 root on the Hub: its episodes-table row, data rows and frames.

Small reads only: the episodes table is located by its `episode_index` column, the data parquet is
read through row-group filters, and frames are decoded from byte ranges of the shared mp4.
"""

from __future__ import annotations

import functools
import json
from dataclasses import dataclass
from typing import TYPE_CHECKING

import av
import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq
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

    def path(self, relative: str) -> str:
        """`hf://` path of a file in the root."""
        return f"datasets/{self.repo}@{self.revision}/{self.root}/{relative}"


@functools.cache
def filesystem() -> HfFileSystem:
    return HfFileSystem()


@functools.cache
def info(root: Root) -> dict:
    """The root's `meta/info.json`."""
    with filesystem().open(root.path("meta/info.json")) as handle:
        return json.load(handle)


@functools.cache
def _episode_files(root: Root) -> tuple[tuple[str, int, int], ...]:
    """Each episodes-table file with its first and last `episode_index`."""
    files = sorted(filesystem().glob(root.path("meta/episodes/chunk-*/file-*.parquet")))
    spans = []
    for name in files:
        column = pq.read_table(name, columns=["episode_index"], filesystem=filesystem())[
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
            table = pq.read_table(
                name, filters=[("episode_index", "=", episode)], filesystem=filesystem()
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
    table = pq.read_table(
        name, columns=wanted, filters=[("episode_index", "=", episode)], filesystem=filesystem()
    )
    return table.to_pandas().sort_values("frame_index").reset_index(drop=True)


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
    with filesystem().open(name, block_size=2**20) as handle, av.open(handle) as container:
        stream = container.streams.video[0]
        for index in wanted:
            target = start + index / fps
            container.seek(int(max(target - 1.0, 0.0) / stream.time_base), stream=stream)
            for frame in container.decode(stream):
                if frame.time is not None and frame.time >= target - 0.5 / fps:
                    out[index] = frame.to_ndarray(format="rgb24")
                    break
    return [out[i] for i in indices]


def video_span(root: Root, episode: int, key: str) -> dict[str, float]:
    """The episode's video segment against its rows: frames the segment holds minus rows, and the rows' time step.

    `frames_minus_rows` ≠ 0 (beyond ±1) means the video is not row-aligned (HoloAssist's stretch).
    """
    meta = episode_meta(root, episode)
    feature = f"observation.images.{key}"
    fps = float(info(root)["fps"])
    span = float(meta[f"videos/{feature}/to_timestamp"]) - float(
        meta[f"videos/{feature}/from_timestamp"]
    )
    rows = episode_rows(root, episode, ["timestamp"])["timestamp"].to_numpy(float)
    step = np.diff(rows)
    return {
        "frames_minus_rows": span * fps - len(rows),
        "row_dt_min": float(step.min()) if len(step) else float("nan"),
        "row_dt_max": float(step.max()) if len(step) else float("nan"),
    }
