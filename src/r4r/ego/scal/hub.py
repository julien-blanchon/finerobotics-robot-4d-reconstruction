"""Episode rows, per-frame columns and decoded frames of a published root, through resolve + CDN ranges.

No /api call except one `repo_tree` listing of `meta/episodes` per root (cached for a commit sha)."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from r4r.ego.lens import Lens
from r4r.ego.scal.compare import mk
from r4r.hubio import RangeFile, repo_tree

# Never the first or last frames of an episode (project rule): clips stay inside this share
INNER = (0.1, 0.9)


@dataclass
class Root:
    repo: str
    root: str
    revision: str = "main"
    cache: Path | None = None
    _files: dict[str, Any] = field(default_factory=dict)

    def _open(self, path: str) -> Any:
        import pyarrow.parquet as pq

        if path not in self._files:
            self._files[path] = pq.ParquetFile(RangeFile(self.repo, f"{self.root}/{path}", self.revision, keep=256))
        return self._files[path]

    def meta_files(self) -> list[str]:
        tree = repo_tree(self.repo, self.revision, f"{self.root}/meta/episodes", cache=self.cache)
        return sorted(e["path"][len(self.root) + 1 :] for e in tree if e["path"].endswith(".parquet"))

    def episodes(self, files: list[str], cam: str, extra: tuple[str, ...] = ()) -> list[dict]:
        """Episode rows (index, length, data file, video file and span) of `files`; `record()` reads the
        heavy `r4r/record` JSON of one row later."""
        key = f"videos/observation.images.{cam}"
        cols = ["episode_index", "length", "data/chunk_index", "data/file_index", f"{key}/chunk_index",
                f"{key}/file_index", f"{key}/from_timestamp", f"{key}/to_timestamp", *extra]  # fmt: skip
        out = []
        for path in files:
            pf = self._open(path)
            have = [c for c in cols if c in pf.schema_arrow.names]
            for i, row in enumerate(pf.read(columns=have).to_pylist()):
                row["video"] = (row.pop(f"{key}/chunk_index"), row.pop(f"{key}/file_index"))
                row["span"] = (row.pop(f"{key}/from_timestamp"), row.pop(f"{key}/to_timestamp"))
                row["_meta"] = (path, i)
                out.append(row)
        return out

    def record(self, episode: dict) -> dict:
        """The episode's `r4r/record` (read from its meta row group only), also kept in the row."""
        if "r4r/record" not in episode:
            path, i = episode["_meta"]
            pf = self._open(path)
            bounds = np.cumsum([0] + [pf.metadata.row_group(g).num_rows for g in range(pf.metadata.num_row_groups)])
            g = int(np.searchsorted(bounds, i, "right") - 1)
            table = pf.read_row_group(g, columns=["r4r/record"])
            episode["r4r/record"] = table.column(0)[i - int(bounds[g])].as_py()
        return json.loads(episode["r4r/record"] or "{}")

    def columns(self, episode: dict, names: list[str], frames: np.ndarray) -> dict[str, np.ndarray]:
        """Per-frame columns `names` at episode frame indices `frames` (row groups of its data file)."""
        path = f"data/chunk-{episode['data/chunk_index']:03d}/file-{episode['data/file_index']:03d}.parquet"
        pf = self._open(path)
        index = pf.read(columns=["episode_index", "frame_index"])
        ep = index.column("episode_index").to_numpy()
        fi = index.column("frame_index").to_numpy()
        rows = np.flatnonzero(ep == episode["episode_index"])
        want = rows[np.searchsorted(fi[rows], frames)]
        bounds = np.cumsum([0] + [pf.metadata.row_group(i).num_rows for i in range(pf.metadata.num_row_groups)])
        groups = sorted({int(np.searchsorted(bounds, r, "right") - 1) for r in want})
        table = pf.read_row_groups(groups, columns=names)
        # Position of each wanted row in the concatenation of the chosen row groups
        offsets = {g: int(sum(bounds[h + 1] - bounds[h] for h in groups if h < g)) for g in groups}
        owner = np.searchsorted(bounds, want, "right") - 1
        local = np.array([offsets[int(g)] + r - bounds[g] for r, g in zip(want, owner, strict=True)])
        return {n: np.stack(table.column(n).to_numpy(zero_copy_only=False)[local]) for n in names}

    def frames(self, episode: dict, cam: str, indices: np.ndarray, fps: float) -> list[np.ndarray]:
        """RGB frames at episode frame `indices` (sorted), one seek then sequential decode."""
        import av

        chunk, file = episode["video"]
        path = f"videos/observation.images.{cam}/chunk-{chunk:03d}/file-{file:03d}.mp4"
        start = episode["span"][0]
        want = {int(i) for i in indices}
        out: dict[int, np.ndarray] = {}
        with av.open(RangeFile(self.repo, f"{self.root}/{path}", self.revision, block=2**21, keep=64)) as box:
            stream = box.streams.video[0]
            stream.thread_type = "AUTO"
            t0 = start + min(want) / fps
            box.seek(int(max(t0 - 1.0, 0) / stream.time_base), stream=stream, backward=True)
            last = max(want)
            for frame in box.decode(stream):
                t = float(frame.pts * stream.time_base)
                k = int(round((t - start) * fps))
                if k in want and k not in out:
                    out[k] = frame.to_ndarray(format="rgb24")
                if k >= last:
                    break
        return [out[int(i)] for i in indices if int(i) in out]


def record_lens(rec: dict, cam: str) -> Lens | None:
    """The recorded lens of an episode record (`cameras.<cam>.calibration`), at the delivered raster."""
    cal = (rec.get("cameras", {}).get(cam) or {}).get("calibration")
    if not cal or cal.get("params") is None or any(p is None for p in cal["params"]):
        return None
    model = cal["model"]
    fx, fy, cx, cy, *coeffs = cal["params"]
    if model == "pinhole":
        coeffs = (list(coeffs) + [0.0, 0.0, 0.0])[:3]
    return mk(model, fx, fy, cx, cy, tuple(float(c) for c in coeffs), int(cal["width"]), int(cal["height"]))


def clip(length: int, count: int, stride: int, rng: np.random.Generator) -> np.ndarray:
    """`count` frame indices `stride` apart inside the inner share of an episode of `length` frames."""
    lo, hi = int(INNER[0] * length) + 1, int(INNER[1] * length) - 1
    span = (count - 1) * stride
    if hi - lo < span:
        stride = max(1, (hi - lo) // max(count - 1, 1))
        span = (count - 1) * stride
    start = int(rng.integers(lo, max(lo + 1, hi - span)))
    return start + stride * np.arange(count)
