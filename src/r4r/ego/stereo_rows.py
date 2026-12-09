"""Vertical offset between the two views of a rectified stereo head, per episode.

For each episode, a few inner frames of both cameras are decoded, SIFT features are matched
(ratio test), pairs that could be the same scene point on a rectified pair are kept (|dv| < 15 px,
non-negative disparity up to 2 px of noise), and the median `v_right - v_left` is the episode's row
offset. A constant offset over the frames is a principal-point (cy) error of the right camera.

Frames are read through byte ranges of the shared mp4 files: the Hub's resolve URL is followed once
per file (one Hub request) and the ranges go to the CDN location it redirects to.
"""

from __future__ import annotations

import io
import os
import time
from typing import TYPE_CHECKING

import av
import numpy as np

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

HUB = "https://huggingface.co"


# Seconds between two resolves of this process: the Hub's "resolvers" quota (20,000 per 5 min) is
# shared by every job and agent of the token, so parallel jobs spread their share over their processes
RESOLVE_INTERVAL = float(os.environ.get("R4R_RESOLVE_INTERVAL", "0"))
_last_resolve = [0.0]


class RangeFile(io.RawIOBase):
    """A read-only seekable file over HTTP byte ranges of a Hub file (resolve once, then CDN)."""

    def __init__(self, repo: str, path: str, revision: str = "main", block: int = 2**19) -> None:
        self.url = f"{HUB}/datasets/{repo}/resolve/{revision}/{path}"
        self.block = block
        self.pos = 0
        self.cache: dict[int, bytes] = {}
        self._resolve()

    def _session(self):  # noqa: ANN202
        import httpx

        if not hasattr(self, "_s"):
            self._s = httpx.Client(follow_redirects=False, timeout=120)
        return self._s

    def _resolve(self) -> None:
        token = os.environ.get("HF_TOKEN", "")
        for attempt in range(8):
            wait = _last_resolve[0] + RESOLVE_INTERVAL - time.time()
            if wait > 0:
                time.sleep(wait)
            _last_resolve[0] = time.time()
            r = self._session().head(self.url, headers={"Authorization": f"Bearer {token}"})
            if r.status_code == 429 or r.status_code >= 500:
                time.sleep(60 * (attempt + 1))
                continue
            if r.status_code >= 400:
                raise RuntimeError(f"{self.url}: HTTP {r.status_code}")
            self.cdn = r.headers.get("Location") or self.url
            if self.cdn.startswith("/"):
                self.cdn = HUB + self.cdn
            # a plain (non-LFS) file is served by the Hub itself: the ranges need the token too
            self.auth = {"Authorization": f"Bearer {token}"} if self.cdn.startswith(HUB) else {}
            size = r.headers.get("X-Linked-Size") or r.headers.get("Content-Length")
            self.size = int(size)
            return
        raise RuntimeError(f"{self.url}: resolve failed")

    def _get(self, k: int) -> bytes:
        if k in self.cache:
            return self.cache[k]
        start = k * self.block
        end = min(start + self.block, self.size) - 1
        import httpx

        for attempt in range(8):
            try:
                r = self._session().get(
                    self.cdn,
                    headers={"Range": f"bytes={start}-{end}", **self.auth},
                    follow_redirects=True,
                )
                if r.status_code in (401, 403):  # signed URL expired
                    self._resolve()
                    continue
                if r.status_code == 429 or r.status_code >= 500:
                    time.sleep(10 * (attempt + 1))
                    continue
                r.raise_for_status()
                data = r.content
                if len(data) != end - start + 1:
                    raise OSError("short read")
                break
            except (OSError, httpx.HTTPError):
                time.sleep(5 * (attempt + 1))
        else:
            raise RuntimeError(f"{self.url}: range {start}-{end} failed")
        if len(self.cache) > 64:
            self.cache.pop(next(iter(self.cache)))
        self.cache[k] = data
        return data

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

    def readinto(self, buffer) -> int:  # noqa: ANN001
        n = min(len(buffer), max(self.size - self.pos, 0))
        out, done = memoryview(buffer), 0
        while done < n:
            k, off = divmod(self.pos, self.block)
            chunk = self._get(k)[off : off + n - done]
            out[done : done + len(chunk)] = chunk
            done += len(chunk)
            self.pos += len(chunk)
        return done


def decode(  # noqa: C901
    container, starts_indices: Sequence[tuple[float, int]], fps: float, fmt: str = "gray"
) -> dict[float, np.ndarray]:  # noqa: ANN001
    """Frames (uint8 [H, W] grey, or `fmt` e.g. rgb24) at times `start + index / fps` from an open av container, in time order."""
    stream = container.streams.video[0]
    out: dict[float, np.ndarray] = {}
    targets = sorted({round(s + i / fps, 6) for s, i in starts_indices})
    last = None
    for target in targets:
        for back in (0.5 / fps, 1.0, 3.0):  # a corrupt packet near the keyframe: seek further back
            try:
                if back > 0.5 / fps or last is None or target - last > 1.0:
                    # backward seek: the last keyframe at or before the target
                    container.seek(int(max(target - back, 0.0) / stream.time_base), stream=stream)
                    frames = container.decode(stream)
                for frame in frames:
                    if frame.time is not None and frame.time >= target - 0.5 / fps:
                        out[target] = frame.to_ndarray(format=fmt)
                        last = frame.time
                        break
                break
            except av.error.InvalidDataError:
                last = None
    return out

    return out


def row_offset(left: Iterable[np.ndarray], right: Iterable[np.ndarray], sift=None) -> dict:  # noqa: ANN001
    """Median `v_right - v_left` over matched SIFT features of frame pairs, and its spread."""
    import cv2

    sift = sift or cv2.SIFT_create(1500)
    matcher = cv2.BFMatcher()
    dv, per = [], []
    for a, b in zip(left, right, strict=True):
        start = len(dv)
        k1, d1 = sift.detectAndCompute(a, None)
        k2, d2 = sift.detectAndCompute(b, None)
        if d1 is None or d2 is None or len(k1) < 2 or len(k2) < 2:
            per.append(None)
            continue
        for pair in matcher.knnMatch(d1, d2, k=2):
            if len(pair) != 2 or pair[0].distance >= 0.7 * pair[1].distance:
                continue
            p, q = k1[pair[0].queryIdx].pt, k2[pair[0].trainIdx].pt
            if abs(q[1] - p[1]) < 15 and p[0] - q[0] > -2:
                dv.append(q[1] - p[1])
        per.append(round(float(np.median(dv[start:])), 2) if len(dv) > start + 10 else None)
    if len(dv) < 20:
        return {"median_dv": None, "n": len(dv), "per_frame": per}
    dv = np.asarray(dv)
    med = float(np.median(dv))
    finite = [p for p in per if p is not None]
    return {"median_dv": round(med, 3), "mad": round(float(np.median(np.abs(dv - med))), 3), "n": len(dv),
            "frame_spread": round(float(np.ptp(finite)), 3) if finite else None, "per_frame": per}  # fmt: skip


def episodes(repo: str, path: str, revision: str, left: str, right: str, files: Sequence[str]):  # noqa: ANN201
    """Episode rows (index, length, both cameras' video file and start) from `meta/episodes` files."""
    import pandas as pd
    import pyarrow.parquet as pq

    cols = ["episode_index", "length"] + [f"videos/observation.images.{c}/{k}" for c in (left, right)
                                          for k in ("chunk_index", "file_index", "from_timestamp")]  # fmt: skip
    parts = []
    for f in files:
        with RangeFile(repo, f"{path}/{f}", revision, block=2**22) as h:
            parts.append(pq.ParquetFile(h).read(columns=cols).to_pandas())
    t = pd.concat(parts, ignore_index=True)
    t.columns = ["episode", "length", "lc", "lf", "ls", "rc", "rf", "rs"]
    return t.sort_values(["lc", "lf", "ls"]).reset_index(drop=True)


def measure_group(
    repo: str,
    path: str,
    revision: str,
    video_path: str,
    left: str,
    right: str,
    fps: float,
    rows,
    frames: int = 4,
) -> dict[int, dict]:  # noqa: ANN001
    """Row offsets of the episodes `rows` (sharing one left and one right video file)."""
    import av
    import cv2

    from r4r.ego.verify import inner_frames

    first = rows.iloc[0]
    name = lambda cam, c, f: (
        f"{path}/"
        + video_path.format(
            video_key=f"observation.images.{cam}", chunk_index=int(c), file_index=int(f)
        )
    )  # noqa: E731
    want_l, want_r, picks = [], [], {}
    for r in rows.itertuples():
        idx = inner_frames(int(r.length), frames)
        picks[int(r.episode)] = idx
        want_l += [(float(r.ls), i) for i in idx]
        want_r += [(float(r.rs), i) for i in idx]
    out: dict[int, dict] = {}
    try:
        with RangeFile(repo, name(left, first.lc, first.lf), revision) as hl, av.open(hl) as cl:
            gl = decode(cl, want_l, fps)
        with RangeFile(repo, name(right, first.rc, first.rf), revision) as hr, av.open(hr) as cr:
            gr = decode(cr, want_r, fps)
    except Exception as error:  # noqa: BLE001
        return {
            int(r.episode): {"error": f"{type(error).__name__}: {str(error)[:120]}"}
            for r in rows.itertuples()
        }
    sift = cv2.SIFT_create(1500)
    for r in rows.itertuples():
        e = int(r.episode)
        ts_l = [round(float(r.ls) + i / fps, 6) for i in picks[e]]
        ts_r = [round(float(r.rs) + i / fps, 6) for i in picks[e]]
        pairs = [(gl[a], gr[b]) for a, b in zip(ts_l, ts_r, strict=True) if a in gl and b in gr]
        if not pairs:
            out[e] = {"error": "no frames"}
            continue
        out[e] = row_offset([p[0] for p in pairs], [p[1] for p in pairs], sift) | {
            "frames": len(pairs)
        }
    return out
