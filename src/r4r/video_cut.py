"""A LeRobot v3 video file without the episodes an export removes (`r4r.export videos`,
docs/output-spec.md 'Removed episodes'): the kept episodes' frames, in their order, on a new
timeline from 0, so the file holds no footage of a removed episode and each kept episode's
`from_timestamp` / `to_timestamp` are the sums of the lengths before it.

- **Stream copy** when every cut lies on a clean keyframe (a keyframe presented after every
  earlier packet and before every later one, as `lerobot.datasets.dataset_tools` checks): the
  packets are copied, the frames are bit-identical.
- **Re-encode** otherwise, with the source's codec, pixel format and keyframe interval (the
  video feature's `video.*` settings when `meta/info.json` records them), a keyframe on every
  episode's first frame (a later removal can copy), quality-first rate control capped at the
  source's own bitrate so the file never grows past its share of the source; a retry raises
  the cap, never past the file's byte budget (`cut`'s `budget`: the larger of the source and
  `video_files_size_in_mb`).
- **Checked** before it is kept: the written file decodes to exactly the kept frames on the
  new timeline (one frame per 1/fps), and sampled frames (first, middle, last of every episode)
  match the source: identical for a copy, PSNR >= `MIN_PSNR` for a re-encode; at the byte
  budget, every sample >= `FLOOR_PSNR` with their median >= `MEDIAN_PSNR` (noisy footage:
  hiw-500's D405 wrists give 29.4 dB on one of 78 samples at the source's rate, median 42.4 dB,
  and 31.5 dB at twice its rate, a file of 1.7 times the source).

LeRobot's own `delete_episodes` cuts the same way and keeps each file's path; a file only
shrinks, so it stays under `video_files_size_in_mb`."""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Iterator

# a re-encode under MIN_PSNR is done again with twice the bitrate cap and crf - 4 (abc-848x480
# file-271: 30.9 dB at the source's rate), at most this many times in all
REENCODE_ATTEMPTS = 3
MIN_PSNR = 32.0  # dB, re-encoded sampled frames against the source (a second generation)
FLOOR_PSNR = 28.0  # dB, the worst sample accepted once the byte budget is spent
MEDIAN_PSNR = 36.0  # dB, the samples' median accepted then
ENCODERS = {"h264": "libx264", "hevc": "libx265", "av1": "libsvtav1"}
QUALITY = {"libx264": 18, "libx265": 20, "libsvtav1": 28}  # crf when the info records none


class QualityError(ValueError):
    """Re-encoded sampled frames under `MIN_PSNR` against the source; `check` is what `verify`
    would have returned (worst and median sample)."""

    def __init__(self, message: str, check: dict) -> None:
        super().__init__(message)
        self.check = check


class SourceError(ValueError):
    """Kept frames of a source file the decoder cannot give (a packet it refuses:
    `InvalidDataError` from `avcodec_send_packet`, vista fastumi-pro-40fps); `episodes`: the
    kept episodes they belong to, to exclude as a source fault."""

    def __init__(self, message: str, episodes: list[int] | None = None) -> None:
        super().__init__(message)
        self.episodes = episodes or []


@dataclass(frozen=True)
class Segment:
    """A kept episode's part of a source video file (seconds, `meta/episodes` columns)."""

    episode: int
    start: float
    stop: float
    length: int


def frame_times(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, Fraction]:
    """Every frame's presentation time (s), in presentation order, and per packet in decode
    order its pts and keyframe flag, with the stream's time base (packets only, no decode)."""

    import av

    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        base = Fraction(stream.time_base)
        pts, keys = [], []
        for packet in container.demux(stream):
            if packet.size == 0:
                continue
            if packet.pts is None:
                raise ValueError(f"{path}: a packet without pts")
            pts.append(int(packet.pts))
            keys.append(bool(packet.is_keyframe))
    decode = np.asarray(pts, np.int64)
    return np.sort(decode) * float(base), decode, np.asarray(keys, bool), base


def frame_ranges(times: np.ndarray, segments: list[Segment], fps: float) -> list[tuple[int, int]]:
    """Each segment's frames [a, b) in presentation order: those presented within half a frame
    of [start, stop); their count must be the episode's length."""

    half = 0.5 / fps
    out = []
    for s in segments:
        a = int(np.searchsorted(times, s.start - half))
        b = int(np.searchsorted(times, s.stop - half))
        if b - a != s.length:
            raise ValueError(
                f"episode {s.episode}: {b - a} frames in [{s.start:.4f}, {s.stop:.4f}) s, "
                f"length {s.length}"
            )
        out.append((a, b))
    if any(b0 > a1 for (_, b0), (a1, _) in itertools.pairwise(out)):
        raise ValueError("segments overlap or are out of order")
    return out


def clean_cuts(decode_pts: np.ndarray, keys: np.ndarray, ranges: list[tuple[int, int]]) -> bool:
    """Whether every cut is a clean keyframe (module doc): there the decode-order packet index
    is the presentation index, and no kept packet references a dropped one."""

    n = len(decode_pts)
    before = np.concatenate([[-np.inf], np.maximum.accumulate(decode_pts.astype(np.float64))])
    after = np.concatenate(
        [np.minimum.accumulate(decode_pts[::-1].astype(np.float64))[::-1], [np.inf]]
    )

    def clean(i: int) -> bool:
        return i == n or (keys[i] and before[i] < decode_pts[i] == after[i])

    return all(clean(a) and clean(b) for a, b in ranges)


def _copy(source: Path, target: Path, ranges: list[tuple[int, int]], fps: float) -> None:
    import av

    with (
        av.open(str(source)) as inp,
        av.open(str(target), "w", options={"movflags": "faststart"}) as out,
    ):
        stream = inp.streams.video[0]
        tick = round(1 / fps / stream.time_base)
        copy = out.add_stream_from_template(stream, opaque=True)
        offsets: list[int] = []
        index, k = 0, 0
        for packet in inp.demux(stream):
            if packet.size == 0:
                continue
            while k < len(ranges) and index >= ranges[k][1]:
                k += 1
            if k == len(ranges):
                break
            if index >= ranges[k][0]:
                if len(offsets) <= k:
                    offsets.append(sum(y - x for x, y in ranges[:k]) * tick - packet.pts)
                packet.pts += offsets[k]
                if packet.dts is not None:
                    packet.dts += offsets[k]
                # every packet its duration: the muxer writes the last one's, else 0 and the
                # mp4's last frame falls outside the stream (rby1-open file-408: 9256 of 9257)
                packet.duration = tick
                packet.stream = copy
                out.mux(packet)
            index += 1


def _settings(
    stream: object,
    info: dict | None,
    keys: np.ndarray,
    decode_pts: np.ndarray,
    base: Fraction,
    fps: float,
    size: int,
    attempt: int = 0,
    budget: int | None = None,
) -> tuple[str, str, dict[str, str]]:
    """Encoder, pixel format and options for a re-encode (module doc); a later `attempt` (the
    sampled frames under `MIN_PSNR`) doubles the bitrate cap and lowers the crf by 4 each time,
    the cap never past `budget` bytes over the source's duration (default: the source's size).
    Options hold `at_budget` "1" when the cap is the budget's."""

    info = info or {}
    name = stream.codec_context.name  # type: ignore[attr-defined]
    encoder = ENCODERS.get(str(info.get("video.codec") or name), ENCODERS.get(name))
    if encoder is None:
        raise ValueError(f"no encoder for codec {name}")
    pix_fmt = str(info.get("video.pix_fmt") or stream.codec_context.pix_fmt)  # type: ignore[attr-defined]
    key_pts = np.sort(decode_pts[keys])
    gap = np.diff(key_pts) * float(base) * fps
    gop = int(info.get("video.g") or (round(float(np.median(gap))) if len(gap) else 2))
    crf = info.get("video.crf") if info.get("video.crf") is not None else QUALITY[encoder]
    crf = max(int(crf) - 4 * attempt, 0)
    seconds = len(decode_pts) / fps
    # capped at the source's mean bitrate: the file stays under its share of the source (a
    # second generation at that rate: 33.7 dB on abc-640x480, x264 crf 18)
    rate = 2**attempt * size * 8 / max(seconds, 1e-6) / 1000
    # 5 % for the container and the rate control's overshoot
    most = 0.95 * max(budget or size, size) * 8 / max(seconds, 1e-6) / 1000
    kbps = max(int(min(rate, most)), 50)
    options = {"g": str(max(gop, 1)), "crf": str(crf)}
    if info.get("video.preset") is not None:
        options["preset"] = str(info["video.preset"])
    if encoder == "libx264":
        options |= {"maxrate": f"{kbps}k", "bufsize": f"{2 * kbps}k"}
    elif encoder == "libx265":
        options["x265-params"] = f"vbv-maxrate={kbps}:vbv-bufsize={2 * kbps}:log-level=error"
    else:
        options["svtav1-params"] = f"mbr={kbps}"
    if rate >= most:
        options["at_budget"] = "1"
    return encoder, pix_fmt, options


def decoded(path: Path) -> Iterator[object]:
    """The frames of `path` in presentation order; a packet the decoder refuses is skipped (its
    frame missing: `indexed` gives each frame its index from its time, not its rank)."""

    import av

    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        for packet in container.demux(stream):
            try:
                frames = packet.decode()
            except av.error.InvalidDataError:
                continue
            yield from frames


def indexed(path: Path, times: np.ndarray) -> Iterator[tuple[int, object]]:
    """Each decodable frame of `path` with its presentation index (`times`: `frame_times`'s,
    sorted): the source time nearest the frame's, so a skipped packet shifts nothing."""

    rank = -1
    for frame in decoded(path):
        rank += 1
        t = getattr(frame, "time", None)
        if t is None or not len(times):
            yield rank, frame
            continue
        i = int(np.searchsorted(times, t))
        if i > 0 and (i == len(times) or t - times[i - 1] < times[i] - t):
            i -= 1
        rank = i
        yield i, frame


def _reencode(
    source: Path,
    target: Path,
    ranges: list[tuple[int, int]],
    fps: float,
    info: dict | None,
    attempt: int = 0,
    swap: bool = False,
    budget: int | None = None,
) -> dict[str, str]:
    import av

    times, decode_pts, keys, base = frame_times(source)
    starts = {a for a, _ in ranges}
    rate = Fraction(fps).limit_denominator(1001)
    with av.open(str(source)) as probe:
        stream = probe.streams.video[0]
        size = source.stat().st_size
        encoder, pix_fmt, options = _settings(
            stream, info, keys, decode_pts, base, fps, size, attempt, budget
        )
        at_budget = options.pop("at_budget", None)
        width, height = stream.codec_context.width, stream.codec_context.height
    with av.open(str(target), "w", options={"movflags": "faststart"}) as out:
        video = out.add_stream(encoder, rate=rate, options=options)
        video.width, video.height, video.pix_fmt = width, height, pix_fmt
        video.time_base = 1 / rate
        k, written, seen = 0, 0, set()
        for index, frame in indexed(source, times):
            while k < len(ranges) and index >= ranges[k][1]:
                k += 1
            if k == len(ranges):
                break
            if index < ranges[k][0] or index in seen:
                continue
            seen.add(index)
            if swap:  # red and blue back in place (docs/video-color-fix.md)
                rgb = frame.to_ndarray(format="rgb24")[..., ::-1]  # type: ignore[attr-defined]
                frame = av.VideoFrame.from_ndarray(np.ascontiguousarray(rgb), format="rgb24")
            new = frame.reformat(width=width, height=height, format=pix_fmt)  # type: ignore[attr-defined]
            new.pts, new.time_base = written, 1 / rate
            new.pict_type = (
                av.video.frame.PictureType.I if index in starts else av.video.frame.PictureType.NONE
            )
            for packet in video.encode(new):
                out.mux(packet)
            written += 1
        for packet in video.encode():
            out.mux(packet)
    missing = [i for a, b in ranges for i in range(a, b) if i not in seen]
    if missing:
        raise SourceError(f"{source.name}: {len(missing)} kept frames undecodable", missing)
    return {"encoder": encoder, "pix_fmt": pix_fmt} | options | (
        {"at_budget": at_budget} if at_budget else {}
    )


def _psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return math.inf if mse == 0 else 10 * math.log10(255.0**2 / mse)


def _samples(
    source: Path, ranges: list[tuple[int, int]], swap: bool = False
) -> tuple[dict[int, np.ndarray], list[int]]:
    """The source's first, middle and last frame of every kept range, by written index, and per
    range its frames the decoder flags corrupt (a broken source stream: abc-640x480 file-741
    decodes to garbage after a removed episode). A range with a corrupt frame gives no sample:
    its copy or re-encode is as broken as the source, which is a source fault, not the cut's."""

    wanted: dict[int, tuple[int, int]] = {}  # source index -> (range, written index)
    written = 0
    for k, (a, b) in enumerate(ranges):
        for i in {a, (a + b - 1) // 2, b - 1}:
            wanted[i] = (k, written + i - a)
        written += b - a
    samples: dict[int, tuple[int, np.ndarray]] = {}
    corrupt = [0] * len(ranges)
    k = 0
    times, *_ = frame_times(source)
    for index, frame in indexed(source, times):
        while k < len(ranges) and index >= ranges[k][1]:
            k += 1
        if k == len(ranges):
            break
        if index >= ranges[k][0] and frame.is_corrupt:  # type: ignore[attr-defined]
            corrupt[k] += 1
        if index in wanted:
            r, at = wanted[index]
            rgb = frame.to_ndarray(format="rgb24")  # type: ignore[attr-defined]
            samples[at] = (r, rgb[..., ::-1] if swap else rgb)
    return {at: a for at, (r, a) in samples.items() if not corrupt[r]}, corrupt


def verify(
    source: Path,
    target: Path,
    ranges: list[tuple[int, int]],
    fps: float,
    exact: bool,
    swap: bool = False,
) -> dict[str, float]:
    """The written file decodes to exactly the kept frames on the new timeline, and sampled
    frames match the source (module doc). Raises when not."""

    total = sum(b - a for a, b in ranges)
    times, *_ = frame_times(target)
    if len(times) != total:
        raise ValueError(f"{target.name}: {len(times)} frames, {total} kept")
    drift = float(np.abs(times - np.arange(total) / fps).max(initial=0.0))
    if drift > 0.25 / fps:
        raise ValueError(f"{target.name}: frame times off the 1/fps grid by {drift:.4f} s")
    samples, corrupt = _samples(source, ranges, swap)
    values, count = [], 0
    for index, frame in enumerate(decoded(target)):
        count += 1
        if index in samples:
            values.append(_psnr(samples[index], frame.to_ndarray(format="rgb24")))  # type: ignore[attr-defined]
    worst = min(values, default=math.inf)
    if count != total:
        raise ValueError(f"{target.name}: {count} frames decode, {total} kept")
    if exact and worst != math.inf:
        raise ValueError(f"{target.name}: copied frames differ from the source ({worst:.1f} dB)")
    check = {
        "frames": float(total),
        "psnr_min": worst,
        "psnr_median": float(np.median(values)) if values else math.inf,
        "drift_s": drift,
        "corrupt": corrupt,
    }
    if worst < MIN_PSNR:
        raise QualityError(
            f"{target.name}: sampled frames differ from the source ({worst:.1f} dB)", check
        )
    return check


def cut(
    source: Path,
    target: Path,
    segments: list[Segment],
    fps: float,
    info: dict | None = None,
    swap: bool = False,
    budget: int | None = None,
) -> dict:
    """`target`: `source` with only `segments` (module doc), checked; returns how, and each
    kept episode's new (from, to) timestamps. `swap`: the source stores BGR as RGB (the priors'
    `video_rb_swap`): always re-encoded, red and blue swapped back, checked against the
    source swapped. `budget`: the most bytes a re-encode may take (default: the source's)."""

    times, decode_pts, keys, _ = frame_times(source)
    ranges = frame_ranges(times, segments, fps)
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(f".{target.name}.partial.mp4")
    if not swap and clean_cuts(decode_pts, keys, ranges):
        method, settings = "copy", {}
        _copy(source, partial, ranges, fps)
        check = verify(source, partial, ranges, fps, exact=True)
    else:
        method = "reencode+rb_swap" if swap else "reencode"
        for attempt in range(REENCODE_ATTEMPTS):
            try:
                settings = _reencode(source, partial, ranges, fps, info, attempt, swap, budget)
            except SourceError as error:  # the kept frames' episodes, named
                frames = error.episodes  # presentation indices here
                episodes = sorted({s.episode for s, (a, b) in zip(segments, ranges, strict=True)
                                   for i in frames if a <= i < b})  # fmt: skip
                partial.unlink(missing_ok=True)
                raise SourceError(
                    f"{source}: {len(frames)} kept frames undecodable (source frames "
                    f"{frames[0]}-{frames[-1]}), episodes {episodes}: a source fault, exclude them",
                    episodes,
                ) from error
            try:
                check = verify(source, partial, ranges, fps, exact=False, swap=swap)
                break
            except QualityError as error:
                if attempt < REENCODE_ATTEMPTS - 1 and not settings.get("at_budget"):
                    continue
                # no more bytes to spend: the floor (module doc)
                worst, median = error.check["psnr_min"], error.check["psnr_median"]
                if worst < FLOOR_PSNR or median < MEDIAN_PSNR:
                    raise
                check = error.check
                break
    partial.replace(target)
    corrupt = check.pop("corrupt")
    check["source_corrupt"] = {
        str(s.episode): n for s, n in zip(segments, corrupt, strict=True) if n
    }
    timeline, at = {}, 0
    for s in segments:
        timeline[s.episode] = (at / fps, (at + s.length) / fps)
        at += s.length
    return {
        "method": method,
        "settings": settings,
        "bytes": target.stat().st_size,
        "source_bytes": source.stat().st_size,
        "source_frames": len(times),
        "timestamps": {str(e): list(v) for e, v in timeline.items()},
    } | check
