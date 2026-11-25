"""Production step `headtags`: a worn head camera posed per frame from the marker cubes of the
handheld devices it sees, the shard rewritten.

HiFi-UMI 2K records both hands' poses in one world frame (the head rig's offline SLAM) but not
the head itself, so its two head cameras have no pose (`priors/onboarding/umi.md`, 'HiFi-UMI
head cameras'). Each device carries a cube of ArUco tags (`DICT_4X4_50`, ids 2-5 on the left
hand, 6-9 on the right) that the head cameras see in practically every frame. With the tags'
poses on their devices and the main camera's lens calibrated once (`calibration`, fitted on 20
episodes: 0.49 px median corner error), every frame's head pose follows from the corners:

1. **Detect** the tags in every frame of the main camera (`camera`) but the first and last.
2. **Solve** per frame: world from camera by Gauss-Newton on the corners of every detected tag
   (each tag's world pose is its device's recorded pose times its pose on the device), Huber
   `huber` px, from the best single-tag PnP start.
3. **Keep** a frame when it has at least `min_tags` tags and its median corner error is at most
   `max_px`.
4. **Smooth** over time: a Gaussian of `sigma` frames over the kept frames (translation; the
   rotation as a weighted quaternion mean); frames up to `gap` frames from a kept frame are
   interpolated or held, farther ones (and the episode when fewer than `min_share` of its
   frames are kept) are NaN.

The head floating chain (`FloatingPose.posed_later`, priors `floating` with no feature, named
`head`) is NaN after the reconstruction; this step writes `observation.base.<head>.pose` and the
pose of every camera on that link (`observation.camera.<cam>.pose` = head · the camera's held
mount), so the published replay reproduces them. The record of each episode (`headtags`) holds
the kept share, the corner error (median, p90), the posed share and the seconds.

    python -m r4r.headtags SHARD [--dataset NAME]   # one shard, in place (resumable)
"""

from __future__ import annotations

import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import pyarrow as pa

DICTIONARIES = ("DICT_4X4_50",)
# Corners of a tag of side 1 in its own frame, in ArUco's order (top-left, clockwise; x right,
# y up, z out of the tag)
CORNERS = np.array([[-0.5, 0.5, 0.0], [0.5, 0.5, 0.0], [0.5, -0.5, 0.0], [-0.5, -0.5, 0.0]])
CHUNK = 64  # frames decoded per batch


@dataclass(frozen=True, slots=True)
class HeadConfig:
    """The `headtags` entry of a dataset in `priors/production.json`."""

    # Priors-relative JSON: `dictionary`, `size` (m), `tags` {id: {"device": <base name>,
    # "pose": 4x4 device_from_tag}}
    calibration: str
    camera: str = "head_main"
    head: str = "head"  # the floating chain's name (its base feature, its cameras' link)
    min_tags: int = 2
    max_px: float = 2.0
    huber: float = 1.5
    iters: int = 12
    sigma: float = 1.5
    gap: int = 12
    min_share: float = 0.5

    @classmethod
    def parse(cls, raw: dict[str, object]) -> HeadConfig:
        unknown = set(raw) - set(cls.__slots__)
        if unknown:
            raise ValueError(f"headtags: unknown fields {sorted(unknown)}")
        return cls(**raw)  # type: ignore[arg-type]


@dataclass(frozen=True, slots=True)
class Calibration:
    dictionary: str
    size: float
    device: dict[int, str]  # tag -> device base name
    pose: dict[int, np.ndarray]  # tag -> device_from_tag [4, 4]

    @classmethod
    def load(cls, path: Path) -> Calibration:
        raw = json.loads(path.read_text())
        tags = {int(k): v for k, v in raw["tags"].items()}
        return cls(
            raw["dictionary"],
            float(raw["size"]),
            {k: v["device"] for k, v in tags.items()},
            {k: np.array(v["pose"], dtype=np.float64) for k, v in tags.items()},
        )


@dataclass(frozen=True, slots=True)
class Lens:
    """OpenCV fisheye (Kannala-Brandt) intrinsics."""

    fx: float
    fy: float
    cx: float
    cy: float
    k: tuple[float, float, float, float]

    @property
    def matrix(self) -> np.ndarray:
        return np.array([[self.fx, 0, self.cx], [0, self.fy, self.cy], [0, 0, 1.0]])


# Detection ----------------------------------------------------------------------------------


def detector(dictionary: str):  # noqa: ANN201
    import cv2

    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    return cv2.aruco.ArucoDetector(
        cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dictionary)), params
    )


def detect(det: object, gray: np.ndarray, wanted: set[int]) -> dict[int, np.ndarray]:
    """Tag id -> corners [4, 2] (px) of the wanted tags in a grey image."""

    corners, ids, _ = det.detectMarkers(gray)  # type: ignore[attr-defined]
    if ids is None:
        return {}
    return {
        int(i): c.reshape(4, 2).astype(np.float64)
        for i, c in zip(ids.ravel(), corners, strict=True)
        if int(i) in wanted
    }


# Geometry -----------------------------------------------------------------------------------


def project(lens: Lens, points: np.ndarray) -> np.ndarray:
    """Camera-frame points [..., 3] -> pixels [..., 2] (fisheye; behind the camera too)."""

    x, y, z = points[..., 0], points[..., 1], points[..., 2]
    r = np.maximum(np.hypot(x, y), 1e-12)
    th = np.arctan2(r, z)
    t2 = th * th
    k1, k2, k3, k4 = lens.k
    thd = th * (1 + k1 * t2 + k2 * t2**2 + k3 * t2**3 + k4 * t2**4)
    return np.stack([lens.fx * thd / r * x + lens.cx, lens.fy * thd / r * y + lens.cy], -1)


def _exp(w: np.ndarray) -> np.ndarray:
    """Rotation vectors [..., 3] -> matrices [..., 3, 3]."""

    th = np.linalg.norm(w, axis=-1, keepdims=True)
    k = w / np.maximum(th, 1e-12)
    zero = np.zeros_like(k[..., 0])
    K = np.stack(
        [
            np.stack([zero, -k[..., 2], k[..., 1]], -1),
            np.stack([k[..., 2], zero, -k[..., 0]], -1),
            np.stack([-k[..., 1], k[..., 0], zero], -1),
        ],
        -2,
    )
    s, c = np.sin(th)[..., None], np.cos(th)[..., None]
    return np.eye(3) + s * K + (1 - c) * (K @ K)


def _pnp(lens: Lens, corners: np.ndarray, size: float) -> np.ndarray | None:
    """camera_from_tag of one tag (IPPE on the undistorted corners)."""

    import cv2

    u = cv2.fisheye.undistortPoints(
        corners.reshape(1, 4, 2), lens.matrix, np.array(lens.k, dtype=np.float64)
    ).reshape(4, 2)
    ok, rv, tv = cv2.solvePnP(CORNERS * size, u, np.eye(3), None, flags=cv2.SOLVEPNP_IPPE_SQUARE)
    if not ok:
        return None
    out = np.eye(4)
    out[:3, :3] = cv2.Rodrigues(rv)[0]
    out[:3, 3] = tv.ravel()
    return out


def _errors(
    lens: Lens, head: np.ndarray, world_tag: np.ndarray, uv: np.ndarray, size: float
) -> np.ndarray:
    """Mean corner error (px) per observation [N] of world_from_camera `head` [N, 4, 4]."""

    camera_tag = np.linalg.inv(head) @ world_tag
    points = (
        np.einsum("nij,kj->nki", camera_tag[:, :3, :3], CORNERS * size) + camera_tag[:, None, :3, 3]
    )
    return np.linalg.norm(project(lens, points) - uv, axis=-1).mean(-1)


def solve_frame(
    lens: Lens, world_tag: np.ndarray, uv: np.ndarray, size: float, huber: float, iters: int
) -> tuple[np.ndarray, float]:
    """world_from_camera of one frame from its tags (`world_tag` [N, 4, 4], `uv` [N, 4, 2]) and
    the median per-tag corner error (px)."""

    best: tuple[float, np.ndarray] | None = None
    for n in range(len(uv)):
        camera_tag = _pnp(lens, uv[n], size)
        if camera_tag is None:
            continue
        start = world_tag[n] @ np.linalg.inv(camera_tag)
        error = float(
            np.median(_errors(lens, np.broadcast_to(start, world_tag.shape), world_tag, uv, size))
        )
        if best is None or error < best[0]:
            best = (error, start)
    if best is None:
        return np.full((4, 4), np.nan), math.inf
    head = best[1]
    target = uv.reshape(-1)
    lam = 1e-3

    def residual(h: np.ndarray) -> np.ndarray:
        e = np.linalg.inv(h) @ world_tag
        points = np.einsum("nij,kj->nki", e[:, :3, :3], CORNERS * size) + e[:, None, :3, 3]
        return project(lens, points).reshape(-1) - target

    def moved(h: np.ndarray, d: np.ndarray) -> np.ndarray:
        out = h.copy()
        out[:3, :3] = h[:3, :3] @ _exp(d[:3])
        out[:3, 3] = h[:3, 3] + h[:3, :3] @ d[3:]
        return out

    def cost(r: np.ndarray) -> tuple[float, np.ndarray]:
        a = np.abs(r)
        w = np.where(a < huber, 1.0, huber / np.maximum(a, 1e-9))
        return float((w * r * r).sum()), w

    r = residual(head)
    c, w = cost(r)
    eps = 1e-6
    for _ in range(iters):
        J = np.stack([(residual(moved(head, eps * np.eye(6)[j])) - r) / eps for j in range(6)], 1)
        A = J.T @ (w[:, None] * J)
        b = J.T @ (w * r)
        improved = False
        for _ in range(8):
            d = -np.linalg.solve(A + lam * np.diag(np.diag(A)) + 1e-12 * np.eye(6), b)
            h2 = moved(head, d)
            r2 = residual(h2)
            c2, w2 = cost(r2)
            if c2 < c:
                head, r, w, lam, improved = h2, r2, w2, lam / 3, (c - c2) > 1e-9 * c
                c = c2
                break
            lam *= 5
        if not improved:
            break
    per_tag = np.linalg.norm(r.reshape(-1, 4, 2), axis=-1).mean(-1)
    return head, float(np.median(per_tag))


def _quat(R: np.ndarray) -> np.ndarray:
    """w, x, y, z of a rotation matrix."""

    import torch

    from r4r.geometry import se3

    return se3.matrix_to_quaternion(torch.from_numpy(R[None])).numpy()[0]


def _matrix(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def smooth(kept: dict[int, np.ndarray], count: int, sigma: float, gap: int) -> np.ndarray:
    """[count, 4, 4] poses over time from the kept frames' poses (module doc, step 4)."""

    out = np.full((count, 4, 4), np.nan)
    if not kept:
        return out
    frames = np.array(sorted(kept))
    P = np.stack([kept[t][:3, 3] for t in frames])
    Q = np.stack([_quat(kept[t][:3, :3]) for t in frames])
    for i in range(1, len(Q)):  # one hemisphere along the episode
        if np.dot(Q[i], Q[i - 1]) < 0:
            Q[i] = -Q[i]
    for t in range(count):
        j = np.searchsorted(frames, t)
        near = min(abs(frames[min(j, len(frames) - 1)] - t), abs(frames[max(j - 1, 0)] - t))
        if near > gap:
            continue
        w = np.exp(-0.5 * ((frames - t) / sigma) ** 2)
        if w.sum() < 1e-6:  # in a gap wider than the kernel: linear between its two ends
            w = np.zeros(len(frames))
            if j == 0 or j == len(frames):
                w[min(j, len(frames) - 1)] = 1.0
            else:
                a, b = frames[j - 1], frames[j]
                w[j - 1], w[j] = (b - t) / (b - a), (t - a) / (b - a)
        w = w / w.sum()
        q = (w[:, None] * Q).sum(0)
        out[t, :3, :3] = _matrix(q / np.linalg.norm(q))
        out[t, :3, 3] = (w[:, None] * P).sum(0)
        out[t, 3] = (0, 0, 0, 1)
    return out


def episode(
    gray: dict[int, np.ndarray],
    devices: dict[str, np.ndarray],
    count: int,
    lens: Lens,
    calibration: Calibration,
    config: HeadConfig,
) -> tuple[np.ndarray, dict[str, object]]:
    """The head's world pose per frame [count, 4, 4] (NaN where unknown) from grey frames by
    frame index (never the first or last) and each device's world pose [count, 4, 4] by base
    name, with the episode's statistics."""

    det = detector(calibration.dictionary)
    wanted = set(calibration.pose)
    kept: dict[int, np.ndarray] = {}
    errors = []
    seen = 0
    for t, image in gray.items():
        tags = detect(det, image, wanted)
        tags = {
            k: c for k, c in tags.items() if np.isfinite(devices[calibration.device[k]][t]).all()
        }
        if not tags:
            continue
        seen += 1
        ids = sorted(tags)
        world_tag = np.stack([devices[calibration.device[k]][t] @ calibration.pose[k] for k in ids])
        uv = np.stack([tags[k] for k in ids])
        head, px = solve_frame(lens, world_tag, uv, calibration.size, config.huber, config.iters)
        errors.append(px)
        if len(ids) >= config.min_tags and px <= config.max_px:
            kept[t] = head
    share = len(kept) / max(len(gray), 1)
    poses = (
        smooth(kept, count, config.sigma, config.gap)
        if share >= config.min_share
        else np.full((count, 4, 4), np.nan)
    )
    posed = float(np.isfinite(poses[:, 0, 0]).mean())
    stats: dict[str, object] = {
        "frames": len(gray),
        "seen": seen,
        "kept": len(kept),
        "kept_share": round(share, 4),
        "px": round(float(np.median(errors)), 3) if errors else None,
        "px_p90": round(float(np.percentile(errors, 90)), 3) if errors else None,
        "posed": round(posed, 4),
    }
    return poses, stats


# Shard I/O ----------------------------------------------------------------------------------


def _gray_frames(root: Path, number: int, frames: list[int], camera: str) -> dict[int, np.ndarray]:
    import cv2

    from r4r.data.lerobot import keyframes

    out = {}
    for i in range(0, len(frames), CHUNK):
        part = frames[i : i + CHUNK]
        images = keyframes(root, number, part, [camera])[camera].permute(0, 2, 3, 1).numpy()
        for t, image in zip(part, images, strict=True):
            out[t] = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    return out


def _lens(part: pa.Table, camera: str) -> Lens:
    from r4r.checks.scene import _column

    fx, fy, cx, cy = (float(v) for v in _column(part, f"observation.camera.{camera}.intrinsics")[0])
    k = tuple(float(v) for v in _column(part, f"observation.camera.{camera}.distortion")[0])
    return Lens(fx, fy, cx, cy, k)  # type: ignore[arg-type]


def correct_shard(dataset: str, root: Path, path: Path, config: HeadConfig) -> dict[str, float]:
    """Rewrite one shard with every episode's head poses and record them (`headtags` in each
    episode's summary); skipped when every record has one. Returns seconds per part."""

    import pyarrow.parquet as pq

    from r4r.checks.scene import _column
    from r4r.crosshand import _fixed, _poses, _rows
    from r4r.data.priors import PRIORS, load_priors
    from r4r.output import LAYOUT_KEY
    from r4r.reconstruction import read_summary, write_shard

    records = read_summary(path)
    if records and all("headtags" in r for r in records):
        return {}
    if LAYOUT_KEY not in (pq.read_schema(path).metadata or {}):
        return {}  # no episode of the shard was reconstructed (no layout): nothing to correct
    calibration = Calibration.load(PRIORS / config.calibration)
    priors = load_priors(root)
    layout = json.loads((pq.read_schema(path).metadata or {})[LAYOUT_KEY])
    devices = {b["name"]: b["feature"] for b in layout["bases"] if b["name"] != "base"}
    head_feature = devices.pop(config.head)
    mounts = {}
    for name, prior in priors.cameras.items():
        if prior.link == config.head and not prior.ignore and prior.position is not None:
            m = np.eye(4)
            m[:3, :3] = _matrix(np.array(prior.orientation, dtype=np.float64))
            m[:3, 3] = prior.position
            mounts[name] = m
    table = pq.read_table(path)
    index = np.array(table.column("episode_index").to_pylist())
    by_episode = {int(r["episode"]): r for r in records}
    parts: list[pa.Table] = []
    clock = {"decode": 0.0, "solve": 0.0}
    for number in dict.fromkeys(index.tolist()):
        part = table.take(np.flatnonzero(index == number))
        record = by_episode.setdefault(int(number), {"episode": int(number)})
        if "headtags" in record or record.get("error"):
            parts.append(part)
            continue
        began = time.perf_counter()
        count = len(part)
        frames = np.array(part.column("frame_index").to_pylist())
        world = {n: _poses(_column(part, f)) for n, f in devices.items() if f in part.column_names}
        inner = [int(t) for t in frames[1:-1]]  # never the first or last frame
        start = time.perf_counter()
        images = _gray_frames(root, int(number), inner, config.camera)
        clock["decode"] += time.perf_counter() - start
        by_row = {int(t): i for i, t in enumerate(frames)}
        gray = {by_row[t]: image for t, image in images.items()}
        start = time.perf_counter()
        poses, stats = episode(gray, world, count, _lens(part, config.camera), calibration, config)
        clock["solve"] += time.perf_counter() - start
        columns = {head_feature: _rows(poses)}
        for name, mount in mounts.items():
            columns[f"observation.camera.{name}.pose"] = _rows(poses @ mount)
        for name, values in columns.items():
            part = part.set_column(
                part.column_names.index(name), name, _fixed(values, part.schema.field(name).type)
            )
        lost = record.get("lost_frames")
        if isinstance(lost, dict):
            nan = int((~np.isfinite(poses[:, 0, 0])).sum())
            for name in mounts:
                if nan:
                    lost[name] = nan
                else:
                    lost.pop(name, None)
            if not lost:
                record.pop("lost_frames")
        stats["seconds"] = round(time.perf_counter() - began, 2)
        record["headtags"] = stats
        parts.append(part)
    raw = (pq.read_schema(path).metadata or {}).get(LAYOUT_KEY)
    write_shard(path, parts, list(by_episode.values()), None if raw is None else raw.decode())
    return {k: round(v, 2) for k, v in clock.items()}


def main() -> None:
    from r4r.cli import dataset_root
    from r4r.produce import steps_for

    args = sys.argv[1:]
    path = Path(args[0])
    dataset = (
        args[args.index("--dataset") + 1]
        if "--dataset" in args
        else f"{path.parent.parent.name}/datasets/{path.parent.name}"
    )
    root = dataset_root(dataset)
    steps = steps_for(f"{root.parent.parent.name}/{root.name}")
    if steps.headtags is None:
        raise SystemExit(f"{dataset}: no headtags entry in the production config")
    began = time.process_time()
    clock = correct_shard(dataset, root, path, steps.headtags)
    print(json.dumps(clock | {"cpu_s": round(time.process_time() - began, 2)}))


if __name__ == "__main__":
    main()
