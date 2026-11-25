"""A gripper's finger angle per frame: its motor reading mapped to the drawn angle, replaced where
the wrist camera shows the fingers elsewhere (held open on an object, lagging a fast move).

Toyota HSR (`priors/onboarding/toyota__hsr.md`): no finger encoder is delivered. The hand motor
reading follows the fingers while the drive holds a position, but on a grasp the motor keeps
turning past contact (force mode) and the fingers rest on the object, at a width that depends on
the object; a fast move or a blocked close leaves the fingers away from the reading too. The hand
fisheye sees both fingers, rigid on the palm with it, so the drawn silhouette depends only on the
finger angle.

The priors' `finger_reading` adds one feature computed on load (`LeRobotTables`, like
`r4r.gripper_recovery`'s; the merge publishes it under its own name, so the replay reads it):

- `r4r/finger.angle` [1]: per frame, the drawn finger angle (rad, the joint `joint`'s), in the
  state's rows:
  1. **Curve.** The motor reading `q` (state `index`) through the piecewise-linear `knots`
     ((reading, angle) pairs): where the command (`command`: feature, index) exceeds the reading
     by more than `squeeze.gap` (the motor turned past contact), `q + squeeze.offset` instead,
     at most the command, then through the knots; held within `clip`.
     The squeeze applies only while the reading is not rising (`q[t+1] − q[t−1] < squeeze.rise`):
     an opening motor also trails its command.
  2. **Readings.** Every frame of the episode (never the first or last 2) is read in the wrist
     view (`measure_episode`); a frame with at least `window_min` passing readings within
     ±`window` frames takes their median (the `readings` table: `frames`, `angle` per episode),
     the others keep the curve.

**Reading a frame.** The fingers drawn at each angle of a sweep (`lo` .. `hi` by `step`, the
priors' camera, lens and mount; every other joint fixed: the camera and fingers are rigid on the
palm) are compared with the frame's dark pixels (HSV value < `dark`, saturation < `saturation`)
inside the band the sweep covers, by IoU at half resolution. The best angle is kept when its IoU
is at least `min_iou`, at least `min_peak` above the sweep's minimum and at least `margin` above
the IoU at the curve's angle (a dark object near the fingers can move the best angle; the margin
keeps the curve unless the frame clearly disagrees).

    python -m r4r.finger_reading read DATASET OUT.parquet --episodes 0 5 9 [--workers 4]
    python -m r4r.finger_reading read DATASET PARTS/part-3.parquet --part 3/60 [--workers 8]
    python -m r4r.finger_reading join PARTS/ priors/<family>/<name>_finger_readings.parquet
    (`--name NAME`: which entry of a list, by its feature name)

**Several grippers, saturated readings (`method: "tips"`).** `finger_reading` may be a list, one
entry per gripper, each with its own feature `name` (default `r4r/finger.angle`) and readings
file. With `rail` (a reading value) and `method: "tips"`, only the frames where the reading sits
at `rail` (within `rail_tol`) are read, as runs (a saturated encoder: rw-rl G2A grippers read
their open limit whatever the real opening): a few frames per run (`frames`, never the run's or
the episode's first or last 2) have each finger's tip found in the wrist view by normalised
cross-correlation with reference patches (`references`, an `.npz` under `priors/`: per finger
`<finger>_patches` [N, H, W] uint8 grayscale around clicked tips, the tip at row `above`,
column W/2, and `<finger>_box` [u0, u1, v0, v1] the search window, pixels of the video). The
tip's pixel gives the angle: the joint's sweep moves the description's fingertip of that finger
(the priors' `ee` fingertips named `<finger>`) along a track in the wrist view (FK, the priors'
camera); the angle whose tip lies nearest. The run's reading is the median of its frames whose
correlation is at least `min_ncc` (at least 2), applied to every frame of the run; a run without
it keeps the curve.

`--part i/n`: the i-th of n contiguous blocks of the root's episodes (without those the priors
exclude); `join`: the parts into the one sorted file the priors' `readings` names.
"""

from __future__ import annotations

import functools
import hashlib
import itertools
import json
import math
import sys
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Sequence

    from r4r.data.priors import JsonObject

ANGLE = "r4r/finger.angle"
FEATURES = (ANGLE,)
KEYS = frozenset({"joint", "feature", "index", "command", "knots", "squeeze", "clip", "camera",
                  "readings", "readings_sha256", "measure", "notes",
                  "name", "rail", "rail_tol", "method"})  # fmt: skip
MEASURE_KEYS = frozenset({"lo", "hi", "step", "dark", "saturation", "min_iou", "min_peak", "margin",
                          "window", "window_min", "field_px",
                          "references", "frames", "min_ncc"})  # fmt: skip


@dataclass(frozen=True, slots=True)
class Measure:
    lo: float = -0.1
    hi: float = 1.24
    step: float = 0.02
    dark: int = 50
    saturation: int = 90
    min_iou: float = 0.5
    min_peak: float = 0.1
    margin: float = 0.12
    window: int = 2  # frames either side pooled
    window_min: int = 2  # passing readings needed in the window
    # Pixels farther than this from the principal point (video pixels) are left out: a fisheye's
    # dark rim reads as fingers (None: every pixel)
    field_px: float | None = None
    # `method: "tips"` (module doc): reference patches (under `priors/`), frames read per run,
    # the correlation a frame's tip needs
    references: str | None = None
    frames: int = 5
    min_ncc: float = 0.6


@dataclass(frozen=True, slots=True)
class FingerReading:
    joint: str  # the description joint the angle drives
    feature: str  # the state feature holding the motor reading
    index: int
    command: tuple[str, int]  # (feature, index) of the position command
    knots: tuple[tuple[float, float], ...]
    squeeze: tuple[float, float, float] | None  # (gap, offset, rise)
    clip: tuple[float, float]
    camera: str
    readings: Path | None
    measure: Measure
    name: str = ANGLE  # the feature
    rail: float | None = None  # read only where the reading sits here (a saturated encoder)
    rail_tol: float = 0.005
    method: str = "silhouette"  # or "tips" (module doc)

    @property
    def inputs(self) -> list[str]:
        if self.method == "tips":
            return [self.feature]
        return list(dict.fromkeys([self.feature, self.command[0]]))


def parse_all(raw: JsonObject | list | None, base: Path, where: str) -> tuple[FingerReading, ...]:
    """The priors' `finger_reading`: one object or a list of them (module doc), feature names
    distinct."""

    if not raw:
        return ()
    items = raw if isinstance(raw, list) else [raw]
    out = tuple(
        c for i, r in enumerate(items) if (c := parse(r, base, f"{where}[{i}]")) is not None
    )
    if len({c.name for c in out}) != len(out):
        raise ValueError(f"{where}: finger_reading entries need distinct names")
    return out


def parse(raw: JsonObject | None, base: Path, where: str) -> FingerReading | None:
    """One `finger_reading` entry (module doc); `readings` relative to `base` (`priors/`); the
    reading's `feature` defaults to `observation.state`."""

    if not raw:
        return None
    unknown = set(raw) - KEYS
    if unknown:
        raise ValueError(f"{where}: unknown finger_reading keys {sorted(unknown)}")
    measure = raw.get("measure", {})
    if set(measure) - MEASURE_KEYS:
        raise ValueError(f"{where}: unknown finger_reading measure keys {sorted(measure)}")
    knots = tuple((float(x), float(q)) for x, q in raw["knots"])
    if len(knots) < 2 or any(b[0] <= a[0] for a, b in itertools.pairwise(knots)):
        raise ValueError(f"{where}: finger_reading knots need >= 2 points with x increasing")
    squeeze = raw.get("squeeze")
    readings = raw.get("readings")
    if raw.get("readings_sha256"):  # a side table outside git: the very file, or nothing runs
        _check_readings(base / str(readings), str(raw["readings_sha256"]), where)
    return FingerReading(
        joint=str(raw["joint"]),
        feature=str(raw.get("feature", "observation.state")),
        index=int(raw["index"]),
        # no command with `method: "tips"`: the reading stands for it
        command=(str(raw["command"]["feature"]), int(raw["command"]["index"]))
        if "command" in raw
        else (str(raw.get("feature", "observation.state")), int(raw["index"])),
        knots=knots,
        squeeze=None
        if not squeeze
        else (float(squeeze["gap"]), float(squeeze["offset"]), float(squeeze.get("rise", 0.05))),
        clip=(float(raw["clip"][0]), float(raw["clip"][1])),
        camera=str(raw.get("camera", "hand")),
        readings=None if readings is None else base / readings,
        measure=Measure(**measure),
        name=str(raw.get("name", ANGLE)),
        rail=None if raw.get("rail") is None else float(raw["rail"]),
        rail_tol=float(raw.get("rail_tol", 0.005)),
        method=_method(raw.get("method", "silhouette"), where),
    )


def _method(value: object, where: str) -> str:
    if value not in ("silhouette", "tips"):
        raise ValueError(f"{where}: finger_reading method {value!r} (silhouette or tips)")
    return str(value)


@functools.cache
def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _check_readings(path: Path, expected: str, where: str) -> None:
    """The priors' `readings_sha256`: the readings file (kept outside git, e.g. in the bucket's
    side tables) must exist with exactly this hash, so produce and export read the same frames."""

    if not path.is_file():
        raise FileNotFoundError(
            f"{where}: readings {path} missing (readings_sha256 {expected[:12]})"
        )
    if (got := _sha256(path)) != expected:
        raise ValueError(f"{where}: readings {path} sha256 {got[:12]} != {expected[:12]}")


def features(config: FingerReading) -> JsonObject:
    """`info.json`-style declaration of the feature."""

    if config.method == "tips":
        source = (
            f"r4r: the drawn finger angle per frame (r4r.finger_reading): the reading "
            f"{config.feature}[{config.index}] through the fitted curve; where it sits at its "
            f"rail ({config.rail}, a saturated encoder) the angle read from the fingertips in "
            f"the {config.camera} view, per run; the delivered column is unchanged"
        )
    else:
        source = (
            "r4r: the drawn finger angle per frame (r4r.finger_reading): the motor reading "
            "through the fitted curve (past-contact squeeze included), replaced on the frames "
            "where the wrist view reads the fingers elsewhere"
        )
    info = {"source": source, "unit": "rad", "joint": config.joint}
    return {config.name: {"dtype": "float32", "shape": [1], "names": [config.joint], "info": info}}


def curve(reading: np.ndarray, command: np.ndarray, config: FingerReading) -> np.ndarray:
    """Step 1 of the module doc, `[T]`."""

    value = np.asarray(reading, np.float64)
    if config.squeeze is not None:
        gap, offset, rise = config.squeeze
        rising = np.zeros_like(value)
        if len(value) > 2:
            rising[1:-1] = value[2:] - value[:-2]
        pressed = (command - value > gap) & (rising < rise)
        value = np.where(pressed, np.minimum(value + offset, command), value)
    xs, qs = zip(*config.knots, strict=True)
    return np.clip(np.interp(value, xs, qs), *config.clip)


def angles(
    reading: np.ndarray,
    command: np.ndarray,
    read: tuple[Sequence[int], Sequence[float]],
    config: FingerReading,
) -> np.ndarray:
    """`[T, 1]` float32: the curve with the read frames (frame indices, angles) replaced."""

    out = curve(reading, command, config)
    frames, values = read
    if len(frames):
        out[np.asarray(frames, np.int64)] = np.asarray(values, np.float64)
    return out[:, None].astype(np.float32)


class ReadingTable:
    """The read frames (`readings`: one parquet file with `episode_index` (sorted), `frames` and
    `angle` lists), opened once; an episode's lists are taken on demand."""

    def __init__(self, path: Path | None) -> None:
        self.path = path
        self._table = None
        self._episodes: np.ndarray | None = None

    def __call__(self, episode: int) -> tuple[list[int], list[float]]:
        if self._episodes is None:
            self._episodes = np.zeros(0, np.int64)
            if self.path is not None and self.path.exists():
                import pyarrow.parquet as pq

                self._table = pq.read_table(self.path, columns=["episode_index", "frames", "angle"])
                self._episodes = self._table["episode_index"].to_numpy().astype(np.int64)
        k = int(np.searchsorted(self._episodes, episode))
        if self._table is None or k >= len(self._episodes) or self._episodes[k] != episode:
            return [], []
        return self._table["frames"][k].as_py(), self._table["angle"][k].as_py()


# ---------------------------------------------------------------------------------------------
# Measurement


def sweep(config: FingerReading) -> np.ndarray:
    m = config.measure
    return np.round(np.arange(m.lo, m.hi + m.step / 2, m.step), 4)


@cache
def _masks(root: Path, config: FingerReading) -> np.ndarray:
    """`[K, H/2, W/2]` bool: the fingers drawn at each sweep angle (half resolution), within
    `field_px`."""

    import cv2
    import torch

    from r4r.data.lerobot import load_episode
    from r4r.data.priors import load_priors
    from r4r.geometry.camera import project
    from r4r.rago.kinematics import apply_couplings, forward_kinematics
    from r4r.rago.robot import CameraMount, body_mounts, compile_model, load_robot
    from r4r.viz.overlay import surfaces

    priors = load_priors(root)
    episode = load_episode(root, 0, stride=1, decode=())
    stream = next(s for s in episode.cameras if s.name == config.camera)
    path = Path(episode.robot)
    mounts = tuple(
        CameraMount.from_prior(s.name, s.prior, s.mount, s.moving) for s in episode.cameras
    )
    bodies = body_mounts(priors)
    robot = load_robot(path, cameras=mounts, bodies=bodies).to("cpu", torch.float64)
    model = compile_model(path, None, mounts, bodies, visual=True)
    joint = robot.joint_names.index(config.joint)
    grid = sweep(config)
    q = torch.zeros(len(grid), robot.nq, dtype=torch.float64)
    q[:, robot.joint_qpos[joint]] = torch.from_numpy(grid)
    world = forward_kinematics(robot, apply_couplings(robot, q)).numpy()
    c = robot.camera(config.camera)
    # The fingers: the bodies the joint moves relative to the camera's body (mimic joints too)
    relative = np.linalg.inv(world[:, robot.camera_body[c]])[:, None] @ world
    fingers = set(np.flatnonzero(np.abs(relative[-1] - relative[0]).max((1, 2)) > 1e-6).tolist())
    geoms = [g for g in surfaces(model, None) if g[0] in fingers]
    body_from_camera = robot.body_from_camera[c].numpy()
    height, width = stream.size
    prior = stream.prior
    focal = float(prior.focal)
    cx, cy = prior.principal or ((width - 1) / 2, (height - 1) / 2)
    k = torch.tensor([[focal, 0, cx], [0, focal * prior.aspect, cy], [0, 0, 1.0]])
    # radial k1..k4 (a priors lens may give fewer: the rest are 0)
    dist = torch.tensor((list(prior.distortion or ()) + [0.0] * 4)[:4], dtype=torch.float64)
    fisheye = torch.tensor(prior.lens == "fisheye")
    limit = _monotonic(dist.numpy()) if bool(fisheye) else math.inf
    out = np.zeros((len(grid), height // 2, width // 2), bool)
    field = np.ones((height // 2, width // 2), bool)
    if config.measure.field_px is not None:
        yy, xx = np.mgrid[0 : height // 2, 0 : width // 2]
        field = np.hypot(2 * xx + 0.5 - cx, 2 * yy + 0.5 - cy) <= config.measure.field_px
    for i in range(len(grid)):
        camera_from_world = np.linalg.inv(world[i, robot.camera_body[c]] @ body_from_camera)
        mask = np.zeros((height, width), np.uint8)
        for body, vertices, faces in geoms:
            pose = camera_from_world @ world[i, body]
            local = vertices @ pose[:3, :3].T + pose[:3, 3]
            # inside the lens's monotonic field (a fisheye polynomial folds back beyond it)
            theta = np.arctan2(np.hypot(local[:, 0], local[:, 1]), local[:, 2])
            ok = (theta < limit)[faces].all(1) if fisheye else (local[:, 2] > 0.01)[faces].all(1)
            px = project(k.double(), torch.from_numpy(local), dist, fisheye).numpy()
            tri = px[faces[ok]]
            tri = tri[(np.abs(tri) < 4 * width).all((1, 2))]
            cv2.fillPoly(mask, list(np.round(tri * 16).astype(np.int32)), 1, cv2.LINE_8, shift=4)
        out[i] = (
            cv2.resize(mask, (width // 2, height // 2), interpolation=cv2.INTER_NEAREST) > 0
        ) & field
    return out


def _monotonic(k: np.ndarray) -> float:
    """The angle (rad) up to which the Kannala–Brandt radius keeps growing."""

    theta = np.linspace(0, 2.5, 2501)
    t2 = theta * theta
    radius = theta * (1 + t2 * (k[0] + t2 * (k[1] + t2 * (k[2] + t2 * k[3]))))
    falling = np.flatnonzero(np.diff(radius) <= 0)
    return float(theta[falling[0]]) if len(falling) else 2.5


@cache
def _packed(root: Path, config: FingerReading) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The sweep masks on the band they cover: band pixel indices, masks `[K, N]` float32 and
    their sizes."""

    masks = _masks(root, config)
    band = np.flatnonzero(masks.any(0).ravel())
    packed = masks.reshape(len(masks), -1)[:, band].astype(np.float32)
    return band, packed, packed.sum(1)


def read_frames(
    images: np.ndarray, prior: np.ndarray, root: Path, config: FingerReading
) -> np.ndarray:
    """Per frame of `images` `[T, H, W, 3]` (uint8 RGB), the finger angle (module doc, 'Reading a
    frame'), NaN where the gates fail."""

    import cv2

    m = config.measure
    masks = _masks(root, config)
    band, packed, sizes = _packed(root, config)
    h, w = masks.shape[1:]
    dark = np.zeros((len(images), len(band)), np.float32)
    for t, image in enumerate(images):
        small = cv2.resize(np.ascontiguousarray(image), (w, h), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV).reshape(-1, 3)[band]
        dark[t] = (hsv[:, 2] < m.dark) & (hsv[:, 1] < m.saturation)
    inter = dark @ packed.T  # [T, K]
    iou = inter / np.maximum(sizes[None] + dark.sum(1, keepdims=True) - inter, 1)
    grid = sweep(config)
    best = iou.argmax(1)
    top = iou[np.arange(len(iou)), best]
    at_prior = np.array([np.interp(p, grid, row) for p, row in zip(prior, iou, strict=True)])
    ok = (top >= m.min_iou) & (top - iou.min(1) >= m.min_peak) & (top - at_prior >= m.margin)
    return np.where(ok, grid[best], np.nan)


def pooled(values: np.ndarray, measure: Measure) -> np.ndarray:
    """Each frame's median of the passing readings within ±`window` frames, NaN with fewer than
    `window_min` of them."""

    out = np.full(len(values), np.nan)
    for t in range(len(values)):
        near = values[max(0, t - measure.window) : t + measure.window + 1]
        near = near[np.isfinite(near)]
        if len(near) >= measure.window_min:
            out[t] = float(np.median(near))
    return out


def _inputs(got: dict, config: FingerReading) -> tuple[np.ndarray, np.ndarray]:
    """The motor reading and the command `[T]` from a `rows` result."""

    reading = np.asarray(got[config.feature], np.float64)
    reading = reading.reshape(len(reading), -1)[:, config.index]
    if config.method == "tips":  # no command: the reading itself
        return reading, reading
    command = np.asarray(got[config.command[0]], np.float64)
    command = command.reshape(len(command), -1)[:, config.command[1]]
    return reading, command


def columns(got: dict, read: tuple[Sequence[int], Sequence[float]], config: FingerReading) -> dict:
    """The feature of one episode from its `rows` (the inputs) and its read frames."""

    reading, command = _inputs(got, config)
    return {config.name: angles(reading, command, read, config)}


def measure_episode(root: Path, number: int, config: FingerReading) -> JsonObject:
    """One episode's read frames (module doc, step 2): frame indices (rows) and angles."""

    from r4r.data.lerobot import _root, load_episode

    if config.method == "tips":
        return measure_rails(root, number, config)
    got = _root(root).tables.rows(number, config.inputs)
    reading, command = _inputs(got, config)
    prior = curve(reading, command, config)
    episode = load_episode(root, number, stride=1, decode=(config.camera,))
    video = next(s for s in episode.cameras if s.name == config.camera).frames
    images = video.permute(0, 2, 3, 1).numpy()
    count = min(len(images), len(prior))
    values = np.full(len(prior), np.nan)
    values[:count] = read_frames(images[:count], prior[:count], root, config)
    values[:2] = values[-2:] = np.nan
    smooth = pooled(values, config.measure)
    smooth[:2] = smooth[-2:] = np.nan
    frames = np.flatnonzero(np.isfinite(smooth))
    return {"episode_index": number, "frames": frames.tolist(),
            "angle": [round(float(v), 4) for v in smooth[frames]],
            "length": len(prior)}  # fmt: skip


# ---------------------------------------------------------------------------------------------
# Saturated readings: fingertips by template (`method: "tips"`)


def rail_runs(reading: np.ndarray, config: FingerReading) -> list[tuple[int, int]]:
    """`[start, stop)` row runs where the reading sits at its rail (within `rail_tol`)."""

    assert config.rail is not None
    at = np.abs(np.asarray(reading, np.float64) - config.rail) <= config.rail_tol
    edges = np.flatnonzero(np.diff(np.concatenate([[0], at.astype(np.int8), [0]])))
    return [(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2], strict=True)]


def run_frames(start: int, stop: int, length: int, count: int) -> list[int]:
    """At most `count` rows spread over a run, never its or the episode's first or last 2."""

    lo, hi = max(start + 2, 2), min(stop - 2, length - 2)
    if hi <= lo:
        return []
    return sorted({int(v) for v in np.linspace(lo, hi - 1, min(count, hi - lo))})


@cache
def _references(path: Path) -> dict[str, tuple[np.ndarray, np.ndarray, int]]:
    """Per finger: normalised reference patches [N, H, W], search box (u0, u1, v0, v1) and the
    tip's row in a patch."""

    data = np.load(path)
    above = int(data["above"])
    out = {}
    for key in data.files:
        if key.endswith("_patches"):
            finger = key.removesuffix("_patches")
            patches = data[key].astype(np.float32)
            mean = patches.mean((1, 2), keepdims=True)
            std = patches.std((1, 2), keepdims=True) + 1e-3
            out[finger] = ((patches - mean) / std, data[f"{finger}_box"].astype(int), above)
    return out


def find_tip(
    gray: np.ndarray, patches: np.ndarray, box: np.ndarray, above: int
) -> tuple[float, float, float]:
    """The best tip pixel (u, v) in `box` of a blurred grayscale frame and its correlation: the
    mean of the 5 best reference correlations."""

    import cv2

    _, h, w = patches.shape
    u0, u1, v0, v1 = (int(b) for b in box)
    x0, y0 = max(u0 - w // 2, 0), max(v0 - above, 0)
    region = gray[y0 : v1 - above + h, x0 : u1 + w - w // 2].astype(np.float32)
    if region.shape[0] < h or region.shape[1] < w:
        return math.nan, math.nan, -1.0
    scores = np.stack([cv2.matchTemplate(region, p, cv2.TM_CCOEFF_NORMED) for p in patches])
    top = np.sort(scores, 0)[-min(5, len(patches)) :].mean(0)
    y, x = np.unravel_index(int(np.argmax(top)), top.shape)
    return float(x0 + x + w // 2), float(y0 + y + above), float(top[y, x])


@cache
def tip_tracks(root: Path, config: FingerReading) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """The sweep's angles and, per fingertip of the joint's end effector (the priors' `ee`
    fingertips), its pixel in the wrist view at each angle `[K, 2]` (FK with every other joint
    at 0: the camera and the fingers ride on the same gripper)."""

    import torch

    from r4r import effectors
    from r4r.data.lerobot import load_episode
    from r4r.data.priors import load_priors
    from r4r.geometry.camera import project
    from r4r.rago.kinematics import apply_couplings, forward_kinematics
    from r4r.rago.robot import CameraMount, body_mounts, load_robot

    priors = load_priors(root)
    episode = load_episode(root, 0, stride=1, decode=())
    stream = next(s for s in episode.cameras if s.name == config.camera)
    mounts = tuple(
        CameraMount.from_prior(s.name, s.prior, s.mount, s.moving) for s in episode.cameras
    )
    robot = load_robot(Path(episode.robot), cameras=mounts, bodies=body_mounts(priors))
    robot = robot.to("cpu", torch.float64)
    grid = sweep(config)
    q = torch.zeros(len(grid), robot.nq, dtype=torch.float64)
    q[:, robot.joint_qpos[robot.joint_names.index(config.joint)]] = torch.from_numpy(grid)
    world = forward_kinematics(robot, apply_couplings(robot, q))
    moved = [e for e in effectors.effectors(robot, priors) if e.fingertip_names]
    effector = next(
        e
        for e in moved
        if (effectors.fingertips(e, world)[-1] - effectors.fingertips(e, world)[0]).abs().max()
        > 1e-6
    )
    tips = effectors.fingertips(effector, world)  # [K, F, 3]
    c = robot.camera(config.camera)
    camera_world = world[:, robot.camera_body[c]] @ robot.body_from_camera[c]
    local = torch.linalg.solve(
        camera_world, torch.cat([tips, torch.ones_like(tips[..., :1])], -1).mT
    ).mT
    prior = stream.prior
    height, width = stream.size
    focal = float(prior.focal)
    cx, cy = prior.principal or ((width - 1) / 2, (height - 1) / 2)
    k = torch.tensor(
        [[focal, 0, cx], [0, focal * prior.aspect, cy], [0, 0, 1.0]], dtype=torch.float64
    )
    dist = torch.tensor((list(prior.distortion or ()) + [0.0] * 4)[:4], dtype=torch.float64)
    fisheye = torch.tensor(prior.lens == "fisheye")
    tracks = {}
    for i, name in enumerate(effector.fingertip_names):
        px = project(
            k.expand(len(grid), 3, 3),
            local[:, i : i + 1, :3],
            dist.expand(len(grid), 4),
            fisheye.expand(len(grid)),
        )
        tracks[name] = px[:, 0].numpy()
    return grid, tracks


def read_tip_angle(gray: np.ndarray, root: Path, config: FingerReading) -> tuple[float, float]:
    """A frame's angle from its best-correlated fingertip (module doc) and that correlation."""

    assert config.measure.references is not None
    from r4r.data.priors import PRIORS

    grid, tracks = tip_tracks(root, config)
    best = (math.nan, -1.0)
    for finger, (patches, box, above) in _references(PRIORS / config.measure.references).items():
        u, v, score = find_tip(gray, patches, box, above)
        if score > best[1] and finger in tracks:
            track = tracks[finger]
            angle = float(grid[int(np.argmin(np.hypot(track[:, 0] - u, track[:, 1] - v)))])
            best = (angle, score)
    return best


def measure_rails(root: Path, number: int, config: FingerReading) -> JsonObject:
    """One episode's rail runs read from the fingertips (module doc): every row of a read run
    with the run's angle."""

    import cv2

    from r4r.data.lerobot import _root, keyframes

    got = _root(root).tables.rows(number, config.inputs)
    reading, _ = _inputs(got, config)
    length = len(reading)
    runs = [
        (a, b, run_frames(a, b, length, config.measure.frames))
        for a, b in rail_runs(reading, config)
    ]
    wanted = sorted({f for *_, rows in runs for f in rows})
    images = keyframes(root, number, wanted, [config.camera])[config.camera] if wanted else []
    angle = {}
    for row, image in zip(wanted, images, strict=True):
        gray = cv2.cvtColor(image.permute(1, 2, 0).numpy(), cv2.COLOR_RGB2GRAY)
        value, score = read_tip_angle(cv2.GaussianBlur(gray, (3, 3), 0), root, config)
        if score >= config.measure.min_ncc:
            angle[row] = value
    frames, values = [], []
    for a, b, rows in runs:
        read = [angle[r] for r in rows if r in angle]
        if len(read) >= 2:
            frames += list(range(a, b))
            values += [round(float(np.median(read)), 4)] * (b - a)
    return {"episode_index": number, "frames": frames, "angle": values, "length": length}


def write_readings(rows: list[JsonObject], out: Path) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    rows = sorted(rows, key=lambda r: r["episode_index"])
    table = pa.table(
        {
            "episode_index": pa.array([r["episode_index"] for r in rows], pa.int64()),
            "frames": pa.array([r["frames"] for r in rows], pa.list_(pa.int32())),
            "angle": pa.array([r["angle"] for r in rows], pa.list_(pa.float32())),
            "length": pa.array([r["length"] for r in rows], pa.int32()),
        }
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, out, compression="zstd")


def _one(item: tuple[str, int, str | None]) -> JsonObject:
    from r4r.cli import dataset_root
    from r4r.data.lerobot import _root

    dataset, number, name = item
    root = dataset_root(dataset)
    configs = _root(root).priors.finger_reading_configs
    config = next((c for c in configs if name is None or c.name == name), None)
    assert config is not None, f"{dataset}: no finger_reading {name or ''} in the priors"
    return measure_episode(root, number, config)


def join(parts: Path, out: Path) -> int:
    """The parts' rows in one file sorted by episode (module doc); the number of episodes."""

    import pyarrow as pa
    import pyarrow.parquet as pq

    table = pa.concat_tables([pq.read_table(p) for p in sorted(parts.glob("*.parquet"))])
    table = table.sort_by([("episode_index", "ascending")])
    episodes = table["episode_index"].to_numpy()
    if len(np.unique(episodes)) != len(episodes):
        raise ValueError(f"{parts}: an episode is in two parts")
    out.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, out, compression="zstd")
    return len(episodes)


def part_episodes(root: Path, part: str) -> list[int]:
    """The i-th of n contiguous blocks of the root's episodes, excluded ones left out."""

    from r4r.data.lerobot import episode_count, excluded_episodes

    i, n = (int(v) for v in part.split("/"))
    count = episode_count(root)
    lo, hi = count * i // n, count * (i + 1) // n
    excluded = excluded_episodes(root)
    return [e for e in range(lo, hi) if e not in excluded]


def main(argv: list[str] | None = None) -> None:
    import argparse

    parser = argparse.ArgumentParser(prog="python -m r4r.finger_reading")
    sub = parser.add_subparsers(dest="stage", required=True)
    s = sub.add_parser("read", help="read the finger angle of each steady segment (CPU)")
    s.add_argument("dataset")
    s.add_argument("out", type=Path)
    s.add_argument("--episodes", type=int, nargs="+")
    s.add_argument("--part", help="i/n: the i-th of n blocks of the root's episodes")
    s.add_argument("--workers", type=int, default=1)
    s.add_argument("--name", help="the entry of a finger_reading list (its feature name)")
    j = sub.add_parser("join", help="the parts in one sorted file")
    j.add_argument("parts", type=Path)
    j.add_argument("out", type=Path)
    args = parser.parse_args(argv)
    if args.stage == "join":
        print(join(args.parts, args.out), "episodes", flush=True)
        return
    from r4r.cli import dataset_root

    if (args.episodes is None) == (args.part is None):
        parser.error("give --episodes or --part")
    numbers = args.episodes or part_episodes(dataset_root(args.dataset), args.part)
    items = [(args.dataset, e, args.name) for e in numbers]
    rows = []
    if args.workers > 1:
        from multiprocessing import get_context

        with get_context("spawn").Pool(args.workers) as pool:
            for row in pool.imap_unordered(_one, items, chunksize=4):
                rows.append(row)
                print(row["episode_index"], len(row["frames"]), row["length"], flush=True)
    else:
        for item in items:
            rows.append(_one(item))
            print(json.dumps({k: v for k, v in rows[-1].items() if k != "angle"}), flush=True)
    write_readings(rows, args.out)


if __name__ == "__main__":
    main(sys.argv[1:])
