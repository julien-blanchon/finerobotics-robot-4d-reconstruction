"""An episode in our one canonical form: camera streams, robot state, robot description.

Everything dataset-specific is resolved by the loader (`lerobot.py`, with the dataset's priors):
what remains is images, the joint-state trajectory with its mapping to the description's
joints, and for each camera whether it moves and, when known, the link it is mounted on.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from shape_extensions import IntVar
    from torch import Tensor

    from r4r.types import RGB, Mat3x3, Mat4x4

    from .priors import CameraPrior, DatasetPriors


@dataclass(frozen=True, slots=True)
class JointMap:
    """Description joint `name` ← state column `index`, optionally rescaled linearly:
    `q = t0 + (sign · x − s0) · (t1 − t0) / (s1 − s0)`, `source = (s0, s1)`, `target = (t0, t1)`.

    Maps a column range onto the joint range (e.g. a gripper command in [0, 1] onto finger
    travel in metres); without a range, `q = sign · x`. `clip = (lo, hi)` then holds `q` within
    `[lo, hi]` (e.g. a gripper motor that keeps closing past finger contact on a spring: the
    fingers stop at contact). `play` (backlash, in joint units): the joint follows the mapped
    value only once it is more than `play / 2` away, starting at the episode's first value (a
    recorded neck command whose small changes leave the camera still: deco50). `period`: the
    column is a low-rate signal repeated at the frame rate, updating every `period` frames; the
    loader interpolates it between its samples on the episode's full-rate rows
    (`r4r.replay.resampled`, AgiBot G1's 2.4 Hz grippers). `squeeze = (index, gap, offset)`: a
    gripper motor under force control that keeps turning past contact while its position command
    holds (Toyota HSR): where state column `index` (the command, mapped as this joint) exceeds the
    mapped value by more than `gap`, the fingers rest on the object `offset` beyond the motor
    reading, so `q ← min(q + offset, command)`; applied before `play` and `clip`. `knots`
    ((x, q) pairs, x increasing): then `q` is the piecewise-linear curve through them (held at the
    end knots' values beyond them), for a drive whose fingers do not follow the motor linearly
    (Toyota HSR: open wider than the motor reads near closed).
    """

    name: str
    index: int
    sign: float = 1.0
    source: tuple[float, float] | None = None
    target: tuple[float, float] | None = None
    clip: tuple[float, float] | None = None
    play: float | None = None
    period: float | None = None
    squeeze: tuple[int, float, float] | None = None
    knots: tuple[tuple[float, float], ...] | None = None


@dataclass(frozen=True, slots=True)
class CameraStream[T: IntVar, H: IntVar, W: IntVar]:
    name: str
    frames: Tensor[[T, *RGB, H, W]]  # uint8 RGB (no frames when not decoded: T = 0)
    role: str  # wrist, exo, ego, other
    moving: bool  # on a moving body (static: fixed in the world)
    mount: str | None  # link it is rigid on, when known
    side: str | None  # left, right, center (metadata, used as a sanity check)
    prior: CameraPrior
    # Image height and width (pixels), known whether or not the frames are decoded
    size: tuple[int, int]
    # Known intrinsics of this episode at the video resolution (per-episode table), if any
    intrinsics: Tensor[[*Mat3x3]] | None = None
    # Recorded pose in this episode (OpenCV axes), if any: a static camera's pose in the base
    # frame, a moving camera's mount on its link
    pose: Tensor[[*Mat4x4]] | None = None
    # A moving camera's mount turned within the episode: keyframes (frame at the dataset's
    # rate, rotation vector rad, link frame) on top of `pose` (`EpisodeRecord.turns`)
    turns: tuple[tuple[float, ...], ...] = ()
    # Integer frame shift of a moving camera's link pose relative to the robot state
    # (`EpisodeRecord.pose_shifts`; e.g. -1 when the camera viewport lags the robot by 1 tick)
    pose_shift: int = 0


@dataclass(frozen=True, slots=True)
class Episode[T: IntVar, NState: IntVar]:
    name: str
    fps: float
    state: Tensor[[T, NState]]
    joints: tuple[JointMap, ...]
    robot: Path  # URDF or MJCF
    # Frames per camera: T when decoded, 0 when not (image sizes differ between cameras)
    cameras: tuple[CameraStream[int, int, int], ...]
    priors: DatasetPriors
    # Which setup (e.g. recording station) the episode belongs to, when the dataset says
    station: str | None = None
    # Cameras with their own setup key (episodes table `station.<camera>`): camera → station
    camera_stations: dict[str, str] = field(default_factory=dict)
    # A mobile base's recorded motion since the first timestep, in its own frame [T, 4, 4]
    # (from the priors' `base_odometry`), the start of its per-frame pose
    base_motion: Tensor[[T, *Mat4x4]] | None = None
    # Per floating pose (`r4r.data.lerobot.floating_name`), the runs (first timestep, count)
    # whose lost tracking was interpolated between two recorded poses
    filled: dict[str, list[tuple[int, int]]] = field(default_factory=dict)


def usable_steps(steps: int) -> range:
    """The timesteps of an episode of `steps` that fits, frame choices, click targets and checks
    may use: every one but the first and the last.

    Some deliveries record a wrong first or last frame (a state or a video out of step with the
    rest, ActionNet's zero last row). Outputs still cover every frame; only what is fitted,
    chosen or scored leaves the two ends out.
    """

    return range(1, steps - 1)


def spread_steps(steps: int, count: int) -> list[int]:
    """At most `count` distinct timesteps spread evenly over `usable_steps(steps)`, both of its
    ends included (sorted; empty for an episode of fewer than three timesteps)."""

    usable = usable_steps(steps)
    if not usable or count <= 0:
        return []
    if count == 1:
        return [usable[len(usable) // 2]]
    last = len(usable) - 1
    return sorted({usable[round(i * last / (count - 1))] for i in range(count)})
