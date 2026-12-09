"""Per-dataset priors: what a human or agent established about a dataset, overriding its metadata.

A dataset's own metadata (joint mapping, camera links, labels) is often incomplete or wrong.
Priors live in this repository as `priors/<family>/<dataset>.json`, one per dataset root, and
take precedence over `meta/robot.json` and the camera feature info. A family of many roots of
one robot type each (RoboBrain-X0: one root per episode) shares one file per type instead:
`priors/<family>/family.json` lists the types, `{"types": [{"match": {"info": "robot_type",
"in": ["..."]}, "priors": "<type>.json"}]}`, and a root without its own file takes the first
type whose `info` key of `meta/info.json` is one of `in` (`priors_path`); writes (`r4r rig
--write`) go to that shared file, the episodes table stays per root. A priors file reads:

```json
{
  "base": "fixed",
  "joints": [{"index": 16, "urdf_joint": "idx11_head_joint1", "sign": 1.0}],
  "removed_joints": ["joint8"],
  "state_shift": -1,
  "cameras": {
    "wrist_left": {"mount": "moving", "link": "panda_hand", "position": [0.05, 0.0, 0.04],
                   "orientation": [0.7071, 0.0, 0.0, 0.7071], "position_range": 0.005,
                   "orientation_range_deg": 1.0, "lens": "pinhole",
                   "focal": 182.0, "focal_range": 0.0,
                   "distortion": [-0.28, 0.07], "distortion_range": 0.0}
  },
  "bodies": {"right_arm_base": {"position_range": 0.1, "orientation_range_deg": 10,
                                 "scope": "episode"}},
  "notes": "free text: what was checked and how"
}
```

`state_feature` names the joint-state feature when `meta/robot.json` names a wrong one (a list:
the features' columns concatenated, e.g. leg joints recorded apart from the arms).
`side_table` is a directory of parquet files holding features the delivery dropped (an
absolute path, or relative to `priors/`; `r4r.data.tables.SideTable`), read like the
dataset's own features, e.g. by `state_feature`: `{"side_table":
"/e/scratch/.../panda-omron-mobile.side", "state_feature": ["observation.state",
"upstream.arm_qpos"]}` with `joints` indexing the concatenated columns. `ik` says where a
dataset without joint states records each arm's end-effector pose; `r4r ik` writes the joints
inverse kinematics recovers into the side table (`r4r.ik`). `video_starts` names a parquet file
of corrected `from_timestamp`s for episodes whose video segment the delivery misplaces
(`r4r video-order`, `r4r.data.video_order`).
`description` replaces the delivered robot description by a corrected one kept under
`priors/` (fixes to the URDF/MJCF itself: wrong joints, frames, meshes). `joints` add or
replace (by URDF joint name) entries of the state mapping (a joint's `period`, in frames,
marks its column as a low-rate signal repeated at the frame rate: the loader and the replayer
interpolate it between its samples, `r4r.replay.resampled`); `removed_joints`
drops wrong ones; `state_shift` fixes a video/joint-state offset (frame t's state is taken from
t + shift; `r4r fit --shifts` measures it). A camera's `position` and `orientation` (quaternion
w, x, y, z of its OpenCV axes) are in the frame of `link` (moving) or of the robot base
(static); ranges bound what fitting may change (small: fixed across episodes, fitted per episode
within them): each is the std σ of a Gaussian prior, a residual `(x − x₀) / σ` (metres, radians
of rotation, relative focal); `orientation_range_deg` ≥ 180 leaves the orientation free. A pose
without both ranges is only a start (free; a warning says so). `scope` says how often a value
may change within its ranges: once for the dataset, per episode (e.g. a static camera re-placed
between episodes) or per frame.
`bodies` are elements of the description whose offset from their parent is not exactly known (a
second arm's base, a mobile base). An episode-scope body may carry `agreement` `[m, deg]`: the
light route then also solves it on the even and on the odd bursts alone and holds it at its
prior where the two disagree by more (`reconstruction.keyframe_episode`). `focal` is the
camera's focal length in pixels at the video
resolution, a property of the lens: fixed across episodes unless `focal_range` (relative) says
how far it may vary; `aspect` (fy / fx, default 1) for non-square pixels; `principal` (cx, cy)
an off-centre principal point (with a held `focal`; default the image centre).
`lens` is `pinhole` (radial `distortion`: OpenCV's
k1, k2, k3) or `fisheye` (Kannala–Brandt, OpenCV fisheye's k1..k4); `distortion_range` is the
prior std of each coefficient when fitting refines them (0: held; default 0 when the
coefficients are given, wide for a fisheye without them). A static camera whose distortion is
refined needs a known `focal` (an error otherwise: focal, distortion and distance trade
off). `intrinsics` reads a camera's
intrinsics from a column of the dataset itself, per episode (simulators that randomise the
focal): `{"column": "publisher.<name>_intrinsics", "layout": "fx_fy_cx_cy" | "matrix",
"size": [w, h], "resize": "stretch" | "height"}`: `size` is the resolution the values are
given at (default: the video's), `resize` how they map to the video (`stretch`: each axis
scaled; `height`: the same vertical field of view, centred). `pose` reads a camera's recorded
pose per episode from a column of the dataset, its first row (a JSON string; or numbers
x, y, z, qw, qx, qy, qz with no `path`) (simulators that re-place cameras
per episode and record them with the episode, too many episodes for a table):
`{"column": "publisher.episode.extra_info", "path": ["config", "cameras", "name=front"],
"axes": "forward_left_up"}`: `path` walks the JSON (`key=value` picks the list item whose `key`
equals `value`) to an object with `position` (x, y, z) and `orientation` (w, x, y, z) in the
robot base frame (moving camera: on its link); `axes` are the recorded camera axes (`opencv`,
or `forward_left_up`: x forward, y left, z up, Isaac Sim's "world" camera axes). With
`"layout": "world_to_camera"` (or `world_from_camera`) the column holds a flattened 3×4 / 4×4
matrix (or x, y, z, qw, qx, qy, qz) per frame in the simulator's world frame instead, and the
top-level `world_anchor` names
a camera with a `link` and such a column: per episode, hand-eye between that link's forward
kinematics and the anchor's recorded motion gives the base in the world (a top-level
`world_base`, a `pose` column of the base recorded in that world, x, y, z, qw, qx, qy, qz, with
`offset` the description's base origin in the recorded base frame, replaces the hand-eye), and
every such camera is placed in the base frame (on its link, moving) at the episode's middle frame
(`r4r.data.recorded`; molmobot records cameras in its houses, not the base). With
`"layout": "base_from_camera"` the per-frame records are already in the robot's base frame, up
to a constant `offset` (x, y, z of the record's origin in the description's base frame): the
episode's pose is the robust median over its frames, on the camera's link when it moves
(AgiBot's jittering hand extrinsics); `start` and `order` (`matrix` or `rotation_translation`)
pick a camera's 12 values out of a feature shared by several cameras. An episodes
table pose takes precedence. `crop` (x, y, width, height in the delivered video's pixels) makes
a camera of part of a video, e.g. one eye of a side-by-side stereo video, and `size` (width,
height) resizes it (a 4K video read at 512 px): focal, principal point and every pixel are then
at the camera's own resolution (the export maps them back to the video's pixels,
`r4r.merge.video_intrinsics`). `resolution` (width, height) is the video resolution the
camera's pixel values were found at (`focal`, `principal`, `crop`, and the episodes table's
`fx, fy, cx, cy`), in the priors' every block (dataset, groups, stations): on a copy of the
dataset whose videos were re-encoded at another resolution (the finerobotics Hub's 512 px
copies of 640 px deliveries) they are scaled to its videos (`meta/info.json`) when read
(`load_priors`, `load_episode_record`) and back when written (`write_camera`), so one priors
file serves both copies; a camera with a `size` keeps its values (its frames are resized). The
scale must keep the aspect ratio. `role` (`wrist`, `scene`, ...) replaces the feature info's
`camera.role` (validation picks wrist and scene views by it). `ignore` leaves a camera out (one
that rides on no robot body, e.g. worn by a person). `kinematics` refines the robot's
kinematics in `r4r rig` (prior stds; absent: held): `{"joint_offset_deg": 1.0,
"joint_offset_mm": 2.0, "joints": [...], "time_offset_frames": 1.0}`, encoder offsets of hinges /
slides (only `joints`, if given) and a
video/joint time offset on top of `state_shift`; `offsets` (joint name → rad or m) and
`time_offset` (frames) are the values `r4r rig --write` fitted, applied to the joint positions of
every command (`r4r.rago.kinematics.corrected_qpos`). `joint_time_offsets` (`{"^[lr]_(thumb|index)
.*": -6.8}`: regular expression over joint names → frames) adds a measured lag to a group of
joints only, on top of `time_offset` and an episode's own (e.g. hand joints whose state is the
command, ahead of the real fingers).

`record_offsets` fits joints the state does not record, per episode, from the episode's recorded
end-effector poses (`ee_record`, every arm): `{"joints": ["idx01_body_joint1",
"idx02_body_joint2"], "max_mm": 1.0, "max_deg": 0.1}` (`r4r.data.recorded.record_offsets`).
Each episode's offsets are added to `kinematics.offsets` at load time, like an episodes table's
`offset.<joint>`; an episode whose records the fitted chain misses by more than `max_mm` /
`max_deg` (median) does not load (genie-1: the sim parks the unrecorded body lift and pitch in
one of two poses per episode).

`floating` drives floating chains with recorded 6-DoF poses (handheld UMI grippers: the
tracked device is a body on six joints, slides along x, y, z then hinges about z, y, x of the
record's frame): `[{"feature": "observation.state", "position": [0, 1, 2], "orientation":
[3, 4, 5, 6, 7, 8], "rotation": "rot6d_rows", "scale": 1.0}]`, with `rotation` any kind of
`r4r.geometry.rotations.from_columns`. Each entry appends six columns to the joint state, after
the state feature's own: x, y, z (metres) and yaw, pitch, roll of `R = Rz(yaw) Ry(pitch)
Rx(roll)` (radians, unwrapped over the episode); `joints` map them by index like any column.
`name` names the device in the output (`observation.base.<name>.pose`). `confidence` names a
per-frame tracking confidence feature: frames under `min_confidence` (default 0.5) are lost;
`frozen` true also loses frames that repeat the previous frame's record exactly (a tracker
holding its last pose). Lost frames are then filled or left NaN like any other (`fill`). An empty `feature`
(no `position`, `orientation`, `rotation`) is a chain no column records: NaN at load, posed
after the reconstruction by a production step (HiFi-UMI's worn head from the hands' marker
cubes, `r4r.headtags`).
A pose recorded per tracking chunk, each chunk in its own world frame, adds `"chunks":
["<own chunk-id feature>"]` and `"step": {"feature": "action", "columns":
[0, 1, 2, 3, 4, 5]}` (the local step from frame k to k+1, translation then rotation vector in the
device's frame at k): every chunk is moved into the pose's reference chunk (the most common
over the `chunks` features) by chaining the steps across each chunk change
(`r4r.data.lerobot._bridged`); a chunk no step reaches is NaN.

`light_bursts` sets how many bursts of frames the light route of `r4r reconstruct` decodes per
episode (default `LightConfig.bursts`): more for a camera solved per episode from few tracks.
`fit_check: {"confirm_px": 15, "notes": ...}`: an episode the fit check flags keeps its records
unless the light solve brings the check's matches closer by more than `confirm_px`
(`LightConfig.confirm`, `rago.light.gain`; default: the flag alone frees them).

`ee` defines each arm's end effector (`r4r.effectors`, docs/output-spec.md): `{"right":
{"preset": "franka_hand", "body": "panda_hand", "position": [0, 0, 0.1034], "orientation": [1,
0, 0, 0], "pads": [{"body": "leftfinger$"}, {"body": "rightfinger$"}], "closed": 0.0,
"fingertips": {"thumb": {"body": "R_thumb_distal", "offset": [0.02, 0.01, -0.01]}},
"actuation": {"feature": "observation.suction", "index": 0}}}`: a `preset` gives defaults for a
common gripper or hand, every other field overrides it. `type` is `parallel`, `multi_finger`,
`dexterous`, `suction`, `tool` or `none`; `position`, `orientation` (w, x, y, z) place the `ee`
frame in `body`'s frame; `pads` (parallel grippers: the opening is their distance along the
frame's y, minus `closed`) and `fingertips` name points by a regular expression over the bodies
below `body`. `action` is `joint_absolute` when the dataset's action is an absolute joint target
in the state's columns, when its feature info does not say so.

`robot_points` names points on the robot (`{"tip": {"body": "panda_hand", "offset": [0, 0,
0.105]}}`, metres in the body's frame) for picks, pixels clicked on them (`read_picks`, `r4r rig
--picks`, `r4r.rago.keypoints`); every body's origin is also a point, named after the body.

`groups` give a dataset that mixes robots (one description per group of episodes, e.g.
RoboMIND2 agilex: Piper and ARX X5 arms under one label) its own priors per group: `{"arx":
{"match": {"stat": "observation.state/q99", "columns": [2, 8], "above": 0.1}, "description":
"...", "joints": [...], "cameras": {...}}}`. `match` picks the group's episodes from their
statistics in `meta/episodes` (`stats/<stat>`): an episode belongs to the first group where the
largest of `columns`' values exceeds `above` and/or the smallest lies below `below` (`match`
may be a list of such conditions, all of which must hold: e.g. one per arm); episodes no group
matches keep the dataset-level priors. A group's other fields replace the dataset's
(`cameras` and `bodies` entry by entry, as a station's); `stations` then apply on top
(`for_episode`). A group's `base_pose` false writes its episodes' `observation.base.pose` NaN,
as a station's does: episodes whose recorded command drives a base that has no odometry (AgiBot
G1: `{"stat": "action/max", "columns": [20, 21], "above": 0.01}`). Fitted values of a group's
episodes are written into its block.

`stations` hold values per setup: `{"s1": {"cameras": {...}, "bodies": {...}, "kinematics": {...},
"ee": {...}, "joints": [...], "description": "...", "base_odometry": {...}, "base_pose": false}}`,
set on top of the
dataset's (entry by entry;
`kinematics` field by field: a station's fitted `offsets` and `time_offset`, which `r4r rig
--write` puts there for a station's episodes; `ee` arm by arm, replacing that arm's whole entry;
`joints` by `urdf_joint`, replacing the dataset's maps of those joints: a setup with another
gripper model; `description` that setup's own description; `base_odometry` that setup's own
base motion source, replacing the dataset's: a walking station of a robot that also stands;
`base_pose` false: the base's motion in the world is unknown on that setup, so its episodes
are drawn in the base frame at every frame, every camera and end effector posed, and
`observation.base.pose` written NaN, as a dataset-level `"base_pose": false` does for every
episode: a robot that walks with no odometry recorded, every camera on the robot) for the
episodes whose `station` (episodes table) names them.
Static cameras re-placed independently of each other have their own setup keys: an episode's
`station.<camera>` (episodes table) names the block that camera's values come from, on top of
its common `station`'s; only that camera's entry of the block is read (bodies come from the
common station).

Unknown keys are errors (a typo would otherwise be ignored silently), except records kept for
people and never read: `notes`, `base_odometry_measured` (an alternative odometry record) and
a camera's or body's `fitted` (provenance of a fit).
"""

from __future__ import annotations

import contextlib
import functools
import itertools
import json
import logging
import math
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast, overload

from .episode import JointMap

if TYPE_CHECKING:
    from collections.abc import Sequence

    import numpy as np
    import pyarrow as pa

    from r4r.finger_reading import FingerReading
    from r4r.gripper_recovery import GripperRecovery

# The priors tree: the checkout's `priors/`, or `$R4R_PRIORS` (an installed wheel, e.g. an HF Job)
PRIORS = Path(os.environ.get("R4R_PRIORS") or Path(__file__).resolve().parents[3] / "priors")

logger = logging.getLogger(__name__)

# Parsed JSON (priors files, `meta/robot.json`): an untyped boundary, read field by field
type JsonObject = dict[str, Any]


@dataclass(frozen=True, slots=True)
class IntrinsicsColumn:
    """Where a dataset records a camera's intrinsics (see the module doc)."""

    column: str
    layout: Literal["fx_fy_cx_cy", "matrix"] = "fx_fy_cx_cy"
    size: tuple[int, int] | None = None  # width, height the values are given at
    resize: Literal["stretch", "height"] = "stretch"


@dataclass(frozen=True, slots=True)
class PoseColumn:
    """Where a dataset records a camera's pose per episode (see the module doc)."""

    column: str
    path: tuple[str, ...]
    axes: Literal["opencv", "forward_left_up"] = "opencv"
    # `record`: the episode's first row, a JSON string or x, y, z, qw, qx, qy, qz, already in
    # the base frame (on the link, moving); `world_to_camera` / `world_from_camera`: a
    # flattened 3×4 or 4×4 matrix per frame in a world frame, placed in the base frame with
    # the priors' `world_anchor`; `base_from_camera`: such a matrix per frame in the robot's
    # base frame, up to a constant `offset` (the record's frame origin in the description's base
    # frame, m): the episode's pose is the robust median over its frames (on the link, moving)
    layout: Literal["record", "world_to_camera", "world_from_camera", "base_from_camera"] = "record"
    # Per frame, the camera's values start at column `start` of the feature (several cameras in
    # one feature); `order`: `matrix` (3×4 or 4×4 row-major) or `rotation_translation` (R
    # row-major, then t: 12 values)
    start: int = 0
    order: Literal["matrix", "rotation_translation"] = "matrix"
    offset: tuple[float, float, float] = (0.0, 0.0, 0.0)


@dataclass(frozen=True, slots=True)
class GroupMatch:
    """Which episodes form a group (see the module doc): those whose `meta/episodes` statistic
    `stats/<stat>` has, over `columns`, a largest value above `above` and/or a smallest value
    below `below`."""

    stat: str
    columns: tuple[int, ...]
    above: float | None = None
    below: float | None = None

    def matches(self, values: np.ndarray) -> np.ndarray:
        """Per episode, whether its statistic `values` `[E, n]` puts it in the group."""

        import numpy as np

        picked = values[:, list(self.columns)]
        inside = np.ones(len(values), dtype=bool)
        if self.above is not None:
            inside &= picked.max(axis=1) > self.above
        if self.below is not None:
            inside &= picked.min(axis=1) < self.below
        return inside


@dataclass(frozen=True, slots=True)
class RobotPoint:
    """A point rigid with body `body`, at `offset` (m) in the body's frame (its origin by
    default): a link origin, the gripper tip, the flange."""

    body: str
    offset: tuple[float, float, float] = (0.0, 0.0, 0.0)


@dataclass(frozen=True, slots=True)
class CameraPrior:
    mount: Literal["static", "moving"] | None = None
    link: str | None = None
    position: tuple[float, float, float] | None = None
    orientation: tuple[float, float, float, float] | None = None  # w, x, y, z (OpenCV axes)
    position_range: float = math.inf  # metres
    orientation_range_deg: float = 180.0
    lens: Literal["pinhole", "fisheye"] = "pinhole"
    focal: float | None = None  # pixels at the video resolution
    focal_range: float | None = None  # relative; None: unknown (searched)
    # Pixel aspect fy / fx (non-square pixels, e.g. a 848-wide sensor resized to 640): `focal`
    # is fx, fy = focal × aspect; focal corrections keep the ratio
    aspect: float = 1.0
    # Principal point (cx, cy) in pixels of the video (OpenCV pixel centres) with a known
    # `focal`; None: the image centre
    principal: tuple[float, float] | None = None
    # Pinhole: OpenCV radial k1, k2, k3; fisheye: OpenCV fisheye (Kannala–Brandt) k1..k4.
    # None: zero (an ideal pinhole; for a fisheye, unknown: refined from the equidistant model)
    distortion: tuple[float, ...] | None = None
    # Prior std of each coefficient; None: held, except a fisheye without `distortion` (wide)
    distortion_range: float | None = None
    # How often the mount may change within its ranges: dataset, episode (e.g. a static camera
    # re-placed between episodes) or frame
    scope: Literal["dataset", "episode", "frame"] = "dataset"
    # Intrinsics recorded in the dataset's own columns (per episode), if any
    intrinsics: IntrinsicsColumn | None = None
    # Pose recorded in the dataset's own JSON column (per episode), if any
    pose: PoseColumn | None = None
    # A fixed correction applied on top of the recorded pose (`pose`), in the camera's own
    # frame (OpenCV axes): x, y, z (m), qw, qx, qy, qz; the recorded camera-from-base becomes
    # correction⁻¹ · recorded, i.e. base_from_camera · correction. Set per station for a
    # subset of episodes rendered with another camera setup than the record states
    # (InternData-A1 franka-5c46641bda's off-centre hand variants)
    pose_correction: tuple[float, float, float, float, float, float, float] | None = None
    # Left out of every command (a camera on no robot body, e.g. worn by a person)
    ignore: bool = False
    # A moving camera whose mount the priors give, refined by `r4r rig`'s bundles within its
    # ranges (one value for all episodes) instead of held: a by-eye mount that the mount search
    # cannot find (a wrist filled by its own hand) but other held cameras pin
    refine: bool = False
    # Episode scope: an episode's recorded pose (episodes table) is held as it is, with no fit
    # check and never freed by the light route (a pose a setup stage placed through its own
    # gates: dual-franka's side cameras, `r4r.setup_episode_silhouette`)
    hold_record: bool = False
    # The camera's part of the delivered video, (x, y, width, height) in its pixels (one eye of
    # a side-by-side stereo video), then resized to `size` (width, height): every pixel,
    # intrinsic and image size of the camera is at the resulting resolution. None: as delivered
    crop: tuple[int, int, int, int] | None = None
    size: tuple[int, int] | None = None
    # The video resolution (width, height) the pixel values above were found at; values of a
    # dataset copy at another resolution are scaled on reading (module doc)
    resolution: tuple[int, int] | None = None
    # The camera's role (`wrist`, `head`, `scene`, ...) when the feature info declares none or a
    # wrong one (kai0, FineART): the output's `camera.role`, which `r4r.viz.clicks` reads
    role: str | None = None

    def image_size(self, delivered: tuple[int, int]) -> tuple[int, int]:
        """The camera's (height, width) for a delivered video of (height, width) `delivered`."""

        if self.size is not None:
            return self.size[1], self.size[0]
        return delivered if self.crop is None else (self.crop[3], self.crop[2])

    @property
    def cropped(self) -> bool:
        """Whether the camera's frames are a crop or a resize of the delivered video."""

        return self.crop is not None or self.size is not None


@dataclass(frozen=True, slots=True)
class BodyPrior:
    """A body whose offset from its parent is not exactly known (an arm base, a mobile base)."""

    position_range: float  # metres
    orientation_range_deg: float
    scope: Literal["dataset", "episode", "frame"] = "dataset"
    # Fitted correction of the body's offset from its parent (applied after the description's
    # offset, in the body's own frame): position (m) and orientation (wxyz). None: not fitted.
    position: tuple[float, float, float] | None = None
    orientation: tuple[float, float, float, float] | None = None
    # Episode scope: the largest even/odd-burst disagreement (m, deg) at which the light route's
    # per-episode value is kept (None: always kept)
    agreement: tuple[float, float] | None = None


@dataclass(frozen=True, slots=True)
class OdometryGain:
    """A dataset's correction of its recorded base motion, fitted once
    (`r4r.rago.odometry.fit_gain`) and applied to every episode: each step's twist
    `ξ = log(M_{t−1}⁻¹ M_t) = (v, ω)` becomes

        ξ' = (s · v, g · ω + (0, 0, b · Δt))

    `s` scales the distance driven (wheel radius), `g` the turns (track width, heading gain),
    `b` is a constant yaw rate (rad/s, gyro or encoder bias); Δt is the step's duration (s).
    """

    scale: float = 1.0
    heading_gain: float = 1.0
    yaw_rate: float = 0.0

    def then(self, other: OdometryGain) -> OdometryGain:
        """This correction followed by `other` (on the motion this one corrected)."""

        return OdometryGain(
            self.scale * other.scale,
            self.heading_gain * other.heading_gain,
            other.heading_gain * self.yaw_rate + other.yaw_rate,
        )


@dataclass(frozen=True, slots=True)
class BaseOdometry:
    """Where a mobile base's motion is recorded (see `r4r.rago.odometry`): `feature` columns
    `columns` holding planar poses (x, y, θ or x, y, qz, qw), full poses (x, y, z, qw, qx, qy,
    qz, or x, y, z, roll, pitch, yaw: list the columns in that order), body-frame velocities
    (vx, vy, ω), wheel angles (left, right[, steering]) of a caster or differential drive with
    its geometry, or a swerve drive's steering angles (`columns`) and wheel ground speeds (m/s,
    `speed_columns` of `speed_feature`, default `feature`) with each wheel's contact point
    (x, y) in the base frame (`wheels`). `correction` (`OdometryGain`: `scale`, `heading_gain`,
    `yaw_rate`) is applied to every episode's motion when given.

    `legged` (`r4r.odometry.legged`): the motion is estimated from the legs and the IMU, not
    recorded. `columns` are the IMU quaternion (x, y, z, w) on the base, `gyro_columns` its
    rates (rad/s, only for the IMU flag), `feet` the sole point of each foot (body name, point
    in its frame), `load_columns` one effort column per foot whose value times `load_signs`
    grows with the weight the foot carries (e.g. the knee torque). An episode whose odometry is
    flagged is not loaded (its base is not calibrated), or with `flagged` "unknown" loaded with
    its base motion unknown (`base_pose` false: drawn in the base frame at every frame, every
    camera and end effector posed, `observation.base.pose` NaN): the cameras ride on the robot,
    only the base's path in the world is lost (Kuavo lane01: neither the IMU quaternion nor the
    integrated gyro follows the turns the head camera sees on the flagged episodes)."""

    kind: Literal["pose", "velocity", "caster", "swerve", "legged"]
    feature: str | tuple[str, ...]  # several: their columns concatenated
    columns: tuple[int, ...]
    radius: float | None = None
    half_track: float | None = None
    offset: float = 0.0
    signs: tuple[float, float, float] = (1.0, 1.0, 1.0)
    speed_feature: str | None = None
    speed_columns: tuple[int, ...] = ()
    wheels: tuple[tuple[float, float], ...] = ()
    # Fitted once on the calibration sample (`r4r rig --write`): the motion is then held
    correction: OdometryGain | None = None
    # `legged` only
    feet: tuple[tuple[str, tuple[float, float, float]], ...] = ()
    load_columns: tuple[int, ...] = ()
    load_signs: tuple[float, ...] = ()
    gyro_columns: tuple[int, ...] = ()
    # swerve: a timestep whose wheels disagree on one rigid twist by more than this (m/s RMS)
    # drops the wheel that disagrees (`r4r.rago.odometry.swerve_twist`); None: plain least squares
    wheel_tolerance: float | None = None
    # `legged`: what a flagged episode becomes, "fail" (not loaded) or "unknown" (base pose NaN)
    flagged: Literal["fail", "unknown"] = "fail"


@dataclass(frozen=True, slots=True)
class FloatingPose:
    """A recorded 6-DoF pose that drives a floating chain of the description (a handheld
    gripper's tracked pose, see the module doc): `feature` columns `position` (x, y, z, times
    `scale` to metres) and `orientation` of kind `rotation` (`r4r.geometry.rotations`)."""

    feature: str
    position: tuple[int, int, int]
    orientation: tuple[int, ...]
    rotation: str
    scale: float = 1.0
    # Poses recorded per tracking chunk, each chunk in its own world frame (DiverseUMI's SLAM
    # chunks): `chunks` names the chunk-id features, this pose's own first (any others only vote
    # for the reference chunk); `step` (feature, six column indices) is the recorded local step
    # from frame k to k+1, translation `R_k^T (p_{k+1} - p_k)` then rotation vector of
    # `R_k^T R_{k+1}`, valid across a chunk change
    chunks: tuple[str, ...] = ()
    step: tuple[str, tuple[int, ...]] | None = None
    # The device's name in the output (`observation.base.<name>.pose`); empty: the end effector
    # below the chain, else `device<k>`
    name: str = ""
    # Longest run of lost frames (tracking lost between two recorded poses) interpolated, in
    # frames at the dataset's rate; None: `r4r.data.lerobot.FILL_FRAMES`, 0: never
    fill: int | None = None
    # A per-frame tracking confidence (feature, its first column): frames under
    # `min_confidence` are lost (WIYH: `.confidence` 0 on 4-9 % of hand frames)
    confidence: str = ""
    min_confidence: float = 0.5
    # Frames whose record repeats the previous frame's exactly are lost too (a tracker that
    # holds its last pose when it loses the device: WIYH's hands, at confidence 1)
    frozen: bool = False
    # Optional rigid rotation [qw, qx, qy, qz] left-multiplied onto the recorded world frame
    # (p_new = R @ p_old, R_new = R @ R_old), e.g. [0, 1, 0, 0] (180 deg about X) to turn a
    # gravity-down (+z down) VIO world frame into standard +z up.
    world_rotation: tuple[float, float, float, float] | None = None

    @property
    def posed_later(self) -> bool:
        """No recorded feature: the chain is posed after the reconstruction by a production
        step (HiFi-UMI's head, `r4r.headtags`); NaN at load."""

        return not self.feature


@dataclass(frozen=True, slots=True)
class KinematicsPrior:
    """Prior stds of the kinematic refinement in `r4r rig` (see the module doc)."""

    joint_offset_deg: float = 0.0  # hinge encoder offsets
    joint_offset_mm: float = 0.0  # slide encoder offsets
    joints: tuple[str, ...] | None = None  # only these joints (None: all)
    time_offset_frames: float = 0.0  # frames at the dataset's rate
    # Values fitted by `r4r rig --write`, applied to every episode's joint positions: per-joint
    # offsets (rad for hinges, m for slides) and the time offset (frames at the dataset's rate)
    offsets: dict[str, float] = field(default_factory=dict)
    time_offset: float = 0.0
    # Per joint group (a regular expression matched in full against joint names) frames added to
    # `time_offset` for those joints only: a group recorded on its own clock, e.g. hand joints
    # whose state is the command, ahead of the real fingers in the video
    joint_time_offsets: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class RecordOffsets:
    """Joints the state does not record, fitted per episode from its recorded end-effector
    poses (`ee_record`), and the largest median residual (mm, deg) at which the fit is used."""

    joints: tuple[str, ...]
    max_mm: float = 1.0
    max_deg: float = 0.1
    frames: int = 24  # inner frames of the episode used, evenly spread


@dataclass(frozen=True, slots=True)
class ActuationColumn:
    """Where a suction cup's or a tool's actuation is recorded: `feature`, column `index`."""

    feature: str
    index: int = 0


type EffectorType = Literal["parallel", "multi_finger", "dexterous", "suction", "tool", "none"]


@dataclass(frozen=True, slots=True)
class EffectorPrior:
    """One arm's end effector (see the module doc); None fields come from the `preset`."""

    preset: str | None = None
    type: EffectorType | None = None
    body: str | None = None
    position: tuple[float, float, float] | None = None
    orientation: tuple[float, float, float, float] | None = None  # w, x, y, z
    pads: tuple[RobotPoint, RobotPoint] | None = None
    closed: float | None = None
    fingertips: dict[str, RobotPoint] | None = None
    actuation: ActuationColumn | None = None
    stroke_m: float | None = None  # optional override when a sim/variant jaw travel differs from a shared URDF


@dataclass(frozen=True, slots=True)
class DatasetPriors:
    base: Literal["fixed", "mobile"] = "fixed"
    # False: the base's motion in the world is unknown (`observation.base.pose` NaN; the
    # cameras and end effectors in the base frame); a station can set it (module doc)
    base_pose: bool = True
    joints: tuple[JointMap, ...] = ()
    removed_joints: tuple[str, ...] = ()
    state_shift: int = 0
    cameras: dict[str, CameraPrior] = field(default_factory=dict)
    bodies: dict[str, BodyPrior] = field(default_factory=dict)
    base_odometry: BaseOdometry | None = None
    # A corrected robot description replacing the delivered one: a path under `priors/`
    # (e.g. `descriptions/<embodiment>/robot.xml`, shared by an embodiment's datasets). Meshes
    # may point back into the delivery (absolute `meshdir` / filenames).
    description: str | None = None
    # The feature holding the joint state, when `meta/robot.json` names a wrong one
    state_feature: str | tuple[str, ...] | None = None  # several: concatenated
    # Features kept outside the delivery (`r4r.data.tables.SideTable`): a directory
    side_table: str | None = None
    # Corrected video starts of episodes the delivery misplaces in their video files
    # (`r4r.data.video_order`): a parquet file, relative to `priors/` unless absolute
    video_starts: str | None = None
    # Recorded end-effector poses that `r4r ik` turns into joint states (`r4r.ik`): per arm
    ik: dict[str, JsonObject] = field(default_factory=dict)
    # Recorded end-effector poses of a dataset with joint states, checked against forward
    # kinematics by `r4r fkcheck` (`r4r.fkcheck`): per arm, the `ik` fields without the chain
    ee_record: dict[str, JsonObject] = field(default_factory=dict)
    # Joints fitted per episode from the `ee_record` poses (module doc)
    record_offsets: RecordOffsets | None = None
    # Recorded 6-DoF poses appended to the state as floating-chain joints (module doc)
    floating: tuple[FloatingPose, ...] = ()
    # Kinematic refinement in `r4r rig` (absent: held)
    kinematics: KinematicsPrior | None = None
    # Named points on the robot (body origins are points without being named here)
    robot_points: dict[str, RobotPoint] = field(default_factory=dict)
    # Per-station overrides (raw priors fields `cameras`, `bodies`, set on top of the
    # dataset's, entry by entry): {station: {"cameras": {...}, "bodies": {...}}}
    stations: dict[str, JsonObject] = field(default_factory=dict)
    # Per-group priors of a dataset mixing robots (raw fields, each with its `match`), and the
    # group these priors are for (None: the dataset level)
    groups: dict[str, JsonObject] = field(default_factory=dict)
    group: str | None = None
    # The camera on a known link that ties cameras recorded in a world frame (pose `layout`
    # world_*) to the robot's base, per episode (`r4r.data.recorded`)
    world_anchor: str | None = None
    # The robot base's recorded pose in that world frame (a `pose` column of x, y, z, qw, qx,
    # qy, qz rows, layout `world_from_camera`; `offset`: the description's base origin in the
    # recorded base frame, m): when given it places the base instead of the anchor's hand-eye,
    # which cannot see the translation along the axis of an episode whose hand turns about one
    # axis only (molmobot FrankaPickOmniCamConfig: bases 2-25 cm off, overlays 20-140 px)
    world_base: PoseColumn | None = None
    # End effectors per arm name (absent: detected from the presets, `r4r.effectors`)
    ee: dict[str, EffectorPrior] = field(default_factory=dict)
    # `joint_absolute`: the action is an absolute joint target in the state's columns
    action: Literal["joint_absolute"] | None = None
    # Bursts of frames per episode in the light route (`rago.light.LightConfig.bursts`; None: its
    # default)
    light_bursts: int | None = None
    # The fit check's confirmation (pixels; `LightConfig.confirm`; None: off)
    fit_check: float | None = None
    # Gripper channel faults to look for (`r4r.checks.gripper.GripperFaults`, raw fields; None:
    # off): a hand whose recorded opening is constant or only its rails is written NaN
    gripper_faults: JsonObject | None = None
    # Integrity checks by design for this dataset (`r4r.checks.integrity`: `{"ignore": [check,
    # ...], "notes": why}`; None: every check)
    integrity: JsonObject | None = None
    # What the recorded gripper channel is (`docs/output-spec.md`, 'Gripper opening'):
    # "measured" (the jaws' position: during a grasp it stops at the object), "command" (a
    # commanded / leader value: during a grasp it reads closed while the jaws rest on the
    # object), None: not known. Written to `meta/robot.json` effectors as `opening_source`
    gripper_source: Literal["measured", "command"] | None = None
    # A binary gripper command turned back into joint angles (`r4r.gripper_recovery`: raw
    # fields; None: off), adding the features `r4r/gripper.state` and `r4r/gripper.action`
    gripper_recovery: JsonObject | None = None
    # A gripper's finger angle per frame from its motor reading and wrist-view readings
    # (`r4r.finger_reading`: raw fields, one object or a list, one per gripper; None: off),
    # adding the feature `r4r/finger.angle` (or each entry's `name`)
    finger_reading: JsonObject | list | None = None
    # Episodes left out of produce and of the export (`r4r.data.lerobot.excluded_episodes`):
    # `{"column": <meta/episodes column>, "values": [...], "notes": why}`, every episode whose
    # delivered value of the column is one of `values` (airoa-moma-5k: an HSR unit whose head
    # camera no mount fits); `"export_only": true` keeps them in produce (its episode list and
    # shard map unchanged, so a root produced before the exclusion re-produces only the shards
    # that changed) and leaves them out of the export only (fineart); `"reasons": {<class>:
    # [values]}` names why each value is left out (`r4r.removed`: the published
    # `meta/r4r_removed_episodes.parquet` and the card's "Removed episodes (r4r)"; values it
    # does not name are `excluded`); None: none
    exclude: JsonObject | None = None
    # The delivered videos (and the Hub's `pre-r4r` branch the export reads) store BGR frames
    # as RGB (docs/video-color-fix.md): every video file the export writes (a removed episode's
    # file cut, `r4r.video_cut`) is re-encoded with red and blue swapped back, never copied, so a
    # re-export never brings the swapped colours back over the recoloured files on main
    video_rb_swap: bool = False
    # With `video_rb_swap`, the orientation of the videos on the Hub's `main`, which an export
    # read from main (`r4r.source_view`) cuts: "rgb" (recoloured by the colour pass: cut as
    # they are), "bgr" (still the delivery's: cut files swapped back, as from the delivery);
    # None: unknown, and such an export stops (agilex-5b28, 2026-11-25: main never recoloured,
    # the view export assumed it was and pushed BGR cut files)
    video_rb_main: str | None = None
    # The delivered data `timestamp` column is a bad label on some episodes (primebot batch4:
    # 1,659 episodes off the frame grid by up to 3.1 s while rows, frames and video stay 1:1):
    # every reader takes `timestamp` = `frame_index` / fps, and the export publishes it so
    # (LeRobot then finds each frame)
    timestamps_from_frame_index: bool = False
    # The raw fields these priors were parsed from (for merging group and station overrides)
    raw: JsonObject = field(default_factory=dict, repr=False, compare=False)
    notes: str = ""

    @property
    def side_directory(self) -> Path | None:
        """The side table's directory (`side_table`, relative to `priors/` unless absolute)."""

        return None if self.side_table is None else PRIORS / self.side_table

    @property
    def gripper_recovery_config(self) -> GripperRecovery | None:
        """`gripper_recovery` parsed (`r4r.gripper_recovery.parse`; `stops` under `priors/`)."""

        from r4r.gripper_recovery import parse

        return parse(self.gripper_recovery, PRIORS, "priors gripper_recovery")

    @property
    def finger_reading_configs(self) -> tuple[FingerReading, ...]:
        """`finger_reading` parsed (`r4r.finger_reading.parse_all`; `readings` under
        `priors/`), one per gripper."""

        from r4r.finger_reading import parse_all

        return parse_all(self.finger_reading, PRIORS, "priors finger_reading")

    @property
    def video_starts_path(self) -> Path | None:
        """The corrected video starts (`video_starts`, relative to `priors/` unless absolute)."""

        return None if self.video_starts is None else PRIORS / self.video_starts

    @property
    def replaced(self) -> frozenset[str]:
        """Joints whose metadata mapping these priors replace or remove."""

        return frozenset({j.name for j in self.joints} | set(self.removed_joints))

    def joint_map(self, metadata: tuple[JointMap, ...]) -> tuple[JointMap, ...]:
        """The dataset's joint mapping with these priors applied."""

        return tuple(j for j in metadata if j.name not in self.replaced) + self.joints

    def group_matches(self) -> dict[str, tuple[GroupMatch, ...]]:
        """Each group's `match` conditions (all must hold), in file order (the first matching
        group takes an episode)."""

        return {
            name: tuple(
                GroupMatch(c["stat"], tuple(c["columns"]), c.get("above"), c.get("below"))
                for c in _conditions(block["match"])
            )
            for name, block in self.groups.items()
        }

    def for_group(self, group: str | None) -> DatasetPriors:
        """These priors with a group's fields applied (the module doc), if any."""

        block = self.groups.get(group) if group is not None else None
        if block is None:
            return self
        merged = {**self.raw, **{k: v for k, v in block.items() if k != "match"}}
        for kind in ("cameras", "bodies"):
            merged[kind] = _merged(self.raw.get(kind, {}), block.get(kind, {}))
        from dataclasses import replace

        return replace(_parsed(merged, f"group {group}"), group=group)

    def for_episode(
        self,
        group: str | None,
        station: str | None,
        camera_stations: Mapping[str, str] | None = None,
    ) -> DatasetPriors:
        """An episode's priors: its group's (if any), then its station's overrides, then each
        camera's own station (`camera_stations`: camera → station) for that camera."""

        return self.for_group(group).for_station(station, camera_stations)

    def with_joint_offsets(self, offsets: Mapping[str, float]) -> DatasetPriors:
        """These priors with an episode's own joint offsets added to `kinematics.offsets`
        (`EpisodeRecord.joint_offsets`)."""

        if not offsets:
            return self
        from dataclasses import replace

        kinematics = self.kinematics or KinematicsPrior()
        summed = dict(kinematics.offsets)
        for joint, value in offsets.items():
            summed[joint] = summed.get(joint, 0.0) + float(value)
        return replace(self, kinematics=replace(kinematics, offsets=summed))

    def with_time_offset(self, frames: float) -> DatasetPriors:
        """These priors with an episode's own video/joint time offset (frames) added to
        `kinematics.time_offset` (`EpisodeRecord.time_offset`)."""

        if not frames:
            return self
        from dataclasses import replace

        kinematics = self.kinematics or KinematicsPrior()
        shifted = replace(kinematics, time_offset=kinematics.time_offset + frames)
        return replace(self, kinematics=shifted)

    def with_body_corrections(self, corrections: Mapping[str, tuple[float, ...]]) -> DatasetPriors:
        """These priors with an episode's own root corrections (`EpisodeRecord.body_corrections`:
        body → x, y, z, qw, qx, qy, qz) applied after each body's fitted correction (in the
        body's own frame, like `bodies.<body>.position/orientation`). Each body must be a free
        body of the priors (`bodies`)."""

        if not corrections:
            return self
        from dataclasses import replace

        bodies = dict(self.bodies)
        for name, values in corrections.items():
            if name not in bodies:
                raise ValueError(
                    f"per-episode root correction of {name}: not a free body of the priors "
                    f"(bodies: {sorted(bodies)})"
                )
            body = bodies[name]
            position, orientation = _composed(
                (body.position or (0.0, 0.0, 0.0), body.orientation or (1.0, 0.0, 0.0, 0.0)),
                (tuple(values[:3]), tuple(values[3:7])),
            )
            bodies[name] = replace(body, position=position, orientation=orientation)
        return replace(self, bodies=bodies)

    def for_station(
        self, station: str | None, camera_stations: Mapping[str, str] | None = None
    ) -> DatasetPriors:
        """These priors with a station's overrides (cameras, bodies, kinematics, ee, joints,
        description) applied, if any; then, for each camera of `camera_stations`, that camera's
        entry of its own station."""

        override = self.stations.get(str(station)) if station is not None else None
        names = camera_stations or {}
        own = {
            camera: values
            for camera, name in names.items()
            if (values := self.stations.get(str(name), {}).get("cameras", {}).get(camera))
        }
        if not override and not own:
            return self
        from dataclasses import replace

        override = override or {}
        where = ", ".join([f"station {station}", *(f"{c} station {names[c]}" for c in own)])
        cameras = _merged(self.raw.get("cameras", {}), override.get("cameras", {}))
        cameras = _merged(cameras, own)
        bodies = _merged(self.raw.get("bodies", {}), override.get("bodies", {}))
        kinematics = self.kinematics
        if "kinematics" in override:  # the station's own fitted joint / time offsets
            merged = {**self.raw.get("kinematics", {}), **override["kinematics"]}
            kinematics = _kinematics(merged, where)
        ee = self.ee
        if "ee" in override:  # another end effector on this setup, arm by arm
            ee = {**ee, **_effectors(override["ee"], where)}
        joints = self.joints
        if "joints" in override:  # its maps replace the dataset's for the same joints
            own_maps = _joint_maps(override["joints"], f"{where}: joints")
            names = {m.name for m in own_maps}
            joints = tuple(m for m in joints if m.name not in names) + own_maps
        return replace(
            self,
            cameras=_cameras(cameras, where),
            bodies=_bodies(bodies, where),
            kinematics=kinematics,
            ee=ee,
            joints=joints,
            description=override.get("description", self.description),
            base_pose=bool(override.get("base_pose", self.base_pose)),
            base_odometry=(
                _odometry(override["base_odometry"], f"{where}: base_odometry")
                if "base_odometry" in override
                else self.base_odometry
            ),
        )


def _conditions(match: JsonObject | list[JsonObject]) -> list[JsonObject]:
    """A group's `match`: one condition, or a list of them that must all hold."""

    return list(match) if isinstance(match, list) else [match] if match else []


FAMILY_FILE = "family.json"
TYPE_KEYS = frozenset({"match", "priors"})
TYPE_MATCH_KEYS = frozenset({"info", "in"})
TYPE_NAME_KEYS = frozenset({"name"})


def priors_path(root: Path) -> Path:
    """The priors file of a delivery root `<family>/datasets/<dataset>`: its own
    `priors/<family>/<dataset>.json` when it exists, else the shared file of the first type of
    `priors/<family>/family.json` it matches (families of many single-episode roots), else its
    own path (absent: no priors)."""

    own = PRIORS / root.parent.parent.name / f"{root.name}.json"
    if own.exists():
        return own
    return _typed_path(root) or own


def _typed_path(root: Path) -> Path | None:
    """The shared priors file of a root's type (`family.json`), None when no type matches.

    `family.json` lists types in order, `{"types": [{"match": {"info": "robot_type", "in":
    ["a", "b"]}, "priors": "a.json"}]}`: a root has the first type where the `info` key of its
    `meta/info.json` takes one of the `in` values; `priors` is relative to the family's folder.
    A match `{"name": REGEX}` instead searches the root's folder name (SharpaDex: one calibration
    per robot and date range, named in the season, while every `robot_type` is `robot`).
    """

    family = PRIORS / root.parent.parent.name / FAMILY_FILE
    if not family.exists():
        return None
    types = _family_types(family, family.stat().st_mtime_ns)
    info_path = root / "meta" / "info.json"
    info = json.loads(info_path.read_text()) if info_path.exists() else {}
    for match, name in types:
        if "name" in match:
            hit = re.search(match["name"], root.name) is not None
        else:
            hit = info.get(match["info"]) in match["in"]
        if hit:
            return family.parent / name
    return None


@functools.lru_cache(maxsize=8)
def _family_types(path: Path, modified: int) -> tuple[tuple[JsonObject, str], ...]:
    """A `family.json`'s types, checked, read once per process (again if the file changes:
    `modified` is its mtime)."""

    del modified  # part of the cache key only
    raw = _checked(json.loads(path.read_text()), frozenset({"types", "notes"}), str(path))
    out = []
    for i, block in enumerate(raw.get("types", [])):
        where = f"{path}: types[{i}]"
        _checked(block, TYPE_KEYS, where)
        match = block.get("match", {})
        if set(match) not in (TYPE_MATCH_KEYS, TYPE_NAME_KEYS) or "priors" not in block:
            raise ValueError(
                f"{where} needs `priors` and a `match` with `info` and `in`, or `name`"
            )
        out.append((match, block["priors"]))
    return tuple(out)


IMAGE_PREFIX = "observation.images."


def camera_name(key: str) -> str:
    """A camera's name: its video key without `observation.images.` (or without `observation.`
    for roots that keep their videos as `observation.<name>`, e.g. FetchMan)."""

    for prefix in (IMAGE_PREFIX, "observation."):
        if key.startswith(prefix):
            return key.removeprefix(prefix)
    return key


def video_sizes(root: Path) -> dict[str, tuple[int, int]]:
    """Each camera's video (width, height) in the root's `meta/info.json` (its `video.width` /
    `video.height`, else its `shape` [height, width, channels])."""

    path = root / "meta" / "info.json"
    if not path.exists():
        return {}
    features = json.loads(path.read_text())["features"]
    return {camera_name(k): video_size(f) for k, f in features.items() if f["dtype"] == "video"}


def video_size(feature: JsonObject) -> tuple[int, int]:
    """A video feature's (width, height): its `video.width` / `video.height`, else its `shape`
    [height, width, channels]."""

    info = feature.get("info") or {}
    if info.get("video.width") and info.get("video.height"):
        return int(info["video.width"]), int(info["video.height"])
    return int(feature["shape"][1]), int(feature["shape"][0])


# A scale's two axes may differ by this much (relative) and still count as one aspect ratio
# (a re-encode rounds the height to even pixels)
ASPECT_TOLERANCE = 0.01


def pixel_scales(root: Path, raw: JsonObject | None = None) -> dict[str, tuple[float, float]]:
    """Per camera with a `resolution` (module doc) that is not its video's, the factors (x, y)
    from the priors' pixels to the video's: cameras resized by a `size` are left out (their
    values are at `size` whatever the video). `raw`: the priors file's fields (read when None).
    """

    if raw is None:
        path = priors_path(root)
        if not path.exists():
            return {}
        raw = cast("JsonObject", json.loads(path.read_text()))
    found = {n: c["resolution"] for n, c in raw.get("cameras", {}).items() if c.get("resolution")}
    if not found:
        return {}
    sizes = video_sizes(root)
    out = {}
    for name, (width, height) in found.items():
        if name not in sizes or raw["cameras"][name].get("size"):
            continue
        video = sizes[name]
        sx, sy = video[0] / width, video[1] / height
        if (sx, sy) == (1.0, 1.0):
            continue
        if abs(sx / sy - 1.0) > ASPECT_TOLERANCE:
            raise ValueError(
                f"{root}: camera {name}: priors at {width}x{height}, video {video[0]}x{video[1]}:"
                " another aspect ratio, the values do not scale"
            )
        out[name] = (sx, sy)
    return out


def scaled_intrinsics(
    values: tuple[float, float, float, float], scale: tuple[float, float]
) -> tuple[float, float, float, float]:
    """`fx, fy, cx, cy` at a resolution `scale` (x, y) times the given one (principal point in
    OpenCV pixel centres: `(c + 0.5) · s − 0.5`)."""

    fx, fy, cx, cy = values
    sx, sy = scale
    return fx * sx, fy * sy, (cx + 0.5) * sx - 0.5, (cy + 0.5) * sy - 0.5


def _scaled_camera(block: JsonObject, scale: tuple[float, float], to_video: bool) -> JsonObject:
    """A camera block's pixel fields (`focal`, `principal`, `crop`) at the video's resolution
    (`to_video`) or back at the priors' (`scale`: priors → video, x and y)."""

    sx, sy = scale if to_video else (1.0 / scale[0], 1.0 / scale[1])
    out = dict(block)
    if out.get("focal") is not None:
        out["focal"] = float(out["focal"]) * sx
    if out.get("principal"):
        cx, cy = out["principal"]
        out["principal"] = [(cx + 0.5) * sx - 0.5, (cy + 0.5) * sy - 0.5]
    if out.get("crop"):
        x, y, w, h = out["crop"]
        out["crop"] = [round(x * sx), round(y * sy), round(w * sx), round(h * sy)]
    return out


def _rescaled(raw: JsonObject, scales: Mapping[str, tuple[float, float]], where: str) -> JsonObject:
    """The priors' camera blocks (dataset, groups, stations) at the video resolution (module
    doc): `scales` from `pixel_scales`. A scaled block's `resolution` becomes the video's."""

    if not scales:
        return raw
    sizes = {
        n: [round(r * f) for r, f in zip(raw["cameras"][n]["resolution"], scales[n], strict=True)]
        for n in scales
    }

    def cameras(blocks: Mapping[str, JsonObject]) -> dict[str, JsonObject]:
        out = dict(blocks)
        for name in scales.keys() & blocks.keys():
            own, dataset = blocks[name].get("resolution"), raw["cameras"][name]["resolution"]
            if own is not None and list(own) != list(dataset):
                raise ValueError(
                    f"{where}: cameras.{name}: a block at {own}, the dataset's at {dataset}: one"
                    " resolution per camera"
                )
            out[name] = _scaled_camera(blocks[name], scales[name], to_video=True)
            if own is not None:
                out[name]["resolution"] = sizes[name]
        return out

    out = {**raw, "cameras": cameras(raw["cameras"])}
    for kind in ("groups", "stations"):
        if kind in raw:
            out[kind] = {
                k: {**v, "cameras": cameras(v["cameras"])} if "cameras" in v else v
                for k, v in raw[kind].items()
            }
    return out


def _crops_rescaled(raw: JsonObject, root: Path) -> JsonObject:
    """A camera with a `size`, a `crop` and a `resolution` (one eye of a stereo video read at a
    fixed size) on a copy of the dataset re-encoded at another resolution (the finerobotics Hub's
    512 px LingYu): its `crop` is in the delivered video's pixels, so it is scaled to the copy's
    video; its focal and principal point are at `size` and stay (`pixel_scales` leaves such cameras
    out)."""

    blocks = raw.get("cameras", {})
    wanted = {
        n: c for n, c in blocks.items() if c.get("size") and c.get("crop") and c.get("resolution")
    }
    if not wanted:
        return raw
    sizes = video_sizes(root)
    cameras = dict(blocks)
    for name, block in wanted.items():
        if name not in sizes:
            continue
        (vw, vh), (rw, rh) = sizes[name], block["resolution"]
        sx, sy = vw / rw, vh / rh
        if (sx, sy) == (1.0, 1.0):
            continue
        if abs(sx / sy - 1.0) > ASPECT_TOLERANCE:
            raise ValueError(
                f"{root}: camera {name}: crop at {rw}x{rh}, video {vw}x{vh}: another aspect ratio"
            )
        x, y, w, h = block["crop"]
        crop = [round(x * sx), round(y * sy), round(w * sx), round(h * sy)]
        cameras[name] = {**block, "crop": crop, "resolution": [vw, vh]}
    return {**raw, "cameras": cameras}


# A camera block's fields in pixels of the video they were found at (module doc, `resolution`)
PIXEL_FIELDS = ("focal", "principal", "crop")


def unscaled_cameras(raw: JsonObject, features: Mapping[str, JsonObject]) -> dict[str, list[int]]:
    """Cameras whose priors give pixel values (`PIXEL_FIELDS`, in any block: dataset, groups,
    stations) without a `resolution` while their video in `meta/info.json` `features` was
    re-encoded at another size (`video.source_resolution` not the video's): camera -> that
    source resolution. Such values are read as the video's pixels, so a focal found on the
    delivered frames is not rescaled (2026-challenge-demos: BEHAVIOR's 720 px head focal on the
    512 px copy). A camera with a `size` keeps its values (its frames are resized)."""

    sources = {}
    for key, feature in features.items():
        info = feature.get("info") or {}
        source = info.get("video.source_resolution")
        if feature.get("dtype") != "video" or not source:
            continue
        width, height = video_size(feature)
        if sorted(int(v) for v in source) != sorted((width, height)):
            sources[camera_name(key)] = [int(v) for v in source]
    if not sources:
        return {}
    blocks = [raw.get("cameras", {})] + [
        v.get("cameras", {}) for kind in ("groups", "stations") for v in raw.get(kind, {}).values()
    ]
    dataset = raw.get("cameras", {})
    out = {}
    for name, source in sources.items():
        own = dataset.get(name, {})
        if own.get("resolution") or own.get("size"):
            continue
        if any(any(b.get(name, {}).get(f) is not None for f in PIXEL_FIELDS) for b in blocks):
            out[name] = source
    return out


def load_priors(root: Path) -> DatasetPriors:
    """The priors of a dataset root (empty when none were written). Raises when a camera's pixel
    values have no `resolution` on a video re-encoded at another size (`unscaled_cameras`)."""

    path = priors_path(root)
    if not path.exists():
        return DatasetPriors()
    raw = _checked(json.loads(path.read_text()), TOP_KEYS, str(path))
    info = root / "meta" / "info.json"
    if info.exists():
        unscaled = unscaled_cameras(raw, json.loads(info.read_text()).get("features", {}))
        if unscaled:
            raise ValueError(
                f"{path}: cameras {unscaled} (camera -> source resolution): pixel values without"
                " a `resolution` on videos re-encoded at another size; give the resolution they"
                " were found at"
            )
    raw = _rescaled(raw, pixel_scales(root, raw), str(path))
    raw = _crops_rescaled(raw, root)
    for group, block in raw.get("groups", {}).items():
        _checked(block, GROUP_KEYS, f"{path}: groups.{group}")
        conditions = _conditions(block.get("match", {}))
        for condition in conditions:
            _checked(condition, MATCH_KEYS, f"{path}: groups.{group}.match")
        if not conditions or any("stat" not in c or "columns" not in c for c in conditions):
            raise ValueError(f"{path}: groups.{group} needs a `match` with `stat` and `columns`")
    priors = _parsed(raw, str(path))
    for group in priors.groups:  # each group's fields parse
        priors.for_group(group)
    return priors


def _parsed(raw: JsonObject, path: str) -> DatasetPriors:
    """Priors from a priors file's (or a merged group's) raw fields; `path` names them in
    errors."""

    joints = _joint_maps(raw.get("joints", []), f"{path}: joints")
    cameras = _cameras(raw.get("cameras", {}), str(path))
    bodies = _bodies(raw.get("bodies", {}), str(path))
    for station, override in raw.get("stations", {}).items():
        _checked(override, STATION_KEYS, f"{path}: stations.{station}")
    odometry = _odometry(raw.get("base_odometry"), f"{path}: base_odometry")
    return DatasetPriors(
        base=raw.get("base", "fixed"),
        base_pose=bool(raw.get("base_pose", True)),
        base_odometry=odometry,
        bodies=bodies,
        joints=joints,
        removed_joints=tuple(raw.get("removed_joints", [])),
        state_shift=int(raw.get("state_shift", 0)),
        cameras=cameras,
        description=raw.get("description"),
        state_feature=_feature(raw.get("state_feature")),
        side_table=raw.get("side_table"),
        video_starts=raw.get("video_starts"),
        gripper_faults=raw.get("gripper_faults"),
        integrity=raw.get("integrity"),
        gripper_source=_gripper_source(raw.get("gripper_source"), str(path)),
        gripper_recovery=raw.get("gripper_recovery"),
        finger_reading=raw.get("finger_reading"),
        exclude=_exclude(raw.get("exclude"), str(path)),
        video_rb_swap=bool(raw.get("video_rb_swap", False)),
        video_rb_main=raw.get("video_rb_main"),
        timestamps_from_frame_index=bool(raw.get("timestamps_from_frame_index", False)),
        ik=raw.get("ik", {}),
        ee_record=raw.get("ee_record", {}),
        record_offsets=_record_offsets(raw.get("record_offsets"), raw, str(path)),
        floating=tuple(
            FloatingPose(
                f["feature"],
                tuple(f.get("position", ())),
                tuple(f.get("orientation", ())),
                f.get("rotation", ""),
                float(f.get("scale", 1.0)),
                tuple(f.get("chunks", ())),
                (f["step"]["feature"], tuple(f["step"]["columns"])) if "step" in f else None,
                f.get("name", ""),
                None if f.get("fill") is None else int(f["fill"]),
                f.get("confidence", ""),
                float(f.get("min_confidence", 0.5)),
                bool(f.get("frozen", False)),
                None
                if f.get("world_rotation") is None
                else (
                    float(f["world_rotation"][0]),
                    float(f["world_rotation"][1]),
                    float(f["world_rotation"][2]),
                    float(f["world_rotation"][3]),
                ),
            )
            for f in (
                _checked(f, _keys(FloatingPose), f"{path}: floating")
                for f in raw.get("floating", [])
            )
        ),
        kinematics=_kinematics(raw.get("kinematics"), str(path)),
        robot_points=_robot_points(raw.get("robot_points", {}), str(path)),
        stations=raw.get("stations", {}),
        groups=raw.get("groups", {}),
        world_anchor=raw.get("world_anchor"),
        world_base=_pose_column(raw.get("world_base"), f"{path}: world_base"),
        ee=_effectors(raw.get("ee", {}), str(path)),
        action=raw.get("action"),
        light_bursts=int(raw["light_bursts"]) if raw.get("light_bursts") else None,
        fit_check=_fit_check(raw.get("fit_check"), str(path)),
        raw=raw,
        notes=raw.get("notes", ""),
    )


def _joint_maps(raw: list[JsonObject], where: str) -> tuple[JointMap, ...]:
    return tuple(
        JointMap(
            j["urdf_joint"],
            j["index"],
            float(j.get("sign", 1.0)),
            tuple(j["from"]) if j.get("from") else None,
            tuple(j["to"]) if j.get("to") else None,
            tuple(j["clip"]) if j.get("clip") else None,
            float(j["play"]) if j.get("play") else None,
            float(j["period"]) if j.get("period") else None,
            _squeeze(j.get("squeeze"), where),
            _knots(j.get("knots"), where),
        )
        for j in (_checked(j, JOINT_KEYS, where) for j in raw)
    )


def _exclude(raw: JsonObject | None, where: str) -> JsonObject | None:
    """The priors' `exclude` (`DatasetPriors.exclude`), checked."""

    if not raw:
        return None
    _checked(
        raw, frozenset({"column", "values", "notes", "export_only", "reasons"}), f"{where} exclude"
    )
    if not isinstance(raw.get("column"), str) or not raw.get("values"):
        raise ValueError(f"{where}: exclude needs a `column` and non-empty `values`")
    reasons = raw.get("reasons") or {}
    if not isinstance(reasons, dict):
        raise ValueError(f"{where}: exclude `reasons` is {{class: [values]}}")
    values = {str(v) for v in raw["values"]}
    for name, listed in reasons.items():
        stray = {str(v) for v in listed} - values
        if stray:
            raise ValueError(
                f"{where}: exclude reason {name!r} names values not excluded: {sorted(stray)[:5]}"
            )
    return raw


def _squeeze(raw: JsonObject | None, where: str) -> tuple[int, float, float] | None:
    """A joint map's `squeeze` (`JointMap`): `{"index", "gap", "offset"}`."""

    if not raw:
        return None
    _checked(raw, frozenset({"index", "gap", "offset"}), f"{where} squeeze")
    return int(raw["index"]), float(raw["gap"]), float(raw["offset"])


def _knots(raw: list[list[float]] | None, where: str) -> tuple[tuple[float, float], ...] | None:
    """A joint map's `knots` (`JointMap`): `[[x, q], ...]`, at least two, x increasing."""

    if not raw:
        return None
    knots = tuple((float(x), float(q)) for x, q in raw)
    if len(knots) < 2 or any(b[0] <= a[0] for a, b in itertools.pairwise(knots)):
        raise ValueError(f"{where}: joint map knots need >= 2 points with x increasing")
    return knots


@overload
def _feature(value: str | list[str]) -> str | tuple[str, ...]: ...
@overload
def _feature(value: str | list[str] | None) -> str | tuple[str, ...] | None: ...
def _feature(value: str | list[str] | None) -> str | tuple[str, ...] | None:
    return tuple(value) if isinstance(value, list) else value


def _keys(cls: type) -> frozenset[str]:
    """The JSON keys of a priors dataclass: its field names."""

    return frozenset(f.name for f in fields(cls))


TOP_KEYS = _keys(DatasetPriors) - {"raw", "group"} | {"base_odometry_measured", "limitations"}
JOINT_KEYS = frozenset(
    {"index", "urdf_joint", "sign", "from", "to", "clip", "play", "period", "squeeze", "knots"}
)
STATION_KEYS = frozenset(
    {"cameras", "bodies", "kinematics", "ee", "joints", "description", "base_odometry", "base_pose"}
)
# What a group may set (the robot and its cameras, whether its base pose is known; not
# stations, odometry or other groups)
GROUP_KEYS = frozenset(
    {
        "match",
        "base_pose",
        "description",
        "joints",
        "removed_joints",
        "state_shift",
        "state_feature",
        "cameras",
        "bodies",
        "kinematics",
        "robot_points",
        "ee",
        "ee_record",
        "action",
        "notes",
    }
)
MATCH_KEYS = _keys(GroupMatch)
CAMERA_KEYS = _keys(CameraPrior) | {"fitted"}
BODY_KEYS = _keys(BodyPrior) | {"fitted"}
POSE_KEYS = frozenset({"position", "orientation"})
RANGE_KEYS = frozenset({"position_range", "orientation_range_deg"})


def _checked(raw: JsonObject, allowed: frozenset[str], where: str) -> JsonObject:
    """`raw`, after rejecting keys outside `allowed`."""

    unknown = set(raw) - allowed
    if unknown:
        raise ValueError(
            f"{where}: unknown priors keys {sorted(unknown)}; known: {sorted(allowed)}"
        )
    return raw


def _kinematics(raw: JsonObject | None, where: str) -> KinematicsPrior | None:
    if not raw:
        return None
    _checked(raw, _keys(KinematicsPrior) | {"fitted"}, f"{where}: kinematics")
    joints = raw.get("joints")
    return KinematicsPrior(
        float(raw.get("joint_offset_deg", 0.0)),
        float(raw.get("joint_offset_mm", 0.0)),
        None if joints is None else tuple(joints),
        float(raw.get("time_offset_frames", 0.0)),
        {str(k): float(v) for k, v in raw.get("offsets", {}).items()},
        float(raw.get("time_offset", 0.0)),
        {str(k): float(v) for k, v in raw.get("joint_time_offsets", {}).items()},
    )


def _record_offsets(raw: JsonObject | None, top: JsonObject, where: str) -> RecordOffsets | None:
    if raw is None:
        return None
    _checked(raw, _keys(RecordOffsets), f"{where}: record_offsets")
    if not top.get("ee_record"):
        raise ValueError(f"{where}: record_offsets needs an `ee_record` block")
    return RecordOffsets(
        tuple(raw["joints"]),
        float(raw.get("max_mm", 1.0)),
        float(raw.get("max_deg", 0.1)),
        int(raw.get("frames", 24)),
    )


def _gripper_source(raw: object, where: str) -> Literal["measured", "command"] | None:
    if raw is None or raw in ("measured", "command"):
        return raw  # type: ignore[return-value]
    raise ValueError(f"{where}: gripper_source {raw!r}: 'measured', 'command' or absent")


def _fit_check(raw: JsonObject | None, where: str) -> float | None:
    if raw is None:
        return None
    return float(
        _checked(raw, frozenset({"confirm_px", "notes"}), f"{where}: fit_check")["confirm_px"]
    )


def _point(raw: JsonObject, where: str) -> RobotPoint:
    _checked(raw, _keys(RobotPoint), where)
    return RobotPoint(raw["body"], tuple(raw.get("offset", (0.0, 0.0, 0.0))))


def _effectors(raw: Mapping[str, JsonObject], where: str) -> dict[str, EffectorPrior]:
    out = {}
    for arm, e in raw.items():
        at = f"{where}: ee.{arm}"
        _checked(e, _keys(EffectorPrior), at)
        pads = e.get("pads")
        if pads is not None and len(pads) != 2:
            raise ValueError(f"{at}.pads: two points (one per jaw)")
        tips = e.get("fingertips")
        actuation = e.get("actuation")
        if actuation is not None:
            _checked(actuation, _keys(ActuationColumn), f"{at}.actuation")
        out[arm] = EffectorPrior(
            preset=e.get("preset"),
            type=e.get("type"),
            body=e.get("body"),
            position=tuple(e["position"]) if e.get("position") is not None else None,
            orientation=tuple(e["orientation"]) if e.get("orientation") is not None else None,
            pads=None if pads is None else (_point(pads[0], at), _point(pads[1], at)),
            closed=None if e.get("closed") is None else float(e["closed"]),
            fingertips=None
            if tips is None
            else {n: _point(p, f"{at}.fingertips.{n}") for n, p in tips.items()},
            actuation=None
            if actuation is None
            else ActuationColumn(actuation["feature"], int(actuation.get("index", 0))),
            stroke_m=None if e.get("stroke_m") is None else float(e["stroke_m"]),
        )
    return out


def _odometry(raw: JsonObject | None, where: str) -> BaseOdometry | None:
    """A `base_odometry` block (dataset or station) as a `BaseOdometry`."""

    if raw is None:
        return None
    _checked(raw, _keys(BaseOdometry), where)
    feet = tuple((str(body), tuple(float(v) for v in point)) for body, point in raw.get("feet", ()))
    if any(len(point) != 3 for _, point in feet):
        raise ValueError(f"{where}: feet: [body, [x, y, z]] per foot")
    odometry = BaseOdometry(
        raw["kind"],
        _feature(raw["feature"]),
        tuple(raw["columns"]),
        raw.get("radius"),
        raw.get("half_track"),
        float(raw.get("offset", 0.0)),
        tuple(raw.get("signs", (1.0, 1.0, 1.0))),
        raw.get("speed_feature"),
        tuple(raw.get("speed_columns", ())),
        tuple(tuple(w) for w in raw.get("wheels", ())),
        _gain(raw.get("correction"), f"{where}.correction"),
        cast("tuple[tuple[str, tuple[float, float, float]], ...]", feet),
        tuple(int(c) for c in raw.get("load_columns", ())),
        tuple(float(v) for v in raw.get("load_signs", ())),
        tuple(int(c) for c in raw.get("gyro_columns", ())),
        wheel_tolerance=raw.get("wheel_tolerance"),
        flagged=raw.get("flagged", "fail"),
    )
    if odometry.flagged not in ("fail", "unknown"):
        raise ValueError(f"{where}: flagged: 'fail' or 'unknown'")
    if odometry.kind == "legged" and (
        len(odometry.columns) != 4
        or not odometry.feet
        or len(odometry.load_columns) != len(odometry.feet)
        or len(odometry.load_signs) not in (0, len(odometry.feet))
        or len(odometry.gyro_columns) not in (0, 3)
    ):
        raise ValueError(
            f"{where}: legged: 4 quaternion columns (x, y, z, w), feet, one load column per "
            "foot (load_signs: one per foot or none), 0 or 3 gyro columns"
        )
    return odometry


def _gain(raw: JsonObject | None, where: str) -> OdometryGain | None:
    if raw is None:
        return None
    _checked(raw, _keys(OdometryGain) | {"fitted"}, where)
    return OdometryGain(
        float(raw.get("scale", 1.0)),
        float(raw.get("heading_gain", 1.0)),
        float(raw.get("yaw_rate", 0.0)),
    )


def _robot_points(raw: Mapping[str, JsonObject], where: str) -> dict[str, RobotPoint]:
    for name, point in raw.items():
        _checked(point, _keys(RobotPoint), f"{where}: robot_points.{name}")
    return {
        name: RobotPoint(point["body"], tuple(point.get("offset", (0.0, 0.0, 0.0))))
        for name, point in raw.items()
    }


def _intrinsics_column(raw: JsonObject | None, where: str) -> IntrinsicsColumn | None:
    if raw is None:
        return None
    _checked(raw, _keys(IntrinsicsColumn), f"{where}.intrinsics")
    return IntrinsicsColumn(
        raw["column"],
        raw.get("layout", "fx_fy_cx_cy"),
        tuple(raw["size"]) if raw.get("size") else None,
        raw.get("resize", "stretch"),
    )


def _pose_correction(
    raw: Sequence[float] | None, where: str
) -> tuple[float, float, float, float, float, float, float] | None:
    if raw is None:
        return None
    values = tuple(float(v) for v in raw)
    if len(values) != 7 or not math.isclose(sum(v * v for v in values[3:]), 1.0, abs_tol=1e-3):
        raise ValueError(f"{where}.pose_correction: x, y, z, qw, qx, qy, qz (unit quaternion)")
    return cast("tuple[float, float, float, float, float, float, float]", values)


def _pose_column(raw: JsonObject | None, where: str) -> PoseColumn | None:
    if raw is None:
        return None
    _checked(raw, _keys(PoseColumn), f"{where}.pose")
    return PoseColumn(
        raw["column"],
        tuple(raw.get("path", ())),
        raw.get("axes", "opencv"),
        raw.get("layout", "record"),
        int(raw.get("start", 0)),
        raw.get("order", "matrix"),
        tuple(raw.get("offset", (0.0, 0.0, 0.0))),
    )


def _cameras(raw: Mapping[str, JsonObject], where: str) -> dict[str, CameraPrior]:
    for name, c in raw.items():
        _checked(c, CAMERA_KEYS, f"{where}: cameras.{name}")
        if set(c) & POSE_KEYS and not set(c) >= RANGE_KEYS:
            logger.warning(
                "%s: cameras.%s gives a pose without both ranges (%s): it is only a start, free",
                where,
                name,
                ", ".join(sorted(RANGE_KEYS)),
            )
    cameras = {
        name: CameraPrior(
            mount=c.get("mount"),
            link=c.get("link"),
            position=tuple(c["position"]) if c.get("position") else None,
            position_range=float(c.get("position_range", math.inf)),
            orientation=tuple(c["orientation"]) if c.get("orientation") else None,
            orientation_range_deg=float(c.get("orientation_range_deg", 180.0)),
            lens=c.get("lens", "pinhole"),
            focal=c.get("focal"),
            focal_range=c.get("focal_range"),
            aspect=float(c.get("aspect", 1.0)),
            principal=tuple(c["principal"]) if c.get("principal") else None,
            distortion=tuple(c["distortion"]) if c.get("distortion") is not None else None,
            distortion_range=c.get("distortion_range"),
            scope=c.get("scope", "dataset"),
            intrinsics=_intrinsics_column(c.get("intrinsics"), f"{where}: cameras.{name}"),
            pose=_pose_column(c.get("pose"), f"{where}: cameras.{name}"),
            pose_correction=_pose_correction(c.get("pose_correction"), f"{where}: cameras.{name}"),
            ignore=bool(c.get("ignore", False)),
            refine=bool(c.get("refine", False)),
            hold_record=bool(c.get("hold_record", False)),
            crop=cast("tuple[int, int, int, int]", tuple(int(v) for v in c["crop"]))
            if c.get("crop")
            else None,
            size=cast("tuple[int, int]", tuple(int(v) for v in c["size"]))
            if c.get("size")
            else None,
            resolution=cast("tuple[int, int]", tuple(int(v) for v in c["resolution"]))
            if c.get("resolution")
            else None,
            role=c.get("role"),
        )
        for name, c in raw.items()
    }
    for name, camera in cameras.items():
        _check_lens(camera, f"{where}: cameras.{name}")
        crop, size = camera.crop, camera.size
        if (crop is not None and (len(crop) != 4 or min(crop[2:]) <= 0 or min(crop[:2]) < 0)) or (
            size is not None and (len(size) != 2 or min(size) <= 0)
        ):
            raise ValueError(
                f"{where}: cameras.{name}: `crop` is [x, y, width, height] and `size` [width,"
                " height], positive pixels"
            )
    return cameras


# Coefficients of each lens model (OpenCV radial k1..k3, Kannala–Brandt k1..k4)
LENS_COEFFICIENTS = {"pinhole": 3, "fisheye": 4}


def _check_lens(camera: CameraPrior, where: str) -> None:
    """Reject lens settings the fit cannot use: unknown models, too many or non-finite
    coefficients, a negative or non-finite `distortion_range`, and a static camera whose
    distortion is refined while its focal is unknown (focal, distortion and distance trade
    off: nothing separates them)."""

    size = LENS_COEFFICIENTS.get(camera.lens)
    if size is None:
        raise ValueError(f"{where}: lens {camera.lens!r}; known: {sorted(LENS_COEFFICIENTS)}")
    given = camera.distortion or ()
    if len(given) > size or not all(math.isfinite(k) for k in given):
        raise ValueError(
            f"{where}: distortion {list(given)}: a {camera.lens} lens takes at most {size} finite"
            " coefficients"
        )
    spread = camera.distortion_range
    if spread is not None and not (math.isfinite(spread) and spread >= 0):
        raise ValueError(f"{where}: distortion_range {spread}: a finite std ≥ 0 (0 holds)")
    # As `rago.lens.lens_from_priors`: a fisheye without coefficients is refined by default
    unknown = camera.lens == "fisheye" and camera.distortion is None
    refined = spread > 0 if spread is not None else unknown
    known_focal = camera.focal is not None or camera.intrinsics is not None
    if camera.mount == "static" and refined and not known_focal:
        raise ValueError(
            f"{where}: a static camera with refined distortion needs a known `focal` (focal,"
            " distortion and distance trade off); give the focal or hold the distortion"
            " (`distortion_range: 0`)"
        )


def _bodies(raw: Mapping[str, JsonObject], where: str) -> dict[str, BodyPrior]:
    for name, b in raw.items():
        _checked(b, BODY_KEYS, f"{where}: bodies.{name}")
    return {
        name: BodyPrior(
            float(b["position_range"]),
            float(b["orientation_range_deg"]),
            b.get("scope", "dataset"),
            tuple(b["position"]) if b.get("position") else None,
            tuple(b["orientation"]) if b.get("orientation") else None,
            (float(b["agreement"][0]), float(b["agreement"][1])) if b.get("agreement") else None,
        )
        for name, b in raw.items()
    }


def _merged(
    base: Mapping[str, JsonObject], override: Mapping[str, JsonObject]
) -> dict[str, JsonObject]:
    """`base` entries with `override`'s fields set on top (entry by entry)."""

    out = {name: dict(values) for name, values in base.items()}
    for name, values in override.items():
        out.setdefault(name, {}).update(values)
    return out


@dataclass(frozen=True, slots=True)
class Pick:
    """Pixels of robot points clicked in one frame (the video's own frame index) of one camera
    in one episode: point name → (x, y), pixel centres at integer coordinates."""

    episode: int
    camera: str
    frame: int
    pixels: dict[str, tuple[float, float]]


def read_picks(path: Path) -> tuple[dict[str, RobotPoint], tuple[Pick, ...]]:
    """A picks file: points it names (as the priors' `robot_points`) and its picks.

    ```json
    {"points": {"tip": {"body": "panda_hand", "offset": [0, 0, 0.105]}},
     "picks": [{"episode": 0, "camera": "front", "frame": 40,
                "pixels": {"tip": [120.5, 88.0], "panda_link4": [101.0, 60.5]}}]}
    ```
    """

    raw = _checked(json.loads(path.read_text()), frozenset({"points", "picks"}), str(path))
    picks = tuple(
        Pick(
            int(p["episode"]),
            p["camera"],
            int(p["frame"]),
            {name: (float(xy[0]), float(xy[1])) for name, xy in p["pixels"].items()},
        )
        for p in (_checked(p, _keys(Pick), f"{path}: picks") for p in raw.get("picks", []))
    )
    return _robot_points(raw.get("points", {}), str(path)), picks


@dataclass(frozen=True, slots=True)
class EpisodeRecord:
    """Known per-episode values: the station (setup), each camera's intrinsics
    `(fx, fy, cx, cy)` at the video resolution and, for static cameras, a recorded pose
    `(x, y, z, qw, qx, qy, qz)` in the robot base frame (OpenCV axes; e.g. the dataset's own
    per-episode calibration), the start of the rig's refinement."""

    station: str | None
    intrinsics: dict[str, tuple[float, float, float, float]]
    poses: dict[str, tuple[float, ...]] = field(default_factory=dict)
    # Cameras with their own setup key (`station.<camera>` columns): camera → station
    camera_stations: dict[str, str] = field(default_factory=dict)
    # This episode's joint offsets (`offset.<joint>` columns, rad or m), added to the priors'
    # `kinematics.offsets` by every command (e.g. a per-episode arm zero fitted automatically)
    joint_offsets: dict[str, float] = field(default_factory=dict)
    # This episode's root corrections (`root.<body>` columns: x, y, z, qw, qx, qy, qz) of free
    # bodies of the priors (e.g. an arm base), applied after the body's fitted correction
    body_corrections: dict[str, tuple[float, ...]] = field(default_factory=dict)
    # This episode's video/joint time offset (`time_offset` column, frames at the dataset's
    # rate), added to the priors' `kinematics.time_offset` (e.g. a lag measured per session)
    time_offset: float = 0.0
    # Why the episode is written not valid (`offset_invalid` column, e.g. its per-episode arm
    # offsets were not applied: `r4r.arm_offsets`), None: no such reason
    invalid: str | None = None
    # Moving cameras whose mount turns within the episode (`turns` column, on the camera's row
    # with its pose): keyframes (frame at the dataset's rate, rotation vector in rad about the
    # link's origin), interpolated linearly: mount_t = R(t) · mount (`r4r.replay.turn_matrices`)
    turns: dict[str, tuple[tuple[float, ...], ...]] = field(default_factory=dict)
    # Why the episode is flagged without being invalid (`offset_flag` column, e.g. its run's arm
    # offsets were gated: `r4r.run_arm_offsets`), None: not flagged; exported `r4r/arm_flag`
    flag: str | None = None
    # Cameras whose `r4r produce` pixel check must pass for the episode to be valid
    # (`offset_check_px` column on the camera's row, px at 512 wide): camera → limit. The merge
    # writes the episode not valid when the check is over the limit or did not measure it
    # (`r4r.merge.check_limits_fail`; e.g. a refitted arm-offsets head camera, `r4r.arm_offsets`)
    check_limits: dict[str, float] = field(default_factory=dict)
    # Moving cameras whose rendered viewport lags/leads its link by an integer number of frames
    # (`pose_shift` column on the camera's row, frames at the dataset's rate; e.g. -1 when a
    # simulator renders a wrist camera one physics tick behind the robot articulation)
    pose_shifts: dict[str, int] = field(default_factory=dict)


def episode_table_path(root: Path) -> Path:
    """`priors/<family>/<dataset>.episodes.parquet`: per root even when the root's priors are its
    type's shared file (`family.json`), whose roots all number their episodes from 0."""

    return PRIORS / root.parent.parent.name / f"{root.name}.episodes.parquet"


@contextlib.contextmanager
def episode_table_lock(path: Path):  # noqa: ANN201
    """Exclusive lock for a read-modify-write of the episodes table at `path`: the setup stages
    of a job (one per camera, each under its own stage lock) run in parallel workers and all
    rewrite this one file (robointer-droid 2026-11-21: two cameras' writers corrupted it)."""

    import fcntl

    lock = path.parent / f".{path.name}.lock"
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open("w") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def load_episode_record(root: Path, episode: int) -> EpisodeRecord | None:
    """One episode's known values; None when the dataset has no table or no row for it.

    The table has one row per (episode, camera): `episode, camera`, then `fx, fy, cx, cy`,
    an optional `station`, optional per-camera setup keys `station.<camera>` (episode-level,
    like `station`), optional joint offsets `offset.<joint>` (episode-level, rad or m, added to
    `kinematics.offsets`), optional root corrections `root.<body>` (episode-level, 7 values
    x, y, z, qw, qx, qy, qz of a free body, after its fitted correction), an optional time
    offset `time_offset` (episode-level, frames, added to `kinematics.time_offset`), optional
    pose columns `x, y, z, qw, qx, qy, qz` and, with a moving camera's pose, optional `turns`
    (flat keyframes: frame, rotation vector, ...); null values mean unknown (a row may carry
    only a pose, or only intrinsics).
    """

    path = episode_table_path(root)
    if not path.exists():
        return None
    import numpy as np

    table, episodes = _episode_table(path, path.stat().st_mtime_ns)
    first, last = (int(i) for i in np.searchsorted(episodes, [episode, episode + 1]))
    if first == last:
        return None
    table = table.slice(first, last - first)
    rows = table.to_pylist()
    station = next((r["station"] for r in rows if r.get("station") is not None), None)
    pose = ("x", "y", "z", "qw", "qx", "qy", "qz")
    scales = _table_scales(root)  # intrinsics at the priors' `resolution`, to the video's
    return EpisodeRecord(
        None if station is None else str(station),
        {
            r["camera"]: scaled_intrinsics(
                (r["fx"], r["fy"], r["cx"], r["cy"]), scales.get(r["camera"], (1.0, 1.0))
            )
            for r in rows
            if r.get("fx") is not None
        },
        {
            r["camera"]: tuple(float(r[k]) for k in pose)
            for r in rows
            if all(r.get(k) is not None for k in pose)
        },
        camera_stations(rows),
        episode_joint_offsets(rows),
        episode_body_corrections(rows),
        next((float(r["time_offset"]) for r in rows if r.get("time_offset") is not None), 0.0),
        next((str(r["offset_invalid"]) for r in rows if r.get("offset_invalid")), None),
        {
            r["camera"]: tuple(
                tuple(float(v) for v in r["turns"][i : i + 4]) for i in range(0, len(r["turns"]), 4)
            )
            for r in rows
            if r.get("turns") and all(r.get(k) is not None for k in pose)
        },
        next((str(r["offset_flag"]) for r in rows if r.get("offset_flag")), None),
        {
            str(r["camera"]): float(r["offset_check_px"])
            for r in rows
            if r.get("camera") is not None and r.get("offset_check_px") is not None
        },
        {
            str(r["camera"]): int(r["pose_shift"])
            for r in rows
            if r.get("camera") is not None
            and r.get("pose_shift") is not None
            and int(r["pose_shift"]) != 0
        },
    )


def pose_shifted_cameras(root: Path) -> tuple[str, ...]:
    """Cameras with a non-zero `pose_shift` in some episode of the root's episodes table:
    their published `pose_shift` column exists in every episode."""

    path = episode_table_path(root)
    if not path.exists():
        return ()
    table, _ = _episode_table(path, path.stat().st_mtime_ns)
    if "pose_shift" not in table.column_names:
        return ()
    found = {
        c
        for c, s in zip(
            table["camera"].to_pylist(), table["pose_shift"].to_pylist(), strict=True
        )
        if s is not None and int(s) != 0
    }
    return tuple(sorted(found))


def turned_cameras(root: Path) -> tuple[str, ...]:
    """Cameras with keyframed turns (`turns`) in some episode of the root's episodes table:
    their published `link_turns` column exists in every episode."""

    path = episode_table_path(root)
    if not path.exists():
        return ()
    table, _ = _episode_table(path, path.stat().st_mtime_ns)
    if "turns" not in table.column_names:
        return ()
    found = {
        c for c, t in zip(table["camera"].to_pylist(), table["turns"].to_pylist(), strict=True) if t
    }
    return tuple(sorted(found))


def _table_scales(root: Path) -> dict[str, tuple[float, float]]:
    """`pixel_scales` of a root, read once per process (again if its priors file changes)."""

    path = priors_path(root)
    return _scales_of(root, path.stat().st_mtime_ns if path.exists() else 0)


@functools.lru_cache(maxsize=8)
def _scales_of(root: Path, modified: int) -> dict[str, tuple[float, float]]:
    del modified  # part of the cache key only
    return pixel_scales(root)


STATION_PREFIX = "station."
OFFSET_PREFIX = "offset."
ROOT_PREFIX = "root."


def episode_body_corrections(rows: list[JsonObject]) -> dict[str, tuple[float, ...]]:
    """Per-episode root corrections of one episode's table rows (`root.<body>` columns, 7 values
    x, y, z, qw, qx, qy, qz; the first non-null value of each): body → its correction."""

    out: dict[str, tuple[float, ...]] = {}
    for row in rows:
        for key, value in row.items():
            if key.startswith(ROOT_PREFIX) and value is not None:
                if len(value) != 7:
                    raise ValueError(f"{key}: 7 values x, y, z, qw, qx, qy, qz, got {value}")
                out.setdefault(key.removeprefix(ROOT_PREFIX), tuple(float(v) for v in value))
    return out


def _composed(
    a: tuple[tuple[float, ...], tuple[float, ...]], b: tuple[tuple[float, ...], tuple[float, ...]]
) -> tuple[tuple[float, float, float], tuple[float, float, float, float]]:
    """The pose `a · b` of two (position, wxyz) poses."""

    import numpy as np

    def rotate(q: np.ndarray, v: np.ndarray) -> np.ndarray:
        u, w = q[1:], q[0]
        return v + 2.0 * np.cross(u, np.cross(u, v) + w * v)

    (pa, qa), (pb, qb) = ((np.array(p, float), np.array(q, float)) for p, q in (a, b))
    qa, qb = qa / np.linalg.norm(qa), qb / np.linalg.norm(qb)
    w = qa[0] * qb[0] - qa[1:] @ qb[1:]
    xyz = qa[0] * qb[1:] + qb[0] * qa[1:] + np.cross(qa[1:], qb[1:])
    position = pa + rotate(qa, pb)
    return (
        (float(position[0]), float(position[1]), float(position[2])),
        (float(w), float(xyz[0]), float(xyz[1]), float(xyz[2])),
    )


def episode_joint_offsets(rows: list[JsonObject]) -> dict[str, float]:
    """Per-episode joint offsets of one episode's table rows (`offset.<joint>` columns, the
    first non-null value of each): joint → rad (hinge) or m (slide)."""

    out: dict[str, float] = {}
    for row in rows:
        for key, value in row.items():
            if key.startswith(OFFSET_PREFIX) and value is not None:
                out.setdefault(key.removeprefix(OFFSET_PREFIX), float(value))
    return out


def camera_stations(rows: list[JsonObject]) -> dict[str, str]:
    """Per-camera setup keys of one episode's table rows (`station.<camera>` columns, the
    first non-null value of each): camera → station."""

    out: dict[str, str] = {}
    for row in rows:
        for key, value in row.items():
            if key.startswith(STATION_PREFIX) and value is not None:
                out.setdefault(key.removeprefix(STATION_PREFIX), str(value))
    return out


@functools.lru_cache(maxsize=4)
def _episode_table(path: Path, modified: int) -> tuple[pa.Table, np.ndarray]:
    """A dataset's episodes table sorted by episode, with its `episode` column, read once per
    process (and again only if the file changes: `modified` is its mtime)."""

    import pyarrow as pa
    import pyarrow.parquet as pq

    del modified  # part of the cache key only
    # one open() of the file: other workers of a job replace it (tmp + rename) while this one
    # reads, and a path read can open it twice and mix two versions (robointer-droid
    # 2026-11-21: `Couldn't deserialize thrift` on /work/priors/.../episodes.parquet)
    table = pq.read_table(pa.BufferReader(path.read_bytes())).sort_by("episode")
    return table, table["episode"].to_numpy()


def write_camera(
    root: Path,
    camera: str,
    values: Mapping[str, object],
    station: str | None = None,
    group: str | None = None,
) -> Path:
    """Set fields of one camera's priors (e.g. a fitted mount), keeping everything else; under
    `stations.<station>` when a station is given, else under `groups.<group>` when a group is."""

    return _write(root, "cameras", camera, values, station, group)


def write_odometry_correction(root: Path, values: Mapping[str, object]) -> Path:
    """Set the priors' `base_odometry.correction` (a fitted `OdometryGain` and its provenance)."""

    path = priors_path(root)
    raw = json.loads(path.read_text())
    raw["base_odometry"]["correction"] = dict(values)
    path.write_text(json.dumps(raw, indent=2) + "\n")
    return path


def write_body(
    root: Path,
    body: str,
    values: Mapping[str, object],
    station: str | None = None,
    group: str | None = None,
) -> Path:
    """Set fields of one free body's priors (e.g. a fitted correction), keeping the rest; where
    as `write_camera`."""

    return _write(root, "bodies", body, values, station, group)


def _write(
    root: Path,
    kind: str,
    name: str,
    values: Mapping[str, object],
    station: str | None,
    group: str | None,
) -> Path:
    import fcntl
    import hashlib
    import os
    import tempfile

    path = priors_path(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Several processes (one per batch of setups) may write one dataset's priors: lock the
    # read-modify-write (node-local lock file) and replace the file atomically (readers never
    # see half a file)
    key = hashlib.sha1(str(path.resolve()).encode()).hexdigest()[:16]
    lock = Path(tempfile.gettempdir()) / f"r4r-priors-{key}.lock"
    with lock.open("w") as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        raw = json.loads(path.read_text()) if path.exists() else {}
        target = raw
        if station is not None:
            target = raw.setdefault("stations", {}).setdefault(station, {})
        elif group is not None:
            target = raw["groups"][group]
        if kind == "cameras" and name in (scales := pixel_scales(root, raw)):
            # Values found on a copy at another resolution, stored at the priors' (module doc)
            values = _scaled_camera(dict(values), scales[name], to_video=False)
        target.setdefault(kind, {}).setdefault(name, {}).update(values)
        partial = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        partial.write_text(json.dumps(raw, indent=2) + "\n")
        partial.replace(path)
    return path
