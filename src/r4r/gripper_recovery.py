"""A binary gripper command turned back into the joint angles the simulator's jaws took.

Some simulated datasets record the gripper only as the command that drove it, 1 open and 0
closed, while the video shows the jaws closing over a few frames and stopping on the object.
The priors' `gripper_recovery` names the command column and the gripper's response, and r4r
adds two features computed on load (`LeRobotTables`, like a side table's, so `state_feature`
lists them and the export publishes them under their own names):

- `r4r/gripper.state` [J]: each driven gripper joint's angle (rad) per frame, in the state's
  time (the delivered rows: with the priors' `state_shift`, as the arm joints);
- `r4r/gripper.action` [J]: the next frame's `r4r/gripper.state` (the last frame's held), the
  datasets' own action convention (InternData-A1: actions are the next state).

The delivered columns are not changed.

Response, per frame at the dataset's rate, in the state's rows: row t's angles are the response to
the command of row t + `lead` (default 0) and are drawn where the arm joints of row t are (the
priors' `state_shift`; franka-5c46641bda: −1, the command of row t − 1 moves the jaws of video
frame t, as the arm's):

- closing (`c` = closed): `q <- min(q + rate, stop)`: the sim's joint velocity limit until the
  jaw meets the object, or its limit;
- opening: `q <- rest + max(open_ratio · (q − rest), q − rest − rate)`: the drive's first-order
  return, at most at the velocity limit.

`stop` is per grasp (each run of closed frames): the first joint's angle measured in the wrist
view (`measure_stops`, kept in the priors' `stops` table, `episode_index` → one value per grasp,
NaN: unread), else the joint's limit. A joint with `stop_offset` stops at the first joint's stop
plus that offset (within its limit); one with `stop` false always closes to its limit.

InternData-A1 franka-5c46641bda (`priors/onboarding/franka__panda.md`): InternDataEngine
`franka_robotiq85` sets the position target 5 rad (closed) or 0 (open) on `finger_joint` and
`right_outer_knuckle_joint`; their USD drives (stiffness = damping = 0.01 per degree, max joint
velocity 114.6 deg/s) close at the velocity limit and open as a first-order lag.

    python -m r4r.gripper_recovery stops DATASET OUT.parquet --episodes 0 5 9 [--workers 4]
"""

from __future__ import annotations

import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Sequence

    from r4r.data.priors import JsonObject

STATE = "r4r/gripper.state"
ACTION = "r4r/gripper.action"
FEATURES = (STATE, ACTION)
KEYS = frozenset({"command", "joints", "rate", "open_ratio", "lead", "stops", "measure", "notes"})
JOINT_KEYS = frozenset({"name", "rest", "limit", "stop", "stop_offset"})


@dataclass(frozen=True, slots=True)
class RecoveredJoint:
    name: str
    rest: float  # angle (rad) the jaw holds while the command is open
    limit: float  # angle when it closes on nothing
    stop: bool = True  # stops on the object (else: always to the limit)
    stop_offset: float | None = None  # stops at the first joint's stop + this (rad)


@dataclass(frozen=True, slots=True)
class Measure:
    camera: str = "hand"
    dark: int = 70  # HSV value below which a pixel can be a black jaw
    saturation: int = 90  # ... and saturation below
    min_iou: float = 0.45  # a frame's best sweep IoU to be read
    min_peak: float = 0.1  # its IoU curve's peak − minimum
    frames: int = 5  # frames read per grasp, from 15 frames after the close to 2 before the open


@dataclass(frozen=True, slots=True)
class GripperRecovery:
    feature: str  # the command's feature
    index: int  # its column
    open: float  # its value for open (the other value is closed)
    joints: tuple[RecoveredJoint, ...]
    rate: float  # rad per frame
    open_ratio: float  # per frame
    lead: int  # row t responds to the command of row t + lead
    stops: Path | None  # the measured stops table
    measure: Measure

    @property
    def names(self) -> list[str]:
        return [j.name for j in self.joints]


def parse(raw: JsonObject | None, base: Path, where: str) -> GripperRecovery | None:
    """The priors' `gripper_recovery` (module doc); `stops` relative to `base` (`priors/`)."""

    if not raw:
        return None
    unknown = set(raw) - KEYS
    if unknown:
        raise ValueError(f"{where}: unknown gripper_recovery keys {sorted(unknown)}")
    command = raw["command"]
    joints = []
    for j in raw["joints"]:
        if set(j) - JOINT_KEYS:
            raise ValueError(
                f"{where}: unknown gripper_recovery joint keys {sorted(set(j) - JOINT_KEYS)}"
            )
        joints.append(
            RecoveredJoint(
                str(j["name"]),
                float(j["rest"]),
                float(j["limit"]),
                bool(j.get("stop", True)),
                None if j.get("stop_offset") is None else float(j["stop_offset"]),
            )
        )
    stops = raw.get("stops")
    return GripperRecovery(
        feature=str(command["feature"]),
        index=int(command["index"]),
        open=float(command.get("open", 1.0)),
        joints=tuple(joints),
        rate=float(raw["rate"]),
        open_ratio=float(raw["open_ratio"]),
        lead=int(raw.get("lead", 0)),
        stops=None if stops is None else base / stops,
        measure=Measure(**raw.get("measure", {})),
    )


def features(config: GripperRecovery) -> JsonObject:
    """`info.json`-style declarations of the two features."""

    info = {
        "source": "r4r: the gripper joints' angles recovered from the binary gripper command "
        "(r4r.gripper_recovery): the simulator's velocity-limited close, first-order open, and the "
        "stop on the object measured in the wrist view",
        "rate_rad_per_frame": config.rate,
        "open_ratio_per_frame": config.open_ratio,
        "command": {"feature": config.feature, "index": config.index, "open": config.open},
    }
    names = config.names
    return {
        STATE: {"dtype": "float32", "shape": [len(names)], "names": names,
                "info": info | {"unit": "rad"}},
        ACTION: {"dtype": "float32", "shape": [len(names)], "names": names,
                 "info": info | {"unit": "rad", "convention": "next frame's r4r/gripper.state"}},
    }  # fmt: skip


def grasps(closed: np.ndarray) -> list[tuple[int, int]]:
    """Runs of closed frames: (first, last + 1)."""

    edges = np.flatnonzero(np.diff(np.r_[0, closed.astype(np.int8), 0]))
    return [(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2], strict=True)]


def simulate(command: np.ndarray, stops: Sequence[float], config: GripperRecovery) -> np.ndarray:
    """`[T, J]` joint angles in the state's time from the command `[T]` and the first joint's
    measured stop per grasp (NaN or missing: its limit)."""

    count = len(command)
    closed = np.abs(command - config.open) > 0.5
    runs = grasps(closed)
    stop_of = np.full(count, np.nan)
    for g, (a, b) in enumerate(runs):
        stop_of[a:b] = stops[g] if g < len(stops) else np.nan
    first = config.joints[0]
    video = np.zeros((count, len(config.joints)))
    for j, joint in enumerate(config.joints):
        q = joint.rest
        for k in range(count):  # row k: the response to the command of row k
            if closed[k]:
                measured = stop_of[k]
                if not joint.stop or not math.isfinite(measured):
                    target = joint.limit
                elif joint.stop_offset is not None:
                    target = min(measured + joint.stop_offset, joint.limit)
                elif joint is first:
                    target = min(measured, joint.limit)
                else:
                    target = joint.limit
                target = max(target, joint.rest)
                q = min(q + config.rate, target) if q < target else max(q - config.rate, target)
            else:
                step = q - joint.rest
                q = (
                    joint.rest + max(config.open_ratio * step, step - config.rate)
                    if step > 0
                    else joint.rest
                )
            video[k, j] = q
    rows = np.clip(np.arange(count) + config.lead, 0, count - 1)
    return video[rows]


def columns(
    command: np.ndarray, stops: Sequence[float], config: GripperRecovery
) -> dict[str, np.ndarray]:
    """The two features of one episode, `[T, J]` float32."""

    state = simulate(command, stops, config)
    action = np.concatenate([state[1:], state[-1:]]) if len(state) else state
    return {STATE: state.astype(np.float32), ACTION: action.astype(np.float32)}


class StopTable:
    """The measured stops (`stops` parquet: `episode_index`, `stops` list<float>), read once."""

    def __init__(self, path: Path | None) -> None:
        self.path = path
        self._stops: dict[int, list[float]] | None = None

    def __call__(self, episode: int) -> list[float]:
        if self._stops is None:
            self._stops = {}
            if self.path is not None and self.path.exists():
                import pyarrow.parquet as pq

                table = pq.read_table(self.path, columns=["episode_index", "stops"]).to_pydict()
                for e, s in zip(table["episode_index"], table["stops"], strict=True):
                    self._stops[int(e)] = [math.nan if v is None else float(v) for v in s]
        return self._stops.get(int(episode), [])


# ---------------------------------------------------------------------------------------------
# Measurement: the first joint's angle in the wrist view, per grasp


def sweep_iou(
    drawn: np.ndarray, seen: np.ndarray, moving: np.ndarray
) -> tuple[float, float, float]:
    """Best sweep position (fractional index), its IoU and the curve's peak − minimum: IoU of
    each drawn mask `[K, H, W]` with `seen` inside `moving` (where the drawn jaw moves)."""

    d = drawn & moving[None]
    s = seen & moving
    iou = (d & s[None]).sum((1, 2)) / np.maximum((d | s[None]).sum((1, 2)), 1)
    k = int(np.argmax(iou))
    ref = float(k)
    if 0 < k < len(iou) - 1:
        a, b, c = iou[k - 1], iou[k], iou[k + 1]
        if (den := a - 2 * b + c) < 0:
            ref = k + 0.5 * float(a - c) / float(den)
    return ref, float(iou[k]), float(iou[k] - iou.min())


def dark_mask(image: np.ndarray, measure: Measure) -> np.ndarray:
    import cv2

    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    return (hsv[..., 2] < measure.dark) & (hsv[..., 1] < measure.saturation)


def _fill(mask: np.ndarray, geoms: list, camera_from_body: np.ndarray, k: np.ndarray) -> None:
    import cv2

    w = mask.shape[1]
    for body, vertices, faces in geoms:
        pose = camera_from_body[body]
        local = vertices @ pose[:3, :3].T + pose[:3, 3]
        ok = (local[:, 2] > 0.01)[faces].all(1)
        uv = (local @ k.T)[:, :2] / np.maximum(local[:, 2:3], 1e-6)
        polygons = np.round(uv[faces[ok]] * 4).astype(np.int64)
        polygons = polygons[(np.abs(polygons) < 8 * w * 4).all((1, 2))].astype(np.int32)
        for triangle in polygons:
            cv2.fillConvexPoly(mask, triangle, 1, cv2.LINE_8, shift=2)


def measure_episode(
    steps: object, number: int, config: GripperRecovery, sweep: int = 41
) -> JsonObject:
    """One episode's measured stops (module doc): per grasp, the median over `frames` frames of
    the first joint's angle whose drawn jaw best overlaps the dark pixels of the wrist view
    (other joints at their rest; the jaw's base excluded), NaN when fewer than 2 frames read."""

    import torch

    from r4r.data.lerobot import keyframes
    from r4r.rago.kinematics import apply_couplings, forward_kinematics
    from r4r.rago.robot import CameraMount, body_mounts, compile_model, load_robot
    from r4r.viz.overlay import surfaces

    routed = steps.route(number)  # type: ignore[attr-defined]
    rig = routed.rig
    camera = list(rig.names).index(config.measure.camera)
    path = Path(rig.loaded[0].robot)
    mounts = tuple(CameraMount.from_prior(c.name, c.prior, c.mount, c.moving) for c in rig.streams)
    bodies = body_mounts(rig.loaded[0].priors)
    robot = load_robot(path, cameras=mounts, bodies=bodies).to("cpu", torch.float64)
    model = compile_model(path, None, mounts, bodies, visual=True)
    names = robot.body_names
    first = config.joints[0].name
    moved = {b for n, b in zip(robot.joint_names, robot.joint_body, strict=True) if n == first}
    lineage = lambda b: {b, *lineage(robot.body_parent[b])} if b > 0 else set()  # noqa: E731
    jaw = {b for b in range(len(names)) if moved & lineage(b)}
    parent = robot.body_parent[next(iter(moved))]
    geoms = surfaces(model, None)
    jaw_geoms = [g for g in geoms if g[0] in jaw]
    base_geoms = [g for g in geoms if g[0] == parent]
    world = routed.world.detach().cpu().double().numpy()
    poses = routed.poses.detach().cpu().double().numpy()[camera]
    k = routed.intrinsics.detach().cpu().double().numpy()[camera]
    from r4r.data.lerobot import _root

    column = _root(rig.root).tables.rows(number, [config.feature])[config.feature]
    assert torch.is_tensor(column), config.feature
    command = column.numpy()[:, config.index]
    count = len(command)
    closed = np.abs(command - config.open) > 0.5
    runs = grasps(closed)
    # the jaw's sweep in its parent's frame (the camera and the parent are rigid in an episode)
    middle = count // 2
    angles = np.linspace(config.joints[0].rest, config.joints[0].limit, sweep)
    q = routed.qpos[middle : middle + 1].detach().cpu().double().repeat(sweep, 1)
    qi = robot.joint_qpos[robot.joint_names.index(first)]
    q[:, qi] = torch.from_numpy(angles)
    for j in config.joints[1:]:
        q[:, robot.joint_qpos[robot.joint_names.index(j.name)]] = j.rest
    swept = forward_kinematics(robot, apply_couplings(robot, q)).numpy()
    relative = np.linalg.inv(swept[:, parent])[:, None] @ swept
    frames: list[int] = []
    owner: list[int] = []
    for g, (a, b) in enumerate(runs):
        lo, hi = a + 15, b - 2  # frames well inside the grasp
        lo, hi = max(lo, 1), min(hi, count - 2)
        if hi < lo:
            continue
        picked = np.unique(np.linspace(lo, hi, config.measure.frames).round().astype(int))
        frames += picked.tolist()
        owner += [g] * len(picked)
    stops = [math.nan] * len(runs)
    read = [0] * len(runs)
    if frames:
        h, w = rig.streams[camera].size
        cam_parent = np.linalg.inv(poses[middle]) @ world[middle, parent]
        drawn = np.zeros((sweep, h, w), bool)
        for i in range(sweep):
            m = np.zeros((h, w), np.uint8)
            _fill(m, jaw_geoms, cam_parent @ relative[i], k)
            drawn[i] = m > 0
        base = np.zeros((h, w), np.uint8)
        _fill(base, base_geoms, cam_parent @ relative[0], k)
        moving = drawn.any(0) & ~drawn.all(0) & ~(base > 0)
        images = keyframes(rig.root, number, sorted(set(frames)), [config.measure.camera])[
            config.measure.camera
        ]
        by_frame = {
            t: images[i].permute(1, 2, 0).numpy() for i, t in enumerate(sorted(set(frames)))
        }
        values: dict[int, list[float]] = {}
        for t, g in zip(frames, owner, strict=True):
            ref, iou, peak = sweep_iou(drawn, dark_mask(by_frame[t], config.measure), moving)
            if iou >= config.measure.min_iou and peak >= config.measure.min_peak:
                values.setdefault(g, []).append(float(np.interp(ref, np.arange(sweep), angles)))
        for g, v in values.items():
            read[g] = len(v)
            if len(v) >= 2:
                stops[g] = float(np.median(v))
    return {"episode_index": number, "stops": stops, "frames_read": read}


def write_stops(rows: list[JsonObject], out: Path) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    rows = sorted(rows, key=lambda r: r["episode_index"])
    table = pa.table(
        {
            "episode_index": pa.array([r["episode_index"] for r in rows], pa.int64()),
            "stops": pa.array([[None if math.isnan(v) else v for v in r["stops"]] for r in rows],
                              pa.list_(pa.float32())),
            "frames_read": pa.array([r["frames_read"] for r in rows], pa.list_(pa.int32())),
        }
    )  # fmt: skip
    out.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, out)


def main(argv: list[str] | None = None) -> None:
    import argparse

    parser = argparse.ArgumentParser(prog="python -m r4r.gripper_recovery")
    sub = parser.add_subparsers(dest="stage", required=True)
    s = sub.add_parser("stops", help="measure each grasp's stop in the wrist view (CPU)")
    s.add_argument("dataset")
    s.add_argument("out", type=Path)
    s.add_argument("--episodes", type=int, nargs="+", required=True)
    args = parser.parse_args(argv)
    from r4r.cli import Reconstruct, dataset_root
    from r4r.data.priors import load_priors

    root = dataset_root(args.dataset)
    config = load_priors(root).gripper_recovery_config
    assert config is not None, f"{args.dataset}: no gripper_recovery in the priors"
    steps = Reconstruct(args.dataset, check="off", uncalibrated="nan")
    rows = []
    for number in args.episodes:
        row = measure_episode(steps, number, config)
        rows.append(row)
        print(json.dumps(row), flush=True)
    write_stops(rows, args.out)


if __name__ == "__main__":
    main(sys.argv[1:])
