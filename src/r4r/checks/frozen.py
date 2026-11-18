"""Frozen arm state: an episode whose recorded joints of an arm never move while its video does.

Some datasets record a stale state for whole episodes (RoboMIND ur5e-real: the arm moves in the
video, the state stays at one pose). Drawn from that state, the arm stands still; counted as
calibrated hours, the episode is wrong. The check needs no reconstruction and no calibration:

- *Per arm*, the description joints between the robot's root and each end effector
  (`r4r.effectors`), without the joints every arm shares (a torso or a lift) when there are
  several arms. Its motion is the largest spread over the episode of any of its joints,
  `max_j (q99_j − q1_j)` (radians or metres), from the state through the joint map.
- *Video change*: the mean absolute difference of blurred grey frames (160 px wide, 0-255)
  between successive timesteps of `frames` spread evenly over the episode (decoded from key
  frames), on one camera (a static one when there is one). The video changes when at least
  half of the pairs differ by more than `video_change`.
- *Other motion*: the spread of the mapped joints outside the arms and the end effectors' own
  fingers (head, torso, lift) and the recorded base motion; either explains a changing video
  (a robot driving with its arms parked).

An episode is **frozen** when every arm's spread is under `arm_spread` while the video changes
and nothing else recorded moves. An arm state that is exactly constant (spread 0, a stale record)
needs only `stale_pairs` changing pairs: a short motion in a corner of the view changes few.
One still arm of a bimanual robot is ordinary (one-arm tasks): it is listed (`still_arms`), not
flagged. An episode whose arms and video are both still is idle.

**Stale arm** (`stale_arm`, per dataset: `frozen_stale_arm` in `priors/production.json`): one arm's
state exactly constant over the episode (spread 0: a resting arm still reads encoder noise) while
the camera riding on that arm sees its view change in at least `changing_share` of the pairs: the
arm moves and its record does not (RoboMIND2 agilex-5b28: 860 Piper episodes, 19.6 h, one arm's
feed frozen at a fixed pose while its wrist view moves). The arm is drawn at a pose it never had,
so the episode is flagged like a frozen one (`stale_arms`). Off by default: a dataset that pads an
unused arm with constants and still films from it would lose every episode. Without a detected end
effector, every mapped joint counts as one arm (`state`).
"""

from __future__ import annotations

import functools
import itertools
from dataclasses import dataclass
from typing import TYPE_CHECKING

import cv2
import numpy as np

if TYPE_CHECKING:
    from pathlib import Path

    from r4r.rago.robot import Robot

WIDTH = 160


@dataclass(frozen=True, slots=True)
class FrozenConfig:
    # Largest joint spread (q99 − q1, radians or metres) of an arm that counts as not moving
    arm_spread: float = 0.005
    # Mean absolute grey-level difference between consecutive sampled frames that counts as a
    # change, and the share of pairs that must change
    video_change: float = 2.0
    changing_share: float = 0.5
    # Arms whose state is exactly constant (spread 0: a stale record; a real arm at rest still
    # reads encoder noise) need only this many changing pairs: a short reach in a corner of the
    # view changes few of them (RoboMIND ur5e-real 4947, 11301, 19604: 3-4 of 11)
    stale_pairs: int = 2
    # Timesteps sampled for the video
    frames: int = 12
    # Recorded base travel (metres, any axis) that counts as the base moving
    base_travel: float = 0.05
    # Flag an arm whose state is exactly constant while the camera on that arm sees motion
    stale_arm: bool = False


def arm_joints(robot: Robot, bodies: dict[str, int]) -> dict[str, list[int]]:
    """Per arm (name -> end-effector body): the indices of `robot.joint_names` on the chain from
    the root to that body (its own finger joints below excluded), without the joints all arms
    share when there are several."""

    def ancestors(body: int) -> set[int]:
        out = set()
        while body > 0:
            out.add(body)
            body = robot.body_parent[body]
        return out

    chains = {
        arm: {j for j, b in enumerate(robot.joint_body) if b in ancestors(body)}
        for arm, body in bodies.items()
    }
    shared = set.intersection(*chains.values()) if len(chains) > 1 else set()
    return {arm: sorted(joints - shared) for arm, joints in chains.items()}


def arm_cameras(robot: Robot, chains: dict[str, list[int]], cameras: list) -> dict[str, str]:
    """Per arm, a moving camera whose link hangs below one of that arm's own joints (a wrist
    camera); arms with none are left out."""

    out: dict[str, str] = {}
    for camera in cameras:
        link = getattr(camera.prior, "link", None) if camera.moving else None
        if not link or link not in robot.body_names:
            continue
        body, above = robot.body(link), set()
        while body > 0:
            above.add(body)
            body = robot.body_parent[body]
        for arm, joints in chains.items():
            if arm not in out and any(robot.joint_body[j] in above for j in joints):
                out[arm] = camera.name
    return out


def arm_spread(qpos: np.ndarray, columns: list[int]) -> float:
    """The largest q99 − q1 of `qpos [T, nq]` over `columns` (NaN rows ignored)."""

    if not columns or len(qpos) == 0:
        return float("nan")
    values = qpos[:, columns]
    values = values[np.isfinite(values).all(axis=1)]
    if len(values) == 0:
        return float("nan")
    spread = np.percentile(values, 99, axis=0) - np.percentile(values, 1, axis=0)
    return float(spread.max())


def grey(image: np.ndarray) -> np.ndarray:
    """A HWC uint8 RGB frame as a blurred grey image `WIDTH` wide (float32)."""

    height = max(1, round(image.shape[0] * WIDTH / image.shape[1]))
    small = cv2.resize(image, (WIDTH, height), interpolation=cv2.INTER_AREA)
    return cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_RGB2GRAY), (5, 5), 0).astype(np.float32)


def video_changes(frames: np.ndarray) -> np.ndarray:
    """Mean absolute grey difference between consecutive frames of `frames [N, H, W, 3]`."""

    greys = [grey(f) for f in frames]
    return np.array([float(np.abs(a - b).mean()) for a, b in itertools.pairwise(greys)])


def verdict(
    spreads: dict[str, float],
    changes: np.ndarray,
    config: FrozenConfig = FrozenConfig(),
    other_moves: bool = False,
    arm_changes: dict[str, np.ndarray] | None = None,
) -> dict[str, object]:
    """The episode's flags from its arms' spreads, its video changes and whether anything else
    recorded (other joints, the base) moves; `arm_changes`: per arm, the video changes of a
    camera riding on it (the stale-arm rule, module doc)."""

    changing = changes > config.video_change
    moving_video = bool(len(changes) > 0 and np.mean(changing) >= config.changing_share)
    still = sorted(a for a, s in spreads.items() if np.isfinite(s) and s < config.arm_spread)
    stale = bool(spreads) and all(s == 0.0 for s in spreads.values())
    moving_video |= stale and int(np.count_nonzero(changing)) >= config.stale_pairs
    stale_arms = sorted(
        arm
        for arm, c in (arm_changes or {}).items()
        if config.stale_arm
        and spreads.get(arm) == 0.0
        and len(c) > 0
        and np.mean(c > config.video_change) >= config.changing_share
    )
    frozen = moving_video and bool(spreads) and len(still) == len(spreads) and not other_moves
    return {
        "video_change": float(np.median(changes)) if len(changes) else float("nan"),
        "video_moves": moving_video,
        "still_arms": still,
        "stale_arms": stale_arms,
        "other_moves": other_moves,
        "frozen": frozen or bool(stale_arms),
        "idle": not moving_video and len(still) == len(spreads) and bool(spreads),
    }


@functools.cache
def _robot(path: Path) -> Robot:
    """A compiled description, once per process (episodes of a root share it)."""

    from r4r.rago.robot import load_robot

    return load_robot(path)


def check_episode(root: Path, episode: int, config: FrozenConfig = FrozenConfig()) -> dict:
    """The frozen-state check of one delivered episode (CPU: the state and `config.frames`
    decoded frames of one camera)."""

    import torch

    from r4r.data.episode import spread_steps, usable_steps
    from r4r.data.lerobot import keyframes, load_episode
    from r4r.effectors import effectors
    from r4r.rago.robot import qpos_from_state

    loaded = load_episode(root, episode, decode=())
    robot = _robot(loaded.robot).to("cpu", torch.float64)
    steps = len(loaded.state)
    usable = usable_steps(steps)
    # The first and the last frame are left out: some deliveries record them wrong
    qpos = qpos_from_state(robot, loaded.state.to(torch.float64), loaded.joints).numpy()
    qpos = qpos[usable.start : usable.stop]
    found = effectors(robot, loaded.priors)
    bodies = {e.arm: e.body for e in found}
    # the end effectors' own joints (fingers): neither an arm's motion nor other motion
    hands = {robot.joint_names.index(n) for e in found for n in e.joints if n in robot.joint_names}
    mapped = {robot.joint_names.index(j.name) for j in loaded.joints}
    chains = arm_joints(robot, bodies) if bodies else {"state": sorted(mapped)}
    arms = {
        arm: [robot.joint_qpos[j] for j in joints if j in mapped] for arm, joints in chains.items()
    }
    spreads = {arm: arm_spread(qpos, cols) for arm, cols in arms.items() if cols}
    in_arms = {c for cols in arms.values() for c in cols}
    rest = [robot.joint_qpos[j] for j in mapped - hands if robot.joint_qpos[j] not in in_arms]
    other = arm_spread(qpos, rest)
    other_moves = bool(np.isfinite(other) and other >= config.arm_spread)
    if loaded.base_motion is not None:
        motion = loaded.base_motion.numpy()[usable.start : usable.stop]
        other_moves |= bool(np.ptp(motion[:, :3, 3], axis=0).max() >= config.base_travel)
    cameras = sorted(loaded.cameras, key=lambda c: c.moving)  # a static camera first
    changes = np.zeros(0)
    arm_changes: dict[str, np.ndarray] = {}
    if cameras and len(usable) > 1:
        moments = spread_steps(steps, config.frames)
        frames = keyframes(root, episode, moments, [cameras[0].name])[cameras[0].name]
        changes = video_changes(frames.permute(0, 2, 3, 1).numpy())
        if config.stale_arm:
            for arm, camera in arm_cameras(robot, chains, loaded.cameras).items():
                if spreads.get(arm) == 0.0:
                    seen = keyframes(root, episode, moments, [camera])[camera]
                    arm_changes[arm] = video_changes(seen.permute(0, 2, 3, 1).numpy())
    return {
        "episode": episode,
        "frames": steps,
        "camera": cameras[0].name if cameras else None,
        "spreads": spreads,
        "unmapped": sorted(set(bodies) - set(spreads)),
        **verdict(spreads, changes, config, other_moves, arm_changes),
    }


def check_row(
    root: Path, episode: int, dataset: str, config: FrozenConfig = FrozenConfig()
) -> dict:
    """The `frozen` row of an episode in the shared result table (`r4r.checks.eval.COLUMNS`):
    `score` 1 when frozen, else 0; `detail` the class (`frozen`, `idle`, `moving`), or the error
    that stopped the check (score NaN)."""

    import time

    began = time.process_time()
    base = {"dataset": dataset, "episode": episode, "camera": "", "role": "", "method": "frozen"}
    try:
        found = check_episode(root, episode, config)
    except Exception as error:  # one unreadable episode must not stop the others
        detail = f"error: {type(error).__name__}: {error}"[:300]
        return base | {"score": float("nan"), "detail": detail}
    kind = "frozen" if found["frozen"] else "idle" if found["idle"] else "moving"
    if found.get("stale_arms"):
        kind = "stale arm: " + ", ".join(found["stale_arms"])
    return base | {
        "camera": found["camera"] or "",
        "score": float(found["frozen"]),
        "confidence": found["video_change"],
        "detail": kind,
        "seconds": time.process_time() - began,
    }
