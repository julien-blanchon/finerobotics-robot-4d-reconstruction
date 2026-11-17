"""Frozen arm state: an episode whose recorded joints of an arm never move while its video does.

Some datasets record a stale state for whole episodes (RoboMIND ur5e-real: the arm moves in the
video, the state stays at one pose). Drawn from that state, the arm stands still; counted as
calibrated hours, the episode is wrong. The check needs no reconstruction and no calibration:

- *Per arm*, the description joints between the robot's root and each end effector
  (`r4r.effectors`), without the joints every arm shares (a torso or a lift) when there are
  several arms. Its motion is the largest spread over the episode of any of its joints,
  `max_j (q99_j − q1_j)` (radians or metres), from the state through the joint map.
- *Video change*: the mean absolute difference of blurred grey frames (160 px wide, 0-255) between
  consecutive frames of a few sampled timesteps, on one camera (a static one when there is one).
  The video changes when at least half of the pairs differ by more than `video_change`.

An episode is **frozen** when an arm's spread is under `arm_spread` while the video changes. An
episode whose arms and video are both still is idle, not frozen. Nothing is read for the arms
that the state does not map (`unmapped`). Without a detected end effector, every mapped joint
counts as one arm (`state`).
"""

from __future__ import annotations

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
    # Timesteps sampled for the video
    frames: int = 12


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
    spreads: dict[str, float], changes: np.ndarray, config: FrozenConfig = FrozenConfig()
) -> dict[str, object]:
    """The episode's flags from its arms' spreads and its video changes."""

    moving_video = bool(
        len(changes) > 0 and np.mean(changes > config.video_change) >= config.changing_share
    )
    still = sorted(a for a, s in spreads.items() if np.isfinite(s) and s < config.arm_spread)
    return {
        "video_change": float(np.median(changes)) if len(changes) else float("nan"),
        "video_moves": moving_video,
        "still_arms": still,
        "frozen": moving_video and bool(still),
        "idle": not moving_video and len(still) == len(spreads) and bool(spreads),
    }


def check_episode(root: Path, episode: int, config: FrozenConfig = FrozenConfig()) -> dict:
    """The frozen-state check of one delivered episode (CPU: the state and `config.frames`
    decoded frames of one camera)."""

    import torch

    from r4r.data.lerobot import load_episode
    from r4r.effectors import effectors
    from r4r.rago.robot import load_robot, qpos_from_state

    loaded = load_episode(root, episode, decode=())
    robot = load_robot(loaded.robot).to("cpu", torch.float64)
    qpos = qpos_from_state(robot, loaded.state.to(torch.float64), loaded.joints).numpy()
    bodies = {e.arm: e.body for e in effectors(robot, loaded.priors)}
    mapped = {robot.joint_names.index(j.name) for j in loaded.joints}
    chains = arm_joints(robot, bodies) if bodies else {"state": sorted(mapped)}
    arms = {
        arm: [robot.joint_qpos[j] for j in joints if j in mapped] for arm, joints in chains.items()
    }
    spreads = {arm: arm_spread(qpos, cols) for arm, cols in arms.items() if cols}
    cameras = sorted(loaded.cameras, key=lambda c: c.moving)  # a static camera first
    changes = np.zeros(0)
    if cameras:
        steps = len(loaded.state)
        stride = max(1, steps // config.frames)
        sampled = load_episode(root, episode, stride=stride, decode=(cameras[0].name,))
        frames = next(c for c in sampled.cameras if c.name == cameras[0].name).frames
        changes = video_changes(frames.permute(0, 2, 3, 1).numpy())
    return {
        "episode": episode,
        "frames": len(loaded.state),
        "camera": cameras[0].name if cameras else None,
        "spreads": spreads,
        "unmapped": sorted(set(bodies) - set(spreads)),
        **verdict(spreads, changes, config),
    }
