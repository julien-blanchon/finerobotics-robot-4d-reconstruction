"""One egocentric episode in canonical form, and its conversion to the spec's columns.

Adapters (`r4r.ego.adapters.*`) turn a root's publisher columns into an `EgoEpisode`; `convert`
writes the per-frame features of docs/ego-spec.md: `observation.base.pose` (the head as floating
base), `observation.camera.<cam>.{pose,intrinsics,distortion}`, `publisher.observation.hand_unified.*`
and `observation.ee.{left,right}.*`, all in the gravity-aligned episode frame.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

from r4r.ego import lens as lenses
from r4r.ego.frames import apply, episode_from_world, to_pose7
from r4r.ego.hands import Hands, end_effectors, fit_mano, wrist_pose

if TYPE_CHECKING:
    from r4r.ego.mano import ManoModel

HAND_PREFIX = "publisher.observation.hand_unified"
BODY = "publisher.observation.body_unified.joints"
# The spec form of each publisher lens model
SPEC_MODEL: dict[lenses.Model, lenses.Model] = {
    "pinhole": "pinhole",
    "kb4": "kb4",
    "double_sphere": "kb4",
    "radtan": "pinhole",
}


@dataclass(frozen=True, slots=True, kw_only=True)
class Camera:
    """A delivered camera: its publisher lens in delivered pixels and its mount on the head."""

    key: str
    lens: lenses.Lens
    source: str  # recorded | upstream | spec | self | estimated
    # 4×4 (or [T, 4, 4] when the source tracks it per frame); None: not rigid on the head (a wrist camera)
    head_from_camera: np.ndarray | None
    # 4×4 in the source world for a camera fixed in the scene (an exo rig camera); then
    # `head_from_camera` is None and its pose is constant in the episode frame
    world_from_camera: np.ndarray | None = None
    # Extra facts for the video feature's `camera.calibration` (e.g. a self-calibration's spread)
    calibration_info: dict | None = None
    # Optional overrides for video feature `camera.role` / `camera.mount` (when delivered info is wrong)
    role: str | None = None
    mount: str | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class EgoEpisode:
    """Canonical episode: head poses in the source world, cameras, unified hands (main camera frame)."""

    dataset: str
    episode: int
    fps: float
    world_from_head: np.ndarray  # [T, 4, 4], OpenCV head = main camera; NaN where tracking is lost
    world_up: np.ndarray  # [3] gravity up in the source world
    gravity_aligned: bool
    metric: bool
    cameras: tuple[Camera, ...]  # cameras[0] is the main camera
    hands: Hands
    hand_source: str
    keypoints_2d: np.ndarray | None = (
        None  # [T, 2, 21, 2] publisher 2D joints, main camera, delivered pixels
    )
    notes: dict = field(default_factory=dict)
    # Publisher body joints [T, J, 3] in the source world (metres), `body_joints` their names
    body: np.ndarray | None = None
    body_joints: tuple[str, ...] = ()
    body_source: str = ""
    # Known quality limits of the publisher hands, kept in the hand feature info (`qa`)
    hand_qa: dict | None = None
    # Orientation-only head (docs/ego-spec.md): `world_from_head` holds the attitude (rotation
    # finite where known) and NaN positions; the dict says how (`source`, `yaw`, `lag_s`, ...).
    # The published poses then carry `x y z` NaN and a finite quaternion.
    orientation: dict | None = None

    @property
    def length(self) -> int:
        return len(self.world_from_head)


def convert(episode: EgoEpisode, mano: ManoModel | None) -> tuple[dict[str, np.ndarray], dict]:
    """Per-frame spec columns (float32 arrays [T, ...]) and the episode's metadata (`mano` None:
    the MANO columns NaN, not fitted; `hands.fit_mano`)."""
    t = episode.length
    head_ok = np.isfinite(episode.world_from_head).all((-1, -2))
    rotation_ok = np.isfinite(episode.world_from_head[:, :3, :3]).all((-1, -2))
    world_from_head = episode.world_from_head
    if episode.orientation is not None:  # attitude only: posed at the origin, positions NaN after
        assert not head_ok.any(), "an orientation-only head has no position"
        world_from_head = world_from_head.copy()
        world_from_head[rotation_ok, :3, 3] = 0.0
        head_ok = rotation_ok
    notes = {
        k: v for k, v in episode.notes.items() if not k.startswith("_")
    }  # "_": arrays for checks
    meta: dict = {"dataset": episode.dataset, "episode": episode.episode, "notes": notes}
    columns: dict[str, np.ndarray] = {}

    if head_ok.any():
        world_to_episode = episode_from_world(world_from_head, head_ok, episode.world_up)
        episode_from_head = world_to_episode @ world_from_head
    else:
        world_to_episode = np.full((4, 4), np.nan)
        episode_from_head = np.full((t, 4, 4), np.nan)
    no_position = episode.orientation is not None  # poses below: x y z NaN, the quaternion kept
    if no_position:
        episode_from_head = np.where(rotation_ok[:, None, None], episode_from_head, np.nan)
    columns["observation.base.pose"] = _pose7(episode_from_head, no_position)
    if episode.body is not None:
        # Episode frame (the body is not bound to a camera); NaN with the head pose's world
        columns[BODY] = apply(world_to_episode, episode.body)
        meta["body"] = {
            "joints": list(episode.body_joints),
            "frame": "episode",
            "source": episode.body_source,
            "valid_fraction": float(np.isfinite(columns[BODY]).all((-1, -2)).mean()),
        }
    meta["episode_from_world"] = world_to_episode.tolist()
    meta["base"] = {
        "link": "head",
        "available": bool(head_ok.any()),
        "gravity_aligned": episode.gravity_aligned,
        "metric": episode.metric,
        "tracked_fraction": float(head_ok.mean()) if episode.orientation is None else 0.0,
        **({"position": False, "orientation": episode.orientation,
            "orientation_fraction": float(rotation_ok.mean())}
           if episode.orientation is not None else {}),
    }

    meta["cameras"] = {}
    for camera in episode.cameras:
        spec_lens, residual = lenses.fit_cached(camera.lens, SPEC_MODEL[camera.lens.model])
        intrinsics, distortion = spec_lens.spec()
        columns[f"observation.camera.{camera.key}.intrinsics"] = np.tile(intrinsics, (t, 1))
        columns[f"observation.camera.{camera.key}.distortion"] = np.tile(distortion, (t, 1))
        if camera.world_from_camera is not None:
            pose = np.tile(to_pose7(world_to_episode @ camera.world_from_camera), (t, 1))
        elif camera.head_from_camera is None:
            pose = np.full((t, 7), np.nan)
        else:
            pose = _pose7(episode_from_head @ camera.head_from_camera, no_position)
        columns[f"observation.camera.{camera.key}.pose"] = pose
        meta["cameras"][camera.key] = {
            "lens": "fisheye" if spec_lens.model == "kb4" else "pinhole",
            "calibration": {
                "model": camera.lens.model,
                "params": camera.lens.vector.tolist(),
                "width": camera.lens.width,
                "height": camera.lens.height,
                "source": camera.source,
                "fit_residual_px": residual,
                **(camera.calibration_info or {}),
            },
            "link": "head"
            if camera.head_from_camera is not None
            else ("world" if camera.world_from_camera is not None else None),
            **({"role": camera.role} if camera.role is not None else {}),
            **({"mount": camera.mount} if camera.mount is not None else {}),
            "link_from_camera": None
            if camera.head_from_camera is None
            else (
                camera.head_from_camera.tolist()
                if camera.head_from_camera.ndim == 2
                else "per frame"
            ),
            "fov_deg": spec_lens.fov_deg(),
        }

    hands = episode.hands
    fitted, fit_error = fit_mano(mano, hands)
    wrist = wrist_pose(hands, fitted)
    columns |= {
        f"{HAND_PREFIX}.joints": hands.joints,
        f"{HAND_PREFIX}.valid": hands.valid,
        f"{HAND_PREFIX}.joint_valid": hands.joint_valid,
        f"{HAND_PREFIX}.confidence": hands.confidence,
        f"{HAND_PREFIX}.wrist_pose": wrist,
        f"{HAND_PREFIX}.mano.global_orient": fitted["global_orient"],
        f"{HAND_PREFIX}.mano.hand_pose": fitted["hand_pose"],
        f"{HAND_PREFIX}.mano.betas": fitted["betas"],
        f"{HAND_PREFIX}.mano.transl": fitted["transl"],
        f"{HAND_PREFIX}.mano.valid": fitted["valid"],
    }
    main = episode.cameras[0]
    assert main.head_from_camera is not None, "the main camera is on the head"
    ee_from_camera = episode_from_head @ main.head_from_camera
    if no_position:  # a hand's position in the episode frame needs the head's
        ee_from_camera[:, :3, 3] = np.nan
    for name, value in end_effectors(hands, wrist, ee_from_camera).items():
        columns[f"observation.ee.{name}"] = value
    meta["hands"] = {
        "camera": f"observation.images.{main.key}",
        "source": episode.hand_source,
        "valid_fraction": hands.valid.mean(0).tolist(),
        "mano_fit_mm": _stats(fit_error[np.isfinite(fit_error)]),
        **({"qa": episode.hand_qa} if episode.hand_qa else {}),
    }
    columns = {k: v.astype(np.bool_ if v.dtype == bool else np.float32) for k, v in columns.items()}
    return columns, meta


def _pose7(matrix: np.ndarray, no_position: bool = False) -> np.ndarray:
    """`to_pose7`; `no_position` (orientation-only head): x y z NaN, the quaternion kept."""
    out = to_pose7(matrix)
    if no_position:
        out[..., :3] = np.nan
    return out


def _stats(values: np.ndarray) -> dict[str, float]:
    """Median, p95 and max of a sample (NaN when empty)."""
    if len(values) == 0:
        return {"median": float("nan"), "p95": float("nan"), "max": float("nan"), "n": 0}
    return {
        "median": float(np.median(values)),
        "p95": float(np.percentile(values, 95)),
        "max": float(np.max(values)),
        "n": len(values),
    }
