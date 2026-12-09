"""OpenAoE-2000h (inclusionAI): head-worn phone, per-episode K, metric SLAM pose, HaWoR-style MANO hands.

Publisher conventions (reports/g2.md, checked here against the upstream clips):

- Intrinsics: `source/intrinsics_{fx,fy,cx,cy}` of the undistorted upstream video (distortion 0),
  in source pixels; the source raster is not stored: 1920×1080 when `cx ≈ 960`, 1280×720 when
  `cx ≈ 640` (16:9 like the delivered 512×288).
- Pose: `publisher.observation.camera_pose` `[x y z qx qy qz qw]` camera→world, OpenCV axes,
  metric visual SLAM in its own world (the first pose is near, not at, the identity); no up axis
  is delivered: not gravity-aligned, the episode frame is the first valid camera turned to
  REP-103 axes (up = its −y).
- Hands: MANO parameters only, index 0 = left: `hand_mano_global_orient` / `_transl` (world;
  the `_cam` copies disagree by up to ~20 cm on some clips and are only a fallback), `hand_mano_pose` [45] (full pose, `flat_hand_mean=True`), `hand_mano_betas`,
  `hand_valid`. Joints come from a MANO forward pass; the left hand is the right model mirrored
  in x with its axis-angles × (1, −1, −1) (ViDiHand2's convention, no MANO_LEFT file needed).
- Time: 26 fps is real time. `raw_*` clips are 26 fps upstream; the 59 `aoe_*` clips (30 fps
  upstream) were resampled to 26 with each row the upstream frame nearest in time
  (row k = upstream round(k·30/26), checked on camera poses to 1e-8 m). The card's 30 fps is the
  camera request.
"""

from __future__ import annotations

import functools
from pathlib import Path

import numpy as np

from r4r.ego.episode import Camera, EgoEpisode
from r4r.ego.frames import apply, from_pose7, invert
from r4r.ego.hands import hand_valid, to_openpose, unify
from r4r.ego.lens import Lens, PixelMap
from r4r.ego.mano import ManoModel
from r4r.ego.source import Root, episode_meta, episode_rows, info

KEY = "head"
MANO_PATH = Path("/tmp/blanchon1/ego/models/MANO_RIGHT.pkl")
# MANO_LEFT axis-angles as the mirrored right model's (x negated: M R M with M = diag(-1, 1, 1))
MIRROR_AXIS_ANGLE = np.array((1.0, -1.0, -1.0))
P = "publisher.observation"
COLUMNS = (
    f"{P}.camera_pose",
    f"{P}.camera_pose_valid",
    f"{P}.hand_mano_betas",
    f"{P}.hand_mano_global_orient",
    f"{P}.hand_mano_global_orient_cam",
    f"{P}.hand_mano_pose",
    f"{P}.hand_mano_transl",
    f"{P}.hand_mano_transl_cam",
    f"{P}.hand_valid",
)
SOURCE_SIZES = ((1920, 1080), (1280, 720))
# Corrupt-K guards (2026-12-09 audit, 204 of 20,411 eps):
# - 117 placeholder-K eps have exact square source fx = fy = 1921.0 (1920+1, ~1.5x too large);
# - 87 HONOR DNN-AN00/MEY-AN00 eps have quarter-focal K (delivered fx ≈ 86.1, hfov ≈ 142.8°;
#   widest legitimate wide-angle lens in OpenAoE is 111.2°). Both distort 3D hands & SLAM.
PLACEHOLDER_F = 1921.0
MAX_HFOV_DEG = 130.0


@functools.cache
def mano_model(path: Path = MANO_PATH) -> ManoModel:
    return ManoModel(path)


def validate_intrinsics(fx: float, fy: float, lens: Lens) -> None:
    """Refuse OpenAoE's two corrupt-K cohorts (placeholder 1921 and quarter-focal HONOR > 130°)."""
    if abs(fx - PLACEHOLDER_F) < 0.5 and abs(fy - PLACEHOLDER_F) < 0.5:
        raise ValueError(
            f"corrupt placeholder intrinsics (source fx={fx:.2f}, fy={fy:.2f}; expected real device K)"
        )
    hfov = lens.fov_deg()["h"]
    if not np.isfinite(hfov) or hfov > MAX_HFOV_DEG:
        raise ValueError(
            f"corrupt quarter-focal intrinsics (delivered fx={lens.fx:.2f}, fy={lens.fy:.2f}, "
            f"hfov={hfov:.1f} deg > {MAX_HFOV_DEG:.0f} deg)"
        )


def nested(values: object, shape: tuple[int, ...]) -> np.ndarray:
    """A column of nested lists (fixed-size arrays of arrays) as float64 [T, *shape]."""
    return np.stack(
        [
            np.stack([np.asarray(x, np.float64) for x in np.asarray(v, object).ravel()])
            for v in values
        ]
    ).reshape(-1, *shape)


def source_size(cx: float, cy: float) -> tuple[int, int]:
    """The 16:9 source raster whose centre is nearest the principal point."""
    return min(SOURCE_SIZES, key=lambda s: abs(s[0] / 2 - cx) + abs(s[1] / 2 - cy))


def mano_joints(
    model: ManoModel,
    global_orient: np.ndarray,
    hand_pose: np.ndarray,
    betas: np.ndarray,
    transl: np.ndarray,
    valid: np.ndarray,
) -> np.ndarray:
    """21 joints [T, 2, 21, 3] (MANO order, NaN where not valid) of smplx MANO parameters.

    `hand_pose` is the full pose (flat_hand_mean); index 0 is a MANO_LEFT hand, given to the
    mirrored right model with its axis-angles × (1, −1, −1).
    """
    sign = np.stack([MIRROR_AXIS_ANGLE, np.ones(3)])  # [2, 3] per side
    parameters = {
        "global_orient": global_orient * sign[None],
        "hand_pose": (hand_pose.reshape(-1, 2, 15, 3) * sign[None, :, None]).reshape(-1, 2, 45),
        "betas": betas,
        "transl": transl,
        "valid": valid,
    }
    parameters = {
        k: np.asarray(v, np.float32 if k != "valid" else bool) for k, v in parameters.items()
    }
    return model.mano2joint(parameters).astype(np.float64)


def load(root: Root, episode: int) -> EgoEpisode:
    """The canonical episode of the OpenAoE-2000h root."""
    meta = episode_meta(root, episode)
    rows = episode_rows(root, episode, COLUMNS)
    features = info(root)["features"]
    height, width = features[f"observation.images.{KEY}"]["shape"][:2]
    fx, fy, cx, cy = (float(meta[f"source/intrinsics_{n}"]) for n in ("fx", "fy", "cx", "cy"))
    source_w, source_h = source_size(cx, cy)
    lens = Lens(
        model="pinhole",
        fx=fx,
        fy=fy,
        cx=cx,
        cy=cy,
        coeffs=(0.0, 0.0, 0.0),
        width=source_w,
        height=source_h,
    ).mapped(PixelMap.resize(source_w, source_h, width, height), width, height)
    validate_intrinsics(fx, fy, lens)

    world_from_head = from_pose7(nested(rows[f"{P}.camera_pose"], (7,)))
    pose_valid = rows[f"{P}.camera_pose_valid"].to_numpy(bool)
    world_from_head[~pose_valid] = np.nan

    flags = nested(rows[f"{P}.hand_valid"], (2,)) > 0
    shared = {
        "hand_pose": nested(rows[f"{P}.hand_mano_pose"], (2, 45)),
        "betas": nested(rows[f"{P}.hand_mano_betas"], (2, 10)),
    }
    frames = {
        frame: shared
        | {
            "global_orient": nested(rows[f"{P}.hand_mano_global_orient{suffix}"], (2, 3)),
            "transl": nested(rows[f"{P}.hand_mano_transl{suffix}"], (2, 3)),
        }
        for frame, suffix in (("world", ""), ("camera", "_cam"))
    }
    finite = np.stack(
        [np.isfinite(v).all(-1) for p in frames.values() for v in p.values()], -1
    ).all(-1)
    use = flags & finite
    world_joints = mano_joints(
        mano_model(), **{k: np.nan_to_num(v) for k, v in frames["world"].items()}, valid=use
    )
    camera_joints = mano_joints(
        mano_model(), **{k: np.nan_to_num(v) for k, v in frames["camera"].items()}, valid=use
    )
    # The world parameters through the camera pose are the reference: the `_cam` copies disagree
    # by up to ~20 cm on some clips (aoe_20260131_193028_p000), where only the world ones land
    # on the hands. Frames without a pose fall back to the `_cam` copy.
    from_world = apply(invert(world_from_head)[:, None], world_joints)
    disagreement = np.linalg.norm(from_world - camera_joints, axis=-1)[..., 0]
    mano_order = np.where(pose_valid[:, None, None, None], from_world, camera_joints)
    joints, present = to_openpose(mano_order, "mano")
    valid = hand_valid(use, joints, present)
    return EgoEpisode(
        dataset="openaoe-2000h",
        episode=episode,
        fps=float(info(root)["fps"]),
        world_from_head=world_from_head,
        world_up=-world_from_head[np.flatnonzero(pose_valid)[0], :3, 1]
        if pose_valid.any()
        else np.array([0.0, 0.0, 1.0]),
        gravity_aligned=False,
        metric=True,
        cameras=(Camera(key=KEY, lens=lens, source="upstream", head_from_camera=np.eye(4)),),
        hands=unify(joints, present, valid, None),
        hand_source="publisher:openaoe-mano-params-camera (MANO forward, left = mirrored right)",
        notes={
            "source_frame": "SLAM world = first camera (OpenCV, metric, not gravity-aligned); quaternion xyzw camera→world",
            "head": "head camera (phone)",
            "clip": str(meta["source/clip_id"]),
            "device": f"{meta['source/device_brand']} {meta['source/device_model']}",
            "source_size_inferred": [source_w, source_h],
            "pose_invalid_fraction": float((~pose_valid).mean()),
            "hand_valid_fraction": flags.mean(0).tolist(),
            "hands_from": "world MANO parameters through camera_pose",
            "world_vs_cam_wrist_m": {
                q: float(np.nanpercentile(np.where(use, disagreement, np.nan), v))
                for q, v in (("p50", 50), ("p95", 95))
            }
            if use.any()
            else None,
        },
    )
