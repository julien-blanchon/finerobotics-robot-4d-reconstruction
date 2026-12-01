# Egocentric datasets: cameras, head and hands (draft, 2026-12-01)

Extends `docs/output-spec.md` (r4r repo) to human egocentric recordings. Same columns and
conventions (metres, OpenCV camera axes, `[x y z qx qy qz qw]` poses with `qw ≥ 0`, float32 per
frame, NaN when unknown, constant values still written per frame). This file says how a person
wearing cameras maps onto them, and adds the unified hand features.

## The person as a floating base

A head-worn rig is a handheld device without joints: its tracked pose is a floating base, its
cameras are rigid on it.

```text
camera pose_t = H_t · head_from_camera
```

- `observation.base.pose` [7]: the head (rig) pose `H_t` in the episode frame. Feature info:
  `base.link: head`, `available`, `gravity_aligned`, `metric`.
- `head_from_camera`: per camera, `r4r/camera/<cam>/link = head` and
  `r4r/camera/<cam>/link_from_camera` in `meta/episodes`. When the publisher gives one camera's
  pose directly, `head` is that camera's frame and its `link_from_camera` is the identity; the
  other cameras of the rig hang from it by the rig extrinsics (stereo `T_left_right`, …).
- `observation.camera.<cam>.{pose,intrinsics,distortion}` exactly as in `output-spec.md`, so the
  viewer and the replayer need nothing new.
- No head pose in the source: `observation.base.pose` NaN (`available: false`); camera poses NaN;
  intrinsics and distortion still given when known.

## Episode frame

Gravity-aligned, z up, as the robot episode frame (REP-103):

- origin: the head position at the first frame with a valid head pose;
- z up (against gravity); x the head's forward direction at that frame projected on the
  horizontal plane; y = z × x.

Each dataset's source frame (ARKit/OpenGL y-up, FLU rigs, Aria MPS, HoloLens, COLMAP, …) maps to it
by one fixed rotation per dataset and one rigid transform per episode; `meta/info.json`
`r4r.ego.source_frame` records the source convention and the fixed rotation.

Two facts per dataset, in the feature info of `observation.base.pose`:

- `gravity_aligned`: z is really up (IMU or gravity estimate). If false the episode frame is the
  first valid camera frame turned to REP-103 axes.
- `metric`: real metres (VIO, mocap, depth). If false the trajectory is up to scale.

Lost tracking: NaN for those frames (as a UMI's lost tracker). No extra validity column.

## Lens

- Per-frame `intrinsics` / `distortion` as in `output-spec.md` (`pinhole`: `k1 k2 k3 0`; `fisheye`:
  Kannala–Brandt `k1..k4`), in pixels of the delivered video (after crop, resize, letterbox,
  stereo split, anamorphic squeeze).
- The publisher's full calibration is kept losslessly in the video feature's info:
  `camera.calibration = {model, params, width, height, source}` (double sphere `fx fy cx cy xi
  alpha`, Aria `FisheyeRadTanThinPrism`, HoloLens, ARKit per-frame K, …). When the full model is
  richer than the per-frame form, the columns are a fit of it over the image and
  `camera.calibration.fit_residual_px` (max, delivered pixels) says how close.
- `camera.calibration.source` (and `r4r/camera/<cam>/source`): `recorded` (device, per frame or
  episode), `upstream` (publisher calibration file), `spec` (hardware data sheet, checked),
  `self` (self-calibration from the video or from 3D hands vs 2D detections), `estimated`
  (learned estimator).

## Time

Everything at each video frame's timestamp. Streams at another rate take the nearest real sample
(never interpolated). A measured lag between a stream and the video is removed and recorded
(`r4r.ego.lag_s` per stream); a lag that cannot be measured confidently is flagged, not guessed.

## Hands: `publisher.observation.hand_unified.*`

Publisher hand columns kept unchanged. The unified copy is in the frame of the camera named by the
feature info `camera` (the main egocentric camera), metres, OpenCV axes; hand axis `[left, right]`;
21 joints in OpenPose / FreiHAND / MediaPipe order (wrist; thumb CMC, MCP, IP, tip; index MCP, PIP,
DIP, tip; middle; ring; pinky).

| Feature | Shape | Meaning |
|---|---|---|
| `joints` | [2, 21, 3] | joint positions; NaN where unknown |
| `valid` | [2] | hand present and tracked (publisher flag and not all-zero) |
| `joint_valid` | [2, 21] | per joint (a joint the source lacks, e.g. Aria's thumb CMC, is false) |
| `confidence` | [2] | publisher score if any, else 1.0 where valid |
| `wrist_pose` | [2, 7] | wrist position + MANO root orientation |
| `mano.global_orient` | [2, 3] | axis-angle |
| `mano.hand_pose` | [2, 45] | axis-angle, MANO mean pose included |
| `mano.betas` | [2, 10] | shape |
| `mano.transl` | [2, 3] | smplx translation |
| `mano.valid` | [2] | fit converged |

MANO is fitted to the joints with ViDiHand2's `ManoModel.joint2mano` (NTUYWANG103/ViDiHand
@23cf80c2; left hand as its mirrored right model), so a later ViDiHand2 pass (`observation.hand.*`,
same shapes) compares element by element. Feature info records the source format, the joint
mapping and the MANO convention. Mapping tables: `reports/vidihand2.md` (to move here once each is
checked on overlays).

## Hands as end effectors

From the unified hands (publisher now, ViDiHand2 later), in the episode frame:
`observation.ee.left|right.pose` (wrist), `.fingertips` [5, 3] (thumb … pinky tips), `.aperture`
[1] (thumb–index tip distance, m), `ee.type: hand`. Human hands line up with robot hands and UMI
grippers.

## Body (when the publisher has it)

`publisher.observation.body_unified.joints` [J, 3], metres, in the **episode frame** (the body is
not bound to a camera), joint names in the feature info. The first set is SMPL's 22 body joints
(pelvis, left/right hip, spine1, knees, spine2, ankles, spine3, feet, neck, collars, head,
shoulders, elbows, wrists; EgoSuite). A parametric fit (SMPL-X or SOMA-X) optional, never
replacing the joints.

## Verification (every dataset, every camera)

- Intrinsics plausible for the hardware (FOV, principal point within 10 % of centre); a lens
  fit's residual reported.
- Head trajectory: no jumps; speed and acceleration within human limits; metric scale checked
  against a known length when possible (stereo baseline, head height above the floor).
- Overlays: unified hand joints projected into the video on frames inside the episode (never the
  first or last), inspected; median 2D error against a 2D hand detector where available.
- Lag: fitted per dataset from hand projection against the image; applied and recorded.

## Implementation and checked sources (`src/r4r/ego/`, samples 2026-12-01)

`lens.py` (pinhole, Kannala–Brandt, double sphere; raster maps; spec-form fit), `frames.py`
(conventions, episode frame), `hands.py` + `mano.py` (joint maps, validity, ViDiHand2 MANO fit with
a joint mask), `verify.py` (overlays, MediaPipe 2D error, lag, self-calibration, trajectory),
`adapters/*.py`, `samples.py` (`python -m r4r.ego.samples <family>`). The episode's head forward
is the horizontal part of `z − y` of the head camera (optical axis plus image up), so a camera
looking straight down still has a heading.

| source | lens | head pose | hands | checked |
|---|---|---|---|---|
| Human-1M 22310db8 (stereo, stereo-wrist, -b) | double sphere per episode (`source/camera_intrinsics`, 1920×1200 head, 1280×960 wrist) → KB4 fit, ≤ 0.01 px | `camera_position/rotation`, OpenCV camera→world, `xyzw`, z-up; right eye = `T_main_left_main_right` (left_from_right); wrist cameras no pose | `hand_*_cam` MediaPipe 21, main-left camera; valid = mask == 1 and not all zero | 2–6 px median vs MediaPipe, lag 0 |
| Stera-10M | upstream session `rgb_K` (1280×720), no distortion | `rotation_matrix` row-major, camera link OpenGL → ARKit y-up world (fingertips on the session mesh: 3–4 cm) | WiLoR `joints_camera_m`, translation refit to WiLoR's own 2D (its depth used another focal: hands 15–20 % too close) | 5–10 px median vs MediaPipe, lag 0 |
| HoloAssist | `observation.hand_pose.camera` (delivered px), pinhole | `camera_pose`, body FLU → z-up world | OpenXR 26 world joints → camera | 11–17 px median (one episode 27 px), lag 0 **after** the video-time fix: the video spans the rows' source interval uniformly, not row by row (ep 0: 406 s of source in 331 s of video, the 10–30 px "offset") |
| RoboCap-10K | per-row `observation.camera.<cam>.intrinsics` (publisher K, undistorted pinhole); calibration `none` (4 % of episodes, 331 devices): left_front K self-calibrated (square pixels) from the 3D hands vs MediaPipe, others NaN (on calibrated episodes the self-fit is within 1–3.5 % in f and ≤ 4 px in cx, cy) | `camera_pose` = left_front body FLU in a z-up SLAM world; rig `T_view_from_left_front` (FLU→FLU) per episode, else the same device's median (p95 spread 2 mm / 1.5°), else NaN (fleet spread 5–15°) | `hand.keypoints` OpenPose 21, left_front FLU | 3–4 px median vs MediaPipe (self-calibrated episode 7 px), lag 0 |
| EgoSuite (22 roots) | per-frame `intrinsic_K` (constant per episode), rectified pinhole, native 1920×1456 head / 1920×1536 wrist (anamorphic K) from `source/devices` | `head_left.pose_in_world` OpenCV camera→world, `wxyz`, z-up; head_right by the median relative pose (stereo 64 mm); wrist cameras no pose | `left/right_hand` 21 × (pos, quat wxyz) world → camera; invalid on `hand.is_bad` for the sides named in `problem_type`; body: SMPL-22 `state.body` → `body_unified.joints` (wrists coincide with the hand wrists) | 4–9 px median, lag 0 |
| OpenAoE-2000h | per-episode `source/intrinsics_*` (undistorted), source raster from cx (1920×1080 or 1280×720) | `camera_pose` OpenCV camera→world, metric SLAM, not gravity-aligned (episode frame from the first camera); 26 fps is real time (aoe_* clips resampled from 30 by nearest frame) | MANO forward of the **world** params through the camera pose (the `_cam` copies are 17 cm off on aoe_20260131_193028_p000), left = mirrored right | 8–13 px median (Xiaomi 1280×720 clip 19 px: HaWoR pose), lag 0 |
