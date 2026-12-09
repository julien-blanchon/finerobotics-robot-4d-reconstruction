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
- `verification` (optional; added 2026-12-05): an independent check of the recorded pose, same verdict
  scale as `camera.calibration.verification`: `{"translation": verified | plausible | suspect | unknown,
  "rotation": … (optional), "methods": [...], "reason": "...", "date": "YYYY-MM-DD"}`. It covers the
  camera poses derived from this head pose. A `suspect` translation keeps the recorded values (never
  rescaled silently) and sets `metric: false`. Human-1M d0d4ed55 (every root): translation suspect,
  stereo VO / recorded ratio 1.94 (0.76–2.8 per device), rotation residuals 1–5° (fix3, 2026-12-05).

Lost tracking: NaN for those frames (as a UMI's lost tracker). No extra validity column.

**Orientation-only poses** (coordinator 2026-12-02). When the source has the head's attitude but
no position (an IMU, a phone's fused device motion), `observation.base.pose` and the head cameras'
`observation.camera.<cam>.pose` carry `x y z` NaN and a finite quaternion: the attitude in the
gravity-aligned episode frame (z up; yaw 0 at the head forward of the first frame with an
attitude). Only values that were NaN become finite, so it is r4r/1-additive. Feature info of
`observation.base.pose`: `available: true`, `position: false`, `gravity_aligned: true`,
`metric: false`, `orientation: {source, sensor, yaw, ...}` (`yaw` says whether it is
magnetometer-referenced or relative, i.e. gyro-integrated and drifting). The camera poses' info
also has `position: false`. Per episode, `r4r/record` `base.orientation` holds the measured
IMU-vs-video lag (`lag_s`, removed; `lag_fit` with its correlation, `lag_flag` when not measurable)
and the checks. `r4r/base/tracked_fraction` stays 0 (no position); `base.orientation_fraction`
in the record counts frames with an attitude. Hands and end effectors stay NaN in the episode frame
(they need the head position). Sources: TouchScale (head IMU, Mahony filter, relative yaw),
HubEgo-100K (the phone's `/imu/motion` attitude `w x y z`), Stereo-550 (session IMU, Mahony,
per-device camera-from-IMU rotation fitted from gyro vs image rotation; sessions without IMU NaN).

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

### Reliable values for every dataset (user requirement, 2026-12-02)

Every published camera must carry intrinsics and distortion we can stand behind, and say how sure we are:

- **Source order:** device-recorded or upstream calibration first; then ground truth from outside the dataset
  (dataset cards, papers, project pages, upstream code, device datasheets, known factory calibrations such as
  Aria, ARKit, HoloLens 2, RealSense, ZED, GoPro lens profiles), only when the delivered video is not
  cropped, resized or stabilised in a way that breaks them; self-calibration last.
- **Verification:** at least one check independent of the source, run on inner frames of sampled episodes:
  straight-line residual after undistortion, stereo epipolar error and baseline vs spec, far-scene
  image-vs-head (or gyro) rotation, reprojection of 3D data that was not built with the same K,
  cross-dataset agreement for the same device, calibration footage when it exists.
- **Recorded verdict** in `camera.calibration`: `verification` (`verified` | `plausible` | `suspect` |
  `unknown`), `verification_methods` (list), `error_px` (estimate at 512 px wide) and `references`
  (URLs / files). `suspect` values are fixed or published NaN with the reason; never silently kept.
- The audit behind these verdicts: `/tmp/blanchon1/ego/reports/lens-audit.{md,json}` (2026-12-02).

## Time

Everything at each video frame's timestamp. Streams at another rate take the nearest real sample
(never interpolated). A video can also drift against its rows (AXIS: frame f of a chunk shows row `round((start + f)·1000/1001)`, a 30 vs 30000/1001 fps mix-up in the conversion; to scan across roots). A measured lag between a stream and the video is removed and recorded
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
| `wrist_pose` | [2, 7] | wrist position + palm frame orientation (below) |
| `mano.global_orient` | [2, 3] | axis-angle (samples only: not in the published export, see below) |
| `mano.hand_pose` | [2, 45] | axis-angle, MANO mean pose included |
| `mano.betas` | [2, 10] | shape |
| `mano.transl` | [2, 3] | smplx translation |
| `mano.valid` | [2] | fit converged |

**Palm frame** (`wrist_pose`, `observation.ee.<hand>.pose`; user decision 2026-12-01, so it
needs no MANO fit): origin the wrist joint; x toward the middle MCP; z the palm normal toward the
back of the hand, (pinky MCP − wrist) × (index MCP − wrist) for the right hand and the mirrored
(index MCP − wrist) × (pinky MCP − wrist) for the left, made orthogonal to x; y = z × x
(right-handed for both hands). NaN unless the wrist, index, middle and pinky MCP are valid. On
the MANO-fitted samples (Stera, HoloAssist, Human-1M) it is a fixed rotation of MANO's root frame
for each hand (mean |axis dot| ≥ 0.99, left against the mirrored model).

**Parametric layer: SOMA-X** (user decisions 2026-12-01). The published export has no MANO
columns: the `mano.*` rows above are not written (the core can still fit MANO for the samples;
the fit was ~99 % of the export's compute). A second pass (`jupiter/hf/ego_somax.py`,
`r4r.ego.somax`) adds `publisher.observation.hand_unified.somax.*` next to the columns above.

### SOMA-X hands: `…hand_unified.somax.*`

The native SOMA-X hand (NVlabs/SOMA-X `SOMAHandLayer`, `identity_model_type="soma"`, 25 joints,
mid LOD 2,859 vertices; code and assets Apache-2.0, `nvidia/SOMA-X` on the Hub) fitted to the
unified joints, per frame and hand, in the **same camera frame** as `joints`. The parameters are
exactly `SOMAHandLayer`'s inputs, so a viewer (or SOMA-X itself) poses the mesh with no fitting
code:

```python
layer = SOMAHandLayer(hand_type="left" | "right", identity_model_type="soma")   # side = hand axis
layer.prepare_identity(shape[None], global_scale=scale)
out = layer.pose(torch.cat([global_orient[None, None], hand_pose[None]], 1),
                 global_translation=transl[None])          # absolute_pose=False (default)
out["joints"], out["vertices"]                               # camera frame, metres
```

| Feature | Shape | dtype | Meaning |
|---|---|---|---|
| `somax.global_orient` | [2, 3] | float32 | `poses[:, 0]`: wrist rotation, axis-angle (rad) |
| `somax.hand_pose` | [2, 24, 3] | float32 | `poses[:, 1:]`: joints 1–24 (Thumb1 … PinkyEnd), relative to SOMA's T-pose joint orient; the 5 End joints 0 |
| `somax.shape` | [2, 20] | float32 | native SOMA identity coefficients (SD units), one value per episode and hand |
| `somax.scale` | [2] | float32 | `global_scale`, one value per episode and hand |
| `somax.transl` | [2, 3] | float32 | `global_translation` = the wrist joint (m) |
| `somax.valid` | [2] | bool | fitted (hand valid, ≥ 4 valid joints); every other somax value NaN (flags 0) when false |
| `somax.fit_rms_mm` | [2] | float32 | RMS distance of the fitted keypoints to the valid unified joints (mm) |
| `somax.fit_max_mm` | [2] | float32 | largest such distance (mm) |
| `somax.flags` | [2] | int32 | bitmask below; 0 = nothing suspicious |

Joint map (unified 21 → SOMA 25): `[0, 1, 2, 3, 4, 6, 7, 8, 9, 11, 12, 13, 14, 16, 17, 18, 19,
21, 22, 23, 24]`; SOMA's metacarpal joints `Index1`, `Middle1`, `Ring1`, `Pinky1` (5, 10, 15,
20) are not observed. A source's joints are not SOMA's (MediaPipe's wrist landmark is not SOMA's
radiocarpal joint, OpenXR's thumb CMC sits elsewhere, …): per source a constant offset per
keypoint in its SOMA joint's frame (`r4r/ego/somax/calibration.json`, calibrated on the samples)
turns SOMA joints into that source's keypoints; `fit_rms_mm` is measured against those.

Flags: `sparse_input` 1 (< 15 valid joints, e.g. wrist + 5 tips sources), `high_residual` 2
(rms > 15 mm or max > 30 mm), `implausible_pose` 4 (a joint > 4 σ from SOMA's pose prior),
`bone_outlier` 8 (an observed bone > 25 % off the fitted hand's), `temporal_jump` 16 (wrist turns
> 90° between consecutive frames), `not_converged` 32, `default_shape` 64 (too few frames for a
shape fit: β = 0, scale from the hand's reach), `chirality` 128 (the observed palm is mirrored
against the hand's side). `sparse_input` and `default_shape` describe the input, not the fit: a
wrist + 5 tips source (EgoVerse aria/mecka, DreamZero) has both on every fitted frame (flags 65), so its
version-1 `flagged_fraction` is 1. Fit quality is `flags & ~65` (EgoVerse: 0–0.4 % of hand-frames).

Feature info (every somax feature): `model`, `soma_x` (`commit`, `hf_repo`, `hf_revision`,
`license`), `convention` (the call above), `frame: camera`, `hands: [left, right]`, `fit`
(definition, prior weight, LM iterations), `flags`, `thresholds`. `meta/info.json` gains an
`r4r_somax` provenance block; `meta/episodes` per-episode stats and `r4r/somax/{valid_fraction,
fit_rms_mm, flagged_fraction, input_flags}` ([left, right]; null when the hand was never fitted).
`flagged_fraction` is the fraction of fitted frames with a fit-quality flag (`flags & ~65`);
`input_flags` is the OR of the input bits (`sparse_input`, `default_shape`) over fitted frames. Each
somax feature's info carries `episode_meta` with these meanings. Roots converted before 2026-12-02
16:40 UTC have `episode_meta` without `input_flags` (version 1): their `flagged_fraction` counts any
flag, input bits included (a later meta-only sweep updates them).

Fit (`r4r.ego.somax`): shape once per episode and hand (20 identity coefficients + log scale from
the median bone lengths, unit Gaussian prior on β); pose per frame: palm Kabsch, a swing pass
down the fingers from the prior's mean pose, two Levenberg–Marquardt steps with the exact
lever-arm Jacobian, a per-joint Gaussian prior from SOMA-X's own pose PCA, per-frame
accept/reject, solved by the per-finger block structure (Schur complement on the wrist). Finger
twist is not observable from points: it comes from the prior. No MANO file or MANO-derived data is
used for the published values.

Viewer asset (`somax_hand_viewer.json` + `.bin`, Apache-2.0 `LICENSE` and `NOTICE` alongside):
both hands' bind mesh `V0 [V, 3]` and identity basis `Vd [20, V, 3]`, faces, top-k skin weights
and joint indices, bind joints `B0`, `Bd`, zero-pose joints `Z0`, `Zd`, the wrist T-pose orient
`O0` and bind-from-zero-pose rotations `Q [25, 3, 3]`. LBS (`r4r.ego.somax.viewer_asset.lbs`, the
header's `formula`): `R_j = exp(r_j)`; `v = s (V0 + Vd·β)`, `b = s (B0 + Bd·β)`, `z = s (Z0 + Zd·β)`;
`G_0 = O0ᵀ R_0 O0`, `G_j = G_parent O0ᵀ R_j O0`; `P_0 = t + z_0`, `P_j = P_parent + G_parent (z_j −
z_parent)`; `v'_i = Σ_k w_ik (G_J Q_J (v_i − b_J) + P_J)`, `J = joints[i, k]`. Equal to
`SOMAHandLayer.pose` within 0.2 mm (joints) and 0.4 mm (vertices) for identity coefficients
of typical size (β_k ~ N(0, 1)); the identity is linearised: worst case 1.6 mm (joints) and 2.4 mm
(vertices) for β_k ~ N(0, 2²); the fit clips β_k to ±3.

**One layout for every hand source.** A future ViDiHand2 pass publishes `observation.hands.*` with
exactly the names, shapes, dtypes and conventions of `publisher.observation.hand_unified.*`
(`joints` [2, 21, 3], `valid` [2], `joint_valid` [2, 21], `confidence` [2], `wrist_pose` [2, 7]
with the palm frame, then `somax.*`), in the frame of the camera its feature info names; the
viewer reads either prefix with one code path, and the two compare element by element.
Mapping tables: `reports/vidihand2.md`.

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
| egoverse aria / mecka | `observation.hand_pose.camera` per episode (three devices: Aria 213.5/212.3, "scale" 139.7/157.8 non-square, Mecka 201.3/199.0), distortion 0; origin of these K not recorded (added by the finerobotics conversion) | none | `observation.hand_pose.*` camera frame, wrist + 5 tips only (MANO not fitted: no palm joints) | 4.6–11 px median vs MediaPipe (wrist + tips), lag 0. "scale" device visibly barrel-distorted with distortion 0: flagged, not estimated (hands cannot measure it, they were made with the same K) |
| xperience-10m | `hand_pose.camera` 200/200/256/256 = upstream `cam01/K` (rectified stereo-left) | NaN: root `camera_pose` is SLAM world→body; the per-device `cam01/T_c0_b` lives in an upstream episode the root does not name (T_c0_b differs by ≤ 2.5°, 1 cm over 7 devices) | `hand_pose.*` camera frame, 21 joints (glove mocap) | 41–58 px median: per-frame placement error of the mocap hands (hand size right, ratio ≈ 1; no lag in ±3 s and no per-episode rigid transform fixes it); published as is, `qa` note in the hand feature info (not refitted to MediaPipe: circular) |
| hrdexdb human | upstream `cam_param` (2048×1536, k1 k2; p dropped ≤ 0.3 px) for ego_left/right and the 4 exo (ids 22641005, 22645021, 23173282, 23280594, found by projection) | ego per-frame `ego_calib` extrinsics (camera_from_world) in the capture world; up = `C2R` z; exo cameras fixed in the world (`world_from_camera`) | `hand_pose.*` right hand in ego_left (= world joints through the ego track to 1e-8 m) | ego_left 4–15 px, ego_right 5–10 px, exo 5–10 px; the per-frame ego track jitters (accel p99 30–70 m/s²) |
| stereo-550 | upstream session `calibration.json` left eye (radtan, per device stera001/005/008) → pinhole fit ≤ 3–6 px (max, near the polynomial's fold at the left/right edges, which has no ray) | none (IMU only) | none | nothing to project |
| touchscale | root `observation.camera.head.intrinsics` = upstream `head_param.json` ×0.4 (0.3 px half-pixel); distortion 0 upstream on purpose (Orbbec undistorts on device: black curved borders, straight lines); wrists NaN | none | none (gloves are tactile) | nothing to project |
| axis ego-human-native | upstream per-recording nominal K (Fx = 780 or 900 at 1080p, zero distortion), recording found by the slam track (exact match) | root head = upstream `slam.pose` (camera→world OpenCV, y-down world); `tracking_ok` restored | 21 OpenPose joints, world → camera | 4.8–10.4 px median, lag 0 **after** the video-time fix: video frame f of the chunk at upstream row `start` shows row `round((start + f)·1000/1001)` (0 to −53 frames; before: 10–30 px) |
| captaincook4d HoloLens | not published; HoloAssist's HL2 PV K at 512×288 (`spec`; self-calibration fx 380–386) | hl2ss `pv_pose` (row-vector, OpenGL camera, y-up world) | hl2ss spatial OpenXR 26 → 21, world → camera | 14–26 px median; lag +1/+2 frames, not stable: flagged in the hand feature info (`qa`), not applied |
| RoboCap-10K | per-row `observation.camera.<cam>.intrinsics` (publisher K, undistorted pinhole); calibration `none` (4 % of episodes, 331 devices): left_front K self-calibrated (square pixels) from the 3D hands vs MediaPipe, others NaN (on calibrated episodes the self-fit is within 1–3.5 % in f and ≤ 4 px in cx, cy) | `camera_pose` = left_front body FLU in a z-up SLAM world; rig `T_view_from_left_front` (FLU→FLU) per episode, else the same device's median (p95 spread 2 mm / 1.5°), else NaN (fleet spread 5–15°) | `hand.keypoints` OpenPose 21, left_front FLU | 3–4 px median vs MediaPipe (self-calibrated episode 7 px), lag 0 |
| EgoSuite (22 roots) | per-frame `intrinsic_K` (constant per episode), rectified pinhole, native 1920×1456 head / 1920×1536 wrist (anamorphic K) from `source/devices` | `head_left.pose_in_world` OpenCV camera→world, `wxyz`, z-up; head_right by the median relative pose (stereo 64 mm); wrist cameras no pose | `left/right_hand` 21 × (pos, quat wxyz) world → camera; invalid on `hand.is_bad` for the sides named in `problem_type`; body: SMPL-22 `state.body` → `body_unified.joints` (wrists coincide with the hand wrists) | 4–9 px median, lag 0 |
| OpenAoE-2000h | per-episode `source/intrinsics_*` (undistorted), source raster from cx (1920×1080 or 1280×720) | `camera_pose` OpenCV camera→world, metric SLAM, not gravity-aligned (episode frame from the first camera); 26 fps is real time (aoe_* clips resampled from 30 by nearest frame) | MANO forward of the **world** params through the camera pose (the `_cam` copies are 17 cm off on aoe_20260131_193028_p000), left = mirrored right | 8–13 px median (Xiaomi 1280×720 clip 19 px: HaWoR pose), lag 0 |
| Human-1M ee4c2f1e stereo-720p | rectified pinhole per episode (8 values, last 4 zero) at 1280×720, a 4:3 sensor squeezed to 16:9 (fx/fy = 4/3); per-device cx anywhere in 307–934 (a free fit of the hands follows it to ≤ 3 px) | as 22310db8; right eye = `T_main_left_main_right` (6.2 cm, rotation identity) | as 22310db8 (all-zero hands with mask 1 dropped: 2–19 % of frames) | 4.5–6.3 px median (p95 15–37), signed offset ≤ 2.5 px, lag 0: the "10–20 px" are the tail of per-hand 3D noise, not K or timing; pose and K agree with the rectified stereo: stereo-triangulated features moved by the published head pose land within 0.7–1.5 px (rotation and translation scale 1.00, lag 0); stereo planes vs pose gravity put the depth scale at 0.9–1.25 (no K error); published hand depth / stereo depth 0.99–1.16 |
| Human-1M 22310db8-mono, dc2746cb, d0d4ed55 ×3 | none upstream: pinhole self-calibrated per root from the published 3D hands vs MediaPipe (`selfcal.py`, 12 episodes per root, `SELF_K`, source `self`); per-episode focal spread 2–8 % with outlier devices (145–374 px) | as 22310db8 (d0d4ed55 world origin at the start; stereo-wrist head pose static: a fixed booth camera); d0d4ed55 recorded translation `suspect`, `metric: false` (stereo VO / recorded 1.94, 0.76–2.8 per device; 2026-12-05); d0d4ed55-stereo-1200p K 192/192/253.222/159.761 on both eyes (hand fit + self-calibration, 2026-12-05) | as 22310db8; NaN `*_hand_mask` counts as unstated (valid if non-zero) for d0d4ed55 and dc2746cb (those hands match MediaPipe like mask-1 hands) | held-out episodes 4.7–8.9 px median under the root K (p95 14–85: outlier devices); per-episode fit 2–7 px; per-root spread and outlier devices in `camera.calibration.self_calibration`. The 1.1–2.4× image-vs-pose rotation readings are parallax of near scenes (ee4c2f1e stereo, above), not a pose or K fault: no flag, no K correction |
| HubEgo-100K | pinhole from the per-device `source/fov_diag_deg` of the delivered 16:9 frame (`spec`), centred, no distortion (straight lines checked) | none (phone IMU only) | none | gyro-vs-image focal check: 1.04× on iPhone 13 ultra-wide, 1.2–1.4× elsewhere with weak discrimination (near scenes) |
| DreamZero EgoVerse-360 | mecka twin (`publisher.source_episode_uid` = mecka `source/episode_uid`, task equal, one frame shorter, frame offset 0 by image difference): constant pinhole 201.3/199.0/255.7/145.8 | none | mecka wrist + 5 tips (camera frame); MANO not fitted (6 joints) | 3.5–9.7 px median, self-calibration agrees with K within 5 %; distortion 0 checked with straight edges (`rago.plumb`, focal held: k1 −0.002 to −0.019, residual 0.38 → 0.38 px; the 104° view only looks bent) |
| RekaDaily-10k | none; letterbox recorded (`notes.pixel_map`): landscape fit-and-centre into 512×384 (16:9 → 48 px bars, 4:3 → none, 19.5:9 → 74 px); portrait-stored clips play landscape | none | none | content boxes measured on frames match, except small sources with their own borders |


## Publishing (`jupiter/hf/ego_export.py`, `r4r.ego.export`)

The features go into the existing root in place, on HF Jobs (CPU, `cpu-upgrade`): each data
file gains the per-frame columns (same rows and order; delivered columns unchanged; fixed-size
lists, float32, bool for `valid`, `joint_valid`, `mano.valid`), `meta/episodes` gains
`stats/<feature>/*` and `r4r/source_episode_index`, `r4r/error` (an episode whose adapter fails is
NaN with the reason), `r4r/camera/<cam>/{source,link,link_from_camera,fit_residual_px}`,
`r4r/base/tracked_fraction`, `r4r/hands/{valid_fraction,mano_fit_mm}`, `r4r/record` (the episode's
conversion metadata as JSON); `meta/info.json` the features with their info blocks, the video
features' `camera.*` keys (`camera.calibration` with the publisher model; replaced delivered keys
kept in `r4r_ego.replaced_video_info`) and an `r4r_ego` provenance block; `meta/stats.json` the new
features. Data files over the root's `data_files_size_in_mb` are cut at episode boundaries and
renumbered in episode order (`meta/episodes` `data/chunk_index`, `data/file_index` follow; the
delivered files no longer named are deleted). Videos are never read or written. The push pins main (refused when a file it writes
changed since), names each commit's parent and leaves a rollback branch `pre-ego` at the first
root's pin (a later root of the same repo is pushed only when `pre-ego` still holds its files as
pinned).
MANO_RIGHT.pkl is downloaded by each job from the Hub (ViDiHand2's source), never uploaded.
