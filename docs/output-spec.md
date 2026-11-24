# r4r output format (LeRobot v3, format `r4r/1`)

What r4r publishes for a dataset: the delivered LeRobot v3 dataset, unchanged, with r4r's values
added the way LeRobot adds anything: **per-frame values are new features** (columns of
`data/chunk-*/file-*.parquet`, declared in `meta/info.json`), **per-episode values are new
columns of `meta/episodes/chunk-*/file-*.parquet`**, **per-dataset values are in
`meta/info.json`** (provenance, feature info) and **`meta/robot.json`** (the robot description
and its kinematics), and `meta/stats.json` covers every new feature. There is no side file.

From the published dataset alone (`observation.state`, the episodes table, `meta/robot.json`, the
URDF) anyone can replay r4r's forward kinematics exactly: `meta/robot/replay.py` (one standalone
file, numpy and pyarrow only, a `uv run` script; a copy of `src/r4r/replay.py`, section 'Replaying
it') reproduces every camera, end-effector, fingertip and gripper value
to float32 rounding: within max(1e-6, 2.4e-7 × |x|) of each stored value x (m or the value's
unit; a position by its norm, so ≤ 1e-6 m within ~4 m of the origin, a couple of float32 ULPs
beyond) and ≤ 1e-6 rad. The export replays every written file within that and refuses (NaN,
reason in `r4r/error`) an episode that does not.

`meta/robot/schema.json` (a copy of `src/r4r/schema.json`, also `docs/r4r-schema.json`) is the
format's JSON Schema: `meta/robot.json`, the `meta/info.json` features r4r adds (`$defs/features`)
and a `meta/episodes` row (`$defs/episode`). Section 'Compatibility' says how the format may change.

Code: `src/r4r/output.py` (columns), `src/r4r/effectors.py` (end effectors),
`src/r4r/merge.py` (`r4r merge`: the export), `src/r4r/describe.py` (URDF),
`src/r4r/replay.py` (the replayer).

## One format for every robot and handheld device

Every dataset, a static arm, a mobile manipulator, a humanoid or handheld UMI grippers, is
described the same way:

- a **URDF** whose joints are driven by joint-state features through the joint map of
  `meta/robot.json`: `observation.state`, or `observation.joints.<name>` when the delivery
  lacks the joints and r4r derived them (inverse kinematics of recorded end-effector poses,
  upstream simulator records), published as features of the dataset;
- zero or more **floating bases**: links whose pose is not forward kinematics of the state but
  given per frame by a feature (`observation.base.pose` for a mobile robot's base, recorded or
  from odometry; `observation.base.<arm>.pose` for each handheld device, from its tracker). In
  the URDF they hang from `world` by a `floating` joint. A handheld device has no joint of its
  own: its 6-DoF pose is the floating base, its jaws are ordinary joints below it;
- cameras and end effectors rigid on URDF links (or on `world` for a static camera), with their
  per-episode placement in `meta/episodes`;
- a dataset mixing robots (priors groups with their own description, e.g. ActionNet's GR1 /
  GR2 / factory robots) stays one dataset: one URDF per group, `meta/robot.json` `groups`, and
  each episode names its group (`r4r/group`).

So a camera's pose at frame `t` is always

```text
pose_t = B_t · base_from_link(q_t) · link_from_camera        (camera on a robot link)
pose_t = world_from_camera                                   (static camera, per episode)
```

with `B_t` the floating base above the link (identity when the link's root is `world` on a
static robot), `base_from_link(q_t)` URDF forward kinematics, and `link_from_camera` from the
episodes table. End effectors and fingertips likewise.

## Conventions

- **Units:** metres, radians, seconds. Pixels for intrinsics.
- **Episode frame:** every pose is in the episode frame: the robot base frame at the episode's
  first frame (REP-103: x forward, y left, z up). On a static robot it is the base frame. On a
  mobile robot whose base motion is unknown in an episode (`observation.base.pose` NaN in every
  frame) it is the base frame at each frame (the replayer holds that base at the identity). For
  handheld devices (no robot base) it is the record's own world frame (the tracker's, shared by
  both hands).
- **Camera axes:** OpenCV, x right, y down, z forward. Pixel centres at integer coordinates.
- **Pose layout** `[7]`: `x, y, z, qx, qy, qz, qw` (`names` say so), the transform from the
  entity's frame to the episode frame; unit quaternion with `qw ≥ 0`.
- **Per frame:** every value is given at each video frame's timestamp, after r4r's lag
  correction. Values constant within an episode (intrinsics, distortion) are still written per
  frame: one uniform schema, one row is self-contained, and parquet's dictionary encoding makes
  them nearly free.
- **dtype:** `float32` for every per-frame feature (LeRobot's float dtype; replay is exact to
  its rounding). Per-episode replay parameters are `float64`.
- **First and last frame:** written like every other frame, never fitted, chosen or scored.

## Per-frame features (data parquet)

`<cam>` is the camera's video key suffix (`observation.images.<cam>`), `<arm>` the end
effector's name (`left`, `right`, `arm`, or the record's own, e.g. RealOmni `robot0`).

| feature | shape | `names` | content |
|---|---|---|---|
| `observation.camera.<cam>.pose` | [7] | `x y z qx qy qz qw` | camera pose (OpenCV axes) in the episode frame |
| `observation.camera.<cam>.intrinsics` | [4] | `fx fy cx cy` | pixels of the delivered video (its feature's `shape`), also for a camera r4r reads as a crop or resize of it (one eye of a stereo video): `r4r.merge.video_intrinsics`; the export stops on values whose principal point is more than 10 % of the image off the centre of the camera's part of the video |
| `observation.camera.<cam>.distortion` | [4] | `k1 k2 k3 zero` (pinhole) / `k1 k2 k3 k4` (fisheye) | OpenCV radial (no tangential) / OpenCV fisheye (Kannala–Brandt); zeros when ideal |
| `observation.ee.<arm>.pose` | [7] | `x y z qx qy qz qw` | end-effector frame (TCP or palm centre) in the episode frame |
| `observation.ee.<arm>.gripper` | [1] | `opening` | two-jaw grippers: jaw opening (m) |
| `observation.ee.<arm>.aperture` | [1] | `aperture` | jaw opening (grippers), thumb–index distance (hands) (m) |
| `observation.ee.<arm>.fingertips` | [F, 3] | `{fingers: [...], axes: [x, y, z]}` | fingertip positions in the episode frame |
| `observation.ee.<arm>.actuation` | [1] | `actuation` | a suction cup's or tool's recorded actuation (copied) |
| `observation.base.pose` | [7] | `x y z qx qy qz qw` | the robot base in the episode frame: identity on a static robot or a handheld record (fixed world), odometry or the record on a mobile robot, NaN in every frame when a mobile base's motion is unknown |
| `observation.base.<arm>.pose` | [7] | `x y z qx qy qz qw` | handheld devices only: device `<arm>`'s floating base (its tracked pose, after r4r's corrections such as the cross-hand fit) |

Only features that apply exist (a suction cup has no `gripper`; a robot has no
`observation.base.<arm>.pose`). `observation.state_aligned` / `action_aligned` are not
published: the joint map gives them exactly (`replay.joint_positions`).

**NaN rules.** A value is NaN when it is unknown, never a guess:

- a camera not calibrated for an episode (its setup never placed, its gate failed): pose,
  intrinsics and distortion NaN in every frame of that episode;
- a camera the priors ignore (worn by a person, not placeable): NaN in every frame of every
  episode, its video feature says `camera.calibrated: false`;
- a frame where a handheld device's tracking was lost: its base, cameras, end effector and
  fingertips NaN in that frame;
- a hand whose recorded jaw opening is a fault (datasets whose priors set `gripper_faults`,
  `r4r.checks.gripper`: constant over the episode, or only the encoder's two rails; or the
  integrity scan's `gripper_constant`, `gripper_binary`, `gripper_inverted`): its
  `gripper`, `aperture` and `fingertips` NaN in every frame of that episode (its finger joints'
  `r4r/joint_offsets` NaN), named in `r4r/ee/<arm>/gripper_fault`;
- a mobile base whose motion is not recorded: `observation.base.pose` NaN (feature info
  `available: false`); camera and end-effector poses are then in the base frame of each frame;
- an episode r4r could not process (it is still in the dataset, so indices match the source):
  every r4r feature NaN, `r4r/error` says why.

`meta/stats.json` statistics ignore NaN (`count` is the finite rows).

### Feature info

- **Video feature** `observation.images.<cam>` (delivered keys kept, r4r's added):
  `camera.lens` (`pinhole` | `fisheye`), `camera.mount` (`static` | `moving` | `per station`),
  `camera.role`, `camera.calibrated`, `camera.pose_key`, `camera.intrinsics_key`,
  `camera.distortion_key` (the three feature names above), `camera.extrinsics_frame: episode`.
- **`observation.camera.<cam>.*`:** `frame: episode`, `camera` (the video key), `lens`.
- **`observation.ee.<arm>.pose`:** `ee.type` (`parallel` | `multi_finger` | `dexterous` |
  `suction` | `tool` | `none`), `ee.link` (the URDF link it hangs on), `ee.preset`,
  `ee.joints` (the end effector's own URDF joints).
- **`observation.base.*`:** `frame: episode`, `base.link` (the URDF link), `available`.

## Per-episode columns (`meta/episodes`)

LeRobot's episode table keeps its columns (`episode_index`, `length`, `tasks`, `data/*`,
`videos/*`, `dataset_from_index`, `dataset_to_index`, `stats/<feature>/<stat>`, any delivered
`source/*`) and gains `stats/<feature>/<stat>` for the new features (LeRobot's per-episode
statistics) and r4r's own, all named `r4r/...` (slash-separated like LeRobot's own groups):

**Quality and provenance**

| column | type | content |
|---|---|---|
| `r4r/source_episode_index` | int64 | the delivered episode (equal to `episode_index` unless a sample was exported) |
| `r4r/route` | string | `fast` (held or recorded values), `light` (episode-scope unknowns solved on bursts of frames), `full` (whole rig), `failed`, `not_produced` (a partial export: the run stopped before this episode was produced; values NaN, `r4r/valid` false) |
| `r4r/error` | string | why the episode failed (null otherwise) |
| `r4r/valid` | bool | false: the state does not drive the video (`sync`), the arm state is frozen, or the integrity scan found a fault of severity `invalid`; true: sync and frozen ran and passed; null: not checked |
| `r4r/sync_rho` | float64 | mean correlation of image change and state-predicted motion (`r4r check`) |
| `r4r/frozen` | bool | the recorded arm state never moves while the video does |
| `r4r/fit_flagged` | bool | the light route's fit check flagged the episode's records |
| `r4r/arm_flag` | str or null | why the episode's arm joint offsets were not applied when its run's fit was gated (`r4r.run_arm_offsets`, episodes table `offset_flag`); null: applied or not fitted |
| `r4r/median_px` | float64 | the solve's or fit check's median reprojection error (px) |
| `r4r/camera/<cam>/source` | string | `recorded`, `held calibration`, `light solve`, `full solve`, `not calibrated`, `ignored` |
| `r4r/camera/<cam>/verdict` | string | the automatic QA verdict: `ok`, `flagged`, `unchecked`, `nan` (below); null when no QA ran |
| `r4r/camera/<cam>/reasons` | list<string> | why `flagged`: `sync`, `frozen`, `fit`, `fallback`, `correct`, `check`, `qa`, `risk`, `tips` |
| `r4r/camera/<cam>/qa_px` | float64 | mask QA distance (px at 512 wide) |
| `r4r/camera/<cam>/risk` | float64 | probability of an error over 30 px at 512 (scene cameras) |
| `r4r/camera/<cam>/error_px` | float64 | `r4r check`'s estimated camera error (px at 512) |
| `r4r/ee/<arm>/gripper_view` | string | only when the wrist-view gripper check was run on every episode (`r4r.checks.gripper_view`; a sample is summarised in `meta/info.json` instead): `ok`, `mismatch` (the published opening does not follow the jaws in the wrist view), `unreadable`, null for an arm without a calibrated wrist view (section 'Gripper opening') |
| `r4r/ee/<arm>/aperture_reliable` | bool | with `gripper_view`: false when the arm's channel is faulty (`gripper_fault`) or the wrist view says `mismatch`, true when `ok`, null otherwise |
| `r4r/ee/<arm>/gripper_fault` | string | only for datasets whose priors set `gripper_faults`: `constant` or `railed` when the arm's recorded jaw opening does not follow its jaws (its gripper values NaN), null otherwise |
| `r4r/integrity/severity` | string | the worst recording fault the integrity scan found (`docs/episode-integrity.md`): `invalid`, `nan`, `flag`; null: none, or not scanned |
| `r4r/integrity/reasons` | list<string> | the faults found, `check: detail` |
| `r4r/integrity/duplicate_of` | int | for a later copy of a recording (`duplicate_copy`: the whole joint state identical to an earlier episode's), the episode index of the original (the lowest index of its group); null otherwise. Copies are flagged, not invalid: `r4r/valid` stays as the other checks say (user decision 2026-11-19); nothing is removed |
| `r4r/integrity/<check>` | bool | one per check of `docs/episode-integrity.md` (`gripper_binary`, `arm_stale`, `video_order`, ...): true when it fired, null when it did not run |
| `r4r/record` | string | the episode's full r4r record as JSON (corrections with their evidence, cross-hand fit statistics, lost frames, setup keys): lossless, for audits |

**QA verdicts.** `nan`: the camera is NaN (no pose; `r4r/camera/<cam>/source` says why).
`unchecked`: the camera is posed, but nothing judged it (a wrist view, a scene view with no
estimate and no masked frame where a TCP is drawn) and no rule fired (before 2026-11-19 this
was also written `nan`). `flagged`: at least one rule fired; the columns stay
as reconstructed, do not trust them without review. `ok`: the mask QA scored the camera and no
rule fired. Rules and error rates: [`docs/verification.md`](verification.md).

**Replay parameters** (float64; the meaning in "Kinematics" below)

| column | shape | content |
|---|---|---|
| `r4r/state_shift` | int64 | whole frames: frame t's state is row `t + state_shift` (clamped) |
| `r4r/group` | string | the episode's robot when the dataset mixes robots (`meta/robot.json` `groups`); null: the top-level robot |
| `r4r/time_offset` | float64 | frames, fitted, on top of `state_shift` (dataset value plus the episode's own) |
| `r4r/time_offset_solve` | float64 | frames, a full solve's own time offset, interpolated after `time_offset` (0 on the fast and light routes) |
| `r4r/joint_offsets` | [J] | per joint of `meta/robot.json` `joints` (same order): `δq` added after the map (rad or m) |
| `r4r/camera/<cam>/link` | string | the URDF link the camera is rigid on (`world` for a static camera) |
| `r4r/camera/<cam>/link_from_camera` | [7] | the camera in that link's frame (`x y z qx qy qz qw`, OpenCV axes); for `world`: its pose in the episode frame. NaN: not calibrated |
| `r4r/camera/<cam>/link_turns` | [K][4] | only for cameras whose mount turns within an episode (deco50's head): keyframes `frame, rx, ry, rz` (frame index, rotation vector rad about the link's origin, link frame), `R_t` in "Kinematics"; empty: no turn |
| `r4r/ee/<arm>/link_from_ee` | [7] | the end-effector frame in its link's frame (includes any per-episode turn) |
| `r4r/ee/<arm>/shift` | [3] | a per-episode translation of the end effector in the episode frame (`r4r correct --arm-mode shift`), zeros when none; not applied to fingertips or the gripper |
| `r4r/joint/<joint>/origin` | [7] | only for URDF joints whose origin r4r corrects per episode or setup (a re-placed arm base, a per-unit head): that joint's origin, replacing the URDF's |

## Per-dataset metadata

### `meta/info.json`

The delivered keys stay. `features` gains the features above. A top-level `r4r` block holds
provenance:

```json
"r4r": {"format": "r4r/1", "version": "0.1.0", "commit": "53c70f1…(+dirty)",
        "date": "2026-11-19T12:00:00+00:00", "priors_sha256": "…",
        "source": "abc-130k/abc-848x480", "spec": "docs/output-spec.md",
        "episodes": {"exported": 10, "failed": 0}}
```

When the priors exclude episodes (`exclude`: a delivered `meta/episodes` column and values,
e.g. one robot unit whose camera fits no mount), they are left out of the export: neither their
data rows nor their `meta/episodes` rows are written, the other episodes are renumbered so that
`episode_index`, `index` and `dataset_from_index` / `dataset_to_index` stay contiguous,
`total_episodes`, `total_frames` and `splits` count the exported episodes, and `r4r.excluded`
gives `{"episodes", "frames", "rule"}`. The delivered `source/*` columns keep each episode's
identity.

**File layout** (`r4r.export_layout`, since 2026-11-24). A removed episode leaves the videos
too: each video file holding one is cut to its kept episodes, at its own path (`r4r.video_cut`:
stream copy when the cuts lie on keyframes, LeRobot's case; else a re-encode with the source's
codec, pixel format and keyframe interval, a keyframe on every episode start, the bitrate capped
at the source's, PSNR >= 32 dB on sampled frames), the kept episodes' `from_timestamp` /
`to_timestamp` restart at 0, and a file of removed episodes only is deleted. Files only shrink,
as with LeRobot's `delete_episodes`, so they stay within `video_files_size_in_mb`; an emptied
file leaves a gap in the file indices, as there. Data files are cut at episode boundaries to
`data_files_size_in_mb` (r4r's columns roughly double a delivered file) and numbered in order
from `chunk-000/file-000` (`chunks_size` per chunk), so the sorted files follow `index`; a root
whose files all fit keeps the delivered layout. Every episode's video range tiles its file with
no footage outside an episode; the post-push check verifies the Hub copy (no unnamed data, video
or `meta/episodes` file, sizes, tiling, the sampled and removal-adjacent files decoding to
exactly their episodes' frames). `r4r.layout` counts the files cut, copied, re-encoded and
dropped.

`format` changes only when a published feature or column changes meaning; `commit` is the r4r
checkout that wrote it (`+dirty` when it had changes); `priors_sha256` hashes the priors JSON and
episodes table it used.

When the wrist-view gripper check ran on a **sample** of the dataset's episodes (production's
default, `r4r.checks.gripper_sample`), `r4r.gripper_view` summarises it, and there are no
per-episode `gripper_view` / `aperture_reliable` columns:

```json
"gripper_view": {"n": 322, "episode_arms": 644, "ok": 300, "mismatch": 9, "unreadable": 335,
                 "arms": {"left": {"ok": 150, "mismatch": 4, "unreadable": 168}, "right": {…}},
                 "sample_rate": 0.01, "seed": 20261119, "episodes": 32246, "frames": 8,
                 "size": 672}
```

`n`: sampled episodes with a checked arm (random, `seed`; `episodes` in the dataset); counts per
episode-arm, verdicts as in the 'Per-episode check' below; `frames` per arm and episode (never the
first or last), `size` the SAM 3 input. `limit` (when present) names a known limit of the check
on this dataset, e.g. G2 cohorts: "OmniPicker open-end silhouette limit: mismatch overstated".

### `meta/robot.json` and `meta/robot/`

The delivered `meta/robot.json` (`embodiment`, `cameras`, `state`, `urdf`) is **replaced** by
r4r's corrected description, in the same place and with the same top-level keys where they
mean the same thing (`embodiment`, `up_axis`, `urdf`). The delivered file is kept beside it as
`meta/robot/source/robot.json`.

```text
meta/robot.json              kinematics (below)
meta/robot/<name>.urdf       r4r's corrected description: every link, joint, mimic and visual
meta/robot/<name>.<group>.urdf  one per priors group with its own description
meta/robot/assets/…          its meshes (as the URDF references them)
meta/robot/replay.py         the replayer (numpy + pyarrow; a uv inline script)
meta/robot/schema.json       the format's JSON Schema
meta/robot/source/…          the delivered robot.json (and the MJCF r4r compiled, when the
                             corrected description is an MJCF)
```

The URDF is written from the description exactly as r4r compiles it (MuJoCo), with r4r's
dataset-level corrections applied (joint origins, a re-placed base) and the description's
cameras dropped (cameras are in the episodes table). Mesh geometry is the description's,
referenced relative to the URDF.

`meta/robot.json`:

```json
{
  "format": "r4r/1",
  "embodiment": "i2rt__yam", "up_axis": "z",
  "urdf": "robot/yam_bimanual.urdf",
  "joints": [
    {"joint": "left_joint1", "feature": "observation.state", "index": 0, "sign": 1.0},
    {"joint": "left_joint7", "feature": "observation.state", "index": 6, "sign": 1.0,
     "from": [0.0012, 0.9997], "to": [-0.04695, 0.0], "clip": null, "play": null, "period": null}
  ],
  "lag": {"state_shift": 0, "time_offset": 0.0, "joint_time_offsets": {}},
  "joint_offsets": {"left_joint2": 0.0123},
  "bases": [{"name": "base", "feature": "observation.base.pose", "link": null}],
  "cameras": {"top": {"video": "observation.images.top", "lens": "pinhole", "mount": "static"}},
  "effectors": {
    "left": {"type": "parallel", "link": "left_gripper", "link_from_ee": [0, 0, -0.1468, 0, 0, 0, 1],
             "pads": [{"link": "tip_left", "offset": [0, 0, 0]}, {"link": "tip_right", "offset": [0, 0, 0]}],
             "closed": 0.0, "fingertips": {}, "aperture": "gripper", "opening_source": null,
             "actuation": null}
  }
}
```

- **`joints`**: every URDF joint driven by the state, `q = σ x` or with a range
  `q = t0 + (σ x − s0)(t1 − t0)/(s1 − s0)`, then `play` (backlash: the joint follows only once
  more than `play/2` away, from the episode's first value), then `clip` (`[lo, hi]`). `x` is
  column `index` of `feature` (`observation.state`, or an `observation.joints.<name>` feature
  r4r adds; `feature` null: a joint only offset). `period` (frames, when not null): the column
  is a low-rate signal repeated at the video rate (AgiBot G1's grippers update every ~12.5
  frames); before the rows are taken, `x` is interpolated over the episode's own rows between
  its samples (`replay.resampled`: a sample is a frame where the value changes, at that frame;
  a gap over `1.5 · period` gets a sample `period` frames before the next change holding the
  old value; monotone cubic (PCHIP) between samples, held after the last). The delivered
  column is not changed. Two optional steps sit between the map and `play` (absent or null:
  skipped): `squeeze` `{feature, index, gap, offset}`, a force-controlled gripper past contact
  (Toyota HSR): where the command (that column, mapped the same way) exceeds `q` by more than
  `gap`, `q ← min(q + offset, command)`; then `knots` `[[x, q], ...]`, a piecewise-linear curve
  applied to `q`. Joints not listed stay at 0; URDF
  `mimic` joints follow their source (`q = multiplier · q_src + offset`, after offsets).
- **`lag`**: dataset values (the per-episode effective values are in `meta/episodes`).
  `joint_time_offsets`: a regular expression over joint names (full match) → frames added to
  `time_offset` for those joints (a hand on its own clock).
- **`joint_offsets`**: the dataset's fitted encoder offsets (the per-episode effective values,
  dataset plus episode, are `r4r/joint_offsets`).
- **`bases`**: the floating bases: `name`, the per-frame `feature`, and `link`, the URDF link
  attached to `world` by a `floating` joint (null: a fixed base, the feature is identity);
  optional `frame`, the base's frame group (section 'Frame groups').
- **`cameras`**: per camera its video key, lens model and mount kind (its link and placement
  are per episode).
- **`groups`**: for a dataset mixing robots, per group the same keys (`urdf`, `joints`, `lag`,
  `joint_offsets`, `bases`, `cameras`, `effectors`), replacing the top level for the episodes
  whose `r4r/group` names it (`replay.description`); empty otherwise.
- **`effectors`**: per end effector the link, the dataset's `link_from_ee` (the per-episode one
  is in `meta/episodes`), jaw pad points (link + offset), `closed` (their signed distance along
  the ee y-axis when the jaws touch), named fingertip points (link + offset), what `aperture`
  is (`gripper`, `thumb-index`, none) and the copied `actuation` column.

## Frame groups

Every pose is in the episode frame, but for handheld devices recorded **in unrelated frames**
(each hand's record relative to its own start, with no known relation between the hands:
vista-umi-5k; later openneodata umi-dual and FastUMI dual), "the episode frame" is a different
frame per device. `meta/robot.json` `bases[].frame` (an optional non-empty string, priors
`floating[k].frame`) names each such base's **frame group**:

- a camera, end effector or URDF link belongs to the group of the nearest floating base at or
  above its link (a camera's link per episode: `r4r/camera/<cam>/link`); anything under no
  floating base (a static camera on `world`, a fixed robot) and every base without `frame`
  belong to the shared group `world`;
- **a consumer must not project or draw a body into a camera of another group** (its pixels
  would be meaningless). Values within a group are as before;
- absent everywhere (every dataset before vista-umi-5k): one shared frame, as before.

`replay.py`: `frames` (group → bases), `frame_of(i, link | camera | effector)`, and `project(...,
frame=<link, effector, camera or group>)`, which gives NaN for points of another group than the
camera's and refuses (ValueError) to guess when the dataset has several groups; `links` and
`info` show the groups.

## Kinematics: how the replay computes every value

For episode `e` with `T` frames, raw state `x` (`observation.state`, its own rows):

1. **Rows.** `r_t = clamp(t + state_shift, 0, T − 1)`.
2. **Map.** Per listed joint `q_j(t) = map_j(x[r_t, index_j])` (sign, range, `play`, `clip`),
   `x` resampled first where the joint has a `period`.
3. **Lag.** Per joint the shift `δt_j = time_offset + joint_time_offsets[j]` (frames):
   `q_j(t) ← q_j(t + δt_j)`, linear between frames, clamped to the episode; then, when not 0,
   the same with `time_offset_solve`.
4. **Offsets.** `q_j ← q_j + r4r/joint_offsets[j]`.
5. **Mimic.** `q_m = multiplier · q_src + offset`.
6. **FK.** URDF forward kinematics from each floating base (or `world`), with the episode's
   `r4r/joint/<joint>/origin` overrides: `base_from_link(q_t)`.
7. **Poses.** `pose_t = B_t · base_from_link(q_t) · link_from_x`, `B_t` the link's floating
   base feature at `t` (identity under a fixed base); an end effector's position then moves by
   `r4r/ee/<arm>/shift`. Static cameras: `link_from_camera` is the
   pose itself. A camera with `r4r/camera/<cam>/link_turns` (non-empty):
   `pose_t = B_t · base_from_link(q_t) · R_t · link_from_camera`, `R_t` the rotation whose
   rotation vector is each component of the keyframes' vectors interpolated linearly in the
   frame index (held before the first and after the last keyframe). Fingertips: `pose(link_t) · offset`. Gripper:
   `max((p_a − p_b) · y_t − closed, 0)`, `y_t` the ee y-axis with the dataset's
   `link_from_ee`, `p_a`, `p_b` the pad points. Aperture: the gripper, or
   `‖p_thumb − p_index‖`.

## Replaying it (`meta/robot/replay.py`)

One file per dataset, a copy of `src/r4r/replay.py`: a PEP 723 script (`# /// script`,
dependencies `numpy`, `pyarrow`), so `uv run meta/robot/replay.py ...` installs them on the fly,
and an importable module. It reads a local root or a Hub dataset (`org/name` plus the root's
path, `hf://datasets/org/name/<path>`, or a Hub URL), the latter by HTTP range requests pinned
to one commit: the metadata files, the footers, and one request per row group it needs (about
20 requests per checked root; `HF_TOKEN` or huggingface_hub's stored token for private repos).

```bash
uv run meta/robot/replay.py check                         # this dataset (3 episodes from the Hub, all locally)
uv run meta/robot/replay.py check . --episodes 0 1 2      # max error per feature, exit 1 past the tolerance
uv run meta/robot/replay.py check finerobotics/abc-130k --subpath datasets/abc-640x480 --sample 5
uv run meta/robot/replay.py dump . 0 --out ep0.npz        # every value, joint and link of episode 0 (.npz or .json)
uv run meta/robot/replay.py links .                       # the URDF tree, floating bases, effector links
uv run meta/robot/replay.py info .                        # cameras, effectors, bases, joints, groups
python meta/robot/replay.py . --episodes 0                # the r4r/1 form (= check), still accepted
```

```python
from replay import Replay                     # meta/robot/replay.py
r = Replay("/path/to/dataset")                # or Replay("finerobotics/abc-130k", "datasets/abc-640x480")
r.cameras, r.effectors, r.links, r.joints, r.groups
r.episode(0)               # every r4r per-frame feature: replayed (FK) + stored (intrinsics, bases)
r.replayed(0)              # only the FK values: camera / ee poses, gripper, aperture, fingertips
r.stored(0)                # the published columns as stored
r.joint_positions(0)       # {joint: [T]}: map, lag, offsets, mimic (the old `state_aligned`)
r.link_pose(0, "left_link6")               # [T, 7] in the episode frame (matrix=True: [T, 4, 4])
r.link_poses(0)                            # every link
r.point(0, "left_link6", [0, 0, 0.12])     # a custom tracked point [T, 3] ([N, 3] offsets: [T, N, 3])
r.camera(0, "top")         # pose, matrix, intrinsics, distortion, lens, width, height, link
r.project(0, "top", r.point(0, "left_link6", [0, 0, 0.12]))   # pixels [T, N, 2], NaN behind
r.compare(0)               # per feature: m, rad, excess (/ tolerance), filled (see 'Compatibility')
```

`project` uses the lens model of section 'Per-frame features': `p = f · d(s) · (x, y)/r + c`,
`d(s) = s (1 + k1 s² + k2 s⁴ + k3 s⁶ + k4 s⁸)`, `s = r/z` (pinhole, `k4 = 0`) or
`s = atan2(r, z)` (fisheye), pixel centres at integers (`r4r.geometry.camera.project`, to 1e-9 px
in `tests/test_replay_api.py`).

## Compatibility

`format` names the meaning of the published values. **`r4r/1` grows only additively**: new
optional `meta/robot.json` keys, joint-map steps, `meta/episodes` columns and features, each
absent or null meaning "not used" (a reader ignores keys it does not know), and **a value an
earlier writer left NaN (unknown) may be given by a later one; a finite value never changes
meaning**. A change to a finite value's meaning, or a new required key, is a new format
(`r4r/2`), and the replayer then reads both. The replayer in a dataset is always the newest
`r4r/1` one; it reproduces every `r4r/1` dataset.

What `r4r/1` gained since 2026-11-19 (all optional, so older datasets replay unchanged):
`groups` (2026-11-19), `r4r/camera/<cam>/link_turns` (11-20), the joint map's `period` (11-20),
`squeeze` and `knots` (11-22), `r4r/joint/<joint>/origin` overrides, and the delivered features
`r4r/gripper.state` / `r4r/finger.angle` used through the ordinary joint map. Two NaN
refinements:

| since | value | before (stored NaN) | now |
|---|---|---|---|
| 2026-11-21 (`8d15c60c`) | every pose of an episode whose mobile base motion is unknown (`observation.base.pose` NaN in every frame) | NaN | in the base frame of each frame (base at the identity) |
| 2026-11-24 (`7d38e190`) | a parallel gripper's `gripper` / `aperture` on a frame where its device's tracking is lost | NaN | the opening with the device at its origin |

Additive keys since the unified replayer: `bases[].frame` (2026-11-24, section 'Frame
groups'): absent, one shared frame, which is what every earlier dataset means.

`compare` / `check` count a frame where the dataset stores NaN and the replay a value as
`filled`, not as an error, only in these two cases; any other NaN mismatch is an error. Five
replayer versions were published between 2026-11-19 and 11-24 (sha256 prefixes `5c1a845f29`,
`f00e0437e3`, `23a8353966`, `660e8c1312`, `e4a1883030`); they differ only by the additions and
refinements above, and every pushed root was re-checked with the current one (section 'Checked on',
2026-11-24).

## End effectors

The `ee` frame's axes mean the same for grippers and hands: **z** the approach direction (hand:
wrist → middle-finger knuckle), **y** the closing direction (hand: towards the thumb), **x**
`y × z`. Left and right frames are both proper rotations. Origin: the tool centre point between
the fingertips (gripper, tool), the palm centre (hand). Presets per gripper (body, TCP offset,
pads) are in `src/r4r/effectors.py`; a dataset's priors `ee` block overrides them.

`gripper` repeats the state's gripper information on purpose: raw states give it as 0–1,
percent, inverted ranges or encoder counts, `gripper` always as the opening in metres.

### Gripper opening: what the value means

- **From the recorded channel only.** `gripper` is the dataset's recorded gripper value through
  its joint map (`meta/robot.json` `joints`: sign, `from` → `to`, `clip`), the gripper joints'
  lag (`lag.joint_time_offsets`) and forward kinematics of the jaws, then
  `max((p_a − p_b) · y − closed, 0)`. r4r never replaces it by another estimate (an object's
  width, a video measurement).
- **Calibrated per dataset against the wrist views** (`experiments/gripper/`, 2026-11-19): the
  map's sign, its closed and open ends and the gripper's lag are checked against the jaws seen
  by a wrist camera rigid on the gripper's arm (SAM 3 jaw masks, ~10 episodes × ~20 frames
  spread over closed, open and grasp moments); a dataset whose drawn jaws did not follow
  the visible ones was fixed in its priors (`experiments/gripper-audit/CHANGED.md`; per-dataset
  table with vendor strokes and mm errors: `docs/production.md`, 'Gripper opening audit'). `0` means
  the recorded value at which the drawn jaws touch; the largest value is the description's
  stroke.
- **Grasps: the opening the channel says, not the object's width.** Many grippers record the
  commanded position (a leader arm, a teleoperation trigger, a binary open/close command: e.g.
  RoboTwin, AgileX Cobot Magic) or a motor position that keeps closing on the object: during a
  grasp `gripper` then reads below the jaws' real separation, often 0 (closed) while the jaws
  rest on the object, and the drawn jaws pass into it. This is not corrected: a model reads
  `gripper` as the gripper's command / closure, contact from the images. Values past contact
  (the jaws drawn through each other) read 0.
- **A binary command recovered (priors `gripper_recovery`, `r4r.gripper_recovery`).** A
  simulated dataset that records its gripper only as the open/close command (InternData-A1
  franka-5c46641bda) gets two features r4r computes from that command, published under their own
  names next to the delivered columns, which stay as delivered: `r4r/gripper.state` (the
  gripper's driven joints, rad: the simulator's velocity-limited close and first-order open,
  stopping at each grasp's stop read in the wrist view) and `r4r/gripper.action` (the next
  frame's `r4r/gripper.state`). `meta/robot.json` maps the gripper joints from
  `r4r/gripper.state`, so the jaws, `gripper`, `aperture` and fingertips follow it; the features'
  `info` names the method and its parameters.
- **A finger angle read in the wrist view (priors `finger_reading`, `r4r.finger_reading`).** A
  gripper whose motor reading leaves the fingers (Toyota HSR, airoa-moma-5k: the motor turns past
  contact while the fingers rest on the object; fast moves and blocked closes) gets one feature
  r4r computes, published under its own name: `r4r/finger.angle` (rad, the finger joint): the
  motor reading through a fitted curve (with the past-contact `squeeze`), replaced on frames where
  the wrist fisheye shows the fingers clearly elsewhere (dark-pixel match of the drawn fingers
  over the angle, pooled over ±2 frames; the read frames ship in the priors, so the replay is
  exact). `meta/robot.json` maps the finger joint from it.
- **Which channel.** A dataset's priors may say `gripper_source` (`measured`: the jaws'
  position, which stops at the object; `command`), exported as `meta/robot.json` effectors'
  `opening_source` (null: not known).
- **Per-episode check.** `r4r/ee/<arm>/gripper_view` (`r4r.checks.gripper_view`, when run on
  every episode; production runs it on a 1 % sample of every root with a calibrated wrist view,
  published as `meta/info.json` `r4r.gripper_view` only, `docs/production.md`):
  `mismatch` when, on the wrist view, the published opening differs from the visible jaws by
  more than max(15 mm, 20 % of the stroke) on at least 3 frames and 40 % of the readable ones
  (a frozen or inverted channel, a commanded close the jaws cannot reach), `ok`, `unreadable`
  (jaws out of view or not segmented), null when not checked; with it
  `r4r/ee/<arm>/aperture_reliable`: false for a channel fault or a `mismatch`, true for `ok`,
  null otherwise.

## Why this layout (LeRobot conventions)

- **Per-frame values are features.** LeRobot's only per-frame container is the data parquet,
  declared in `info.json` `features` with `dtype`, `shape`, `names`
  (`lerobot.datasets.dataset_tools.add_features` does the same: new columns, the source rows and
  episodes kept). Names follow LeRobot's dotted `observation.*` namespace
  (`observation.images.<cam>`, `observation.state`): `observation.camera.<cam>.*`,
  `observation.ee.<arm>.*`, `observation.base.*`; `names` list each component as for
  `observation.state`. `float32` as LeRobot's own vectors; shape `[1]` features are scalar
  columns, `[F, 3]` an `Array2D`, as LeRobot's `get_hf_features_from_features` reads them.
- **Per-episode values in `meta/episodes`**, slash-grouped like LeRobot's `data/…`,
  `videos/…`, `stats/…` columns; `LeRobotDatasetMetadata.episodes` loads them with the rest.
  LeRobot's loader drops `stats/*` columns only, so `r4r/*` columns are available to users.
- **`meta/stats.json` and `stats/<feature>/<stat>`** in LeRobot's keys (`min`, `max`, `mean`,
  `std`, `count`, `q01`, `q10`, `q50`, `q90`, `q99`), so normalisation works on the new
  features.
- **Video feature `info`** carries per-camera facts, as the delivery's `camera.*` keys already
  do.
- **Robot description.** LeRobot has no standard place for a URDF or for camera calibration
  (2026-11, lerobot 0.7: robot calibration is motor calibration under the user's cache, not in
  datasets; no camera intrinsics or extrinsics feature). The finerobotics delivery's
  `meta/robot.json` + `meta/robot/*.urdf` is the established convention for these datasets, so
  r4r follows it and replaces the model there. URDF (not MJCF) because it is what ROS, rerun,
  Isaac, pinocchio and the finerobotics viewer read.
- **Camera calibration** as per-frame `intrinsics` / `distortion` features in OpenCV's
  conventions (the most common in robot-learning datasets such as DROID's per-episode
  extrinsics), rather than a side file.
- **Provenance** under one `r4r` key of `info.json` (LeRobot ignores unknown keys).

## Producing it

```bash
r4r produce <dataset> out/                      # reconstruct + per-episode steps + checks
r4r merge   <dataset> out/ dest/                # dest/<dataset>: the full LeRobot v3 copy
r4r merge   <dataset> out/ dest/ --verify       # and replay every episode against it
```

`r4r merge` writes every delivered episode (failed ones with NaN r4r features) unless the
reconstruction covers a sample, which is then renumbered from 0 (`r4r/source_episode_index`).
Videos are linked, not copied (the files the episodes use). The merge needs every frame
(`reconstruct --stride 1`). On the Hub, `LeRobotDataset(repo_id)` needs the codebase-version tag
LeRobot's own `push_to_hub` sets: `hf upload <repo> <root> . --repo-type dataset`, then
`hf repos tag create <repo> v3.0 --repo-type dataset`.

## Checked on (2026-11-19)

`r4r produce --skip qa` then `r4r merge --verify` on samples spanning the format's cases
(`tests/test_export.py` replays every sample export and checks it loads with
`LeRobotDataset`; `tests/test_replay.py` checks the URDF against r4r's MuJoCo kinematics to
1e-12 on yam, hifi_umi, hy_embodied, rby1 and Kuavo). Replay: the published values against the
replayer from the written files; reconstruction: the published values against r4r's own
shards (float32 rounding of the shards, nothing else).

| dataset | case | episodes | replay (m or rad) | vs reconstruction (m / rad) |
|---|---|---|---|---|
| abc-130k/abc-640x480 | static bimanual arm, per-station top camera, one light-route episode (top solved per episode), per-station joint offsets, right base origin per episode | 0, 21, 30000 | max 1.1e-7 | 4.7e-8 / 1.3e-7 |
| hy-embodied | handheld UMI (two floating devices, no joints), cam_high rotation recorded per episode | 1214, 5100, 11597 | max 8.9e-8 | 6.2e-8 / 1.4e-7 |
| realomni-10kh | handheld UMI, two devices, cross-hand fit moving robot1 per frame (up to 9 cm, 21°) | 100, 5145, 14118 | max 8.9e-8 | 8.1e-8 / 2.8e-7 |
| airoa-moma-5k | mobile HSR (base from its odometry record), head mount per unit | 0, 5332, 6687 | max 8.4e-8 | 5.8e-8 / 1.5e-7 |
| robocoin/lane01-leju-kuavo | humanoid, per-episode arm joint offsets, hand joints on their own clock | 1, 1173, 1174 | max 9.4e-8 | 4.4e-8 / 1.4e-7 |
| molmobot/rby1-pick-10 | simulation, mobile, per-episode camera mounts and focals | 0, 100, 20000; and 0-299 | max 9.4e-8 | 1.7e-7 / 2.2e-7 |
| abc-130k/abc-848x480 (Hub trial, private `finerobotics/r4r-trial-abc-848x480`) | as abc-640, read back from the Hub | 0-4 | max 9.4e-8 | 4.9e-8 / 1.2e-7 |

**The cases beyond the samples** (2026-11-19, `tests/test_export.py` and one-off runs):

| case | dataset, episodes | replay max | vs reconstruction (m / rad) |
|---|---|---|---|
| `r4r correct` per episode (top_head turned 2.6-3.2°, GPU) | agibot-world/g1-cohort-04, 0-2 | 1.0e-7 | 1.3e-7 / 2.1e-7 |
| full solve with its own time offset (0.196 frames on top of 0.104) | abc-848x480, 4 | 9.4e-8 | 4.7e-8 / 1.3e-7 |
| full solve, no time offset freed | molmobot franka-pick-and-place-fps5, 3 | 6.0e-8 | — |
| priors groups with their own descriptions (three URDFs in one dataset) | actionnet: 0 (factory), 537 (hand12), 1928 (default) | 9.4e-8 | — |
| joints from an `r4r ik` side table (`observation.joints.ik.arm`) | open-x-embodiment/fractal20220817, 100, 2000 | 7.3e-8 | — |
| `--arm-mode shift` (a 1.4 cm shift injected into a shard) | abc-848x480, 1 (`test_arm_shift_correction_replays`) | < 1e-6 | — |

Float32 storage bounds the replay error at the stored value's rounding, `6e-8 · |x|`: under
1e-6 m within 16 m of the episode origin. The largest seen is GR00T r1-pro (BEHAVIOR, the base
drives about 16 m from its start): 9.8e-7 m.

### Coverage sweep: every passing or close dataset (2026-11-19)

`r4r produce --skip qa correct setup` then `r4r merge --verify` on 2 episodes of every passing or
close robot dataset of `docs/status.md` (wildcard families: 2 roots), and the UMI roots
(realomni, hifi-umi, hy-embodied, soft-yubi), on two login nodes (37 s per dataset on average).
Episodes from the dataset's episodes table when it has one, else at 1/3 and 2/3, among those
whose files the delivery holds. **109 of 109 export and replay**, every replayed value within
1e-6 of the published one, and every published value within 1e-4 of r4r's reconstruction (the
export's gate). The exports were deleted after the check.

| dataset | result | episodes | replay max | vs reconstruction (m / rad) | note |
|---|---|---|---|---|---|
| syngrasp-1b/syngrasp-1b | ok | 1640073 3280146 | 7.88e-08 | 5.7e-08 / 1.2e-07 |  |
| molmobot/franka-15.15 | ok | 491021 982043 | 7.3e-08 | 4.6e-08 / 8.4e-08 |  |
| fineart/fineart | ok | 0 | 9.42e-08 | 2.9e-08 / 1.2e-07 | first pick had no data file in the delivery subset; resampled |
| interndata-a1-sim/arx-lift-2 | ok | 78730 157460 | 8.94e-08 | 7.1e-08 / 1.5e-07 |  |
| airoa-moma-5k/airoa-moma-5k | ok | 394746 789493 | 9.42e-08 | 9.1e-08 / 1.9e-07 |  |
| interndata-m1/franka-robotiq | ok | 76388 152776 | 8.43e-08 | 5.7e-08 / 1.3e-07 |  |
| interndata-a1-sim/franka-5c46641bda | ok | 24362 48724 | 8.43e-08 | 6.0e-08 / 1.3e-07 |  |
| molmoact2-yam/bimanual-yam | ok | 10748 21497 | 8.94e-08 | 5.7e-08 / 1.3e-07 |  |
| openneodata/flexiv-rizon4 | ok | 6950 13900 | 8.43e-08 | 4.9e-08 / 1.2e-07 |  |
| robocasa365/datasets--mg | ok | 348 696 | 8.43e-08 | 8.1e-08 / 1.3e-07 | first pick had no data file in the delivery subset; resampled |
| droid/droid | ok | 31886 63772 | 8.43e-08 | 4.6e-08 / 1.4e-07 |  |
| groot-x-embodiment-sim/r1-pro--88b805276a6ee956 | ok | 935 1871 | 2.68e-07 | 5.9e-07 / 1.7e-07 |  |
| robocasa365/datasets--composite | ok | 70 140 | 2.6e-07 | 3.5e-07 / 1.5e-07 | first pick had no data file in the delivery subset; resampled |
| abc-130k/abc-848x480 | ok | 7063 14129 | 8.94e-08 | 4.5e-08 / 1.3e-07 |  |
| molmobot/rby1-open | ok | 15439 30878 | 8.43e-08 | 1.1e-07 / 1.3e-07 |  |
| robocoin/lane01-leju-kuavo | ok | 5965 11931 | 1.19e-07 | 1.7e-07 / 1.5e-07 |  |
| interndata-a1-sim/franka-b090d20bcf | ok | 15725 31451 | 8.43e-08 | 5.3e-08 / 9.9e-08 |  |
| robocoin/lane02-agilex-cobot-magic | ok | 5419 10838 | 8.94e-08 | 9.2e-08 / 1.5e-07 |  |
| axis/sim-sawyer-cohort-02 | ok | 4115 8231 | 0 | 0.0e+00 / 0.0e+00 |  |
| agibot-world/g2-cohort-01 | ok | 9715 19430 | 9.42e-08 | 1.3e-07 / 1.3e-07 |  |
| interndata-m1/franka-panda | ok | 5997 11988 | 7.88e-08 | 5.3e-08 / 9.9e-08 |  |
| groot-x-embodiment-sim/r1-pro--ad209c38c1c94dc0 | ok | 207 414 | 1.65e-07 | 3.7e-07 / 1.9e-07 |  |
| robomind2/agilex-5b28c0d50bec | ok | 7226 14452 | 8.94e-08 | 1.1e-07 / 1.1e-07 |  |
| handson/handson-physx-wuji1 | ok | 6000 12000 | 9.42e-08 | 1.0e-07 / 1.4e-07 |  |
| robocoin/lane104-agilex-cobot-magic | ok | 2845 5691 | 9.42e-08 | 1.1e-07 / 1.3e-07 |  |
| groot-x-embodiment-sim/r1-pro--98d25f0c2f943dd3 | ok | 150 301 | 1.42e-07 | 3.1e-07 / 2.3e-07 |  |
| groot-x-embodiment-sim/r1-pro--43c40c232369bf8f | ok | 157 315 | 1.76e-07 | 4.3e-07 / 1.8e-07 |  |
| groot-x-embodiment-sim/r1-pro--827ad90f08b8bddb | ok | 173 346 | 2.47e-07 | 4.9e-07 / 1.8e-07 |  |
| robomind/ur5e-real | ok | 8573 17147 | 3.15e-09 | 3.1e-09 / 0.0e+00 |  |
| kai0/task_a--advantage | ok | 2 5 | 8.94e-08 | 1.2e-07 / 1.3e-07 |  |
| rw-rl/r1lite-scan-item-to-bag | ok | 663 1326 | 8.94e-08 | 1.3e-07 / 1.5e-07 |  |
| agibot-world/g2-cohort-02 | ok | 4253 8506 | 8.43e-08 | 1.2e-07 / 1.5e-07 |  |
| kai0/task_a--dagger | ok | 2 5 | 8.43e-08 | 1.1e-07 / 1.5e-07 |  |
| groot-x-embodiment-sim/r1-pro--230e7b71e310bc33 | ok | 75 150 | 1.57e-07 | 4.0e-07 / 2.5e-07 |  |
| robocoin/lane108-galbot-g1 | ok | 784 1569 | 9.42e-08 | 1.2e-07 / 1.5e-07 |  |
| groot-x-embodiment-sim/panda-dex-rh | ok | 1000 2000 | 8.43e-08 | 6.5e-08 / 1.3e-07 |  |
| molmobot/rby1-pick-10 | ok | 14435 28870 | 9.42e-08 | 1.1e-07 / 1.3e-07 |  |
| groot-x-embodiment-sim/panda | ok | 1000 2000 | 8.43e-08 | 6.0e-08 / 1.1e-07 |  |
| groot-x-embodiment-sim/r1-pro--85fd50606b65dbe3 | ok | 133 266 | 9.31e-08 | 1.7e-07 / 1.6e-07 |  |
| robocoin/lane24-galbot-g1 | ok | 206 413 | 8.94e-08 | 6.6e-08 / 1.3e-07 |  |
| groot-x-embodiment-sim/r1-pro--0840d309ff8e7a2f | ok | 381 762 | 1.73e-07 | 4.0e-07 / 1.6e-07 |  |
| sharpadex/assemble_gears_on_base--season_POC22027_2026_04_30_23_19_01_train--lerobot_v3.0 | ok | 2 4 | 9.42e-08 | 1.1e-07 / 1.5e-07 |  |
| kai0/task_c--base | ok | 2 5 | 8.43e-08 | 1.2e-07 / 1.3e-07 |  |
| molmobot/rby1-pick-15.15 | ok | 7200 14400 | 8.43e-08 | 1.1e-07 / 1.4e-07 |  |
| robocoin/lane04-galbot-g1 | ok | 1817 3634 | 9.42e-08 | 9.9e-08 / 1.5e-07 |  |
| groot-x-embodiment-sim/r1-pro--765e6806b8efc6bf | ok | 133 266 | 2.29e-07 | 3.3e-07 / 2.0e-07 |  |
| axis/sim-panda-cohort-01 | ok | 154040 308080 | 8.43e-08 | 5.5e-08 / 1.3e-07 |  |
| abc-130k/abc-640x480 | ok | 23874 47751 | 9.42e-08 | 4.6e-08 / 1.6e-07 |  |
| kai0/task_a--base | ok | 2 5 | 8.94e-08 | 1.2e-07 / 1.3e-07 |  |
| groot-x-embodiment-sim/r1-pro--975e46f226578525 | ok | 74 148 | 5.28e-07 | 9.9e-07 / 2.2e-07 |  |
| groot-x-embodiment-sim/gr1-arms-and-waist-fourier-hands | ok | 80483 160966 | 9.42e-08 | 5.7e-08 / 1.5e-07 |  |
| humanoid-everyday/h1 | ok | 1628 3256 | 8.43e-08 | 4.9e-08 / 1.2e-07 |  |
| petaldex/petaldex | ok | 241 483 | 9.42e-08 | 7.7e-08 / 1.5e-07 |  |
| sharpadex/assemble_gears_on_base--season_POC22027_2026_04_30_15_04_50_train--lerobot_v3.0 | ok | 1 2 | 8.43e-08 | 1.1e-07 / 1.3e-07 |  |
| hy-embodied/hy-embodied | ok | 55959 142824 | 8.43e-08 | 6.2e-08 / 1.1e-07 |  |
| nvidia-kitchen-demos/panda-omron-mobile | ok | 19116 38233 | 8.94e-08 | 1.0e-07 / 1.3e-07 |  |
| interndata-a1-sim/agilex-split-aloha | ok | 67581 135163 | 8.43e-08 | 7.1e-08 / 1.3e-07 |  |
| molmobot/rby1-door-opening | ok | 26053 52106 | 8.43e-08 | 1.9e-07 / 1.7e-07 |  |
| openneodata/ur5e | ok | 10995 21991 | 8.43e-08 | 6.0e-08 / 1.2e-07 | first run: `--` in a source URDF comment (invalid XML); fixed |
| groot-x-embodiment-sim/panda-omron-base | ok | 25284 48184 | 8.43e-08 | 5.9e-08 / 1.5e-07 |  |
| robointer-droid/robointer-droid | ok | 31792 63585 | 8.43e-08 | 5.5e-08 / 9.4e-08 |  |
| actionnet/actionnet | ok | 1343 1436 | 9.42e-08 | 3.7e-08 / 1.5e-07 | first run: a group whose sampled episodes all failed; fixed |
| hiw-500/hiw-500 | ok | 8031 16062 | 9.42e-08 | 3.9e-08 / 1.4e-07 |  |
| robocoin/lane100-leju-kuavo-4 | ok | 5495 10990 | 8.43e-08 | 5.8e-08 / 1.4e-07 |  |
| groot-x-embodiment-sim/r1-pro--27a56b20e8901882 | ok | 436 872 | 5.32e-07 | 1.6e-06 / 1.8e-07 |  |
| realomni-10kh/realomni-10kh | ok | 225727 449258 | 8.94e-08 | 4.9e-08 / 2.4e-07 |  |
| robotwin-unified/robotwin_unified | ok | 16 33 | 8.43e-08 | 8.7e-08 / 1.0e-07 |  |
| robomind2/dual-franka-real-all-tasks | ok | 26172 52344 | 8.43e-08 | 1.1e-07 / 9.4e-08 |  |
| groot-x-embodiment-sim/r1-pro--2bfae587997bc55d | ok | 228 456 | 5.33e-07 | 1.9e-06 / 1.7e-07 |  |
| robobrain-x0/recordings--00--00011e9fbbfa3ddc | ok | 0 | 8.43e-08 | 9.5e-08 / 1.3e-07 |  |
| kai0/task_b--base | ok | 2 5 | 8.43e-08 | 1.0e-07 / 1.2e-07 |  |
| agibot-world/g1-cohort-04 | ok | 57004 114008 | 8.43e-08 | 1.3e-07 / 1.4e-07 |  |
| groot-x-embodiment-sim/r1-pro--3a20c4f8d6b2e140 | ok | 542 1084 | 5.29e-07 | 1.5e-06 / 1.6e-07 |  |
| groot-x-embodiment-sim/r1-pro--44da7833cafa08d9 | ok | 361 722 | 2.67e-07 | 6.1e-07 / 1.8e-07 |  |
| rw-rl/r1lite-tissue-box-replace | ok | 1337 2674 | 8.94e-08 | 9.7e-08 / 1.5e-07 |  |
| robomind/agilex-real | ok | 3299 6599 | 8.43e-08 | 9.4e-08 / 1.5e-07 |  |
| hifi-umi-2k/hifi-umi-2k | ok | 160686 321373 | 8.94e-08 | 6.3e-08 / 1.5e-07 |  |
| rw-rl/r1lite-plug-charger-to-power-strip | ok | 769 1538 | 8.43e-08 | 9.4e-08 / 1.1e-07 |  |
| robocoin/lane105-galbot-g1 | ok | 925 1850 | 9.42e-08 | 1.0e-07 / 1.5e-07 |  |
| robocoin/lane22-galbot-g1 | ok | 308 616 | 9.42e-08 | 5.9e-08 / 1.4e-07 |  |
| deco50/body35 | ok | 2366 4733 | 8.43e-08 | 5.9e-08 / 1.3e-07 |  |
| kai0/task_c--dagger | ok | 2 5 | 8.94e-08 | 1.0e-07 / 1.1e-07 |  |
| groot-x-embodiment-sim/r1-pro--b7b120a290d216f6 | ok | 112 225 | 2.67e-07 | 6.5e-07 / 1.8e-07 |  |
| fetchman/fetchman-data | ok | 111 222 | 8.43e-08 | 6.6e-08 / 1.5e-07 |  |
| xvla-soft-fold/xvla-soft-fold | ok | 514 1028 | 8.43e-08 | 1.1e-07 / 1.4e-07 |  |
| robocasa365/datasets--atomic | ok | 282 565 | 8.43e-08 | 1.2e-07 / 1.2e-07 |  |
| agibot-world/g2-cohort-03 | ok | 88 176 | 9.42e-08 | 1.2e-07 / 1.6e-07 |  |
| groot-x-embodiment-sim/r1-pro--39bd0a191b52dd3c | ok | 67 134 | 9.77e-07 | 2.7e-06 / 2.1e-07 |  |
| primebot-challenge/official_data--robot_data--full_task_batch1_train | ok | 2 5 | 9.42e-08 | 6.2e-08 / 1.5e-07 |  |
| molmobot/franka-pick-and-place-fps5 | ok | 529 1059 | 8.43e-08 | 6.0e-08 / 9.9e-08 |  |
| robobrain-x0/recordings--00--00004b1eac8604e8 | ok | 0 | 8.94e-08 | 1.1e-07 / 1.2e-07 |  |
| openneodata/arx5 | ok | 10664 21328 | 8.94e-08 | 5.3e-08 / 1.2e-07 |  |
| lingyu/fold_airplane_box | ok | 13 28 | 9.42e-08 | 4.7e-08 / 1.6e-07 |  |
| soft-yubi-100h/mid-train--almonds | ok | 9 19 | 8.43e-08 | 4.5e-08 / 2.2e-07 |  |
| galaxea-open-world/r1-lite | ok | 6850 13700 | 8.94e-08 | 1.2e-07 / 1.3e-07 |  |
| realsource-world/realsource-world | ok | 8737 17474 | 8.94e-08 | 8.3e-08 / 1.2e-07 |  |
| interndata-a1-sim/genie-1 | ok | 16879 33758 | 8.43e-08 | 1.1e-07 / 1.2e-07 |  |
| full-folding/full_folding | ok | 2 4 | 8.94e-08 | 4.3e-08 / 1.2e-07 |  |
| dreamdojo-gr1/whole-body | ok | 7381 14762 | 7.88e-08 | 5.1e-08 / 1.3e-07 |  |
| robocoin/lane102-galbot-g1 | ok | 1183 2367 | 9.42e-08 | 5.9e-08 / 1.5e-07 |  |
| trex/trex | ok | 1821 3642 | 9.42e-08 | 1.1e-07 / 1.3e-07 |  |
| rw-rl/r1lite-spray-bottle-head-install | ok | 1017 2035 | 8.94e-08 | 1.2e-07 / 1.3e-07 |  |
| rw-rl/r1lite-shelf-restock-from-cart | ok | 760 1520 | 9.42e-08 | 1.2e-07 / 1.3e-07 |  |
| groot-x-embodiment-sim/r1-pro--d2c0af162c8fd19e | ok | 91 182 | 1.64e-07 | 3.9e-07 / 2.0e-07 |  |
| groot-x-embodiment-sim/r1-pro--0613531d77bd3321 | ok | 75 150 | 9.72e-08 | 2.4e-07 / 1.8e-07 |  |
| kai0/task_b--dagger | ok | 2 5 | 8.43e-08 | 1.1e-07 / 1.4e-07 |  |
| dexmimicgen/transport | ok | 343 686 | 7.88e-08 | 1.1e-07 / 1.2e-07 |  |
| lingyu/fold_socks | ok | 50 111 | 9.42e-08 | 4.5e-08 / 1.4e-07 |  |
| soft-yubi-100h/mid-train--tea_red | ok | 12 24 | 8.43e-08 | 7.6e-08 / 1.8e-07 |  |

### Every pushed root with the unified replayer (2026-11-24)

Before the re-ship, the new `replay.py` ran on all 155 roots on the Hub that carried a
`meta/robot/replay.py` (153 production roots, `handson`, the private abc-848x480 trial), read
remotely (range requests, about 30 per root, 4,644 in all): `meta/robot.json` validated
against `schema.json`, as did the r4r features of `meta/info.json` and the sampled
`meta/episodes` rows; then two episodes per root (spread over the dataset, failed ones skipped,
309 episodes) were replayed against the stored values. **155 of 155 exact**: largest ratio to
the tolerance 0.25, largest difference 5.4e-7 m (GR00T r1-pro, far from the origin) and 1.1e-7
rad. No sampled frame needed the 'Compatibility' NaN fill; `tests/test_replay_api.py` covers it.
The roots had shipped five replayer versions. Re-ship (`jupiter/hf/reship_replay.py`,
2026-11-24): 111 roots in 31 metadata-only commits (`replay.py`, `schema.json`, the card's
'Forward kinematics (r4r)' section; `parent_commit`-guarded, `v3.0` moved where it was on main);
the 44 roots a production push, a root merge or a trial held were left for after their push.

**Size.** r4r adds 170-360 bytes per frame to the data parquet (15-135 % of the delivered data
parquet, which is small next to the videos), ~4.6 kB per episode to `meta/episodes` (300
episodes; per-episode statistics of the new features, replay parameters, the JSON record) and
the robot files once (0.02-31 MB: meshes).

**File layout for range reads.** Data files hold one row group per episode. `meta/episodes`
files are written by `src/r4r/episodes_parquet.py`, with the same rows and schema as before.
They use row groups of about 8 MB of the non-`stats/*` columns, a page index with 16 kB pages,
and min/max statistics only on the numeric non-stats columns. A reader that fetches one
episode (the viewer: hyparquet with `rowStart`/`rowEnd`) decodes only one row group, not the
whole file. On abc-640x480 (71,591 episodes) one episode went from 85 MB fetched and ~350 MB
decoded to 1-2 MB. The footer grew from 0.5 to 2.8 MB. Roots pushed before this layout are
rewritten with `jupiter/hf/relayout.py` (metadata only, one commit per root).
