# r4r output format (LeRobot v3, format `r4r/1`)

What r4r publishes for a dataset: the delivered LeRobot v3 dataset, unchanged, with r4r's values
added the way LeRobot adds anything: **per-frame values are new features** (columns of
`data/chunk-*/file-*.parquet`, declared in `meta/info.json`), **per-episode values are new
columns of `meta/episodes/chunk-*/file-*.parquet`**, **per-dataset values are in
`meta/info.json`** (provenance, feature info) and **`meta/robot.json`** (the robot description
and its kinematics), and `meta/stats.json` covers every new feature. There is no side file.

From the published dataset alone (`observation.state`, the episodes table, `meta/robot.json`, the
URDF) anyone can replay r4r's forward kinematics exactly: `meta/robot/replay.py` (numpy only, a
copy of `src/r4r/replay.py`) reproduces every camera, end-effector, fingertip and gripper value
to float32 rounding (≤ 1e-6 m, ≤ 1e-6 rad).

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
  first frame (REP-103: x forward, y left, z up). On a static robot it is the base frame. For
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
| `observation.camera.<cam>.intrinsics` | [4] | `fx fy cx cy` | pixels of the delivered video |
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
| `r4r/route` | string | `fast` (held or recorded values), `light` (episode-scope unknowns solved on bursts of frames), `full` (whole rig), `failed` |
| `r4r/error` | string | why the episode failed (null otherwise) |
| `r4r/valid` | bool | false: the state does not drive the video (`sync`) or the arm state is frozen; true: both checks ran and passed; null: not checked |
| `r4r/sync_rho` | float64 | mean correlation of image change and state-predicted motion (`r4r check`) |
| `r4r/frozen` | bool | the recorded arm state never moves while the video does |
| `r4r/fit_flagged` | bool | the light route's fit check flagged the episode's records |
| `r4r/median_px` | float64 | the solve's or fit check's median reprojection error (px) |
| `r4r/camera/<cam>/source` | string | `recorded`, `held calibration`, `light solve`, `full solve`, `not calibrated`, `ignored` |
| `r4r/camera/<cam>/verdict` | string | the automatic QA verdict: `ok`, `flagged`, `nan` (below); null when no QA ran |
| `r4r/camera/<cam>/reasons` | list<string> | why `flagged`: `sync`, `frozen`, `fit`, `fallback`, `correct`, `check`, `qa`, `risk`, `tips` |
| `r4r/camera/<cam>/qa_px` | float64 | mask QA distance (px at 512 wide) |
| `r4r/camera/<cam>/risk` | float64 | probability of an error over 30 px at 512 (scene cameras) |
| `r4r/camera/<cam>/error_px` | float64 | `r4r check`'s estimated camera error (px at 512) |
| `r4r/record` | string | the episode's full r4r record as JSON (corrections with their evidence, cross-hand fit statistics, lost frames, setup keys): lossless, for audits |

**QA verdicts.** `nan`: the camera is NaN, or nothing judged it (a wrist view, a scene view
with no masked frame where a TCP is drawn). `flagged`: at least one rule fired; the columns stay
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

`format` changes only when a published feature or column changes meaning; `commit` is the r4r
checkout that wrote it (`+dirty` when it had changes); `priors_sha256` hashes the priors JSON and
episodes table it used.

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
meta/robot/replay.py         the replayer (numpy only)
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
     "from": [0.0012, 0.9997], "to": [-0.04695, 0.0], "clip": null, "play": null}
  ],
  "lag": {"state_shift": 0, "time_offset": 0.0, "joint_time_offsets": {}},
  "joint_offsets": {"left_joint2": 0.0123},
  "bases": [{"name": "base", "feature": "observation.base.pose", "link": null}],
  "cameras": {"top": {"video": "observation.images.top", "lens": "pinhole", "mount": "static"}},
  "effectors": {
    "left": {"type": "parallel", "link": "left_gripper", "link_from_ee": [0, 0, -0.1468, 0, 0, 0, 1],
             "pads": [{"link": "tip_left", "offset": [0, 0, 0]}, {"link": "tip_right", "offset": [0, 0, 0]}],
             "closed": 0.0, "fingertips": {}, "aperture": "gripper", "actuation": null}
  }
}
```

- **`joints`**: every URDF joint driven by the state, `q = σ x` or with a range
  `q = t0 + (σ x − s0)(t1 − t0)/(s1 − s0)`, then `play` (backlash: the joint follows only once
  more than `play/2` away, from the episode's first value), then `clip` (`[lo, hi]`). `x` is
  column `index` of `feature` (`observation.state`, or an `observation.joints.<name>` feature
  r4r adds; `feature` null: a joint only offset). Joints not listed stay at 0; URDF
  `mimic` joints follow their source (`q = multiplier · q_src + offset`, after offsets).
- **`lag`**: dataset values (the per-episode effective values are in `meta/episodes`).
  `joint_time_offsets`: a regular expression over joint names (full match) → frames added to
  `time_offset` for those joints (a hand on its own clock).
- **`joint_offsets`**: the dataset's fitted encoder offsets (the per-episode effective values,
  dataset plus episode, are `r4r/joint_offsets`).
- **`bases`**: the floating bases: `name`, the per-frame `feature`, and `link`, the URDF link
  attached to `world` by a `floating` joint (null: a fixed base, the feature is identity).
- **`cameras`**: per camera its video key, lens model and mount kind (its link and placement
  are per episode).
- **`groups`**: for a dataset mixing robots, per group the same keys (`urdf`, `joints`, `lag`,
  `joint_offsets`, `bases`, `cameras`, `effectors`), replacing the top level for the episodes
  whose `r4r/group` names it (`replay.description`); empty otherwise.
- **`effectors`**: per end effector the link, the dataset's `link_from_ee` (the per-episode one
  is in `meta/episodes`), jaw pad points (link + offset), `closed` (their signed distance along
  the ee y-axis when the jaws touch), named fingertip points (link + offset), what `aperture`
  is (`gripper`, `thumb-index`, none) and the copied `actuation` column.

## Kinematics: how the replay computes every value

For episode `e` with `T` frames, raw state `x` (`observation.state`, its own rows):

1. **Rows.** `r_t = clamp(t + state_shift, 0, T − 1)`.
2. **Map.** Per listed joint `q_j(t) = map_j(x[r_t, index_j])` (sign, range, `play`, `clip`).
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
   pose itself. Fingertips: `pose(link_t) · offset`. Gripper:
   `max((p_a − p_b) · y_t − closed, 0)`, `y_t` the ee y-axis with the dataset's
   `link_from_ee`, `p_a`, `p_b` the pad points. Aperture: the gripper, or
   `‖p_thumb − p_index‖`.

```bash
python meta/robot/replay.py /path/to/dataset --episodes 0 1 2      # max error per feature
```

```python
from replay import Replay           # meta/robot/replay.py, numpy + pyarrow only
r = Replay("/path/to/dataset")
values = r.episode(0)               # {"observation.camera.top.pose": [T, 7], ...}
q = r.joint_positions(0)            # [T, J] URDF joint values (the old `state_aligned`)
```

## End effectors

The `ee` frame's axes mean the same for grippers and hands: **z** the approach direction (hand:
wrist → middle-finger knuckle), **y** the closing direction (hand: towards the thumb), **x**
`y × z`. Left and right frames are both proper rotations. Origin: the tool centre point between
the fingertips (gripper, tool), the palm centre (hand). Presets per gripper (body, TCP offset,
pads) are in `src/r4r/effectors.py`; a dataset's priors `ee` block overrides them.

`gripper` repeats the state's gripper information on purpose: raw states give it as 0–1,
percent, inverted ranges or encoder counts, `gripper` always as the opening in metres.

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

**Size.** r4r adds 170-360 bytes per frame to the data parquet (15-135 % of the delivered data
parquet, which is small next to the videos), ~4.6 kB per episode to `meta/episodes` (300
episodes; per-episode statistics of the new features, replay parameters, the JSON record) and
the robot files once (0.02-31 MB: meshes).
