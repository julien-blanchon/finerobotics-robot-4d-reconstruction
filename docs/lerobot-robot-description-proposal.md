# Proposal: a robot description in LeRobot datasets

A design note for a possible LeRobot pull request. It generalises what r4r publishes as format
`r4r/1` (`docs/output-spec.md`, schema `docs/r4r-schema.json`), which is already used by 150+
LeRobot v3 roots on the Hub, covering static arms, bimanual rigs, mobile manipulators, humanoids
and handheld UMI grippers.

## Motivation

A LeRobot v3 dataset records joint states and videos. It does not record what the joint states
mean geometrically: which URDF the state drives, how each column maps to a joint (sign, units,
encoder ranges, gripper percent), where the cameras sit, or what their intrinsics are. Every
consumer re-derives this from a robot driver or a paper, often inconsistently. That blocks:

- 3D supervision and evaluation: end-effector, fingertip and camera poses per frame, and points
  projected into the images (keypoints, tracks, 2D-3D consistency);
- cross-embodiment training, which needs one convention for poses and gripper openings;
- visualisation: rerun and the Hub viewer cannot draw the robot without a model and a joint map.

Motor calibration (`lerobot/calibration`) describes how to drive a motor, not the robot's
kinematics, and it lives in the user's cache, not in the dataset.

## Data model

A **robot description** is a URDF plus a JSON file binding it to the dataset:

1. **Joint map.** Each driven URDF joint takes column `index` of a per-frame feature
   (`observation.state` or any float feature): `q = sign · x`, optionally a linear range
   `from → to` (raw units → rad or m), then `clip`. Optional steps cover real recordings:
   `period` for low-rate columns repeated at video rate (interpolated monotonically), `play`
   for backlash, `knots` for a measured non-linear curve. Undriven joints are 0, and URDF
   `mimic` joints follow their source.
2. **Floating bases.** A link attached to `world` by a URDF `floating` joint takes its pose per
   frame from a `[7]` pose feature (`x y z qx qy qz qw`). This covers a mobile base's odometry
   and a handheld device's tracker with the same mechanism. A fixed base has no link. A base
   may name a **frame group** (`frame`): bases recorded in unrelated frames (two hand trackers
   each relative to its own start) get different groups. Everything under a base inherits its
   group, and a consumer never draws one group's bodies into another group's cameras; absent,
   one shared frame.
3. **Mounts.** Cameras and end effectors are rigid on a link (`world` for a static camera). A
   camera has a lens model (`pinhole`: OpenCV radial `k1 k2 k3`; `fisheye`: Kannala–Brandt
   `k1..k4`). An end effector has a TCP frame (`link_from_ee`: z approach, y closing), optional
   jaw pads (which give the opening) and named fingertip points.
4. **Per-episode calibration.** Values that change between episodes live in `meta/episodes`
   columns: a whole-frame state shift and a fractional time offset, per-joint offsets, each
   camera's link and placement (`link_from_camera`, optionally keyframed turns), each end
   effector's mount, and joint origin overrides (a re-placed arm). With a row of
   `meta/episodes`, the joint states and the URDF, every pose is a deterministic function.
5. **Groups.** A dataset that mixes robots keeps one description per group, and each episode
   names its group.

The **episode frame** is the robot base at the episode's first frame (REP-103), or the
tracker's world for handheld devices. Poses are `x y z qx qy qz qw` with `qw ≥ 0`. Cameras use
OpenCV axes, with pixel centres at integers.

The **derived per-frame values** are optional, ordinary float32 features: camera pose,
intrinsics and distortion, end-effector pose, gripper opening, aperture, fingertips, and base
poses. They are redundant with the description, which is the point: a reader that only wants
the numbers reads columns, and a reader that wants more (any link, any point) replays them.
NaN means unknown, never a guess.

## Where it lives in a v3 dataset

```text
meta/robot.json                 the description (format, urdf, joints, lag, bases, cameras,
                                effectors, groups)
meta/robot/<name>.urdf          the URDF, meshes under meta/robot/assets/
meta/robot/schema.json          the JSON Schema of robot.json and the columns below
meta/robot/replay.py            optional: a standalone replayer (numpy + pyarrow)
meta/episodes/*.parquet         + calibration columns (`<ns>/state_shift`, `<ns>/joint_offsets`,
                                `<ns>/camera/<cam>/link`, `<ns>/camera/<cam>/link_from_camera`, ...)
data/*.parquet                  + derived features (`observation.camera.<cam>.pose`, ...)
meta/info.json                  features declared as usual; video features gain `camera.*` info
```

Nothing existing changes meaning, and `LeRobotDataset` loads such a dataset today: the new
episode columns are kept by `LeRobotDatasetMetadata.episodes`, and the new features are ordinary
float features with statistics. For a LeRobot standard, the `r4r/` column prefix would become a
neutral one (for example `robot/`).

## API

A minimal reader in LeRobot (the r4r replayer is a working reference implementation of about
1,000 lines with no dependencies beyond numpy and pyarrow):

```python
from lerobot.datasets.robot_description import RobotReplay

r = RobotReplay(dataset)                 # or a root / repo id; reads meta/robot.json + URDF
r.cameras, r.effectors, r.links, r.joints
r.joint_positions(ep)                    # {joint: [T]} after map, lag, offsets, mimic
r.link_pose(ep, "wrist_link")            # [T, 7] in the episode frame
r.point(ep, "wrist_link", [0, 0, 0.1])   # a tracked point [T, 3]
r.camera(ep, "top")                      # pose, intrinsics, distortion, lens, size
r.project(ep, "top", points, frame="wrist_link")  # pixels [T, N, 2]; NaN behind the camera
                                         # or for points of another frame group
r.check(ep)                              # replay vs stored derived features
```

Writers need a mirror helper (`add_robot_description(dataset, urdf, joint_map, cameras, ...)`)
built on `dataset_tools.add_features` for the derived columns and on the episodes writer for the
calibration columns.

## Compatibility and versioning

- `format` is `"<name>/<major>"`. Within a major version, changes are additive only: optional
  keys, columns and features (absent or null means unused, and readers ignore unknown keys). A
  later writer may give a value that an earlier one left NaN, but never changes a finite value.
  A change of meaning is a new major version, which readers support side by side.
- The replay is exact to float32 storage: within `max(1e-6, 2.4e-7·|x|)` m or unit, and
  `1e-6` rad. A dataset can therefore be verified by anyone, and a writer can refuse to publish
  an episode that does not replay.
- r4r's history is an example. Five replayer revisions shipped in one week, and they added
  groups, keyframed camera turns, low-rate joints, curve steps and joint origin overrides, plus
  two NaN refinements. Today's replayer reproduces every published root, because those changes
  followed this rule.

## Examples

- Static bimanual arm (ABC-130k, YAM): `observation.state` → 14 joints with gripper ranges; a
  per-station `top` camera on `world`; wrist cameras on `link6`.
- Mobile manipulator (airoa-moma-5k, Toyota HSR): base pose from odometry
  (`observation.base.pose`, floating `base_footprint`); a head camera with a per-unit mount; a
  gripper finger from a curve (`knots`) with past-contact `squeeze`.
- Handheld UMI (RealOmni, HiFi-UMI): no robot base. Each device is a floating link driven by
  `observation.base.<hand>.pose`, its jaws ordinary URDF joints, and its fisheye camera rigid on
  the device.
- Mixed robots (ActionNet: GR1, GR2, factory): one URDF per group, chosen by an episode column.
- Low-rate gripper (AgiBot G1): `period: 12.5` frames, interpolated before the map.
