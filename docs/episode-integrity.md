# Episode integrity: what a corrupted episode is, and how r4r finds it

A **corrupted episode** is one whose delivered record does not describe what happened: a channel
that stopped updating, a value that cannot be physical, a video that belongs to another episode,
a table that disagrees with itself. The fault is in the delivery (often in the upstream
recording), not in r4r's reconstruction. Drawn as recorded, such an episode puts the robot, the
gripper or the cameras in the wrong place, and counted as calibrated hours it inflates the
result.

`r4r integrity` (`src/r4r/checks/integrity.py`) finds these faults per episode, cheaply: the data
parquet first (vectorised over a whole file), then `meta/episodes`, the video containers, and a
few decoded frames of sampled episodes. It needs no calibration and no reconstruction.

```bash
r4r integrity DATASET OUT                       # one process: scan + finalize
r4r integrity DATASET OUT --shard 0/4 --finalize no   # file shards (k mod n = i) ...
r4r integrity DATASET OUT --finalize only       # ... then the rules over all of them
r4r integrity DATASET OUT --checks PRODUCE_DIR  # also r4r check's sync / frozen (flags.parquet)
```

Output, per root `OUT/<family>/<dataset>/`: `integrity.parquet` (one row per episode of
`meta/episodes`: a boolean per check, `severity`, `reasons`, a few `metric/*` columns) and
`integrity.json` (counts, the root's baselines, layout notes, unreadable files, video-order
evidence).

## Severities and handling

| severity | meaning | handling in the export |
|---|---|---|
| `invalid` | the episode's state or video does not describe it | `r4r/valid` false; values still written (as recorded), the episode is listed |
| `nan` | a part of the record is wrong (a gripper channel, some frames) | those values NaN (gripper faults: gripper, aperture, fingertips; frames: the poses of those frames); the episode stays valid |
| `flag` | suspicious, or a fault whose effect is small or unknown | flag only, in `r4r/integrity/reasons` |

An episode's `severity` is its worst check. A check that did not run (no action, no tracked pose,
video not sampled) is null, not false.

## By design is not a fault

What most of a root's episodes do is by design. The rules compare each episode to its root's
**baselines** (`integrity.json` `baselines`: medians and shares over every scanned episode):

- a binary gripper (the root's channels sit on two rails): no `gripper_binary`;
- a gripper that never moves in most episodes (no gripper, suction, parked): no
  `gripper_constant`;
- a state recorded slower than the video, or a robot whose encoders read a still arm exactly
  (repeated rows in many episodes): `state_held` needs a run of 2 s, three times the root's
  median longest run and 1.5 times its 90th percentile;
- joints out of the description's limits in most episodes (a sign or zero convention): no
  `limits` (reported in the baselines);
- the root's own action lag (commands lead the state by 4 frames on DROID): `action_lag` and
  `gripper_lag` measure the departure from it;
- state columns NaN in most episodes (padding): left out of `nonfinite`;
- an exactly constant arm (parked: some encoders read a still joint exactly, abc-130k's YAM):
  `arm_stale` needs its action, or the video, to move; simulations: an idle robot is exactly
  constant, so `state_frozen` needs the action to move (on real robots a whole state exactly
  constant over an episode is a stale record).

- **systematic** faults: a check of severity `nan` or `flag` that fires on half a root's scanned
  episodes or more (`jump`, `pose_jump`, `state_held`, `gripper_*`, `action_lag`,
  `tracking_lost`, `nonfinite`, `limits`) is the dataset's own representation, not a per-episode
  fault: it is not flagged per episode and is listed in `integrity.json` `baselines.systematic`
  (with its share) for the dataset's record. Invalid faults are never systematic (RoboMIND
  ur5e-real has stale arms in 89 % of its episodes).

A dataset can also declare a check by design in its priors: `"integrity": {"ignore": ["check",
...], "notes": "why"}`.

## Files the local delivery does not hold

The local delivery (`/e/data1/.../delivery`) is a subset for many roots: some data or video
files listed in `meta/episodes` are not there. That is not a fault. An episode whose data file is
absent is not scanned (`scanned` false, every state check null); a video file that is absent
leaves `video_missing` and `video_truncated` null for its episodes (`video_absent` true) and is
counted in `integrity.json` (`video_files_absent`, `episodes_video_absent`). The Hub copies are
complete: run the scan there for the episodes the delivery lacks.

## The checks

Every rule leaves out the episode's first and last frame. Units after the joint map (rad, m).
Columns: the state feature (priors `state_feature`, else `meta/robot.json`), the joint map
(`meta/robot.json` + priors), the description's joint kinds and limits (MuJoCo-compiled), arms
and grippers from `r4r.effectors` (an arm is the chain from the root to its end effector, a
gripper channel the one state column driving its finger joints), tracked poses from the priors'
`floating` (else `<p>x/y/z` + `<p>qx..qw` or `<p>rot6d_0..5` names), the action when it is
numeric (joint-absolute when `r4r.data.lerobot.joint_action` says so or its names equal the
state's).

### Gripper channel

| check | rule | severity |
|---|---|---|
| `gripper_constant` | the channel exactly constant over the interior while (robots) its command moves by a tenth of the root's typical spread and the arm works (joint spread > 0.1 rad), or (handheld devices) the device travels (position std > 3 cm); in a root where under 15 % of the episodes' channels are constant. A robot gripper with no command, or one that only copies the state, is not judged: a resting or repositioning arm keeps its gripper still by design (robocoin lane04), and only the wrist view can tell (`r4r.checks.gripper_view`) | nan |
| `gripper_binary` | not following its action (best r ≤ 0.5, or no action) and railed: under 2 % of values more than 2 % of the root's range from both rails (the root's 1st-percentile minimum and 99th-percentile maximum, `meta/episodes` stats), each rail ≥ 2 %, in a root where under 20 % are railed | nan |
| `gripper_inverted` | Pearson r of state and action at lag 0 below −0.5, the root's median r above 0.5 | nan |
| `gripper_lag` | best lag (state after action, ±0.5 s at ~15 Hz) more than 5 frames from the root's median lag, with r > 0.5 there | flag |

RealOmni's rule (`r4r.checks.gripper`, priors `gripper_faults`, known rails 0 / 0.103) is the
special case the export already applies; `gripper_binary` and `gripper_constant` generalise it to
every root with a gripper channel.

### Arm joints

| check | rule | severity |
|---|---|---|
| `arm_stale` | an arm's joints exactly constant (spread 0) over the interior while its absolute action spreads > 0.01 (an action that copies the state is no evidence); or, real robots, every arm exactly constant while a gripper channel moves (RoboMIND ur5e-real: the arm moves in the video); or, real robots, every arm exactly constant while a sampled episode's first camera changes on ≥ half its frame pairs (> 2 grey levels, as `r4r.checks.frozen`). Constancy alone is not a fault: abc-130k's parked YAM arms read exactly constant | invalid |
| `state_held` | real robots: the longest run of exactly repeated state rows ≥ max(2 s, 3 × the root's median, 1.5 × its 90th percentile) | flag |
| `jump` | a spike of a non-finger joint (a step faster than 10 rad/s or 3 m/s and the next step back to within a quarter of it) or a teleport (a step over π/2 rad or 0.25 m in one frame); fast steps alone are not faults (teleoperated YAM arms reach 25 rad/s with their action) | nan |
| `jump_many` | spikes and teleports on more than 1 % of interior steps (and more than two) | invalid |
| `nonfinite` | NaN or inf in a state column the root does not pad | nan |
| `limits` | > 1 % of interior frames beyond the description's limits by max(0.1 rad or 2 cm, 5 % of the range), unless half the root is | flag |

### Whole state

| check | rule | severity |
|---|---|---|
| `state_frozen` | every state column exactly constant over the interior (simulations: while the action moves) | invalid |

### State against an absolute action

Only where the action is an absolute joint target, per non-finger joint whose action spreads more
than 0.05 rad (or m) in the episode, on a ~15 Hz series, with lags of ±8 steps:

| check | rule | severity |
|---|---|---|
| `action_sign` | a joint with r < −0.5 at lag 0 while the episode's median r over joints is > 0.5, in a root whose median r > 0.8 | flag |
| `action_lag` | the median best lag over joints more than 5 frames from the root's median | flag |
| `action_scale` | the median slope of state on action off the root's by more than ×2 | flag |
| `action_mismatch` | the median \|state − action\| over joints above max(5 × the root's 90th percentile, 0.05) | flag |

### Timestamps and lengths

| check | rule | severity |
|---|---|---|
| `timestamps_order` | a timestamp step < 0 inside the episode | invalid |
| `timestamps_gaps` | duplicate (step 0) or gapped (> 1.5 frames) steps on > 1 % of steps | flag |
| `fps_mismatch` | mean timestamp step off 1/fps by more than 5 % | flag |
| `index` | data rows ≠ `length`, `frame_index` not 0..L−1, `index` not contiguous from `dataset_from_index`, or no rows in its data file | invalid |
| `video_span` | a camera's `to − from` timestamp × fps off `length` by > 1.5 frames, unless by a whole factor k or 1/k (k ≥ 2, within 5 %: a segment at its own rate, every frame present, FineART's 3× timestamps; counted in `integrity.json` `video_own_rate`) | flag |

### Video

| check | rule | severity |
|---|---|---|
| `video_missing` | a camera has no segment in `meta/episodes`, or its file is empty or unreadable | invalid |
| `video_truncated` | the segment's end (`to_timestamp`, or the corrected start + span) past the file's duration by > 1.5 frames | invalid |
| `video_undecodable` | sampled: a frame at one of 6 interior moments or the last frame does not decode | invalid |
| `video_black` | sampled: half the frames of a camera with mean grey < 12 and std < 6 | invalid |
| `video_frozen` | sampled: the 6 interior frames of a camera all within 0.5 grey levels of each other (160 px wide) while every arm works (joint spread > 0.1 rad) or every handheld device travels (> 3 cm): a camera on a parked arm, or seeing a still scene, stays still by design (xrobotwin's blank wrist views) | invalid |
| `video_order` | the segment belongs to another episode: per video file, the order recovered from state continuity (`r4r.data.video_order.recover`) moves it, and the scene cuts at the boundaries confirm the recovered order (`cut_evidence`, gain ≥ 0.2); not flagged when the priors' `video_starts` already corrects it | invalid |
| `sync` | `r4r check`'s sync flag of a production run (`--checks`) | invalid |
| `frozen` | `r4r check`'s frozen row (arm still while the video moves) | invalid |

Sampled episodes: 16 random, plus up to 16 the state already flags (frozen, stale, duplicate,
span, order), up to 3 cameras each.

### Metadata and duplicates

| check | rule | severity |
|---|---|---|
| `data_unreadable` | the episode's data file cannot be read | invalid |
| `duplicate_data` | the episode's whole state (float32 bytes) identical to another episode's, a state that moves | flag |
| `duplicate_copy` | of a group of `duplicate_data` episodes, every one but the lowest index (verified as identical videos too on agibot g2-cohort-02, daimon ugripper-left, DROID) | flag (was invalid until 2026-11-19; `r4r/integrity/duplicate_of` names the original) |
| `duplicate_video` | two episodes name the same video segment (file and start) of a camera | flag |
| root: `meta_episode_index` | `meta/episodes` rows ≠ `total_episodes`, repeated or non-contiguous episode indices | in `integrity.json` |
| root: unreadable meta | `meta/info.json` or `meta/episodes` unreadable: the scan stops, the root is listed with the error | in the scan log |

### Tracked poses (UMI)

| check | rule | severity |
|---|---|---|
| `tracking_lost` | frames with a pose non-finite, an all-zero orientation, or its validity column false (on ≤ 50 %) | nan |
| `tracking_lost_most` | lost on more than half the frames | invalid |
| `pose_jump` | a step faster than 4 m/s or 6π rad/s between two tracked frames | nan |
| `gravity` | where the device records an accelerometer (RealOmni): the length of the mean of its unit gravity direction turned into the record's world frame by the tracked orientation (`R_t a_t / |a_t|`) under 0.5 over the episode: the tracked orientation does not hold gravity still (normal hands 0.95 median, 1st percentile 0.7; the flagged ones come in runs of consecutive episodes). The inter-hand angle is not usable (median 25°, no shared IMU calibration) | flag |

## Recommended handling, per fault

| fault | handling | why |
|---|---|---|
| `state_frozen`, `arm_stale`, `video_order`, `sync`, `frozen` | mark the episode invalid (`r4r/valid` false); keep its values, the record says why | the state does not describe the video: every drawn pose is wrong, not a few |
| `duplicate_copy` | flag, `r4r/integrity/duplicate_of` = the original (lowest index); `r4r/valid` unchanged (user decision 2026-11-19: nothing removed) | the same recording counted again (hours inflated, train/test leakage) |
| `index`, `timestamps_order`, `data_unreadable`, `video_missing`, `video_truncated`, `video_undecodable`, `video_black`, `video_frozen` | mark invalid | the episode's rows or frames cannot be aligned or are missing |
| `jump_many`, `tracking_lost_most` | mark invalid | most of the trajectory is unusable |
| `gripper_constant`, `gripper_binary`, `gripper_inverted` | NaN the hand's gripper, aperture and fingertips (finger joints' `r4r/joint_offsets` NaN, so the replayer agrees); the episode stays valid | the arm and camera are right, only the jaw opening is unknown |
| `jump`, `tracking_lost`, `pose_jump`, `nonfinite` | NaN the affected frames' values (handheld lost frames already are) | a few frames, the rest of the episode is right |
| `state_held`, `limits`, `gripper_lag`, `action_*`, `gravity`, `timestamps_gaps`, `fps_mismatch`, `video_span`, `duplicate_data` (the original), `duplicate_video` | flag only (`r4r/integrity/reasons`) | small or uncertain effect on the published values, or a property of the dataset to report |

## In the published dataset (r4r/1)

`meta/episodes` columns (`docs/output-spec.md`): `r4r/integrity/severity` (string,
null when nothing fired), `r4r/integrity/reasons` (list<string>, `check: detail`) and one
`r4r/integrity/<check>` bool per check (null: not checked). `r4r/valid` is false when the
severity is `invalid`. `r4r produce` runs the scan at finalize (`integrity_step`: the data files
holding the selected episodes, 8 sampled episodes' frames; `priors/production.json`
`"integrity": false` turns it off) into `integrity.parquet` beside `checks.parquet`, and
`r4r merge` / `python -m r4r.export` read it: the columns, the validity, and the gripper faults
written NaN (`r4r.merge.gripper_faults`, with the priors' own `gripper_faults` rule). Per-frame
NaN for `jump` / `nonfinite` frames is not written yet (flagged in the reasons).

## Source-fault removal (2026-11-24)

User rule (2026-11-24): an episode whose delivered record has a source fault is **removed** from
the published dataset, not only marked invalid, and every removal is logged with its reason.

- **Classes** (`r4r.checks.faults`, `VERSION` faults-1), from the published columns:
  `stale_state` (a: `arm_stale`, or `state_frozen` / `r4r/frozen` confirmed on the
  delivered video: the constant arm's own wrist camera changes), `missing_signal` (b:
  `nonfinite`, `tracking_lost_most`, `video_missing` / `truncated` / `undecodable` / `black`,
  `index`, `timestamps_order`, `data_unreadable`), `joint_jumps` (c: `jump_many`),
  `frozen_video` (d: `video_frozen`), `misplaced_video` (f: `video_order`), and the candidates
  never removed on the columns alone: `stale_candidate` (`state_frozen` or `r4r/frozen`), `jump_candidate` (`jump`
  alone: one or two spikes), `sync_candidate` (e: sync-flagged). Validation (sheets, precision)
  and the per-root audit: `experiments/production/SOURCE-FAULTS.md`.
- **Idle robot** (`idle_robot`, `r4r.checks.idle`; user decision 2026-11-24: uneventful episodes
  are removed, the 2026-11-22 `robot_idle` removals stay): the robot's own record (state
  columns: joints, grippers, base or tracked pose; not the action) moves by under 2 % of each
  column's root range within every 1-s window for at least 80 % of the episode, **and** its own
  views are still (median image change under 3 grey levels on every wrist or hand camera, every
  camera when none). The video condition rejects driving bases and states that do not record the
  arms (agibot g2, airoa). Audit and per-root plan: `experiments/production/SOURCE-FAULTS.md`.
  Single-frame spikes stay flagged, not removed (user, 2026-11-24).
- **Not faults** (never removed): an arm parked while the base drives (airoa, agibot g2 carts), umi-single's windowed
  `no fit`, sync flags from an idle arm's wrist view, the hiw-500 head check.
- **Removal** is the priors' `exclude` with `export_only` (the produce shard map is kept, a
  post-only re-export applies it) and its `reasons` `{class: [episodes]}`.
- **Removal in place on main** (no produce, no export; any published root, with or without
  r4r's columns): `python -m r4r.remove_episodes REPO PATH LIST --work DIR [--numbering
  source] [--workers N] --commit` (`src/r4r/remove_episodes.py`, its module doc): data rewritten
  and renumbered, video files cut (`r4r.video_cut`), `meta/episodes`, `info.json` and
  `stats.json` rebuilt, `r4r/source_episode_index` added or kept, the removed list appended
  (with `published_episode_index`, `evidence`, `removed_at`, `revision_before`), the SigLIP2
  sidecars remapped, the repo card's row, totals and "Removed episodes" table and
  `manifest.json` updated, the push layout gate, one guarded commit (+ the sidecars'
  `source_revision`), `v3.0` moved. Python Hub API only, one file at a time per worker: it
  runs as is in an HF job (`r4r_hf.py exec`). Tested on a fake Hub
  (`tests/test_remove_episodes.py`, LeRobot loads the result). Used 2026-11-26 for the idle
  episodes of robomind2 tienkung-humanoid-ab2e08a6b9ed and ark-mobile-91a835e9e63e.
- **Published**: `meta/r4r_removed_episodes.parquet` (`source_episode_index`, `length`,
  `fault_class`, `description`, `rule_notes`), `meta/info.json` `r4r.removed` (counts and hours
  per class) and the card section "Removed episodes (r4r)" (`r4r.removed`; the push keeps the
  root's existing card and replaces or appends only that section).
- **Log** (repo-tracked): `docs/removed-episodes.parquet`, one row per removed delivered episode
  of every root (dataset, source and published indices, class, evidence, rule date, status,
  detector), plus dataset-level rows (RoboMIND ur5e-real: stale arm state in 89 % of episodes,
  dropped); `docs/removed-episodes.csv` is its per-dataset, per-class summary. Rebuilt from the
  priors by `experiments/source-faults/tools/build_log.py`.

## Results (2026-11-19)

[`experiments/integrity/SCAN.md`](../experiments/integrity/SCAN.md): every in-scope root
(872 roots, 13.9 M episodes, 72,653 h), the per-root table, the worst roots, and the verification
(flagged and unflagged examples looked at per check, the false positives found and the rule
fixed for each). In short: duplicated recordings are the largest fault (46,867 later copies in 45
roots; agibot g2-cohort-02 75 %), then stale states (RoboMIND ur5e-real 89 %), gripper channel
faults (RealOmni 8.8 % of episodes), lost tracking and dead cameras.

What the state cannot see: a gripper channel decoupled from its jaws but following its own
command (realsource-world left), or a parked arm's channel reading closed while its jaws are open
(robocoin lane104 8034): only the wrist view tells (`r4r.checks.gripper_view`).
