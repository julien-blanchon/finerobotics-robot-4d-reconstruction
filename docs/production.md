# Production: every validated dataset, end to end, without manual work

Every passing or close dataset of [`docs/status.md`](status.md) (real and simulated), with the
automatic path that runs forward kinematics and every per-episode step over the whole dataset:
how each episode gets its cameras, what is computed per episode, what it costs, what is flagged
or written NaN instead of drawn wrong, and what still depends on a person. Built 2026-11-18 by
`experiments/production/` (`audit.py` from the priors and episodes tables, `prove.py` sample runs,
`redraw.py` click re-scores, `curated.py` records, `build.py` this file's tables). Records and
sample outputs: `/e/project1/reformo/blanchon1/archives/production-2026-11-18.tar.gz`.

**The rule.** Clicks calibrate a dataset once, or validate it. Nothing per episode, per file or
per session may need a click, a look or a choice: an episode either gets its cameras from an
automatic source (held, recorded, a key from a recorded field or an automatic clustering, a
per-episode solve or correction with a gate), or the camera is written NaN, or the episode is
recorded as failed with the reason, or it is flagged. Fits, gates and checks never use an
episode's first or last frame.

## The entry point: `r4r produce`

```bash
source jupiter/env.sh
# one process for the whole dataset (resumable: run it again after an interruption)
uv run --no-sync r4r produce agibot-world/datasets/g1-cohort-04 OUT --workers 3 --threads 4 \
    --gpu-run /e/scratch/reformo/blanchon1/r4r-cache/gpu-slots/gpu-run
# or one part per node (`--shard i/n`), then gather once every shard is written
uv run --no-sync r4r produce DATASET OUT --shard 0/2 --workers 3   # node A
uv run --no-sync r4r produce DATASET OUT --shard 1/2 --workers 3   # node B
uv run --no-sync r4r produce DATASET OUT --finalize only
# what it will do and the route counts, without running
uv run --no-sync r4r produce DATASET OUT --plan
```

On Hugging Face Jobs (sharded over jobs, data read from the finerobotics repos, outputs to a
private bucket): `jupiter/hf/r4r_hf.py`, section "Hugging Face Jobs" below.

`src/r4r/produce.py`. The route is the dataset's priors and episodes table; the per-episode steps
after the reconstruction come from [`priors/production.json`](../priors/production.json) (a
regular expression per dataset; no entry: the defaults). Nothing is chosen at run time.

| step | what | where it runs | config |
|---|---|---|---|
| setup | stages that fill what the route reads, for the episodes, files or setups never tried (`SETUP_STAGES`; Kuavo `arm_offsets`: per-episode arm offsets from DINO part maps, gated, ~15 CPU-s per episode, written into the episodes table with `offset_fit` / `offset_spread`); a stage that fails its gate records it and the value stays unapplied or NaN | CPU | `setup` |
| reconstruct | `r4r reconstruct --uncalibrated nan`: fast route (held or recorded), light route (episode-scope unknowns from bursts of frames, the fit check on recorded cameras); a camera its setup leaves uncalibrated is NaN; an episode whose robot is not calibrated fails with the reason | CPU | always |
| nan_cameras | cameras whose per-episode route is not validated, NaN in every episode | CPU | `nan_cameras` |
| crosshand | bimanual handheld records (RealOmni): the second hand placed relative to the first per episode and over time from each wrist camera's view of the other gripper (`r4r.crosshand`: distilled TorchScript segmenter, silhouette alignment, windowed robust fit of xyz + yaw); hands in separate worlds (iUMI, `placement: worlds`): `r4r.crossworld`, bearings of the other gripper's jaws and a robust piecewise-linear world-to-world curve; per episode `crosshand` in the shard record, `crosshand_flagged` / `crosshand_split_px` in `flags.parquet` | CPU | `crosshand` |
| correct | `r4r correct` per camera: per-episode rotation from the robot parts in the images, applied within its gate (6°, enough parts); classifier trained once under a lock (`train` episodes spread over the shards present) | GPU (DINO), via `--gpu-run` | `correct` |
| check | `r4r check` per shard: sync ρ per camera and the flag, the scene cameras' error estimate; `sync_windows` adds the windowed second stage on flagged episodes | CPU | default on real data |
| frozen | the frozen-state row of `r4r check` per shard: an arm state that never moves while the video does | CPU | default on real data |
| qa | the per-camera verdict and the mask QA (`r4r.checks.masks`): SAM 3 only on scene cameras without a `r4r check` estimate (`qa.masks`: `nocam` default, `none`, `all`); per such camera, 6 frames (never the first or last) where a TCP is drawn in view, masked by SAM 3 ("robot arm"; frames batched across the shard's episodes and cameras, decoded ahead of the GPU), scored against the robot drawn from the shard; `qa-<k>.parquet` rows and per episode `qa_px` / `qa_flagged` in `flags.parquet`; at finalize every camera of every episode gets a verdict, `ok` / `flagged` (with its reasons: `sync`, `frozen`, `fit`, `fallback`, `correct`, `check`, `qa`, `risk`, `tips`) / `unchecked` (posed, nothing judged it: wrist views) / `nan` (no pose) (`verdicts.parquet`, `flags.parquet` `qa_cameras`, `meta/episodes` `r4r/camera/<cam>/verdict`; [output spec](output-spec.md), [the detector and its error rates](#automatic-per-episode-error-detector-2026-11-18)) | GPU (SAM 3 env, `$R4R_SAM3_PYTHON`) via `--gpu-run`, CPU scoring | default on real data; `qa` in the config: `false`, or `{prompt, frames, flag_px, check_px, masks, risk, risk_p, tips, tip_px}`; `--skip qa` (the verdicts are still written, from the CPU rules) |
| finalize | `checks.parquet` (sync, camera and frozen rows; `r4r merge` marks flagged and frozen episodes not valid), `flags.parquet` (one row per episode), `production.json` (cost per episode and projection) | CPU | `--finalize` |
| groups | a dataset whose priors groups bring their own robot description (ActionNet hand12 / factory, 5b28 ARX) is written per group, `OUT/group-<name>/` (columns differ) | — | automatic |

- **Output** (`OUT/<family>/<dataset>/`): `shard-<k>.parquet` in the columns of
  [`docs/output-spec.md`](output-spec.md), `checks-<k>`/`frozen-<k>`/`qa-<k>.parquet` per shard (with the QA's `qa-frames-<k>.json` and `qa-masks-<k>.npz`),
  `produce-<i>-of-<n>.json` per process (CPU and GPU seconds per step), then the finalize files.
  Real datasets are those whose `meta/episodes` does not say simulated; simulated ones that do
  not say so are listed in the config without checks.
  `r4r merge DATASET OUT DEST` turns the shards into the published LeRobot dataset
  ([output spec](output-spec.md)).
- **`flags.parquet`**, per episode: `qa_cameras` (per camera `ok` / `flagged` / `unchecked` / `nan`, also in `verdicts.parquet` with the reasons), `qa_px` and `qa_flagged` (the mask QA, when it ran), `route`, `error` (failed, with the reason), `uncalibrated`
  (cameras NaN), `fit_flagged`, `sync_rho` / `sync_flagged`, `frozen`, `corrected` (corrections
  applied), `setup` (its keys) and `fallback`: the episode's key has no block in the priors (a new
  or unknown unit, station or session) or the table keys other episodes but not this one, so it
  took the dataset-level values.
- **Resumable:** a written shard, an episode already corrected, a shard's check or frozen file
  are skipped. **Shardable:** `--shard i/n` takes the shards `k mod n = i`; `--workers N` splits
  that part over N processes of `--threads` threads. GPU steps run batched per shard through
  `--gpu-run` (a free GPU slot) or in the process on `--device`.
- **First and last frames** are left out of every fit, gate and check
  (`r4r.data.episode.usable_steps`: light bursts, silhouette frames, check moments, sync windows,
  frozen check, part frames; and the station thumbnails, `data.setups.thumbnails`, frame 1).

## How each episode gets its key

| mechanism | datasets | an episode without a key |
|---|---|---|
| recorded field (`source/hsr_id`, `source/archive`, serial set, `robot_type`, per-episode extrinsics) | airoa-moma-5k, robomind ur5e-real, realsource-world, robobrain-x0, AgiBot G1, DROID | dataset-level values, listed as `fallback` |
| priors groups on recorded statistics (`observation.state/q99`, `max`) | robomind2 5b28 (Piper / ARX), actionnet | the dataset-level priors |
| upstream signature or source file (camera K, video file, root name, task name) | abc-130k, Kai0, LingYu, SharpaDex, actionnet t2 | NaN (a start-only camera) or `fallback` |
| clustering (`r4r stations` thumbnails, background match, DINO layout) | openneodata, molmoact2, fineart, 5b28, dual-franka, language-table, Kuavo standing / walking | NaN when the camera has only a start, else `fallback` |

The keys are computed once over every episode of the delivered dataset and stored in the
episodes table (`priors/<family>/<dataset>.episodes.parquet`); the audit counts, per dataset, the
episodes the table keys and what the others get (`experiments/production/audit.py`). No
episode is left in a state that needs a person: it is keyed, falls back to the dataset values
(flagged), is NaN, or fails with the reason.

## Why some cameras are uncalibrated (2026-11-19)

A camera is written NaN in an episode when nothing calibrates it there: blank rather than drawn
wrong. Asked from the unseen-episode report (`archives/report-2026-11-19-unseen/`), per camera of
the roots it named: the share of episodes (and hours) written NaN on main before this change, and
why, from the priors, the episodes tables and `priors/production.json` alone
(`experiments/production/nan_reasons.py`, no video read; the first reason that applies):

- **no setup key**: the camera is calibrated per setup, and the episode's setup was never
  identified (the keying tool left it unlabelled);
- **never fitted**: the episode's setup is keyed, but no station block calibrates it: the setup
  stage has not reached it yet, or no setup stage exists for it (`start only`: the setup has only
  the dataset's starting pose);
- **gate rejected**: a setup stage fitted it and its gate refused the result;
- **setup too small**: under the stage's `min_episodes` (two disjoint samples are needed);
- **no record**: the camera is recorded per episode and this episode's record is missing or was
  dropped as untrustworthy (DROID's repaired exteriors);
- **written NaN by config** (`nan_cameras`): the dataset-level camera failed its validation;
- **ignored**: a worn camera with no pose at all (no column is calibrated);
- **episode fails**: the robot itself is not placed (a walking base with no odometry), so every
  camera is NaN;
- **not a NaN**: the report's per-camera label `nan` was the QA *verdict*, which until now also
  meant "posed, but nothing judged it" (every wrist view). Those cameras were posed and drawn.
  The verdict is now `unchecked` for them; `nan` means no pose only.

| root | camera | NaN on main: episodes (share), h | why | now |
|---|---|---|---|---|
| openneodata/ur5e | third_view | 32,715 (99.2 %), 688 h | never fitted: 1,205 setups, 2 calibrated; no automatic per-setup route (silhouette 0-1 of 30 setups under four gripper models: close-up views of the gripper alone do not pin the camera, `ur__ur5e.md`) | NaN (below) |
| openneodata/ur5e | left_wrist_view | 100 %, 692 h | ignored: mount never pinned | ignored |
| openneodata/flexiv-rizon4 | third_view | 20,407 (97.9 %), 410 h | never fitted: 624 setups, 1 clicked; no setup stage | NaN (below) |
| openneodata/flexiv-rizon4 | left_wrist_view | 100 %, 412 h | ignored | ignored |
| openneodata/arx5 | third_view | 20,035 (62.6 %), 445 h -> 4,571 (14.3 %), ~94 h (oneo5, 2026-11-21) | 227 round-3/6 first-sample fits that passed IoU >= 0.5 / precision >= 0.7 but not the scatter or second-sample gate are now written (14,626 episodes, ~302 h; fresh checked clicks 5.5 px median, n 64 on 48 setups, 2 setups over 30 px). Left NaN: 75 setups failing IoU/precision (~72 h), 541 setups under 10 episodes (1,096 episodes, ~27 h), focal unknown 439 | per setup in production (stage configured) |
| robomind2/dual-franka-real-all-tasks | camera_right | 63,413 (80.8 %), 138 h | never fitted 54,155 (21 of 28 DINO-layout keys), start only 6,610, no setup key 2,648 | per episode (below) |
| robomind2/dual-franka-real-all-tasks | camera_left | 28,573 (36.4 %), 42 h | no setup key 28,056 (thumbnail labeller left them unlabelled), never fitted 517 | per episode (below) |
| robomind2/agilex-5b28c0d50bec | camera_front | 3,827 (17.7 %), 60 h | ARX group 2,493 (38 h): its arm model is not validated, no camera for the group; stations with only a start 1,334 (21 h) | NaN |
| droid/droid, robointer-droid | exterior_1_left / exterior_2_left | 9,848 (10.3 %) / 7,813 (8.2 %), 51 / 44 h each | no record: missing upstream or dropped by `repair_exteriors.py` as untrustworthy | per episode (below) |
| robointer-droid | wrist_left (ep 75033) | 0 | not a NaN: the QA verdict label | `unchecked` |
| hifi-umi-2k | head_main, head_main_stereo_right | 100 %, 2,137 h | ignored: a head-worn camera, moving within the episode, no pose recorded (not a static camera: a per-episode fit does not apply; it would need a per-frame solve from the two tracked grippers) | ignored |
| hifi-umi-2k | four hand fisheyes (ep 301589) | 0 | not a NaN: the QA verdict label | `unchecked` |
| kai0/task_a--base, --advantage | top_head | 488 (16.0 %), 4.8 h each | gate rejected 448 (files whose pooled fit failed IoU / precision / scatter), file never tried 40 (the stage tries it in production) | NaN where the gate refuses |
| kai0/task_a--dagger | top_head | 489 (14.1 %), 3.3 h | as task_a | as task_a |
| kai0/task_b--base, task_c--base | top_head | 99.3 % / 99.0 %, 42 / 60 h | no setup stage: the arm model is off (36.7 / 60.8 px on fresh files whatever the camera), so a camera fit cannot be validated | NaN (needs the ARX X5 arm model first) |
| robocoin/lane02-agilex-cobot-magic | cam_high_rgb | 3,922 (24.1 %), 26 h | setup too small 1,825 (294 setups under 13 episodes), start only 2,097 (27 setups with no fit and setups the stage has not reached) | NaN for the small setups |
| robocoin/lane04-galbot-g1 | cam_high_rgb | 100 %, 48 h | a head camera (on the head link, not a scene camera); no single mount fits (errors change sign between episodes, 22.9 px on 7 fresh clicks) | per episode (`episode_mount`, 'Galbot G1 head camera per episode'): about 37 % kept, the rest NaN; **held** for the false-accept rate |
| robocoin/lane108-galbot-g1 | cam_front_head_rgb | 100 %, 16 h | as lane04 | as lane04 |
| robocoin/lane24-galbot-g1 | cam_front_head_rgb | 100 %, 2 h | as lane04 | NaN: the stage kept 0 of 16 fresh episodes |
| robocoin/lane105-galbot-g1 | head pair | 50.9 px off with lane102's lens | another camera than lane102's (focal 165, k1 -0.05) | per episode as lane04; **held** with it |
| robocoin/lane102-galbot-g1, lane22-galbot-g1 | head pair | held mount 31.6 px on fresh clicks | the head moves between episodes | per episode: 70 % kept, 12.5 px on 45 fresh clicks, but 4 of 27 accepted episodes over 30 px: **held** (the user's bar is 1 in 20), NaN |
| robocoin/lane102-galbot-g1 | wrists | 0 | not a NaN: the QA verdict label | `unchecked` |
| robocoin/lane100-leju-kuavo-4 | all three (eps 4177, 5110) | 1,912 (11.6 %), 27 h | episode fails: walking, the base frees per frame and no IMU is recorded (no legged odometry) | **fixed**: base-frame route |
| full-folding/full_folding | base | per background session (episodes table `bg_session`, 2026-11-23) | no posed or background-matched session (188 episodes, 3.39 h, 3.3 %) | NaN |

**Closing the gaps (2026-11-19, `experiments/cams/`).** The `episode_silhouette` stage now
serves any static camera re-placed between setups (options above): per episode, SAM 3 masks of 10
frames (never within 30 frames of either end), a silhouette fit with the focal held, seeded from
every calibrated pose of that camera, and two gates: the silhouette loss, then `r4r check`'s
camera estimate on the episode reconstructed with the new pose, at most 20 px at 512 px wide.
It runs only where the route leaves the camera NaN (`uncovered`); a held setup or record is never
replaced. Gates set on calibrated episodes first (`experiments/cams/calib.py`: each episode fitted
with its own setup's pose left out of the seeds, compared with that setup's validated camera),
then a pilot on never-used uncovered episodes, then blind clicks on the pilot's kept episodes
(`r4r.viz.reader` two-pass reading, a second reader's check, `experiments/cams/score.py`: each
click against the nearest drawn jaw tip of either arm, px at 512).

| root, camera | calibration (leave-setup-out) | pilot: kept / uncovered episodes | NaN on main -> projected | fresh checked clicks (never-used episodes) |
|---|---|---|---|---|
| dual-franka camera_right | 20 episodes of 7 stations: 5.3-11.5 px from the station camera, loss 0.9-1.9 | 27 / 40 (4 more refused by the check gate) | 80.8 % -> ~26 % of episodes | 11.8 px median, p90 28.2 (n 18, 11 episodes) |
| dual-franka camera_left | 14 episodes of 10 stations: 4-12 px at loss <= 1.3, up to 29 px above (setup A left out has no near seed) | 19 / 29 (4 refused by the check gate) | 36.4 % -> ~12 % | 6.7 px, p90 16.4 (n 15, 10 episodes) |
| dual-franka, both | | | | **7.1 px median, p90 20.6, > 30 px 6 % (n 33, 21 episodes)** |
| droid exterior_1 / exterior_2 (no record) | 24 recorded episodes, own record left out of 328 seeds: 2.6-13 px from the record at loss <= 1.4, but 26-32 px on two: the loss alone does not separate (records themselves are cm off) | 59 / 154 camera-episodes (38 %); the check gate refused 57 that passed the loss gate (estimates 23-240 px) | exterior_1 10.3 % -> ~6 %, exterior_2 8.2 % -> ~5 % | **12.7 px median, p90 34.2, > 30 px 11 % (n 35, 25 episodes)**; the recorded exteriors: 6.5 px |
| robointer-droid | same videos and route as DROID (its own table) | not piloted separately | as DROID | as DROID |
| openneodata ur5e third_view (piloted, **not written**) | 2 calibrated setups only | 10 / 30 | — | 26.8 px median, 43 % > 30 px (n 7). Then per setup with look-at starts and the scene focal (490 px): 5 of 40 setups kept, 29.3 px median, 43 % > 30 px (n 21): not the focal (below) |

Before the wide search (`wide`: 3,000 candidates up to ~0.5 m and 30° around the seeds, screened),
camera_right kept 11 of 40: half the uncovered setups put the camera much nearer the arm than any
calibrated station, out of reach of starts jittered by 5 cm and 5°.

**Not closed, and why.**
- **openneodata ur5e / flexiv third_view (1,100 h):** no calibrated pose near most setups (2 and 1
  calibrated setups) and the views are close-ups of the gripper alone; the per-setup silhouette
  passed 0-1 of 30 setups under four gripper models (`ur__ur5e.md`). **Second attempt
  (2026-11-19, oneo3v), not written:** the camera model is named nowhere (card, paper, upstream
  meta, repos); scene vanishing points give one focal for ur5e, flexiv and arx5, **~490 px at
  512** (ur5e 490, 90 % interval 490-500; the priors held 362 and 662). The focal is not the
  failure: silhouette losses are flat in it. A per-setup route that needs no calibrated seed
  (`episode_silhouette` with `per_setup`, `lookat` starts, two of up to three episodes agreeing
  within 8 px, loss and `r4r check` gates) keeps 5 of 40 fresh ur5e setups and 2 of 40 flexiv, and
  fresh checked clicks on agreeing setups are **29.3 px median, 43 % over 30 px (n 21)**, with
  false accepts the gates miss (auto-31954: agreement 4.5 px, check 5.8 px, clicks 48-70 px).
  Both episodes of a setup show the same gripper-only view, so they agree on the same wrong
  camera. Needs a third-view-accurate gripper outline or fingertip keypoints (`ur__ur5e.md`,
  'Third view: camera, focal and a per-setup route without seeds').
- **openneodata arx5 third_view:** the per-setup stage is configured and runs in production; its
  right arm base is placed per setup (`free_body`), which `episode_silhouette` does not fit. Left
  as is.
- **kai0 task_b / task_c base top_head:** the arm model is off (37-61 px whatever the camera); a
  camera fit cannot be validated until the ARX X5 model is fixed.
- **robocoin lane04 / lane108 head:** a camera on the head link, not a scene camera: its error
  changes sign between episodes (per-episode head motion or a gripper timing issue), so it would
  need a per-episode mount correction (as `r4r correct` does for AgiBot's head), not a static fit.
- **robomind2 5b28 ARX group camera_front:** the ARX arm model of that group is not validated.
- **hifi-umi head cameras:** worn on the head and moving within the episode: no static fit
  applies.
- **full_folding base:** per background session since 2026-11-23: the camera does not move within a
  session (sub-pixel match of consecutive episodes' median frames), so every episode takes its session's
  consensus pose (`experiments/ff-base-r9/sessions.py`; 12.8 px at 512 on 61 fresh clicks). The 188
  episodes in sessions with no fit and no background match stay NaN.

**lane100 walking (episodes 4177, 5110, and the other 1,910).** They failed because the walking
station freed the base per frame and lane100 records no IMU, so its legged odometry cannot run.
Every camera and both arms hang on `base_link`, so the head and wrist views of the arms do not
depend on the unknown base motion. The walking station now sets `base_pose: false`: the episode is
produced in the base frame at every frame (cameras, end effectors posed), `observation.base.pose`
NaN; `arm_offsets` fits walking episodes too (as lane01's, where 93.7 % pass). 4177 and 5110 now
reconstruct (fast route) and `r4r merge --verify` replays them (max 9.4e-8).
Fresh checked head-view fingertip clicks on 24 never-used walking episodes (all 24 fast, offsets
applied on 24): **23.3 px median, > 30 px 33 % (n 9, 8 episodes)**; standing lane100 is 15.7 px
(> 30 px 32 %, n 59). Only 9 of 45 targets were readable (walking hands are mostly a blur at the
frame's lower edge), so this is a small sample; the head and arm model are the standing ones.

**Cost** (measured on jpbl-s01-04, loaded node; HF at cpu-upgrade $0.03/h for 8 vCPU with the
cluster-to-HF factor 1.6, SAM 3 masks at 1008 px on rtx-pro-6000 at $18 per million frames, 'SAM 3
engine' above). Per camera-episode the stage tried: SAM 3 masks of 10 frames ~1.0 GPU-s (GH200,
model load amortised over 40), the fit 2.4 GPU-s on the GPU or 60-80 s wall at 4 threads on the CPU
(~300 CPU-s; the wide search adds little), the confirm reconstruction and check 24 CPU-s (dual-franka,
light-route cameras) / 4.8 CPU-s (DROID) per episode the loss gate kept. On HF: masks $0.18, CPU fit
~$0.50, confirm ~$0.04: **~$0.72 per 1,000 camera-episodes** (fits on cpu-upgrade are cheaper than
on a GPU flavour: ~$2.3 per 1,000 at 3 s on rtx-pro-6000). Projection over the uncovered
camera-episodes, each tried once: dual-franka 92,000 -> **~$66**, DROID 17,700 and robointer-droid
17,600 -> **~$25** (robointer could take DROID's fits through its episode map: ~$12 less); lane100
walking: `arm_offsets` 11.4 CPU-s per episode, 1,912 episodes -> 6 CPU-h, **~$0.04**. Halving the fit's
steps (150 -> 75) would roughly halve the CPU part; not measured for accuracy.

**Cost cut and reliability (2026-11-19, camopt lane, `experiments/camopt/`).** Profiled first
(`profile_fit.py`, dual-franka camera_right, 24 starts, 3,000 wide candidates, 4 threads, same node
and load): **65.9 s per fit**, of which the nearest-drawn-point search of the recall term (`cdist`,
forward and backward over 24 starts x 10 frames x 150 mask pixels x 1,838 points) was ~60 % and the
wide screening 16 s. The search now runs without gradients (the minimum's gradient is its argument's;
float64, a float32 search lost precision at convergence): **42.8 s, same loss** (1.089 / 1.088).
Refreshing the nearest points only every 3 or 5 steps saved little more and moved some fits by 5-17 px
(not used); fewer steps raised the loss (not used); a GPU fit costs more than cpu-upgrade (the lane's
earlier number).

- **dual-franka** (`robomind2/dual-franka-real-all-tasks`, camera_left / camera_right). Per setup
  instead of per episode: the uncovered camera-episodes (63,413 right, 28,573 left) fall in **456
  task-date setups** (331 / 125, median 195 / 221 episodes, 2 with no key); per setup 3 probes
  (fitted, kept when two agree within 25 px), every other episode a member scored on 3 masked
  frames at the probes' candidates (no fit), then the check gate. Pilots on HF (`dfp-fit2`: 60
  uncovered setups, 316 camera-episodes; `dft-fit2`: 32 setups whose station is calibrated, the
  station removed, 162 camera-episodes): **47 of 60 setups get two agreeing probes**; kept 89 of 114
  left, 183 of 202 right. Measured per row (one vCPU): probe fit 299 s + check 58 s, member 0.5 s +
  check 61 s. Against the removed stations: right **7.8 px median, 0 of 48 over 30 px**; left 14.8 px,
  6 of 27 over 30 px, but the clicks show the station is what is off there (setup 0620: station
  18-39 px from the fits, the fits 6-12 px on clicks). Fresh checked clicks on kept camera-episodes
  (two blind readings, an independent check; 57 clicks, 57 episodes, all members): **9.2 px
  median, > 30 px 7 of 57 (12 %)**. The misses are of two kinds: a setup whose probes split into
  two poses (0510 right: two probes at one pose, one 0.47 m away, all kept; a member took the far
  one, 53 px) or spread loosely (0522 right, 15 cm: 38 and 80 px); and a member of a tight setup
  (probes within 1.6 cm) off by 48-130 px (0424 left 53656, 0617 left 69554), most likely the
  camera moved within the day. Neither the member's verify loss (1.05-1.9, as the good ones) nor
  its check (5-25 px) separates them. Stricter gates offline (`pilot_log.py`: agree 10-15 px,
  check 20, verify 2; plus probes within 5 or 3 cm of their median): at best **1 of 25 over 30 px
  (4 %) at 44 % of the kept clicks** (agree 10, check 20, verify 2, probes within 5 cm). That meets
  the user's bar (at most 1 in 20 accepted over 30 px) only there and only on 25 clicks (one more
  miss fails it), and the lane's 2 % target is not shown. **No-go for now**: the per-setup route
  stays off (`production.json` keeps the per-episode route, also not run); what it needs is a
  member-level detector of a moved camera, or that tightest setting validated on more clicks.
  **Validated at the tightest setting (2026-11-20, `camval`): go.** `probe_spread` (new): a setup
  is placed only when at least two probes are kept, every kept probe is a candidate (agrees with
  another within `agree_px`) and their camera positions lie within 5 cm of their median; else its
  probes are refused again and its members stay NaN. With agree 10 px, check 20 px, verify 2.0,
  on 80 fresh setups never used before (`dfv`: 40 per camera, 4 random members each; probes are
  the stage's), run on the login node (the HF run timed out, then the budget closed): the
  members' episodes touched 76 camera_right and 46 camera_left setups; **44 and 21 placed**,
  holding 61 % and 47 % of those setups' uncovered episodes; inside placed setups 170 of 182 and
  69 of 88 members kept (~57 % and ~37 % of the uncovered camera-episodes get a pose). Fresh
  checked clicks on kept members (two blind readings, an independent check): **96 clicks, 96
  camera-episodes, 7.2 px median, p90 13.3, 1 over 30 px (31.0 px, 1 %)**; camera_left 37
  clicks, 6.5 px, 1 over; camera_right 59, 8.7 px, none over (max 23.4). The stages are on in
  `production.json`. Cost at most the per-setup estimate above (~$11.6; refused setups skip
  their member checks). A worker crashed reading the episodes table while another replaced it
  (`Couldn't deserialize thrift`); unlocked reads now retry (`read_episodes`). Overlays and click
  sets: `/tmp/blanchon1/ovn/dfv/overlays`, `checked_a.json`, `checked_b.json`, `scores_*.json`.
  **Cost cut (2026-11-21, `dfcost`).** Pilot `pilot-df-f2` (HF, 61 episodes of setup 0630
  produced in 6 h, ~$2.95 per 1k) spent setup 9,386 s, reconstruct 5,327 s and check 2,159 s
  per shard. Profiled locally (jpbl-s01-04, 20 episodes of 0630, 4 threads), the waste was:
  every placed member was reconstructed and checked again inside the stage per camera (~31 s
  each), with the light solve; the fit check then flagged 19 of 20 episodes (the held front and
  top priors make the pairs look off) and freed the placed side cameras into the light solve;
  the probe fits' seeds included the poses the stage had already written, so two jobs fitting
  one setup could differ; consecutive shards went to different jobs (each setup's probes were
  fitted in 3.2 jobs on average over the root); one fit thread per worker on 8 vCPU. Changes:
  - `hold_record` (camera priors): dual-franka's side cameras are held at the stage's pose (no
    fit check, no light refinement); the stage's check gate is on that held pose.
  - The stage's check reconstructs only its camera when it is held (no decode, no light solve)
    and checks that camera alone: ~2.5 s per member and camera instead of ~31.
  - Seeds leave out the stage's own poses (deterministic per setup); within a job, a setup's
    probes are fitted by one worker (a byte-range lock per setup; a setup another worker holds
    is put off to the end), the others read its outcome.
  - `experiments/camopt/job_order.py`: the launch's episode list, ordered by setup and permuted
    so that each job's shards are one contiguous run: 29 of 429 setups on two jobs (the job
    boundaries), none on more.
  - 8 workers x 1 thread per cpu-upgrade job.
  **Same cameras.** Against main on setups 0630 (20 episodes) and 0416 / 0604 (8): the same probes, losses, candidates and
  keep/refuse decisions on every row; the written poses are identical except one 0416 left
  setup (5.8 mm: main's seeds there held a pose placed earlier in the run). The produced side cameras
  are the stage's pose instead of its light refinement (up to 1.6 cm away on 0630), and the
  front / top light solve moves up to 1.1 cm without the side cameras in it. Replay exact
  (`r4r merge --verify`, 65 episodes, max 1.03e-7). **Clicks:** the 96 validated checked clicks
  re-scored on held side cameras: **8.2 px median (was 7.2), p90 13.1 (13.3), 0 over 30 px
  (1)**; on the 68 whose camera the old route light-solved, 7.6 vs 6.0; on the 28 recorded
  ones identical (10.0); the held check gate refuses one more (71964 left, 130 px estimate,
  19.7 px on its click). **Cost**, 1 thread per process, all of setup 0630 (65 episodes, 8
  workers): reconstruct 20.6, check 11.0, setup 11.9 CPU-s per episode (probes of both cameras
  included; members ~3 CPU-s per camera). Over the root (78,516 episodes; 92,000 uncovered
  camera-episodes; 456 probe setups, 7 % refitted at job boundaries; lock waits ~5 %): ~3.0M
  CPU-s locally; at the measured HF / local factor 2.1 (f1's front/top reconstruct 43 CPU-s
  on HF vs 20.6 here) ~220 cpu-upgrade job-h, **~$6.6 (~$0.084 per 1k)**, ~$20 at the 3x
  planning rule. Front / top's light solve (~47 %) and `r4r check` (~25 %) are what remains:
  every episode's validated route, not the side cameras.

- **DROID** (`droid/droid`). Seeds from the episode's *session*: DROID's calibration is shared by the
  episodes of a session, and the episodes that share this episode's record of the *other* exterior
  are its session (`mates`: 83 % of recorded episodes have their own record among their mates' as
  the most shared one; 68 % of the uncovered camera-episodes have mates). 12 starts instead of 24.
  Pilot on HF (`drp-fit2`, 80 fresh uncovered camera-episodes and 60 recorded ones whose record was
  removed): the fit with the old gates (loss, check) kept 36 % of the uncovered; fresh checked clicks
  on them (two moments per camera-episode where readable): **15.4 px median, > 30 px 7 of 40 (18 %)**
  (uncovered alone 19.8 px, 5 of 22). The check estimate does not separate the bad ones (3-18 px on
  clicks of 32-45 px); at check <= 10 px the hidden-record test still had 3 of 14 kept fits over 30 px.
  What does separate them is the session: a fit that lands within 15 px of one of its session's
  records is right (clicks 12.2 px median, **0 of 18 over 30 px**; the hidden-record test's 3 "misses"
  there are records the clicks show wrong, e.g. 38797: record 47 px off, fit 12-19 px on clicks).
  So DROID now keeps only those and writes the session record (`mates_px: 15`, check <= 20 px):
  **7-8 of 80 uncovered camera-episodes (~10 %)**; the rest stay NaN. Below 2 % false accepts is
  shown only at that coverage (n 18 clicks, 0 over 30 px; n 29 hidden records, 3 over 30 px all
  record errors). Recorded exteriors as the reference: 6.5 px (this pilot's session-record keeps: 12.2).
  **Validated (2026-11-20, `camval`, held removed):** two fresh pilots on never-used episodes,
  the stage as in `production.json` (`drv`: 200 uncovered camera-episodes that have a session
  record plus 50 recorded ones with the record hidden; `drv2`: 320 uncovered with a session
  record). Kept 11 of 200 and 27 of 320 uncovered (5-8 %; ~10 % of the uncovered have no session
  record and are never kept), 22 of 50 hidden-record. Fresh checked clicks (two blind readings
  where needed, an independent check): 40 new, 31 camera-episodes, **12.7 px median**; with the
  pilot's 18: **58 clicks, 44 accepted camera-episodes, 12.5 px median, p90 27.0, 2 over 30 px
  (4.5 %)**; uncovered alone 12.7 px, 1 of 25. Both over 30 px are reader errors the checks
  passed (76198 exterior_2: the click on the end of a marker the gripper holds, 44 px; 43612
  exterior_1, second moment: the click on the wall beside a pot, 47 px, its first moment 15 px);
  the drawn jaws sit on the real ones in both. Kept hidden-record fits against their own record:
  median 0 px (the session record is the record), one at 330 px (1800 exterior_2: its clicks put
  the session record at 15 px, the hidden record is the wrong one). HF spend $0.66 (masks
  $0.40, fits $0.24, failed launches included). The camopt merge had broken the
  `mates_px` gate (`NameError` on every fit); fixed, with a test. Overlays and click sets:
  `/tmp/blanchon1/ovn/drv*/overlays`, `checked.json`, `scores.json`.
- **robointer-droid**: the same videos; DROID's outcome per exterior through the episode map
  (`copy_from`, `priors/robointer-droid/droid-map.parquet`, `repair_exteriors.py map`: 95,186 of
  95,378), no fit; the stage runs after DROID's. The 192 unmapped episodes are fitted as DROID's.
- **lane100 walking**: 62 fresh checked head-view fingertip clicks on 60 walking episodes: **19.1 px
  median, p90 66.9, > 30 px 31 %**, as standing (15.7, 32 %); the tail is the standing one (the arm
  drawn in another posture, not a lag: the best of +-45 frames leaves it). No easy improvement
  (`priors/onboarding/leju__kuavo-4.md`, 'lane100 walking in the base frame'): go, base pose NaN.

| root | before: $ per 1k camera-episodes / full run | after: $ per 1k / full run | coverage of the uncovered (pilot) | clicks on kept (fresh, checked) | go / no-go |
|---|---|---|---|---|---|
| dual-franka | $0.72 / ~$66 (92,000) | $0.13 / **<= ~$11.6** (probes $0.5, member checks $5.9, masks $5.2) | tight probes (2026-11-20): 65 of 122 setups; ~57 % / ~37 % of the uncovered camera-episodes (right / left) | 7.2 px, > 30 px 1 of 96 (2026-11-20; loose gates: 9.2 px, 12 %, n 57) | **go** at agree 10, check 20, verify 2, probes within 5 cm |
| DROID | $0.72 / ~$12.7 (17,700) | $0.31 / **~$5.5** (fit $0.11, check $0.02, masks $0.18) | 5-10 % (7-8 of 80; 38 of 520 fresh) | 12.5 px, > 30 px 2 of 44 camera-episodes (n 58, 2026-11-20) | **go**: held removed |
| robointer-droid | $0.72 / ~$12.7 (17,600) | **~$0.06** (DROID's outcome through the map; 192 unmapped fitted) | as DROID | as DROID | go, after DROID |
| lane100 walking | $0.04 (1,912 episodes) | $0.04 | 1,912 (base NaN) | 19.1 px, > 30 px 31 % (n 62; standing 15.7, 32 %) | go |

Costs on HF: SAM 3 masks at 1008 px on rtx-pro-6000 ($18 per 1M frames, 'SAM 3 engine'); CPU on
cpu-upgrade ($0.03 per hour for 8 vCPU), measured per row on the pilots (`fit_s`, `check_s` in the
stage's logs, one vCPU each). Pilot spend: **$0.66** (dual-franka $0.46, DROID $0.19, lane100 $0.01; cancelled runs $0).

## Galbot G1 head camera per episode (2026-11-19)

Branch `galhead`; records in `priors/onboarding/galbot__g1.md` ('Head camera per episode') and
`experiments/galhead/`. The Galbot head camera rides on the head link, but the recorded head pitch does not
follow the real head, so one dataset mount does not fit. The setup stage `episode_mount`
(`src/r4r/setup_mount.py`) fits a link-frame rotation per episode:
- from SAM 3 "robot arm" masks of 10 frames;
- gated: loss <= 3.5, even-frame and odd-frame fits within 2.5 deg, correction <= 12 deg, `r4r check` motion
  shift <= 15 px at 512;
- an episode that fails a gate keeps its head NaN.

Fresh checked clicks (gates fixed beforehand):

| group | kept | clicks | median | false accepts |
|---|---|---|---|---|
| lane04 / 108 / 105 | 43 / 116 (37 %) | 38 | 12-13 px | 3 of 24 clicked kept episodes (12 %) |
| lane102 / 22 | 66 / 94 (70 %) | 45 (30 on the gripper base) | 12.5 px | 4 of 27 (15 %) |
| lane24 | 0 / 16 | — | — | — |

The false accepts are real 30-50 px misses that the gates do not separate (overlays in
`experiments/galhead/README.md`). The user's bar for publishing is at most 1 in 20 accepted episodes over
30 px. No group meets it, so every Galbot head stage is `held`: the head camera stays NaN.

**Cost (HF pilots, lane04):**

| run | flavour | episodes | $ | $ per 1,000 episodes |
|---|---|---|---|---|
| one pass (masks + fit + reconstruction) | a10g-small | 100 | 0.446 | 4.46 |
| one pass | rtx-pro-6000 | 200 | 0.558 | 2.79 |
| masks only (`--masks-only`) | rtx-pro-6000 | 100 | 0.157 | 1.57 (27 % GPU use: an upper bound) |
| fit from those masks (`--masks-from`) | cpu-upgrade | 100 | 0.020 | none: timed out at 40 min with no episode written (seconds per episode locally; the container reports 64 cores for 8 vCPUs, so thread oversubscription is the first suspect, not confirmed) |

A first masks-only run failed on a missing folder ($0.07, fixed in `a0651db`). Pilot total: about $1.24 of the
$2 cap ($1.25). For all 15,677 Galbot episodes, the measured one-pass route on rtx-pro-6000 projects to
about $44; the split route would bring the GPU part to about $25 once its CPU pass works.

## Summary

<!-- generated: build.py -->
| verdict | datasets | hours |
|---|---|---|
| automatic | 84 | 48,636 |
| needs work | 2 | 103 |
| partial | 5 | 2,073 |

Projected cost of every passing or close dataset, all episodes: **6,886 CPU-h, 39.4 GPU-h** (marginal, model loading excluded), **6,138 process-hours** at 4 threads (wall of one process, GPU waits included).

## Needs work (partial and needs-work rows), ranked by hours

| hours | dataset | what |
|---|---|---|
| 688 | openneodata/ur5e | third view per setup: no automatic fit passes (silhouette 0/30); needs a working per-setup route |
| 521 | openneodata/arx5 | third view: the `silhouette` setup stage is configured and validated (1 of 3 clicked setups passes its gate, 8.2 px); not run over the 303 setups of 10+ episodes (~75 CPU-h, one locked worker); setups under 10 episodes stay NaN |
| 410 | openneodata/flexiv-rizon4 | third view on the other 623 setups: no validated automatic per-setup route |
| 138 | robomind2/dual-franka-real-all-tasks | camera_right on 21 unfitted keys and camera_left on unlabelled episodes: per-setup `r4r silhouette` (SAM 3, gated) not yet run |
| 96 | robocoin/lane01-leju-kuavo | walking episodes: base-frame route |
| 61 | kai0/task_c--base | top_head per file (870 files, 6 written): fix the arm model first, then add the `silhouette` setup stage to its config (as task_a) |
| 59 | robomind2/agilex-5b28c0d50bec | ARX group (59 h): not validated, NaN |
| 42 | kai0/task_b--base | top_head per file (749 files, 6 written): fix the arm model first, then add the `silhouette` setup stage to its config (as task_a) |
| 27 | robocoin/lane100-leju-kuavo-4 | walking episodes: base-frame route |

## Real datasets

| dataset | status, h | route | episode keying | per-episode steps (`r4r produce`) | measured per episode: CPU-s / GPU-s | projected: CPU-h / GPU-h | flagged or NaN | remaining manual dependency | sample (never-used episodes) | verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| airoa-moma-5k/airoa-moma-5k | passing, 5,025 | head mount per HSR unit (`stations.<hsr_id>`, 49 units from pooled DINO part fits, no clicks); hand and odometry correction held | `station.head` = recorded `source/hsr_id`, every episode (50 keys); a unit with no block (hsrd019, 95 h) or a new unit takes the dataset mount and is listed as `fallback` in `flags.parquet` | `r4r check` sync flag, frozen-state check | 0.9 / 0.00 | 311 / 0.0 | fallback units listed (hsrd019 95 h, hsrd28 3.3 h at 21.9 px is held); sync flags | none (wrist-roll offset and focal fitted once on clicks) | 10 eps, 10 fast, 1 sync-flagged; vs main: identical (float32 rounding) | **automatic** |
| agibot-world/g1-cohort-04 | passing, 2,620 | top_head recorded per episode (episodes table) + **`r4r correct` top_head per episode with the pinned classifier** (`priors/agibot-world/g1-cohort-04.parts-top_head.pt`, copied into every job; gate 15 deg); head fisheyes held, moved with corrections of 7 deg or more (`carry`); hand mounts held; **back fisheyes NaN** (`nan_cameras`: their record is one nominal value in every episode, never calibrated, no robot in view) | per-episode recorded extrinsics, every episode (171,013 rows); **driving episodes** (recorded base command non-zero, 23,425, 13.7 %, 386 h) by priors groups `driving` / `driving-reverse` from `meta/episodes` stats: `observation.base.pose` NaN, poses in the base frame of each frame | `r4r correct --camera top_head --carry <head fisheyes> --carry-min 7` (DINO; no training) + `r4r check` sync flag, frozen-state check | 68.5 / 0.83 | 3,256 / 39.4 | sync flag (~21 % of episodes, 629 h); corrections past 15 deg kept and flagged (`correct`), on top_head and the head fisheyes; hand views of the other arm 18.4 px, per episode, not flagged; driving episodes not flagged (cameras measured at the bar, base NaN) | none (hand mounts and the classifier from one-time work) | pre-release 2026-11-20 (`agibot__g1.md`, 'Pre-release validation'): fresh blind-checked clicks on this route, top_head 15.0 px (n 57; held out 15.1, n 23), head fisheyes 9.0 / 10.1 / 8.9 (n 64 / 50 / 57; held out 9.9, n 103), driving episodes top_head 16.0 (n 11, heavier tail), fisheyes 8.6 (n 23); end to end on 5 episodes: classifier copied, 12.65 deg applied and carried, back fisheyes and driving base NaN; the HF pilot's per-job classifier was biased (top_head 20.4 px) and is no longer used | **automatic**; needs a bundle built from main at or after the 2026-11-20 merge |
| abc-130k/abc-640x480 | passing, 1,752 | wrists held (CAD mounts, per-episode K); top held per station (28 stations, `r4r rig`) or light per episode from the dataset start | `station` = upstream camera-K signature (`research/abc_stations.py`), 71,624 of 74,346 episodes; the other 2,722 (75 h) NaN (focal unknown) | light solve inside reconstruct; `r4r check` sync flag, frozen-state check | 10.6 / 0.00 | 219 / 0.0 | 75 h NaN (no K); light fit check | none (a few station starts by eye, once) | 10 eps, 7 fast/3 light, 1 with a NaN camera, 1 fallback key; vs main: identical (float32 rounding) | **automatic** |
| fineart/fineart | passing, 1,718 | cam_low and wrists held; cam_high per station or placement (7 stations + placements, `r4r silhouette`), fast | `station.cam_high` by background match against station references (scratch `fa_assign.py`, run over all 40,543 episodes: 92.7 % matched, the rest clustered into placements); 198 episodes without a row and 10 start-only placements are NaN (132 h) | `r4r check` sync flag, frozen-state check | 14.1 / 0.00 | 158 / 0.0 | 132 h cam_high NaN; st5282 (299 h) held at 10-18 px | none per episode; the assignment tool lives in scratch (port to `r4r stations --compare` if new data arrives) | 10 eps, 10 fast, 6 with a NaN camera, 1 sync-flagged, 1 fallback key; vs main: identical (float32 rounding) | **automatic** |
| abc-130k/abc-848x480 | passing, 723 | as abc-640x480: wrists held, top per station (15 stations), 74 episodes light | upstream K signature, 21,191 of 21,418 episodes; stations 15-19 (227 episodes, 3.7 h) NaN | light solve inside reconstruct; `r4r check` sync flag, frozen-state check | 5.6 / 0.00 | 33 / 0.0 | 4 h NaN | none | 10 eps, 9 fast/1 light, 1 with a NaN camera, 1 fallback key; vs main: identical (float32 rounding) | **automatic** |
| molmoact2-yam/bimanual-yam | close, 704 | wrists held; top light per episode from the dataset start (15 cm / 15°), held per run on the 22 runs with silhouette fits (1,484 episodes, fast) | `r4r stations` runs over all 32,246 episodes (807 runs); only the 22 fitted runs are in the table; every other episode takes the light route automatically (no NaN) | light solve inside reconstruct (~13 CPU-s per episode); `r4r check` sync flag, frozen-state check | 20.9 / 0.00 | 187 / 0.0 | light fit check; the light scatter (3.9 cm median) is not flagged | none: the other 785 runs need no per-run fit, the per-episode light solve is the validated route (14.5 px) | 10 eps, 10 light, 10 fallback key; vs main: identical (float32 rounding) | **automatic** |
| openneodata/ur5e | passing, 692 | wrist ignored (NaN); third view held on 2 setups (one clicked, one silhouette); NaN elsewhere | `station` = `r4r stations` thumbnail runs, every episode (1,205 keys); setups without a block NaN | `r4r check` sync flag, frozen-state check | 0.2 / 0.00 | 2 / 0.0 | third view NaN on ~688 h (32,715 episodes): cameras written NaN, FK and state written | no automatic per-setup route: a 30-setup silhouette sample passed 0/30 | 10 eps, 10 fast, 10 with a NaN camera, 10 fallback key; vs main: every camera NaN in both | **partial** |
| openneodata/arx5 | passing, 660 | wrists held; third view held on the fitted setups (silhouette, two-sample gate), light on rig stations, NaN elsewhere; setups of 10+ episodes never tried: the `silhouette` setup stage | `station` thumbnail runs, every episode (963 keys); no block or a failed attempt: NaN | `silhouette` setup stage (`r4r.setup_silhouette`, once per dataset under a lock): SAM 3 masks (`r4r segment`, GPU) + `r4r silhouette` (focal 491 held, mirrored seeds, right base per setup, 4 + 2 episodes); gate IoU >= 0.5, precision >= 0.7, two arms, held-base pixel scatter <= 4.2 px, a disjoint second sample passing within 8 px; written held or recorded as tried (NaN); then light solve inside reconstruct; `r4r check` sync flag, frozen-state check | 0.7 / 0.00 | 6 / 0.0 | third view NaN on setups failing the gate (2 of 3 in the validation) and on the 541 setups under 10 episodes; wrist views of the other arm 37.9 px, unflagged | facing side of the rig stations set by eye once; none per setup: stage validated on 3 clicked setups with their blocks removed: 1 of 3 passes (auto-23419, 5.3 px from its written camera, checked fresh clicks 8.2 px, n 2); auto-3599 fails on scatter (5.0 px, its refit 34 px from the written camera), auto-16666 on agreement (8.1 px); ~15 CPU-min per setup with the second sample (validation, loaded node); 303 setups of 10+ episodes have no recorded attempt (round 6 fits were report-only): ~75 CPU-h in one locked worker | 10 eps, 10 fast, 10 with a NaN camera, 10 fallback key; vs main: identical (float32 rounding) | **partial** |
| agibot-world/g2-cohort-01 | passing, 516 | all 6 cameras held at the recorded dataset mounts, fast | none needed | `r4r check` sync flag, frozen-state check (`r4r correct` not applied: worse) | 26.3 / 0.00 | 213 / 0.0 | sync flag (31 % of episodes, 150 h, ~64 % real); hands 27.5 px unflagged | none | 10 eps, 10 fast, 6 sync-flagged; vs main: identical (float32 rounding) | **automatic** |
| droid/droid | passing, 512 | exteriors recorded per episode (repaired table, `priors/droid/repair_exteriors.py`, run over all 95,523 episodes), wrist held; the fit check sends flagged episodes to the light route | per-episode records; 17,653 camera rows NaN (no trustworthy record) | fit check and light solve inside reconstruct; `r4r check` sync flag, frozen-state check | 8.8 / 0.00 | 233 / 0.0 | one exterior NaN on 15.6 % of episodes (80 h) | none | 10 eps, 6 fast/4 light, 1 with a NaN camera; vs main: identical (float32 rounding) | **automatic** |
| robointer-droid/robointer-droid | passing, 512 | DROID's repaired exteriors through the episode map (95,186 of 95,378 mapped) | per-episode records through the map; unmapped episodes: DROID's handling not documented, NaN where no record | fit check and light solve inside reconstruct; `r4r check` sync flag, frozen-state check | 6.6 / 0.00 | 174 / 0.0 | as DROID (80 h with an exterior NaN) | none | 10 eps, 8 fast/2 light, 1 with a NaN camera; vs main: identical (float32 rounding) | **automatic** |
| galaxea-open-world/r1-lite | passing, 484 | 4 cameras held on the description links, swerve odometry held with its correction, fast | none needed | `r4r check` sync flag, frozen-state check | 9.6 / 0.00 | 55 / 0.0 | per-frame tail (41-44 px) unflagged | none | 10 eps, 10 fast, 1 sync-flagged; vs main: identical (float32 rounding) | **automatic** |
| openneodata/flexiv-rizon4 | passing, 412 | wrist ignored; third view held on one clicked station (transfer-eggs-A); NaN elsewhere | `station` thumbnail runs (624 keys), every episode; no block: NaN | `r4r check` sync flag, frozen-state check | 0.2 / 0.00 | 1 / 0.0 | third view NaN on ~410 h | the one station was clicked; transferred points (`r4r picks`) tried, not written | 10 eps, 10 fast, 10 with a NaN camera, 10 fallback key; vs main: every camera NaN in both | **partial** |
| robomind2/agilex-5b28c0d50bec | close, 392 | Piper group: dataset camera_front (click-fitted once) or a station's own; ARX group: camera_front NaN; station auto-5350 has its own click-fitted front camera (2026-11-18): fresh 21.4 -> 11.3 px (n 24), its right-gripper-at-the-top tail not fixed; auto-20223 keeps its rig camera (right arm unrecorded in 39 of 67 episodes); no video lag in 5b28 (wrist sync 0 frames, 192 episodes) | group from `meta/episodes` q99 of joint 3 (priors `groups.arx`), every episode; `station` thumbnail runs (469 keys), a station with no block takes the dataset camera (`fallback`) | `r4r check` sync flag, frozen-state check | 1.6 / 0.00 | 9 / 0.0 | ARX group 59 h NaN; 37 % of fresh clicks > 30 px (per-episode tail) unflagged | none per episode (dataset camera from 25 checked clicks, once; station auto-5350 from its own checked clicks, once) | 10 eps, 10 fast, 1 with a NaN camera, 10 fallback key; vs main: identical (float32 rounding) | **automatic** |
| open-x-embodiment/fractal20220817 | close, 351 | one static camera held (SimplerEnv RT-1 pose); joints from an `r4r ik` side table; beige paddle fingers modelled (2026-11-18): held-out fresh set 7.7 px = 2.4 % (n 17), close; the 15.2 px fresh facing failure was with the old fingers | none | `r4r check` sync flag, frozen-state check | 1.1 / 0.00 | 27 / 0.0 | driving episodes (0.9 %) drawn static | none; **the IK side table lives in scratch** (`r4r-cache/ik/...`, 183 MB), a durability risk, not a manual step | 10 eps, 10 fast, 1 sync-flagged; vs main: identical (float32 rounding) | **automatic** |
| realsource-world/realsource-world | passing, 341 | every camera recorded per episode (upstream hand-eye; 1,819 bad records replaced by their station median once); right base per station (11 of 12) | `station` = recorded camera serial set, every episode; the 12th station (113 episodes) takes the dataset base (`fallback`) | fit check inside reconstruct; `r4r check` sync flag, frozen-state check | 9.9 / 0.00 | 72 / 0.0 | per-episode tail (3 of 18 clicks 59-116 px) unflagged | none | 10 eps, 10 fast, 1 fallback key; vs main: identical (float32 rounding) | **automatic** |
| sharpadex/* | passing, 300 | vendor calibration per robot and season (15 priors files), every camera held, fast | root name (robot id, season) through `priors/sharpadex/family.json`; a root of an unknown robot matches nothing and is not reconstructed (no priors: listed, never drawn); a new season of a known robot falls to that robot's catch-all file (silently) | `r4r check` sync flag, frozen-state check | 4.1 / 0.00 | 54 / 0.0 | 26 roots never clicked (14 h); unknown robots: no output | new robots: `priors/sharpadex/tools/make_priors.py` on the season's `camera_calibration.json` (automatic, no clicks) | 10 eps, 10 fast; vs main: identical (float32 rounding) | **automatic** |
| agibot-world/g2-cohort-02 | passing, 198 | cohort-01's recorded mounts (same unit), fast | none | `r4r check` sync flag, frozen-state check | 39.2 / 0.00 | 139 / 0.0 | sync flag (33 % of a 42-episode sample); hand views (2026-11-23) hand_left 12.6 px (n 38, 5 over 30), hand_right 9.2 (n 30) | none | 10 eps, 10 fast; vs main: identical (float32 rounding) | **automatic** |
| open-x-embodiment/language-table | passing, 196 | 4 static cameras per placement (`stations.A-D`, PnP on clicked pusher tips once); joints from an IK side table (scratch) | `station` from a thumbnail labeller (scratch `label.py`), 440,038 of 442,226 episodes; the other 2,188 take the upstream sim camera (`fallback`) | `r4r check` sync flag, frozen-state check | 1.2 / 0.00 | 153 / 0.0 | fallback episodes listed | a new placement would need clicks; the IK side table lives in scratch | 10 eps, 10 fast, 2 fallback key; vs main: identical (float32 rounding) | **automatic** |
| robomind2/dual-franka-real-all-tasks | passing, 178 | wrists held; camera_front and camera_top light per episode; camera_left per setup (A/B, `r4r station`); camera_right per setup (7 of 28 keys, `r4r silhouette` with SAM 3) | `station.camera_left` (thumbnail distance to references; 28,056 unlabelled) and `station.camera_right` (DINO layout clusters, 75,868 keyed), scratch tools, every episode keyed or NaN | light solve inside reconstruct; `r4r check` sync flag, frozen-state check | 25.8 / 0.00 | 562 / 0.0 | camera_left NaN on 28,573 episodes, camera_right NaN outside 7 setups (~138 h) | none; unfitted keys are NaN | 10 eps, 10 light, 7 with a NaN camera, 7 fallback key; vs main: identical (float32 rounding) | **partial** |
| robobrain-x0/r1lite | passing, 175 | galaxea's cameras and odometry correction, held (type file `r1lite.json`), fast | `meta/info.json` `robot_type` through `family.json`, per root; an unknown type gets no priors and is not reconstructed (listed) | `r4r check` sync flag, frozen-state check | 5.6 / 0.00 | 9 / 0.0 | per-frame tail (6 of 19 clicks > 60 px) unflagged | none | 5 eps, 5 fast, 1 sync-flagged; vs main: identical (float32 rounding) | **automatic** |
| actionnet/actionnet | close, 156 | T1 head (one-time 4° pitch from clicks); priors groups for hand12 (GR2, own head) and factory; station t2 (18.24° head); state_shift −5 (video ~0.17 s late, 2026-11-23) | groups from recorded statistics (`observation.state/max` col 9, q99 of cols 36/42), every episode; `station` t2 by task name (279 episodes) | `r4r check` sync flag, then the windowed sync on the head camera (`sync_windows` `scene`, agree 0.7: pilot 27 % → 1.5 % flagged), frozen-state check | 9.4 / 0.00 | 84 / 0.0 | per-episode head spread (3-4°) uncorrected, unflagged; other factory sessions 42-60 px | none per episode (T1, t2, GR2 heads from one-time clicks); a per-episode head (DINO, as `r4r correct`) is not wired in | 10 eps, 10 fast, 2 sync-flagged, 10 fallback key; vs main: main's reconstruct wrote no shard (groups of two descriptions in one shard) | **automatic** |
| robocoin/lane01-leju-kuavo | close, 143 | head held (+19.5° pitch zero, 2026-11-18 camera shift); per-episode arm offsets `offset.zarm_*` refitted on the shifted head at gate 4 (HF refit 2026-11-18, every standing episode); walking episodes: base not calibrated | `station` standing / walking from the leg-joint range, every episode; standing: 10,177 with offsets, 799 gated out and 7 with no hand in view (drawn without offsets; `offset_fit` in the table), walking 6,914 fail with the reason (96 h) | **setup `arm_offsets`** (`r4r.arm_offsets`, gate 4: fits standing episodes never tried, ~12 CPU-s per episode on CPU; none left on the delivered data) + `r4r check` sync flag, frozen-state check | 3.3 / 0.00 | 17 / 0.0 | walking: failed episodes (96 h); gated-out standing episodes drawn without offsets, unflagged | none (the offset fit is the `arm_offsets` stage; its classifier trained once, `priors/robocoin/kuavo-arm-parts.pt`) | 10 eps, 6 failed/4 fast, 6 failed, 4 fallback key; vs main: identical (float32 rounding) | **automatic** |
| lingyu/* | close, 139 | family priors; per-root head (green PCB blobs) and right-arm base, fast; only the head camera is validated | per-root episodes table (`station` = root) on 20 of 22 roots; the other 2 take the family head (`fallback`) | `r4r check` sync flag, frozen-state check | 22.9 / 0.00 | 154 / 0.0 | wrists drawn at ~25 px (above the bar), unflagged | none; per-root head/base fits are scratch scripts run once per root (a new root takes the family head) | 10 eps, 10 fast; vs main: identical (float32 rounding) | **automatic** |
| full-folding/full_folding | passing, 131 | wrists held (jaw refit 2026-11-18: fresh checked jaw tips 6.8 / 5.0 px); base camera **per episode** (setup stage `episode_silhouette`: SAM 3 masks of 10 frames, fisheye pose fit at f 460 held, seeds = 30 calibration cameras; joint 5 a quarter turn off in the description): fresh checked camera-box clicks 12.6 px at 512 (n 123, 30 episodes) | none (the base camera moves every episode) | gate: silhouette loss <= 3.04 (else base NaN; flag precision 0.75 on 30 fresh episodes) + `r4r check` sync flag, frozen-state check | — | — | base NaN on ~13 % of episodes (gate); 5 of 30 fresh episodes over 20 px (3 of them flagged) | none per episode (one-time: 487 checked calibration clicks on 30 episodes) | 3 eps, 3 fast, 0 with a NaN camera (`r4r produce`, setup stage on) | **automatic** |
| robocoin/lane100-leju-kuavo-4 | close, 129 | head held (+22.4°); per-episode arm offsets from the table (11,963 written at gate 2) | `station` standing / walking, every episode; walking (1,912 episodes, 26.7 h) fail with the reason; standing gated out (2,609): no offsets, drawn | **setup `arm_offsets`** (`r4r.arm_offsets`, gate 2: fits standing episodes never tried; none left on the delivered data, the 2026-11-17 rollout covered every one) + `r4r check` sync flag, frozen-state check | 7.0 / 0.00 | 32 / 0.0 | walking failed; gated-out episodes (status: 21 h) unflagged | none (the offset fit is the `arm_offsets` stage) | 10 eps, 10 fast, 10 fallback key; vs main: identical (float32 rounding) | **automatic** |
| dreamdojo-gr1/whole-body | close, 88 | ego mount held (head yaw +2.56° from clicks, once), fast | none | `r4r check` sync flag, frozen-state check | 3.6 / 0.00 | 22 / 0.0 | reaching hands (p90 40-49 px) unflagged; a per-episode DINO head (15.0 -> 13.2 px) not wired in | none | 10 eps, 10 fast; vs main: identical (float32 rounding) | **automatic** |
| kai0/task_c--base | close, 61 | hands held; top_head per video file (`station.top_head`, 8 episodes per file) from a pooled silhouette fit per file; the dataset top_head is only a start, so a file not fitted yet is NaN | `station.top_head` = `c<chunk>-f<file>` from `meta/episodes`, every episode | `r4r check` sync flag, frozen-state check | 0.7 / 0.00 | 1 / 0.0 | top_head NaN on every file not fitted (864 of 870 files) | ARX X5 arm model off (60.8 px on fresh files whatever the camera); per-file run not done | 10 eps, 10 fast, 10 with a NaN camera, 9 fallback key; vs main: identical (float32 rounding) | **needs work** |
| robomind/agilex-real | passing, 59 | every camera held at dataset level, fast | none (no table) | `r4r check` sync flag, frozen-state check | 2.3 / 0.00 | 6 / 0.0 | ~2 % of episodes in another room drawn with the same camera, unflagged | none (camera_front from 33 clicks, once) | 10 eps, 10 fast; vs main: identical (float32 rounding) | **automatic** |
| trex/trex | passing, 51 | head held (turn from `r4r check` estimates, no clicks), wrists by eye | none | `r4r check` sync flag, frozen-state check | 11.1 / 0.00 | 17 / 0.0 | wrists not validated | none | 10 eps, 10 fast; vs main: identical (float32 rounding) | **automatic** |
| rw-rl/r1lite-spray-bottle-head-install | passing, 44 | galaxea R1 Lite priors per root (swerve correction on the mobile roots), fast | none | `r4r check` sync flag, frozen-state check | 15.5 / 0.00 | 13 / 0.0 | reaching right arm ~2 cm off, unflagged; wrists not validated | none | 10 eps, 10 fast; vs main: identical (float32 rounding) | **automatic** |
| kai0/task_b--base | close, 42 | hands held; top_head per video file (`station.top_head`, 8 episodes per file) from a pooled silhouette fit per file; the dataset top_head is only a start, so a file not fitted yet is NaN | `station.top_head` = `c<chunk>-f<file>` from `meta/episodes`, every episode | `r4r check` sync flag, frozen-state check | 0.7 / 0.00 | 1 / 0.0 | top_head NaN on every file not fitted (743 of 749 files) | the camera fits per file, but the left arm is 36.7 px off (arm model, not the camera); per-file run not done | 10 eps, 10 fast, 10 with a NaN camera, 9 fallback key; vs main: identical (float32 rounding) | **needs work** |
| robomind/ur5e-real | passing, 36 | camera_top held per session (125 of 167 sessions accepted by overlay), fast; before `r4r produce` the frozen episodes were covered and unflagged | `station` = recorded `source/archive`, every episode; 35 sessions without a block NaN | `r4r check` sync flag, frozen-state check (89 % of episodes have a frozen arm state: now flagged per episode) | 1.3 / 0.00 | 10 / 0.0 | frozen episodes flagged by `r4r produce` (`frozen` in `flags.parquet`); 35 sessions NaN | none per episode (sessions judged by eye once) | 10 eps, 10 fast, 4 with a NaN camera, 4 sync-flagged, 10 frozen, 4 fallback key; vs main: identical (float32 rounding) | **automatic** |
| rw-rl/r1lite-shelf-restock-from-cart | passing, 33 | galaxea R1 Lite priors per root (swerve correction on the mobile roots), fast | none | `r4r check` sync flag, frozen-state check | 6.1 / 0.00 | 4 / 0.0 | reaching right arm ~2 cm off, unflagged; wrists not validated | none | 10 eps, 10 fast; vs main: identical (float32 rounding) | **automatic** |
| rw-rl/r1lite-tissue-box-replace | passing, 33 | galaxea R1 Lite priors per root (swerve correction on the mobile roots), fast | none | `r4r check` sync flag, frozen-state check | 9.7 / 0.00 | 11 / 0.0 | reaching right arm ~2 cm off, unflagged; wrists not validated | none | 10 eps, 10 fast, 1 sync-flagged; vs main: identical (float32 rounding) | **automatic** |
| kai0/task_a--advantage | close, 31 | hands held; top_head per video file (`station.top_head`, 8 episodes per file) from a pooled silhouette fit per file; the dataset top_head is only a start, so a file not fitted yet is NaN | `station.top_head` = `c<chunk>-f<file>` from `meta/episodes`, every episode | `silhouette` setup stage (`r4r.setup_silhouette`): per file never tried, SAM 3 masks (`r4r segment`, GPU) + pooled fit on 5 episodes, 1 held; gate IoU >= 0.4, precision >= 0.7, pixel scatter <= 20 px; written held, or recorded as tried and NaN; then `r4r check` sync flag, frozen-state check | 1.3 / 0.00 | 1 / 0.0 | top_head NaN on files failing the gate (1 of 10 in the validation) and on files whose videos are not delivered (365 of 382 not fitted yet); the gate does not detect arm-model errors (round 7) | none: as task_a--base (same videos; fits its files again); ~140 CPU-s + ~2.6 GPU-s per file (validation, 4 threads, loaded node) | 10 eps, 10 fast, 8 with a NaN camera, 7 fallback key; vs main: identical (float32 rounding) | **automatic** |
| kai0/task_a--base | close, 31 | hands held; top_head per video file (`station.top_head`, 8 episodes per file) from a pooled silhouette fit per file; the dataset top_head is only a start, so a file not fitted yet is NaN | `station.top_head` = `c<chunk>-f<file>` from `meta/episodes`, every episode | `silhouette` setup stage (`r4r.setup_silhouette`): per file never tried, SAM 3 masks (`r4r segment`, GPU) + pooled fit on 5 episodes, 1 held; gate IoU >= 0.4, precision >= 0.7, pixel scatter <= 20 px; written held, or recorded as tried and NaN; then `r4r check` sync flag, frozen-state check | 1.3 / 0.00 | 1 / 0.0 | top_head NaN on files failing the gate (1 of 10 in the validation) and on files whose videos are not delivered (365 of 382 not fitted yet); the gate does not detect arm-model errors (round 7) | none: stage on 5 files (3 with checked clicks): 5 of 5 pass, clicks 17.7 px (n 9) vs round 7's 18.6 on the same clicks; ~140 CPU-s + ~2.6 GPU-s per file (validation, 4 threads, loaded node) | 10 eps, 10 fast, 8 with a NaN camera, 8 fallback key; vs main: identical (float32 rounding) | **automatic** |
| rw-rl/r1lite-scan-item-to-bag | passing, 30 | galaxea R1 Lite priors per root (swerve correction on the mobile roots), fast | none | `r4r check` sync flag, frozen-state check | 4.9 / 0.00 | 3 / 0.0 | reaching right arm ~2 cm off, unflagged; wrists not validated | none | 10 eps, 10 fast, 2 sync-flagged; vs main: identical (float32 rounding) | **automatic** |
| rw-rl/r1lite-plug-charger-to-power-strip | passing, 25 | galaxea R1 Lite priors per root (swerve correction on the mobile roots), fast | none | `r4r check` sync flag, frozen-state check | 11.3 / 0.00 | 7 / 0.0 | reaching right arm ~2 cm off, unflagged; wrists not validated | none | 10 eps, 10 fast; vs main: identical (float32 rounding) | **automatic** |
| kai0/task_a--dagger | close, 22 | hands held; top_head per video file (`station.top_head`, 8 episodes per file) from a pooled silhouette fit per file; the dataset top_head is only a start, so a file not fitted yet is NaN | `station.top_head` = `c<chunk>-f<file>` from `meta/episodes`, every episode | `silhouette` setup stage (`r4r.setup_silhouette`): per file never tried, SAM 3 masks (`r4r segment`, GPU) + pooled fit on 5 episodes, 1 held; gate IoU >= 0.4, precision >= 0.7, pixel scatter <= 20 px; written held, or recorded as tried and NaN; then `r4r check` sync flag, frozen-state check | 1.0 / 0.00 | 1 / 0.0 | top_head NaN on files failing the gate (1 of 10 in the validation) and on files whose videos are not delivered (416 of 433 not fitted yet); the gate does not detect arm-model errors (round 7) | none: stage on 5 files (3 with checked clicks): 4 of 5 pass (c0-f105: IoU 0.40, 24.7 px, recorded, NaN), clicks 12.6 px (n 12) vs round 7's 15.5; ~140 CPU-s + ~2.6 GPU-s per file (validation, 4 threads, loaded node) | 10 eps, 10 fast, 9 with a NaN camera, 9 fallback key; vs main: identical (float32 rounding) | **automatic** |
| kai0/task_b--dagger | close, 13 | hands held; one top_head for the root (mean of 6 file fits, 2 cm / 3°), fast | `station.top_head` per file, every episode; the root camera covers every file | `r4r check` sync flag, frozen-state check | 4.0 / 0.00 | 1 / 0.0 | arms drawn outward on rest frames (±27-33 px at 640), unflagged | none (right base and TCP from one-time clicks) | 10 eps, 10 fast, 8 fallback key; vs main: identical (float32 rounding) | **automatic** |
| kai0/task_c--dagger | close, 12 | hands held; one top_head for the root (mean of 6 file fits, 2 cm / 3°), fast | `station.top_head` per file, every episode; the root camera covers every file | `r4r check` sync flag, frozen-state check | 4.4 / 0.00 | 1 / 0.0 | arms drawn outward on rest frames (±27-33 px at 640), unflagged | none (right base and TCP from one-time clicks) | 10 eps, 10 fast, 8 fallback key; vs main: identical (float32 rounding) | **automatic** |
| petaldex/petaldex | close, 11 | head held (PnP on 30 picks, once); right wrist by eye | none | `r4r check` sync flag, frozen-state check | 6.8 / 0.00 | 1 / 0.0 | right hand not validated | none | 10 eps, 10 fast; vs main: identical (float32 rounding) | **automatic** |
| agibot-world/g2-cohort-03 | passing, 6 | cohort-01's priors (recorded mounts within 1 cm), fast | none | `r4r check` sync flag, frozen-state check | 18.0 / 0.00 | 1 / 0.0 | sync flag | none | 10 eps, 10 fast, 1 sync-flagged; vs main: identical (float32 rounding) | **automatic** |

## Simulated datasets

| dataset | status, h | route | episode keying | per-episode steps (`r4r produce`) | measured per episode: CPU-s / GPU-s | projected: CPU-h / GPU-h | flagged or NaN | remaining manual dependency | sample (never-used episodes) | verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| syngrasp-1b/syngrasp-1b | passing, 11,292 | every camera recorded per episode or held at the simulator's placement; joints from the record | none needed (per-episode records, or one setup) | reconstruct only (fast route; no check on simulated data) | 0.1 / 0.00 | 148 / 0.0 | none needed (simulation ground truth) | none | 10 eps, 10 fast; vs main: identical (float32 rounding) | **automatic** |
| molmobot/franka-15.15 | passing, 4,406 | every camera recorded per episode or held at the simulator's placement; joints from the record | none needed (per-episode records, or one setup) | reconstruct only (fast route; no check on simulated data) | 0.1 / 0.00 | 53 / 0.0 | none needed (simulation ground truth) | none | 10 eps, 10 fast; vs main: identical (float32 rounding) | **automatic** |
| axis/sim-panda-cohort-01 | passing, 3,155 | every camera recorded per episode or held at the simulator's placement; joints from the record | none needed (per-episode records, or one setup) | reconstruct only (fast route; no check on simulated data) | 0.0 / 0.00 | 6 / 0.0 | none needed (simulation ground truth) | none | 10 eps, 10 fast; vs main: identical (float32 rounding) | **automatic** |
| robocasa365/datasets--mg | passing, 1,615 | every camera recorded per episode or held at the simulator's placement; joints from the record; arm joints from an OSC-replay side table (every episode; 18,104 marked `osc-restarted`), **in scratch** | none needed (per-episode records, or one setup) | reconstruct only (fast route; no check on simulated data) | 0.3 / 0.00 | 49 / 0.0 | none needed (simulation ground truth) | none | 10 eps, 10 fast; vs main: identical (float32 rounding) | **automatic** |
| interndata-a1-sim/arx-lift-2 | passing, 1,516 | every camera recorded per episode or held at the simulator's placement; joints from the record | none needed (per-episode records, or one setup) | reconstruct only (fast route; no check on simulated data) | 0.2 / 0.00 | 10 / 0.0 | none needed (simulation ground truth) | none | 10 eps, 10 fast; vs main: identical (float32 rounding) | **automatic** |
| interndata-a1-sim/agilex-split-aloha | passing, 1,508 | every camera recorded per episode or held at the simulator's placement; joints from the record | none needed (per-episode records, or one setup) | reconstruct only (fast route; no check on simulated data) | 0.1 / 0.00 | 6 / 0.0 | none needed (simulation ground truth) | none | 10 eps, 10 fast; vs main: identical (float32 rounding) | **automatic** |
| fetchman/fetchman-data | passing, 1,445 | every camera recorded per episode or held at the simulator's placement; joints from the record; per-episode head from `build_head_table.py` (352,685 of 352,696); 11 light | none needed (per-episode records, or one setup) | reconstruct only (fast route; no check on simulated data) | 0.1 / 0.00 | 12 / 0.0 | none needed (simulation ground truth) | none | 10 eps, 10 fast; vs main: identical (float32 rounding) | **automatic** |
| groot-x-embodiment-sim/gr1-arms-and-waist-fourier-hands | passing, 841 | every camera recorded per episode or held at the simulator's placement; joints from the record | none needed (per-episode records, or one setup) | reconstruct only (fast route; no check on simulated data) | 0.1 / 0.00 | 8 / 0.0 | none needed (simulation ground truth) | none | 10 eps, 10 fast; vs main: identical (float32 rounding) | **automatic** |
| interndata-m1/franka-robotiq | passing, 811 | every camera recorded per episode or held at the simulator's placement; joints from the record; per-episode cameras from upstream `task_data` (229,158 of 229,167); 9 light | none needed (per-episode records, or one setup) | reconstruct only (fast route; no check on simulated data) | 0.0 / 0.00 | 3 / 0.0 | none needed (simulation ground truth) | none | 10 eps, 10 fast, 10 fallback key; vs main: identical (float32 rounding) | **automatic** |
| nvidia-kitchen-demos/panda-omron-mobile | passing, 612 | every camera recorded per episode or held at the simulator's placement; joints from the record; arm joints from the upstream states side table, **in scratch** | none needed (per-episode records, or one setup) | reconstruct only (fast route; no check on simulated data) | 0.1 / 0.00 | 1 / 0.0 | none needed (simulation ground truth) | none | 10 eps, 10 fast; vs main: identical (float32 rounding) | **automatic** |
| interndata-a1-sim/franka-5c46641bda | passing, 527 | every camera recorded per episode or held at the simulator's placement; joints from the record | none needed (per-episode records, or one setup) | reconstruct only (fast route; no check on simulated data) | 0.1 / 0.00 | 1 / 0.0 | none needed (simulation ground truth) | none | 10 eps, 10 fast; vs main: identical (float32 rounding) | **automatic** |
| molmobot/rby1-door-opening | passing, 426 | every camera recorded per episode or held at the simulator's placement; joints from the record | none needed (per-episode records, or one setup) | reconstruct only (fast route; no check on simulated data) | 0.1 / 0.00 | 1 / 0.0 | none needed (simulation ground truth) | none | 10 eps, 10 fast; vs main: identical (float32 rounding) | **automatic** |
| robocasa365/datasets--composite | passing, 383 | every camera recorded per episode or held at the simulator's placement; joints from the record; joints from nvidia-kitchen's side table, **in scratch** | none needed (per-episode records, or one setup) | reconstruct only (fast route; no check on simulated data) | 0.1 / 0.00 | 1 / 0.0 | none needed (simulation ground truth) | none | 10 eps, 10 fast; vs main: identical (float32 rounding) | **automatic** |
| groot-x-embodiment-sim/panda-omron-base | passing, 273 | every camera recorded per episode or held at the simulator's placement; joints from the record; side cameras solved light per episode (~35 CPU-s each; the upstream `cam_configs` table was removed 2026-11-19: GR00T re-rendered with its own camera randomisation) | none needed (per-episode records, or one setup) | reconstruct only (fast route; no check on simulated data) | 12.9 / 0.00 | 253 / 0.0 | none needed (simulation ground truth) | none | 10 eps, 5 fast/5 light, 10 fallback key; vs main: identical (float32 rounding) | **automatic** |
| groot-x-embodiment-sim/r1-pro--88b805276a6ee956 | passing, 254 | every camera recorded per episode or held at the simulator's placement; joints from the record | none needed (per-episode records, or one setup) | reconstruct only (fast route; no check on simulated data) | 0.8 / 0.00 | 1 / 0.0 | none needed (simulation ground truth) | none | 10 eps, 10 fast; vs main: identical (float32 rounding) | **automatic** |
| molmobot/rby1-open | passing, 189 | every camera recorded per episode or held at the simulator's placement; joints from the record | none needed (per-episode records, or one setup) | reconstruct only (fast route; no check on simulated data) | 0.1 / 0.00 | 1 / 0.0 | none needed (simulation ground truth) | none | 10 eps, 10 fast; vs main: identical (float32 rounding) | **automatic** |
| interndata-a1-sim/genie-1 | passing, 174 | every camera recorded per episode or held at the simulator's placement; joints from the record | none needed (per-episode records, or one setup) | reconstruct only (fast route; no check on simulated data) | 0.1 / 0.00 | 1 / 0.0 | none needed (simulation ground truth) | none | 10 eps, 10 fast; vs main: identical (float32 rounding) | **automatic** |
| molmobot/rby1-pick-10 | passing, 143 | every camera recorded per episode or held at the simulator's placement; joints from the record | none needed (per-episode records, or one setup) | reconstruct only (fast route; no check on simulated data) | 0.1 / 0.00 | 1 / 0.0 | none needed (simulation ground truth) | none | 10 eps, 10 fast; vs main: identical (float32 rounding) | **automatic** |
| interndata-a1-sim/franka-b090d20bcf | passing, 142 | every camera recorded per episode or held at the simulator's placement; joints from the record | none needed (per-episode records, or one setup) | reconstruct only (fast route; no check on simulated data) | 0.1 / 0.00 | 1 / 0.0 | none needed (simulation ground truth) | none | 10 eps, 10 fast; vs main: identical (float32 rounding) | **automatic** |
| groot-x-embodiment-sim/r1-pro--3a20c4f8d6b2e140 | passing, 141 | every camera recorded per episode or held at the simulator's placement; joints from the record | none needed (per-episode records, or one setup) | reconstruct only (fast route; no check on simulated data) | 0.7 / 0.00 | 0 / 0.0 | none needed (simulation ground truth) | none | 10 eps, 10 fast; vs main: identical (float32 rounding) | **automatic** |
| groot-x-embodiment-sim/r1-pro--0840d309ff8e7a2f | passing, 110 | every camera recorded per episode or held at the simulator's placement; joints from the record | none needed (per-episode records, or one setup) | reconstruct only (fast route; no check on simulated data) | 0.7 / 0.00 | 0 / 0.0 | none needed (simulation ground truth) | none | 10 eps, 10 fast; vs main: identical (float32 rounding) | **automatic** |
| axis/sim-sawyer-cohort-02 | passing, 108 | every camera recorded per episode or held at the simulator's placement; joints from the record | none needed (per-episode records, or one setup) | reconstruct only (fast route; no check on simulated data) | 0.0 / 0.00 | 0 / 0.0 | none needed (simulation ground truth) | none | 10 eps, 10 fast; vs main: identical (float32 rounding) | **automatic** |
| groot-x-embodiment-sim/r1-pro--44da7833cafa08d9 | passing, 90 | every camera recorded per episode or held at the simulator's placement; joints from the record | none needed (per-episode records, or one setup) | reconstruct only (fast route; no check on simulated data) | 0.6 / 0.00 | 0 / 0.0 | none needed (simulation ground truth) | none | 10 eps, 10 fast; vs main: identical (float32 rounding) | **automatic** |
| groot-x-embodiment-sim/r1-pro--27a56b20e8901882 | passing, 75 | every camera recorded per episode or held at the simulator's placement; joints from the record | none needed (per-episode records, or one setup) | reconstruct only (fast route; no check on simulated data) | 0.6 / 0.00 | 0 / 0.0 | none needed (simulation ground truth) | none | 10 eps, 10 fast; vs main: identical (float32 rounding) | **automatic** |
| interndata-m1/franka-panda | passing, 64 | every camera recorded per episode or held at the simulator's placement; joints from the record; per-episode cameras by DLT (17,866 of 17,978); 112 light (~44 CPU-s each) | none needed (per-episode records, or one setup) | reconstruct only (fast route; no check on simulated data) | 5.6 / 0.00 | 28 / 0.0 | none needed (simulation ground truth) | none | 10 eps, 5 fast/5 light, 10 fallback key; vs main: identical (float32 rounding) | **automatic** |
| open-x-embodiment/maniskill-sim | passing, 63 | every camera recorded per episode or held at the simulator's placement; joints from the record | none needed (per-episode records, or one setup) | reconstruct only (fast route; no check on simulated data) | 0.0 / 0.00 | 0 / 0.0 | none needed (simulation ground truth) | none | 10 eps, 10 fast; vs main: identical (float32 rounding) | **automatic** |
| groot-x-embodiment-sim/r1-pro--ad209c38c1c94dc0 | passing, 60 | every camera recorded per episode or held at the simulator's placement; joints from the record | none needed (per-episode records, or one setup) | reconstruct only (fast route; no check on simulated data) | 0.6 / 0.00 | 0 / 0.0 | none needed (simulation ground truth) | none | 10 eps, 10 fast; vs main: identical (float32 rounding) | **automatic** |
| robotwin-unified/robotwin_unified | passing, 56 | every camera recorded per episode or held at the simulator's placement; joints from the record | none needed (per-episode records, or one setup) | reconstruct only (fast route; no check on simulated data) | 0.1 / 0.00 | 1 / 0.0 | none needed (simulation ground truth) | none | 10 eps, 10 fast; vs main: identical (float32 rounding) | **automatic** |
| handson/handson-physx-wuji1 | passing, 56 | every camera recorded per episode or held at the simulator's placement; joints from the record; joints by `r4r ik` side table, **in scratch**; cameras recorded | none needed (per-episode records, or one setup) | reconstruct only (fast route; no check on simulated data) | 0.1 / 0.00 | 0 / 0.0 | none needed (simulation ground truth) | none | 10 eps, 10 fast; vs main: identical (float32 rounding) | **automatic** |
| molmobot/rby1-pick-15.15 | passing, 55 | every camera recorded per episode or held at the simulator's placement; joints from the record | none needed (per-episode records, or one setup) | reconstruct only (fast route; no check on simulated data) | 0.1 / 0.00 | 0 / 0.0 | none needed (simulation ground truth) | none | 10 eps, 10 fast; vs main: identical (float32 rounding) | **automatic** |
| groot-x-embodiment-sim/r1-pro--2bfae587997bc55d | passing, 50 | every camera recorded per episode or held at the simulator's placement; joints from the record | none needed (per-episode records, or one setup) | reconstruct only (fast route; no check on simulated data) | 0.7 / 0.00 | 0 / 0.0 | none needed (simulation ground truth) | none | 10 eps, 10 fast; vs main: identical (float32 rounding) | **automatic** |
| groot-x-embodiment-sim/r1-pro--98d25f0c2f943dd3 | passing, 48 | every camera recorded per episode or held at the simulator's placement; joints from the record | none needed (per-episode records, or one setup) | reconstruct only (fast route; no check on simulated data) | 0.7 / 0.00 | 0 / 0.0 | none needed (simulation ground truth) | none | 10 eps, 10 fast; vs main: identical (float32 rounding) | **automatic** |
| groot-x-embodiment-sim/r1-pro--43c40c232369bf8f | passing, 46 | every camera recorded per episode or held at the simulator's placement; joints from the record | none needed (per-episode records, or one setup) | reconstruct only (fast route; no check on simulated data) | 0.7 / 0.00 | 0 / 0.0 | none needed (simulation ground truth) | none | 10 eps, 10 fast; vs main: identical (float32 rounding) | **automatic** |
| groot-x-embodiment-sim/r1-pro--827ad90f08b8bddb | passing, 42 | every camera recorded per episode or held at the simulator's placement; joints from the record | none needed (per-episode records, or one setup) | reconstruct only (fast route; no check on simulated data) | 0.5 / 0.00 | 0 / 0.0 | none needed (simulation ground truth) | none | 10 eps, 10 fast; vs main: identical (float32 rounding) | **automatic** |
| groot-x-embodiment-sim/r1-pro--765e6806b8efc6bf | passing, 37 | every camera recorded per episode or held at the simulator's placement; joints from the record | none needed (per-episode records, or one setup) | reconstruct only (fast route; no check on simulated data) | 0.6 / 0.00 | 0 / 0.0 | none needed (simulation ground truth) | none | 10 eps, 10 fast; vs main: identical (float32 rounding) | **automatic** |
| groot-x-embodiment-sim/r1-pro--b7b120a290d216f6 | passing, 36 | every camera recorded per episode or held at the simulator's placement; joints from the record | none needed (per-episode records, or one setup) | reconstruct only (fast route; no check on simulated data) | 0.7 / 0.00 | 0 / 0.0 | none needed (simulation ground truth) | none | 10 eps, 10 fast; vs main: identical (float32 rounding) | **automatic** |
| groot-x-embodiment-sim/r1-pro--d2c0af162c8fd19e | passing, 26 | every camera recorded per episode or held at the simulator's placement; joints from the record | none needed (per-episode records, or one setup) | reconstruct only (fast route; no check on simulated data) | 0.5 / 0.00 | 0 / 0.0 | none needed (simulation ground truth) | none | 10 eps, 10 fast; vs main: identical (float32 rounding) | **automatic** |
| groot-x-embodiment-sim/r1-pro--975e46f226578525 | passing, 22 | every camera recorded per episode or held at the simulator's placement; joints from the record | none needed (per-episode records, or one setup) | reconstruct only (fast route; no check on simulated data) | 0.7 / 0.00 | 0 / 0.0 | none needed (simulation ground truth) | none | 10 eps, 10 fast; vs main: identical (float32 rounding) | **automatic** |
| groot-x-embodiment-sim/r1-pro--230e7b71e310bc33 | passing, 22 | every camera recorded per episode or held at the simulator's placement; joints from the record | none needed (per-episode records, or one setup) | reconstruct only (fast route; no check on simulated data) | 0.7 / 0.00 | 0 / 0.0 | none needed (simulation ground truth) | none | 10 eps, 10 fast; vs main: identical (float32 rounding) | **automatic** |
| robocasa365/datasets--atomic | passing, 21 | every camera recorded per episode or held at the simulator's placement; joints from the record; joints from nvidia-kitchen's side table, **in scratch** | none needed (per-episode records, or one setup) | reconstruct only (fast route; no check on simulated data) | 0.1 / 0.00 | 0 / 0.0 | none needed (simulation ground truth) | none | 10 eps, 10 fast; vs main: identical (float32 rounding) | **automatic** |
| groot-x-embodiment-sim/r1-pro--0613531d77bd3321 | passing, 20 | every camera recorded per episode or held at the simulator's placement; joints from the record | none needed (per-episode records, or one setup) | reconstruct only (fast route; no check on simulated data) | 0.6 / 0.00 | 0 / 0.0 | none needed (simulation ground truth) | none | 10 eps, 10 fast; vs main: identical (float32 rounding) | **automatic** |
| groot-x-embodiment-sim/panda-dex-rh | passing, 14 | every camera recorded per episode or held at the simulator's placement; joints from the record | none needed (per-episode records, or one setup) | reconstruct only (fast route; no check on simulated data) | 0.0 / 0.00 | 0 / 0.0 | none needed (simulation ground truth) | none | 10 eps, 10 fast; vs main: identical (float32 rounding) | **automatic** |
| groot-x-embodiment-sim/r1-pro--39bd0a191b52dd3c | passing, 14 | every camera recorded per episode or held at the simulator's placement; joints from the record | none needed (per-episode records, or one setup) | reconstruct only (fast route; no check on simulated data) | 0.5 / 0.00 | 0 / 0.0 | none needed (simulation ground truth) | none | 10 eps, 10 fast; vs main: identical (float32 rounding) | **automatic** |
| groot-x-embodiment-sim/panda | passing, 12 | every camera recorded per episode or held at the simulator's placement; joints from the record | none needed (per-episode records, or one setup) | reconstruct only (fast route; no check on simulated data) | 0.0 / 0.00 | 0 / 0.0 | none needed (simulation ground truth) | none | 10 eps, 10 fast; vs main: identical (float32 rounding) | **automatic** |
| groot-x-embodiment-sim/r1-pro--85fd50606b65dbe3 | passing, 10 | every camera recorded per episode or held at the simulator's placement; joints from the record | none needed (per-episode records, or one setup) | reconstruct only (fast route; no check on simulated data) | 0.3 / 0.00 | 0 / 0.0 | none needed (simulation ground truth) | none | 10 eps, 10 fast; vs main: identical (float32 rounding) | **automatic** |
| molmobot/franka-pick-and-place-fps5 | passing, 9 | every camera recorded per episode or held at the simulator's placement; joints from the record | none needed (per-episode records, or one setup) | reconstruct only (fast route; no check on simulated data) | 0.0 / 0.00 | 0 / 0.0 | none needed (simulation ground truth) | none | 10 eps, 10 fast; vs main: identical (float32 rounding) | **automatic** |
| dexmimicgen/transport | passing, 6 | every camera recorded per episode or held at the simulator's placement; joints from the record | none needed (per-episode records, or one setup) | reconstruct only (fast route; no check on simulated data) | 0.1 / 0.00 | 0 / 0.0 | none needed (simulation ground truth) | none | 10 eps, 10 fast; vs main: identical (float32 rounding) | **automatic** |
<!-- end generated -->

## Proof on samples

`experiments/production/prove.py`, 2026-11-18, on jpbl-s01-04 (at most 3 processes of 4
threads, GPU through the local gpu-slots wrapper with `NEED=4000`).

- **Episodes:** per row, 10 episodes drawn uniformly among the episodes never used before: not
  in any click or target set (every click JSON under the r4r cache and the audit tree) nor in a
  fitted sample of the priors. Many-root families: 2 roots × 5 episodes (SharpaDex, LingYu), 5
  roots × 1 episode (RoboBrain-X0). Videos missing from the delivery subset were fetched from the
  finerobotics HF repos into a node-local mirror and deleted afterwards.
- **Run:** `r4r produce ROOT RUNS --episodes … --shard-size 5 --gpu-run …`, no other input. The
  tables above give each row's outcome (routes, failed, NaN cameras, sync-flagged, frozen,
  corrected, fallback keys) and its measured cost.
- **Same result as the validated route.** (1) Checked clicks re-scored on `r4r produce` and on
  the validated commands run by hand with main's code (`r4r reconstruct --uncalibrated nan`,
  then `r4r correct` for G1), on the same episodes (`experiments/production/redraw.py`):

  | dataset | click set (episodes) | route exercised | `r4r produce` | validated commands, main | 
  |---|---|---|---|---|
  | agibot-world/g1-cohort-04 | `report-2026-11-17/g1fresh/clicks.json` (24) | fast + `r4r correct` top_head, same cached classifier | 15.0 px (n 40, p90 33.7) | 14.9 px (n 40, p90 33.7) |
  | droid/droid | `verify/clicks/droid__droid.json` (10) | recorded exteriors, fit check, light on flagged | 6.5 px (n 18) | 6.5 px (n 18) |
  | abc-130k/abc-640x480 | `verify/clicks/abc-130k__abc-640x480.json` (15) | station tops, light top | 13.7 px (n 21) | 13.7 px (n 21) |
  | molmoact2-yam/bimanual-yam | `verify/clicks/molmoact2-yam__bimanual-yam.json` (8) | per-run tops | 18.0 px (n 10) | 18.0 px (n 10) |

  These are the raw (unchecked) clicks of those sets, so the medians are not the status
  numbers; what matters is that both routes give the same drawn points. G1's 0.1 px is the
  per-episode correction fitted in a different process (same classifier, same gate).

  (2) Two sample episodes per row through `r4r reconstruct --uncalibrated nan` on main
  (`prove.py compare`): the largest camera and end-effector differences are in the sample column
  (`vs main`): identical on 94 of the 98 sampled roots (float32 rounding: ≤ 0.05° from the quaternion
  comparison, < 1 mm), every camera NaN in both on openneodata ur5e / flexiv, G1 differs by the
  per-episode correction (main compared before `r4r correct`), and ActionNet has no main output:
  `r4r reconstruct` cannot write a shard that mixes its groups' descriptions (fixed in
  `r4r produce`, below).
- **Timing:** the per-episode cost of the sample against the earlier records (`report-2026-11-17`
  `cost.csv`, same route): the light and fast routes cost what they did (DROID 13 -> 8.8 CPU-s,
  abc-848x480 5.0 -> 5.6, galaxea 8.7 -> 9.6, hiw-500 2.3 -> 2.2, G1 82.6 -> 68.5 with
  `r4r correct` and its 52 CPU-s check). `r4r check` dominates every real fast route and varies
  ±2× with the sampled episodes' lengths (g2-cohort-02 9.9 -> 39.2, rw-rl 6.7 -> 4.9-15.5). The
  "station" rows of the earlier table (5b28, flexiv, arx5, ur5e-real: 17-58 CPU-s) assumed a
  full solve for every uncalibrated setup; production leaves those cameras NaN, at 0.2-1.6
  CPU-s. molmoact2's light route is 21 CPU-s, not 59 (6 bursts, not 12). GPU: only G1 uses it,
  0.83 GPU-s per episode marginal (1.45 with DINO loading per shard of 5; ~0.8 at production
  shards of 1,000) plus 16 GPU-s once for the classifier.

**Failures found and fixed.**
- **ActionNet** failed: its priors groups bring other robot descriptions (hand12 GR2, factory), so
  a shard mixing groups had columns of two widths (state 44 and 17) and `r4r reconstruct` could not
  write it (the whole shard lost). `r4r produce` now writes each group with its own description to
  `OUT/group-<name>/` (its own dataset after `r4r merge`), the rest to `OUT`
  (`produce.output_parts`). The same applies to robomind2 5b28's ARX group.
- **Checks skipped on real datasets that do not say they are real** (rw-rl r1lite: `meta/episodes`
  has no `source/is_simulation`): the checks now run unless the dataset says it is simulated;
  simulated datasets that do not say so (robocasa365, fetchman, robotwin) are listed in
  `priors/production.json` without checks.
- **First and last frames**: main's `usable_steps` (c7fd98e, landed tonight) leaves them out of
  every fit, pick and check; the station thumbnails (`data.setups.thumbnails`, the keying of
  `r4r stations`) still read frame 0 and now read frame 1.
- **`r4r correct` had never run over G1**: it is now a configured step with its classifier cached
  under a lock, so sharded workers share it.
- **RoboMIND ur5e-real's frozen states** (89 % of episodes) were covered and unflagged: the frozen
  check now runs by default and flags them (9 of the 10 sample episodes).

**Seen, not a production failure:** fetchman episodes whose data were fetched from the current
HF release failed (`observation.joint_pos` missing: that release renames the columns to
`publisher.observation.*`); on the delivered data files all 10 run (fast). Production reads the
delivery; a re-delivery from the current release would need the priors' joint map moved to the
new names. Kuavo walking episodes fail by design (base not calibrated), with the reason.

## Automatic per-episode error detector (2026-11-18)

Every camera of every episode gets a verdict at finalize: `ok`, `flagged` (with its reasons),
`unchecked` (posed, nothing judged it) or `nan` (no pose) (`verdicts.parquet`, `flags.parquet` `qa_cameras`, `meta/episodes` `r4r/camera/<cam>/verdict`; [output
spec](output-spec.md)). Calibration against checked clicks:
[verification](verification.md#automatic-per-episode-error-detector-2026-11-18).

- **The rule (CPU, no GPU):** a camera is flagged when its episode is not `valid` (sync or
  frozen), the light route's fit check flags it, its setup took the dataset fallback,
  `r4r correct` found a turn past its gate, or `r4r check`'s camera error estimate is over
  20 px at 512 px wide (`qa.check_px`), or (since the late run of 2026-11-18) its per-camera
  `risk` is over `qa.risk_p` (section below). Wrist cameras are judged only by the episode
  rules.
- **SAM 3** runs only on scene cameras without a CPU estimate (`qa.masks: nocam`; 0.1 % of the
  calibration's scene cameras); its `mask_m2d` > 3 px (`qa.flag_px`) flags those. Where both
  exist, the masks add one point of residual for 12 points more flags, so they are not run
  (`qa.masks: all` turns them on).
- **What it buys, passing datasets** (1,063 clicked scene cameras): 28 % flagged; among the
  unflagged, 7 % are > 30 px (11 % before), 2 % > 50 px (5 %) and 0 % > 100 px (2 %).
  No threshold reaches a near-zero residual at 30 px (the floor is ~5-6 % with half the
  cameras flagged): a 30-50 px click error is mostly a per-frame fingertip error the checks do
  not see. Gross errors (> 100 px) are flagged: 15 of 17.
- **Cost.** The rule reads `r4r check` (sync, camera estimate) and the frozen check, both
  already production steps; finalize adds nothing measurable. Measured on HF Jobs cpu-upgrade
  ($0.03/h for 8 vCPU, one thread per worker), `check` + `frozen` cost 0.4-67 CPU-s per episode
  (AgiBot G1: 67 s, 8 cameras), **$0.007 per 1k episodes on average, $19.7 over the 2.64 M
  episodes of the datasets below**; G1 alone is $12.0 of it. SAM 3 on the cameras without a CPU
  estimate: ~43 k frames, ~$2 on H200 ($42 per million frames, 33 frames/s). SAM 3 on every
  scene camera would be ~$900 (21 M frames at 6 per camera), outside the ~$50 budget.
- **Per dataset** (the calibration sample: clicked episodes, re-run on the current priors;
  small samples, so a 0 % is an upper bound of a few percent, not a zero). The projected
  residual of a dataset is its sample's share among the unflagged; the flagged share is its
  sample's (the clicked episodes are random episodes of the dataset, some sets on facing or
  reaching frames, which are harder than average):

| dataset | status | scene cameras in the sample | flagged | > 30 px among unflagged (before) | > 50 px among unflagged (before) | detector CPU-s per episode (`check` + `frozen`, HF cpu-upgrade, 1 thread) | $ per 1k episodes | episodes | $ all episodes |
|---|---|---|---|---|---|---|---|---|---|
| abc-130k/abc-640x480 | passing | 29 | 0 % | 3 % (3 %) | 0 % (0 %) | 5.4 | 0.006 | 74,346 | 0.41 |
| abc-130k/abc-848x480 | passing | 22 | 5 % | 5 % (5 %) | 0 % (0 %) | 4.8 | 0.005 | 21,418 | 0.11 |
| actionnet/actionnet | passing | 34 | 68 % | 0 % (0 %) | 0 % (0 %) | 12.4 | 0.013 | 32,008 | 0.41 |
| agibot-world/g1-cohort-04 | passing | 51 | 41 % | 7 % (20 %) | 3 % (16 %) | 67.5 | 0.070 | 171,013 | 12.03 |
| agibot-world/g2-cohort-01 | passing | 57 | 14 % | 6 % (9 %) | 2 % (4 %) | 36.3 | 0.038 | 29,145 | 1.10 |
| airoa-moma-5k/airoa-moma-5k | passing | 61 | 59 % | 8 % (15 %) | 0 % (0 %) | 1.0 | 0.001 | 1,184,240 | 1.20 |
| dreamdojo-gr1/whole-body | passing | 48 | 58 % | 30 % (29 %) | 5 % (2 %) | 5.3 | 0.006 | 22,143 | 0.12 |
| droid/droid | passing | 34 | 6 % | 3 % (3 %) | 0 % (0 %) | 2.9 | 0.003 | 95,658 | 0.29 |
| galaxea-open-world/r1-lite | passing | 55 | 18 % | 7 % (11 %) | 0 % (2 %) | 11.0 | 0.011 | 20,551 | 0.24 |
| molmoact2-yam/bimanual-yam | passing | 76 | 17 % | 5 % (8 %) | 0 % (0 %) | 5.5 | 0.006 | 32,246 | 0.19 |
| open-x-embodiment/fractal20220817 | passing | 48 | 12 % | 5 % (4 %) | 2 % (2 %) | 0.5 | 0.001 | 87,212 | 0.04 |
| open-x-embodiment/language-table | passing | 17 | 47 % | 0 % (6 %) | 0 % (0 %) | 1.0 | 0.001 | 442,226 | 0.47 |
| openneodata/arx5 | passing | 65 | 12 % | 5 % (8 %) | 2 % (2 %) | 4.6 | 0.005 | 31,993 | 0.15 |
| openneodata/ur5e | passing | 20 | 85 % | 0 % (0 %) | 0 % (0 %) | 0.9 | 0.001 | 32,987 | 0.03 |
| realsource-world/realsource-world | passing | 38 | 8 % | 17 % (16 %) | 11 % (11 %) | 11.9 | 0.012 | 26,211 | 0.33 |
| robocoin/lane102-galbot-g1 | passing | 21 | 29 % | 0 % (5 %) | 0 % (0 %) | 4.2 | 0.004 | 3,551 | 0.02 |
| robointer-droid/robointer-droid | passing | 44 | 30 % | 3 % (5 %) | 0 % (2 %) | 2.9 | 0.003 | 95,378 | 0.28 |
| robomind/agilex-real | passing | 30 | 3 % | 14 % (13 %) | 0 % (0 %) | 2.1 | 0.002 | 9,899 | 0.02 |
| robomind/ur5e-real | passing | 17 | 65 % | 33 % (12 %) | 17 % (6 %) | 1.9 | 0.002 | 25,721 | 0.05 |
| robomind2/agilex-5b28c0d50bec | passing | 80 | 86 % | 18 % (42 %) | 18 % (39 %) | 2.0 | 0.002 | 21,678 | 0.05 |
| robomind2/dual-franka-real-all-tasks | passing | 58 | 0 % | 0 % (0 %) | 0 % (0 %) | 10.0 | 0.010 | 78,516 | 0.82 |
| rw-rl/r1lite-plug-charger-to-power-strip | passing | 20 | 25 % | 0 % (0 %) | 0 % (0 %) | 20.1 | 0.021 | 2,308 | 0.05 |
| rw-rl/r1lite-spray-bottle-head-install | passing | 21 | 48 % | 18 % (10 %) | 0 % (0 %) | 19.2 | 0.020 | 3,053 | 0.06 |
| rw-rl/r1lite-tissue-box-replace | passing | 12 | 8 % | 9 % (17 %) | 0 % (0 %) | 16.6 | 0.017 | 4,012 | 0.07 |
| trex/trex | passing | 25 | 4 % | 0 % (0 %) | 0 % (0 %) | 10.9 | 0.011 | 5,464 | 0.06 |
| xvla-soft-fold/xvla-soft-fold | passing | 79 | 0 % | 10 % (10 %) | 1 % (1 %) | 4.4 | 0.005 | 1,542 | 0.01 |
| agibot-world/g2-cohort-02 | close | 20 | 45 % | 9 % (35 %) | 9 % (20 %) | 51.7 | 0.054 | 12,759 | 0.69 |
| deco50/body35 | close | 9 | 89 % | 0 % (22 %) | 0 % (11 %) | 4.0 | 0.004 | 7,100 | 0.03 |
| hiw-500/hiw-500 | close | 22 | 55 % | 30 % (18 %) | 0 % (0 %) | 2.4 | 0.003 | 24,094 | 0.06 |
| humanoid-everyday/h1 | passing (shift-fixes-5 left-arm offsets: held-out fingertips 7.1 px median, p90 10.5, 31 never-used episodes) | 8 | 88 % | 100 % (25 %) | 0 % (12 %) | 10.8 | 0.011 | 4,885 | 0.05 |
| robocoin/lane02-agilex-cobot-magic | close | 80 | 38 % | 28 % (50 %) | 14 % (28 %) | 3.7 | 0.004 | 16,258 | 0.06 |
| robocoin/lane100-leju-kuavo-4 | close | 14 | 100 % | — (100 %) | — (50 %) | 9.7 | 0.010 | 16,485 | 0.17 |
| robocoin/lane104-agilex-cobot-magic | close | 38 | 50 % | 42 % (37 %) | 16 % (16 %) | 3.3 | 0.003 | 8,537 | 0.03 |

### Per-camera risk and the end-effector check (2026-11-18, late)

Calibration, per-dataset tail and residuals: [verification](verification.md#error-tail-and-per-camera-risk-2026-11-18-late).

- **Risk (on by default, CPU):** the `qa` step writes, per scene camera, the farthest reach of a
  TCP drawn in it (`reach` rows, `r4r.checks.tips.reach_rows`); at finalize every scene camera
  gets `risk` = p(click error > 30 px at 512) from `r4r check`'s estimate, that reach and the
  dataset's calibrated tail (`priors/qa-risk.json`), and the reason `risk` when it is over
  `qa.risk_p` (default 0.109). Passing datasets, held-out halves: the flagged share goes from
  28 % (CPU rule) to 43 %; among the kept cameras 5.1 % are over 30 px (6.5 % before) and 1.0 %
  over 50 px (1.6 %); recall 73 % / 88 % (57 / 76 %). `qa.risk_p` 0.053: 58 % flagged, 4.2 % /
  0.8 % kept; 0.042: 65 %, 3.9 % / 0.8 %. A dataset not in the table takes the pooled tail
  (0.11). `"risk_p": 1` reports the risk without flagging; `"risk": false` turns it off.
- **Cost of the risk:** ~0.13 CPU-s per episode on the cluster (5b28 smoke run: `qa` 0.133
  CPU-s per episode), no GPU; ~$0.6 for the 2.64 M episodes of the passing and close real
  datasets on HF cpu-upgrade.
- **End-effector check (off by default):** `qa.tips: K` masks, per camera, K frames (each arm's
  farthest reach and nearest approach, then spread), one crop of 4 × 96 px (at 512) around each
  drawn TCP, with the SAM 3 engine at `qa.tip_size` (336) px (`r4r.checks.tips.segment_crops`,
  `python -m r4r.checks.tips segment`), scored per frame and arm into `tips-<k>.parquet`
  (episode, camera, frame, arm, five float16 scores: ~40 bytes per row), and flags a camera
  (`tips`) whose worst frame's `ee_m2r` is over `qa.tip_px`. It adds ~0.02 AUC to the risk on
  the clicked frames and nothing per camera on its own frames, so it is not run.
- **Its cost, measured:** HF pilot `qatips-abc640-rtx` (rtx-pro-6000, abc-640x480, 238 episodes
  done in 14 shards before cancelling, `qa.tips: 4`): 15.9 crops per episode (top and two
  wrists), 3,780 crops in 218 s of mask time plus 102 s of model loads, i.e. 1.3 GPU-process-s
  per episode with a compile and a load per small shard: **$0.51 per 1k episodes as run**. At
  the engine's steady rate (284 crops/s compiled at 336, 'SAM 3 engine' above) with 1,000-episode
  shards: **$0.043 per 1k abc episodes**; ~5.6 crops per scene camera-episode at 4 frames, so
  ~$54 for the 3.6 M scene camera-episodes of the passing and close real datasets (wrists
  extra), above the ~$50 total target for no per-camera gain. Pilot spend ~$0.64 (one job,
  cancelled). Run log: `archives/qa-tail-2026-11-18.tar`.

## Hugging Face Jobs: runner, pilots and cost (2026-11-18)

Everything `r4r produce` does per episode, per file or per setup can run on Hugging Face Jobs,
reading the finerobotics repos. Pilots only (64-200 episodes or 6-8 setups per dataset); no full
dataset was run. Records (plans, per-job results and utilisation, collected outputs, local
references): `/e/project1/reformo/blanchon1/archives/hf-jobs-pilots-2026-11-18.tar`.

### The runner: `jupiter/hf/`

```bash
source jupiter/env.sh                     # then the r4r env's Python; `hf` logged in
H="$UV_PROJECT_ENVIRONMENT/bin/python jupiter/hf/r4r_hf.py"
$H bundle                                 # -> bundle id: wheel, pinned deps, priors, job scripts
# per-episode route: job i takes the shards k mod jobs = i of one selection
$H launch agibot-world/datasets/g1-cohort-04 --bundle ID --flavor cpu-upgrade --jobs 100 \
    # G1: its classifier is pinned in priors/production.json (`classifier`), copied into every job
# a calibration pass in two runs: SAM 3 masks on one GPU, then the fits on cheap CPUs
$H launch kai0/datasets/task_a--base --bundle ID --mode setup --flavor l4x1 --jobs 1 --masks-only --gpu-slots 3
$H collect RUN_A DEST --into PRIORS_COPY  # stages that write before masking (lane02's lag)
$H launch kai0/datasets/task_a--base --bundle ID --mode setup --flavor cpu-upgrade --jobs 8 --masks-from RUN_A
$H status RUN; $H cost RUN ...; $H cancel RUN
$H collect RUN DEST [--into priors]       # episodes: shards gathered + `--finalize only`;
                                          # setup: station blocks and table columns merged
```

- **Bundle** (`bundles/<id>/` in the private bucket `<you>/r4r-hf-jobs`): the r4r wheel built
  from a checkout, its dependencies pinned to `uv.lock` (`uv export`, extra `lerobot`, group
  `parity`; torch 2.14.1 from the CPU or CUDA 12.8 index by the machine, the lock's CUDA 13 pins
  dropped), the SAM 3 overlay's own pinned packages, `priors/` (`--overlay DIR` copies files
  over it), and the job scripts. Install on a job: 17-24 s (CPU), 39-51 s (GPU). The jobs read
  the priors through `R4R_PRIORS` (new in `r4r.data.priors`).
- **Data:** each job mounts its family's finerobotics repo read-only
  (`hf://datasets/finerobotics/<repo>` at `/delivery/<family>`) and links it at the cluster's
  delivery path, so only the bytes its episodes touch are read and the dataset names are the
  cluster's. Other cluster files the priors or descriptions name (another family's meshes,
  scratch side tables) are uploaded once to the bucket (`files/`) and linked at the same path.
  The HF files are the delivered ones (`meta/info.json` identical on the 7 pilot datasets;
  sha256 of 6 abc data/video files identical); Kai0's HF `info.json` renames
  `progress_gt` to `publisher.progress_gt`, which r4r does not read.
- **Modes.** `episodes`: `r4r produce --shard i/jobs --workers <vCPUs> --threads 1 --skip setup`,
  GPU steps (`r4r correct`) through `jupiter/hf/gpu-slot` (`--gpu-slots` at once) on a GPU
  flavour, else on the CPU. `setup`: whole setups assigned to jobs, and inside a job to
  processes each with its own priors copy (the stages write the priors), `r4r produce
  --setup-only`. `--masks-only` (GPU: 2-3 processes, each loads SAM 3 once and masks many setups,
  the next episode's frames decoded while one is masked) and `--masks-from RUN` (CPU: the fits
  read those masks): `r4r produce --masks DIR --masks-only` / `--masks DIR`.
- **Measured per job:** `result.json` (episodes or setups, work seconds, throughput) and
  `util.jsonl` every 5 s: CPU busy share of the job's cgroup cores (not `nproc`, which shows
  the host's 64 on cpu-upgrade; t4-small's cgroup has 3 cores, not 4), CPU and I/O pressure, GPU use and memory.
- **New in `r4r produce`** (used by the runner, usable on the cluster): `--setup-only`, `--masks`,
  `--masks-only`; the `lag` setup stage (`r4r.setup_lag`: per setup, `samples` episodes
  reconstructed, the windowed wrist sync, the median of the episodes classed `offset` or
  `in sync` written as `time_offset` with `lag_episodes`); the silhouette stage's `kept`
  (frames masked per episode); config entries for lane02 (`lag` then `silhouette`, 8 frames)
  and molmoact2 (`silhouette` per run, the 2026-11-18 night gate). `r4r segment` runs on the
  CPU when there is no GPU, bf16 only where the GPU has it (fp32 on T4), batch
  `R4R_SAM3_BATCH`.

- **`episode_silhouette` setup stage** (`r4r.setup_episode_silhouette`, 2026-11-18, Full Folding): a
  static camera re-placed every episode, fitted per episode from SAM 3 masks of 10 frames (focal and lens
  held, seeds = the dataset's calibration cameras), gated on the silhouette loss; a passing pose is written
  as the episode's recorded pose (`x, y, z, qw, qx, qy, qz` in the episodes table: fast route), a failing
  episode keeps the camera NaN; `sil_loss.<camera>` marks every tried episode.
  Since 2026-11-19 it serves any static camera re-placed between setups: `seeds: "stations"`
  (every calibrated pose of the camera in the priors: dataset, station blocks, episodes-table
  records; `seed_cap`), `screen` (fit only the seeds of lowest loss), `wide` (metres, degrees,
  count: candidates far around the seeds, screened, for setups unlike every calibrated one),
  `uncovered` (only episodes the route leaves the camera uncalibrated in), and `check_px`: a
  second gate, `r4r check`'s camera estimate on the episode reconstructed with the new pose must be
  finite and at most `check_px` at 512 px wide (`sil_check.<camera>`); the fit poses the robot with
  the episode's own joint and time offsets.

### Pilots per flavour

Prices from `hf jobs hardware` (2026-11-18): cpu-upgrade 8 vCPU $0.03/h, cpu-xl 16 vCPU
$1.00/h, t4-small 4 vCPU (3 in the cgroup) $0.40/h, l4x1 8 vCPU $0.80/h. Per vCPU-hour
cpu-upgrade is 17× cheaper than cpu-xl and 27× cheaper than l4x1.

| dataset (work) | flavour | units | work s | throughput | CPU / GPU use | $ per 1,000 units |
|---|---|---|---|---|---|---|
| G1 g1-cohort-04 (reconstruct, `r4r correct`, checks) | **cpu-upgrade** (8 × 1 thread, DINO on CPU) | 64 episodes | 873 | 0.073 episodes/s | 89 % / — | **0.11** |
| | cpu-xl (16 × 1) | 64 | 447 | 0.143 | 86 % / — | 1.94 |
| | l4x1 (8 × 1, DINO on the GPU) | 64 | 1,001 | 0.064 | 87 % / 0.5 % | 3.48 |
| | t4-small (4 × 1) | 64 | > 2,500 | < 0.024 (cancelled after 42 min, in its checks) | — | > 4.6 |
| abc-640x480 (fast, light, checks) | **cpu-upgrade** (8 workers, 25-episode shards) | 200 | 391 | 0.51 | 67 % / — | **0.016** |
| | cpu-upgrade (12 workers, 5-episode shards) | 200 | 438 | 0.46 | 62 % / — | 0.018 |
| DROID (recorded, fit check, light, checks) | **cpu-upgrade** | 200 | 373 | 0.54 | 67 % / — | **0.016** |
| Kai0 task_a (per file: SAM 3 + fit, gate) | l4x1, combined | 8 files | 281 | 102 files/h | 69 % / 15 % | 7.8 |
| | t4-small, combined | 8 | 704 | 41 /h | 86 % / 40 % | 9.8 |
| | cpu-upgrade, SAM 3 on CPU | 8 | > 1,400 | no file masked in 23 min (cancelled) | — | > 11 |
| | **l4x1 masks (2 slots) + cpu-upgrade fits** | 8 | 69 + 297 | 416 /h + 97 /h | 26 % / 51 %; 69 % / — | **2.2** |
| molmoact2 (per run: SAM 3 + fit, gate) | l4x1, combined | 8 runs | 521 | 55 /h | 72 % / 16 % | 14.5 |
| | cpu-upgrade, SAM 3 on CPU | 8 | > 590 | none masked (cancelled) | — | — |
| | **l4x1 masks (3 slots) + cpu-upgrade fits** | 8 | 112 + 376 | 257 /h + 77 /h | 35 % / 72 %; 84 % / — | **3.5** |
| lane02 (per setup: lag + SAM 3, 8 frames, two samples, fits) | **l4x1 masks + lag (3 slots) + cpu-upgrade fits** | 6 setups | 233 + 631 | 93 /h + 34 /h | 36 % / 70 %; 58 % / — | **9.5** |
| | l4x1, combined (3 frames, before `kept`) | 6 | 299 | 72 /h | 43 % / 20 % | 11.1 |
| arx5 (per setup: SAM 3, mirrored seeds, right base, two-sample gate) | l4x1, combined | 6 setups | 748 | 29 /h | 67 % / 7 % | 27.7 |
| | **l4x1 masks (2 slots) + cpu-upgrade fits** | 6 | 92 + 644 | 234 /h + 34 /h | 25 % / 64 %; 71 % / — | **4.3** |

- **Per-episode routes: cpu-upgrade.** Every route is CPU-bound (`r4r check` dominates), and on
  G1 the GPU flavour is slower than cpu-upgrade (DINO's share is small: about 3 s per episode on
  a GPU against 52 CPU-s of checks). Workers = vCPUs × 1 thread: 89 % CPU on G1; 67 % on the
  fast pilots, which gave each worker one shard, so the last shard set the wall time (I/O
  pressure 9-19 % from the lazy repo reads). Oversubscribing (12 workers) and smaller shards
  were slower (per-shard model loading). In a full run each worker has many shards.
- **Calibration passes: masks on l4x1, fits on cpu-upgrade.** SAM 3 needs a GPU (on 8 CPU
  cores it did not finish one file of 48 frames in 23 min), but on the combined l4x1 pass the
  GPU is idle 80-93 % of the time while the CPU fits run. Given the same masks, the fits are
  bit-identical across machines (Kai0, molmoact2, lane02, arx5: same verdicts, same cameras to
  the millimetre between the combined l4x1 run and the cpu-upgrade fits), so splitting changes
  nothing but the price: 3.5-6.5× cheaper.

### Same result as on the cluster

| dataset | compared with | episodes / setups | result |
|---|---|---|---|
| G1 g1-cohort-04 | local `r4r produce`, worktree code, same classifier, DINO on CPU | 10 episodes | routes, sync flags, corrections applied identical; corrected top_head ≤ 0.34° apart (median 0.04°; gate 6°) |
| abc-640x480 | local run and the production archive | 10 | flags identical (one sync ρ 0.857 against 0.828, both unflagged); held cameras identical; the 3 light-route top cameras ≤ 6.5 mm / 0.4° apart |
| DROID | local run (= the production archive) | 10 | 7 identical; **3 change route** (fit check: 46930 HF light / local fast, 63691 and 67013 HF fast / local light); **after the fix (below): the 10 agree, 199 of 200** |
| Kai0 task_a | local stage on the same 2 files (HF mirror of their videos) | 2 files | c0-f011 fails on both (precision 0.69); c0-f120 passes on HF (IoU 0.46 L4, 0.41 T4) and fails locally (IoU 0.37, then 0.39 on a rerun): on the gate, and the local reruns differ from each other; cameras 1-2 cm apart |
| arx5 | local stage | 1 setup | same verdict (auto-104, scatter 6.7 px), cameras 1.7 cm apart |
| lane02 | the 3 hand-written lag-aware setups, blocks removed and refitted | 3 setups | lag -9 frames on all three, as written; sample-A cameras 0.5 / 0.8 / 2.1 cm from the written ones |

- **Why outputs are not bit-identical:** the decoded frames differ by up to 2 grey levels per
  pixel between the x86 jobs and the aarch64 nodes (mean 0.7; YUV to RGB rounding, same frames,
  same files). Fits on a few pixels move by millimetres (the light route, `r4r correct`).
  **DROID's fit check was not robust to it:** its `check_px` changes from 7.6 to 87 px (63691)
  and 3.6 to 10.0 px (33936) with that noise, so the fast/light choice of borderline episodes
  depended on the machine (a property of the check, not of HF). **Fixed (2026-11-18, DROID's
  `fit_check: {"confirm_px": 15}`):** the sensitive part is the exterior pair's match set: 13-60
  matches, often half of them wrong (30-130 px off the record *and* off the light-solved poses:
  `check_after_px` ≈ `check_px` on flagged episodes), so the median sits between the two modes.
  On 46 episodes × 4 draws of ±1 grey level of decode noise, the median verdict flipped on 18;
  a 25 % quantile or a median over moments flipped too (no threshold with a margin). Now a
  flagged episode keeps its records unless the light solve brings the matches closer by more than
  15 px, the median of the per-match paired differences (`rago.light.gain`): wrong matches cancel.
  Records that fit (light solve 1-5 cm away) gain -7 to 13 px, episode 3066 (record 11 cm off)
  23-59 px. On the 200 pilot episodes, HF (x86) and JUPITER: same route on 199 (all 10 of the
  comparison above; light 1 and 2 of 200 instead of 57), gains 1.4 px apart (median); 12186
  differs (gain 35 local / 12 HF: its light solve itself moves). The light solve still runs on
  every flagged episode, so the cost is unchanged. Records with a subtler error are no longer
  sent to the light route (18496 exterior 1, 6 cm off: gain -15 to 10 px); the median flagged it
  together with about a third of the episodes whose records fit. SAM 3 masks also vary between runs on the same GPU (Kai0 c0-f120:
  0.37 / 0.39 IoU locally); a setup near its gate can flip.
- **Found and fixed on the way:** the priors' robot descriptions name their meshes by absolute
  cluster path (3,329 references into the delivery tree, 91 into scratch); without them a job
  draws no robot and every static-camera check is NaN. The runner links those paths on the job.
  The Kuavo refit fetched `meta/` into the same path, so it was not affected.

### What the pilots say about the passes

- **Kai0 task_a:** 6 of 8 files written (15 of 18 in round 7). **molmoact2:** 7 of 8 runs
  written (IoU 0.68-0.77, scatter 2.7-5.9 px); runs need their keys first: `r4r stations
  molmoact2-yam/datasets/bimanual-yam top --write` over every episode (29 CPU-min on the
  cluster; the pilot keyed episodes 3,000-6,999, which left the 22 fitted runs' keys unchanged).
- **lane02:** 1 of 6 written at first: the second-sample check (`agree_px`) compared the two
  fits over a box set for arx5, which lies 0.5-0.8 m below lane02's jaws (21-33 px for setups the
  hand run found 3-5 px apart). The box is now per dataset (`gate.workspace`, required with
  `agree_px`; arx5 keeps its box; lane02's is the 5-95 % range of both arms' jaw bodies seen by
  cam_high over 18 episodes of the 6 setups, `[[0.45, 0.72], [-0.25, 0.2], [0.8, 1.03]]`), and
  the record keeps the second fit's pose. Re-pilot on the same 6 setups and masks (fits on
  cpu-upgrade, $0.007): **4 of 6 written** (second samples 2.6-4.1 px apart; 628 and 3774 land
  0.5 / 0.9 cm and 0.5 / 0.6° from the hand-written cameras); 7732 rejected (26 px apart),
  12655 by its scatter (3.4 cm).
- **arx5:** 0 of 6 written (held-out scatter 4.3-6.7 px against 4.2), as in its validation (1 of 3).

### hy-embodied `hand_rotation`: cost per episode (2026-11-18)

The setup stage that gives hy-embodied's cam_high its rotation per episode (`r4r.setup_hands`,
`priors/onboarding/umi.md`) runs SAM 3 on 8 frames of each of 250,533 episodes. First version: SAM 3
at its native 1,008 px input, images through the processor on the CPU, full-size masks, 8 images
per forward, one model load per 500 episodes. Now (`r4r hands`, `src/r4r/rago/hands.py`):

- **input 336 px** (a multiple of 336: the backbone's windows are 24 patches; 504 pads to 672 and
  costs as much). The frames are 424 × 240, so 1,008 was a 4× upsampling;
- **GPU-side preprocessing** (resize, normalise), the text prompt embedded once, **centroids
  reduced on the GPU** from the mask decoder's low-resolution masks (only centroid, area, box and
  score leave the GPU; centroids within 0.3 px of the full-size ones);
- **batches across episodes** (64-128 images), bf16 (fp32 on T4 / CPU), one model load per job
  or per 5,000 episodes on the cluster;
- **decoding in DataLoader worker processes** (each seeks to its 8 frames), prefetched and
  pinned, overlapping the GPU; frame counts from `meta/episodes` (no data-file reads);
- HF mode `hands` (`jupiter/hf/r4r_hf.py launch … --mode hands`): a few long-lived jobs, each a
  contiguous slice of episodes, one SAM 3 pass, then the solve on every core; one
  `rows.parquet` per job, merged by `collect --into`.

Rejected: 4-6 frames (fresh pass rate 22-23 of 24 against 24, pilot 35-38 of 41), 504 px (no
saving), `torch.compile` (fails on the cluster's aarch64 Triton; left to the shared SAM 3 engine,
which compiles: see 'SAM 3 engine' below).

**Accuracy** (checked jaw-tip clicks, `priors/onboarding/umi.md`): unchanged. 1,008 px: 9.8 px
(n 121), pilot 39 / 41, fresh 24 / 24. 336 px, cluster: 10.0 px, 38 / 41, 24 / 24. 336 px on HF
(A10G, x86 decode): **9.9 px** (p90 27.5), 39 / 41, 24 / 24; 944 of 1,000 random episodes pass.

**HF pilots** (1,000 episodes per GPU job; seconds per 1,000 episodes of job work after the install;
`$` = that × the flavour's price):

| flavour | dtype | episodes | SAM 3 forward s | decode wait s | solve s | job s / 1k | GPU util | $ / 1k episodes |
|---|---|---|---|---|---|---|---|---|
| l4x1, **first version** (1,008 px, batch 8) | bf16 | 200 | 2,187 | (in line) | — | ~2,200 | — | **0.49** |
| l4x1 | bf16 | 1,000 random | 218 | 3 | 32 | 277 | 78 % | 0.062 |
| a10g-small, 3 decode workers | bf16 | 1,000 random | 149 | 340 | 87 | 600 | 29 % | 0.167 (I/O-bound) |
| **a10g-small, 16 decode workers** | bf16 | 1,000 contiguous | 149 | 4 | 6 | **185** | 78 % | **0.051** |
| t4-medium | fp32 | 1,000 random | 1,312 | 2 | 39 | 1,383 | 95 % | 0.23 |
| t4-small | fp32 | 1,000 random | 1,387 | 4 | 108 | 1,528 | 91 % | 0.17 |
| cpu-upgrade | fp32 | 100 | 12,892 | 45 | 56 | 13,272 | — | 0.11 |

- Decoding from the mounted repo is latency-bound (0.3-1.1 s per episode of worker time, CPU
  15-43 % busy): it needs ~16 decode processes even on 4 vCPUs. Contiguous slices (as a real run
  takes them) also make the solve 5-15× cheaper (the episodes share data files).
- **Full run projection** (250,533 episodes, a10g-small, 16 decode workers, contiguous slices):
  185 s per 1,000 → **12.9 machine-h, ~$13** (+ ~2 min install and model download per job: 10 jobs
  of ~1.3 h add ~$0.3). L4: ~$14. Before: ~2,200 s per 1,000 on L4, ~$122. Stage-level saving:
  ~9.5×. SAM 3's forward is 80 % of the job; the ≤ $8 target needs the shared SAM 3 engine
  (compile, CUDA graphs, fp8), which `r4r.rago.hands` is written to take.
- Pilot spend $0.89 (7 jobs). HF jobs default to 16 decode processes (`job.py`). Records (each
  job's `result.json`, `util.jsonl`, `rows.parquet`; the local benchmarks):
  `archives/hands-cost-2026-11-18.tar`.

**Full pass (2026-11-19).** rtx-pro-6000, `R4R_SAM3_FP8=1`, 336 px, batch 128, bundle from main
b5d40aa + `--mirror` (bucket `finerobotics/r4r-prod`, run `hyhands-full-a720`). Pilots on
3,000 contiguous episodes per job (seconds of the SAM 3 pass, after install, load and compile):

| decode | threads | frames/s | decode wait s | GPU util | $ / 1k episodes (the pass, download included) |
|---|---|---|---|---|---|
| mount | 192 | 100 | 188 | 21 % | 0.061 |
| mount | 92 (the default, `4 × cores`) | 116 | 156 | 23 % | 0.053 |
| mount | 32 | 166 | 94 | 34 % | 0.037 |
| mount | 16 | 229 | 54 | 45 % | 0.027 |
| mount | 8 | 217 | 60 | 41 % | 0.028 |
| **`--mirror`** (4.2 GB in 15 s), 16 threads | 16 | **470** | 1 | 94 % | **0.017** |

- Seeking through the mount is latency-bound and gets *slower* with more threads (more opens of
  the same files): the 358 frames/s measured on 600 episodes was not reached on 3,000. `--mirror`
  (`job.py` `mirror`: the slice's cam_high videos and data files downloaded whole, ~390 MB/s,
  then read locally) makes the pass GPU-bound; rows identical to the mount's (6,000 episodes:
  same verdicts, same pairs, rotations equal).
- **Full run:** 250,533 episodes, 6 jobs (41,756 each: mirror 65 GB in 170 s, SAM 3 708 s of
  which 6 s waiting, solve 16 s on 23 cores), ~1,045 s each, launch to last job done ~19 min:
  **1.74 machine-h, $4.78** ($0.019 per 1k episodes, $2.39 per 1M frames with the downloads and
  installs). Pilots $1.70 (7 jobs). Every episode has a row: **234,253 pass** the gate (93.5 %,
  89 to 94 % per tenth of the index), 16,280 keep cam_high NaN (9,269 with < 12 matched hands,
  7,011 over the 14 px residual). Against the 85 earlier rows: 84 of 85 verdicts agree,
  rotations 0.36 deg apart (median; p90 0.83, max 2.0: the 336 px fp8 engine against the 1,008 px
  pipeline), episode 55461 now fails (2 matched hands).

### SAM 3 engine: frames per dollar (`r4r.sam3_engine`, 2026-11-18)

One SAM 3 batch engine for every stage that segments frames by a text prompt:
`src/r4r/sam3_engine.py`. `r4r hands` (`hand_rotation`), `r4r segment` (the `silhouette`
stage) and the mask QA (`r4r.rago.segment.segmenter`) run on it.

```python
from r4r.sam3_engine import Sam3Engine, defaults, stream
engine = Sam3Engine(["hand"], size=336, want="instances", batch=128, **defaults())
found = engine(frames)["hand"]          # frames: uint8 [N, H, W, 3] (list, array or tensor)
found.instances[i]                      # [{c: [u, v], area, score, bbox}, ...] frame px
Sam3Engine(["robot arm"], want="masks")(frames)["robot arm"].masks   # per frame bool [H, W]
for key, found in stream(engine, keys, decode):   # decode(key) -> frames; keys in order
    ...
```

- **What it changes against the processor pipeline:** the text is embedded once per prompt and
  passed to the forward as an input, so one compiled graph serves every prompt; the backbone
  runs once for all prompts; resize (the processor's uint8 antialiased bilinear) and normalise on
  the GPU; a fixed batch (the last one padded) so `torch.compile` sees one shape; the backbone's
  q/k/v in one linear, its rotary tables computed once, SDPA called directly; `want="boxes"`
  skips the mask decoder; instances and masks reduced on the GPU (centroid, area and mask box of
  each kept instance, or the union bit-packed), thresholded as `post_process_instance_segmentation`
  does; optional fp8 linear layers in the backbone (`fp8=True`, Ada/Hopper/Blackwell).
- **`torch.compile`** works on the cluster (GH200) and on HF: two patches in the engine (the
  decoder's box sine encoding floor-divides a bf16 `arange`, for which Triton has no `isinf`;
  its relative-position grid is an `arange` of tensor sizes, a graph break) and a C compiler in
  the HF image (`jupiter/hf/entry.sh` installs gcc on GPU jobs with SAM 3). Compiling costs
  60-120 s once per process. `max-autotune` (CUDA graphs, autotuned GEMMs) adds 5 % on L4 for
  280 s of compile: not the default.
- **Decoding:** `stream` decodes with threads (seek-decoding is waiting on reads; PyAV releases
  the GIL), 4 consecutive keys per task, and a thread keeps its last 8 video files open
  (`r4r.data.lerobot.keep_open`): episodes stored in one file share its open and index parse
  (hy-embodied on GPFS: 17.9 -> 6.8 ms per frame, identical frames). HF cpu-upgrade (8 vCPU)
  decodes hy-embodied's picks at 274 frames/s with 32 threads, 86 with 16 processes.
- **Settings** (environment, read by `defaults()` and passed to HF jobs by `r4r_hf.py`):
  `R4R_SAM3_COMPILE` (default on when a GPU and a C compiler are there), `R4R_SAM3_FP8` (default
  off), `R4R_SAM3_BATCH` (`r4r segment`: 32), `R4R_SAM3_SIZE` (`r4r segment`: 1008),
  `R4R_SAM3_WORKERS` (decode threads, 32). `r4r hands`: `--size 336 --batch 128 --workers 32`.

**Quality** (fixture: 4 sets × 96 frames, never the first or last frame of an episode:
hy-embodied cam_high "hand" and "tool" (its hand-held UMI grippers: SAM 3 scores "gripper" near 0
on them and on OpenNeo's UMI wrist views), molmoact2 YAM top and OpenNeo ARX5 third_view "robot
arm"; `experiments/sam3_engine/`). Against the current pipeline (processor, 1008 px, bf16, batch 8)
on GH200: union-mask IoU, per reference instance the distance to the nearest centroid (median /
p90 px), and the downstream `hand_rotation` solve of the 12 hands episodes (camera rotation
difference to the reference solve, gate verdicts):

| level | hands IoU | YAM IoU | ARX5 IoU | tool IoU | hand centroid px (median / p90) | arm centroid px (median / p90) | `hand_rotation`: verdicts, rotation |
|---|---|---|---|---|---|---|---|
| the pipeline run again | 0.9998 | 0.9996 | 0.9996 | 0.986 | 0.00 / 0.02 | 0.01 / 0.06 | 12 / 12, 0.001° |
| engine 1008, bf16 (eager or compiled) | 0.995 | 0.983-0.994 | 0.990 | 0.971 | 0.04 / 0.15 | 0.1 / 0.6 | 12 / 12, 0.02° (max 0.35°) |
| engine 1008, fp8 | 0.992 | 0.968 | 0.973 | 0.936 | 0.05 / 0.18 | 0.13-0.26 / 0.9-1.3 | 12 / 12, 0.01° |
| engine 672 | 0.923 | 0.849 | 0.836 | 0.753 | 0.41 / 1.2 | 0.9-2.0 / 18-63 | 12 / 12, 0.13° (max 0.57°) |
| engine 336, bf16 | 0.815 | 0.744 | 0.702 | 0.599 | 1.15 / 3.4 | 3.7-4.4 / 54-133 | 12 / 12, 0.28° (max 1.8°) = 1.1 px |
| engine 336, fp8 | 0.815 | 0.744 | 0.693 | 0.590 | 1.16 / 3.2 | 3.8-4.2 / 54-127 | 12 / 12, 0.31° (max 1.6°) = 1.2 px |

- The engine at 1008 is the pipeline within its noise (IoU ≥ 0.97, centroids ≤ 0.2 px; the
  remaining difference is the GPU resize and batch composition: instances near the 0.4 score
  flip). fp8 at 336 against bf16 at 336: hands IoU 0.975, centroids 0.14 px.
- **Robot-arm masks need 1008** (silhouette, QA): at 336 a quarter of the IoU goes, and the p90
  centroid moves 50-130 px (instances merge or split). **Hand centroids keep at 336**: 1.1 px
  median, the solve moves 1 px, the same gate verdicts (as `r4r hands` found on clicks: 10.0 px
  against 9.8). T4 runs fp16 (no bf16): same agreement as bf16 elsewhere (hands IoU 0.816 at 336
  against its own 1008 baseline).

**Throughput per HF flavour** (prices from `hf jobs hardware`, 2026-11-18; frames/s of the GPU
part on fixture frames in a loop, model loaded and compiled; `$ / 1M` = price / frames/s;
end-to-end = `stream` on 600 contiguous hy-embodied episodes × 8 frames read from the mounted
repo, decode threads, the hands at 336):

| flavour ($/h) | pipeline 1008 (batch 8) | engine 1008 compiled | engine 1008 fp8 | engine 336 compiled | engine 336 fp8 | end-to-end hands 336 |
|---|---|---|---|---|---|---|
| t4-small (0.40) | 2.2 f/s, $51 | 2.8, $40 (fp16) | — | 22.6, $4.93 (eager; compile no gain) | — | 27.6 f/s, **$4.03** |
| l4x1 (0.80) | 3.7, $61 | 5.5, $40 | 4.2, $52 | 39.4, $5.64 (max-autotune 41.2, $5.39) | 29.3, $7.58 | 41.9 (16 processes, earlier run) |
| a10g-small (1.00) | 5.1, $55 | 8.6, $32 | — | 59.8, $4.65 | — | 72.6 f/s, **$3.83** |
| a100-large (2.50) | 13.2, $53 | 27.9, $25 | — | 195.6, $3.55 | — | 73 (12 processes, decode-bound) |
| h200 (5.00) | 19.8, $70 | 67.0, $21 | 68.6, $20 | 474.7, $2.93 | 495.2, $2.80 | crashed (segfault, 64 threads; not rerun) |
| rtx-pro-6000 (2.75) | 4.5\*, $172 | 41.8, $18 | 53.7, **$14** | 284.5, $2.68 | 374.0, **$2.04** | 358.5 f/s (steady 472), **$2.13** |

\* the pipeline column times 96 frames including the first batches (RTX: mostly warm-up); the
H200's 33 frames/s measured elsewhere was a longer run of the same pipeline.

- GPU time at 336 (GH200 profile, compiled): GEMMs ~55 %, attention (cuDNN flash) ~18 %, fused
  element-wise 23 % (GELU 10 %). fp8 helps where GEMMs are fast in fp8 and the rest is not the limit (RTX PRO 6000 +31 %,
  H200 +4 %); on L4 it is slower (the per-row activation quantisation costs more than it saves).
- **Recommended:** hands-type work (centroids, 336 px): **rtx-pro-6000, `R4R_SAM3_FP8=1`,
  batch 128, 32-96 decode threads: $2.1 per 1M frames end-to-end** (a10g-small $3.8, t4-small
  $4.0 if the RTX is not available). Masks of robot arms (1008 px): rtx-pro-6000 bf16 ($18 per
  1M; fp8 $14 at IoU 0.97 against the pipeline) or h200 ($21).
- **What it means:** hy-embodied `hand_rotation` (250,533 episodes × 8 frames = 2.0 M frames):
  ~1.6 RTX-hours, **~$4.3** for SAM 3 (before: ~$13 on a10g-small with `r4r hands`' first
  batched version, ~$122 with the first version), plus installs and the CPU solve. Mask QA on
  the ~43 k frames without a CPU estimate (1008 px): ~$0.8 on rtx-pro-6000 (was ~$2 on H200).
- Pilot spend: $3.25 (19 jobs, all stopped). Records: `archives/sam3-engine-2026-11-18.tar`
  (fixture, every level's outputs and timings, HF logs).

### Cost of every dataset on HF Jobs

`jupiter/hf/cost_table.py docs/production.md` (the tables below). Per-episode routes on
cpu-upgrade: a dataset's projected cluster CPU-hours (this file's tables) times the measured
HF factor `K` (cpu-upgrade vCPU-s allocated per cluster CPU-s: G1 1.59, abc 1.47, DROID 1.70;
1.59 for the rows without a pilot), over 8 vCPUs; jobs of about 4 machine-hours (at most 100),
6 min overhead per job (install, model downloads, upload). Calibration passes: masks on l4x1,
fits on cpu-upgrade at the pilots' rates, for the setups or files not tried yet.

- **Not included, not in `r4r produce` yet** (asked 2026-11-18): Full Folding's per-episode base
  camera (main still writes it NaN, `nan_cameras: base`) and the statistical-QA lane's
  verification step. Each is a row to add from a pilot once its route lands in
  `priors/production.json`.
- **Prerequisite for molmoact2:** the run keys of every episode (`r4r stations ... --write`, 29
  CPU-min on the cluster, or one cpu-upgrade job).
- The rows without a pilot carry the factor of the measured routes (1.47-1.70); a dataset whose
  check or light solve behaves differently on x86 can differ by about that spread.

<!-- generated: jupiter/hf/cost_table.py -->
K (cpu-upgrade vCPU-s per JUPITER CPU-s): g1-cohort-04 1.59, abc-640x480 1.47, droid 1.70; other rows 1.59

| dataset | h | per-episode work | episodes/s per job (cpu-upgrade) | jobs | wall h | machine-h | $ |
|---|---|---|---|---|---|---|---|
| agibot-world/g1-cohort-04 | 2,620 | reconstruct, `r4r correct` (DINO on CPU), checks | **0.073** (pilot, CPU 89%) | 100 | 6.6 | 648.2 | 19.75 |
| robomind2/dual-franka-real-all-tasks | 178 | reconstruct (light solve), checks | — | 28 | 4.1 | 111.7 | 3.43 |
| airoa-moma-5k/airoa-moma-5k | 5,025 | reconstruct, checks | — | 16 | 4.0 | 61.8 | 1.90 |
| groot-x-embodiment-sim/panda-omron-base | 273 | reconstruct, checks | — | 13 | 4.0 | 50.3 | 1.55 |
| droid/droid | 512 | reconstruct (light solve), checks | **0.536** (pilot, CPU 67%) | 13 | 3.9 | 49.6 | 1.53 |
| abc-130k/abc-640x480 | 1,752 | reconstruct (light solve), checks | **0.512** (pilot, CPU 67%) | 11 | 3.8 | 40.3 | 1.24 |
| agibot-world/g2-cohort-01 | 516 | reconstruct, checks | — | 11 | 3.9 | 42.3 | 1.30 |
| molmoact2-yam/bimanual-yam | 704 | reconstruct (light solve), checks | — | 10 | 3.8 | 37.2 | 1.14 |
| robointer-droid/robointer-droid | 512 | reconstruct (light solve), checks | — | 9 | 3.9 | 34.6 | 1.06 |
| fineart/fineart | 1,718 | reconstruct, checks | — | 8 | 4.0 | 31.4 | 0.97 |
| lingyu/* | 139 | reconstruct, checks | — | 8 | 3.9 | 30.6 | 0.94 |
| open-x-embodiment/language-table | 196 | reconstruct, checks | — | 8 | 3.9 | 30.4 | 0.94 |
| syngrasp-1b/syngrasp-1b | 11,292 | reconstruct, checks | — | 8 | 3.8 | 29.4 | 0.91 |
| agibot-world/g2-cohort-02 | 198 | reconstruct, checks | — | 7 | 4.0 | 27.6 | 0.85 |
| actionnet/actionnet | 156 | reconstruct, checks | — | 5 | 3.4 | 16.7 | 0.52 |
| realsource-world/realsource-world | 341 | reconstruct, checks | — | 4 | 3.7 | 14.3 | 0.44 |
| galaxea-open-world/r1-lite | 484 | reconstruct, checks | — | 3 | 3.7 | 10.9 | 0.34 |
| sharpadex/* | 300 | reconstruct, checks | — | 3 | 3.7 | 10.7 | 0.33 |
| molmobot/franka-15.15 | 4,406 | reconstruct, checks | — | 3 | 3.6 | 10.5 | 0.32 |
| robocasa365/datasets--mg | 1,615 | reconstruct, checks | — | 3 | 3.3 | 9.7 | 0.30 |
| full-folding/full_folding | 131 | episode_silhouette (SAM 3 + fit), reconstruct, checks | ~1-2 GPU-h (masks) | 8 | 3.6 | 7.0 + masks | 0.21 + ~2.4 (projected, not piloted) |
| abc-130k/abc-848x480 | 723 | reconstruct (light solve), checks | — | 2 | 3.4 | 6.6 | 0.20 |
| robocoin/lane100-leju-kuavo-4 | 129 | setup stage (done) + reconstruct, checks | — | 2 | 3.3 | 6.4 | 0.20 |
| interndata-m1/franka-panda | 64 | reconstruct, checks | — | 2 | 2.9 | 5.6 | 0.17 |
| open-x-embodiment/fractal20220817 | 351 | reconstruct, checks | — | 2 | 2.8 | 5.4 | 0.17 |
| dreamdojo-gr1/whole-body | 88 | reconstruct, checks | — | 2 | 2.3 | 4.4 | 0.14 |
| robocoin/lane01-leju-kuavo | 143 | setup stage (done) + reconstruct, checks | — | 1 | 3.5 | 3.4 | 0.10 |
| trex/trex | 51 | reconstruct, checks | — | 1 | 3.5 | 3.4 | 0.10 |
| rw-rl/r1lite-spray-bottle-head-install | 44 | reconstruct, checks | — | 1 | 2.7 | 2.6 | 0.08 |
| fetchman/fetchman-data | 1,445 | reconstruct, checks | — | 1 | 2.5 | 2.4 | 0.07 |
| rw-rl/r1lite-tissue-box-replace | 33 | reconstruct, checks | — | 1 | 2.3 | 2.2 | 0.07 |
| robomind/ur5e-real | 36 | reconstruct, checks | — | 1 | 2.1 | 2.0 | 0.06 |
| interndata-a1-sim/arx-lift-2 | 1,516 | reconstruct, checks | — | 1 | 2.1 | 2.0 | 0.06 |
| robomind2/agilex-5b28c0d50bec | 392 | reconstruct, checks | — | 1 | 1.9 | 1.8 | 0.06 |
| robobrain-x0/r1lite | 175 | reconstruct, checks | — | 1 | 1.9 | 1.8 | 0.06 |
| groot-x-embodiment-sim/gr1-arms-and-waist-fourier-hands | 841 | reconstruct, checks | — | 1 | 1.7 | 1.6 | 0.05 |
| rw-rl/r1lite-plug-charger-to-power-strip | 25 | reconstruct, checks | — | 1 | 1.5 | 1.4 | 0.04 |
| openneodata/arx5 | 660 | setup stage (done) + reconstruct, checks | — | 1 | 1.3 | 1.2 | 0.04 |
| robomind/agilex-real | 59 | reconstruct, checks | — | 1 | 1.3 | 1.2 | 0.04 |
| axis/sim-panda-cohort-01 | 3,155 | reconstruct, checks | — | 1 | 1.3 | 1.2 | 0.04 |
| interndata-a1-sim/agilex-split-aloha | 1,508 | reconstruct, checks | — | 1 | 1.3 | 1.2 | 0.04 |
| rw-rl/r1lite-shelf-restock-from-cart | 33 | reconstruct, checks | — | 1 | 0.9 | 0.8 | 0.03 |
| rw-rl/r1lite-scan-item-to-bag | 30 | reconstruct, checks | — | 1 | 0.7 | 0.6 | 0.02 |
| interndata-m1/franka-robotiq | 811 | reconstruct, checks | — | 1 | 0.7 | 0.6 | 0.02 |
| openneodata/ur5e | 692 | reconstruct, checks | — | 1 | 0.5 | 0.4 | 0.01 |
| openneodata/flexiv-rizon4 | 412 | reconstruct, checks | — | 1 | 0.3 | 0.2 | 0.01 |
| kai0/task_c--base | 61 | reconstruct, checks | — | 1 | 0.3 | 0.2 | 0.01 |
| kai0/task_b--base | 42 | reconstruct, checks | — | 1 | 0.3 | 0.2 | 0.01 |
| kai0/task_a--advantage | 31 | setup stage (done) + reconstruct, checks | — | 1 | 0.3 | 0.2 | 0.01 |
| kai0/task_a--base | 31 | setup stage (done) + reconstruct, checks | — | 1 | 0.3 | 0.2 | 0.01 |
| kai0/task_a--dagger | 22 | setup stage (done) + reconstruct, checks | — | 1 | 0.3 | 0.2 | 0.01 |
| kai0/task_b--dagger | 13 | reconstruct, checks | — | 1 | 0.3 | 0.2 | 0.01 |
| kai0/task_c--dagger | 12 | reconstruct, checks | — | 1 | 0.3 | 0.2 | 0.01 |
| petaldex/petaldex | 11 | reconstruct, checks | — | 1 | 0.3 | 0.2 | 0.01 |
| agibot-world/g2-cohort-03 | 6 | reconstruct, checks | — | 1 | 0.3 | 0.2 | 0.01 |
| nvidia-kitchen-demos/panda-omron-mobile | 612 | reconstruct, checks | — | 1 | 0.3 | 0.2 | 0.01 |
| interndata-a1-sim/franka-5c46641bda | 527 | reconstruct, checks | — | 1 | 0.3 | 0.2 | 0.01 |
| molmobot/rby1-door-opening | 426 | reconstruct, checks | — | 1 | 0.3 | 0.2 | 0.01 |
| robocasa365/datasets--composite | 383 | reconstruct, checks | — | 1 | 0.3 | 0.2 | 0.01 |
| groot-x-embodiment-sim/r1-pro--88b805276a6ee956 | 254 | reconstruct, checks | — | 1 | 0.3 | 0.2 | 0.01 |
| molmobot/rby1-open | 189 | reconstruct, checks | — | 1 | 0.3 | 0.2 | 0.01 |
| interndata-a1-sim/genie-1 | 174 | reconstruct, checks | — | 1 | 0.3 | 0.2 | 0.01 |
| molmobot/rby1-pick-10 | 143 | reconstruct, checks | — | 1 | 0.3 | 0.2 | 0.01 |
| interndata-a1-sim/franka-b090d20bcf | 142 | reconstruct, checks | — | 1 | 0.3 | 0.2 | 0.01 |
| robotwin-unified/robotwin_unified | 56 | reconstruct, checks | — | 1 | 0.3 | 0.2 | 0.01 |
| groot-x-embodiment-sim/r1-pro--3a20c4f8d6b2e140 | 141 | reconstruct, checks | — | 1 | 0.1 | 0.0 | 0.00 |
| groot-x-embodiment-sim/r1-pro--0840d309ff8e7a2f | 110 | reconstruct, checks | — | 1 | 0.1 | 0.0 | 0.00 |
| axis/sim-sawyer-cohort-02 | 108 | reconstruct, checks | — | 1 | 0.1 | 0.0 | 0.00 |
| groot-x-embodiment-sim/r1-pro--44da7833cafa08d9 | 90 | reconstruct, checks | — | 1 | 0.1 | 0.0 | 0.00 |
| groot-x-embodiment-sim/r1-pro--27a56b20e8901882 | 75 | reconstruct, checks | — | 1 | 0.1 | 0.0 | 0.00 |
| open-x-embodiment/maniskill-sim | 63 | reconstruct, checks | — | 1 | 0.1 | 0.0 | 0.00 |
| groot-x-embodiment-sim/r1-pro--ad209c38c1c94dc0 | 60 | reconstruct, checks | — | 1 | 0.1 | 0.0 | 0.00 |
| handson/handson-physx-wuji1 | 56 | reconstruct, checks | — | 1 | 0.1 | 0.0 | 0.00 |
| molmobot/rby1-pick-15.15 | 55 | reconstruct, checks | — | 1 | 0.1 | 0.0 | 0.00 |
| groot-x-embodiment-sim/r1-pro--2bfae587997bc55d | 50 | reconstruct, checks | — | 1 | 0.1 | 0.0 | 0.00 |
| groot-x-embodiment-sim/r1-pro--98d25f0c2f943dd3 | 48 | reconstruct, checks | — | 1 | 0.1 | 0.0 | 0.00 |
| groot-x-embodiment-sim/r1-pro--43c40c232369bf8f | 46 | reconstruct, checks | — | 1 | 0.1 | 0.0 | 0.00 |
| groot-x-embodiment-sim/r1-pro--827ad90f08b8bddb | 42 | reconstruct, checks | — | 1 | 0.1 | 0.0 | 0.00 |
| groot-x-embodiment-sim/r1-pro--765e6806b8efc6bf | 37 | reconstruct, checks | — | 1 | 0.1 | 0.0 | 0.00 |
| groot-x-embodiment-sim/r1-pro--b7b120a290d216f6 | 36 | reconstruct, checks | — | 1 | 0.1 | 0.0 | 0.00 |
| groot-x-embodiment-sim/r1-pro--d2c0af162c8fd19e | 26 | reconstruct, checks | — | 1 | 0.1 | 0.0 | 0.00 |
| groot-x-embodiment-sim/r1-pro--975e46f226578525 | 22 | reconstruct, checks | — | 1 | 0.1 | 0.0 | 0.00 |
| groot-x-embodiment-sim/r1-pro--230e7b71e310bc33 | 22 | reconstruct, checks | — | 1 | 0.1 | 0.0 | 0.00 |
| robocasa365/datasets--atomic | 21 | reconstruct, checks | — | 1 | 0.1 | 0.0 | 0.00 |
| groot-x-embodiment-sim/r1-pro--0613531d77bd3321 | 20 | reconstruct, checks | — | 1 | 0.1 | 0.0 | 0.00 |
| groot-x-embodiment-sim/panda-dex-rh | 14 | reconstruct, checks | — | 1 | 0.1 | 0.0 | 0.00 |
| groot-x-embodiment-sim/r1-pro--39bd0a191b52dd3c | 14 | reconstruct, checks | — | 1 | 0.1 | 0.0 | 0.00 |
| groot-x-embodiment-sim/panda | 12 | reconstruct, checks | — | 1 | 0.1 | 0.0 | 0.00 |
| groot-x-embodiment-sim/r1-pro--85fd50606b65dbe3 | 10 | reconstruct, checks | — | 1 | 0.1 | 0.0 | 0.00 |
| molmobot/franka-pick-and-place-fps5 | 9 | reconstruct, checks | — | 1 | 0.1 | 0.0 | 0.00 |
| dexmimicgen/transport | 6 | reconstruct, checks | — | 1 | 0.1 | 0.0 | 0.00 |
| **all 91 rows** | | | | | | **1,404** | **42** |

| calibration pass | units left | masks (l4x1): units/h, $ | fits (cpu-upgrade): units/h, $ | split total $ | combined on l4x1: units/h, $ | pilot gate |
|---|---|---|---|---|---|---|
| kai0/task_a--base (+dagger, advantage) | 781 files | 416, $1.50 | 97, $0.24 | **$1.74** | 102, $6.10 | 6 of 8 |
| molmoact2-yam/bimanual-yam | 785 runs | 257, $2.45 | 77, $0.31 | **$2.75** | 55, $11.38 | 7 of 8 |
| robocoin/lane02-agilex-cobot-magic | 255 setups | 93, $2.20 | 34, $0.22 | **$2.42** | — | 1 of 6 |
| openneodata/arx5 | 307 setups | 234, $1.05 | 34, $0.27 | **$1.33** | 29, $8.50 | 0 of 6 |
| **all four** | | | | **$8.24** | | |
<!-- end generated -->

**Total for every passing or close dataset of this file (91 rows, 50,812 h of robot data): about
$42 for the per-episode routes (1,404 cpu-upgrade machine-hours, 348 jobs; G1 alone $20 in 100
jobs of 6.6 h, every other dataset under 4 h of wall time) plus $8.24 for the four calibration
passes, about $50 in all.** Projections, not runs: no full dataset was started.

**Pilot spend (2026-11-18): about $1.46** of the $10 allowed: $1.16 from the completed jobs'
running seconds (`r4r_hf.py cost` over 27 runs) plus about $0.30 for the three jobs cancelled
while running (G1 t4-small about 2,560 s, the two SAM 3-on-CPU runs) and $0.001 for four probe
jobs. Nothing left running; the bucket keeps the pilots' runs (bundles and probe files removed).

## Production run on HF Jobs (2026-11-19, interrupted)

The approved production run (r4r/1 into the finerobotics dataset repos, $100 cap). Ledger, state
and spend: `experiments/production/` (`LEDGER.md`, `ledger.csv` one row per root, `queue.json`,
`state.json`, `spend.csv`); driver `drive.py`, plan `plan.py`, spend `spend.py`, post-check
`postcheck.py`.

- **Pipeline per root** (`jupiter/hf/r4r_hf.py`): `launch` (`r4r produce` on the Hub repo
  mounted read-only, shards unpacked into the bucket `finerobotics/r4r-prod`), `post`
  (`r4r produce --finalize only`, then `src/r4r/export.py`: the export in parts, each delivered
  data file rewritten in place with r4r's columns, `meta/` rebuilt in the delivered files; every
  episode within 1e-4 of the reconstruction and the written files replayed within 1e-6, or the
  export stops; same values as `r4r merge`, `tests/test_export_parts.py`), phase-4 gate on
  `.parts/summary.json`, `push` (`jupiter/hf/push.py`: branch `pre-r4r` at main before the first
  push, data parquet + `meta/` committed to main, never videos, card tag `r4r`, `v3.0` moved to
  the new revision), then `postcheck.py` from the Hub (`python -I meta/robot/replay.py` on 2
  random episodes, `LeRobotDataset`). Jobs mount a repo at `pre-r4r` once it exists.
- **Published** (every post-check: replay <= 1.3e-7, LeRobotDataset loads):

  | root | repo / path | h | episodes | main after | `pre-r4r` |
  |---|---|---|---|---|---|
  | dexmimicgen/transport | finerobotics/dexmimicgen `datasets/transport` | 5.8 | 1,029 | ce3f689 | cd53373 |
  | agibot-world/g2-cohort-03 | finerobotics/agibot-world `datasets/g2-cohort-03` | 5.7 | 264 | 2cedfca | 73bc4e6 |
  | nvidia-kitchen-demos/panda-omron-mobile | finerobotics/nvidia-kitchen-demos `datasets/panda-omron-mobile` | 612 | 57,350 | df6f674 | f7eb266 |
  | axis/sim-panda-cohort-01 | finerobotics/axis-v1 `datasets/sim-panda-cohort-01` | 3,155 | 462,121 | 1205125 | a5b885c |

- **Interrupted at 03:44 CET:** every running job of the finerobotics namespace was cancelled
  when the org's pre-paid HF credits ran out ("Pre-paid credit balance is insufficient"); new
  jobs cannot start. Spend of our jobs up to then: about $20.6 (upper bound: cancelled jobs
  report no running time and are counted to 03:45). 7 roots had finished `produce` (posts
  cancelled), 12 were mid-`produce` (G1's pilot, RealOmni's 200 jobs among them). Resuming needs
  credits (a user decision); the ledger says, per root, which run to retry.
- **Held by phase 1** (not run): Hub copies that differ from what r4r was calibrated on
  (fetchman features renamed, robotwin_unified / kai0 / full_folding videos re-encoded at 512 px),
  partial routes (openneodata ur5e / arx5 / flexiv, robomind2 dual-franka), xvla-soft-fold, and the
  many-root families sharpadex and robobrain-x0 (repacked on the Hub).

### Source from main (2026-11-24)

Repos keep `main` only (user decision 2026-11-24: no `pre-r4r` or other backup branch; the
removed episodes cannot be restored from the Hub, and there is no rollback point). Jobs mount
`main` (`r4r_hf.py` `mounted`); when the plan's root there is an r4r export, `job.py`
`source_from_main` reads it through its view (`r4r.source_view`):

- `meta/` is `main`'s with the delivered versions of the files the export replaced laid over
  it (`meta/r4r_source/`: `info.json`, `stats.json`, `robot.json`, a delivered `robot/` URDF it
  overwrote), and `meta/episodes` without r4r's columns, each episode back at its delivered
  number (`r4r/source_episode_index`) and frame `index`, so priors keyed by delivered episode
  apply unchanged;
- data files are `main`'s, made on first read without r4r's columns and with the delivered
  numbers; videos are `main`'s as they are (already cut; on a colour-fixed root already RGB,
  so the `video_rb_swap` re-encode does not apply to a view);
- the episodes the export removed (`meta/r4r_removed_episodes.parquet`) stay excluded
  (`r4r.data.lerobot.excluded_episodes`), new exclusions remove further ones; the export's
  `meta/info.json` says `r4r.source: main`.

Every export writes `meta/r4r_source/`. Roots published before: `jupiter/hf/source_backfill.py
REPO --commit` copies it from `pre-r4r` (one commit per repo); it must run before a repo's
`pre-r4r` branch is deleted. Checked: `tests/test_source_view.py` (dexmimicgen transport, one
removed episode: produce + export of the view give the published export back, data
identical, `meta/episodes` identical apart from the integrity check's 16 sampled video
episodes, drawn among the rows there are; one more exclusion gives what an export from the
delivery gives). The post-check's colour block takes `--colour-reference <main before the
push>` for an export read from main.

### Held roots made to read their Hub copy (2026-11-19)

The finerobotics Hub copies of the held roots differ from the delivery r4r was calibrated on.
One priors file now serves both copies, with three general rules (no recalibration):

- **Resolution** (`r4r.data.priors`, camera key `resolution`): the video size a camera's pixel
  values were found at (`focal`, `principal`, `crop`, the episodes table's `fx fy cx cy`). On a
  copy at another size (the Hub's 512 px re-encodes) they are scaled when read, back when
  written (`write_camera`); decoded frames must have that size. Setup stages keep their pixel
  options at the priors' resolution (`setup_silhouette` gate and focal, `episode_silhouette`
  masks reduced to the same size). Set for kai0 task_a/b, robotwin_unified, full_folding (its
  wrists' `size` became `resolution`: frames used as delivered, published intrinsics in the
  copy's pixels) and robobrain-x0 r1lite (1280x720 -> 512x288 on the Hub).
- **Renamed features** (`r4r.data.tables`): a feature a root lacks is read from
  `publisher.<name>` (FetchMan's `observation.joint_pos` and base, RoboBrain-X0's
  `source.numeric.*`, statistics included); the export publishes the root's own name.
- **Camera videos** are those under `observation.images.` when a root has any (SharpaDex's Hub
  tactile streams `observation.tactile.*` are not cameras).

Per-episode keys did not need remapping: kai0's `station.top_head` (one setup per delivered video
file) is keyed by episode index in the episodes table, and the Hub keeps every episode index,
length and data row (only the video packing changed); RoboBrain-X0's r1lite priors are one type
file (`family.json`, `robot_type`), no per-recording keys, so the Hub's two merged roots take it
as the 17 delivered recordings did. Table reads are now thread-safe (SAM 3 decode threads read
episodes of several data files through one `LeRobotTables`; the setup stage failed on a
30-episode selection before).

Verified on node-local Hub downloads (`r4r produce` per root, `r4r merge --verify`, and
`python -m r4r.export files` on one Hub data file for kai0, fetchman and robobrain), against the
same episodes of the delivery:

| root | episodes | cameras, fingertips/EE at 512 px | notes |
|---|---|---|---|
| kai0 task_a--base / advantage / dagger, task_b--dagger | 2, 2, 2, 3 | 0.0 px, 0 mm, 0 deg (intrinsics equal at 512) | `r4r check` estimates on the Hub frames 1.6-8 px at 512 |
| robotwin_unified | 3 | 0.0 px | Hub marks it simulated (no QA) |
| fetchman-data | 3 | 0.0 px, every r4r column equal | published joint feature `publisher.observation.joint_pos` |
| sharpadex (the 14 delivered roots) | 1-2 each | 0.0 px | no tactile camera columns on the Hub; its other 481 Hub roots not checked |
| robobrain-x0 r1lite (Hub eps 0, 322 and variant 107 = recordings 00, 13, 0d) | 3 | 0.0 px | |
| full_folding wrists | 9 | 0.0 px | |
| full_folding base (per-episode `episode_silhouette`, SAM 3 on each copy's frames) | 6 sample + 30 fresh | 4.5 px median (p90 11) between copies; 1-3 cm | a per-episode image fit: the copies' masks differ |

The full_folding base cannot agree to 1 px between copies: it is fitted per episode on each
copy's own frames, and its fit is no finer (the best starts within 0.01 loss lie 1-3 cm apart).
On the 30 fresh validation episodes of round 9 with their checked clicks, the Hub route keeps 24
(the delivery 26; the 3 bad delivery episodes are among the Hub's 6 dropped) at **11.8 px median
at 512 (n 97, p90 21.5)**, the delivery's kept 11.3 px, all 30 12.6. The Hub copy says
`source/is_simulation: false`, so the reconstruct fit check now runs on the recorded base (it
never ran on the delivery) and flagged it at 84-149 px on both copies without the light solve
improving the matches: `fit_check.confirm_px` 15 in the priors keeps the silhouette pose.

### Intrinsics in video pixels (2026-11-19)

A camera r4r reads through its priors' `crop` / `size` (soft-yubi's wrists at 640x480 on its
512x384 roots, DAIMON's letterbox crop, LingYu's stereo eyes) is solved in its own frame's pixels;
the export (`r4r.merge.video_intrinsics`, both `r4r merge` and `python -m r4r.export`) now writes
its intrinsics in the delivered video's pixels, as `docs/output-spec.md` says, and checks every
camera's against the video feature's `shape` (`check_intrinsics`: the principal point within 10 %
of the image of the centre of the camera's part of the video). Poses and distortion do not
change. On 2 episodes of each of 19 affected roots, the published values projected with OpenCV on
the delivered video agree with r4r's own projection within 0.001 px, and `--verify` replays
(`experiments/production/LEDGER.md`, 'intrinsics in video pixels').

## UMI / handheld grippers (not in the generated tables)

The generated tables cover `docs/status.md`'s robot roots; the UMI roots are listed here (records:
`priors/onboarding/umi.md`, routes: `priors/production.json`). Every one is the fast route: the
recorded device poses drive floating chains, no video is read per episode beyond the checks,
except the `crosshand` step of RealOmni and iUMI (the hands' relative placement from the wrist images, CPU).

| dataset | status, h | route | per-episode steps | measured per episode (CPU-s) | projected CPU-h | flagged or NaN | validation |
|---|---|---|---|---|---|---|---|
| realomni-10kh/realomni-10kh | passing, 9,011 | both hands' records (one VIO world), lens build per episode and hand (`lens_group` setup stage); robot1 placed relative to robot0 per episode and over time by the `crosshand` step (`r4r.crosshand`: a distilled CPU segmenter finds the other gripper in each wrist view, its drawn silhouette is aligned to it, a windowed robust fit moves robot1) | `lens_group` (8 frames per camera), `crosshand` (CPU, every 16th frame with the other gripper in view, ~120 per episode), check, frozen | crosshand 7.9 (JUPITER, 1 thread; stride 8: 13.5, HF cpu-upgrade 18.7 vCPU-s); HF ≈ $0.017 per 1k episodes, ≈ $11 for the dataset | 1,430 (crosshand) | cameras below the lens gate NaN; lost-pose frames NaN per hand; `crosshand_flagged` (odd/even split > 16 px, coverage, count): 30 % of episodes, correction kept | fresh checked cross-hand fingertips **9.4 px** at stride 8, **10.3 px** (p90 40.7) at the default stride 16 (n 59, 47 never-used episodes; before 21.8), own 10.4 px (n 45); flag precision 38-42 % on clicks > 20 px (umi.md, 'RealOmni cross-hand correction') |
| hifi-umi-2k/hifi-umi-2k | passing, 2,137 | both hands in one world, four fisheyes held, jaws from `gripper_angle_rad` | check, frozen | minutes for the dataset (16 episodes in 2.8 s) | — | head stereo ignored | cross-hand 7.1 px (n 15), left gripper 7.5 px (n 56) |
| soft-yubi-100h (54 roots) | passing, 99 | both hands' records (one Quest frame per session), wrist fisheyes held at 640x480 (published in the video's pixels), jaws from the gripper column; `top` ignored (worn, no pose) | check, frozen | 0.74 (reconstruct 0.03, check 0.49, frozen 0.21; `r4r produce`, 5 episodes, 4 threads) | 10.5 | none (`top` left out) | fresh checked clicks 14.2 px (n 120, 52 episodes in 4 never-used tasks): own jaw tips 14.2 (n 88), cross-hand 14.1 (n 32) |
| diverseumi-sample100 (5 roots) | not in production, 100 | per hand as validated (wrist fisheyes held, jaws, SLAM chunks bridged by the recorded steps) | — | 0.74 (reconstruct 0.07, check 0.60, frozen 0.07; `r4r produce`, 5 episodes, 4 threads) | 2.5 if produced | — | fresh checked own jaw tips 4.0 px (n 80, 23 episodes); the two wrists are in separate SLAM frames in the finerobotics revision (cross-hand 110 px), so both hands cannot be written in one episode frame; needs the later upstream release's shared world frame (also gives the `exo` pose) |
| fastumi-100k/fastumi-single-arm | unvalidated, 186 | the hand's record (x, y, z, rpy relative to its first frame), wrist fisheye held (124.7 px, lag -2), TCP and fingers from the wrist view | check, frozen | 0.50 (reconstruct 0.10, check 0.29, frozen 0.11; `r4r produce`, 5 never-used episodes, 4 threads, `--skip qa`) | 5.5 | none | fresh checked own-fingertip clicks 4.4 px (n 24, 12 episodes); `r4r show` episode 22222 fingers on the real ones; trajectory without a second view |
| openneodata/umi-single | unvalidated, 1,095 | the hand's record (re-based on its start), wrist fisheye held (290.9 px, lag +1), TCP and opening from checked clicks | check, frozen | 0.46 (reconstruct 0.09, check 0.28, frozen 0.09; `r4r produce`, 3 episodes, 4 threads) | 5.9 | none | fresh checked own-fingertip clicks 16.0 px (n 40, 26 episodes); trajectory without a second view |
| daimon-infinity/ugripper-left, ugripper-right | unvalidated, 1,063 | the hand's record (quat_xyzw), wrist fisheye held (crop of the letterboxed 512x384, majority mount, lag 0), jaws in the camera frame from checked clicks, per-device encoder offsets from the episodes table (`device_id`) | check, frozen | 0.71 (reconstruct 0.06, check 0.39, frozen 0.27; `r4r produce`, 5 episodes, 4 threads) | 49 | none (an unknown device takes no offset) | fresh checked own-jaw clicks 9.8 px (n 89, 45 episodes; left 9.9, right 9.8); trajectory without a second view; per-device mounts up to ~7 deg apart, not modelled |
| daimon-infinity/dual-ugripper | not in production, 20 | per hand as the single roots (dual mounts fitted) | — | — | — | — | own jaws 10.2 px (n 54) but cross-hand 64.8 px (n 24): the two hands' recorded frames disagree (IMU gravity 20-45 deg apart) |
| iumi/iumi | passing, 1,169 | each side's record is the lens pose (`T_w_cam`), lens from the per-body source calibration (Mei converted to Kannala-Brandt), jaws from checked clicks, TCP 14 cm; the right hand's world placed in the left's over time by the `crosshand` step (`placement: worlds`, `r4r.crossworld`: a distilled CPU segmenter finds the other gripper, its yellow jaws give bearings, a robust piecewise-linear curve per episode) | `crosshand` (CPU, every 10th frame of both wrists), check, frozen | 10.4 measured (crosshand 9.9, check 0.46, frozen 0.07; 50 episodes, 1 thread); HF ≈ $0.023 per 1k episodes, ≈ $2.2 for the dataset (projected from RealOmni's rate) | 270 | `crosshand_flagged` (split, coverage, inlier share, unexplained window): 12 % of episodes, placement kept | fresh checked cross-hand jaw tips **8.3 px** (n 64, 35 never-used episodes, p90 24.1; before 152 px), own jaws 5.3 px (n 101); flag precision 60 % on clicks > 20 px (umi.md, 'iUMI cross-hand placement over time') |
| openneodata/umi-dual | not in production, 1,909 | per hand as umi-single | — | — | — | — | each hand re-based on its own start: the hands' relative placement is not recorded, so the two chains cannot be written in one episode frame; fresh checked own-fingertip clicks per hand 15.9 px (n 54, 34 episodes) |
| primebot-challenge/umi-bimanual-gripper | passing on its own episodes, 100 | as iumi/iumi (same Crobotia iUMI device and lens: iUMI's priors and `crosshand` reused unchanged) | `crosshand` (CPU), check, frozen | 12.2 (crosshand 11.3; `r4r produce`, 30 episodes, 4 threads) | 30 | `crosshand_flagged`: 9 of 30 episodes | fresh checked cross-hand jaw-tip clicks 183.9 → **13.8 px** (n 56, 26 never-used episodes without an iUMI duplicate, p90 56.7; unflagged 12.5, p90 25.0); 6,414 of 8,908 episodes are iUMI recordings with an older SLAM solve, not validated (umi.md, 'PrimeBot UMI roots'); umi-gripper blocked, umi not attempted |

## Asked about, outside the passing and close rows

- **PrimeBot** (passing since 2026-11-19; the generated tables above predate it): route in
  `priors/production.json` (`primebot-challenge/official_data--robot_data--.*`): the head camera
  per unit station (u000, u002, u003, u005, u006, u008, u009; u001, u004 and the 1,473 episodes
  without `robot_id` keyed to stations on the dataset head), wrists held, and the **`arm_offsets`
  setup stage**: per episode the shoulder and elbow zeros of both arms (8) from the head view's
  DINO part maps (`priors/primebot-challenge/x2w-arm-parts.pt`), gate 12° on the odd/even halves,
  written into the episodes table before the reconstruction. Fresh checked own-arm head clicks on
  25 never-used episodes (Hub copy): 21.2 -> 11.2 px (n 71, p90 20.4, > 30 px 1 %). Cost: 44 CPU-s
  per episode on 4 threads (about 400 CPU-h for 32,518 episodes; ~3 s wall per episode with
  `device: cuda`). Base pose NaN (omni wheels). Record: `priors/onboarding/agibot__x2w.md`,
  'Per-episode arm offsets'.
- **xvla-soft-fold** (failing in `docs/status.md`, newer records 4.7-9.4 px): cam_high and the
  right base per session (`source/group`, 20 sessions; 16 fitted by `r4r silhouette --free-body`);
  the 4 failing sessions and 242 unkeyed episodes keep the dataset camera (`fallback`).
- **lane02** (passing since 2026-11-19, pooled fresh checked 16.4 px, n 99, independent reader on the flagged set): Piper joint zeros per
  episode and arm (`offset.*`) derived from the recorded end effector for all 16,258 episodes
  (scratch `fwclass.py` / `fwwrite.py`); cam_high per setup (590 keys); the video lags the state by
  0.3 s in most setups: a per-episode `time_offset` column (frames) in the episodes table, added to
  the kinematics time offset, so `r4r produce` applies it with no extra step. cam_high held on the
  91 setups the lag-aware silhouette gate passed (fresh 14.5 px, n 55) and, since 2026-11-19, on the
  176 gate-flagged setups at their fitted pose (fresh 16.6 px, n 42; an independent blind reader on
  the same targets 17.3 px, n 44, p90 119.7, against 54.8 px on the dataset camera they had; 39.7 h); the `silhouette` stage now writes a gate-flagged fit too
  (`write_rejected`), so a setup never tried follows the same rule. NaN (start only): the 294 setups
  under 13 episodes (12.3 h, no two disjoint samples) and the 27 with no fit (13.7 h). The Hub copy
  has the same video sizes and `meta/episodes` layout as the delivery: no `resolution` needed.
  Record: `priors/onboarding/agilex__cobot_magic.md`, 'lane02 gate-flagged setups'.
- **robocoin lane104** (passing since 2026-11-19, fresh checked facing clicks 18.5 px, n 42; per-setup cam_head_rgb held, flagged setups NaN): the organize_desk_fail repo's video lags its state by 9
  frames; `time_offset` written for its 117 episodes (same column, applied by `r4r produce`).
  Lanes 21 and 103 are in sync.
- **hiw-500** (head passing since 2026-11-19, fresh checked jaw-tip clicks 4.1 px at 256, n 45;
  **wrist cameras written NaN since 2026-11-20**, `nan_cameras`: fresh checked wrist clicks on the
  published route 38.2 px at 512 on the other arm, n 64, held-out 43.3, n 28; own jaws 59.7, n 21; no
  per-dataset mount passes held-out, `unitree__g1.md`, 'hiw-500 wrist cameras'): head held, Dex1 grippers in the description, TCP at the jaw tips; per-episode arm joint offsets
  (shoulder pitch, roll, yaw, elbow of both arms) by the **setup `arm_offsets`** stage (classifier
  `priors/hiw-500/g1-dex1-arm-parts.pt`, every episode keyed `station: all` in the new episodes
  table, gate 12° on the odd/even halves: 34 of 36 applied on the fresh sample, gated episodes are
  drawn without offsets); ~48 CPU-s per episode on 4 threads (DINO on the CPU), ~320 CPU-h for the
  24,094 episodes (36 done, the fresh sample). Hub copy identical in layout and size: no
  `resolution`. Record: `priors/onboarding/unitree__g1.md`, 'hiw-500 Dex1 and per-episode arm
  offsets'.
- **robocoin lane103** (passing since 2026-11-19, fresh checked facing clicks 13.3 px, n 93): fast
  route, every camera held (head and wrists from the rig, both arm bases from checked clicks of
  2026-11-18); no setup stage; the default `r4r check` and frozen-state rows. Record:
  `priors/onboarding/agilex__cobot_magic.md`, 'lane103 and lane104 fresh validation'.

## Risks that are not manual steps

- **Side tables in scratch** (`/e/scratch/reformo/blanchon1/r4r-cache/`): robocasa365 mg /
  composite / atomic, nvidia-kitchen-demos, handson (joints), fractal and language-table (IK).
  Every episode is covered, but the tables are not under `priors/` and scratch refuses new files
  and is purged; without them those datasets (about 3,000 h) cannot be produced. A verified copy
  of every `side_table` the priors name (12 tables, also bridgedata2, kuka, molmoact; 9.5 GB) is
  in `/e/project1/reformo/blanchon1/archives/side-tables-2026-11-18.tar` (paths relative to
  `/e/scratch/reformo/blanchon1/r4r-cache/`, `.sha256` beside it): if scratch loses them,
  restore them there with `tar xf`. The priors still point at scratch.
- **Per-dataset keying tools in scratch** (fineart background assignment, dual-franka keys,
  language-table labels, LingYu head fits, Kuavo offsets): the delivered episodes are all keyed;
  new episodes would need them ported.

## Release checks (2026-12-05 audit)

The audit of every published family (`/tmp/blanchon1/audit/2026-12-05/SUMMARY.md`) found bug
classes that no check of the pipeline looked at. `r4r.checks.release` turns each into a rule on
what a consumer reads (`meta/info.json`, `meta/robot.json` and its URDF, `meta/episodes` with its
per-episode stats, a spread sample of data files, interior frames only); a root passes when no
rule fails. The rules, thresholds and their results on the audit's roots and on good roots:
`/tmp/blanchon1/fixes/qa-checks.md`.

- **Where it runs:** `experiments/production/postcheck.py` (block `release`: on the downloaded
  `meta/` and data files); by hand or for many roots in one HF CPU job,
  `python jupiter/hf/release_check.py launch ROOTS.txt` (numpy + pyarrow, no bundle; reports in
  the bucket under `qa-checks/<run>/out/`), or `python -m r4r.checks.release ORG/REPO --subpath
  datasets/X`. The gripper polarity rule compares sibling roots (`release.cross_root` over the
  reports of one robot and preset).
- **Catalog:** `python jupiter/hf/catalog_drift.py` after every squash and every repin: dead or
  off-main pins fail; unpinned rows, stale pins and `has_robot` rows without an r4r export warn.

## Gripper opening audit (2026-11-19)

Every passing or close root with a calibrated wrist view, ~10 episodes × ~20 frames (closed, open,
grasp) and 4 dense windows (lag): the published opening against the jaws SAM 3 finds in the wrist
view, as the description's opening at the best-matching drawn jaws (`experiments/gripper/`).
Method, caveats (the visual metric is model-based: ±15 mm where the jaw silhouette or the wrist
mount is off), the grasp convention and the per-episode flag's precision:
[`experiments/gripper-audit/README.md`](../experiments/gripper-audit/README.md); per arm with
correlation, lag and readability: [`table.md`](../experiments/gripper-audit/table.md); roots to
re-export: [`CHANGED.md`](../experiments/gripper-audit/CHANGED.md). Rows by hours (the ledger's or
status'; 0 when neither lists the root). Spec: vendor maximum opening (sources in
`experiments/gripper/table.py`). "published open / closed": the published opening at the state's
open / closed plateau; "err": median |published − observed| at the closed / mid / open level.
"grasp channel": `command` when at the closed plateau the jaws are seen ≥ 15 mm open in a quarter
of the frames (the channel reads closed on an object). Verdict before the fixes; `fixed` rows give
the held-out numbers after.

| root | h | gripper | spec mm | arms: published open/closed mm | arms: err closed/mid/open mm | grasp channel | verdict |
|---|---|---|---|---|---|---|---|
| agibot-world/g1-cohort-04 | 2,620 | omnipicker | 120 | left 128 / 0; right 129 / 3 | left 4 / 34 / 21; right 3 / 20 / 18 | measured/empty | ok |
| fetchman/fetchman-data | 1,445 | dex1 | 90 | arm 94 / 10 | arm 7 / 10 / 2 | measured/empty | ok |
| agibot-world/g2-cohort-02 | 198 | omnipicker_g2 | 120 | left 129 / 0; right 129 / 0 | left 1 / 14 / 22; right 3 / 7 / 22 | measured/empty | ok |
| full-folding/full_folding | 131 | openarm_left_ee_base_link | 88 | left 1 / 1; right 0 / 0 (before the fix) | left 133 / 19 / 294; right 0 / 24 / 46 | — | right fixed (value was 0 in every frame); left flagged: the left wrist view's drawn jaws do not overlap the real ones (mount / jaw model) |
| kai0/task_c--base | 61 | arx_x5 | — | left 88 / 1; right 67 / 0 | left 1 / 22 / 32; right 1 / 40 / 41 | — | unreadable (jaws mostly out of view or not segmented) |
| robotwin-unified/robotwin_unified | 56 | arx_x5 | — | left 89 / 0; right 89 / 0 | left 6 / 62 / 4; right 6 / 64 / 3 | — | unreadable (jaws mostly out of view or not segmented) |
| robocoin/lane04-galbot-g1 | 48 | left_gripper_base_link | — | left 112 / 13; right 112 / 15 | left 18 / — / 7; right 77 / — / 7 | command, measured/empty | flagged: closed off |
| rw-rl/r1lite-spray-bottle-head-install | 44 | galaxea_r1_lite | 100 | left 100 / 11; right 100 / 6 | left 4 / 3 / 2; right 4 / 4 / 19 | command, measured/empty | ok |
| kai0/task_b--base | 42 | piper | 70 | left 76 / 4; right 94 / 3 | left 3 / 16 / 61; right 3 / — / 13 | — | unreadable (jaws mostly out of view or not segmented) |
| rw-rl/r1lite-shelf-restock-from-cart | 33 | galaxea_r1_lite | 100 | left 99 / 3; right 100 / 18 | left 35 / 2 / 18; right 1 / 4 / 18 | measured/empty | flagged: closed off |
| rw-rl/r1lite-tissue-box-replace | 33 | galaxea_r1_lite | 100 | left 100 / 3; right 100 / 4 | left 9 / 8 / 15; right 9 / 9 / 17 | measured/empty | ok |
| kai0/task_a--advantage | 31 | piper | 70 | left —; right 1 / 1 | left 13 / 14 / 13; right 1 / 17 / 13 | — | ok |
| kai0/task_a--base | 31 | piper | 70 | left —; right 1 / 1 | left 13 / 14 / 13; right 1 / 17 / 13 | — | ok |
| rw-rl/r1lite-scan-item-to-bag | 30 | galaxea_r1_lite | 100 | left 102 / 4; right 100 / 4 | left 9 / — / 16; right 37 / 3 / 6 | measured/empty | flagged: closed off |
| rw-rl/r1lite-plug-charger-to-power-strip | 25 | galaxea_r1_lite | 100 | left 100 / 36; right 100 / 4 | left 42 / 5 / 18; right 11 / 5 / 18 | measured/empty | flagged: closed off |
| kai0/task_a--dagger | 22 | piper | 70 | left 76 / 76; right 66 / 1 | left 5 / 13 / 11; right 3 / 6 / 6 | measured/empty | ok |
| robocoin/lane22-galbot-g1 | 19 | left_gripper_base_link | — | left 125 / 0; right 125 / 0 | left 0 / 13 / 6; right 0 / 25 / 13 | measured/empty | ok |
| kai0/task_b--dagger | 13 | piper | 70 | left 66 / 1; right 66 / 1 | left 1 / 3 / 5; right 1 / 7 / 10 | command, measured/empty | ok |
| kai0/task_c--dagger | 12 | arx_x5 | — | left 86 / 86; right 87 / 0 | left — / 8 / 20; right 0 / — / 19 | — | unreadable (jaws mostly out of view or not segmented) |
| dexmimicgen/transport | 6 | franka_hand | 80 | left 80 / 80; right 80 / 80 | left — / — / 12; right — / — / 6 | — | flagged: low corr |
| agibot-world/g2-cohort-03 | 6 | omnipicker_g2 | 120 | left 129 / 0; right 129 / 0 | left 123 / 60 / 146; right 129 / 62 / 146 | command | fixed (after: corr 0.96, err 13.0/12.4/22.3 mm); before: inverted, lag 30, closed off |
| robocoin/lane24-galbot-g1 | 2 | left_gripper_base_link | — | left 119 / 0; right 119 / 119 | left 0 / — / 6; right 119 / — / 2 | command, measured/empty | flagged: low corr, lag -9 |
| abc-130k/abc-640x480 | 0 | yam | 95 | left 78 / 1; right 0 / 0 | left 2 / 24 / 17; right 1 / 27 / 22 | measured/empty | flagged: open 78 vs spec 95 |
| abc-130k/abc-848x480 | 0 | yam | 95 | left 78 / 0; right 78 / 0 | left 3 / 19 / 32; right 4 / 12 / 25 | measured/empty | flagged: open 78 vs spec 95 |
| agibot-world/g2-cohort-01 | 0 | omnipicker_g2 | 120 | left 129 / 0; right 129 / 0 | left 1 / 57 / 22; right 0 / 13 / 22 | measured/empty | ok |
| airoa-moma-5k/airoa-moma-5k | 0 | hsr | 125 | arm — | arm 0 / 23 / 6 | — | unreadable (jaws mostly out of view or not segmented) |
| daimon-infinity/dual-ugripper | 0 | left_tcp | — | left —; right 75 / 18 | left 10 / 14 / 103; right 28 / 32 / 122 | measured/empty | flagged: low corr, lag 30, closed off |
| daimon-infinity/ugripper-left | 0 | tcp | — | arm 1 / 1 | arm 35 / — / — | — | unreadable (jaws mostly out of view or not segmented) |
| daimon-infinity/ugripper-right | 0 | tcp | — | arm 83 / 32 | arm 39 / 32 / — | measured/empty | flagged: low corr, closed off |
| fineart/fineart | 0 | trossen_wxai | 80 | left —; right 46 / 46 | left —; right — / — / 0 | — | unreadable |
| lingyu/fold_airplane_box | 0 | lg_base_link | — | left 87 / 0; right 87 / 0 | left 6 / 25 / 8; right 15 / 23 / 13 | command, measured/empty | flagged: closed off |
| lingyu/fold_socks | 0 | lg_base_link | — | left 87 / 0; right 87 / 0 | left 6 / 31 / 13; right 11 / 18 / 2 | command, measured/empty | flagged: closed off |
| lingyu/fold_towel_into_box | 0 | lg_base_link | — | left 87 / 0; right 87 / 0 | left 6 / 20 / 3; right 11 / 23 / 7 | measured/empty | flagged: closed off |
| lingyu/insert_shape_blocks | 0 | lg_base_link | — | left 80 / 12; right 87 / 8 | left 3 / 9 / 8; right 22 / 9 / 5 | measured/empty | flagged: closed off |
| lingyu/place_apple_on_plate | 0 | lg_base_link | — | left 87 / 62; right 87 / 57 | left — / 4 / 2; right — / 18 / 1 | measured/empty | flagged: low corr, lag -30 |
| lingyu/place_fruits_on_plates | 0 | lg_base_link | — | left 86 / 28; right 87 / 27 | left — / 2 / 5; right 30 / 23 / 7 | measured/empty | flagged: closed off |
| lingyu/place_medal_in_box | 0 | lg_base_link | — | left 87 / 0; right 87 / 0 | left 6 / 2 / 3; right 11 / 23 / 6 | command, measured/empty | flagged: closed off |
| lingyu/put_tennis_ball_in_bucket | 0 | lg_base_link | — | left 87 / 62; right 87 / 0 | left — / 10 / 7; right 10 / 7 / 24 | measured/empty | ok |
| lingyu/sort_blocks_by_print | 0 | lg_base_link | — | left 87 / 0; right 87 / 0 | left 5 / 15 / 2; right 15 / 20 / 3 | command, measured/empty | flagged: closed off |
| lingyu/sort_desk_items | 0 | lg_base_link | — | left 87 / 0; right 87 / 0 | left 6 / 14 / 12; right 15 / 19 / 7 | command, measured/empty | flagged: closed off |
| lingyu/stack_jenga_tower_7layers | 0 | lg_base_link | — | left 87 / 46; right 87 / 45 | left — / 16 / 15; right — / 10 / 26 | measured/empty | ok |
| lingyu/stack_jenga_tower_9layers | 0 | lg_base_link | — | left 87 / 0; right 0 / 0 | left 6 / 7 / 1; right 46 / 24 / 2 | measured/empty | flagged: closed off |
| molmoact2-yam/bimanual-yam | 0 | yam | 95 | left 94 / 4; right 94 / 1 | left 5 / 2 / 3; right 4 / 6 / 5 | command, measured/empty | ok |
| openneodata/arx5 | 0 | arx_x5 | — | left 74 / 0; right 0 / 0 | left 5 / 21 / 12; right 6 / 16 / 55 | measured/empty | ok |
| primebot-challenge/official_data--robot_data--fold_cloth_batch2_train | 0 | left_wrist_pitch_link | — | left 40 / 0; right 40 / 0 | left 0 / 14 / 4; right 3 / 4 / 6 | measured/empty | ok |
| primebot-challenge/official_data--robot_data--full_task_batch1_train | 0 | left_wrist_pitch_link | — | left 40 / 0; right 40 / 0 | left 1 / 8 / 1; right 0 / 5 / 2 | command, measured/empty | ok |
| primebot-challenge/official_data--robot_data--partial_task_batch3_train | 0 | left_wrist_pitch_link | — | left 40 / 0; right 40 / 0 | left 2 / 2 / 5; right 6 / 4 / 8 | measured/empty | ok |
| primebot-challenge/official_data--robot_data--partial_task_batch4_train | 0 | left_wrist_pitch_link | — | left 40 / 0; right 40 / 0 | left 3 / 21 / 4; right 6 / 2 / 8 | measured/empty | ok |
| realsource-world/realsource-world | 0 | rs02_tool | — | left 103 / 0; right 103 / 0 | left 77 / 10 / 33; right 8 / 16 / 6 | measured/empty | flagged: inverted, closed off |
| robocoin/lane02-agilex-cobot-magic | 0 | piper | 70 | left 76 / 76; right 84 / 0 | left — / 10 / 8; right 2 / 4 / 3 | measured/empty | flagged: open 84 vs spec 70 |
| robocoin/lane102-galbot-g1 | 0 | left_gripper_base_link | — | left 125 / 0; right 125 / 0 | left 0 / 23 / 5; right 0 / 13 / 5 | measured/empty | ok |
| robocoin/lane103-aloha | 0 | piper | 70 | left 69 / 69; right 0 / 0 | left 0 / 5 / 20; right 0 / — / 20 | — | unreadable (jaws mostly out of view or not segmented) |
| robocoin/lane104-agilex-cobot-magic | 0 | piper | 70 | left 70 / 0; right 70 / 0 | left 36 / 16 / 14; right — / 15 / 20 | command | flagged: low corr |
| robocoin/lane105-galbot-g1 | 0 | left_gripper_base_link | — | left 125 / 125; right 125 / 1 | left 60 / — / 5; right 2 / — / 19 | — | unreadable (jaws mostly out of view or not segmented) |
| robocoin/lane108-galbot-g1 | 0 | left_gripper_base_link | — | left 119 / 0; right 119 / 0 | left 1 / — / 4; right 6 / — / 4 | command, measured/empty | fixed (after: corr 0.91, err 1.3/None/2.6 mm); before: low corr, lag -16 |
| robomind2/agilex-5b28c0d50bec | 0 | piper | 70 | left 67 / 16; right 64 / 20 | left 4 / 4 / 38; right 0 / 14 / 12 | command, measured/empty | ok |
| robomind2/dual-franka-real-all-tasks | 0 | robotiq_2f85 | 85 | left 9 / 9; right — | left — / 3 / —; right — | — | unreadable (jaws mostly out of view or not segmented) |
| robomind/agilex-real | 0 | arx_x5 | — | left 77 / 0; right 0 / 0 | left 2 / 29 / 29; right 3 / 29 / 18 | measured/empty | ok |
| xvla-soft-fold/xvla-soft-fold | 0 | piper | 70 | left —; right 56 / 56 | left 1 / 2 / 2; right 1 / 2 / 1 | — | unreadable (jaws mostly out of view or not segmented) |

### The per-episode check in production (HF Jobs, 2026-11-19)

**Decision (2026-11-19, after the cost below): a per-dataset sample, not every episode.** The
`gripper` run checks a seeded random 1 % of a root's episodes (at least 100, `--max-sample` to
cap; `r4r.checks.gripper_sample`) and writes a sidecar `gripper_view-<i>.json` (rate, seed,
episodes, frames, size, known `limit`) beside each table. The export then publishes no
per-episode columns but `meta/info.json` `r4r.gripper_view` (counts per verdict and arm; G2
cohorts with "OmniPicker open-end silhouette limit: mismatch overstated";
`docs/output-spec.md`). `--sample-rate 1` is the full pass below (per-episode columns), kept
for a later decision (fewer frames, fp8). The samples are written under their own run names;
`jupiter/hf/gripper_samples.json` maps a dataset to its sample run, and every `post` of that
dataset adds the run to its source runs (`--no-gripper-sample` leaves it out), so a root's next
export publishes the summary without a changed command. To add a root: run its sample, then
add its line to the file.

```bash
R4R_SAM3_COMPILE=1 $H gripper PRODUCE_RUN --bundle ID --run gs-<root> --max-sample 5000  # rtx-pro-6000
$H gripper PRODUCE_RUN --bundle ID --run gs-<root> --flavor t4-small   # samples under ~1,500
```

**Samples run (2026-11-19, bundle `d587d09f71`, 672 px, 8 frames):** 16 roots, one job each,
all completed; **$3.21** (running seconds x price, `r4r_hf.py cost gs-*`). Rate 1 % (at least
100, at most 5,000 episodes: molmobot 0.34 %). Counts per episode-arm; "limit": the summary
carries a known check limit (mismatch crops judged by eye, `r4r.checks.gripper_sample` `LIMITS`).

| root | episodes checked (of) | ok | mismatch | unreadable | limit | flavour, s |
|---|---|---|---|---|---|---|
| agibot-world/g2-cohort-03 | 100 (264) | 3 | 197 | 0 | OmniPicker open end | t4-small, 495 |
| axis/sim-panda-cohort-01 | 4,622 (462,121) | 1,177 | 2,816 | 629 | fingertips at the lower edge | rtx-pro-6000, 604 |
| dexmimicgen/transport | 100 (1,029) | 1 | 1 | 198 | — | l4x1, 283 |
| interndata-a1-sim/agilex-split-aloha | 2,028 (202,745) | 480 | 380 | 3,196 | edges / claw fallback | rtx-pro-6000, 556 |
| interndata-a1-sim/arx-lift-2 | 2,362 (236,191) | 614 | 500 | 3,610 | edges / claw fallback | rtx-pro-6000, 613 |
| interndata-a1-sim/franka-b090d20bcf | 472 (47,177) | 99 | 63 | 310 | edges / claw fallback | t4-small, 910 |
| interndata-a1-sim/genie-1 | 507 (50,638) | 629 | 324 | 61 | edges / claw fallback | l4x1, 1,137 |
| interndata-m1/franka-panda | 180 (17,978) | 177 | 2 | 1 | — | l4x1, 267 |
| interndata-m1/franka-robotiq | 2,292 (229,167) | 2,243 | 45 | 4 | — | rtx-pro-6000, 382 |
| molmoact2-yam/bimanual-yam | 323 (32,246) | 298 | 5 | 343 | — | l4x1, 749 |
| molmobot/franka-15.15 | 5,000 (1,473,065) | 2,722 | 1,951 | 327 | claw fallback, jaws offset | rtx-pro-6000, 636 |
| nvidia-kitchen-demos/panda-omron-mobile | 574 (57,350) | 13 | 1 | 560 | — | l4x1, 692 |
| robocoin/lane04-galbot-g1 | 100 (5,452) | 147 | 53 | 0 | — | t4-small, 464 |
| robocoin/lane102-galbot-g1 | 100 (3,551) | 160 | 3 | 37 | — | t4-small, 480 |
| robocoin/lane105-galbot-g1 | 100 (2,776) | 5 | 9 | 186 | — | t4-small, 483 |
| robomind/agilex-real | 100 (9,899) | 107 | 5 | 88 | — | l4x1, 295 |

- franka-b090d20bcf: its 32 mismatch crops (4 episodes) show the drawn jaws on the visible ones
  at the image's lower edge and the "robotic claw" fallback taking the held object or the arm:
  the interndata-a1-sim edge limit, added.
- lane04: the mismatch episode-arms do not have constant channels (value range median 0.65,
  none below 1e-3, of 30); they agree with the audit's "closed off" (right closed error 77 mm),
  a description issue, published without a limit.
- Not yet in any export: each root's next `post` adds its summary (`meta/info.json`
  `r4r.gripper_view`). Tables: `runs/gs-<root>/out/` in the bucket.

The full pass (first decision, superseded): every published episode of a root with a calibrated
wrist view carrying `r4r/ee/<arm>/gripper_view` and `aperture_reliable`; route: one `gripper`
run per produce run, then the usual `post`.

```bash
# job i: the i-th contiguous slice of the produce run's episodes; crops on the job's cores,
# SAM 3 (672 px) on its GPU per chunk of 16 episodes as soon as it is cropped, decide on the
# cores; writes runs/<PRODUCE>/out/<family>/<name>/gripper_view-<i>.parquet next to the shards
R4R_SAM3_COMPILE=1 $H gripper PRODUCE_RUN --bundle ID --jobs N --sample-rate 1 --into-produce
$H post PRODUCE_RUN ...     # unchanged: the export reads every gripper_view*.parquet
# without --into-produce the table stays in the gripper run's own out/: `post PRODUCE GRIPPER`
```

- `r4r.checks.gripper_run` (`run`: crops worker processes, the SAM 3 side `stream` in the SAM 3
  env, decide on the workers; at most 2 × workers chunks on disk) is the same on the cluster.
  The runner refuses a root whose middle episode gives no crop (no calibrated wrist view of a
  parallel gripper; `archives/gripper-audit-2026-11-19/no_wrist.txt`). An episode that fails
  crops is logged in the job's `run.json` and left without a verdict (null).
- SAM 3 batch: 128 crops per forward at 336 px, scaled by (336 / size)² (32 at 672: a T4 ran out
  of memory with 128 at 672).

**336 against 672 px** (crops are 192 px). Labelled sample (76 episode-arms of 6 roots,
`experiments/gripper-audit/README.md`): 672 on the cluster reproduces the archived verdicts
76 / 76; 336 agrees on 65 / 76 and loses 4 of the 5 true lane104 mismatches (to `unreadable`),
lane02's 2 `ok` (to `unreadable`), and turns the ambiguous lane102 flag and 2 unreadables `ok`.
Pilots: G2 cohort-03 517 / 528 agree; molmoact2 (736 random) only 966 / 1,472 (460 `ok` at 672 become `unreadable` at 336). **672 kept** (336 would save ~$0.28 per 1k episodes on a T4).

**Pilots** (molmoact2-yam/bimanual-yam random or contiguous episodes, agibot-world/g2-cohort-03
all 264; bundle `66b9f3a9b4` / `00f9e2c960`; 16 crops per two-arm episode; `$ / 1k` = running
seconds × price, install and model load included; steady = GPU rate over a long job):

| run | flavour ($/h) | episodes | SAM 3 crops/s at 672 | job s | $ / 1k episodes (measured) | steady $ / 1k |
|---|---|---|---|---|---|---|
| yam-grip-pilot-rtx2 (compiled, 1,000 contiguous) | rtx-pro-6000 (2.75) | 1,000 | ~84 (GPU 100 % after a ~100 s compile) | 355 | **0.27** | **~0.15** |
| yam-grip-pilot-rtx (compiled, decide on one core) | rtx-pro-6000 (2.75) | 300 | ~80 | 262 | 0.67 | — |
| yam-grip-pilot-a10g-small | a10g-small (1.00) | 300 | 12.4 | 506 | 0.47 | 0.36 |
| yam-grip-pilot-l4x1 | l4x1 (0.80) | 300 | 8.1 | 696 | 0.52 | 0.44 |
| g2c03-grip-pilot-t4b (672 + 336) | t4-small (0.40) | 264 | 4.9 (336: 20) | 1,234 | 0.52 (both sizes) | 0.37 (672 only) |
| yam-grip-pilot-t4b (672 + 336) | t4-small (0.40) | 736 | 5.0 (336: 20.5) | 3,080 | 0.47 (both sizes) | 0.37 (672 only) |

- Same 300 episodes on L4, A10G and the RTX (compiled): 592 / 600 and 583 / 600 verdicts equal;
  the differences are `ok` ↔ `unreadable` at the readable-frame threshold, no `mismatch` moved.
- Crops CPU: 0.3-0.4 s per molmoact2 episode, 2.9 s per G2 episode (more frames' jaws in view);
  decide ~0.3 s per episode and size: both on the job's cores, overlapped with the GPU.
- **Recommended:** rtx-pro-6000, `R4R_SAM3_COMPILE=1`, jobs of 5-20 k contiguous episodes:
  ~$0.15-0.2 per 1k episodes (two-arm episodes; one arm: half).
- **Full run projection:** the wrist-view roots of the queue hold ~2.2 M episodes; without
  those unreadable in the audit (airoa-moma 1.18 M, fineart, robomind2 dual-franka, robotwin,
  lane103, xvla: ~1.33 M) ~0.88 M (fetchman 353 k, g1-cohort-04 171 k, abc-640 74 k, ...):
  **~$130-240** on rtx-pro-6000 (steady to 1k-job rate), ~$330 on t4-small. Not small next to the
  ~$50 production target: SAM 3 at 672 on 16 crops per episode is the whole cost. Levers not
  tried: fp8 on the RTX (+31 % frames/s on the engine fixture, accuracy at 672 not checked), the
  "robotic claw" prompt only on crops where "gripper finger" finds nothing (one prompt is 21 %
  faster on GH200, but on G2 and molmoact2 crops "finger" finds nothing and every crop falls
  back), a sample of episodes per root instead of every episode, fewer frames.

**Verdict mix** (per episode-arm, 672): g2-cohort-03 519 `mismatch`, 9 `ok` (98 %: the systematic
OmniPicker open-end difference of the audit, real jaws open wider than the drawn OmniPicker, not
an episode fault: every G2 episode would publish `aperture_reliable` false); molmoact2 1,000
contiguous: 1,001 `ok`, 982 `unreadable`, 17 `mismatch`; molmoact2 300 random: 265-274 `ok`,
320-329 `unreadable`, 6 `mismatch`; molmoact2 736 random (T4): 672 `ok`, 786 `unreadable`, 14 `mismatch`. The 1,000-episode pilot (G2 264 + molmoact2 736, 2,000 episode-arms): 533 `mismatch` (519 G2), 681 `ok`, 786 `unreadable`.

Pilot spend: $1.29 (9 jobs incl. one T4 out of memory and one cancelled, all ended). Records: the runs' `job-000/` folders in the bucket
(`runs/<run>/`), local copies in `archives/gripper-hf-pilot-2026-11-19.tar`.
