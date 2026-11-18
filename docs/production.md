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

`src/r4r/produce.py`. The route is the dataset's priors and episodes table; the per-episode steps
after the reconstruction come from [`priors/production.json`](../priors/production.json) (a
regular expression per dataset; no entry: the defaults). Nothing is chosen at run time.

| step | what | where it runs | config |
|---|---|---|---|
| reconstruct | `r4r reconstruct --uncalibrated nan`: fast route (held or recorded), light route (episode-scope unknowns from bursts of frames, the fit check on recorded cameras); a camera its setup leaves uncalibrated is NaN; an episode whose robot is not calibrated fails with the reason | CPU | always |
| nan_cameras | cameras whose per-episode route is not validated, NaN in every episode | CPU | `nan_cameras` |
| correct | `r4r correct` per camera: per-episode rotation from the robot parts in the images, applied within its gate (6°, enough parts); classifier trained once under a lock (`train` episodes spread over the shards present) | GPU (DINO), via `--gpu-run` | `correct` |
| check | `r4r check` per shard: sync ρ per camera and the flag, the scene cameras' error estimate; `sync_windows` adds the windowed second stage on flagged episodes | CPU | default on real data |
| frozen | the frozen-state row of `r4r check` per shard: an arm state that never moves while the video does | CPU | default on real data |
| finalize | `checks.parquet` (sync, camera and frozen rows; `r4r merge` marks flagged and frozen episodes not valid), `flags.parquet` (one row per episode), `production.json` (cost per episode and projection) | CPU | `--finalize` |
| groups | a dataset whose priors groups bring their own robot description (ActionNet hand12 / factory, 5b28 ARX) is written per group, `OUT/group-<name>/` (columns differ) | — | automatic |

- **Output** (`OUT/<family>/<dataset>/`): `shard-<k>.parquet` in the columns of
  [`docs/output-spec.md`](output-spec.md), `checks-<k>`/`frozen-<k>.parquet` per shard,
  `produce-<i>-of-<n>.json` per process (CPU and GPU seconds per step), then the finalize files.
  Real datasets are those whose `meta/episodes` does not say simulated; simulated ones that do
  not say so are listed in the config without checks.
  `r4r merge DATASET OUT DEST` turns the shards into the LeRobot twin.
- **`flags.parquet`**, per episode: `route`, `error` (failed, with the reason), `uncalibrated`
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

## Summary

<!-- generated: build.py -->
| verdict | datasets | hours |
|---|---|---|
| automatic | 81 | 48,787 |
| needs work | 6 | 330 |
| partial | 5 | 2,073 |

Projected cost of every passing or close dataset, all episodes: **6,900 CPU-h, 39.4 GPU-h** (marginal, model loading excluded), **6,155 process-hours** at 4 threads (wall of one process, GPU waits included).

## Needs work (partial and needs-work rows), ranked by hours

| hours | dataset | what |
|---|---|---|
| 688 | openneodata/ur5e | third view per setup: no automatic fit passes (silhouette 0/30); needs a working per-setup route |
| 521 | openneodata/arx5 | third view on the unfitted setups: run `r4r silhouette` per setup (automatic, gated: flagged setups stay NaN) and validate |
| 410 | openneodata/flexiv-rizon4 | third view on the other 623 setups: no validated automatic per-setup route |
| 138 | robomind2/dual-franka-real-all-tasks | camera_right on 21 unfitted keys and camera_left on unlabelled episodes: per-setup `r4r silhouette` (SAM 3, gated) not yet run |
| 131 | full-folding/full_folding | base camera: no per-episode route (needs a focal and a working fit) |
| 61 | kai0/task_c--base | top_head per file (870 files, 6 written): wire the per-file fit into `r4r produce` as a setup stage; and fix the arm model first |
| 59 | robomind2/agilex-5b28c0d50bec | ARX group (59 h): not validated, NaN |
| 47 | robocoin/lane01-leju-kuavo | port the per-episode arm-offset fit (DINO part maps + L-BFGS, odd/even gate) into `r4r produce` and refit lane01 at gate 4 (~2 CPU-s + 0.1 GPU-s per episode); walking 96 h needs the base-frame route |
| 42 | kai0/task_b--base | top_head per file (749 files, 6 written): wire the per-file fit into `r4r produce` as a setup stage; and fix the arm model first |
| 31 | kai0/task_a--base | top_head per file (382 files, 17 written): wire the per-file fit into `r4r produce` as a setup stage |
| 31 | kai0/task_a--advantage | top_head per file (382 files, 17 written): wire the per-file fit into `r4r produce` as a setup stage |
| 27 | robocoin/lane100-leju-kuavo-4 | walking episodes: base-frame route |
| 22 | kai0/task_a--dagger | top_head per file (433 files, 17 written): wire the per-file fit into `r4r produce` as a setup stage |

## Real datasets

| dataset | status, h | route | episode keying | per-episode steps (`r4r produce`) | measured per episode: CPU-s / GPU-s | projected: CPU-h / GPU-h | flagged or NaN | remaining manual dependency | sample (never-used episodes) | verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| airoa-moma-5k/airoa-moma-5k | passing, 5,025 | head mount per HSR unit (`stations.<hsr_id>`, 49 units from pooled DINO part fits, no clicks); hand and odometry correction held | `station.head` = recorded `source/hsr_id`, every episode (50 keys); a unit with no block (hsrd019, 95 h) or a new unit takes the dataset mount and is listed as `fallback` in `flags.parquet` | `r4r check` sync flag, frozen-state check | 0.9 / 0.00 | 311 / 0.0 | fallback units listed (hsrd019 95 h, hsrd28 3.3 h at 21.9 px is held); sync flags | none (wrist-roll offset and focal fitted once on clicks) | 10 eps, 10 fast, 1 sync-flagged; vs main: identical (float32 rounding) | **automatic** |
| agibot-world/g1-cohort-04 | close, 2,620 | top_head and hand mounts recorded per episode (episodes table), hand mounts held, fisheyes held; **`r4r correct` top_head per episode** (gate 6°), the route the 15.1 px was measured on; `r4r correct` had never run over the dataset; it is now a configured step of `r4r produce` | per-episode recorded extrinsics, every episode (171,013 rows) | `r4r correct --camera top_head` (GPU; classifier trained once on 35 episodes of the shards) + `r4r check` sync flag, frozen-state check | 68.5 / 0.83 | 3,256 / 39.4 | sync flag (~21 % of episodes, 629 h); corrections outside the gate kept as reconstructed and recorded; hand views of the other arm 18.4 px, per episode, not flagged | none (hand mounts from one-time clicks); driving episodes (~12 %): handling not documented | 10 eps, 10 fast, 4 sync-flagged, 10 corrected; vs main: cameras ≤ 2.5 mm / 3.3°, EE ≤ 0 mm (main before `r4r correct`) | **automatic** |
| abc-130k/abc-640x480 | passing, 1,752 | wrists held (CAD mounts, per-episode K); top held per station (28 stations, `r4r rig`) or light per episode from the dataset start | `station` = upstream camera-K signature (`research/abc_stations.py`), 71,624 of 74,346 episodes; the other 2,722 (75 h) NaN (focal unknown) | light solve inside reconstruct; `r4r check` sync flag, frozen-state check | 10.6 / 0.00 | 219 / 0.0 | 75 h NaN (no K); light fit check | none (a few station starts by eye, once) | 10 eps, 7 fast/3 light, 1 with a NaN camera, 1 fallback key; vs main: identical (float32 rounding) | **automatic** |
| fineart/fineart | passing, 1,718 | cam_low and wrists held; cam_high per station or placement (7 stations + placements, `r4r silhouette`), fast | `station.cam_high` by background match against station references (scratch `fa_assign.py`, run over all 40,543 episodes: 92.7 % matched, the rest clustered into placements); 198 episodes without a row and 10 start-only placements are NaN (132 h) | `r4r check` sync flag, frozen-state check | 14.1 / 0.00 | 158 / 0.0 | 132 h cam_high NaN; st5282 (299 h) held at 10-18 px | none per episode; the assignment tool lives in scratch (port to `r4r stations --compare` if new data arrives) | 10 eps, 10 fast, 6 with a NaN camera, 1 sync-flagged, 1 fallback key; vs main: identical (float32 rounding) | **automatic** |
| abc-130k/abc-848x480 | passing, 723 | as abc-640x480: wrists held, top per station (15 stations), 74 episodes light | upstream K signature, 21,191 of 21,418 episodes; stations 15-19 (227 episodes, 3.7 h) NaN | light solve inside reconstruct; `r4r check` sync flag, frozen-state check | 5.6 / 0.00 | 33 / 0.0 | 4 h NaN | none | 10 eps, 9 fast/1 light, 1 with a NaN camera, 1 fallback key; vs main: identical (float32 rounding) | **automatic** |
| molmoact2-yam/bimanual-yam | close, 704 | wrists held; top light per episode from the dataset start (15 cm / 15°), held per run on the 22 runs with silhouette fits (1,484 episodes, fast) | `r4r stations` runs over all 32,246 episodes (807 runs); only the 22 fitted runs are in the table; every other episode takes the light route automatically (no NaN) | light solve inside reconstruct (~13 CPU-s per episode); `r4r check` sync flag, frozen-state check | 20.9 / 0.00 | 187 / 0.0 | light fit check; the light scatter (3.9 cm median) is not flagged | none: the other 785 runs need no per-run fit, the per-episode light solve is the validated route (14.5 px) | 10 eps, 10 light, 10 fallback key; vs main: identical (float32 rounding) | **automatic** |
| openneodata/ur5e | passing, 692 | wrist ignored (NaN); third view held on 2 setups (one clicked, one silhouette); NaN elsewhere | `station` = `r4r stations` thumbnail runs, every episode (1,205 keys); setups without a block NaN | `r4r check` sync flag, frozen-state check | 0.2 / 0.00 | 2 / 0.0 | third view NaN on ~688 h (32,715 episodes): cameras written NaN, FK and state written | no automatic per-setup route: a 30-setup silhouette sample passed 0/30 | 10 eps, 10 fast, 10 with a NaN camera, 10 fallback key; vs main: every camera NaN in both | **partial** |
| openneodata/arx5 | passing, 660 | wrists held; third view held on 41 setups (silhouette, two-sample gate), light on rig stations, NaN elsewhere | `station` thumbnail runs, every episode (963 keys); no block: NaN | light solve inside reconstruct; `r4r check` sync flag, frozen-state check | 0.7 / 0.00 | 6 / 0.0 | third view NaN on 521 h; wrist views of the other arm 37.9 px, unflagged | facing side of the rig stations set by eye once; the per-setup silhouette exists (`r4r silhouette`) but 304 smaller setups were masked without a recorded result | 10 eps, 10 fast, 10 with a NaN camera, 10 fallback key; vs main: identical (float32 rounding) | **partial** |
| agibot-world/g2-cohort-01 | passing, 516 | all 6 cameras held at the recorded dataset mounts, fast | none needed | `r4r check` sync flag, frozen-state check (`r4r correct` not applied: worse) | 26.3 / 0.00 | 213 / 0.0 | sync flag (31 % of episodes, 150 h, ~64 % real); hands 27.5 px unflagged | none | 10 eps, 10 fast, 6 sync-flagged; vs main: identical (float32 rounding) | **automatic** |
| droid/droid | passing, 512 | exteriors recorded per episode (repaired table, `priors/droid/repair_exteriors.py`, run over all 95,523 episodes), wrist held; the fit check sends flagged episodes to the light route | per-episode records; 17,653 camera rows NaN (no trustworthy record) | fit check and light solve inside reconstruct; `r4r check` sync flag, frozen-state check | 8.8 / 0.00 | 233 / 0.0 | one exterior NaN on 15.6 % of episodes (80 h) | none | 10 eps, 6 fast/4 light, 1 with a NaN camera; vs main: identical (float32 rounding) | **automatic** |
| robointer-droid/robointer-droid | passing, 512 | DROID's repaired exteriors through the episode map (95,186 of 95,378 mapped) | per-episode records through the map; unmapped episodes: DROID's handling not documented, NaN where no record | fit check and light solve inside reconstruct; `r4r check` sync flag, frozen-state check | 6.6 / 0.00 | 174 / 0.0 | as DROID (80 h with an exterior NaN) | none | 10 eps, 8 fast/2 light, 1 with a NaN camera; vs main: identical (float32 rounding) | **automatic** |
| galaxea-open-world/r1-lite | passing, 484 | 4 cameras held on the description links, swerve odometry held with its correction, fast | none needed | `r4r check` sync flag, frozen-state check | 9.6 / 0.00 | 55 / 0.0 | per-frame tail (41-44 px) unflagged | none | 10 eps, 10 fast, 1 sync-flagged; vs main: identical (float32 rounding) | **automatic** |
| openneodata/flexiv-rizon4 | passing, 412 | wrist ignored; third view held on one clicked station (transfer-eggs-A); NaN elsewhere | `station` thumbnail runs (624 keys), every episode; no block: NaN | `r4r check` sync flag, frozen-state check | 0.2 / 0.00 | 1 / 0.0 | third view NaN on ~410 h | the one station was clicked; transferred points (`r4r picks`) tried, not written | 10 eps, 10 fast, 10 with a NaN camera, 10 fallback key; vs main: every camera NaN in both | **partial** |
| robomind2/agilex-5b28c0d50bec | close, 392 | Piper group: dataset camera_front (click-fitted once) or a station's own; ARX group: camera_front NaN | group from `meta/episodes` q99 of joint 3 (priors `groups.arx`), every episode; `station` thumbnail runs (469 keys), a station with no block takes the dataset camera (`fallback`) | `r4r check` sync flag, frozen-state check | 1.6 / 0.00 | 9 / 0.0 | ARX group 59 h NaN; 37 % of fresh clicks > 30 px (per-episode tail) unflagged | none per episode (dataset camera from 25 checked clicks, once) | 10 eps, 10 fast, 1 with a NaN camera, 10 fallback key; vs main: identical (float32 rounding) | **automatic** |
| hiw-500/hiw-500 | close, 378 | head and wrists held (one-time click and pick fits), fast; status row predates a fresh facing set that fails (12.4 px = 4.8 %, `unitree__g1.md`) | none (no unit or home id in the data) | `r4r check` sync flag, frozen-state check (`r4r correct` 12.4 -> 9.6 px measured, not adopted) | 2.2 / 0.00 | 15 / 0.0 | clothes washing (14.7 h, head 20-50 px off) and wrists (29-38 px) drawn, unflagged | none | 10 eps, 10 fast; vs main: identical (float32 rounding) | **automatic** |
| open-x-embodiment/fractal20220817 | close, 351 | one static camera held (SimplerEnv RT-1 pose); joints from an `r4r ik` side table; status row predates a fresh facing set that fails (15.2 px = 4.8 %) | none | `r4r check` sync flag, frozen-state check | 1.1 / 0.00 | 27 / 0.0 | driving episodes (0.9 %) drawn static | none; **the IK side table lives in scratch** (`r4r-cache/ik/...`), a durability risk, not a manual step | 10 eps, 10 fast, 1 sync-flagged; vs main: identical (float32 rounding) | **automatic** |
| realsource-world/realsource-world | passing, 341 | every camera recorded per episode (upstream hand-eye; 1,819 bad records replaced by their station median once); right base per station (11 of 12) | `station` = recorded camera serial set, every episode; the 12th station (113 episodes) takes the dataset base (`fallback`) | fit check inside reconstruct; `r4r check` sync flag, frozen-state check | 9.9 / 0.00 | 72 / 0.0 | per-episode tail (3 of 18 clicks 59-116 px) unflagged | none | 10 eps, 10 fast, 1 fallback key; vs main: identical (float32 rounding) | **automatic** |
| sharpadex/* | passing, 300 | vendor calibration per robot and season (15 priors files), every camera held, fast | root name (robot id, season) through `priors/sharpadex/family.json`; a root of an unknown robot matches nothing and is not reconstructed (no priors: listed, never drawn); a new season of a known robot falls to that robot's catch-all file (silently) | `r4r check` sync flag, frozen-state check | 4.1 / 0.00 | 54 / 0.0 | 26 roots never clicked (14 h); unknown robots: no output | new robots: `priors/sharpadex/tools/make_priors.py` on the season's `camera_calibration.json` (automatic, no clicks) | 10 eps, 10 fast; vs main: identical (float32 rounding) | **automatic** |
| agibot-world/g2-cohort-02 | close, 198 | cohort-01's recorded mounts (same unit), fast | none | `r4r check` sync flag, frozen-state check | 39.2 / 0.00 | 139 / 0.0 | sync flag (33 % of a 42-episode sample); hand views 44 px unflagged | none | 10 eps, 10 fast; vs main: identical (float32 rounding) | **automatic** |
| open-x-embodiment/language-table | passing, 196 | 4 static cameras per placement (`stations.A-D`, PnP on clicked pusher tips once); joints from an IK side table (scratch) | `station` from a thumbnail labeller (scratch `label.py`), 440,038 of 442,226 episodes; the other 2,188 take the upstream sim camera (`fallback`) | `r4r check` sync flag, frozen-state check | 1.2 / 0.00 | 153 / 0.0 | fallback episodes listed | a new placement would need clicks; the IK side table lives in scratch | 10 eps, 10 fast, 2 fallback key; vs main: identical (float32 rounding) | **automatic** |
| robomind2/dual-franka-real-all-tasks | passing, 178 | wrists held; camera_front and camera_top light per episode; camera_left per setup (A/B, `r4r station`); camera_right per setup (7 of 28 keys, `r4r silhouette` with SAM 3) | `station.camera_left` (thumbnail distance to references; 28,056 unlabelled) and `station.camera_right` (DINO layout clusters, 75,868 keyed), scratch tools, every episode keyed or NaN | light solve inside reconstruct; `r4r check` sync flag, frozen-state check | 25.8 / 0.00 | 562 / 0.0 | camera_left NaN on 28,573 episodes, camera_right NaN outside 7 setups (~138 h) | none; unfitted keys are NaN | 10 eps, 10 light, 7 with a NaN camera, 7 fallback key; vs main: identical (float32 rounding) | **partial** |
| robobrain-x0/r1lite | passing, 175 | galaxea's cameras and odometry correction, held (type file `r1lite.json`), fast | `meta/info.json` `robot_type` through `family.json`, per root; an unknown type gets no priors and is not reconstructed (listed) | `r4r check` sync flag, frozen-state check | 5.6 / 0.00 | 9 / 0.0 | per-frame tail (6 of 19 clicks > 60 px) unflagged | none | 5 eps, 5 fast, 1 sync-flagged; vs main: identical (float32 rounding) | **automatic** |
| actionnet/actionnet | close, 156 | T1 head (one-time 4° pitch from clicks); priors groups for hand12 (GR2, own head) and factory; station t2 (18.24° head) | groups from recorded statistics (`observation.state/max` col 9, q99 of cols 36/42), every episode; `station` t2 by task name (279 episodes) | `r4r check` sync flag, frozen-state check | 9.4 / 0.00 | 84 / 0.0 | per-episode head spread (3-4°) uncorrected, unflagged; other factory sessions 42-60 px | none per episode (T1, t2, GR2 heads from one-time clicks); a per-episode head (DINO, as `r4r correct`) is not wired in | 10 eps, 10 fast, 2 sync-flagged, 10 fallback key; vs main: main's reconstruct wrote no shard (groups of two descriptions in one shard) | **automatic** |
| robocoin/lane01-leju-kuavo | close, 143 | head held (+19.5° pitch zero, 2026-11-18 camera shift); per-episode arm offsets `offset.zarm_*` from the episodes table; walking episodes: base not calibrated | `station` standing / walking from the leg-joint range, every episode; standing with offsets 8,291, standing gated out 2,692 (drawn without offsets), walking 6,914 fail with the reason (96 h) | `r4r check` sync flag, frozen-state check; the per-episode offsets are read from the table, not refitted | 3.3 / 0.00 | 17 / 0.0 | walking: failed episodes (96 h); gated-out standing episodes drawn without offsets, unflagged | **the validated 17.2 px needs the offsets refitted at gate 4 on the shifted head; the fit is a scratch script (`verify/push/kuavo/kroll.py`), not a repo step** | 10 eps, 6 failed/4 fast, 6 failed, 4 fallback key; vs main: identical (float32 rounding) | **needs work** |
| lingyu/* | close, 139 | family priors; per-root head (green PCB blobs) and right-arm base, fast; only the head camera is validated | per-root episodes table (`station` = root) on 20 of 22 roots; the other 2 take the family head (`fallback`) | `r4r check` sync flag, frozen-state check | 22.9 / 0.00 | 154 / 0.0 | wrists drawn at ~25 px (above the bar), unflagged | none; per-root head/base fits are scratch scripts run once per root (a new root takes the family head) | 10 eps, 10 fast; vs main: identical (float32 rounding) | **automatic** |
| full-folding/full_folding | close, 131 | wrists held (one-time pad-end clicks); base camera **written NaN** (`nan_cameras`: its per-episode light solve is not validated) | none (the base camera moves every episode) | `nan_cameras: base` + `r4r check` sync flag, frozen-state check | 22.3 / 0.00 | 35 / 0.0 | base camera NaN in every episode | nothing places the base camera (focal unknown, silhouettes fail) | 10 eps, 10 light, 10 with a NaN camera; vs main: identical (float32 rounding) | **partial** |
| robocoin/lane100-leju-kuavo-4 | close, 129 | head held (+22.4°); per-episode arm offsets from the table (11,963 written at gate 2) | `station` standing / walking, every episode; walking (1,912 episodes, 26.7 h) fail with the reason; standing gated out (2,609): no offsets, drawn | `r4r check` sync flag, frozen-state check; the per-episode offsets are read from the table (rolled out over every standing episode) | 7.0 / 0.00 | 32 / 0.0 | walking failed; gated-out episodes (status: 21 h) unflagged | none for the delivered episodes (the offset fit is a scratch script, run over all of them) | 10 eps, 10 fast, 10 fallback key; vs main: identical (float32 rounding) | **automatic** |
| dreamdojo-gr1/whole-body | close, 88 | ego mount held (head yaw +2.56° from clicks, once), fast | none | `r4r check` sync flag, frozen-state check | 3.6 / 0.00 | 22 / 0.0 | reaching hands (p90 40-49 px) unflagged; a per-episode DINO head (15.0 -> 13.2 px) not wired in | none | 10 eps, 10 fast; vs main: identical (float32 rounding) | **automatic** |
| kai0/task_c--base | close, 61 | hands held; top_head per video file (`station.top_head`, 8 episodes per file) from a pooled silhouette fit per file; the dataset top_head is only a start, so a file not fitted yet is NaN | `station.top_head` = `c<chunk>-f<file>` from `meta/episodes`, every episode | `r4r check` sync flag, frozen-state check | 0.7 / 0.00 | 1 / 0.0 | top_head NaN on every file not fitted (864 of 870 files) | ARX X5 arm model off (60.8 px on fresh files whatever the camera); per-file run not done | 10 eps, 10 fast, 10 with a NaN camera, 9 fallback key; vs main: identical (float32 rounding) | **needs work** |
| robomind/agilex-real | passing, 59 | every camera held at dataset level, fast | none (no table) | `r4r check` sync flag, frozen-state check | 2.3 / 0.00 | 6 / 0.0 | ~2 % of episodes in another room drawn with the same camera, unflagged | none (camera_front from 33 clicks, once) | 10 eps, 10 fast; vs main: identical (float32 rounding) | **automatic** |
| trex/trex | passing, 51 | head held (turn from `r4r check` estimates, no clicks), wrists by eye | none | `r4r check` sync flag, frozen-state check | 11.1 / 0.00 | 17 / 0.0 | wrists not validated | none | 10 eps, 10 fast; vs main: identical (float32 rounding) | **automatic** |
| rw-rl/r1lite-spray-bottle-head-install | passing, 44 | galaxea R1 Lite priors per root (swerve correction on the mobile roots), fast | none | `r4r check` sync flag, frozen-state check | 15.5 / 0.00 | 13 / 0.0 | reaching right arm ~2 cm off, unflagged; wrists not validated | none | 10 eps, 10 fast; vs main: identical (float32 rounding) | **automatic** |
| kai0/task_b--base | close, 42 | hands held; top_head per video file (`station.top_head`, 8 episodes per file) from a pooled silhouette fit per file; the dataset top_head is only a start, so a file not fitted yet is NaN | `station.top_head` = `c<chunk>-f<file>` from `meta/episodes`, every episode | `r4r check` sync flag, frozen-state check | 0.7 / 0.00 | 1 / 0.0 | top_head NaN on every file not fitted (743 of 749 files) | the camera fits per file, but the left arm is 36.7 px off (arm model, not the camera); per-file run not done | 10 eps, 10 fast, 10 with a NaN camera, 9 fallback key; vs main: identical (float32 rounding) | **needs work** |
| robomind/ur5e-real | passing, 36 | camera_top held per session (125 of 167 sessions accepted by overlay), fast; before `r4r produce` the frozen episodes were covered and unflagged | `station` = recorded `source/archive`, every episode; 35 sessions without a block NaN | `r4r check` sync flag, frozen-state check (89 % of episodes have a frozen arm state: now flagged per episode) | 1.3 / 0.00 | 10 / 0.0 | frozen episodes flagged by `r4r produce` (`frozen` in `flags.parquet`); 35 sessions NaN | none per episode (sessions judged by eye once) | 10 eps, 10 fast, 4 with a NaN camera, 4 sync-flagged, 10 frozen, 4 fallback key; vs main: identical (float32 rounding) | **automatic** |
| rw-rl/r1lite-shelf-restock-from-cart | passing, 33 | galaxea R1 Lite priors per root (swerve correction on the mobile roots), fast | none | `r4r check` sync flag, frozen-state check | 6.1 / 0.00 | 4 / 0.0 | reaching right arm ~2 cm off, unflagged; wrists not validated | none | 10 eps, 10 fast; vs main: identical (float32 rounding) | **automatic** |
| rw-rl/r1lite-tissue-box-replace | passing, 33 | galaxea R1 Lite priors per root (swerve correction on the mobile roots), fast | none | `r4r check` sync flag, frozen-state check | 9.7 / 0.00 | 11 / 0.0 | reaching right arm ~2 cm off, unflagged; wrists not validated | none | 10 eps, 10 fast, 1 sync-flagged; vs main: identical (float32 rounding) | **automatic** |
| kai0/task_a--advantage | close, 31 | hands held; top_head per video file (`station.top_head`, 8 episodes per file) from a pooled silhouette fit per file; the dataset top_head is only a start, so a file not fitted yet is NaN | `station.top_head` = `c<chunk>-f<file>` from `meta/episodes`, every episode | `r4r check` sync flag, frozen-state check | 1.3 / 0.00 | 1 / 0.0 | top_head NaN on every file not fitted (365 of 382 files) | as task_a--base (its 17 stations copied, same episodes) | 10 eps, 10 fast, 8 with a NaN camera, 7 fallback key; vs main: identical (float32 rounding) | **needs work** |
| kai0/task_a--base | close, 31 | hands held; top_head per video file (`station.top_head`, 8 episodes per file) from a pooled silhouette fit per file; the dataset top_head is only a start, so a file not fitted yet is NaN | `station.top_head` = `c<chunk>-f<file>` from `meta/episodes`, every episode | `r4r check` sync flag, frozen-state check | 1.3 / 0.00 | 1 / 0.0 | top_head NaN on every file not fitted (365 of 382 files) | none per file: the per-file fit is the validated route (round 7, 13.6 px), automatic (`r4r silhouette --select` -> SAM 3 -> `--masks --write`, ~2.4 GPU-s + 2-3 CPU-min per file) but run on 17 files only and not a step of `r4r produce` | 10 eps, 10 fast, 8 with a NaN camera, 8 fallback key; vs main: identical (float32 rounding) | **needs work** |
| rw-rl/r1lite-scan-item-to-bag | passing, 30 | galaxea R1 Lite priors per root (swerve correction on the mobile roots), fast | none | `r4r check` sync flag, frozen-state check | 4.9 / 0.00 | 3 / 0.0 | reaching right arm ~2 cm off, unflagged; wrists not validated | none | 10 eps, 10 fast, 2 sync-flagged; vs main: identical (float32 rounding) | **automatic** |
| rw-rl/r1lite-plug-charger-to-power-strip | passing, 25 | galaxea R1 Lite priors per root (swerve correction on the mobile roots), fast | none | `r4r check` sync flag, frozen-state check | 11.3 / 0.00 | 7 / 0.0 | reaching right arm ~2 cm off, unflagged; wrists not validated | none | 10 eps, 10 fast; vs main: identical (float32 rounding) | **automatic** |
| kai0/task_a--dagger | close, 22 | hands held; top_head per video file (`station.top_head`, 8 episodes per file) from a pooled silhouette fit per file; the dataset top_head is only a start, so a file not fitted yet is NaN | `station.top_head` = `c<chunk>-f<file>` from `meta/episodes`, every episode | `r4r check` sync flag, frozen-state check | 1.0 / 0.00 | 1 / 0.0 | top_head NaN on every file not fitted (416 of 433 files) | as task_a--base (round 7, 17.9 px) | 10 eps, 10 fast, 9 with a NaN camera, 9 fallback key; vs main: identical (float32 rounding) | **needs work** |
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
| groot-x-embodiment-sim/panda-omron-base | passing, 273 | every camera recorded per episode or held at the simulator's placement; joints from the record; side cameras from upstream `cam_configs` per episode (66,854 of 70,469); the other 3,615 light (~35 CPU-s each) | none needed (per-episode records, or one setup) | reconstruct only (fast route; no check on simulated data) | 12.9 / 0.00 | 253 / 0.0 | none needed (simulation ground truth) | none | 10 eps, 5 fast/5 light, 10 fallback key; vs main: identical (float32 rounding) | **automatic** |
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
  `OUT/group-<name>/` (its own twin after `r4r merge`), the rest to `OUT`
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

## Asked about, outside the passing and close rows

- **PrimeBot** (failing): per-unit corrections from checked clicks on 6 of 9 units; units 000,
  001, 004, any new `robot_id` and the 1,473 episodes without an id fall back automatically to the
  dataset head (about 34 px, not validated). `r4r produce` lists them as `fallback`.
- **xvla-soft-fold** (failing in `docs/status.md`, newer records 4.7-9.4 px): cam_high and the
  right base per session (`source/group`, 20 sessions; 16 fitted by `r4r silhouette --free-body`);
  the 4 failing sessions and 242 unkeyed episodes keep the dataset camera (`fallback`).
- **lane02** (failing, 34 px): Piper joint zeros per episode and arm (`offset.*`) derived from the
  recorded end effector for all 16,258 episodes (scratch `fwclass.py` / `fwwrite.py`); cam_high
  per setup (588 keys), 2,109 episodes in start-only setups NaN.

## Status rows older than their records

- hiw-500 and fractal: fresh facing sets fail (12.4 px = 4.8 %, 15.2 px = 4.8 %;
  `unitree__g1.md`, `everyday-robots__mobile-manipulator.md`) while `docs/status.md` says close.
- dual-franka camera_right: 7 setups written on 2026-11-18 (40 h), `docs/status.md` still NaN.
- g2-cohort-02: 33 % of a 42-episode sample sync-flagged; `docs/status.md` (b) says 0 h.

## Risks that are not manual steps

- **Side tables in scratch** (`/e/scratch/reformo/blanchon1/r4r-cache/`): robocasa365 mg /
  composite / atomic, nvidia-kitchen-demos, handson (joints), fractal and language-table (IK).
  Every episode is covered, but the tables are not under `priors/` and scratch refuses new files
  and is purged; without them those datasets (about 3,000 h) cannot be produced.
- **Per-dataset keying tools in scratch** (fineart background assignment, dual-franka keys,
  language-table labels, LingYu head fits, Kuavo offsets): the delivered episodes are all keyed;
  new episodes would need them ported.
