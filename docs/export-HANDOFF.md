# r4r-ego export: handoff (2026-12-02, ~12:15 CET)

The ego-feature export into the finerobotics LeRobot v3 roots is driven by an unattended supervisor on the
login node: `jupiter/hf/ego_campaign.py supervise`. This file explains how to look after it.

## Running it

```bash
cd /tmp/blanchon1/ego/wt-d          # worktree, branch ego-d
source /tmp/blanchon1/r4r-prod/prod.sh >/dev/null 2>&1   # prod token; never print it
export R4R_HF_HOME=/tmp/blanchon1/ego/tmp/wt-d/hf PYTHONPATH=/tmp/blanchon1/ego/wt-d/src \
       HF_HOME=/tmp/blanchon1/ego/tmp/wt-d/hfhome HF_HUB_DISABLE_PROGRESS_BARS=1
nohup $P jupiter/hf/ego_campaign.py supervise --one-repo --bundle $(cat /tmp/blanchon1/ego/tmp/wt-d/bundle18.txt) \
  --passed hrdexdb holoassist touchscale stereo-550 axis egoverse dreamzero-egoverse-360-pretrain xperience-10m \
           captaincook4d openaoe-2000h stera-10m egosuite hubego-100k rekadaily-10k human-1m-100k robocap-10k \
  >> /tmp/blanchon1/ego/tmp/wt-d/supervise.log 2>&1 &
echo $! > /tmp/blanchon1/ego/tmp/wt-d/supervise.pid
```

**Bundle:** `ego-0050e70031` (bundle18). Build a new one with `ego_export.py bundle`. A 429 can leave
it unsynced. If it does, upload the 6 files with `hf buckets cp`, then check them with `list_bucket_tree`.

**Flags:**
- `--one-repo`: a repo pushes only when no other repo is between its push and its squash.
- `--frozen`: no relaunch, push or retype. Use it when org storage is full.
- `--hold FAMILY`: converted but not pushed.
- `--passed`: families whose sample comparison already passed, so validation skips it.

**Files:**

| what | path |
|---|---|
| state, per root (stage, run, jobs, finalize_job, guarded, …) | `$R4R_HF_HOME/ego-campaign.json` |
| state, per repo (squash stage, head, purged_tb; `hold` blocks a squash) | `$R4R_HF_HOME/ego-campaign-repos.json` |
| root-check results, cached by revision | `$R4R_HF_HOME/root-checks/` |
| squash log | `$R4R_HF_HOME/squashes.jsonl` |
| purge log | `/tmp/blanchon1/ego/purge-log.jsonl` |
| staging deletes | `/tmp/blanchon1/ego/staging-deleted.jsonl` |
| supervisor log | `/tmp/blanchon1/ego/tmp/wt-d/supervise.log` |

**Stages:** converting → converted → pushing → pushed → (retyping) → validated → squashed. Others:
failed, paused, skipped.

**Each round:**
1. Guards for pushed roots, 4 at a time. A root failing on NaN gets `nanfix`.
2. Validate.
3. Relaunch missing files (up to 4 times).
4. Push the converted roots of a repo as one finalize job on cpu-upgrade, after the 1.5× headroom check.
5. When every root of a repo is validated or skipped: squash (it must be our commit) → root-check
   before and after → LeRobot filtered load → purge → `catalog_repin_dead` → pin every row of the repo
   to its head → `check_all_rows` → read a data file and a video at each pin → delete the repo's staging.

**Resume after a kill:**
- Kill the supervisor and its children: `kill PID $(pgrep -P PID)`. Never use broad pkill.
- Edit the JSON only while the supervisor is stopped (`/tmp/blanchon1/ego/tmp/wt-d/setstage.sh KEY=STAGE`
  stops it, edits, and restarts it).
- Then restart it with the command above. Cached root-checks and part files are kept.
- Converts skip a file only when both of its part files (json and parquet) exist.

**Cancels:** use `hf jobs cancel`, and record each one in BOTH
`/tmp/blanchon1/prodeng2/wt/experiments/production/cancels.jsonl` and `/tmp/blanchon1/r4r-prod/hf/cancels.jsonl`.

## State at 12:15

**Squashed and purged (14 repos):** captaincook4d, hrdexdb, holoassist, touchscale, stera-10m, axis-v1
(ego-human-native), openaoe-2000h, egoverse, dreamzero, rekadaily-10k, hubego-100k, stereo-550,
xperience-10m, plus egosuite partially. egosuite's 16 roots were squashed at 61b28e24 and purged 0.218 TB.

**Remaining:**

| repo | roots | where it stands |
|---|---|---|
| egosuite | 6 | pushing. Needs the final repo squash after they validate; the 16 already squashed are still `validated` and get included. |
| human-1m-100k-part2 | 4 converted + stereo-wrist-1200p converting | stereo-wrist-1200p: 160 jobs |
| human-1m-100k-part3 | d0d4ed55-mono, ee4c2f1e | converted |
| human-1m-100k-part4 | d0d4ed55-stereo-wrist-720p | converted |
| human-1m-100k | 22310db8-stereo-1200p | converting, 240 jobs, about 11k of 38k files done at 05:30 (more since) |
| robocap-10k | | converting, last ~14 files |

**Order:** let the converts finish, then push repo by repo, each one squashed before the next push.
SOMA-X agents read ego-campaign.json. No push or squash runs on a repo that has a `pre-somax*` branch.

## Guards and their exceptions

**Guards** (`ego_export.py root-check`, validate, and the squash steps):
- ego features are present in info.json and in every data file, with equal counts.
- At most 1 % of episodes have errors.
- meta/info.json and meta/stats.json parse as strict JSON (no NaN).
- `r4r/record` strings parse as strict JSON.
- No 3-level fixed-size list columns.
- LeRobot filtered multi-episode load works.
- Delivered columns are unchanged.

**Exceptions:**
- **Size:** files split before the list-type fix and rewritten after may be up to **110 %** of
  `data_files_size_in_mb`. Validate is called with `--retyped`, and `validate.json` lists the files over
  the limit (`over_limit`).
- **Intrinsics, all-NaN:** a delivered `observation.camera.*.intrinsics` that is NaN in every row is
  filled with the export's value. human-1m uses SELF_K with source `self`. A partial fill is refused.
- **Intrinsics, kept:** a delivered intrinsics column that equals ours wherever both have values is kept
  as delivered (robocap).
- **Intrinsics, KB4:** the 22310db8 stereo roots (human-1m-100k 22310db8-stereo-1200p; part2
  22310db8-stereo-wrist-1200p and -b) have their delivered double-sphere intrinsics overwritten by the
  spec KB4 fit. This is `REPLACE_INTRINSICS` in `src/r4r/ego/export.py`. The feature gets a note, the old
  entry goes in `r4r_ego.replaced_features`, and the double-sphere model stays in `camera.calibration`.
- **captaincook4d** hololens_sync_pv_video: 8 of 335 episodes are NaN with `r4r/error` (upstream sync is
  shorter than the rows). Allowed via `KNOWN_ERRORS`, and flagged in removal-proposals.
- **egosuite** egopro-left-wrist-fragment-fps30: its 1 episode fails, so the root has no features.
  Listed in `NO_FEATURES` and flagged in removal-proposals.
- **openaoe** was redone over an export that had failed (validation exempts r4r/error and
  r4r/source_episode_index).

## Spend

Ego HF Jobs: about **$50 at 06:45**, against a **$56 cap**. Run
`experiments/production/spend.py --json` in `/tmp/blanchon1/prodeng2/wt` and sum the `ego-*` runs.
Converts cost about $0.135 per 1,000 h. The 22310db8 stereo roots are slower, about 50 s per file per job.
Finalize runs on cpu-upgrade only; cpu-xl costs $1/h and is never used.

## Known issues

- **Hub API 429s:** the token is shared, with a limit of 3000 calls per 5 min. The supervisor treats them
  as transient. Bucket syncs can fail silently, so verify uploads.
- **Bucket mount:** writes are asynchronous. Jobs `os.sync()` and wait 90 s before exiting; the
  supervisor relaunches any missing parts.
- **Disk usage logging:** convert jobs log `/work` usage, but the figure is the shared node disk. HF
  jobs disable the xet chunk cache because pods were evicted at 50 GB.
- **Purge timing:** right after a purge, a pre-squash sha can still serve its old blobs. The
  post-squash probe cannot prove a purge. The protection is pinning every catalog row to the head.
- **openaoe** second squash purged 0 blobs (count 0, 5,841 kept in main). Rerun
  `ego_export.py purge finerobotics/openaoe-2000h --expect HEAD --dry-run` later, in case the listing
  was lagging.
- **Squash and purge logs:** purge-log.jsonl also contains SOMA-X entries for hrdexdb and stera, which
  use the same purge code.
- **Cleanup:** temp files under /tmp/blanchon1/ego/tmp/wt-d need cleaning at the end. Keep hf/,
  supervise.*, setstage.sh, spendwatch.sh and bundle*.txt while the supervisor runs.
