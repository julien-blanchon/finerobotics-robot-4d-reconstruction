# Video colour fix (BGR stored as RGB), 2026-11-24

## The problem

Some delivered datasets were encoded from BGR frames read as RGB, so red and blue are swapped in
every RGB camera: in robomind2/ark the bananas are blue and the apples dark blue. The swap is in
the delivered and published mp4s themselves. For example, ark `camera_top/chunk-000/file-071.mp4`
has the same sha256 on `finerobotics/robomind-v2` and in the delivery, and decoding it with plain
ffmpeg shows blue bananas. r4r's viz and click tools only show what the videos hold. Click and
geometry validation do not depend on colour. Colour-dependent steps (SAM 3 text prompts, the VLM
`annotation/*` colours) saw the swapped colours.

## How affected roots were found

- **Annotation check:** across all 854 delivered roots, the colours named in each episode's task
  text, or an object's intrinsic colour (banana = yellow, strawberry = red...), were compared with
  the colours in the per-episode VLM annotation `annotation/objects_present`. Multi-colour tasks put
  the noise around 0.2-0.5 of checks; swapped roots score 0.85-1.0.
- **Visual check:** contact sheets of spread episodes for robomind, robomind2 and the top suspects,
  with known-colour objects (banana, tomato, corn, apple, wood).

Swapped, high confidence (fixed here unless deferred):

| repo | roots |
|---|---|
| robomind-v2 | ark-426fff1bb6b5 (+ --geometry), ark-mobile-91a835e9e63e, agilex-mobile-9b0e1fbfc5ad, tianyi-mobile-1d68841d0290, tienkung-humanoid-ab2e08a6b9ed; dual-franka-sim-a7e895337643 (+ --geometry; run `cf2`, after its re-cut push); **deferred:** agilex-5b28c0d50bec (after the removal re-cut push) |
| robomind-v1 | agilex-real, franka-top-1280x720 (+ --geometry), ur5e-real, failure-franka-2rgb (+ --geometry), failure-franka-3rgb (+ --geometry), failure-ur-4rgb (+ --geometry), franka-1rgb-real, tienkung-gello-real-384, franka-sim-v10-4cam, franka-sim-v10-4cam-front720 |
| open-x-embodiment | utaustin-mutex |
| aist-bimanip | schema-03 (+ --geometry) |
| rdt-ft-data | rdt-ft-data |

Medium confidence, not approved and not done:

- robomind-v1: dual-fr3-real, tienkung-gello-real-288, tienkung-prod1-gello-real, tienkung-xsens-real-288/384.
- robomind-v2: tienkung-humanoid-01fdb4938850.
- Others: robocoin lane101-ai2-alphabot-2, OXE berkeley-fanuc-manipulation, and three community-v3 so100 roots.

Not swapped: robomind2 dual-franka-real-all-tasks, dual-franka-d268610d68b8, dual-ur5-cbcb019020cd,
dual-ur5-dexhand-8ca1aa164e77 (natural skin and wood); robomind franka-top-640x480 and
franka-sim-v10-3cam (yellow bananas).

The `annotation/objects_present` colour words of the swapped roots describe the swapped videos
("blue banana") and are not corrected. That was not approved.

## The fix

The tool is `jupiter/hf/color_fix.py` (plan / launch / status / launch-commit). Each RGB mp4 is
re-encoded at its own path:

    ffmpeg -i in.mp4 -map 0:v:0 -vf "format=gbrp,shuffleplanes=0:2:1,format=yuv420p" \
      -c:v libx264 -preset medium -crf 22 -g 8 -bf 3 -pix_fmt yuv420p -fps_mode passthrough \
      -video_track_timescale <1/time_base> [the source's colour tags] -movflags +faststart out.mp4

Per file, the job requires the same packet count, the same sorted pts list (md5), and the middle
frame matching the original frame with R and B swapped (PSNR >= 30 dB). Otherwise the file is not
written. The LeRobot v3 layout, `meta/` and data files are untouched, so r4r exports (which never
write videos) stay valid.

- **Encode:** HF Jobs (cpu-upgrade, finerobotics namespace). The repo is mounted read-only at the
  listed sha. Outputs go to `hf://buckets/finerobotics/r4r-prod/color-fix/<run>/out/`, with one
  verify line per file in `verify/job-<i>.jsonl`.
- **Commit:** one HF Job per repo commits from the bucket to main, in batches of at most 400 files
  or 8 GiB. Each commit names its parent_commit, after checking that every target path still has
  its listed original lfs sha256. Then a card commit adds "Video colour fix (2026-11-24)" to each
  fixed root's `README.md`, or to the repo card for roots without one. Commits are logged in
  `commits-<repo>.jsonl`.

## Open

- **agilex-5b28:** done 2026-11-25 (runs `cf3`, `cf3b`; see Log). `video_rb_main: "rgb"` is set in
  its priors.
- **Future re-exports and re-cuts (done 2026-11-24):** these read the BGR `pre-r4r` sources. The
  priors flag `"video_rb_swap": true` (set on every fixed or deferred root above that has a priors
  file) makes `r4r.video_cut` re-encode each video file the export writes with red and blue
  swapped back (never a stream copy; checked against the source swapped), and the export records
  `r4r.video_rb_swap` in `meta/info.json`. The post-check's `colour` block compares a cut file's
  frame with the same episode in `pre-r4r` and fails when the orientation is not the expected one.
  For the deferred roots (agilex-5b28, dual-franka-sim) the cut files therefore land in RGB: the
  colour pass after their push must recolour only the files whose lfs sha256 is still the
  `pre-r4r` one.
- **Exports read from main** (`r4r.source_view`, 2026-11-25): a view's videos are main's, so
  the swap depends on main's orientation, which the priors give as `video_rb_main`: "rgb" (the
  roots cf1 and cf2 recoloured: cut as they are) or "bgr" (main still the delivery's: cut files
  swapped back). Unset on a `video_rb_swap` root, such an export stops before cutting. The gap
  this closes: agilex-5b28's re-export from main (476ad815, 81e9d2f1) assumed main was RGB and
  pushed 219 BGR files; its colour post-check skipped (no `pre-r4r`). The post-check now takes
  main before the push as the reference of an export read from main (`main_before`).
- **The `pre-r4r` branches** keep the swapped videos (rollback state).

## Log

Run `cf1`, 2026-11-24, 12:18-16:58 CET. There were 43 encode jobs, plus 15 reverse helpers for the
slow ones (the slow forward jobs were cancelled when their helper met them; fill jobs covered the
gaps) and 5 commit jobs. That is 79 cpu-upgrade jobs, about 60 job-hours, **about $1.8**. 6,202
files, 463.7 GB in and 482.7 GB out (+4 %). Every committed file has the same packet count and
sorted pts md5 as its original, and its middle frame matches the original with R and B swapped
(min PSNR 36.1 dB). Spot checks on the Hub: ark ep 1847 `camera_top` (bananas yellow, apples red,
baskets brown); utaustin-mutex (wood table); rdt-ft-data. Verify lines:
`hf://buckets/finerobotics/r4r-prod/color-fix/cf1/verify/`; commits: `.../commits-<repo>.jsonl`.

| repo | files | video commits (main) | card commit |
|---|---|---|---|
| open-x-embodiment | 40 | 34770e0275 -> 46b04132c4 (1) | 46b04132c4 -> 6619a74dd5 (repo card; the root named on the second commit) |
| aist-bimanip | 45 | 4e888796dc -> 7cf027f5a0 (1) | 7cf027f5a0 -> b5d57c4b24 (repo card) |
| rdt-ft-data | 411 | 733e709fa9 -> 24f1f94ba8 (4) | 24f1f94ba8 -> da44450df2 (repo card) |
| robomind-v1 | 1,609 | 7878711419 -> 0c32165843 (14) | 0c32165843 -> 47abcf8352 (agilex-real card + repo card) |
| robomind-v2 | 4,097 | b7a2ee6a88 -> 7e779c264a (40) | 7e779c264a -> 9134229997 (repo card) |

| root | files | GB in | GB out | min PSNR |
|---|---|---|---|---|
| aist-bimanip schema-03 (+ --geometry) | 40 + 5 | 2.55 | 2.82 | 42.9 |
| OXE utaustin-mutex | 40 | 0.48 | 0.49 | 41.1 |
| rdt-ft-data | 411 | 25.19 | 26.50 | 38.1 |
| robomind agilex-real | 720 | 49.42 | 53.01 | 40.2 |
| robomind failure-franka-2rgb (+ --geometry) | 2 + 2 | 0.01 | 0.02 | 49.4 |
| robomind failure-franka-3rgb (+ --geometry) | 6 + 3 | 0.35 | 0.43 | 43.3 |
| robomind failure-ur-4rgb (+ --geometry) | 16 + 4 | 0.97 | 1.09 | 44.0 |
| robomind franka-1rgb-real | 34 | 1.73 | 2.05 | 42.9 |
| robomind franka-sim-v10-4cam | 256 of 260 | 22.57 | 23.66 | 41.8 |
| robomind franka-sim-v10-4cam-front720 | 72 | 5.62 | 5.89 | 43.7 |
| robomind franka-top-1280x720 (+ --geometry) | 201 + 12 | 7.09 | 9.15 | 43.9 |
| robomind tienkung-gello-real-384 | 130 | 8.52 | 9.72 | 39.9 |
| robomind ur5e-real | 151 of 152 | 6.84 | 8.41 | 43.0 |
| robomind2 agilex-mobile-9b0e1fbfc5ad | 1,395 | 96.13 | 98.71 | 39.3 |
| robomind2 ark-426fff1bb6b5 (+ --geometry) | 1,914 + 85 | 173.12 | 176.83 | 36.1 |
| robomind2 ark-mobile-91a835e9e63e | 516 | 49.60 | 49.16 | 37.8 |
| robomind2 tianyi-mobile-1d68841d0290 | 18 | 1.36 | 1.41 | 42.9 |
| robomind2 tienkung-humanoid-ab2e08a6b9ed | 169 | 12.20 | 13.35 | 39.7 |

**Not fixed (5 files, still BGR):** `robomind-v1` franka-sim-v10-4cam `file-054.mp4` of all four
cameras and ur5e-real `camera_top/chunk-000/file-095.mp4`. Their source packets carry duplicate pts
(file-054: 3,332 duplicates and gaps of 2 frames). ffmpeg and PyAV re-encodes cannot keep those
exact timestamps (the muxer rewrites them), so the pts check refused them. These two roots got
no card note at first. **User decision (2026-11-24): leave them BGR.** The robomind-v1 card section
now names the two roots as fixed and lists the five exceptions (commit 47abcf8352 -> c89bc22429).

Run `cf2`, dual-franka-sim-a7e895337643, after its re-cut push (main 83414fd135, layout and colour
ok). 540 RGB files still equal to `pre-r4r` (510 in the root, 30 in --geometry) were re-encoded and
verified (min PSNR 41.0; 17 encode jobs incl. reverse helpers). The 6 files r4r re-cut were RGB
already and were skipped. Video commits 83414fd135 -> dd605af3ba, then (after a Hub storage billing
stop, resumed about 20:50 UTC) dd605af3ba -> 3bda244b4d (4 in all). Card commit 3bda244b4d ->
768ae58355: the root README, plus the repo card for the twin. The staging (28.4 GB) was deleted, and so
was cf1's (482.7 GB).

Runs `cf3` + `cf3b`, agilex-5b28c0d50bec, 2026-11-25, on its final re-export (main 476ad815df). That
export came from main, which was still BGR, so it did not apply video_rb_swap: its `info.json` has no
`r4r.video_rb_swap`, and a cut file (camera_front chunk-001/file-152) matched `pre-r4r`'s orientation
directly (chroma PSNR u 47 / v 50 unswapped vs 36 / 37 swapped). The cause and fix are in a6aecbee's
`video_rb_main` priors field (main 927cdfeb). So all 4,467 RGB files were recoloured:
- `cf3`: the 4,248 still equal to `pre-r4r`, 231.9 GB -> 251.8 GB.
- `cf3b`: the 219 r4r wrote, 7.0 -> 7.4 GB.

All verified (same pts and count; min PSNR 38.7). The staged outputs' sizes were checked against the
verify lines after the helpers were cancelled. Commits:
- cf3b: 476ad815df -> 3dfe7c27b7 (1), card -> dfb2684e2e.
- cf3: dfb2684e2e -> 812e5a9c7a (30), card -> 96bb5c7248 (root README).

After the fix, the same cut file's chroma matches `pre-r4r` swapped (u 49 / v 46 vs 36 / 38
unswapped). Staging deleted (259 GB). `priors/robomind2/agilex-5b28c0d50bec.json`:
`"video_rb_main": "rgb"`.
