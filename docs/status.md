# Dataset status (2026-11-17)

Every root of the delivery (`/e/data1/datasets/playground/mmlaion/guybrush/delivery`), geometry twins skipped, with its status on main. Built by `experiments/status/build.py` from `experiments/status/inventory.py`: hours, episodes and cameras from `meta/info.json` and `meta/episodes`; coverage from the priors and episodes tables, as `r4r reconstruct --plan` counts routes, without loading an episode; statuses read off the records (`docs/verification.md`, `priors/onboarding/*.md`, the 2026-11-17 report, later merges) and written in `build.py` (`CURATED`). Inventory: `/e/scratch/reformo/blanchon1/r4r-cache/status-2026-11-17/inventory.csv`.

**Statuses.** *passing*: held-out click median ≤ 15 px at 512 px wide (or ≤ 2.3 % of a narrower native width), or a simulated dataset matching its ground truth; *close*: above the bar but ≤ 20 px (≤ 3.9 %), or passing only after a step not yet run; *failing*: measured above that; *unvalidated*: priors written (often every camera held), but no held-out click set or ground-truth check; *blocked*: a reason in the record (no joint states, commanded states, no robot in view); *not attempted*: no priors. Families of hundreds to tens of thousands of single-episode roots (RoboBrain-X0, SharpaDex, LingYu, PrimeBot) are one row per root type with the record hours of the whole family; their coverage is measured on the roots present in the delivery subset.

## Totals by status

| status | real: datasets | real: hours | sim: datasets | sim: hours | all hours |
|---|---|---|---|---|---|
| passing | 32 | 10,548 | 47 | 31,023 | 41,571 |
| close | 17 | 10,353 | 0 | 0 | 10,353 |
| failing | 15 | 1,100 | 0 | 0 | 1,100 |
| unvalidated | 358 | 2,616 | 31 | 197 | 2,814 |
| blocked | 62 | 1,044 | 9 | 277 | 1,321 |
| not attempted | 54 | 111 | 2 | 27 | 138 |
| **robot total** | 538 | 25,772 | 89 | 31,525 | 57,296 |
| out of scope (human, UMI, video only) | 102 rows | 147,226 | | | |

Rows are datasets, or root types for the many-root families (so 'datasets' counts rows, not roots).

## Hours: covered, flagged, validated

How a claim like "X of Y hours are ready" is made precise, for every passing or close dataset:

- **(a) covered**: hours of episodes in which every camera the priors keep gets a pose (held, recorded, or a light solve from a start) under `--uncalibrated nan`. It is computed from the priors and episodes tables, not from records; cameras the priors `ignore` are left out. *(some)*: at least one camera NaN.
- **validated part**: the hours the click set was drawn from, when a record restricts it (written setups, moving episodes, episodes with offsets, a head camera only).
- **(b) flagged**: hours an automatic check flags (sync, offset gate, robots never clicked), where it was run. A share measured on a random sample is extrapolated.
- **verified by sample** = validated part − (b), when the click set is a random draw over that part. Otherwise the hours go to **thin sample** (few clicks, few episodes, one setup, or another dataset's clicks). **covered beyond validation**: covered hours outside the validated part, e.g. setups written but never clicked.

Every verified figure is an extrapolation: n clicks on a few to a few dozen episodes stand for thousands of episodes. The n and sample of each are in the last column. Simulated datasets are validated by ground truth on sampled episodes, not by clicks.

- **real, passing**: covered 7,976 h; verified by sample 5,955 h; thin sample 981 h; flagged 185 h; covered beyond validation 1,386 h; pending outside main 864 h
- **real, close**: covered 10,009 h; verified by sample 7,994 h; thin sample 957 h; flagged 629 h; covered beyond validation 430 h; pending outside main 0 h
- **sim, passing**: covered 31,023 h; verified by sample 30,206 h; thin sample 818 h; flagged 0 h; covered beyond validation 0 h; pending outside main 0 h

| dataset | status | h | (a) covered h (some) | validated part h | (b) flagged h | verified by sample | thin sample | covered beyond | (c) validation |
|---|---|---|---|---|---|---|---|---|---|
| airoa-moma-5k/airoa-moma-5k | close | 5,025 | 5,025 | 4,617: 46 of 50 HSR units with a per-unit head mount | 0: — | 4,617 | 0 | 408 | `verify/clicks/airoa-moma-5k__airoa-moma-5k*.json`, both sets; n 35, median 15.6 px, p90 32; 2026-11-17; sample: 35 clicks on 25 episodes, 17 robots; fresh set alone 18.6 px (n 14) |
| agibot-world/g1-cohort-04 | close | 2,620 | 2,620 | 2,620: whole dataset | 629: sync flag: 21 % of 100 random episodes, 24 % of frames; extrapolated | 1,991 | 0 | 0 | visible-tip re-check: 15.2 px without `r4r correct`, 13.2 with it (n 49, 25 in-sync episodes); hands 20.3 px (n 33); n 49, median 15.2 px; 2026-11-17; sample: 25 random in-sync episodes; passes only after `r4r correct` (per-episode DINO rotation), not yet run on the dataset |
| abc-130k/abc-640x480 | passing | 1,752 | 1,677 | 1,677: whole dataset | 0: — | 1,677 | 0 | 0 | fresh all-camera clicks (81d1ba1, `i2rt__yam.md`); n 15, median 12.3 px; 2026-11-17; sample: fresh random episodes, every camera; held-out visible-tip set 13.2 px (n 20), all 28 clicks 17.9; 75 h without a station |
| fineart/fineart | passing | 1,718 | 1,586 (132) | 1,287: 6 stations + placement u18163 (`trossen__ai_stationary.md`); st5282 held (10-18 px) and 10 other placements NaN | 0: — | 1,287 | 0 | 299 | fresh clicks over all 7 stations (fineart.stations-2026-11-17), cam_high; n 19, median 5.9 px; 2026-11-17; sample: random episodes of the 7 station placements; per-episode station assignment by background (92.7 % of episodes); 22 % of the new-placement samples out of sync (proxy), excluded |
| abc-130k/abc-848x480 | passing | 723 | 719 (4.0) | 719: whole dataset | 0: — | 719 | 0 | 0 | fresh all-camera clicks (81d1ba1, `i2rt__yam.md`); n 25, median 10.7 px; 2026-11-17; sample: fresh random episodes, every camera; held-out visible-tip set 17.0 px (n 25); stations 15-19 (3.7 h) not solved |
| molmoact2-yam/bimanual-yam | close | 704 | 704 | 704: whole dataset | 0: — | 704 | 0 | 0 | fresh all-camera clicks (81d1ba1); n 21, median 15.7 px; 2026-11-17; sample: fresh random episodes |
| openneodata/ur5e | passing | 692 | 3.7 | 3.7: whole dataset | 0: — | 0 | 3.7 | 0 | fresh clicks on setup auto-16216 (47dcb36); stack-cups-reversely-A 10.3 px (n 10); n 8, median 11.2 px; 2026-11-17; sample: 2 setups only (**thin or not representative**); the other ~600 setups: third view NaN |
| openneodata/arx5 | passing | 660 | 140 (521) | 124: 41 third-view setups written (~124 h); other setups: third view NaN | 0: — | 124 | 0 | 16 | fresh facing-frame clicks on the 41 written third-view setups (7aa93d9); n 14, median 7.9 px; 2026-11-17; sample: unused episodes of the written setups; wrist views of the other arm 37.9 px (n 7): not fixed |
| primebot-challenge/official_data--robot_data--* | passing | 532 | 0 (532) | 532: head camera only: wrists NaN in every episode | 0: — | 0 | 532 | 0 | `verify/clicks/primebot-challenge__robot_data.head.2026-11-17.json` (head only); n 28, median 7.5 px, p90 24.6; 2026-11-17; sample: 5 episodes over 4 roots (**thin or not representative**); no episode has every camera; head pass rests on 5 episodes |
| agibot-world/g2-cohort-01 | passing | 516 | 516 | 516: whole dataset | 150: sync flag: 31 % of 94 random episodes, 29 % of frames (~64 % of flags real); extrapolated | 366 | 0 | 0 | visible-tip re-check, in-sync episodes (`docs/verification.md`, 'Re-check on visible fingertips'); n 41, median 10.4 px; 2026-11-17; sample: 33 random in-sync episodes (20 fresh); hands 27.5 px (n 8); validation drawn from in-sync episodes only |
| droid/droid | passing | 512 | 511 (0.3) | 0: main's episodes table still holds the unrepaired records (54 NaN rows); the validated state is the repair table | 0: — | 0 | 0 | 511 | `verify/clicks/droid__droid_heldout2.json` + repaired exteriors (`docs/verification.md`, 'DROID per-episode exteriors'); 320 px wide: 7.0 px = 2.2 %; n 16, median 7 px; 2026-11-17; sample: 12 new random episodes over the dataset, after the exterior repair; pending: 432 h, repair finished in scratch (`droid-ext/full/droid.episodes.applied.parquet`, 16:03), not committed: 84.4 % of episodes both exteriors, 497 h at least one; unrepaired records: 13.4 px at 320 (4.2 %), fails |
| robointer-droid/robointer-droid | passing | 512 | 511 (0.3) | 0: repair applied only to the sampled episodes (165 camera rows) on main | 0: — | 0 | 0 | 511 | as DROID (same episodes; scored on DROID); n 16, median 7 px; 2026-11-17; sample: DROID's clicks (**thin or not representative**); pending: 432 h, after `repair_exteriors.py apply --map` of the finished DROID run; no click on robointer-droid itself |
| galaxea-open-world/r1-lite | passing | 484 | 484 | 484: whole dataset | 0: — | 484 | 0 | 0 | `verify/clicks/galaxea-open-world__r1-lite*.json` (old + fresh + fresh2); n 34, median 13.7 px, p90 34; 2026-11-17; sample: random episodes over the dataset (8 + 5 + 8 episodes); wrist views of the other arm ~32 px (2026-11-16, not re-clicked) |
| openneodata/flexiv-rizon4 | passing | 412 | 2.2 | 2.2: whole dataset | 0: — | 0 | 2.2 | 0 | `verify/clicks/openneodata__flexiv-rizon4.json` after the gripper fix; n 10, median 11.6 px, p90 13.5; 2026-11-16; sample: station transfer-eggs-A only (**thin or not representative**); one station written; the rest: third view NaN |
| robomind2/agilex-5b28c0d50bec | close | 392 | 341 (51) | 333: Piper group; ARX group 59 h fails (23-53 px) | 0: — | 0 | 333 | 7.7 | held-out clicks on its 5 passing setups (report); n 11, median 15.2 px; 2026-11-17; sample: 5 setups (**thin or not representative**) |
| hiw-500/hiw-500 | close | 378 | 378 | 378: whole dataset | 0: — | 0 | 378 | 0 | head refit: 6.8 px at 256 (2.7 %, n 7); all cameras 11.0 px at 256 (4.3 %, n 10); n 7, median 6.8 px, p90 13.9; 2026-11-16; sample: 7 episodes; bar at 256 px is 2.3 % = 5.9 px; wrists 29-38 px low; head off in clothes washing (14.7 h) |
| open-x-embodiment/fractal20220817 | close | 351 | 351 | 351: whole dataset | 0: — | 351 | 0 | 0 | held-out clicks 10.5 / 12.9 px at 320×256 (3.3-4.0 %; `everyday-robots__mobile-manipulator.md`); n 20, median 11.7 px; 2026-11-16; sample: 2 sets, n 11 / 9; bar at 320 px: 7.4 px |
| realsource-world/realsource-world | passing | 341 | 341 | 341: whole dataset | 0: — | 341 | 0 | 0 | `verify/clicks/realsource-world__realsource-world*.json` (old + fresh); n 27, median 14 px, p90 51; 2026-11-17; sample: 16 random episodes over the dataset; 1,819 per-episode records replaced by their station's; right base per station |
| sharpadex/* | passing | 300 | 300 | 300: whole dataset | 14: 26 roots (robots POC22002, POC22021, other calibrations of POC22027/48) not clicked | 286 | 0 | 0 | held-out clicks on 5 new robots (5.2 px, n 12) and 4 earlier ones (6.2, n 10); 480² images; n 22, median 5.7 px; 2026-11-17; sample: random roots of 9 of 11 robots; family priors, one vendor calibration per season |
| agibot-world/g2-cohort-02 | passing | 198 | 198 | 198: whole dataset | 0: — | 0 | 198 | 0 | held-out clicks after the gripper fix (`docs/verification.md`, gripper lengths); n 10, median 8.3 px; 2026-11-16; sample: 5 random episodes (**thin or not representative**); wrist views of the other arm 44.5 px (n 2); report's 20.0 px is the pre-fix value |
| open-x-embodiment/language-table | passing | 196 | 196 | 196: whole dataset | 0: — | 196 | 0 | 0 | held-out pusher-tip clicks (`ik/language-table/clicks-all.json`); n 12, median 9.3 px, p90 15.2; 2026-11-17; sample: 12 episodes over the 4 placements; 2,188 unlabelled episodes (0.5 %) on the upstream sim camera |
| robomind2/dual-franka-real-all-tasks | passing | 178 | 0 (178) | 0: whole dataset | 0: — | 0 | 0 | 0 | held-out fingertip clicks per camera (`franka__panda.md`): front 14.9, top 7.1, wrists 5.1 / 12.5, camera_left setups A/B 8.3 / 4.8; median 14.9 px; 2026-11-16; sample: per camera; camera_left outside setups A/B and camera_right NaN |
| robobrain-x0/r1lite | passing | 175 | 175 | 175: whole dataset | 0: — | 175 | 0 | 0 | held-out clicks, 2.8 % of 1280 (~14 px at 512; `robobrain-x0.md`); n 23, median 14.3 px; 2026-11-17; sample: 11 roots; galaxea-open-world cameras ported |
| actionnet/actionnet | close | 156 | 156 | 156: whole dataset | 0: — | 156 | 0 | 0 | `verify/clicks/actionnet__actionnet.json`; n 10, median 18.7 px, p90 38.9; 2026-11-16; sample: 10 random episodes |
| robocoin/lane01-leju-kuavo | close | 143 | 47 | 34: standing episodes with offsets | 0: — | 34 | 0 | 14 | fresh held-out after per-episode offsets; n 11, median 19.4 px; 2026-11-17; walking 96 h: base not calibrated |
| lingyu/* | close | 139 | 139 | 139: whole dataset | 0: — | 139 | 0 | 0 | head 15.4 px (n 25), wrists 22.9 (n 19), overall 16.5 (`lingyu__ta2.md`); n 44, median 16.5 px; 2026-11-17; sample: 10 of 22 roots |
| full-folding/full_folding | close | 131 | 131 | 131: whole dataset | 0: — | 0 | 131 | 0 | wrist pad ends 28.6 px at 1280 (2.2 %; `enactic__openarm.md`); median 11.4 px; 2026-11-17; sample: wrists only (**thin or not representative**); base camera re-placed per session, not calibrated: no episode has every camera |
| robocoin/lane100-leju-kuavo-4 | passing | 129 | 103 | 82: standing episodes with per-episode offsets written (11,963 episodes) | 21: standing episodes whose offset halves disagree (> 2°): no offsets, dataset priors | 61 | 0 | 21 | fresh held-out clicks after the per-episode offsets ('Kuavo per-episode arm offsets rolled out', `docs/verification.md`); n 10, median 13 px; 2026-11-17; sample: random standing episodes with their own offsets; walking 26.7 h: base not calibrated (episodes fail) |
| robocoin/lane02-agilex-cobot-magic | close | 114 | 104 (9.7) | 104: whole dataset | 0: — | 0 | 104 | 0 | held-out clicks on its 8 passing setups (report); n 25, median 19.9 px; 2026-11-17; sample: 8 setups (**thin or not representative**); 28.0 px over 28 setups |
| dreamdojo-gr1/whole-body | passing | 88 | 88 | 88: whole dataset | 0: — | 88 | 0 | 0 | `verify/clicks/dreamdojo-gr1__whole-body.json`; n 10, median 15 px, p90 32.1; 2026-11-16; sample: 10 random episodes; at the bar exactly |
| robocoin/lane103-aloha | passing | 62 | 62 | 62: whole dataset | 0: — | 0 | 62 | 0 | held-out clicks after the Piper joint zeros (`agilex__cobot_magic.md`); n 7, median 15 px; 2026-11-17; sample: 7 episodes (**thin or not representative**); at the bar; was 12.5 px |
| kai0/task_c--base | close | 61 | 0.3 (61) | 0.3: whole dataset | 0: — | 0.3 | 0 | 0 | 17.3 px (A/B, n 10), 17.4 (C, n 9; `kai0.md`); n 19, median 17.3 px; 2026-11-17; sample: fresh episodes; top_head per video file: 36 of ~2,600 setups fitted |
| robomind/agilex-real | passing | 59 | 59 | 59: whole dataset | 0: — | 59 | 0 | 0 | `verify/clicks/robomind__agilex-real.json` (scene view re-scored); n 10, median 12.8 px; 2026-11-16; sample: 10 random episodes; wrist clicks not re-scored |
| trex/trex | passing | 51 | 51 | 51: whole dataset | 0: — | 51 | 0 | 0 | `verify/clicks/trex__trex.json` (head view, 1.6 %); n 10, median 8.2 px, p90 11.9; 2026-11-17; sample: 10 random episodes; wrists not validated (targets show only the own hand) |
| rw-rl/r1lite-spray-bottle-head-install | passing | 44 | 44 | 44: whole dataset | 0: — | 0 | 44 | 0 | pooled over the five rw-rl r1lite datasets (`docs/verification.md`); n 10, median 14.1 px, p90 50.2; 2026-11-16; sample: pooled: 1-3 clicks per dataset (**thin or not representative**); per dataset n 1-3: the pass is a pooled extrapolation |
| kai0/task_b--base | close | 42 | 0.2 (42) | 0.2: whole dataset | 0: — | 0.2 | 0 | 0 | 17.3 px (A/B, n 10), 17.4 (C, n 9; `kai0.md`); n 19, median 17.3 px; 2026-11-17; sample: fresh episodes; top_head per video file: 36 of ~2,600 setups fitted |
| robomind/ur5e-real | passing | 36 | 30 | 1.9: moving episodes in the 125 held sessions (1,473 episodes); 89 % of episodes have a frozen arm state | 0: — | 1.9 | 0 | 28 | `verify/clicks/robomind__ur5e-real*.json` (verify + fresh moving episodes); n 12, median 14.4 px, p90 28.5; 2026-11-17; sample: moving episodes of held sessions; report counts 36 h; only 2,733 episodes (3.4 h) move |
| rw-rl/r1lite-shelf-restock-from-cart | passing | 33 | 33 | 33: whole dataset | 0: — | 0 | 33 | 0 | pooled over the five rw-rl r1lite datasets (`docs/verification.md`); n 10, median 14.1 px, p90 50.2; 2026-11-16; sample: pooled: 1-3 clicks per dataset (**thin or not representative**); per dataset n 1-3: the pass is a pooled extrapolation |
| rw-rl/r1lite-tissue-box-replace | passing | 33 | 33 | 33: whole dataset | 0: — | 0 | 33 | 0 | pooled over the five rw-rl r1lite datasets (`docs/verification.md`); n 10, median 14.1 px, p90 50.2; 2026-11-16; sample: pooled: 1-3 clicks per dataset (**thin or not representative**); per dataset n 1-3: the pass is a pooled extrapolation |
| kai0/task_a--advantage | close | 31 | 0 (31) | 0: whole dataset | 0: — | 0 | 0 | 0 | as task_a--base (same episodes); median 17.3 px; 2026-11-17 |
| kai0/task_a--base | close | 31 | 0.4 (31) | 0.4: whole dataset | 0: — | 0.4 | 0 | 0 | 17.3 px (A/B, n 10), 17.4 (C, n 9; `kai0.md`); n 19, median 17.3 px; 2026-11-17; sample: fresh episodes; top_head per video file: 36 of ~2,600 setups fitted |
| rw-rl/r1lite-scan-item-to-bag | passing | 30 | 30 | 30: whole dataset | 0: — | 0 | 30 | 0 | pooled over the five rw-rl r1lite datasets (`docs/verification.md`); n 10, median 14.1 px, p90 50.2; 2026-11-16; sample: pooled: 1-3 clicks per dataset (**thin or not representative**); per dataset n 1-3: the pass is a pooled extrapolation |
| xvla-soft-fold/xvla-soft-fold | passing | 26 | 26 | 26: whole dataset | 0: — | 26 | 0 | 0 | `verify/clicks/xvla-soft-fold__xvla-soft-fold*.json`; n 17, median 11.7 px, p90 29.5; 2026-11-17; sample: 14 random episodes |
| rw-rl/r1lite-plug-charger-to-power-strip | passing | 25 | 25 | 25: whole dataset | 0: — | 0 | 25 | 0 | pooled over the five rw-rl r1lite datasets (`docs/verification.md`); n 10, median 14.1 px, p90 50.2; 2026-11-16; sample: pooled: 1-3 clicks per dataset (**thin or not representative**); per dataset n 1-3: the pass is a pooled extrapolation |
| kai0/task_a--dagger | close | 22 | 0.2 (22) | 0.2: whole dataset | 0: — | 0.2 | 0 | 0 | fresh clicks 21.6 px at 640 = 17.3 at 512 (`kai0.md`); n 10, median 17.3 px; 2026-11-17; 5 of 433 setups |
| kai0/task_b--dagger | passing | 13 | 13 | 13: whole dataset | 0: — | 13 | 0 | 0 | 16 clicks (16.1 px at 640 = 12.9 at 512; `kai0.md`); n 16, median 12.9 px; 2026-11-17; sample: episodes of 6 files of the root; one top camera for the root |
| kai0/task_c--dagger | passing | 12 | 12 | 12: whole dataset | 0: — | 0 | 12 | 0 | as task_b--dagger (one top camera per root; `kai0.md`); n 16, median 12.9 px; 2026-11-17; sample: task_b--dagger's clicks (**thin or not representative**); no clicks of its own in the record |
| petaldex/petaldex | close | 11 | 11 | 11: whole dataset | 0: — | 0 | 11 | 0 | `verify/clicks/petaldex__petaldex.json` (left hand, head view; 2.4 % of 224); n 5, median 5.5 px, p90 10.1; 2026-11-17; sample: 5 clicks (**thin or not representative**); right hand not clickable |
| agibot-world/g2-cohort-03 | passing | 5.7 | 5.7 | 5.7: whole dataset | 0: — | 0 | 5.7 | 0 | held-out clicks after the gripper fix (`docs/verification.md`); n 5, median 7.4 px; 2026-11-16; sample: 3 episodes (**thin or not representative**) |
| syngrasp-1b/syngrasp-1b | passing | 11,292 | 11,292 | 11,292: whole dataset | 0: — | 11,292 | 0 | 0 | simulation ground truth (EE 0.001 mm; recorded cameras); 2026-11-17 |
| molmobot/franka-15.15 | passing | 4,406 | 4,406 | 4,406: whole dataset | 0: — | 4,406 | 0 | 0 | simulation ground truth (cameras 0.00-0.02 cm); 2026-11-17 |
| axis/sim-panda-cohort-01 | passing | 3,155 | 3,155 | 3,155: whole dataset | 0: — | 3,155 | 0 | 0 | simulation ground truth (recorded cameras); 2026-11-17 |
| robocasa365/datasets--mg | passing | 1,615 | 1,615 | 1,615: whole dataset | 0: — | 1,615 | 0 | 0 | simulation ground truth (recorded cameras; mg arm joints by IK, elbow 3.5 mm); 2026-11-17 |
| interndata-a1-sim/arx-lift-2 | passing | 1,516 | 1,516 | 1,516: whole dataset | 0: — | 1,516 | 0 | 0 | simulation ground truth (head 0.001 cm, wrists 0.01-0.16 cm); 2026-11-17 |
| interndata-a1-sim/agilex-split-aloha | passing | 1,508 | 1,508 | 1,508: whole dataset | 0: — | 1,508 | 0 | 0 | simulation ground truth (head 0.002 cm, wrists 0.3-0.6 cm); 2026-11-17 |
| fetchman/fetchman-data | passing | 1,445 | 1,445 | 1,445: whole dataset | 0: — | 1,445 | 0 | 0 | simulation ground truth (head 0.1 px vs recorded target; wrist jaw clicks 4.8 px); 2026-11-17 |
| groot-x-embodiment-sim/gr1-arms-and-waist-fourier-hands | passing | 841 | 841 | 841: whole dataset | 0: — | 841 | 0 | 0 | simulation ground truth (recorded cameras); 2026-11-17 |
| interndata-m1/franka-robotiq | passing | 811 | 811 | 811: whole dataset | 0: — | 811 | 0 | 0 | simulation ground truth (cameras 0.1 mm vs upstream placement); 2026-11-17 |
| nvidia-kitchen-demos/panda-omron-mobile | passing | 612 | 612 | 612: whole dataset | 0: — | 612 | 0 | 0 | simulation ground truth (recorded cameras, upstream joints); 2026-11-17 |
| interndata-a1-sim/franka-5c46641bda | passing | 527 | 527 | 527: whole dataset | 0: — | 527 | 0 | 0 | simulation ground truth (head 0.00 cm, hand 0.34 cm); 2026-11-17 |
| molmobot/rby1-door-opening | passing | 426 | 426 | 426: whole dataset | 0: — | 426 | 0 | 0 | simulation ground truth (cameras ≤ 0.04 cm); 2026-11-17 |
| robocasa365/datasets--composite | passing | 383 | 383 | 383: whole dataset | 0: — | 383 | 0 | 0 | simulation ground truth (recorded cameras; mg arm joints by IK, elbow 3.5 mm); 2026-11-17 |
| groot-x-embodiment-sim/panda-omron-base | passing | 273 | 273 | 273: whole dataset | 0: — | 273 | 0 | 0 | simulation ground truth (upstream cam_configs per episode); 2026-11-17 |
| groot-x-embodiment-sim/r1-pro--88b805276a6ee956 | passing | 254 | 254 | 254: whole dataset | 0: — | 254 | 0 | 0 | simulation ground truth (sampled episodes, `docs/verification.md`); 2026-11-17 |
| molmobot/rby1-open | passing | 189 | 189 | 189: whole dataset | 0: — | 189 | 0 | 0 | simulation ground truth (cameras ≤ 0.04 cm); 2026-11-17 |
| interndata-a1-sim/genie-1 | passing | 174 | 174 | 174: whole dataset | 0: — | 174 | 0 | 0 | simulation ground truth (head 0.25 cm, wrists 0.2-1.1 cm); 2026-11-17 |
| molmobot/rby1-pick-10 | passing | 143 | 143 | 143: whole dataset | 0: — | 143 | 0 | 0 | simulation ground truth (cameras ≤ 0.04 cm); 2026-11-17 |
| interndata-a1-sim/franka-b090d20bcf | passing | 142 | 142 | 142: whole dataset | 0: — | 142 | 0 | 0 | simulation ground truth (head 0.00 cm, hand 0.43 cm); 2026-11-17 |
| groot-x-embodiment-sim/r1-pro--3a20c4f8d6b2e140 | passing | 141 | 141 | 141: whole dataset | 0: — | 0 | 141 | 0 | shared setup with the 3 checked roots (rig 0.43 px on r1-pro--85fd); not checked itself; 2026-11-17 (**thin or not representative**) |
| groot-x-embodiment-sim/r1-pro--0840d309ff8e7a2f | passing | 110 | 110 | 110: whole dataset | 0: — | 0 | 110 | 0 | shared setup with the 3 checked roots (rig 0.43 px on r1-pro--85fd); not checked itself; 2026-11-17 (**thin or not representative**) |
| axis/sim-sawyer-cohort-02 | passing | 108 | 108 | 108: whole dataset | 0: — | 108 | 0 | 0 | simulation ground truth (recorded per-episode cameras); 2026-11-17 |
| groot-x-embodiment-sim/r1-pro--44da7833cafa08d9 | passing | 90 | 90 | 90: whole dataset | 0: — | 0 | 90 | 0 | shared setup with the 3 checked roots (rig 0.43 px on r1-pro--85fd); not checked itself; 2026-11-17 (**thin or not representative**) |
| groot-x-embodiment-sim/r1-pro--27a56b20e8901882 | passing | 75 | 75 | 75: whole dataset | 0: — | 0 | 75 | 0 | shared setup with the 3 checked roots (rig 0.43 px on r1-pro--85fd); not checked itself; 2026-11-17 (**thin or not representative**) |
| interndata-m1/franka-panda | passing | 64 | 64 | 64: whole dataset | 0: — | 64 | 0 | 0 | simulation ground truth (cameras by DLT from upstream annotations); 2026-11-17 |
| open-x-embodiment/maniskill-sim | passing | 63 | 63 | 63: whole dataset | 0: — | 63 | 0 | 0 | simulation ground truth (0.00 cm on 10 episodes); 2026-11-17 |
| groot-x-embodiment-sim/r1-pro--ad209c38c1c94dc0 | passing | 60 | 60 | 60: whole dataset | 0: — | 0 | 60 | 0 | shared setup with the 3 checked roots (rig 0.43 px on r1-pro--85fd); not checked itself; 2026-11-17 (**thin or not representative**) |
| robotwin-unified/robotwin_unified | passing | 56 | 56 | 56: whole dataset | 0: — | 56 | 0 | 0 | simulation ground truth (simulator config vs recorded cameras, 11 episodes); 2026-11-17 |
| handson/handson-physx-wuji1 | passing | 56 | 56 | 56: whole dataset | 0: — | 56 | 0 | 0 | simulation ground truth (recorded cameras 0.000 mm; fingertip clicks 2.3 px n 8); 2026-11-17 |
| molmobot/rby1-pick-15.15 | passing | 55 | 55 | 55: whole dataset | 0: — | 55 | 0 | 0 | simulation ground truth (cameras ≤ 0.04 cm); 2026-11-17 |
| groot-x-embodiment-sim/r1-pro--2bfae587997bc55d | passing | 50 | 50 | 50: whole dataset | 0: — | 0 | 50 | 0 | shared setup with the 3 checked roots (rig 0.43 px on r1-pro--85fd); not checked itself; 2026-11-17 (**thin or not representative**) |
| groot-x-embodiment-sim/r1-pro--98d25f0c2f943dd3 | passing | 48 | 48 | 48: whole dataset | 0: — | 0 | 48 | 0 | shared setup with the 3 checked roots (rig 0.43 px on r1-pro--85fd); not checked itself; 2026-11-17 (**thin or not representative**) |
| groot-x-embodiment-sim/r1-pro--43c40c232369bf8f | passing | 46 | 46 | 46: whole dataset | 0: — | 0 | 46 | 0 | shared setup with the 3 checked roots (rig 0.43 px on r1-pro--85fd); not checked itself; 2026-11-17 (**thin or not representative**) |
| groot-x-embodiment-sim/r1-pro--827ad90f08b8bddb | passing | 42 | 42 | 42: whole dataset | 0: — | 0 | 42 | 0 | shared setup with the 3 checked roots (rig 0.43 px on r1-pro--85fd); not checked itself; 2026-11-17 (**thin or not representative**) |
| groot-x-embodiment-sim/r1-pro--765e6806b8efc6bf | passing | 37 | 37 | 37: whole dataset | 0: — | 0 | 37 | 0 | shared setup with the 3 checked roots (rig 0.43 px on r1-pro--85fd); not checked itself; 2026-11-17 (**thin or not representative**) |
| groot-x-embodiment-sim/r1-pro--b7b120a290d216f6 | passing | 36 | 36 | 36: whole dataset | 0: — | 0 | 36 | 0 | shared setup with the 3 checked roots (rig 0.43 px on r1-pro--85fd); not checked itself; 2026-11-17 (**thin or not representative**) |
| groot-x-embodiment-sim/r1-pro--d2c0af162c8fd19e | passing | 26 | 26 | 26: whole dataset | 0: — | 0 | 26 | 0 | shared setup with the 3 checked roots (rig 0.43 px on r1-pro--85fd); not checked itself; 2026-11-17 (**thin or not representative**) |
| groot-x-embodiment-sim/r1-pro--975e46f226578525 | passing | 22 | 22 | 22: whole dataset | 0: — | 0 | 22 | 0 | shared setup with the 3 checked roots (rig 0.43 px on r1-pro--85fd); not checked itself; 2026-11-17 (**thin or not representative**) |
| groot-x-embodiment-sim/r1-pro--230e7b71e310bc33 | passing | 22 | 22 | 22: whole dataset | 0: — | 0 | 22 | 0 | shared setup with the 3 checked roots (rig 0.43 px on r1-pro--85fd); not checked itself; 2026-11-17 (**thin or not representative**) |
| robocasa365/datasets--atomic | passing | 21 | 21 | 21: whole dataset | 0: — | 21 | 0 | 0 | simulation ground truth (recorded cameras; mg arm joints by IK, elbow 3.5 mm); 2026-11-17 |
| groot-x-embodiment-sim/r1-pro--0613531d77bd3321 | passing | 20 | 20 | 20: whole dataset | 0: — | 20 | 0 | 0 | simulation ground truth (sampled episodes, `docs/verification.md`); 2026-11-17 |
| groot-x-embodiment-sim/panda-dex-rh | passing | 14 | 14 | 14: whole dataset | 0: — | 14 | 0 | 0 | simulation ground truth (recorded cameras (hands typed parallel)); 2026-11-17 |
| groot-x-embodiment-sim/r1-pro--39bd0a191b52dd3c | passing | 14 | 14 | 14: whole dataset | 0: — | 0 | 14 | 0 | shared setup with the 3 checked roots (rig 0.43 px on r1-pro--85fd); not checked itself; 2026-11-17 (**thin or not representative**) |
| groot-x-embodiment-sim/panda | passing | 12 | 12 | 12: whole dataset | 0: — | 12 | 0 | 0 | simulation ground truth (recorded cameras); 2026-11-17 |
| groot-x-embodiment-sim/r1-pro--85fd50606b65dbe3 | passing | 10 | 10 | 10: whole dataset | 0: — | 10 | 0 | 0 | simulation ground truth (sampled episodes, `docs/verification.md`); 2026-11-17 |
| molmobot/franka-pick-and-place-fps5 | passing | 9.2 | 9.2 | 9.2: whole dataset | 0: — | 9.2 | 0 | 0 | simulation ground truth (cameras 0.00 cm); 2026-11-17 |
| dexmimicgen/transport | passing | 5.8 | 5.8 | 5.8: whole dataset | 0: — | 5.8 | 0 | 0 | simulation ground truth (recorded cameras); 2026-11-17 |

### Where records and data disagree

- **DROID and RoboInter-DROID (1,023 h, both counted passing in the report).** The 7.0 px rests on the exterior repair. Its full run finished in scratch (`onboarding/franka-real/droid-ext/full/droid.episodes.applied.parquet`, 16:03), but main's `droid.episodes.parquet` still holds the unrepaired records (54 NaN rows), on which DROID measured 13.4 px at 320 px (4.2 %, failing). On main: 0 h verified; once the repair table is committed: 432 h with both exteriors (84.4 % of episodes), 497 h with at least one, and RoboInter-DROID the same through the episode map. RoboInter-DROID was never clicked itself.
- **RoboMIND ur5e-real (36 h counted).** 89 % of its episodes have a frozen arm state: only 2,733 episodes (3.4 h) move, and 1,473 of them (~1.9 h) are in the 125 held sessions the clicks come from. The priors still cover 29.5 h, frozen episodes included: those draw an arm that does not move.
- **AgiBot G1 cohort-04 (2,620 h counted).** 13.2 px needs `r4r correct` (a per-episode rotation), which has not been run over the dataset; the priors alone give 15.2 px (close). The sync check flags ~24 % of frames (100-episode sample), and the clicks were drawn from in-sync episodes only.
- **PrimeBot (531 h counted).** Head camera only: the wrists are NaN in every episode, so no episode has every camera. The 28 head clicks come from 5 episodes.
- **Kuavo lane100 (129 h counted).** Walking episodes (26.7 h) fail (base not calibrated); standing episodes without their own offsets (gate failed, 20.9 h) are outside the clicked population. The validated part is 82 h.
- **OpenNeoData ur5e (692 h) and flexiv-rizon4 (412 h).** Passing on 3.7 h and 2.2 h: one or two setups. The third view of every other setup is NaN (a lone camera re-placed per station).
- **OpenNeoData arx5.** 124 h written and clicked; the inventory finds 140 h covered (108 h fast, 31 h light). The other 521 h have the third view NaN.
- **FineART.** 1,586 h covered, 1,287 h at the bar: the difference (299 h) is held placements not counted at the bar, st5282 (10-18 px) among them.
- **Kai0 `*--base` roots (156 h, close).** Only ~1 h is covered: top_head is a start without ranges outside the 36 fitted setups, so it is NaN in nearly every episode.
- **RoboMIND 2.0 dual-franka-real (178 h, passing per camera).** No episode has every camera: camera_right is NaN everywhere, camera_left outside setups A/B.
- **rw-rl r1lite (5 datasets, 165 h).** Passing on a pooled set of 10 clicks, 1-3 per dataset.
- **AgiBot g2-cohort-02.** The report lists 20.0 px (failing); that is the value before the gripper fix. The record has 8.3 px, n 10 on 5 episodes.
- **GR00T R1 Pro sims.** Ground truth was checked on 3 of the 18 roots; the other 15 (818 h) share the setup and are counted as thin.
- **ABC 640.** 75 h of episodes have no station and are NaN.

## All robot datasets of 1 h or more, by hours

| dataset | embodiment | sim | h | episodes | cameras | status | evidence or reason | covered h |
|---|---|---|---|---|---|---|---|---|
| syngrasp-1b/syngrasp-1b | franka__panda | sim | 11,292 | 4,920,219 | front side | passing | simulation ground truth (EE 0.001 mm; recorded cameras); 2026-11-17 | 11,292 |
| airoa-moma-5k/airoa-moma-5k | toyota__hsr | real | 5,025 | 1,184,240 | hand head | close | `verify/clicks/airoa-moma-5k__airoa-moma-5k*.json`, both sets; n 35, median 15.6 px, p90 32; 2026-11-17 | 5,025 |
| molmobot/franka-15.15 | franka__panda | sim | 4,406 | 1,473,065 | 5 cameras | passing | simulation ground truth (cameras 0.00-0.02 cm); 2026-11-17 | 4,406 |
| axis/sim-panda-cohort-01 | franka__panda | sim | 3,155 | 462,121 | third_person wrist | passing | simulation ground truth (recorded cameras); 2026-11-17 | 3,155 |
| agibot-world/g1-cohort-04 | agibot__g1 | real | 2,620 | 171,013 | 8 cameras | close | visible-tip re-check: 15.2 px without `r4r correct`, 13.2 with it (n 49, 25 in-sync episodes); hands 20.3 px (n 33); n 49, median 15.2 px; 2026-11-17 | 2,620 |
| abc-130k/abc-640x480 | i2rt__yam | real | 1,752 | 74,346 | left_wrist right_wrist top | passing | fresh all-camera clicks (81d1ba1, `i2rt__yam.md`); n 15, median 12.3 px; 2026-11-17 | 1,677 |
| fineart/fineart | trossen__ai_stationary | real | 1,718 | 40,543 | cam_high cam_low cam_left_wrist cam_right_wrist | passing | fresh clicks over all 7 stations (fineart.stations-2026-11-17), cam_high; n 19, median 5.9 px; 2026-11-17 | 1,586 |
| robocasa365/datasets--mg | franka__panda | sim | 1,615 | 536,030 | 3 cameras | passing | simulation ground truth (recorded cameras; mg arm joints by IK, elbow 3.5 mm); 2026-11-17 | 1,615 |
| interndata-a1-sim/arx-lift-2 | arx__x5 | sim | 1,516 | 236,191 | hand_left hand_right head | passing | simulation ground truth (head 0.001 cm, wrists 0.01-0.16 cm); 2026-11-17 | 1,516 |
| interndata-a1-sim/agilex-split-aloha | agilex__aloha_agilex | sim | 1,508 | 202,745 | hand_left hand_right head | passing | simulation ground truth (head 0.002 cm, wrists 0.3-0.6 cm); 2026-11-17 | 1,508 |
| fetchman/fetchman-data | unitree__g1 | sim | 1,445 | 352,696 | head_image wrist_image | passing | simulation ground truth (head 0.1 px vs recorded target; wrist jaw clicks 4.8 px); 2026-11-17 | 1,445 |
| groot-x-embodiment-sim/gr1-arms-and-waist-fourier-hands | fourier__gr1 | sim | 841 | 241,449 | ego_view | passing | simulation ground truth (recorded cameras); 2026-11-17 | 841 |
| interndata-m1/franka-robotiq | franka__panda | sim | 811 | 229,167 | base_view base_view_2 ego_view | passing | simulation ground truth (cameras 0.1 mm vs upstream placement); 2026-11-17 | 811 |
| abc-130k/abc-848x480 | i2rt__yam | real | 723 | 21,418 | left_wrist right_wrist top | passing | fresh all-camera clicks (81d1ba1, `i2rt__yam.md`); n 25, median 10.7 px; 2026-11-17 | 719 |
| molmoact2-yam/bimanual-yam | i2rt__yam | real | 704 | 32,246 | left right top | close | fresh all-camera clicks (81d1ba1); n 21, median 15.7 px; 2026-11-17 | 704 |
| openneodata/ur5e | ur__ur5e | real | 692 | 32,987 | left_wrist_view third_view | passing | fresh clicks on setup auto-16216 (47dcb36); stack-cups-reversely-A 10.3 px (n 10); n 8, median 11.2 px; 2026-11-17 | 3.7 |
| open-x-embodiment/robonet | None | real | 690 | 82,775 | image image1 image2 | blocked | mixed robots with no per-episode robot id, a 4-DoF end-effector record, 1 fps static cameras re-placed per epi | 0 |
| openneodata/arx5 | arx__x5 | real | 660 | 31,993 | left_wrist_view right_wrist_view third_view | passing | fresh facing-frame clicks on the 41 written third-view setups (7aa93d9); n 14, median 7.9 px; 2026-11-17 | 140 |
| nvidia-kitchen-demos/panda-omron-mobile | franka__panda | sim | 612 | 57,350 | 3 cameras | passing | simulation ground truth (recorded cameras, upstream joints); 2026-11-17 | 612 |
| primebot-challenge/official_data--robot_data--* (4 roots in the subset) | agibot__x2w | real | 532 | 32,518 | 3 cameras | passing | `verify/clicks/primebot-challenge__robot_data.head.2026-11-17.json` (head only); n 28, median 7.5 px, p90 24.6; 2026-11-17 | 0 |
| interndata-a1-sim/franka-5c46641bda | franka__panda | sim | 527 | 73,086 | hand head | passing | simulation ground truth (head 0.00 cm, hand 0.34 cm); 2026-11-17 | 527 |
| agibot-world/g2-cohort-01 | agibot__g2 | real | 516 | 29,145 | 6 cameras | passing | visible-tip re-check, in-sync episodes (`docs/verification.md`, 'Re-check on visible fingertips'); n 41, median 10.4 px; 2026-11-17 | 516 |
| droid/droid | franka__panda | real | 512 | 95,658 | exterior_1_left exterior_2_left wrist_left | passing | `verify/clicks/droid__droid_heldout2.json` + repaired exteriors (`docs/verification.md`, 'DROID per-episode exteriors'); 320 px wide: 7.0 px = 2.2 %; n 16, median 7 px; 2026-11-17 | 511 |
| robointer-droid/robointer-droid | franka__panda | real | 512 | 95,378 | exterior_1_left exterior_2_left wrist_left | passing | as DROID (same episodes; scored on DROID); n 16, median 7 px; 2026-11-17 | 511 |
| galaxea-open-world/r1-lite | galaxea__r1_lite | real | 484 | 20,551 | head_rgb head_right_rgb left_wrist_rgb right_wrist_rgb | passing | `verify/clicks/galaxea-open-world__r1-lite*.json` (old + fresh + fresh2); n 34, median 13.7 px, p90 34; 2026-11-17 | 484 |
| molmobot/rby1-door-opening | rainbow__rby1 | sim | 426 | 78,159 | head_camera wrist_camera_l wrist_camera_r | passing | simulation ground truth (cameras ≤ 0.04 cm); 2026-11-17 | 426 |
| openneodata/flexiv-rizon4 | flexiv__rizon4 | real | 412 | 20,851 | left_wrist_view third_view | passing | `verify/clicks/openneodata__flexiv-rizon4.json` after the gripper fix; n 10, median 11.6 px, p90 13.5; 2026-11-16 | 2.2 |
| robomind2/agilex-5b28c0d50bec | agilex__cobot_magic | real | 392 | 21,678 | camera_front camera_left camera_right | close | held-out clicks on its 5 passing setups (report); n 11, median 15.2 px; 2026-11-17 | 341 |
| robocasa365/datasets--composite | franka__panda | sim | 383 | 24,687 | 3 cameras | passing | simulation ground truth (recorded cameras; mg arm joints by IK, elbow 3.5 mm); 2026-11-17 | 383 |
| hiw-500/hiw-500 | unitree__g1 | real | 378 | 24,094 | head left_wrist right_wrist | close | head refit: 6.8 px at 256 (2.7 %, n 7); all cameras 11.0 px at 256 (4.3 %, n 10); n 7, median 6.8 px, p90 13.9; 2026-11-16 | 378 |
| open-x-embodiment/fractal20220817 | everyday-robots__mobile-manipulator | real | 351 | 87,212 | image | close | held-out clicks 10.5 / 12.9 px at 320×256 (3.3-4.0 %; `everyday-robots__mobile-manipulator.md`); n 20, median 11.7 px; 2026-11-16 | 351 |
| realsource-world/realsource-world | realman__rmc-aida-l | real | 341 | 26,211 | head_camera left_hand_camera right_hand_camera | passing | `verify/clicks/realsource-world__realsource-world*.json` (old + fresh); n 27, median 14 px, p90 51; 2026-11-17 | 341 |
| sharpadex/* (14 roots in the subset) | sharpa__sharpadex | real | 300 | 925 | 6 cameras | passing | held-out clicks on 5 new robots (5.2 px, n 12) and 4 earlier ones (6.2, n 10); 480² images; n 22, median 5.7 px; 2026-11-17 | 300 |
| groot-x-embodiment-sim/panda-omron-base | franka__panda | sim | 273 | 70,469 | left_view right_view wrist_view | passing | simulation ground truth (upstream cam_configs per episode); 2026-11-17 | 273 |
| groot-x-embodiment-sim/r1-pro--88b805276a6ee956 | galaxea__r1_pro | sim | 254 | 2,807 | head left_wrist right_wrist | passing | simulation ground truth (sampled episodes, `docs/verification.md`); 2026-11-17 | 254 |
| robobrain-x0/agx (34 roots in the subset) | agilex__cobot_magic | real | 254 | 34 | front left_wrist right_wrist | failing | AGXCompany(2) 5.4 % of width (~28 px at 512), n 14; n 14, median 27.6 px; 2026-11-17 | 254 |
| open-x-embodiment/kuka | None | real | 238 | 580,392 | image | unvalidated | partial: joints unblocked (IK side table, description built); cameras not calibrated | 0 |
| agibot-world/g2-cohort-02 | agibot__g2 | real | 198 | 12,759 | 6 cameras | passing | held-out clicks after the gripper fix (`docs/verification.md`, gripper lengths); n 10, median 8.3 px; 2026-11-16 | 198 |
| open-x-embodiment/language-table | ufactory__xarm6 | real | 196 | 442,226 | rgb | passing | held-out pusher-tip clicks (`ik/language-table/clicks-all.json`); n 12, median 9.3 px, p90 15.2; 2026-11-17 | 196 |
| molmobot/rby1-open | rainbow__rby1 | sim | 189 | 46,318 | head_camera wrist_camera_l wrist_camera_r | passing | simulation ground truth (cameras ≤ 0.04 cm); 2026-11-17 | 189 |
| robomind2/dual-franka-real-all-tasks | franka__panda | real | 178 | 78,516 | 6 cameras | passing | held-out fingertip clicks per camera (`franka__panda.md`): front 14.9, top 7.1, wrists 5.1 / 12.5, camera_left setups A/B 8.3 / 4.8; median 14.9 px; 2026-11-16 | 0 |
| robobrain-x0/r1lite (17 roots in the subset) | galaxea__r1_lite | real | 175 | 17 | front left_wrist right_wrist | passing | held-out clicks, 2.8 % of 1280 (~14 px at 512; `robobrain-x0.md`); n 23, median 14.3 px; 2026-11-17 | 175 |
| interndata-a1-sim/genie-1 | agibot__g1 | sim | 174 | 50,638 | hand_left hand_right head | passing | simulation ground truth (head 0.25 cm, wrists 0.2-1.1 cm); 2026-11-17 | 174 |
| habit/habit | franka__fr3 | real | 164 | 10,562 | 5 cameras | unvalidated | partial (2026-11-16): rest and most far-reach poses aligned (jaw-line clicks 2-13 px median per episode; far r | 164 |
| interndata-m1/agilex-dual-arm | agilex__aloha_agilex | sim | 164 | 34,917 | left_view right_view top_view | blocked | cameras need a solve per episode from one moving arm (randomised top camera, single-arm episodes, no recorded  | 0 |
| openneodata/aloha | trossen__aloha | real | 157 | 12,210 | left_wrist_view right_wrist_view third_view | failing | `verify/clicks/openneodata__aloha.json`; n 7, median 54.9 px, p90 228; 2026-11-16 | 157 |
| actionnet/actionnet | fourier__gr1t1 | real | 156 | 32,008 | top | close | `verify/clicks/actionnet__actionnet.json`; n 10, median 18.7 px, p90 38.9; 2026-11-16 | 156 |
| robocoin/lane00-realman-rmc-aida-l | realman__rmc-aida-l | real | 154 | 18,401 | cam_high_rgb cam_left_wrist_rgb cam_right_wrist_rgb | failing | head pose changes per source repo; head and wrists NaN; 2026-11-16 | 0 |
| open-x-embodiment/bc-z | everyday-robots__mobile-manipulator | real | 152 | 39,350 | image | blocked | record frame of `present/xyz`, `present/axis_angle` not identified yet | 0 |
| robomind2/ark-426fff1bb6b5 | arx__x5 | real | 147 | 14,857 | camera_left camera_right camera_top | failing | held-out other-arm error 25-40 px (leave-one-out); median 30 px; 2026-11-16 | 0 |
| robocoin/lane01-leju-kuavo | leju__kuavo-4 | real | 143 | 17,897 | 3 cameras | close | fresh held-out after per-episode offsets; n 11, median 19.4 px; 2026-11-17 | 47 |
| molmobot/rby1-pick-10 | rainbow__rby1 | sim | 143 | 43,305 | head_camera wrist_camera_l wrist_camera_r | passing | simulation ground truth (cameras ≤ 0.04 cm); 2026-11-17 | 143 |
| interndata-a1-sim/franka-b090d20bcf | franka__panda | sim | 142 | 47,177 | hand head | passing | simulation ground truth (head 0.00 cm, hand 0.43 cm); 2026-11-17 | 142 |
| groot-x-embodiment-sim/r1-pro--3a20c4f8d6b2e140 | galaxea__r1_pro | sim | 141 | 1,626 | head left_wrist right_wrist | passing | shared setup with the 3 checked roots (rig 0.43 px on r1-pro--85fd); not checked itself; 2026-11-17 | 141 |
| lingyu/* (22 roots in the subset) | lingyu__ta2 | real | 139 | 13,263 | left_color right_color head_camera | close | head 15.4 px (n 25), wrists 22.9 (n 19), overall 16.5 (`lingyu__ta2.md`); n 44, median 16.5 px; 2026-11-17 | 139 |
| full-folding/full_folding | enactic__openarm | real | 131 | 5,688 | left_wrist right_wrist base | close | wrist pad ends 28.6 px at 1280 (2.2 %; `enactic__openarm.md`); median 11.4 px; 2026-11-17 | 131 |
| robocoin/lane100-leju-kuavo-4 | leju__kuavo-4 | real | 129 | 16,485 | cam_front_head_rgb cam_left_wrist_rgb cam_right_wrist_rgb | passing | fresh held-out clicks after the per-episode offsets ('Kuavo per-episode arm offsets rolled out', `docs/verification.md`); n 10, median 13 px; 2026-11-17 | 103 |
| robocoin/lane101-ai2-alphabot-2 | ai2robotics__alphabot-2 | real | 128 | 20,671 | 4 cameras | unvalidated | partial: rig on 3 episodes 2.91 px median, 96 % inliers with by-eye mounts (held); head and chest end-effector | 128 |
| robocoin/lane02-agilex-cobot-magic | agilex__cobot_magic | real | 114 | 16,258 | cam_high_rgb cam_left_wrist_rgb cam_right_wrist_rgb | close | held-out clicks on its 8 passing setups (report); n 25, median 19.9 px; 2026-11-17 | 104 |
| groot-x-embodiment-sim/r1-pro--0840d309ff8e7a2f | galaxea__r1_pro | sim | 110 | 1,144 | head left_wrist right_wrist | passing | shared setup with the 3 checked roots (rig 0.43 px on r1-pro--85fd); not checked itself; 2026-11-17 | 110 |
| open-x-embodiment/furniture-bench | franka__panda | real | 110 | 5,100 | image wrist_image | unvalidated | partial: draft priors, not calibrated | 110 |
| axis/sim-sawyer-cohort-02 | rethink__sawyer | sim | 108 | 12,347 | third_person | passing | simulation ground truth (recorded per-episode cameras); 2026-11-17 | 108 |
| robomind2/agilex-mobile-9b0e1fbfc5ad | agilex__cobot_magic_mobile | real | 103 | 4,165 | camera_front camera_left camera_right | unvalidated | partial: base drives within episodes; its recorded pose has a quaternion heading the `pose` odometry kind cann | 103 |
| robobrain-x0/agilex2nd (19 roots in the subset) | agilex__cobot_magic | real | 91 | 19 | front left_wrist right_wrist | failing | Agilex_2nd 6.4 % (~33 px at 512), n 6; n 6, median 32.8 px; 2026-11-17 | 91 |
| groot-x-embodiment-sim/r1-pro--44da7833cafa08d9 | galaxea__r1_pro | sim | 90 | 1,084 | head left_wrist right_wrist | passing | shared setup with the 3 checked roots (rig 0.43 px on r1-pro--85fd); not checked itself; 2026-11-17 | 90 |
| dreamdojo-gr1/whole-body | fourier__gr1 | real | 88 | 22,143 | ego | passing | `verify/clicks/dreamdojo-gr1__whole-body.json`; n 10, median 15 px, p90 32.1; 2026-11-16 | 88 |
| robocoin/lane03-galaxea-r1-lite | galaxea__r1_lite | real | 78 | 5,167 | cam_high_rgb cam_left_wrist_rgb cam_right_wrist_rgb | unvalidated | partial: no torso/chassis state (cameras vs robot right; base frame off by the unknown torso pose; base assume | 78 |
| openneodata/arx5-single | arx__x5 | real | 77 | 5,178 | left_wrist_view third_view | unvalidated | wrists and end effector on every episode (held mount on link6, focal 314.41), third view NaN (56 setups of 10+ | 0 |
| groot-x-embodiment-sim/r1-pro--27a56b20e8901882 | galaxea__r1_pro | sim | 75 | 1,309 | head left_wrist right_wrist | passing | shared setup with the 3 checked roots (rig 0.43 px on r1-pro--85fd); not checked itself; 2026-11-17 | 75 |
| robomind2/dual-franka-d268610d68b8 | franka__panda | real | 70 | 24,269 | camera_front camera_left camera_right camera_top | unvalidated | partial: one setup placed by clicks (rough), not calibrated | 0 |
| interndata-m1/franka-panda | franka__panda | sim | 64 | 17,978 | base_view base_view_2 ego_view | passing | simulation ground truth (cameras by DLT from upstream annotations); 2026-11-17 | 64 |
| open-x-embodiment/maniskill-sim | franka__panda | sim | 63 | 30,213 | image wrist_image | passing | simulation ground truth (0.00 cm on 10 episodes); 2026-11-17 | 63 |
| robocoin/lane103-aloha | trossen__aloha | real | 62 | 4,877 | cam_head_rgb cam_left_wrist_rgb cam_right_wrist_rgb | passing | held-out clicks after the Piper joint zeros (`agilex__cobot_magic.md`); n 7, median 15 px; 2026-11-17 | 62 |
| kai0/task_c--base | agilex__cobot_magic | real | 61 | 6,954 | hand_left hand_right top_head | close | 17.3 px (A/B, n 10), 17.4 (C, n 9; `kai0.md`); n 19, median 17.3 px; 2026-11-17 | 0.3 |
| groot-x-embodiment-sim/r1-pro--ad209c38c1c94dc0 | galaxea__r1_pro | sim | 60 | 621 | head left_wrist right_wrist | passing | shared setup with the 3 checked roots (rig 0.43 px on r1-pro--85fd); not checked itself; 2026-11-17 | 60 |
| robomind/agilex-real | agilex__cobot_magic | real | 59 | 9,899 | camera_front camera_left_wrist camera_right_wrist | passing | `verify/clicks/robomind__agilex-real.json` (scene view re-scored); n 10, median 12.8 px; 2026-11-16 | 59 |
| robomind2/tienkung-humanoid-01fdb4938850 | x-humanoid__tien-kung | real | 59 | 4,946 | camera_top | unvalidated | partial: single static camera, no solver stage can refine it | 59 |
| robocoin/lane102-galbot-g1 | galbot__g1 | real | 58 | 3,551 | 4 cameras | unvalidated | partial: rig 2.52 px median, 95 % inliers on 3 episodes with by-eye mounts; head cameras on the real arms (~30 | 58 |
| g1-childrens-table/g1_wbt_dex1_building-children-table | unitree__g1 | real | 58 | 533 | cam_0 cam_1 cam_2 cam_3 cam_0_ir cam_1_ir cam_2_ir cam_3_ir | unvalidated | priors updated (2026-11-17): head eyes from the hiw-500 refit, flange ee, cameras held; not validated (no held | 58 |
| open-x-embodiment/berkeley-gnm-recon | clearpath__jackal | real | 57 | 11,834 | image | blocked | the robot never appears in its only camera (a fisheye looking ahead); no joints apart from the wheels, which a | 0 |
| robotwin-unified/robotwin_unified | agilex__aloha_agilex | sim | 56 | 27,500 | cam_high cam_left_wrist cam_right_wrist | passing | simulation ground truth (simulator config vs recorded cameras, 11 episodes); 2026-11-17 | 56 |
| handson/handson-physx-wuji1 | rokae__ar5-wuji1-bimanual | sim | 56 | 18,000 | front wrist_left wrist_right | passing | simulation ground truth (recorded cameras 0.000 mm; fingertip clicks 2.3 px n 8); 2026-11-17 | 56 |
| grail/unitree-g1 | unitree__g1 | sim | 56 | 20,785 | synthetic_source | blocked | the video is the synthetic human source, not the robot | 0 |
| molmobot/rby1-pick-15.15 | rainbow__rby1 | sim | 55 | 21,601 | head_camera wrist_camera_l wrist_camera_r | passing | simulation ground truth (cameras ≤ 0.04 cm); 2026-11-17 | 55 |
| robocoin/lane104-agilex-cobot-magic | agilex__cobot_magic | real | 55 | 8,537 | cam_head_rgb cam_left_wrist_rgb cam_right_wrist_rgb | failing | held-out clicks; n 67, median 22.7 px; 2026-11-17 | 51 |
| robocoin/lane105-galbot-g1 | galbot__g1 | real | 52 | 2,776 | 4 cameras | unvalidated | partial: priors copied from lane102; base pose not recorded, only 4 chassis wheel positions (moving in 747/870 | 52 |
| trex/trex | dexmate__vega-1 | real | 51 | 5,464 | head_left left_wrist right_wrist | passing | `verify/clicks/trex__trex.json` (head view, 1.6 %); n 10, median 8.2 px, p90 11.9; 2026-11-17 | 51 |
| groot-x-embodiment-sim/r1-pro--2bfae587997bc55d | galaxea__r1_pro | sim | 50 | 685 | head left_wrist right_wrist | passing | shared setup with the 3 checked roots (rig 0.43 px on r1-pro--85fd); not checked itself; 2026-11-17 | 50 |
| bridgedata2/rgb1 | trossen__widowx_250 | real | 50 | 24,365 | image_0 | failing | SimplerEnv camera as a dataset pose (`trossen__widowx_250.md`); n 4, median 36 px; 2026-11-16 | 0 |
| rw-rl/so101-insert-spray-pump-bottle-neck | thefrenchhandle__so101 | real | 49 | 792 | left_wrist right_front right_wrist | failing | held-out clicks (lane H); n 6, median 32 px; 2026-11-17 | 49 |
| groot-x-embodiment-sim/r1-pro--98d25f0c2f943dd3 | galaxea__r1_pro | sim | 48 | 452 | head left_wrist right_wrist | passing | shared setup with the 3 checked roots (rig 0.43 px on r1-pro--85fd); not checked itself; 2026-11-17 | 48 |
| robocoin/lane04-galbot-g1 | galbot__g1 | real | 48 | 5,452 | cam_high_rgb cam_left_wrist_rgb cam_right_wrist_rgb | unvalidated | partial: other variant (3 torso joints, other wrist cameras); head placed by eye | 48 |
| rw-rl/so101-fold-clothes-left-stack-right | thefrenchhandle__so101 | real | 47 | 449 | left_wrist right_front right_wrist | unvalidated | partial (inferred): same MINT-SJTU rig and wrist mounts as insert-spray (priors copied); not calibrated | 0 |
| aist-bimanip/schema-01 | trossen__aloha | real | 46 | 9,711 | 6 cameras | unvalidated | partial: cam_high, dcam_high and wrists right on a 6-episode sample; cam_low and dcam_low not calibrated | 0 |
| groot-x-embodiment-sim/r1-pro--43c40c232369bf8f | galaxea__r1_pro | sim | 46 | 473 | head left_wrist right_wrist | passing | shared setup with the 3 checked roots (rig 0.43 px on r1-pro--85fd); not checked itself; 2026-11-17 | 46 |
| deco50/body35 | unitree__h1_2 | real | 45 | 7,100 | color_0 color_1 | failing | `verify/clicks/deco50__body35.json`; n 9, median 20.4 px, p90 43.4; 2026-11-17 | 45 |
| robocoin/lane05-agilex-cobot-magic | agilex__cobot_magic | real | 44 | 7,775 | cam_front_rgb cam_left_wrist_rgb cam_right_wrist_rgb | unvalidated | priors drafted: `cam_front_rgb` is a low exo camera (512×288) re-placed per repo; a by-eye start puts the grip | 0 |
| rw-rl/r1lite-spray-bottle-head-install | galaxea__r1_lite | real | 44 | 3,053 | 4 cameras | passing | pooled over the five rw-rl r1lite datasets (`docs/verification.md`); n 10, median 14.1 px, p90 50.2; 2026-11-16 | 44 |
| kai0/task_b--base | agilex__cobot_magic | real | 42 | 5,988 | hand_left hand_right top_head | close | 17.3 px (A/B, n 10), 17.4 (C, n 9; `kai0.md`); n 19, median 17.3 px; 2026-11-17 | 0.2 |
| groot-x-embodiment-sim/r1-pro--827ad90f08b8bddb | galaxea__r1_pro | sim | 42 | 519 | head left_wrist right_wrist | passing | shared setup with the 3 checked roots (rig 0.43 px on r1-pro--85fd); not checked itself; 2026-11-17 | 42 |
| robomind2/ark-mobile-91a835e9e63e | arx__x5 | real | 40 | 4,294 | camera_left camera_right camera_top | unvalidated | partial: wrist mounts refit from own fingertips (inner-finger offset fixed), gripper aperture fixed; arm spaci | 0 |
| bridgedata2/rgb3 | trossen__widowx_250 | real | 38 | 19,056 | image_0 image_1 image_2 | unvalidated | partial: joints by IK, cameras not calibrated | 0 |
| groot-x-embodiment-sim/r1-pro--765e6806b8efc6bf | galaxea__r1_pro | sim | 37 | 400 | head left_wrist right_wrist | passing | shared setup with the 3 checked roots (rig 0.43 px on r1-pro--85fd); not checked itself; 2026-11-17 | 37 |
| robomind/ur5e-real | ur__ur5e | real | 36 | 25,721 | camera_top | passing | `verify/clicks/robomind__ur5e-real*.json` (verify + fresh moving episodes); n 12, median 14.4 px, p90 28.5; 2026-11-17 | 30 |
| groot-x-embodiment-sim/r1-pro--b7b120a290d216f6 | galaxea__r1_pro | sim | 36 | 338 | head left_wrist right_wrist | passing | shared setup with the 3 checked roots (rig 0.43 px on r1-pro--85fd); not checked itself; 2026-11-17 | 36 |
| rw-rl/so101-put-stationery-table-into-bag | thefrenchhandle__so101 | real | 34 | 1,161 | left_wrist right_front right_wrist | unvalidated | partial (inferred): same MINT-SJTU rig and wrist mounts as insert-spray (priors copied); not calibrated | 0 |
| rw-rl/r1lite-shelf-restock-from-cart | galaxea__r1_lite | real | 33 | 2,280 | 4 cameras | passing | pooled over the five rw-rl r1lite datasets (`docs/verification.md`); n 10, median 14.1 px, p90 50.2; 2026-11-16 | 33 |
| rw-rl/so101-return-tangram-pieces-original-state | thefrenchhandle__so101 | real | 33 | 943 | left_wrist right_front right_wrist | unvalidated | partial (inferred): same MINT-SJTU rig and wrist mounts as insert-spray (priors copied); not calibrated | 0 |
| rw-rl/r1lite-tissue-box-replace | galaxea__r1_lite | real | 33 | 4,012 | 4 cameras | passing | pooled over the five rw-rl r1lite datasets (`docs/verification.md`); n 10, median 14.1 px, p90 50.2; 2026-11-16 | 33 |
| robomind/tienkung-xsens-real-384 | x-humanoid__tien-kung | real | 32 | 6,077 | camera_top | unvalidated | partial: single static camera | 32 |
| robomind2/dual-ur5-cbcb019020cd | ur__ur5e | real | 32 | 15,697 | 6 cameras | unvalidated | partial: corrected rig description (`descriptions/ur__ur5e/rm2_dual_ur5_rig.urdf`) settled for this session; 4 | 0 |
| rw-rl/so101-plug-power-cord-socket | thefrenchhandle__so101 | real | 32 | 528 | left_wrist right_front right_wrist | unvalidated | partial (inferred): same MINT-SJTU rig and wrist mounts as insert-spray (priors copied); not calibrated | 0 |
| robomind/tienkung-gello-real-384 | x-humanoid__tien-kung | real | 32 | 5,660 | camera_top | unvalidated | partial: single static camera | 32 |
| rw-rl/g2-box-unpack-pack | agibot__g2 | real | 32 | 886 | 8 cameras | unvalidated | ready | 32 |
| kai0/task_a--advantage | agilex__cobot_magic | real | 31 | 3,055 | hand_left hand_right top_head | close | as task_a--base (same episodes); median 17.3 px; 2026-11-17 | 0 |
| kai0/task_a--base | agilex__cobot_magic | real | 31 | 3,055 | hand_left hand_right top_head | close | 17.3 px (A/B, n 10), 17.4 (C, n 9; `kai0.md`); n 19, median 17.3 px; 2026-11-17 | 0.4 |
| molmoact/molmoact | franka__panda | real | 31 | 7,901 | first_view second_view wrist_image | unvalidated | partial: joints by IK, cameras not calibrated | 0 |
| rw-rl/r1lite-scan-item-to-bag | galaxea__r1_lite | real | 30 | 1,989 | 4 cameras | passing | pooled over the five rw-rl r1lite datasets (`docs/verification.md`); n 10, median 14.1 px, p90 50.2; 2026-11-16 | 30 |
| high-quality-folding/high-quality-folding | enactic__openarm | real | 30 | 1,211 | base left_wrist right_wrist | unvalidated | partial: joint mapping fixed, base camera placed by eye; wrist mounts unplaced; wide-angle lenses | 0 |
| rdt-ft-data/rdt-ft-data | agilex__cobot_magic | real | 30 | 6,109 | cam_high cam_left_wrist cam_right_wrist | failing | `verify/clicks/rdt-ft-data__rdt-ft-data.json`; n 11, median 44.3 px, p90 71.1; 2026-11-17 | 30 |
| let-base/sim-task4 | leju__kuavo-4 | sim | 30 | 2,000 | head left_wrist right_wrist | blocked | every episode walks (legs 1.2 rad, sampled 30/30); priors drafted (head checked by eye) | 30 |
| rw-rl/so101-put-chopsticks-cups-storage-bucket | thefrenchhandle__so101 | real | 29 | 577 | left_wrist right_front right_wrist | unvalidated | partial (inferred): same MINT-SJTU rig and wrist mounts as insert-spray (priors copied); not calibrated | 0 |
| let-base/sim-rq2f85 | leju__kuavo-4 | sim | 28 | 5,997 | head left_wrist right_wrist | unvalidated | partial: 63% of sampled episodes walk; standing ones usable with the head prior (checked by eye) | 28 |
| robocoin/lane06-agibot-g1 | agibot__g1 | real | 26 | 6,459 | 8 cameras | unvalidated | partial: priors by transfer, lift mapping inferred, focal inferred; preview OK; not calibrated | 26 |
| xvla-soft-fold/xvla-soft-fold | agilex__aloha_agilex | real | 26 | 1,542 | cam_high cam_left_wrist cam_right_wrist | passing | `verify/clicks/xvla-soft-fold__xvla-soft-fold*.json`; n 17, median 11.7 px, p90 29.5; 2026-11-17 | 26 |
| groot-x-embodiment-sim/r1-pro--d2c0af162c8fd19e | galaxea__r1_pro | sim | 26 | 273 | head left_wrist right_wrist | passing | shared setup with the 3 checked roots (rig 0.43 px on r1-pro--85fd); not checked itself; 2026-11-17 | 26 |
| rw-rl/r1lite-plug-charger-to-power-strip | galaxea__r1_lite | real | 25 | 2,308 | 4 cameras | passing | pooled over the five rw-rl r1lite datasets (`docs/verification.md`); n 10, median 14.1 px, p90 50.2; 2026-11-16 | 25 |
| robocoin/airbot-mmk2-fps30 | discover-robotics__airbot-mmk2 | real | 25 | 10,520 | 4 cameras | unvalidated | partial: priors placed by eye, not calibrated; head pitch and lift unrecorded | 25 |
| abc-130k/abc-1280x720 | i2rt__yam | real | 23 | 948 | left_wrist right_wrist top | unvalidated | ready: station 0 (22.8 h, `sol1280_v1`) and station 1 (0.3 h, `sol1280_st1`: 1.24 px, overlay on) | 23 |
| robomind2/dual-franka-sim-a7e895337643 | franka__panda | sim | 23 | 10,678 | 6 cameras | not attempted |  | 0 |
| kai0/task_a--dagger | agilex__cobot_magic | real | 22 | 3,457 | hand_left hand_right top_head | close | fresh clicks 21.6 px at 640 = 17.3 at 512 (`kai0.md`); n 10, median 17.3 px; 2026-11-17 | 0.2 |
| groot-x-embodiment-sim/r1-pro--975e46f226578525 | galaxea__r1_pro | sim | 22 | 223 | head left_wrist right_wrist | passing | shared setup with the 3 checked roots (rig 0.43 px on r1-pro--85fd); not checked itself; 2026-11-17 | 22 |
| robocoin/lane21-agilex-cobot-magic | agilex__cobot_magic | real | 22 | 4,345 | cam_high_rgb cam_left_wrist_rgb cam_right_wrist_rgb | failing | held-out 42.8 / fresh 57 px; n 10, median 44 px; 2026-11-17 | 22 |
| groot-x-embodiment-sim/r1-pro--230e7b71e310bc33 | galaxea__r1_pro | sim | 22 | 226 | head left_wrist right_wrist | passing | shared setup with the 3 checked roots (rig 0.43 px on r1-pro--85fd); not checked itself; 2026-11-17 | 22 |
| biplay/biplay | trossen__aloha | real | 21 | 13,384 | cam_high cam_left_wrist cam_low cam_right_wrist | unvalidated | priors drafted | 0 |
| robocasa365/datasets--atomic | franka__panda | sim | 21 | 7,356 | 3 cameras | passing | simulation ground truth (recorded cameras; mg arm joints by IK, elbow 3.5 mm); 2026-11-17 | 21 |
| community-v3/so100--84f51597ac35 | therobotstudio__so100 | real | 21 | 4,409 | side top | unvalidated | partial (inferred): static cameras only, 132 source repos; convention checked by eye on repo allenchienxxx/so1 | 0 |
| groot-x-embodiment-sim/r1-pro--0613531d77bd3321 | galaxea__r1_pro | sim | 20 | 225 | head left_wrist right_wrist | passing | simulation ground truth (sampled episodes, `docs/verification.md`); 2026-11-17 | 20 |
| robocoin/lane22-galbot-g1 | galbot__g1 | real | 19 | 924 | 4 cameras | unvalidated | partial: as lane102 (base drives in 152/510 sampled episodes) | 19 |
| community-v3/so100--481ee4c5ae00 | therobotstudio__so100 | real | 18 | 3,847 | top wrist | unvalidated | partial: 114 source repos; wrist mount search failed (1/3 agree); the sampled repo's wrist camera does not see | 0 |
| let-base/real-leju-claw | leju__kuavo-4 | real | 18 | 1,270 | head left_wrist right_wrist | blocked | 97% of sampled episodes walk/squat (legs ≤ 1.35 rad); priors with recorded intrinsics | 18 |
| rw-rl/g2-carton-fold-assemble | agibot__g2 | real | 17 | 705 | 8 cameras | unvalidated | ready by transfer: same robot fleet and layout as g2-box-unpack-pack (rigged, 0.93 px), not rigged itself | 17 |
| robomind/franka-top-1280x720 | franka__panda | real | 17 | 14,610 | camera_left camera_right camera_top | not attempted |  | 0 |
| robomind/franka-sim-v10-4cam | franka__panda | sim | 17 | 9,109 | 4 cameras | unvalidated |  | 0 |
| humanoid-everyday/g1 | unitree__g1 | real | 16 | 4,064 | egocentric | failing | `verify/clicks/humanoid-everyday__g1.json`; n 6, median 43.4 px, p90 52.3; 2026-11-16 | 16 |
| robocoin/lane108-galbot-g1 | galbot__g1 | real | 16 | 2,354 | cam_front_head_rgb cam_left_wrist_rgb cam_right_wrist_rgb | unvalidated | partial: variant as lane04; head drawn on the real grippers | 16 |
| rw-rl/g2-auto-parts-sort | agibot__g2 | real | 16 | 1,073 | 8 cameras | unvalidated | ready by transfer: same robot fleet and layout as g2-box-unpack-pack (rigged, 0.93 px), not rigged itself | 16 |
| robomind/tienkung-prod1-gello-real | x-humanoid__tien-kung | real | 16 | 2,959 | camera_top | unvalidated | partial: single static camera | 16 |
| rw-rl/g2-zip-tie-threading | agibot__g2 | real | 16 | 702 | 8 cameras | unvalidated | ready by transfer: same robot fleet and layout as g2-box-unpack-pack (rigged, 0.93 px), not rigged itself | 16 |
| armnetbench/so101-single | thefrenchhandle__so101 | real | 16 | 2,499 | front top wrist | unvalidated | partial: wrist mount by eye; static cameras not right (top a few cm off, front far off); episodes come from se | 0 |
| humanoid-everyday/h1 | unitree__h1_2 | real | 15 | 4,885 | egocentric | failing | `verify/clicks/humanoid-everyday__h1.json`; n 8, median 23 px, p90 37.4; 2026-11-16 | 15 |
| rw-rl/g2-key-insert-unlock | agibot__g2 | real | 15 | 1,605 | 8 cameras | unvalidated | ready by transfer: same robot fleet and layout as g2-box-unpack-pack (rigged, 0.93 px), not rigged itself | 15 |
| robomind/franka-sim-v11-v12-handeye-384 | franka__panda | sim | 15 | 8,887 | 4 cameras | unvalidated |  | 0 |
| robocoin/lane07-agilex-cobot-magic | agilex__cobot_magic | real | 15 | 3,045 | 4 cameras | unvalidated |  | 0 |
| robomind2/tienkung-humanoid-ab2e08a6b9ed | x-humanoid__tien-kung | real | 14 | 1,800 | camera_left camera_right camera_top | blocked | no joint mapping, state not the Tien Kung arm | 0 |
| groot-x-embodiment-sim/panda-dex-rh | franka__panda | sim | 14 | 3,000 | ego_view left_wrist_view right_wrist_view | passing | simulation ground truth (recorded cameras (hands typed parallel)); 2026-11-17 | 14 |
| groot-x-embodiment-sim/r1-pro--39bd0a191b52dd3c | galaxea__r1_pro | sim | 14 | 201 | head left_wrist right_wrist | passing | shared setup with the 3 checked roots (rig 0.43 px on r1-pro--85fd); not checked itself; 2026-11-17 | 14 |
| open-x-embodiment/cmu-play-fusion | franka__panda | real | 13 | 576 | image | not attempted |  | 0 |
| community-v3/so101--e23669d206d8 | thefrenchhandle__so101 | real | 13 | 1,310 | top wrist | unvalidated | partial (inferred): joint convention as verified; wrist mount to place by eye per source repo (the rig search  | 0 |
| dreamdojo-gr1/inlab-blocks | fourier__gr1 | real | 13 | 1,941 | ego | unvalidated | partial: as whole-body | 13 |
| kai0/task_b--dagger | agilex__cobot_magic | real | 13 | 769 | hand_left hand_right top_head | passing | 16 clicks (16.1 px at 640 = 12.9 at 512; `kai0.md`); n 16, median 12.9 px; 2026-11-17 | 13 |
| kai0/task_c--dagger | agilex__cobot_magic | real | 12 | 685 | hand_left hand_right top_head | passing | as task_b--dagger (one top camera per root; `kai0.md`); n 16, median 12.9 px; 2026-11-17 | 12 |
| robocoin/lane107-galaxea-r1-lite | galaxea__r1_lite | real | 12 | 2,245 | 4 cameras | unvalidated | partial: as lane03 | 12 |
| bridgedata2/rgb4 | trossen__widowx_250 | real | 12 | 6,994 | image_0 image_1 image_2 image_3 | unvalidated | partial: joints by IK, cameras not calibrated | 0 |
| groot-x-embodiment-sim/panda | franka__panda | sim | 12 | 3,000 | front_view left_wrist_view right_wrist_view | passing | simulation ground truth (recorded cameras); 2026-11-17 | 12 |
| rw-rl/piperx-insert-copper-screw | agilex__piper | real | 12 | 558 | camera_top camera_wrist_left camera_wrist_right | unvalidated | partial: priors drafted, preview checked | 0 |
| petaldex/petaldex | tianji__marvin-wuji-hand | real | 11 | 725 | head right_wrist | close | `verify/clicks/petaldex__petaldex.json` (left hand, head view; 2.4 % of 224); n 5, median 5.5 px, p90 10.1; 2026-11-17 | 11 |
| community-v3/so100--9e134b10395b | therobotstudio__so100 | real | 11 | 2,364 | side top wrist | unvalidated | partial (inferred): joint convention as verified; wrist mount to place by eye per source repo (the rig search  | 0 |
| agibot-world/g2a-simulation | agibot__g2 | sim | 11 | 1,395 | slot0 slot1 slot2 | unvalidated | partial: priors from in-state extrinsics, preview OK, not calibrated | 11 |
| robocoin/lane09-airbot-mmk2 | discover-robotics__airbot-mmk2 | real | 11 | 5,747 | 4 cameras | unvalidated | partial: same; plus a static third-view camera | 0 |
| community-v3/so100--5a1887011d41 | therobotstudio__so100 | real | 11 | 2,110 | front_side top | unvalidated | partial (inferred): joint convention as verified; static cameras only, placed per source repo: needs a per-set | 0 |
| community-v3/so101-follower--d8af887fca14 | thefrenchhandle__so101 | real | 11 | 1,982 | top wrist | unvalidated | partial: standard SO-101 wrist mount fits the wrist view by eye; rig (episodes 0 991 1981, stride 2) gave 1.35 | 0 |
| rw-rl-hil/install-spray-nozzle-onto-bottle | galaxea__r1_lite | real | 11 | 424 | cam_high cam_left_wrist cam_right_wrist | unvalidated |  | 11 |
| rw-rl-hil/hang-clothes-on-drying-rack | galaxea__r1_lite | real | 11 | 291 | cam_high cam_left_wrist cam_right_wrist | unvalidated | partial: no torso state (as robocoin); fisheye wrists fitted | 11 |
| community-v3/xarm--f6fa10098a92 | ufactory__xarm6 | real | 10 | 2,698 | front_side side top | unvalidated |  | 0 |
| armnetbench/so101-bimanual | thefrenchhandle__so101 | real | 10 | 1,219 | left_wrist right_wrist top | unvalidated | partial: wrist cameras do not see the jaws, so no by-eye mount; mount search failed elsewhere | 0 |
| groot-x-embodiment-sim/r1-pro--85fd50606b65dbe3 | galaxea__r1_pro | sim | 10 | 400 | head left_wrist right_wrist | passing | simulation ground truth (sampled episodes, `docs/verification.md`); 2026-11-17 | 10 |
| rw-rl-hil/line-trash-can-with-trash-bag | galaxea__r1_lite | real | 10 | 461 | cam_high cam_left_wrist cam_right_wrist | unvalidated |  | 10 |
| rw-rl-hil/clean-stains-off-tabletop | galaxea__r1_lite | real | 10 | 384 | cam_high cam_left_wrist cam_right_wrist | unvalidated |  | 10 |
| rw-rl-hil/fold-and-stack-scattered-clothes-neatly | galaxea__r1_lite | real | 10 | 320 | cam_high cam_left_wrist cam_right_wrist | unvalidated |  | 10 |
| rw-rl-hil/scoop-cat-litter-into-trash-can | galaxea__r1_lite | real | 10 | 505 | cam_high cam_left_wrist cam_right_wrist | unvalidated |  | 10 |
| robomind/franka-sim-v11-v12-handeye-288 | franka__panda | sim | 10 | 5,601 | 4 cameras | unvalidated |  | 0 |
| rw-rl-hil/pour-water-from-kettle-to-make-tea | galaxea__r1_lite | real | 10 | 177 | cam_high cam_left_wrist cam_right_wrist | unvalidated |  | 10 |
| robocoin/lane10-agibot-g1 | agibot__g1 | real | 10 | 1,719 | cam_high_rgb cam_left_wrist_rgb cam_right_wrist_rgb | blocked | arm joint convention unknown (not AgiBot World's); the end effectors are OmniPicker grippers (the description  | 10 |
| open-x-embodiment/stanford-hydra | franka__panda | real | 10.0 | 570 | image wrist_image | blocked | no joint states | 0 |
| robomind/tienkung-gello-real-288 | x-humanoid__tien-kung | real | 9.8 | 927 | camera_top | unvalidated | partial: single static camera | 9.8 |
| community-v3/so100--f4e942ac491c | therobotstudio__so100 | real | 9.7 | 1,791 | side top wrist | unvalidated | partial (inferred): joint convention as verified; wrist mount to place by eye per source repo (the rig search  | 0 |
| molmobot/franka-pick-and-place-fps5 | franka__panda | sim | 9.2 | 1,589 | 5 cameras | passing | simulation ground truth (cameras 0.00 cm); 2026-11-17 | 9.2 |
| community-v3/unitree-z1-single--6a877a9555c7 | unitree__z1 | real | 9.2 | 1,265 | top wrist | failing | `verify/clicks/community-v3__unitree-z1-single.json`; n 9, median 27.4 px, p90 40.3; 2026-11-17 | 9.2 |
| robocoin/lane109-unitree-g1edu-u3 | unitree__g1-inspire | real | 9.0 | 1,298 | cam_high_rgb | unvalidated | partial: single head camera fixed to the torso, by-eye mount only | 9.0 |
| robomind/franka-1rgb-real | franka__panda | real | 8.7 | 5,333 | camera_top | not attempted |  | 0 |
| robocoin/lane110-unitree-g1edu-u3 | unitree__g1 | real | 8.7 | 2,908 | cam_high_rgb cam_left_wrist_rgb cam_right_wrist_rgb | unvalidated | partial: by-eye head mount; wrist mounts not found | 0 |
| interndata-a1-real/a2d | agibot__g1 | real | 8.5 | 1,549 | hand_left hand_right head | unvalidated | partial: g1-cohort-04 priors by transfer, preview OK (2026-11-16 hand mounts: the hand views draw the own jaws | 8.5 |
| robomind2/agilex-81e5264babb2 | agilex__cobot_magic | real | 8.4 | 461 | camera_front | blocked | one static front camera only (no on-robot camera to anchor it) | 0 |
| robocoin/lane11-unitree-g1-dex3 | unitree__g1 | real | 8.4 | 1,411 | cam_left_high cam_left_wrist cam_right_wrist | unvalidated | partial: same as lane110 | 0 |
| robocoin/lane23-galaxea-r1-lite | galaxea__r1_lite | real | 8.3 | 1,375 | 4 cameras | unvalidated | partial: as lane03 (not run; same layout as lane107) | 8.3 |
| robomind/franka-top-640x480 | franka__panda | real | 8.3 | 3,186 | camera_left camera_right camera_top | not attempted |  | 0 |
| robomind/tienkung-sim | x-humanoid__tien-kung | sim | 8.3 | 3,962 | camera_chest camera_head | unvalidated | partial: two static cameras, no moving camera | 8.3 |
| groot-x-embodiment-sim/gr1-fixed-lower-body | fourier__gr1 | sim | 8.2 | 2,000 | front_view | unvalidated | partial: single static camera | 8.2 |
| community-v3/so101--66a3d69d7396 | thefrenchhandle__so101 | real | 8.2 | 1,611 | side top | unvalidated | partial (inferred): static cameras only, 67 source repos; side camera by hand on repo 1lyz123576/so101_test fi | 0 |
| community-v3/so100--f85a764a07d2 | therobotstudio__so100 | real | 7.9 | 1,649 | side top | unvalidated | partial (inferred): joint convention as verified; static cameras only, placed per source repo: needs a per-set | 0 |
| hrdexdb/inspire-dftp | ufactory__xarm6-inspire-rh56dftp | real | 7.9 | 1,085 | ego_left ego_right exo_0 exo_1 exo_2 exo_3 | not attempted |  | 0 |
| xrobotwin/jaco2-7dof | kinova__jaco2_7dof | sim | 7.6 | 4,200 | head left_wrist right_wrist | unvalidated |  | 7.6 |
| community-v3/so100--5cc3262a9f7b | therobotstudio__so100 | real | 7.4 | 1,434 | top wrist | unvalidated | partial (inferred): joint convention as verified; wrist mount to place by eye per source repo (the rig search  | 0 |
| dexmimicgen/lift-tray | franka__panda | sim | 7.2 | 1,033 | agentview robot0_eye_in_hand robot1_eye_in_hand | unvalidated |  | 7.2 |
| robocoin/lane08-agilex-cobot-magic | agilex__cobot_magic | real | 6.9 | 1,935 | cam_high_rgb cam_left_wrist_rgb_rgb cam_right_wrist_rgb_rgb | unvalidated |  | 0 |
| robocoin/lane12-alphabot-2 | ai2robotics__alphabot-2 | real | 6.9 | 826 | 4 cameras | unvalidated | partial: priors by eye (head and chest frames sit on the real grippers); neck/torso not recorded | 6.9 |
| xrobotwin/aloha-agilex | agilex__aloha_agilex | sim | 6.7 | 4,200 | front head left_wrist right_wrist | blocked | commanded joint states | 6.7 |
| let-base/real-dex-hand-publisher-code-depth | leju__kuavo-4 | real | 6.6 | 1,909 | head left_wrist right_wrist | unvalidated | partial: standing episodes (60%) ready on priors (overlay checked, 4 episodes, 2.35 px); mounts placed by eye, | 6.6 |
| grail/unitree-g1-trajectory-only | unitree__g1 | sim | 6.4 | 1,527 |  | blocked | no camera | 0 |
| open-x-embodiment/stanford-robocook | franka__panda | real | 6.3 | 2,453 | image_1 image_2 image_3 image_4 | blocked | no joint states | 0 |
| robocoin/lane13-unitree-g1 | unitree__g1 | real | 6.1 | 931 | cam_high_rgb color_left_wrist color_right_wrist | unvalidated | partial: same as lane110 | 0 |
| rw-rl-hil/replace-tissue-box-and-pull-out-first-tissue | galaxea__r1_lite | real | 6.0 | 509 | cam_high cam_left_wrist cam_right_wrist | unvalidated |  | 6.0 |
| community-v3/bi-xarm6-follower--d74ebeb74463 | ufactory__xarm6 | real | 5.9 | 427 | front_side wrist_1 wrist_2 | unvalidated |  | 0 |
| let-base/real-dex-hand | leju__kuavo-4 | real | 5.9 | 564 | head left_wrist right_wrist | blocked | 90% of sampled episodes walk/squat; priors as code-depth | 5.9 |
| dexmimicgen/transport | franka__panda | sim | 5.8 | 1,029 | 5 cameras | passing | simulation ground truth (recorded cameras); 2026-11-17 | 5.8 |
| agibot-world/g2-cohort-03 | agibot__g2 | real | 5.7 | 264 | 6 cameras | passing | held-out clicks after the gripper fix (`docs/verification.md`); n 5, median 7.4 px; 2026-11-16 | 5.7 |
| vitra-teledata/vitra-teledata | realman__rm75-xhand | real | 5.7 | 2,611 | head | blocked | the only camera moves independently of the robot description | 0 |
| hrdexdb/inspire-f1 | ufactory__xarm6-inspire-rh56f1 | real | 5.6 | 1,056 | ego_left ego_right exo_0 exo_1 exo_2 exo_3 | not attempted |  | 0 |
| xrobotwin/kinova-gen3 | kinova__gen3 | sim | 5.4 | 4,200 | head left_wrist right_wrist | unvalidated |  | 5.4 |
| open-x-embodiment/berkeley-autolab-ur5 | ur__ur5e | real | 5.4 | 997 | hand_image image | blocked | no joint states (EE pose) | 0 |
| community-v3/so100--94b9be686c2b | therobotstudio__so100 | real | 5.4 | 1,468 | front_side top | unvalidated | partial (inferred): joint convention as verified; static cameras only, placed per source repo: needs a per-set | 0 |
| open-x-embodiment/utaustin-mutex | franka__panda | real | 5.0 | 1,498 | image wrist_image | not attempted |  | 0 |
| xrobotwin/ur10e | ur__ur10e | sim | 4.9 | 4,200 | head left_wrist right_wrist | unvalidated | partial: commanded states; left-arm episodes with p90 EE error ~150 mm | 4.9 |
| community-v3/so101--7a0bad424f2e | thefrenchhandle__so101 | real | 4.9 | 724 | side wrist | unvalidated | partial (inferred): joint convention as verified; wrist mount to place by eye per source repo (the rig search  | 0 |
| community-v3/so100-follower--d48a2a888366 | thefrenchhandle__so101 | real | 4.9 | 902 | top wrist | unvalidated | partial (inferred): standard SO-101 wrist mount roughly fits the wrist view by eye; not calibrated | 0 |
| open-x-embodiment/austin-sailor | franka__panda | real | 4.9 | 239 | image wrist_image | blocked | no joint states | 0 |
| robomind2/tianyi-mobile-1d68841d0290 | x-humanoid__tianyi2 | real | 4.7 | 1,779 | camera_top | unvalidated | partial: priors drafted (head camera link, base odometry), not calibrated | 0 |
| xrobotwin/flexiv-rizon4s | flexiv__rizon4s | sim | 4.7 | 4,200 | head left_wrist right_wrist | unvalidated | partial: commanded states (camera error ~10 mm slow, ~30 mm p90 moving) | 4.7 |
| dexmimicgen/pouring | fourier__gr1 | sim | 4.7 | 1,009 | agentview robot0_eye_in_left_hand robot0_eye_in_right_hand | unvalidated | partial: as coffee (same cameras), not run | 4.7 |
| deco50/core28 | unitree__h1_2 | real | 4.7 | 1,074 | color_0 color_1 | failing | `verify/clicks/deco50__core28.json`; n 10, median 29.8 px, p90 80.6; 2026-11-17 | 4.7 |
| open-x-embodiment/roboturk | rethink__sawyer | real | 4.7 | 1,790 | front_rgb | blocked | no state at all | 0 |
| xrobotwin/piper | agilex__piper | sim | 4.6 | 4,200 | head left_wrist right_wrist | blocked | commanded joint states (`observation.state == action`) | 0 |
| community-v3/so100--46275eebadf9 | therobotstudio__so100 | real | 4.6 | 1,006 | side wrist | unvalidated | partial (inferred): joint convention as verified; wrist mount to place by eye per source repo (the rig search  | 0 |
| dexmimicgen/coffee | fourier__gr1 | sim | 4.5 | 1,014 | agentview robot0_eye_in_left_hand robot0_eye_in_right_hand | unvalidated | partial: cameras from source, overlay consistent; the static camera's fit moves 6 cm from the source value (un | 4.5 |
| community-v3/so100--7bc689085209 | therobotstudio__so100 | real | 4.5 | 1,544 | front_side top wrist | unvalidated | partial (inferred): joint convention as verified; wrist mount to place by eye per source repo (the rig search  | 0 |
| community-v3/so100--13c4f31b3576 | therobotstudio__so100 | real | 4.5 | 998 | front_side side | unvalidated | partial (inferred): joint convention as verified; static cameras only, placed per source repo: needs a per-set | 0 |
| dexmimicgen/can-sort-random | fourier__gr1 | sim | 4.5 | 1,020 | frontview robot0_eye_in_left_hand robot0_eye_in_right_hand | unvalidated | partial: cameras from source (joint map fixed), not run | 4.5 |
| xrobotwin/sawyer | rethink__sawyer | sim | 4.5 | 4,200 | head left_wrist right_wrist | unvalidated | partial (part 2) | 4.5 |
| xrobotwin/viperx-300 | trossen__viperx_300 | sim | 4.4 | 4,200 | head left_wrist right_wrist | unvalidated |  | 4.4 |
| xrobotwin/franka | franka__panda | sim | 4.4 | 4,200 | head left_wrist right_wrist | not attempted |  | 0 |
| open-x-embodiment/taco-play | franka__panda | real | 4.4 | 3,602 | rgb_gripper rgb_static | blocked | no joint states delivered | 0 |
| groot-x-embodiment-sim/gr1-arms-only | fourier__gr1 | sim | 4.4 | 1,000 | ego_view | unvalidated | partial: camera fixed to the base | 4.4 |
| robomind/franka-sim-v10-4cam-front720 | franka__panda | sim | 4.4 | 2,309 | 4 cameras | unvalidated |  | 0 |
| xrobotwin/arx-x5 | arx__x5 | sim | 4.4 | 4,200 | head left_wrist right_wrist | blocked | commanded joint states (`observation.state == action`), see agilex__aloha_agilex xrobotwin | 0 |
| community-v3/so100--8f1457083fdd | therobotstudio__so100 | real | 4.3 | 1,776 | front side wrist | unvalidated | partial (inferred): joint convention as verified; wrist mount to place by eye per source repo (the rig search  | 0 |
| xrobotwin/xarm7 | ufactory__xarm7 | sim | 4.2 | 4,200 | head left_wrist right_wrist | unvalidated |  | 4.2 |
| xrobotwin/xarm6 | ufactory__xarm6 | sim | 4.2 | 4,200 | head left_wrist right_wrist | unvalidated |  | 4.2 |
| xrobotwin/ur5 | ur__ur5e | sim | 4.2 | 4,200 | head left_wrist right_wrist | unvalidated | partial (see part 2) | 4.2 |
| xrobotwin/flexiv-rizon4 | flexiv__rizon4 | sim | 4.2 | 4,200 | head left_wrist right_wrist | unvalidated | partial (part 2) | 4.2 |
| dexmimicgen/drawer-cleanup | franka__panda | sim | 4.1 | 1,026 | agentview robot0_eye_in_hand robot1_eye_in_hand | unvalidated |  | 4.1 |
| rw-rl-hil/plug-charger-into-power-strip | galaxea__r1_lite | real | 4.1 | 275 | cam_high cam_left_wrist cam_right_wrist | unvalidated |  | 4.1 |
| xrobotwin/fanuc-m710ic | fanuc__m710ic | sim | 4.0 | 4,200 | head left_wrist right_wrist | unvalidated | partial: commanded states (moving p90 ~31 mm); delivered mounts were 8-17 cm off, refitted | 4.0 |
| open-x-embodiment/austin-sirius | franka__panda | real | 3.9 | 559 | image wrist_image | not attempted |  | 0 |
| community-v3/so100--db5323f9fe5e | therobotstudio__so100 | real | 3.9 | 1,289 | front_side top wrist | unvalidated | partial (inferred): joint convention as verified; wrist mount to place by eye per source repo (the rig search  | 0 |
| community-v3/arx5--fc6cd1abd624 | arx__x5 | real | 3.8 | 680 | side wrist | not attempted |  | 0 |
| community-v3/so100--ce014872ed18 | therobotstudio__so100 | real | 3.8 | 714 | side wrist | unvalidated | partial (inferred): joint convention as verified; wrist mount to place by eye per source repo (the rig search  | 0 |
| open-x-embodiment/ucsd-pick-and-place | ufactory__xarm6 | real | 3.8 | 1,355 | image | blocked | no joint states (EE pose) | 0 |
| open-x-embodiment/uiuc-d3field | kinova__gen3 | real | 3.7 | 187 | image_1 image_2 image_3 image_4 | blocked | no joint states | 0 |
| open-x-embodiment/berkeley-rpt | ufactory__xarm7 | real | 3.6 | 906 | hand_image | unvalidated | partial: priors drafted, joint4 convention unresolved, not calibrated | 0 |
| hrdexdb/allegro-v5 | ufactory__xarm6-allegro-v5 | real | 3.6 | 734 | ego_left ego_right exo_0 exo_1 exo_2 exo_3 | not attempted |  | 0 |
| community-v3/so100-bimanual--260f1d45103d | therobotstudio__so100 | real | 3.5 | 1,854 | side top wrist | unvalidated | partial (inferred): arms face each other (right base turned 180° and moved 0.55 m in the priors); wrist mounts | 0 |
| dreamdojo-gr1/retargeted-eval | fourier__gr1 | real | 3.5 | 133 | ego | unvalidated | partial: as whole-body | 3.5 |
| community-v3/so100--00391cfab5cc | therobotstudio__so100 | real | 3.5 | 727 | top | unvalidated | partial (inferred): joint convention as verified; static cameras only, placed per source repo: needs a per-set | 0 |
| robomind/dual-fr3-real | franka__fr3 | real | 3.5 | 1,774 | camera_front camera_left camera_right camera_top | blocked | only static cameras | 0 |
| rw-rl/g2-zip-tie-threading-rad | agibot__g2 | real | 3.4 | 167 | 8 cameras | unvalidated | ready by transfer: same robot fleet and layout as g2-box-unpack-pack (rigged, 0.93 px), not rigged itself | 3.4 |
| xrobotwin/fr3 | franka__fr3 | sim | 3.4 | 3,041 | head left_wrist right_wrist | blocked | commanded states (known), wrist cameras never move | 0 |
| community-v3/so101-follower--1197e7c8d1d6 | thefrenchhandle__so101 | real | 3.3 | 277 | side top | unvalidated | partial (inferred): joint convention as verified; static cameras only, placed per source repo: needs a per-set | 0 |
| dexmimicgen/three-piece-assembly | franka__panda | sim | 3.3 | 1,006 | agentview robot0_eye_in_hand robot1_eye_in_hand | unvalidated |  | 3.3 |
| community-v3/so100--6f81631cde28 | therobotstudio__so100 | real | 3.3 | 680 | top | unvalidated | partial (inferred): joint convention as verified; static cameras only, placed per source repo: needs a per-set | 0 |
| community-v3/koch--1e56ba1e4118 | koch | real | 3.3 | 656 | top wrist | unvalidated | partial: convention settled, priors drafted (top by eye, wrist mount free), rig queued | 0 |
| dexmimicgen/box-cleanup | franka__panda | sim | 3.3 | 1,016 | agentview robot0_eye_in_hand robot1_eye_in_hand | unvalidated |  | 3.3 |
| community-v3/arx5--41a02ac8cc1d | arx__x5 | real | 3.2 | 305 | side wrist_1 wrist_2 | not attempted |  | 0 |
| community-v3/so100--53be2229f4d7 | therobotstudio__so100 | real | 3.2 | 673 | front_side wrist | unvalidated | partial (inferred): joint convention as verified; wrist mount to place by eye per source repo (the rig search  | 0 |
| robocoin/lane14-agilex-cobot-magic | agilex__cobot_magic | real | 3.1 | 1,445 | cam_high_rgb cam_left_wrist_rgb cam_right_wrist_rgb | unvalidated |  | 0 |
| robocoin/lane111-realman-rmc-aida-l | realman__rmc-aida-l | real | 3.1 | 693 | cam_head_rgb cam_left_wrist_rgb cam_right_wrist_rgb | unvalidated | partial: as lane00 | 3.1 |
| robocoin/lane16-galaxea-r1-lite | galaxea__r1_lite | real | 3.1 | 970 | 4 cameras | unvalidated | partial: as lane03, plus unmapped state cols 6/13 named arm "joint_7" | 3.1 |
| dexmimicgen/threading | franka__panda | sim | 3.0 | 1,025 | agentview robot0_eye_in_hand robot1_eye_in_hand | unvalidated |  | 3.0 |
| open-x-embodiment/toto | franka__panda | real | 3.0 | 1,003 | image | unvalidated | partial: draft camera by eye, kinematics doubt | 3.0 |
| community-v3/koch-follower--a5b588501533 | koch | real | 3.0 | 700 | front_side wrist | blocked | new-LeRobot range normalisation of lift/elbow/wrist unknown (see Description) | 0 |
| community-v3/so101--cad25d02aabd | thefrenchhandle__so101 | real | 3.0 | 629 | side top wrist | unvalidated | partial (inferred): joint convention as verified; wrist mount to place by eye per source repo (the rig search  | 0 |
| xrobotwin/yumi | abb__yumi | sim | 2.9 | 2,549 | head left_wrist right_wrist | unvalidated | partial: corrected description `abb__yumi/yumi_xrobotwin.urdf` (robot in the GT world frame, shoulders refitte | 2.9 |
| open-x-embodiment/usc-cloth-sim | franka__panda | sim | 2.8 | 1,000 | image | blocked | no state | 0 |
| community-v3/so101--43826028d27f | thefrenchhandle__so101 | real | 2.7 | 621 | front_side side | unvalidated | partial (inferred): joint convention as verified; static cameras only, placed per source repo: needs a per-set | 0 |
| community-v3/aloha--97426764116d | trossen__aloha | real | 2.7 | 400 | side top wrist | not attempted |  | 0 |
| community-v3/aloha--1b9ba84f89e8 | trossen__aloha | real | 2.6 | 598 | front_side side wrist | not attempted |  | 0 |
| community-v3/ur5e-gello--129ab41b2d20 | ur__ur5e | real | 2.6 | 225 | side top | blocked | arm state frozen | 0 |
| community-v3/so100-follower--bc318e432d4b | thefrenchhandle__so101 | real | 2.6 | 488 | side top | unvalidated | partial: verified for source repo Clementppr/dataset_set_up_table_fork (11 repos, other setups need their own  | 2.6 |
| open-x-embodiment/aloha-mobile | trossen__aloha_mobile | real | 2.6 | 274 | cam_high cam_left_wrist cam_right_wrist | unvalidated | partial: joint mapping fixed; blocked for calibration (base drives, nothing recorded; nominal arm bases) | 0 |
| community-v3/so101--2fbf23b11b02 | thefrenchhandle__so101 | real | 2.5 | 384 | side | unvalidated | partial (inferred): joint convention as verified; static cameras only, placed per source repo: needs a per-set | 0 |
| open-x-embodiment/berkeley-mvp | ufactory__xarm7 | real | 2.5 | 480 | hand_image | unvalidated | partial: priors drafted (wrist on link7), not calibrated | 0 |
| open-x-embodiment/nyu-franka-play | franka__panda | real | 2.5 | 456 | image image_additional_view | not attempted |  | 0 |
| robocoin/lane17-unitree-g1 | unitree__g1 | real | 2.5 | 876 | ego_view | unvalidated | partial: single head camera, by-eye mount, nothing to fit | 2.5 |
| open-x-embodiment/utokyo-pr2 | willow-garage__pr2 | real | 2.5 | 320 | image | blocked | no joint states | 0 |
| open-x-embodiment/aloha-static | trossen__aloha | real | 2.4 | 790 | cam_high cam_left_wrist cam_low cam_right_wrist | unvalidated | priors drafted | 0 |
| community-v3/so100-bimanual--b4aafd14bbb7 | therobotstudio__so100 | real | 2.4 | 491 | side top wrist | unvalidated | partial (inferred): joint convention as verified; wrist mount to place by eye per source repo (the rig search  | 0 |
| community-v3/aloha--bb073b792a55 | trossen__aloha | real | 2.4 | 546 | front_side side wrist | not attempted |  | 0 |
| open-x-embodiment/cmu-playing-with-food | franka__panda | real | 2.3 | 643 | image | blocked | no joint states | 0 |
| community-v3/mycobot320--91c8f707f6e4 | mycobot320 | real | 2.3 | 179 | side top | unvalidated | partial: description and mapping fixed; cameras not placed, no rig | 0 |
| robocoin/lane24-galbot-g1 | galbot__g1 | real | 2.2 | 620 | cam_front_head_rgb cam_left_wrist_rgb cam_right_wrist_rgb | unvalidated | partial: as lane108 | 2.2 |
| community-v3/so101--7b5cad4e2fdc | thefrenchhandle__so101 | real | 2.2 | 370 | top | unvalidated | partial (inferred): joint convention as verified; static cameras only, placed per source repo: needs a per-set | 0 |
| community-v3/so100-red--51cd77807ad0 | therobotstudio__so100 | real | 2.2 | 535 | front_side rear_side | unvalidated | partial (inferred): joint convention as verified; static cameras only, placed per source repo: needs a per-set | 0 |
| open-x-embodiment/jaco-play | kinova__jaco2_7dof | real | 2.2 | 1,085 | image image_wrist | blocked | no joint states | 0 |
| community-v3/so100-blue--523646e9c8a2 | therobotstudio__so100 | real | 2.2 | 577 | front_side top | unvalidated | partial (inferred): joint convention as verified; static cameras only, placed per source repo: needs a per-set | 0 |
| robocoin/lane112-agilex-cobot-magic | agilex__cobot_magic | real | 2.2 | 238 | 4 cameras | unvalidated |  | 0 |
| community-v3/so100-bimanual--cefa499fa5b2 | therobotstudio__so100 | real | 2.1 | 469 | top wrist_1 wrist_2 | unvalidated | partial (inferred): joint convention as verified; wrist mount to place by eye per source repo (the rig search  | 0 |
| open-x-embodiment/stanford-kuka-multimodal | kuka__iiwa7 | real | 2.1 | 3,000 | image | blocked | no joint states | 0 |
| open-x-embodiment/iamlab-cmu-pickup-insert | franka__panda | real | 2.0 | 631 | image wrist_image | not attempted |  | 0 |
| community-v3/so100-bimanual--39615ade6975 | therobotstudio__so100 | real | 2.0 | 291 | top wrist_1 wrist_2 | unvalidated | partial (inferred): joint convention as verified; wrist mount to place by eye per source repo (the rig search  | 0 |
| aist-bimanip/schema-03 | trossen__aloha | real | 2.0 | 590 | cam_high cam_left_wrist cam_low cam_right_wrist dcam_high | unvalidated |  | 0 |
| community-v3/bi-xarm6-follower--56e6b269a747 | ufactory__xarm6 | real | 1.9 | 176 | front_side side wrist | unvalidated |  | 0 |
| aist-bimanip/schema-02 | trossen__aloha | real | 1.9 | 400 | cam_high cam_left_wrist cam_low cam_right_wrist | unvalidated |  | 0 |
| community-v3/koch--dd335c420e13 | koch | real | 1.9 | 411 | front_side top | unvalidated | partial: convention settled, both cameras placed by eye (2–3 cm), static-only (needs picks to refine) | 1.9 |
| open-x-embodiment/austin-buds | franka__panda | real | 1.9 | 50 | image wrist_image | not attempted |  | 0 |
| open-x-embodiment/nyu-door-opening | hello-robot__stretch | real | 1.9 | 484 | image | blocked | no joint states | 0 |
| community-v3/so100--8fd701d488de | therobotstudio__so100 | real | 1.9 | 498 | side | unvalidated | partial (inferred): joint convention as verified; static cameras only, placed per source repo: needs a per-set | 0 |
| community-v3/arx5--921aa778d9e6 | arx__x5 | real | 1.8 | 247 | side wrist_1 wrist_2 | not attempted |  | 0 |
| community-v3/widowx--72aa37829c2c | trossen__widowx_250 | real | 1.8 | 443 | front side | blocked | no joint states | 0 |
| open-x-embodiment/berkeley-fanuc-manipulation | fanuc__lrmate200id7l | real | 1.7 | 415 | image wrist_image | unvalidated | partial: priors drafted, calibration failed | 0 |
| community-v3/so100--b3f1d918f85a | therobotstudio__so100 | real | 1.6 | 58 | side top wrist | unvalidated | partial (inferred): joint convention as verified; wrist mount to place by eye per source repo (the rig search  | 0 |
| community-v3/so100--1b51cfa6f8ad | therobotstudio__so100 | real | 1.6 | 312 | front_side | unvalidated | partial (inferred): joint convention as verified; static cameras only, placed per source repo: needs a per-set | 0 |
| community-v3/so101--f374fdb797bd | thefrenchhandle__so101 | real | 1.6 | 352 | front_side wrist | unvalidated | partial (inferred): joint convention as verified; wrist mount to place by eye per source repo (the rig search  | 0 |
| rw-rl/g2-zip-tie-threading-grip120 | agibot__g2 | real | 1.6 | 68 | 8 cameras | unvalidated | ready by transfer: same robot fleet and layout as g2-box-unpack-pack (rigged, 0.93 px), not rigged itself | 1.6 |
| community-v3/unitree-g1-gripper--a0174a214aa1 | unitree__g1 | real | 1.6 | 201 | front_side_1 front_side_2 wrist_1 wrist_2 | unvalidated | partial: by-eye head stereo pair (drawn arms on the real arms); wrist mounts not found | 0 |
| community-v3/piper--ea0e19c31068 | agilex__piper | real | 1.6 | 500 | side top wrist | not attempted |  | 0 |
| community-v3/so101--5a9366354b94 | thefrenchhandle__so101 | real | 1.6 | 245 | front_side top | unvalidated | partial (inferred): joint convention as verified; static cameras only, placed per source repo: needs a per-set | 0 |
| community-v3/so100--e502cbccf016 | therobotstudio__so100 | real | 1.5 | 232 | front_side side top | unvalidated | partial (inferred): joint convention as verified; static cameras only, placed per source repo: needs a per-set | 0 |
| open-x-embodiment/asu-table-top | ur__ur5e | real | 1.5 | 110 | image | blocked | joint convention not resolved | 0 |
| community-v3/unitree-g1-dex3--a2730ca50854 | unitree__g1 | real | 1.4 | 179 | front_side side top wrist | unvalidated | partial: priors drafted | 0 |
| community-v3/so100--1643c14278db | therobotstudio__so100 | real | 1.4 | 277 | front_side wrist | unvalidated | partial (inferred): joint convention as verified; wrist mount to place by eye per source repo (the rig search  | 0 |
| community-v3/so100-follower--b873bb1b49c6 | thefrenchhandle__so101 | real | 1.4 | 412 | top wrist | unvalidated | partial (inferred): joint convention as verified; wrist mount to place by eye per source repo (the rig search  | 0 |
| open-x-embodiment/cmu-stretch | hello-robot__stretch | real | 1.4 | 135 | image | blocked | no joint states | 0 |
| community-v3/so100--12d722e66403 | therobotstudio__so100 | real | 1.4 | 89 | front_side side top wrist | unvalidated | partial (inferred): joint convention as verified; wrist mount to place by eye per source repo (the rig search  | 0 |
| community-v3/koch--c57bfdfa710d | koch | real | 1.3 | 329 | front_side top | unvalidated | partial: joint map only, cameras unplaced | 0 |
| community-v3/sam-two--e6d1c1551912 | sam_two | real | 1.3 | 340 | side top wrist | blocked | degrees with unknown offsets/signs | 0 |
| community-v3/bi-xarm6-follower--072f8717dd9b | ufactory__xarm6 | real | 1.3 | 73 | side wrist_1 wrist_2 | unvalidated |  | 0 |
| open-x-embodiment/utokyo-saytap | unitree__a1 | real | 1.3 | 20 | image wrist_image | blocked | legged base, no arm; 64x64 images | 0 |
| community-v3/koch-follower--cbf7d5b9e782 | koch | real | 1.2 | 321 | side top | blocked | as a5b5 | 0 |
| community-v3/so100--790f1a71882b | therobotstudio__so100 | real | 1.2 | 300 | top wrist_1 wrist_2 | unvalidated | partial (inferred): joint convention as verified; wrist mount to place by eye per source repo (the rig search  | 0 |
| community-v3/so100-follower--84ca89d368f2 | thefrenchhandle__so101 | real | 1.2 | 162 | top wrist | unvalidated | partial (inferred): joint convention as verified; wrist mount to place by eye per source repo (the rig search  | 0 |
| community-v3/so101-follower--980c6ede139a | thefrenchhandle__so101 | real | 1.2 | 168 | front_side wrist | unvalidated | partial (inferred): joint convention as verified; wrist mount to place by eye per source repo (the rig search  | 0 |
| community-v3/arx5-bimanual--cdea7d96894d | arx__x5 | real | 1.2 | 180 | front_side wrist_1 wrist_2 | not attempted |  | 0 |
| community-v3/so100--0586b389382d | therobotstudio__so100 | real | 1.2 | 101 | bottom side wrist | unvalidated | partial (inferred): joint convention as verified; wrist mount to place by eye per source repo (the rig search  | 0 |
| community-v3/so100--7225e6cba3f2 | therobotstudio__so100 | real | 1.1 | 157 | front_side | unvalidated | partial (inferred): joint convention as verified; static cameras only, placed per source repo: needs a per-set | 0 |
| community-v3/unitree-z1-dual--c2974193b028 | unitree__z1 | real | 1.1 | 218 | front_side | unvalidated | partial: layout corrected (arms face each other), front_side placed by eye; not calibrated (one static camera, | 0 |
| community-v3/so100--ef9463a3c217 | therobotstudio__so100 | real | 1.1 | 117 | side top wrist | unvalidated | partial (inferred): joint convention as verified; wrist mount to place by eye per source repo (the rig search  | 0 |
| community-v3/so100--010a8f93606b | therobotstudio__so100 | real | 1.1 | 60 | side | unvalidated | partial (inferred): joint convention as verified; static cameras only, placed per source repo: needs a per-set | 0 |
| open-x-embodiment/berkeley-cable-routing | franka__panda | real | 1.1 | 1,482 | image top_image wrist225_image wrist45_image | blocked | no joint states | 0 |
| community-v3/so100--9b96e877ea25 | therobotstudio__so100 | real | 1.1 | 183 | side | unvalidated | partial (inferred): joint convention as verified; static cameras only, placed per source repo: needs a per-set | 0 |
| community-v3/unknown--e00f252db361 | None | real | 1.0 | 170 | side top | blocked | no robot.json, no description, robot not identified | 0 |
| community-v3/so100--32ed84e75cb8 | therobotstudio__so100 | real | 1.0 | 230 | front_side side wrist | unvalidated | partial (inferred): joint convention as verified; wrist mount to place by eye per source repo (the rig search  | 0 |
| community-v3/trossen-ai-mobile--b2d5431bab54 | trossen__aloha_mobile | real | 1.0 | 110 | front_side wrist wrist_1 | not attempted |  | 0 |
| community-v3/so100-blue--744399e04ed5 | therobotstudio__so100 | real | 1.0 | 306 | front_side rear_side | unvalidated | partial (inferred): joint convention as verified; static cameras only, placed per source repo: needs a per-set | 0 |
| community-v3/arx5--7abbae349d03 | arx__x5 | real | 1.0 | 130 | front_side wrist | not attempted |  | 0 |
| community-v3/koch--4e6d0167b5d9 | koch | real | 1.0 | 341 | side top wrist | unvalidated | partial: convention settled, priors drafted (top by eye, side unplaced, wrist free), rig queued | 0 |

### Under 1 h (272 roots, 78 h)

| status | roots | hours | roots (family/dataset) |
|---|---|---|---|
| unvalidated | 211 | 58 | aist-bimanip/schema-04, community-v3/aiworker--44695059ecba, community-v3/bi-so100-follower--a1ff98ec77e6, community-v3/bi-xarm6-follower--46284668c8d6, community-v3/bi-xarm6-follower--87cd0bc6b8b0, community-v3/ffw--663f0cb97840, community-v3/g1--595201425f80, community-v3/koch--0d65574bc23a, community-v3/koch--23a2d52f06a5, community-v3/koch--80033c01cf60, community-v3/koch--a5b99d8fe265, community-v3/koch--c10e81e24e18, community-v3/koch--ce9578b55b22, community-v3/koch--f20c6d2a74cf, community-v3/multi-robot--196b8717ce92, community-v3/panda-follower--3a8a8c0142bc, community-v3/panda-follower--bb67b1b28d1b, community-v3/sam-two--7018337af525, community-v3/so100--08b6f8616836, community-v3/so100--09bd2e5cbd98, community-v3/so100--0b90e26704be, community-v3/so100--0d3f51e208ee, community-v3/so100--0ef6e114c0a6, community-v3/so100--0fc19704886b, community-v3/so100--175c6dd0afd0, community-v3/so100--18bd42a394ab, community-v3/so100--1a386ecadc23, community-v3/so100--1b6c0904f54a, community-v3/so100--1d3cd6e4710a, community-v3/so100--21aea7f0e9e3, community-v3/so100--221d5f92c658, community-v3/so100--23bbd21bc76b, community-v3/so100--246e08eef05f, community-v3/so100--24af7bab5de5, community-v3/so100--2ab27f5ea8a2, community-v3/so100--2c9e5955358e, community-v3/so100--2e9653a1fca9, community-v3/so100--2fb504adac01, community-v3/so100--2fd120ca405d, community-v3/so100--39354f381c5e, community-v3/so100--443a3fd7f45b, community-v3/so100--486fa7124171, community-v3/so100--4e292e070d76, community-v3/so100--52f81c27f653, community-v3/so100--567a92e61bfa, community-v3/so100--581d90825172, community-v3/so100--66be1916d78e, community-v3/so100--69a80be421a2, community-v3/so100--6b343bbfd95c, community-v3/so100--6cc7e3278090, community-v3/so100--6eb964225ba2, community-v3/so100--7653605217d6, community-v3/so100--8647b32ba39d, community-v3/so100--892baba7a645, community-v3/so100--8bd9690b949e, community-v3/so100--8d1d848c4b70, community-v3/so100--90ffc6d661aa, community-v3/so100--914dc60a3f0d, community-v3/so100--918d651c62ae, community-v3/so100--919f0b8333ea, community-v3/so100--9781ad3751b5, community-v3/so100--9a2ff079a02e, community-v3/so100--9c8878e47f2a, community-v3/so100--9de8a17c4218, community-v3/so100--9dfe91a2bbe9, community-v3/so100--a2c23e001005, community-v3/so100--abec3ba84bb2, community-v3/so100--acde7c7ba753, community-v3/so100--af33cbd7a0ec, community-v3/so100--b2293d63300d, community-v3/so100--b84a1210fdd0, community-v3/so100--bbc902965a39, community-v3/so100--c2b6d5e41004, community-v3/so100--c499e4a72776, community-v3/so100--c823dccaa0f0, community-v3/so100--caa88e6924cd, community-v3/so100--ce80c26fe7dd, community-v3/so100--d0ea03f4a9df, community-v3/so100--d6112d125b23, community-v3/so100--d764bc6c7649, community-v3/so100--d7e11d724fe5, community-v3/so100--db446e996a62, community-v3/so100--dbee49c6a2c9, community-v3/so100--e307cd5b9621, community-v3/so100--e39327b60dcd, community-v3/so100--e4f351e0ae3c, community-v3/so100--ed8de2481249, community-v3/so100--f03faa8b1e71, community-v3/so100--f9f548713fe4, community-v3/so100--fa135654979b, community-v3/so100--fdc31a50ab4c, community-v3/so100-bimanual--52ab6d566fc5, community-v3/so100-bimanual--6c025deaeae5, community-v3/so100-bimanual--76df617c9aca, community-v3/so100-bimanual--8ec2a9120915, community-v3/so100-bimanual--a05cd16e5646, community-v3/so100-follower--00bd59b35dde, community-v3/so100-follower--235ab4651c5b, community-v3/so100-follower--2c292a9a7b23, community-v3/so100-follower--303bc9346d11, community-v3/so100-follower--396781df3b56, community-v3/so100-follower--4ef0a83bf50b, community-v3/so100-follower--5c0fc2169e03, community-v3/so100-follower--6a38a8613a73, community-v3/so100-follower--9bc5b56aecfd, community-v3/so100-follower--a18fb6f2dca6, community-v3/so100-follower--c181a40c6327, community-v3/so100-follower--d29fe36907e6, community-v3/so100-follower--d3cf08c7fea9, community-v3/so100-follower--e4b6621546be, community-v3/so100-follower--e65eeaafd7bd, community-v3/so100-follower--ffdec809a1b3, community-v3/so100-follower-bimanual--35cce006ecc1, community-v3/so100-follower-bimanual--5873aaace78f, community-v3/so100movelladot--081e38c9b5bd, community-v3/so100movelladot--25df2585178f, community-v3/so100movelladot--8f2869cbc94d, community-v3/so100movelladot--f4c2f1d04bdf, community-v3/so101--05f9c045943d, community-v3/so101--0ead51c133db, community-v3/so101--1579e6f74556, community-v3/so101--19f15811f26a, community-v3/so101--225d10411ae8, community-v3/so101--27c13d9b130a, community-v3/so101--3535158cbc62, community-v3/so101--3642683201f0, community-v3/so101--36bf285113bb, community-v3/so101--3cc1a317be7f, community-v3/so101--43896298dc75, community-v3/so101--43a3ffa67cac, community-v3/so101--480c61f983aa, community-v3/so101--4b7dc277cfa8, community-v3/so101--4c2fdcacf596, community-v3/so101--51ae9d0fb520, community-v3/so101--5a7a42b63ae1, community-v3/so101--5f14ef67136c, community-v3/so101--761ead2a3f88, community-v3/so101--7c7b10a70815, community-v3/so101--7cfd6ed88fc4, community-v3/so101--7dadf339293d, community-v3/so101--7dc2c4c6ca84, community-v3/so101--7f362cca329c, community-v3/so101--84efae74ca02, community-v3/so101--95b82c10aa0c, community-v3/so101--9e37c442bbd7, community-v3/so101--a556335a078a, community-v3/so101--ab57d223d5bf, community-v3/so101--b3917ecff3e1, community-v3/so101--b48a25cd30ec, community-v3/so101--caa30349c246, community-v3/so101--cecbe42f082a, community-v3/so101--d676d95d98c9, community-v3/so101--e06080390cc7, community-v3/so101--ed1469d0ab49, community-v3/so101--ee126550462b, community-v3/so101--f8417107e97f, community-v3/so101--feaab1aa0d87, community-v3/so101-follower--06fd23778346, community-v3/so101-follower--1af0605e6f89, community-v3/so101-follower--21d9b4e4966b, community-v3/so101-follower--230841c04a11, community-v3/so101-follower--284385ec7a0b, community-v3/so101-follower--31eaa377e111, community-v3/so101-follower--4193a60a7257, community-v3/so101-follower--41a4050c0958, community-v3/so101-follower--44c0d6244c69, community-v3/so101-follower--4539d0855a39, community-v3/so101-follower--4bd97c178945, community-v3/so101-follower--53d94908b796, community-v3/so101-follower--5ef32cce2d2a, community-v3/so101-follower--6839d3b5c6fa, community-v3/so101-follower--6a9aeed85c16, community-v3/so101-follower--7ed0ab8c8c50, community-v3/so101-follower--80b5ea8513cb, community-v3/so101-follower--95ddf68c6022, community-v3/so101-follower--98416a577098, community-v3/so101-follower--9d1148f21136, community-v3/so101-follower--9f79d2102ee1, community-v3/so101-follower--a4241fe8da82, community-v3/so101-follower--aed0a5f382a0, community-v3/so101-follower--bbe01393e27f, community-v3/so101-follower--ceecbb50b44d, community-v3/so101-follower--cf1b8ce6c977, community-v3/so101-follower--d69c0e458b8b, community-v3/so101-follower--d85dad2dd19f, community-v3/so101-follower--d939f0fafe6e, community-v3/so101-follower--eb34c553d059, community-v3/so101-follower--f9de97f4d342, community-v3/so101-follower--fb454ef9af8c, community-v3/so101-follower--fdbecf0e0fac, community-v3/stretch--0d465e21d83c, community-v3/stretch3--d423dd5097a4, community-v3/trossen-ai-solo--37429dcc73ef, community-v3/trossen-ai-solo--bcbb831c899b, community-v3/trossen-ai-solo--eaaf2c24f6f5, community-v3/trossen-ai-stationary--5ea6fa35548b, community-v3/trossen-ai-stationary--c66b30730d80, community-v3/unitree-g1-dex3--85c4f66527df, community-v3/unitree-g1-inspire--6648a247deff, community-v3/unitree-g1-inspire--a3e79a252158, community-v3/unitree-g1-inspire--e2a1da3d3ed5, community-v3/xarm--7400132d2d82, groot-x-embodiment-sim/unitree-g1-humanoid, open-x-embodiment/utokyo-xarm-pick-and-place, robocoin/lane113-unitree-g1-dex3, robocoin/lane18-unitree-g1, robocoin/lane19-leju-kuavo-4, robocoin/lane20-airbot-mmk2, robomind/failure-ur-4rgb, robomind/franka-sim-v10-3cam, robomind/tienkung-xsens-real-288 |
| blocked | 29 | 9.5 | community-v3/koch-follower--062ca10be708, community-v3/koch-follower--329a682cdabf, community-v3/koch-follower--626244c23525, community-v3/koch-follower--a2997893f184, community-v3/mcx--811ec950d69c, community-v3/moss--f251d848cac2, community-v3/moss--f34101fec7ba, community-v3/rx200--4f2c08858a6c, community-v3/sam-bimanual--09eef309b7cd, community-v3/sam-bimanual--eaf553e8a1df, community-v3/sam-two--79df064c0ad4, community-v3/so100--8605063f902d, community-v3/so100-with-koch--77988a2aea5d, community-v3/so100-with-koch--dc80d9c89a99, community-v3/so100-with-koch--e66837c18e8f, community-v3/unknown--486b190711f9, community-v3/unknown--7a4f554c6944, community-v3/unknown--86adb62b32ca, community-v3/unknown--f6d867675eab, community-v3/xarm-lite6--68068d0884c8, open-x-embodiment/cmu-franka-exploration, open-x-embodiment/columbia-pusht-real, open-x-embodiment/dlr-edan-shared-control, open-x-embodiment/dlr-sara-grid-clamp, open-x-embodiment/dlr-sara-pour, open-x-embodiment/imperialcollege-sawyer-wrist-cam, open-x-embodiment/kaist-nonprehensile, open-x-embodiment/nyu-rot, open-x-embodiment/utokyo-xarm-bimanual |
| not attempted | 32 | 10 | community-v3/agilex--98fa266789b7, community-v3/aloha--3a80dca3db4e, community-v3/aloha--6d8947078cd2, community-v3/aloha-solo--646602498b6a, community-v3/arx5--1d17ecada098, community-v3/arx5--2307498e6a9c, community-v3/arx5--7166a54b1784, community-v3/arx5--9cd75fb21a07, community-v3/arx5--bf66cecf61cb, community-v3/arx5--d7879f560980, community-v3/arx5--fc5dabf9b4c5, community-v3/panda-follower--b0f705762666, community-v3/piper--eb17bdb0ba2b, community-v3/piper-follower--8afade109018, community-v3/trossen-ai-mobile--010b6b75eadc, community-v3/trossen-ai-mobile--0e6624d15c74, community-v3/trossen-ai-mobile--0e87bcec93b0, community-v3/trossen-ai-mobile--5b9f899a6bcf, community-v3/trossen-ai-mobile--6cfcc23694ae, community-v3/trossen-ai-mobile--a3a725dad4b9, community-v3/trossen-ai-mobile--ba26517c7221, community-v3/trossen-ai-mobile--d2ef0c283d4c, community-v3/xarm-end-effector--da4c4e9712a8, community-v3/xarm-end-effector--ff86e0b998d9, community-v3/xarm6--b5a3d42b39ee, open-x-embodiment/tokyo-u-lsmo, open-x-embodiment/ucsd-kitchen, open-x-embodiment/viola, robomind/failure-franka-2rgb, robomind/failure-franka-3rgb, robomind/failure-franka-dual-6rgb, robomind2/dual-ur5-dexhand-8ca1aa164e77 |

## Out of scope (no robot state: human video, UMI grippers, robot videos)

| family | roots | hours | kind |
|---|---|---|---|
| egocentric-100k | 1 | 100,374 | human |
| egosuite | 22 | 9,602 | human |
| realomni-10kh | 1 | 9,011 | human |
| rekadaily-10k | 1 | 7,830 | human |
| rovid-x | 6 | 5,947 | robot videos, no state |
| openneodata | 2 | 3,004 | umi |
| hy-embodied | 1 | 2,165 | human |
| hifi-umi-2k | 1 | 2,137 | UMI |
| egoverse | 2 | 1,147 | human |
| daimon-infinity | 4 | 1,124 | human / UMI |
| xperience-10m | 1 | 1,057 | human |
| openaoe-2000h | 1 | 962 | human |
| egodex | 1 | 829 | human |
| stereo-550 | 1 | 549 | human |
| wiyh | 10 | 462 | human |
| fastumi-100k | 2 | 448 | UMI |
| stera-10m | 1 | 181 | human |
| axis | 2 | 106 | human |
| touchscale | 1 | 100 | human |
| holoassist | 1 | 58 | human |
| humangen | 19 | 56 | human |
| vista-umi-5k | 2 | 54 | UMI |
| open-x-embodiment | 2 | 15 | navigation robot, no arm, no description |
| deform360 | 21 | 5.1 | human |
| hrdexdb | 1 | 1.7 | human |
